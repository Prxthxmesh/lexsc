"""Cross-encoder reranking + confidence gate (Phase 5; headnote policies Phase 6; D6.12).

    hybrid.py top_k (50) -> first `candidates` (20) -> cross-encoder -> best `top_n` (6)
                                                                     -> gate: confident?

A cross-encoder reads (query, passage) TOGETHER and outputs one relevance logit: much more
precise than comparing two independently computed embeddings, but one forward pass per
pair. Cost grows linearly with `candidates`, which is why it is a separate knob.

Measured on the dev laptop (2026-12-09, 50 pairs of real hybrid candidates, CPU):
    BAAI/bge-reranker-base             27.5 s   (1.8 pairs/s)
    jinaai/jina-reranker-v1-turbo-en    7.0 s   (7.1 pairs/s)
    Xenova/ms-marco-MiniLM-L-6-v2       6.0 s   (8.4 pairs/s)   <- provisional default
fastembed truncates every pair to 512 tokens, strategy longest_first (the passage is cut,
the short query survives); that is fixed by the library, so there is no max_length knob.
Phase 6 benchmarks all three plus "no reranker" (quality + p50/p95 latency).

Scores: the model returns raw logits whose scale is MODEL-SPECIFIC (top logit for one query:
bge ~4.6, jina ~1.2, MiniLM ~7.2). We keep the logit and add sigmoid(logit) in [0, 1] for
the gate. The gate threshold is therefore calibrated PER MODEL: change rerank.model =>
recalibrate gate.min_rerank_score (Phase 6).

rerank.enabled = false (ablation arm): retrieval order is kept, scores are None and
`confident` is None, i.e. "gate not applicable" - Phase 7 then answers without abstaining.

Headnote policies (D5.10; headnote = payload method "preamble"); settings default
retrieval_only (D6.12), constructor default "keep" (keeps unit tests policy-neutral):
    keep            headnotes compete like any chunk.
    retrieval_only  headnotes are ranked (they still lift their judgment) but never become
                    sources: `passages` skips them. `ranked` still contains them.
    downweight      sort by logit - headnote_penalty for headnotes; `score` = sigmoid of that.
    drop            nothing to do here: hybrid.SearchFilters(exclude_methods=("preamble",))
                    removes them at search time.
RerankResult.ranked = every scored candidate, best first (Phase 6 metrics rank docs over it);
RerankResult.passages = the top_n sources after the policy (what Phase 7 cites).

Gate pool (D6.12, Phase 7): the gate judges ranked[:top_n] - headnotes INCLUDED - not the
citable passages. A headnote that matches the question is real evidence that the judgment is
relevant (Phase 6: gating on it keeps AUROC 0.946, 2/11 false answers, 2/27 false abstains),
but it is the reporter's summary, not the Court's words, so it is never cited. If the gate
passes and no body passage survives the policy, the stage still abstains
(abstain_reason "no_citable_passage"): Phase 7 must never answer without a citable source.
Default policy is now settings.rerank.headnote = retrieval_only.

CLI:
    uv run python -m lexsc.retrieval.rerank "Can a conviction rest solely on a dying
        declaration?" [--model NAME] [--candidates 20] [--no-rerank] [--fake] [--variant V]
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from lexsc.ingest.chunk import embed_text
from lexsc.retrieval.hybrid import Candidate, HybridRetriever, SearchFilters

if TYPE_CHECKING:
    from lexsc.config import Settings


HeadnotePolicy = Literal["keep", "retrieval_only", "downweight", "drop"]
# Why a stage abstained: no passage cleared the threshold, or the gate passed on headnotes
# alone and nothing citable is left (D6.12). Phase 7 reports it with the abstention.
AbstainReason = Literal["below_threshold", "no_citable_passage"]
HEADNOTE_POLICIES: tuple[HeadnotePolicy, ...] = ("keep", "retrieval_only", "downweight", "drop")


def is_headnote(candidate: Candidate) -> bool:
    return candidate.payload.get("method") == "preamble"


# ------------------------------------------------------------------------ rerankers


class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Raw relevance logits, one per passage, in the SAME order as `passages`."""
        ...


class FastEmbedReranker:
    """fastembed TextCrossEncoder. `model` is anything with .rerank(query, docs, batch_size=)
    (injected, so tests can pass a stub; .load() builds the real one)."""

    def __init__(self, model: Any, *, model_name: str, batch_size: int = 16) -> None:
        self._model = model
        self._name = model_name
        self._batch_size = batch_size

    @classmethod
    def load(
        cls, model_name: str, *, cache_dir: Path, threads: int | None = None,
        batch_size: int = 16,
    ) -> FastEmbedReranker:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # heavy: lazy import

        cache_dir.mkdir(parents=True, exist_ok=True)
        model = TextCrossEncoder(model_name, cache_dir=str(cache_dir), threads=threads)
        return cls(model, model_name=model_name, batch_size=batch_size)

    @property
    def model_name(self) -> str:
        return self._name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        logits = self._model.rerank(query, list(passages), batch_size=self._batch_size)
        return [float(x) for x in logits]


_WORD = re.compile(r"\w+")


class OverlapReranker:
    """Deterministic, model-free stand-in for tests: logit grows with the share of query
    words found in the passage, mapped to [-5, 5] so sigmoid spreads over (0, 1)."""

    @property
    def model_name(self) -> str:
        return "overlap-fake"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(_WORD.findall(query.lower()))
        if not q:
            return [-5.0] * len(passages)
        return [10.0 * len(q & set(_WORD.findall(p.lower()))) / len(q) - 5.0 for p in passages]


def sigmoid(x: float) -> float:
    """Numerically safe logistic: never overflows for large |x|."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


# -------------------------------------------------------------------------- results


@dataclass(frozen=True)
class RankedPassage:
    candidate: Candidate
    rank: int  # 1-based after reranking (== retrieval rank when reranking is off)
    logit: float | None  # raw cross-encoder output; None when reranking is off
    score: float | None  # sigmoid(logit - penalty) in [0, 1]: what the gate compares
    penalty: float = 0.0  # > 0 only for headnotes under the "downweight" policy

    @property
    def retrieval_rank(self) -> int:
        return self.candidate.rank

    @property
    def adjusted_logit(self) -> float | None:
        return None if self.logit is None else self.logit - self.penalty


@dataclass
class RerankResult:
    query: str
    passages: list[RankedPassage]  # sources: best first, at most top_n, after the policy
    confident: bool | None  # None = gate not applicable (reranking disabled)
    model: str | None
    n_scored: int  # pairs actually sent to the cross-encoder
    timings_ms: dict[str, float] = field(default_factory=dict)
    ranked: list[RankedPassage] = field(default_factory=list)  # all scored, best first
    gate_pool: list[RankedPassage] = field(default_factory=list)  # what the gate judged
    abstain_reason: AbstainReason | None = None  # set iff confident is False

    @property
    def best_score(self) -> float | None:
        """Best score in the gate pool: the value compared with gate.min_rerank_score."""
        scores = [p.score for p in self.gate_pool if p.score is not None]
        return max(scores) if scores else None

    @property
    def best_logit(self) -> float | None:
        """Best (adjusted) logit in the gate pool: the value calibrate.py sweeps."""
        logits = [p.adjusted_logit for p in self.gate_pool if p.adjusted_logit is not None]
        return max(logits) if logits else None


def gate(scores: Sequence[float], *, min_score: float, min_sources: int) -> bool:
    """Confident <=> at least `min_sources` passages score >= `min_score`."""
    return sum(1 for s in scores if s >= min_score) >= min_sources


def passage_text(candidate: Candidate, *, include_header: bool) -> str:
    # Same composition as indexing (embed_text), so header on/off means the same thing
    # for the embedder and the reranker.
    return embed_text(candidate.header, candidate.text) if include_header else candidate.text


# ---------------------------------------------------------------------------- stage


class RerankStage:
    """candidates in, top_n RankedPassages + gate verdict out. Dependencies injected."""

    def __init__(
        self,
        reranker: Reranker | None,
        *,
        enabled: bool = True,
        candidates: int = 20,
        top_n: int = 6,
        include_header: bool = True,
        min_score: float = 0.3,
        min_sources: int = 1,
        headnote: HeadnotePolicy = "keep",
        headnote_penalty: float = 2.0,
    ) -> None:
        if enabled and reranker is None:
            raise ValueError("a reranker is required when reranking is enabled")
        if not 1 <= top_n <= candidates:
            raise ValueError(f"need 1 <= top_n ({top_n}) <= candidates ({candidates})")
        if headnote not in HEADNOTE_POLICIES:
            raise ValueError(f"unknown headnote policy {headnote!r}")
        if headnote == "downweight" and not enabled:
            raise ValueError("headnote='downweight' needs reranking (it shifts logits)")
        if headnote_penalty < 0:
            raise ValueError("headnote_penalty must be >= 0")
        self.reranker = reranker
        self.enabled = enabled
        self.candidates = candidates
        self.top_n = top_n
        self.include_header = include_header
        self.min_score = min_score
        self.min_sources = min_sources
        self.headnote = headnote
        self.headnote_penalty = headnote_penalty

    @classmethod
    def from_settings(
        cls, settings: Settings, *, reranker: Reranker | None = None, fake: bool = False,
        headnote: HeadnotePolicy | None = None,
    ) -> RerankStage:
        """`headnote` overrides settings.rerank.headnote (experiments compare policies)."""
        r, g = settings.rerank, settings.gate
        if reranker is None and r.enabled:
            reranker = OverlapReranker() if fake else FastEmbedReranker.load(
                r.model, cache_dir=settings.embedding.cache_dir,
                threads=settings.embedding.threads, batch_size=r.batch_size,
            )
        return cls(reranker, enabled=r.enabled, candidates=r.candidates, top_n=r.top_n,
                   include_header=r.include_header, min_score=g.min_rerank_score,
                   min_sources=g.min_sources, headnote=headnote or r.headnote,
                   headnote_penalty=r.headnote_penalty)

    def run(self, query: str, candidates: Sequence[Candidate]) -> RerankResult:
        pool = sorted(candidates, key=lambda c: c.rank)[: self.candidates]
        if not self.enabled:
            ranked = [RankedPassage(c, c.rank, None, None) for c in pool]
            return RerankResult(query, self._sources(ranked), confident=None, model=None,
                                n_scored=0, ranked=ranked)

        t0 = time.perf_counter()
        texts = [passage_text(c, include_header=self.include_header) for c in pool]
        logits = self.reranker.score(query, texts)
        elapsed = (time.perf_counter() - t0) * 1000
        if len(logits) != len(pool):
            raise RuntimeError(f"reranker returned {len(logits)} scores for {len(pool)} passages")

        penalties = [
            self.headnote_penalty if self.headnote == "downweight" and is_headnote(c) else 0.0
            for c in pool
        ]
        adjusted = [lg - pen for lg, pen in zip(logits, penalties, strict=True)]
        # Best (adjusted) logit first; ties keep the retrieval order (stable, deterministic).
        order = sorted(range(len(pool)), key=lambda i: (-adjusted[i], pool[i].rank))
        ranked = [
            RankedPassage(pool[i], new_rank, logits[i], sigmoid(adjusted[i]), penalties[i])
            for new_rank, i in enumerate(order, 1)
        ]
        passages = self._sources(ranked)
        gate_pool = list(ranked[: self.top_n])  # D6.12: headnotes count as evidence here
        confident, reason = self._verdict(gate_pool, passages)
        return RerankResult(query, passages, confident=confident,
                            model=self.reranker.model_name, n_scored=len(pool),
                            timings_ms={"rerank": elapsed}, ranked=ranked,
                            gate_pool=gate_pool, abstain_reason=reason)

    def _verdict(self, gate_pool: Sequence[RankedPassage],
                 passages: Sequence[RankedPassage]) -> tuple[bool, AbstainReason | None]:
        """Gate on the pool, then require something citable. Empty pool => abstain."""
        if not gate([p.score for p in gate_pool], min_score=self.min_score,
                    min_sources=self.min_sources):
            return False, "below_threshold"
        if not passages:
            return False, "no_citable_passage"
        return True, None

    def _sources(self, ranked: Sequence[RankedPassage]) -> list[RankedPassage]:
        """top_n citable passages; retrieval_only skips headnotes (they keep their rank)."""
        if self.headnote == "retrieval_only":
            ranked = [p for p in ranked if not is_headnote(p.candidate)]
        return list(ranked[: self.top_n])


# ------------------------------------------------------------------------------ CLI


def format_result(result: RerankResult, *, width: int = 100) -> str:
    lines = []
    for p in result.passages:
        c, pay = p.candidate, p.candidate.payload
        moved = f"{p.retrieval_rank:>2}->{p.rank:<2}"
        score = "   -  " if p.score is None else f"{p.score:6.3f}"
        logit = "   -   " if p.logit is None else f"{p.logit:7.3f}"
        title = (pay.get("title") or c.doc_id)[:60]
        lines.append(f"  {moved} score {score} logit {logit}  {title} | {c.paragraphs}"
                     f" | {c.doc_id}#{pay.get('chunk_index')}")
        lines.append(f"        {' '.join(c.text.split())[: width - 8]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from lexsc.config import settings
    from lexsc.logging_setup import setup_logging

    parser = argparse.ArgumentParser(description="Retrieve + rerank one query.")
    parser.add_argument("query")
    parser.add_argument("--variant", default=settings.qdrant.variant)
    parser.add_argument("--model", help=f"cross-encoder (default {settings.rerank.model})")
    parser.add_argument("--candidates", type=int, default=settings.rerank.candidates)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--headnote", choices=HEADNOTE_POLICIES,
                        default=settings.rerank.headnote)
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)
    parser.add_argument("--fake", action="store_true", help="hashing embedders + overlap reranker")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)
    setup_logging(args.log_level, settings.log.json_logs)
    sys.stdout.reconfigure(encoding="utf-8")

    r, g = settings.rerank, settings.gate
    enabled = r.enabled and not args.no_rerank
    model_name = args.model or r.model
    reranker: Reranker | None = None
    if enabled:
        reranker = OverlapReranker() if args.fake else FastEmbedReranker.load(
            model_name, cache_dir=settings.embedding.cache_dir,
            threads=settings.embedding.threads, batch_size=r.batch_size)
    stage = RerankStage(reranker, enabled=enabled, candidates=max(args.candidates, r.top_n),
                        top_n=r.top_n, include_header=r.include_header,
                        min_score=g.min_rerank_score, min_sources=g.min_sources,
                        headnote=args.headnote, headnote_penalty=r.headnote_penalty)
    if enabled and not args.fake and model_name != r.model:
        print(f"note: gate threshold {g.min_rerank_score} belongs to {r.model}; "
              f"its verdict for {model_name} is not calibrated")

    retriever = HybridRetriever.from_settings(settings, variant=args.variant, fake=args.fake)
    try:
        exclude = ("preamble",) if args.headnote == "drop" else ()
        filters = SearchFilters(args.year_from, args.year_to, exclude_methods=exclude)
        hits = retriever.search(args.query, filters=filters)
    finally:
        retriever.client.close()
    result = stage.run(args.query, hits.candidates)

    verdict = {True: "CONFIDENT", False: "ABSTAIN", None: "gate n/a"}[result.confident]
    print(f"[{hits.mode} -> {result.model or 'no rerank'}] {retriever.collection} | "
          f"retrieved {len(hits.candidates)} | scored {result.n_scored} | "
          f"search {hits.timings_ms.get('search', 0):.0f} ms | "
          f"rerank {result.timings_ms.get('rerank', 0):.0f} ms | "
          f"best {result.best_score if result.best_score is None else round(result.best_score, 3)}"
          f" | {verdict}{'' if result.abstain_reason is None else ' ' + result.abstain_reason}"
          f" (threshold {stage.min_score}, min_sources {stage.min_sources},"
          f" headnote {stage.headnote})")
    print(format_result(result) or "(no passages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
