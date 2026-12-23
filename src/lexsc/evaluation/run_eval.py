"""Run experiment suites over the golden set and write dated reports (Phase 6 I/O shell).

    uv run python -m lexsc.evaluation.run_eval run --suite rerankers [--suite candidates]
        [--only r-none r-minilm] [--repeats 3] [--warmup 3] [--pause-s 0] [--limit 5] [--fake]
    uv run python -m lexsc.evaluation.run_eval pool --suite ablation --suite rerankers
    uv run python -m lexsc.evaluation.run_eval apply eval/drafts/pool.md [--dry-run]
    uv run python -m lexsc.evaluation.run_eval answers [--limit 5] [--no-judge] [--force]
        [--labels eval/drafts/<stamp>_judge_labels.md] [--label-n 40]

run    one report pair per suite: eval/reports/<YYYY-MM-DD_HHMM>_<suite>.{json,md}. The JSON
       keeps per-question scores, rankings and sources, so tables can be re-derived later.
pool   runs the suites once (no timing) and writes a judging sheet: for every question, the
       union of each system's top-10 docs that are not yet judged (TREC-style pooling).
apply  reads your marks from that sheet ([r] relevant, [n] not relevant, [ ] skip) and
       updates eval/golden_set.jsonl (atomic write, validated, fingerprint printed).
answers (Phase 7) runs the PRODUCTION configuration (settings, not a suite spec) end to end:
       retrieve -> rerank -> gate -> generate -> verify -> judge, and writes
       eval/reports/<stamp>_answers.{md,json} plus a judge-validation sheet in eval/drafts/.
       A pessimistic token estimate is checked against llm/judge tokens_per_day first
       (--force overrides; cache hits make real use lower). --labels adds human-vs-judge
       agreement; verdicts are cached, so a re-run with labels costs no tokens.

Provenance: every report's meta stamps git sha, golden fingerprint AND, per chunk variant
used, a chunk fingerprint (sha256 of the variant's JSONL files), the chunk count and the
chunker_version found IN the data. A count that differs from the collection's point count is
flagged: the index is stale. Phase 6 (chunker v2) and Phase 7 (v3) reports share the golden
fingerprint, so this is what keeps them from being compared as like for like (D6.1).

Timing protocol: models load once; each spec first answers `warmup` questions untimed (ONNX
sessions allocate buffers on the first call), then every question `repeats` times. Stage times
come from the retriever (embed, search) and the rerank stage; `total` is wall time around both.
--pause-s sleeps between questions: task P5, the ONNX thread-spinning hypothesis (D5.12).

Everything this module touches is injected into Runner, so tests drive it with hashing
embedders, OverlapReranker and QdrantClient(':memory:').
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lexsc.evaluation.calibrate import CalibrationReport, GateSample, calibrate
from lexsc.evaluation.experiments import ExperimentSpec, get_suite
from lexsc.evaluation.golden import (
    GoldenQuestion,
    coverage_problems,
    dump_golden,
    golden_fingerprint,
    load_golden,
    unknown_doc_ids,
)
from lexsc.evaluation.metrics import latency_summary, score_query, summarize
from lexsc.evaluation.report import (
    ExperimentResult,
    first_row_refs,
    previous_row_refs,
    render_report,
)
from lexsc.ingest.index import VectorNames
from lexsc.retrieval.hybrid import Candidate, HybridRetriever, SearchFilters
from lexsc.retrieval.rerank import Reranker, RerankResult, RerankStage, is_headnote

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from lexsc.config import Settings
    from lexsc.retrieval.embed import DenseEmbedder, SparseEmbedder

HEADNOTE_METHODS = ("preamble",)
POOL_DEPTH = 10


# =========================================================================== pure helpers
def doc_ranking(search_candidates: Sequence[Candidate], rr: RerankResult) -> list[str]:
    """Chunk-level ranking for the metrics: reranked pool first, then the rest of top_k in
    retrieval order. Without a reranker `rr.ranked` is the pool in retrieval order, so this
    is plain retrieval order. Metrics dedupe to docs themselves."""
    scored = {p.candidate.point_id for p in rr.ranked}
    head = [p.candidate.doc_id for p in rr.ranked]
    tail = [c.doc_id for c in search_candidates if c.point_id not in scored]
    return head + tail


def search_filters(q: GoldenQuestion, spec: ExperimentSpec) -> SearchFilters:
    f = q.filters
    return SearchFilters(
        year_from=f.year_from if f else None,
        year_to=f.year_to if f else None,
        judges=tuple(f.judges) if f else (),
        exclude_methods=HEADNOTE_METHODS if spec.headnote == "drop" else (),
    )


def chunk_fingerprints(chunks_dir: Path, variants: Iterable[str]) -> dict[str, dict]:
    """variant -> {"fp", "chunks", "chunker_version"} for <chunks_dir>/<variant>/year=*.jsonl.

    fp = first 12 hex of sha256 over (file name + raw bytes) of every year file, in name
    order: any re-chunk, header change or new year changes it. chunker_version is read from
    the DATA (each file's first record), not from the code, because the index is built from
    files that may predate the current chunk.py. Missing variant -> fp "missing".
    """
    out: dict[str, dict] = {}
    for variant in sorted(set(variants)):
        files = sorted((chunks_dir / variant).glob("year=*.jsonl"))
        digest, n, versions = hashlib.sha256(), 0, set()
        for path in files:
            digest.update(path.name.encode())
            with path.open("rb") as fh:
                for i, line in enumerate(fh):
                    digest.update(line)
                    n += bool(line.strip())
                    if i == 0 and line.strip():
                        versions.add(json.loads(line).get("chunker_version"))
        out[variant] = {
            "fp": digest.hexdigest()[:12] if files else "missing",
            "chunks": n,
            "chunker_version": sorted(v for v in versions if v is not None),
        }
    return out


def format_chunk_meta(prints: dict[str, dict], points: dict[str, int | None]) -> str:
    """One meta line. `points` = variant -> points in its collection (None = unknown)."""
    parts = []
    for variant, info in prints.items():
        versions = "/".join(f"v{v}" for v in info["chunker_version"]) or "v?"
        part = f"{variant} {versions} fp={info['fp']} ({info['chunks']:,} chunks)"
        have = points.get(variant)
        if have is not None and have != info["chunks"]:
            part += f" STALE INDEX: collection has {have:,} points"
        parts.append(part)
    return "; ".join(parts)


def stage_policy(spec: ExperimentSpec) -> str:
    """ "drop" happens in the search filter; the rerank stage then behaves like "keep"."""
    return "keep" if spec.headnote == "drop" else spec.headnote


def first_chunks(candidates: Sequence[Candidate], ranking: Sequence[str]) -> dict[str, dict]:
    """doc_id -> a short preview of its best-placed chunk (for pooling sheets)."""
    by_doc: dict[str, Candidate] = {}
    for c in candidates:
        by_doc.setdefault(c.doc_id, c)
    out: dict[str, dict] = {}
    for doc in ranking:
        if doc in by_doc and doc not in out:
            c = by_doc[doc]
            out[doc] = {
                "title": c.payload.get("title") or "?",
                "where": c.paragraphs,
                "headnote": is_headnote(c),
                "text": " ".join(c.text.split())[:400],
            }
    return out


# --------------------------------------------------------------------------- pooling
_POOL_Q = re.compile(r"^## (\S+)")
_POOL_DOC = re.compile(r"^- \[([rnRN ])\] (\S+)")


def build_pool(
    questions: Sequence[GoldenQuestion],
    details: dict[str, dict[str, dict]],
    depth: int = POOL_DEPTH,
) -> str:
    """Judging sheet: per question, unjudged docs in any system's top-`depth`."""
    lines = [
        "# Pooling sheet",
        "",
        "Mark each doc: [r] relevant, [n] not relevant, leave [ ] to skip. Then run:",
        "`uv run python -m lexsc.evaluation.run_eval apply <this file>`",
        "",
    ]
    total = 0
    for q in questions:
        seen: dict[str, list[str]] = {}
        preview: dict[str, dict] = {}
        for spec_name, per_q in details.items():
            d = per_q.get(q.id)
            if d is None:
                continue
            for rank, doc in enumerate(_dedupe(d["ranking"])[:depth], 1):
                seen.setdefault(doc, []).append(f"{spec_name}#{rank}")
                if doc not in preview and doc in d["previews"]:
                    preview[doc] = d["previews"][doc]
        new = [doc for doc in seen if doc not in q.judged_doc_ids]
        if not new:
            continue
        total += len(new)
        tag = "" if q.answerable or q.category == "unanswerable" else ", UNANSWERABLE"
        lines += [f"## {q.id} ({q.category}{tag})", ""]
        lines.append(f"**Q:** {q.question}")
        if q.answer_keypoints:
            lines.append("**Key points:** " + "; ".join(q.answer_keypoints))
        lines.append("**Already relevant:** " + (", ".join(q.relevant_doc_ids) or "none"))
        lines.append("")
        for doc in sorted(new, key=lambda d: (-len(seen[d]), d)):
            p = preview.get(doc, {})
            tag = " (headnote)" if p.get("headnote") else ""
            lines.append(
                f"- [ ] {doc} | {p.get('title', '?')} | {p.get('where', '?')}{tag} | "
                f"seen by {len(seen[doc])}: {', '.join(seen[doc][:4])}"
            )
            if p.get("text"):
                lines.append(f"  > {p['text']}")
        lines.append("")
    lines.insert(4, f"{total} unjudged docs across {len(questions)} questions.")
    return "\n".join(lines) + "\n"


def parse_judgments(text: str) -> dict[str, dict[str, str]]:
    """qid -> doc_id -> 'r' | 'n' from a marked-up pooling sheet ([ ] lines are ignored)."""
    out: dict[str, dict[str, str]] = {}
    qid: str | None = None
    for line in text.splitlines():
        if m := _POOL_Q.match(line):
            qid = m.group(1)
            continue
        if (m := _POOL_DOC.match(line)) and qid is not None and m.group(1).strip():
            out.setdefault(qid, {})[m.group(2)] = m.group(1).lower()
    return out


def apply_judgments(
    questions: Sequence[GoldenQuestion], judgments: dict[str, dict[str, str]]
) -> tuple[list[GoldenQuestion], list[str]]:
    """New (re-validated) questions + a log. Never flips an unanswerable question: a doc
    marked relevant for one is reported for a manual edit (it needs key points too)."""
    log: list[str] = []
    known = {q.id for q in questions}
    log += [f"unknown question id {qid!r} in sheet" for qid in judgments if qid not in known]
    out: list[GoldenQuestion] = []
    for q in questions:
        marks = judgments.get(q.id, {})
        rel, non = list(q.relevant_doc_ids), list(q.nonrelevant_doc_ids)
        for doc, mark in marks.items():
            if mark == "r" and not q.answerable:
                log.append(
                    f"{q.id}: {doc} marked relevant but the question is unanswerable "
                    "-> edit it by hand (answerable, key points)"
                )
            elif mark == "r" and doc in non or mark == "n" and doc in rel:
                log.append(f"{q.id}: {doc} conflicts with an earlier judgment -> skipped")
            elif mark == "r" and doc not in rel:
                rel.append(doc)
                log.append(f"{q.id}: + relevant {doc}")
            elif mark == "n" and doc not in non:
                non.append(doc)
        data = q.model_dump(mode="json")
        data.update(relevant_doc_ids=rel, nonrelevant_doc_ids=non)
        out.append(GoldenQuestion.model_validate(data))
    return out, log


def _dedupe(ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(ids))


# =========================================================================== runner
@dataclass
class SpecRun:
    result: ExperimentResult
    details: dict[str, dict] = field(default_factory=dict)  # qid -> ranking/sources/...
    calibration: CalibrationReport | None = None


class Runner:
    """Runs specs over questions. All dependencies injected; nothing reads global state."""

    def __init__(
        self,
        settings: Settings,
        client: QdrantClient,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        reranker_factory: Callable[[str], Reranker],
        *,
        collection_suffix: str = "",
        ks: Sequence[int] = (5, 10),
        log: Callable[[str], None] = print,
    ) -> None:
        self.settings = settings
        self.client = client
        self.dense = dense
        self.sparse = sparse
        self.reranker_factory = reranker_factory
        self.suffix = collection_suffix
        self.ks = tuple(ks)
        self.log = log
        self._rerankers: dict[str, Reranker] = {}

    # ---------------------------------------------------------------- building blocks
    def collection(self, spec: ExperimentSpec) -> str:
        return self.settings.qdrant.collection_for(spec.variant) + self.suffix

    def reranker(self, name: str) -> Reranker:
        if name not in self._rerankers:  # load once, keep for the whole run
            started = time.perf_counter()
            self._rerankers[name] = self.reranker_factory(name)
            self.log(f"  loaded reranker {name} in {time.perf_counter() - started:.1f}s")
        return self._rerankers[name]

    def retriever(self, spec: ExperimentSpec) -> HybridRetriever:
        q = self.settings.qdrant
        dense = self.dense if spec.query_instruction else self.dense.with_instruction("")
        return HybridRetriever(
            self.client,
            self.collection(spec),
            dense,
            self.sparse,
            names=VectorNames(q.dense_vector_name, q.sparse_vector_name),
            mode=spec.mode,
            prefetch_limit=spec.prefetch_limit,
            top_k=spec.top_k,
            rrf_k=spec.rrf_k,
        )

    def stage(self, spec: ExperimentSpec) -> RerankStage:
        g = self.settings.gate
        return RerankStage(
            self.reranker(spec.reranker) if spec.reranker else None,
            enabled=spec.reranker is not None,
            candidates=spec.candidates,
            top_n=spec.top_n,
            include_header=self.settings.rerank.include_header,
            min_score=g.min_rerank_score,
            min_sources=g.min_sources,
            headnote=stage_policy(spec),  # type: ignore[arg-type]
            headnote_penalty=spec.headnote_penalty,
        )

    def ensure_method_index(self, collection: str) -> None:
        """'drop' filters on payload 'method'; a keyword index lets Qdrant plan it."""
        from qdrant_client import models

        schema = self.client.get_collection(collection).payload_schema or {}
        if "method" not in schema:
            self.log(f"  creating payload index 'method' on {collection}")
            self.client.create_payload_index(
                collection,
                field_name="method",
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

    # ---------------------------------------------------------------- one spec
    def run_spec(
        self,
        spec: ExperimentSpec,
        questions: Sequence[GoldenQuestion],
        *,
        repeats: int = 3,
        warmup: int = 3,
        pause_s: float = 0.0,
        timed: bool = True,
        budget: float = 0.10,
    ) -> SpecRun:
        if spec.headnote == "drop":
            self.ensure_method_index(self.collection(spec))
        retriever, stage = self.retriever(spec), self.stage(spec)

        def once(q: GoldenQuestion) -> tuple[Any, RerankResult, float]:
            t0 = time.perf_counter()
            hits = retriever.search(q.question, filters=search_filters(q, spec))
            rr = stage.run(q.question, hits.candidates)
            return hits, rr, (time.perf_counter() - t0) * 1000

        for q in questions[: warmup if timed else 0]:
            once(q)

        stages: dict[str, list[float]] = {"embed": [], "search": [], "rerank": [], "total": []}
        details: dict[str, dict] = {}
        notes: list[str] = []
        for rep in range(repeats if timed else 1):
            for q in questions:
                hits, rr, total_ms = once(q)
                stages["embed"].append(hits.timings_ms.get("embed", 0.0))
                stages["search"].append(hits.timings_ms.get("search", 0.0))
                if "rerank" in rr.timings_ms:
                    stages["rerank"].append(rr.timings_ms["rerank"])
                stages["total"].append(total_ms)
                ranking = doc_ranking(hits.candidates, rr)
                if rep == 0:
                    details[q.id] = {
                        "ranking": ranking,
                        "mode_used": hits.mode,
                        "notes": list(hits.notes),
                        "best_logit": rr.best_logit,
                        "confident": rr.confident,
                        "abstain_reason": rr.abstain_reason,
                        "sources": [
                            {
                                "doc_id": p.candidate.doc_id,
                                "where": p.candidate.paragraphs,
                                "headnote": is_headnote(p.candidate),
                                "logit": p.logit,
                                "adjusted_logit": p.adjusted_logit,
                            }
                            for p in rr.passages
                        ],
                        "previews": first_chunks(hits.candidates, _dedupe(ranking)[:POOL_DEPTH]),
                    }
                elif _dedupe(ranking)[:10] != _dedupe(details[q.id]["ranking"])[:10]:
                    notes.append(f"{q.id}: top-10 changed between repeats (non-deterministic)")
                if pause_s:
                    time.sleep(pause_s)

        return self._assemble(spec, questions, details, stages, sorted(set(notes)), budget)

    def _assemble(
        self,
        spec: ExperimentSpec,
        questions: Sequence[GoldenQuestion],
        details: dict[str, dict],
        stages: dict[str, list[float]],
        notes: list[str],
        budget: float,
    ) -> SpecRun:
        answerable = [q for q in questions if q.answerable]
        per_query = {
            q.id: score_query(details[q.id]["ranking"], q.relevant_doc_ids, ks=self.ks)
            for q in answerable
        }
        hits = {
            q.id: float(any(s["doc_id"] in q.relevant_doc_ids for s in details[q.id]["sources"]))
            for q in answerable
        }
        sources = [s for q in questions for s in details[q.id]["sources"]]
        headnote_share = sum(s["headnote"] for s in sources) / len(sources) if sources else None
        result = ExperimentResult(
            spec=spec,
            per_query=per_query,
            summary=summarize(list(per_query.values())) if per_query else {},
            latency={k: latency_summary(v) for k, v in stages.items() if v},
            best_logits={q.id: details[q.id]["best_logit"] for q in questions},
            source_hit=summarize([{"hit": v} for v in hits.values()])["hit"] if hits else None,
            headnote_share=headnote_share,
            notes=tuple(notes),
        )
        cal = None
        has_both = answerable and len(answerable) < len(questions)
        if spec.reranker is not None and has_both:
            samples = [
                GateSample(
                    q.id,
                    q.answerable,
                    details[q.id]["best_logit"],
                    bool(hits[q.id]) if q.answerable else None,
                )
                for q in questions
            ]
            cal = calibrate(
                samples, spec.label, budget, current_sigmoid=self.settings.gate.min_rerank_score
            )
        return SpecRun(result, details, cal)


# =========================================================================== I/O shell
def git_state() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return sha + (" (uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def preflight(
    runner: Runner,
    specs: Sequence[ExperimentSpec],
    questions: Sequence[GoldenQuestion],
    *,
    strict: bool,
) -> tuple[list[ExperimentSpec], dict[str, object]]:
    """Missing collections -> error (strict) or skip; golden doc ids must exist in the corpus."""
    client, counts, runnable = runner.client, {}, []
    for spec in specs:
        name = runner.collection(spec)
        if not client.collection_exists(name):
            msg = f"collection {name!r} missing (spec {spec.name})"
            if strict:
                raise SystemExit(msg)
            runner.log(f"  SKIP {msg}")
            continue
        counts[name] = client.get_collection(name).points_count
        runnable.append(spec)
    if runnable:
        coll = runner.collection(runnable[0])
        facet = client.facet(coll, key="doc_id", limit=100_000, exact=True)
        known = {str(h.value) for h in facet.hits}
        missing = unknown_doc_ids(questions, known)
        if missing:
            text = "; ".join(f"{qid}: {docs}" for qid, docs in missing.items())
            if strict:
                raise SystemExit(f"golden doc ids not in {coll}: {text}")
            runner.log(f"  WARN golden doc ids not in {coll}: {text}")
        counts["docs_in_" + coll] = len(known)
    return runnable, counts


def build_meta(
    settings: Settings,
    runner: Runner,
    questions: Sequence[GoldenQuestion],
    golden_all: Sequence[GoldenQuestion],
    golden_path: Path,
    counts: dict[str, object],
    args: argparse.Namespace,
    specs: Sequence[ExperimentSpec] = (),
) -> dict[str, object]:
    try:
        qdrant_version = runner.client.info().version
    except Exception:  # embedded store or older server: not essential
        qdrant_version = "unknown"
    n_ans = sum(q.answerable for q in questions)
    subset = (
        ""
        if len(questions) == len(golden_all)
        else f" | SUBSET: first {len(questions)} of {len(golden_all)} (--limit)"
    )
    e = settings.embedding
    variants = {spec.variant for spec in specs}
    prints = chunk_fingerprints(Path(settings.data.chunks_dir), variants)
    points = {}
    for spec in specs:
        value = counts.get(runner.collection(spec))
        points[spec.variant] = value if isinstance(value, int) else None
    r = settings.rerank
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git": git_state(),
        # fingerprint of the WHOLE file, so a --limit smoke run still names its golden set
        "golden": f"{golden_path} fp={golden_fingerprint(golden_all)} "
        f"({len(questions)} q run: {n_ans} answerable, {len(questions) - n_ans} unanswerable)"
        + subset,
        "qdrant": f"{settings.qdrant.url or settings.qdrant.path} v{qdrant_version}",
        "collections": ", ".join(f"{k}={v:,}" for k, v in counts.items()),
        "embedding": f"{e.dense_model} + {e.sparse_model}, threads={e.threads}",
        "timing": (f"warmup {args.warmup} q, repeats {args.repeats}, pause {args.pause_s}s"
                   if hasattr(args, "repeats") else "one pass (answers)"),
        "chunks": format_chunk_meta(prints, points) or "n/a",
        "gate_current": f"min_rerank_score={settings.gate.min_rerank_score} (sigmoid), "
        f"pool ranked[:top_n] incl. headnotes (D6.12), settings headnote={r.headnote}",
        "machine": f"{platform.platform()} | {platform.processor() or '?'} | "
        f"Python {platform.python_version()}",
    }


def to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float) and obj in (float("inf"), float("-inf")):
        return None
    return obj


def suite_refs(suite: str, results: Sequence[ExperimentResult]) -> dict[str, str | None]:
    if suite != "ablation":
        return first_row_refs(results)
    refs = previous_row_refs(results)
    names = {r.spec.name for r in results}
    if "a5-no-headers" in names and "a2-paragraph" in names:
        refs["a5-no-headers"] = "a2-paragraph"  # leave-one-out row (D6.2)
    return refs


def make_runner(settings: Settings, *, fake: bool) -> Runner:
    from lexsc.ingest.index import open_client
    from lexsc.retrieval.embed import load_embedders
    from lexsc.retrieval.rerank import FastEmbedReranker, OverlapReranker

    dense, sparse = load_embedders(settings.embedding, fake=fake)

    def factory(name: str) -> Reranker:
        if fake:
            return OverlapReranker()
        return FastEmbedReranker.load(
            name,
            cache_dir=Path(settings.embedding.cache_dir),
            threads=settings.embedding.threads,
            batch_size=settings.rerank.batch_size,
        )

    return Runner(
        settings,
        open_client(settings),
        dense,
        sparse,
        factory,
        collection_suffix="_fake" if fake else "",
        ks=tuple(settings.eval.k_values),
    )


def select_specs(suite: str, only: Sequence[str] | None) -> list[ExperimentSpec]:
    specs = list(get_suite(suite))
    if only:
        specs = [s for s in specs if s.name in set(only)]
    return specs


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    golden_all = load_golden(args.golden)
    questions = golden_all[: args.limit]
    for problem in coverage_problems(golden_all):  # the file, not the --limit subset
        print(f"WARNING golden coverage: {problem}")
    runner = make_runner(settings, fake=args.fake)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    try:
        for suite in args.suite:
            specs, counts = preflight(
                runner, select_specs(suite, args.only), questions, strict=not args.fake
            )
            meta = build_meta(
                settings, runner, questions, golden_all, Path(args.golden), counts, args, specs
            )
            runs: list[SpecRun] = []
            print(f"[{suite}] {len(specs)} specs x {len(questions)} questions")
            for spec in specs:
                started = time.perf_counter()
                run = runner.run_spec(
                    spec,
                    questions,
                    repeats=args.repeats,
                    warmup=args.warmup,
                    pause_s=args.pause_s,
                    budget=args.budget,
                )
                runs.append(run)
                s = run.result.summary
                head = " ".join(
                    f"{m}={s[m].mean:.3f}" for m in ("recall@10", "mrr", "ndcg@10") if m in s
                )
                total = run.result.latency.get("total")
                print(
                    f"  {spec.name:<18} {head} p50={total.p50 if total else 0:.0f}ms "
                    f"({time.perf_counter() - started:.0f}s)"
                )
            results = [r.result for r in runs]
            cals = [r.calibration for r in runs if r.calibration is not None]
            tag = "_fake" if args.fake else ""
            base = out_dir / f"{stamp}_{suite}{tag}"
            md = render_report(
                f"LexSC eval: {suite}",
                results,
                meta,
                refs=suite_refs(suite, results),
                calibration=cals,
            )
            base.with_suffix(".md").write_text(md, encoding="utf-8")
            payload = {
                "suite": suite,
                "meta": meta,
                "results": [to_jsonable(r) for r in results],
                "calibration": [to_jsonable(c) for c in cals],
                "details": {r.result.spec.name: to_jsonable(r.details) for r in runs},
            }
            base.with_suffix(".json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            print(f"  wrote {base}.md / .json")
    finally:
        runner.client.close()
    return 0


def production_spec(settings: Settings) -> ExperimentSpec:
    """The configuration a user query gets, as an ExperimentSpec (so Runner can build it)."""
    r, rt = settings.rerank, settings.retrieval
    return ExperimentSpec(
        name="production",
        label="production (settings.yaml)",
        reranker=r.model if r.enabled else None,
        candidates=r.candidates,
        top_n=r.top_n,
        top_k=rt.top_k,
        prefetch_limit=rt.prefetch_limit,
        mode=rt.mode,
        variant=settings.qdrant.variant,
        headnote=r.headnote,
        headnote_penalty=r.headnote_penalty,
        query_instruction=bool(settings.embedding.query_instruction),
    )


def budget_problems(estimate: dict[str, int], settings: Settings, *, judge: bool) -> list[str]:
    """Estimated tokens over a role's tokens_per_day -> one message per role."""
    problems = []
    roles = [("generation", settings.llm)] + ([("judge", settings.judge)] if judge else [])
    for role, cfg in roles:
        limit = cfg.tokens_per_day
        if limit is not None and estimate[role] > limit:
            problems.append(f"{role}: ~{estimate[role]:,} tokens estimated > tokens_per_day "
                            f"{limit:,} ({cfg.model})")
    return problems


def cmd_answers(args: argparse.Namespace, settings: Settings) -> int:
    from lexsc.evaluation.answers import (
        AnswerEvaluator,
        estimate_run_tokens,
        render_answers_report,
        summarize,
    )
    from lexsc.evaluation.judge import (
        Judge,
        agreement,
        judge_fingerprint,
        label_sheet,
        parse_labels,
        sample_for_labelling,
    )
    from lexsc.generation.generate import Generator

    golden_all = load_golden(args.golden)
    questions = golden_all[: args.limit]
    use_judge = settings.judge.enabled and not args.no_judge
    estimate = estimate_run_tokens(questions, judge=use_judge)
    print(f"token estimate (no cache hits): generation ~{estimate['generation']:,}, "
          f"judge ~{estimate['judge']:,}")
    if (problems := budget_problems(estimate, settings, judge=use_judge)) and not args.force:
        raise SystemExit("over the daily budget: " + "; ".join(problems)
                         + " -> use --limit, --no-judge, or --force (cache hits lower real use)")

    runner = make_runner(settings, fake=args.fake)
    spec = production_spec(settings)
    out_dir, sheet_dir = Path(args.out_dir), Path(args.sheet_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    try:
        specs, counts = preflight(runner, [spec], questions, strict=not args.fake)
        if not specs:
            raise SystemExit(f"collection for {spec.variant!r} missing")
        retriever, stage = runner.retriever(spec), runner.stage(spec)

        def retrieve(q: GoldenQuestion) -> tuple[RerankResult, dict[str, float]]:
            t0 = time.perf_counter()
            hits = retriever.search(q.question, filters=search_filters(q, spec))
            rr = stage.run(q.question, hits.candidates)
            total = (time.perf_counter() - t0) * 1000
            return rr, {**hits.timings_ms, **rr.timings_ms, "total": total}

        generator = Generator.from_settings(settings)
        judge = Judge.from_settings(settings) if use_judge else None
        print(f"[answers] {len(questions)} questions | {settings.llm.model}"
              f" | judge {settings.judge.model if judge else 'off'}")
        run = AnswerEvaluator(retrieve, generator, judge).run(questions)
        meta = build_meta(settings, runner, questions, golden_all, Path(args.golden), counts,
                          args, specs)
    finally:
        runner.client.close()

    g, j = settings.llm, settings.judge
    meta["generator"] = (f"{g.model} | prompt {generator.prompt.version} "
                         f"fp={generator.prompt_fp} | effort {g.reasoning_effort}, "
                         f"temperature {g.temperature}, max_tokens {g.max_tokens}")
    meta["judge"] = (f"{j.model} | prompt {j.prompt_version} "
                     f"fp={judge_fingerprint(judge.prompt)}" if judge else "off (--no-judge)")
    meta["pipeline"] = (f"{spec.mode} {spec.variant}, rerank {spec.reranker} "
                        f"{spec.candidates}->{spec.top_n}, headnote {spec.headnote}")

    judge_map = {pair.pair_id: verdict for pair, verdict in run.judged}
    agree = None
    if args.labels:
        human = parse_labels(Path(args.labels).read_text(encoding="utf-8-sig"))
        agree = agreement(human, judge_map)
        meta["labels"] = f"{args.labels} ({len(human)} labelled pairs)"
    summary = summarize(run.outcomes)
    tag = "_fake" if args.fake else ""
    base = out_dir / f"{stamp}_answers{tag}"
    base.with_suffix(".md").write_text(
        render_answers_report("LexSC eval: answers", summary, run.outcomes, meta, agree),
        encoding="utf-8",
    )
    payload = {"suite": "answers", "meta": meta, "summary": summary, "agreement": agree,
               **run.to_dict()}
    base.with_suffix(".json").write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"  wrote {base}.md / .json")
    if judge and run.judged and not args.labels:
        sheet_dir.mkdir(parents=True, exist_ok=True)
        sheet = sheet_dir / f"{stamp}_judge_labels{tag}.md"
        sheet.write_text(label_sheet(sample_for_labelling(run.judged, args.label_n)),
                         encoding="utf-8")
        print(f"  wrote {sheet} (label it, then re-run with --labels {sheet})")
    a = summary["abstention"]
    print(f"  correct abstention {a['correct_abstention']['k']}/{a['correct_abstention']['n']}"
          f" | false abstention {a['false_abstention']['k']}/{a['false_abstention']['n']}"
          f" | faithfulness {summary['judge']['faithfulness_mean']}"
          f" | generation ${summary['cost']['generation_usd']:.4f}"
          f" judge ${summary['cost']['judge_usd']:.4f}")
    return 0


def cmd_pool(args: argparse.Namespace, settings: Settings) -> int:
    questions = load_golden(args.golden)[: args.limit]
    runner = make_runner(settings, fake=args.fake)
    details: dict[str, dict[str, dict]] = {}
    try:
        for suite in args.suite:
            specs, _ = preflight(
                runner, select_specs(suite, args.only), questions, strict=not args.fake
            )
            for spec in specs:
                print(f"  pooling {spec.name}")
                run = runner.run_spec(spec, questions, timed=False)
                details[spec.name] = run.details
    finally:
        runner.client.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_pool(questions, details, depth=args.depth), encoding="utf-8")
    print(f"wrote {out}")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    questions = load_golden(args.golden)
    before = golden_fingerprint(questions)
    judgments = parse_judgments(Path(args.sheet).read_text(encoding="utf-8-sig"))
    updated, log = apply_judgments(questions, judgments)
    for line in log:
        print(line)
    n_marks = sum(len(v) for v in judgments.values())
    after = golden_fingerprint(updated)
    print(f"{n_marks} marks read; fingerprint {before} -> {after}")
    if args.dry_run or after == before:
        print("golden set not written" + (" (dry run)" if args.dry_run else " (no change)"))
        return 0
    dump_golden(updated, args.golden)
    print(f"wrote {args.golden}")
    return 0


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LexSC Phase 6 evaluation runner.")
    sub = p.add_subparsers(dest="cmd", required=True)
    golden = str(settings.eval.golden_set)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--suite", action="append", required=True)
        sp.add_argument("--only", nargs="*", help="experiment names within the suite(s)")
        sp.add_argument("--golden", default=golden)
        sp.add_argument("--limit", type=int, help="first N questions only (smoke runs)")
        sp.add_argument("--fake", action="store_true", help="hashing embedders, *_fake colls")

    r = sub.add_parser("run", help="run suites and write reports")
    common(r)
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--warmup", type=int, default=3)
    r.add_argument("--pause-s", type=float, default=0.0)
    r.add_argument("--budget", type=float, default=0.10, help="max false-abstain rate")
    r.add_argument("--out-dir", default=str(settings.eval.reports_dir))

    pl = sub.add_parser("pool", help="write a judging sheet from the suites' top-10s")
    common(pl)
    pl.add_argument("--depth", type=int, default=POOL_DEPTH)
    pl.add_argument("--out", default="eval/drafts/pool.md")

    ans = sub.add_parser("answers", help="Phase 7: generate + verify + judge on the golden set")
    ans.add_argument("--golden", default=golden)
    ans.add_argument("--limit", type=int, help="first N questions only (smoke runs)")
    ans.add_argument("--fake", action="store_true",
                     help="hashing embedders + *_fake collections (the LLMs stay real)")
    ans.add_argument("--no-judge", action="store_true", help="deterministic checks only")
    ans.add_argument("--force", action="store_true", help="ignore the daily token budget check")
    ans.add_argument("--labels", help="marked judge-validation sheet -> agreement in report")
    ans.add_argument("--label-n", type=int, default=40, help="pairs on the validation sheet")
    ans.add_argument("--out-dir", default=str(settings.eval.reports_dir))
    ans.add_argument("--sheet-dir", default="eval/drafts")

    a = sub.add_parser("apply", help="apply [r]/[n] marks from a judging sheet")
    a.add_argument("sheet")
    a.add_argument("--golden", default=golden)
    a.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    from lexsc.config import settings
    from lexsc.logging_setup import setup_logging

    args = build_parser(settings).parse_args(argv)
    setup_logging("WARNING", settings.log.json_logs)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if args.cmd == "apply":
        return cmd_apply(args)
    if args.cmd == "pool":
        return cmd_pool(args, settings)
    if args.cmd == "answers":
        return cmd_answers(args, settings)
    return cmd_run(args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
