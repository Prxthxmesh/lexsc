"""Query -> candidate chunks from Qdrant: dense, BM25, or both fused with RRF (Phase 5, +6).

Three modes (settings.retrieval.mode, overridable per call - the Phase 6 ablation axis):

    dense_only   one vector search on "dense" (cosine)              -> meaning, paraphrase
    sparse_only  one search on "bm25" (IDF applied by Qdrant)        -> exact tokens: "498A"
    hybrid       both as PREFETCHES (prefetch_limit each), fused by Reciprocal Rank Fusion
                 in ONE Query API call, top_k kept                   -> both

RRF scores a point by sum over branches of 1 / (k + rank_in_branch). Only RANKS matter, so
cosine similarities (~0.5-0.9) and BM25 scores (unbounded) never have to be normalised
against each other. Consequence: fused scores are small numbers with no meaning as
"confidence"; only rerank.py's cross-encoder score feeds the gate.

Filters are applied INSIDE each prefetch (filterable search), not after it: a year filter
still returns prefetch_limit matching candidates instead of 50 candidates minus the
non-matching ones.

Phase 6 additions (defaults = Phase 5 behaviour):
- SearchFilters.exclude_methods: must_not on payload "method"; ("preamble",) drops headnote
  chunks at search time (D5.10 "drop" policy). Wants a keyword payload index on "method".
- rrf_k: None keeps Qdrant's default RRF (FusionQuery); an int sends RrfQuery(Rrf(k=...)),
  score = sum 1 / (k + rank). Small k sharpens the advantage of top ranks; large k flattens it.
- stable_order(): results sorted by (score desc, point id) so tied RRF scores come back in the
  same order on every call (D6.6).

CLI (one query, quick look):
    uv run python -m lexsc.retrieval.hybrid "dying declaration corroboration" \
        [--mode hybrid] [--variant paragraph] [--year-from 2022] [--year-to 2022] \
        [--judge "M. R. SHAH"] [--top-k 10] [--fake]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from qdrant_client import QdrantClient, models

from lexsc.ingest.index import VectorNames, open_client
from lexsc.ingest.metadata import name_key
from lexsc.retrieval.embed import DenseEmbedder, SparseEmbedder, load_embedders

if TYPE_CHECKING:
    from lexsc.config import Settings

logger = logging.getLogger(__name__)

Mode = Literal["dense_only", "sparse_only", "hybrid"]
MODES: tuple[Mode, ...] = ("dense_only", "sparse_only", "hybrid")


# ------------------------------------------------------------------------- filters


@dataclass(frozen=True)
class SearchFilters:
    """User-facing filters. `year` is the SCR volume year stored by the pipeline (the
    report the judgment appears in), which is close to but not always the decision year.

    judges: every listed judge must be on the bench. A full name ("M. R. SHAH",
    "M.R. Shah") matches the exact name key; a single word ("Shah") matches the surname
    key - looser, and it can match two different judges with the same surname.

    exclude_methods: chunk methods to leave out, e.g. ("preamble",) = no headnotes.
    """

    year_from: int | None = None
    year_to: int | None = None
    judges: tuple[str, ...] = ()
    exclude_methods: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.year_from is not None and self.year_to is not None
                and self.year_from > self.year_to):
            raise ValueError(f"year_from {self.year_from} > year_to {self.year_to}")

    def is_empty(self) -> bool:
        return (self.year_from is None and self.year_to is None and not self.judges
                and not self.exclude_methods)

    def to_qdrant(self) -> models.Filter | None:
        if self.is_empty():
            return None
        must: list[models.FieldCondition] = []
        if self.year_from is not None or self.year_to is not None:
            must.append(models.FieldCondition(
                key="year", range=models.Range(gte=self.year_from, lte=self.year_to)))
        for judge in self.judges:
            key = name_key(judge)  # "M. R. Shah" -> "M.R.SHAH"; "Shah" -> "SHAH"
            if not key:
                continue
            if "." in key:  # more than one token => a full name
                must.append(models.FieldCondition(
                    key="bench_keys", match=models.MatchValue(value=key)))
            else:
                must.append(models.FieldCondition(
                    key="bench_surnames", match=models.MatchValue(value=key)))
        must_not: list[models.FieldCondition] = []
        if self.exclude_methods:
            must_not.append(models.FieldCondition(
                key="method", match=models.MatchAny(any=list(self.exclude_methods))))
        if not must and not must_not:
            return None
        return models.Filter(must=must or None, must_not=must_not or None)


# ------------------------------------------------------------------------- results


@dataclass(frozen=True)
class Candidate:
    """One retrieved chunk. The full payload is kept: the reranker needs header + text,
    the LLM prompt needs title/citation/paragraphs, the eval needs doc_id."""

    rank: int  # 1-based, in this retriever's order
    score: float  # cosine | BM25 | RRF depending on mode: compare only within one mode
    point_id: str
    payload: dict[str, Any]

    @property
    def doc_id(self) -> str:
        return self.payload["doc_id"]

    @property
    def text(self) -> str:
        return self.payload["text"]

    @property
    def header(self) -> str:
        return self.payload.get("header") or ""

    @property
    def paragraphs(self) -> str:
        """'paras 11-13' / 'para 4' for pinpoint citations; otherwise the chunk method."""
        start, end = self.payload.get("para_start"), self.payload.get("para_end")
        if start is None:
            return self.payload.get("method") or "chunk"
        return f"para {start}" if start == end or end is None else f"paras {start}-{end}"

    @classmethod
    def from_point(cls, point: Any, rank: int) -> Candidate:
        return cls(rank=rank, score=float(point.score), point_id=str(point.id),
                   payload=dict(point.payload or {}))


@dataclass
class SearchResult:
    query: str
    mode: Mode
    candidates: list[Candidate]
    timings_ms: dict[str, float] = field(default_factory=dict)  # embed / search
    notes: list[str] = field(default_factory=list)  # e.g. "sparse query empty -> dense only"


# ----------------------------------------------------------------------- retriever


def stable_order(points: Sequence[Any]) -> list[Any]:
    """Score descending, ties broken by point id (D6.6).

    RRF fuses RANKS, so a point ranked (3 dense, 7 BM25) and one ranked (7, 3) get exactly the
    same score; Qdrant returns such ties in a call-dependent order. Measured on the golden set:
    hybrid nDCG@10 varied 0.8877-0.8931 across 5 identical runs. Sorting here makes every call
    return the same order, so reranking (which takes the first `candidates`) and the eval are
    reproducible. Python's sort is stable, so already-distinct scores keep Qdrant's order.
    """
    return sorted(points, key=lambda p: (-float(p.score), str(p.id)))



class HybridRetriever:
    """Embeds the query and runs one Qdrant Query API call. Every dependency is injected,
    so tests use hashing embedders and QdrantClient(':memory:')."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        *,
        names: VectorNames | None = None,
        mode: Mode = "hybrid",
        prefetch_limit: int = 50,
        top_k: int = 50,
        rrf_k: int | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        if top_k > prefetch_limit:
            raise ValueError("top_k must be <= prefetch_limit")
        if rrf_k is not None and rrf_k < 1:
            raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
        self.client = client
        self.collection = collection
        self.dense = dense
        self.sparse = sparse
        self.names = names or VectorNames()
        self.mode = mode
        self.prefetch_limit = prefetch_limit
        self.top_k = top_k
        self.rrf_k = rrf_k

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client: QdrantClient | None = None,
        variant: str | None = None,
        fake: bool = False,
        rrf_k: int | None = None,
    ) -> HybridRetriever:
        q, r = settings.qdrant, settings.retrieval
        dense, sparse = load_embedders(settings.embedding, fake=fake)
        collection = q.collection_for(variant or q.variant) + ("_fake" if fake else "")
        return cls(
            client or open_client(settings), collection, dense, sparse,
            names=VectorNames(q.dense_vector_name, q.sparse_vector_name),
            mode=r.mode, prefetch_limit=r.prefetch_limit, top_k=r.top_k, rrf_k=rrf_k,
        )

    def search(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        mode: Mode | None = None,
        top_k: int | None = None,
    ) -> SearchResult:
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        top_k = min(top_k or self.top_k, self.prefetch_limit)
        qfilter = filters.to_qdrant() if filters else None
        result = SearchResult(query=query, mode=mode, candidates=[])

        t0 = time.perf_counter()
        dense_vec = self.dense.embed_query(query) if mode != "sparse_only" else None
        sparse_vec = self.sparse.embed_query(query) if mode != "dense_only" else None
        result.timings_ms["embed"] = (time.perf_counter() - t0) * 1000

        if sparse_vec is not None and len(sparse_vec) == 0:
            # e.g. "what is the law?" = only stopwords: BM25 has nothing to match.
            if mode == "sparse_only":
                result.notes.append("sparse query has no terms -> no results")
                return result
            result.notes.append("sparse query has no terms -> dense only")
            mode = result.mode = "dense_only"
            dense_vec = self.dense.embed_query(query) if dense_vec is None else dense_vec

        t1 = time.perf_counter()
        if mode == "dense_only":
            response = self.client.query_points(
                collection_name=self.collection, query=dense_vec.tolist(),
                using=self.names.dense, query_filter=qfilter, limit=top_k, with_payload=True,
            )
        elif mode == "sparse_only":
            response = self.client.query_points(
                collection_name=self.collection, query=self._sparse(sparse_vec),
                using=self.names.sparse, query_filter=qfilter, limit=top_k, with_payload=True,
            )
        else:
            response = self.client.query_points(
                collection_name=self.collection,
                prefetch=[
                    models.Prefetch(query=dense_vec.tolist(), using=self.names.dense,
                                    filter=qfilter, limit=self.prefetch_limit),
                    models.Prefetch(query=self._sparse(sparse_vec), using=self.names.sparse,
                                    filter=qfilter, limit=self.prefetch_limit),
                ],
                query=self.fusion_query(),
                limit=top_k,
                with_payload=True,
            )
        result.timings_ms["search"] = (time.perf_counter() - t1) * 1000
        result.candidates = [
            Candidate.from_point(p, i) for i, p in enumerate(stable_order(response.points), 1)
        ]
        return result

    def fusion_query(self) -> models.FusionQuery | models.RrfQuery:
        """Qdrant's default RRF, or RRF with an explicit k (Qdrant >= 1.16 server)."""
        if self.rrf_k is None:
            return models.FusionQuery(fusion=models.Fusion.RRF)
        return models.RrfQuery(rrf=models.Rrf(k=self.rrf_k))

    @staticmethod
    def _sparse(vec: Any) -> models.SparseVector:
        return models.SparseVector(indices=vec.indices, values=vec.values)


# ----------------------------------------------------------------------------- CLI


def format_candidates(candidates: Sequence[Candidate], *, width: int = 110) -> str:
    lines = []
    for c in candidates:
        p = c.payload
        title = (p.get("title") or c.doc_id)[:70]
        snippet = " ".join(c.text.split())[: width - 10]
        lines.append(f"{c.rank:>3}. {c.score:8.4f}  {title} | {p.get('citation') or '-'} | "
                     f"{c.paragraphs} | {c.doc_id}#{p.get('chunk_index')}")
        lines.append(f"       {snippet}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from lexsc.config import settings
    from lexsc.logging_setup import setup_logging

    parser = argparse.ArgumentParser(description="Hybrid retrieval: one query.")
    parser.add_argument("query")
    parser.add_argument("--mode", choices=MODES, default=settings.retrieval.mode)
    parser.add_argument("--variant", default=settings.qdrant.variant)
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)
    parser.add_argument("--judge", action="append", default=[], help="repeatable")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--fake", action="store_true", help="hashing embedders, *_fake coll.")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)
    setup_logging(args.log_level, settings.log.json_logs)
    sys.stdout.reconfigure(encoding="utf-8")

    retriever = HybridRetriever.from_settings(settings, variant=args.variant, fake=args.fake)
    where = settings.qdrant.url or f"embedded store {settings.qdrant.path}"
    if not retriever.client.collection_exists(retriever.collection):
        existing = sorted(c.name for c in retriever.client.get_collections().collections)
        retriever.client.close()
        print(f"collection {retriever.collection!r} not found in {where}.\n"
              f"existing: {existing or 'none'}\n"
              f"(server vs embedded is chosen by qdrant.url / LEXSC_QDRANT__URL)")
        return 2
    try:
        filters = SearchFilters(args.year_from, args.year_to, tuple(args.judge))
        result = retriever.search(args.query, filters=filters, mode=args.mode,
                                  top_k=args.top_k)
    finally:
        retriever.client.close()
    print(f"[{result.mode}] {retriever.collection} | filter={filters.to_qdrant() is not None}"
          f" | embed {result.timings_ms.get('embed', 0):.0f} ms"
          f" | search {result.timings_ms.get('search', 0):.0f} ms"
          + (f" | {'; '.join(result.notes)}" if result.notes else ""))
    print(format_candidates(result.candidates) or "(no results)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
