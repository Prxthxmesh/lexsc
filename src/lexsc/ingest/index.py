"""Chunks JSONL -> Qdrant collection with dense + BM25 vectors (Phase 5).

Input : <data.chunks_dir>/<variant>/year=YYYY.jsonl   (pipeline.py, one record per chunk)
Cache : <data.embeddings_dir>/<variant>/year=YYYY/<doc_id>.npz   (dense vectors only)
Output: Qdrant collection <collection_prefix>_<variant>, one point per chunk:
          id      = chunk_id (uuid5 from pipeline.py: deterministic -> re-runs overwrite)
          vectors = {"dense": 768-d cosine, "bm25": sparse, IDF applied by Qdrant}
          payload = the whole JSONL record + embed_key + bench_keys + bench_surnames

Three properties this module guarantees:

1. RESUMABLE + IDEMPOTENT at document level. Every point stores
   embed_key = sha256(dense model | sparse model | exact embedded text). A doc is
   up to date iff its set of embed_keys in Qdrant == the set from the JSONL. Anything else
   (new doc, changed text/header/model, a run that crashed half-way through a doc, stale
   higher chunk indices) => delete all points with that doc_id, then upsert. Re-running
   after an interruption therefore redoes at most one doc.
2. EMBED ONCE. Dense vectors are cached per doc as .npz (keys + float32 matrix, no pickle),
   keyed by embed_key. Recreating a collection or changing payload indexes costs minutes,
   not hours. The cache is portable: vectors computed on a Kaggle GPU with
   `--embed-only` drop into the same slots. BM25 is fast, so it is never cached.
3. NO SILENT 27-HOUR CPU RUN. `--require-cache` stops at the first doc whose vectors are
   missing instead of embedding them on the laptop.

Modes (Qdrant server vs embedded) come from settings.qdrant.url. Embedded mode is for tests
and small runs only: qdrant-client's local mode is a brute-force Python store.

CLI:
    uv run python -m lexsc.ingest.index [--variant paragraph] [--years 2022 2023]
        [--doc-ids FILE] [--embed-only] [--require-cache] [--recreate]
        [--fake-embeddings] [--limit N] [--log-level INFO]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from qdrant_client import QdrantClient, models

from lexsc.ingest.chunk import embed_text
from lexsc.ingest.metadata import name_key
from lexsc.retrieval.embed import (
    DenseEmbedder,
    SparseEmbedder,
    SparseVector,
    load_embedders,
)

if TYPE_CHECKING:
    from lexsc.config import Settings

logger = logging.getLogger(__name__)

# Payload fields Qdrant indexes for filtering. Without an index, a filtered search still
# works but has to check the payload of every candidate; with one, the filter is applied
# inside the vector search (filterable HNSW).
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "year": models.PayloadSchemaType.INTEGER,  # range filter: year_from..year_to
    "doc_id": models.PayloadSchemaType.KEYWORD,  # delete-by-doc, per-doc lookups
    "bench_keys": models.PayloadSchemaType.KEYWORD,  # "M.R.SHAH" (exact, best-effort)
    "bench_surnames": models.PayloadSchemaType.KEYWORD,  # "SHAH" (looser fallback)
}

SCROLL_PAGE = 1000  # points per scroll request when reading the index state


class CacheMissError(RuntimeError):
    """--require-cache and a doc has chunks without cached dense vectors."""


# --------------------------------------------------------------------------- keys


def embed_key(dense_model: str, sparse_model: str, text: str) -> str:
    """Identity of one chunk's vectors: same models + same text => same vectors.

    A separator that cannot appear in a model name keeps ("ab", "c") != ("a", "bc").
    """
    payload = f"{dense_model}\x1f{sparse_model}\x1f{text}".encode()
    return hashlib.sha256(payload).hexdigest()


def bench_fields(bench: Sequence[str] | None) -> dict[str, list[str]]:
    """Filter keys from the bench list. Name formats differ across sources
    ("B. R. GAVAI" vs "BHUSHAN RAMKRISHNA GAVAI"), so exact keys miss some docs; the
    surname is a looser fallback (and can collide: two judges named KUMAR). Task P4
    (canonical judge key) will replace both."""
    names = [n for n in (bench or []) if n and n.strip()]
    keys = sorted({name_key(n) for n in names})
    surnames = sorted({k.rsplit(".", 1)[-1] for k in keys if k})
    return {"bench_keys": keys, "bench_surnames": surnames}


# ----------------------------------------------------------------------- reading


def chunks_path(chunks_dir: Path, variant: str, year: int) -> Path:
    return chunks_dir / variant / f"year={year}.jsonl"


def iter_docs(
    paths: Iterable[Path], doc_ids: frozenset[str] | None = None
) -> Iterator[tuple[str, list[dict]]]:
    """Stream (doc_id, records) groups. Holds ONE doc in memory, never a whole year.

    pipeline.py writes each doc's chunks contiguously; if that ever stops being true,
    grouping would silently split a doc in two (and the second half would delete the
    first). So a doc_id that re-appears after another doc is an error.
    """
    seen: set[str] = set()
    for path in paths:
        current: str | None = None
        group: list[dict] = []
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                doc_id = record["doc_id"]
                if doc_id != current:
                    if current is not None and group:
                        yield current, group
                    if doc_id in seen:
                        raise ValueError(f"{path}:{line_no}: doc {doc_id} is not contiguous")
                    seen.add(doc_id)
                    current, group = doc_id, []
                if doc_ids is None or doc_id in doc_ids:
                    group.append(record)
        if current is not None and group:
            yield current, group


def read_doc_ids(path: Path) -> frozenset[str]:
    """One doc_id per line; blank lines and '#' comments ignored.

    utf-8-sig: Windows PowerShell 5.1 `Set-Content -Encoding utf8` writes a BOM, which
    would otherwise glue itself to the first doc_id and make it silently not match.
    """
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return frozenset(s for line in lines if (s := line.strip()) and not s.startswith("#"))


# ------------------------------------------------------------------------- cache


class EmbeddingCache:
    """Per-doc dense vectors: <root>/<variant>/year=YYYY/<doc_id>.npz with arrays
    `keys` (unicode, one embed_key per row) and `vectors` (n, dim float32).

    .npz + allow_pickle=False: plain arrays only, so files are safe to load and identical
    on Linux (Kaggle) and Windows. Each file holds exactly the doc's CURRENT chunks;
    vectors for text that no longer exists are dropped on the next write.
    """

    def __init__(self, root: Path, variant: str) -> None:
        self.root = root
        self.variant = variant

    def path(self, year: int, doc_id: str) -> Path:
        return self.root / self.variant / f"year={year}" / f"{doc_id}.npz"

    def load(self, year: int, doc_id: str) -> dict[str, np.ndarray]:
        path = self.path(year, doc_id)
        if not path.is_file():
            return {}
        try:
            with np.load(path, allow_pickle=False) as data:
                return dict(zip(data["keys"].tolist(), data["vectors"], strict=True))
        except (OSError, ValueError, KeyError) as exc:  # truncated/corrupt => recompute
            logger.warning("unreadable cache %s (%s): ignoring it", path, exc)
            return {}

    def save(self, year: int, doc_id: str, keys: Sequence[str], vectors: np.ndarray) -> None:
        path = self.path(year, doc_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as f:  # file object => numpy won't append another ".npz"
            np.savez(f, keys=np.asarray(keys, dtype=str), vectors=vectors.astype(np.float32))
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written cache file


def dense_vectors(
    doc_id: str,
    year: int,
    keys: Sequence[str],
    texts: Sequence[str],
    dense: DenseEmbedder,
    cache: EmbeddingCache | None,
    *,
    require_cache: bool = False,
) -> tuple[np.ndarray, int]:
    """Vectors for one doc in chunk order, reusing the cache. Returns (vectors, n_misses)."""
    cached = cache.load(year, doc_id) if cache else {}
    missing = [i for i, k in enumerate(keys) if k not in cached]
    if missing and require_cache:
        raise CacheMissError(
            f"{doc_id}: {len(missing)}/{len(keys)} chunks have no cached vector "
            f"(run --embed-only on the GPU box, or drop --require-cache)"
        )
    if missing:
        fresh = dense.embed_passages([texts[i] for i in missing])
        cached.update(zip((keys[i] for i in missing), fresh, strict=True))
    vectors = np.stack([cached[k] for k in keys]).astype(np.float32, copy=False)
    if vectors.shape[1] != dense.dim:
        raise ValueError(f"{doc_id}: cached vectors are {vectors.shape[1]}-d, model is {dense.dim}")
    # Rewrite when something was embedded or the file holds vectors of vanished chunks.
    # set(keys): two identical chunk texts in one doc share one key (and one vector).
    if cache and (missing or len(cached) != len(set(keys))):
        cache.save(year, doc_id, keys, vectors)
    return vectors, len(missing)


# ------------------------------------------------------------------------ qdrant


@dataclass(frozen=True)
class VectorNames:
    dense: str = "dense"
    sparse: str = "bm25"


def open_client(settings: Settings) -> QdrantClient:
    q = settings.qdrant
    if q.use_server:
        key = q.api_key.get_secret_value() if q.api_key else None
        return QdrantClient(url=q.url, api_key=key, timeout=q.timeout_s)
    q.path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(q.path))  # embedded: one process at a time (file lock)


def ensure_collection(
    client: QdrantClient, name: str, *, dim: int, names: VectorNames, recreate: bool = False
) -> bool:
    """Create the collection if needed; refuse to write into an incompatible one.
    Returns True if it was (re)created."""
    if recreate and client.collection_exists(name):
        logger.warning("recreating collection %s (all points deleted)", name)
        client.delete_collection(name)
    if client.collection_exists(name):
        _check_schema(client, name, dim=dim, names=names)
        created = False
    else:
        client.create_collection(
            collection_name=name,
            vectors_config={
                names.dense: models.VectorParams(size=dim, distance=models.Distance.COSINE)
            },
            # modifier=IDF: Qdrant keeps document frequencies per collection and applies
            # IDF at query time. fastembed's BM25 vectors carry only the TF part.
            sparse_vectors_config={
                names.sparse: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        created = True
    if recreate and (left := client.count(name, exact=True).count):
        # Seen on Windows in embedded mode: delete_collection removes the folder with
        # ignore_errors=True, the still-open SQLite file survives, and create_collection
        # loads the old points again. Never trust a recreate: verify it, then purge.
        logger.warning("%s still holds %d points after recreate (embedded-mode file lock); "
                       "deleting them point by point", name, left)
        purge_points(client, name)
    for field_name, schema in PAYLOAD_INDEXES.items():  # idempotent on the server
        client.create_payload_index(name, field_name=field_name, field_schema=schema, wait=True)
    return created


def purge_points(client: QdrantClient, name: str) -> None:
    """Delete every point by id (works in embedded and server mode alike)."""
    while True:
        points, _ = client.scroll(collection_name=name, limit=SCROLL_PAGE,
                                  with_payload=False, with_vectors=False)
        if not points:
            return
        client.delete(collection_name=name,
                      points_selector=models.PointIdsList(points=[p.id for p in points]),
                      wait=True)


def _check_schema(client: QdrantClient, name: str, *, dim: int, names: VectorNames) -> None:
    params = client.get_collection(name).config.params
    vectors = params.vectors if isinstance(params.vectors, dict) else {}
    sparse = params.sparse_vectors or {}
    problems = []
    dense_cfg = vectors.get(names.dense)
    if dense_cfg is None:
        problems.append(f"no dense vector {names.dense!r}")
    else:
        if dense_cfg.size != dim:
            problems.append(f"dense size {dense_cfg.size} != {dim}")
        if dense_cfg.distance != models.Distance.COSINE:
            problems.append(f"dense distance {dense_cfg.distance}")
    sparse_cfg = sparse.get(names.sparse)
    if sparse_cfg is None:
        problems.append(f"no sparse vector {names.sparse!r}")
    elif sparse_cfg.modifier != models.Modifier.IDF:
        problems.append(f"sparse modifier {sparse_cfg.modifier} (need IDF)")
    if problems:
        raise ValueError(f"collection {name} is incompatible: {'; '.join(problems)}. "
                         "Re-run with --recreate (vectors come back from the cache).")


def indexed_state(client: QdrantClient, name: str) -> dict[str, frozenset[str]]:
    """{doc_id: embed_keys currently in Qdrant}. Payload only, no vectors: ~100k points
    are read in ~100 requests."""
    keys: dict[str, set[str]] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=name, limit=SCROLL_PAGE, offset=offset,
            with_payload=["doc_id", "embed_key"], with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            keys.setdefault(payload.get("doc_id", ""), set()).add(payload.get("embed_key", ""))
        if offset is None:
            return {doc: frozenset(ks) for doc, ks in keys.items()}


def delete_doc(client: QdrantClient, name: str, doc_id: str) -> None:
    client.delete(
        collection_name=name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
        ),
        wait=True,
    )


def build_points(
    records: Sequence[dict],
    keys: Sequence[str],
    dense: np.ndarray,
    sparse: Sequence[SparseVector],
    names: VectorNames,
) -> list[models.PointStruct]:
    points = []
    for record, key, dvec, svec in zip(records, keys, dense, sparse, strict=True):
        vector: dict[str, Any] = {names.dense: dvec.tolist()}
        if len(svec):  # all-stopword chunk => no BM25 vector at all (allowed per point)
            vector[names.sparse] = models.SparseVector(indices=svec.indices, values=svec.values)
        payload = {**record, "embed_key": key, **bench_fields(record.get("bench"))}
        points.append(models.PointStruct(id=record["chunk_id"], vector=vector, payload=payload))
    return points


# -------------------------------------------------------------------------- core


@dataclass
class IndexStats:
    docs_seen: int = 0
    docs_skipped: int = 0  # already up to date in Qdrant
    docs_written: int = 0  # (re)indexed, or embedded with --embed-only
    docs_failed: list[str] = field(default_factory=list)
    chunks_upserted: int = 0
    cache_hits: int = 0
    cache_misses: int = 0  # = chunks actually embedded by the dense model
    embed_s: float = 0.0
    upsert_s: float = 0.0
    years: Counter = field(default_factory=Counter)  # docs per year (subset sanity check)


def index_documents(
    docs: Iterable[tuple[str, list[dict]]],
    *,
    dense: DenseEmbedder,
    sparse: SparseEmbedder,
    client: QdrantClient | None,
    collection: str | None,
    cache: EmbeddingCache | None,
    names: VectorNames | None = None,
    upsert_batch_size: int = 64,
    require_cache: bool = False,
    max_consecutive_failures: int = 5,
    log_every: int = 25,
) -> IndexStats:
    """The whole loop, with every dependency injected (tests pass fakes + :memory:).

    client=None => embed-only: fill the cache, never touch Qdrant (the Kaggle run).
    """
    embed_only = client is None
    names = names or VectorNames()
    if not embed_only and not collection:
        raise ValueError("collection is required when a client is given")
    state = {} if embed_only else indexed_state(client, collection)
    stats = IndexStats()
    started = time.perf_counter()
    consecutive_failures = 0

    for doc_id, records in docs:
        stats.docs_seen += 1
        year = int(records[0]["year"])
        stats.years[year] += 1
        texts = [embed_text(r.get("header"), r["text"]) for r in records]
        keys = [embed_key(dense.model_name, sparse.model_name, t) for t in texts]

        if not embed_only and state.get(doc_id) == frozenset(keys):
            stats.docs_skipped += 1
            continue
        try:
            t0 = time.perf_counter()
            vectors, misses = dense_vectors(doc_id, year, keys, texts, dense, cache,
                                            require_cache=require_cache)
            stats.cache_misses += misses
            stats.cache_hits += len(keys) - misses
            if not embed_only:
                svecs = sparse.embed_passages(texts)
                stats.embed_s += time.perf_counter() - t0
                t1 = time.perf_counter()
                points = build_points(records, keys, vectors, svecs, names)
                # Delete first: chunk ids are index-based, so a doc that shrank would
                # otherwise keep its old higher-index points.
                if doc_id in state:  # new docs have nothing to delete: skip the request
                    delete_doc(client, collection, doc_id)
                for i in range(0, len(points), upsert_batch_size):
                    client.upsert(collection, points=points[i : i + upsert_batch_size], wait=True)
                stats.upsert_s += time.perf_counter() - t1
                stats.chunks_upserted += len(points)
            else:
                stats.embed_s += time.perf_counter() - t0
            stats.docs_written += 1
            consecutive_failures = 0
        except CacheMissError:
            raise  # a run-level decision, not a per-doc glitch
        except Exception as exc:
            logger.exception("failed to index %s", doc_id)
            stats.docs_failed.append(doc_id)
            consecutive_failures += 1
            if consecutive_failures >= max_consecutive_failures:
                # Same error N times in a row = systemic (server down, disk full): stop.
                raise RuntimeError(
                    f"{consecutive_failures} consecutive failures; aborting"
                ) from exc

        if stats.docs_written and stats.docs_written % log_every == 0:
            elapsed = time.perf_counter() - started
            logger.info("docs %d written / %d skipped | %d chunks embedded | %.0fs",
                        stats.docs_written, stats.docs_skipped, stats.cache_misses, elapsed)
    return stats


# --------------------------------------------------------------------------- CLI


def _summary(stats: IndexStats, client: QdrantClient | None, collection: str | None,
             requested: frozenset[str] | None, seen: set[str]) -> dict:
    report: dict[str, Any] = {
        "collection": collection,
        "docs_seen": stats.docs_seen,
        "docs_skipped": stats.docs_skipped,
        "docs_written": stats.docs_written,
        "docs_failed": stats.docs_failed,
        "chunks_upserted": stats.chunks_upserted,
        "cache_hits": stats.cache_hits,
        "cache_misses_embedded": stats.cache_misses,
        "embed_s": round(stats.embed_s, 1),
        "upsert_s": round(stats.upsert_s, 1),
        "docs_per_year": dict(sorted(stats.years.items())),
    }
    if requested is not None:
        report["requested_doc_ids_not_found"] = sorted(requested - seen)[:20]
    if client is not None and collection:
        report["points_in_collection"] = client.count(collection, exact=True).count
    return report


def main(argv: list[str] | None = None) -> int:
    from lexsc.config import settings
    from lexsc.logging_setup import setup_logging

    parser = argparse.ArgumentParser(description="Index chunk JSONL into Qdrant.")
    parser.add_argument("--variant", default=settings.qdrant.variant,
                        choices=["paragraph", "paragraph-noheader", "fixed"])
    parser.add_argument("--years", type=int, nargs="+", default=settings.data.years)
    parser.add_argument("--doc-ids", type=Path, help="file with one doc_id per line (subset)")
    parser.add_argument("--embed-only", action="store_true",
                        help="fill the embedding cache; do not touch Qdrant (GPU box)")
    parser.add_argument("--require-cache", action="store_true",
                        help="fail instead of embedding chunks that are not cached")
    parser.add_argument("--recreate", action="store_true", help="drop + recreate collection")
    parser.add_argument("--fake-embeddings", action="store_true",
                        help="hashing embedders, collection suffix _fake, no cache (dry run)")
    parser.add_argument("--limit", type=int, help="stop after N docs (smoke tests)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    setup_logging(args.log_level, settings.log.json_logs)
    sys.stdout.reconfigure(encoding="utf-8")

    q = settings.qdrant
    names = VectorNames(q.dense_vector_name, q.sparse_vector_name)
    collection = q.collection_for(args.variant) + ("_fake" if args.fake_embeddings else "")
    paths = [chunks_path(settings.data.chunks_dir, args.variant, y) for y in args.years]
    if missing := [str(p) for p in paths if not p.is_file()]:
        parser.error(f"chunk files not found: {missing}")
    requested = read_doc_ids(args.doc_ids) if args.doc_ids else None

    dense, sparse = load_embedders(settings.embedding, fake=args.fake_embeddings)
    cache = None if args.fake_embeddings else EmbeddingCache(settings.data.embeddings_dir,
                                                             args.variant)
    seen: set[str] = set()

    def docs() -> Iterator[tuple[str, list[dict]]]:
        for n, (doc_id, records) in enumerate(iter_docs(paths, requested)):
            if args.limit is not None and n >= args.limit:
                return
            seen.add(doc_id)
            yield doc_id, records

    client = None if args.embed_only else open_client(settings)
    try:
        if client is not None:
            created = ensure_collection(client, collection, dim=dense.dim, names=names,
                                        recreate=args.recreate)
            logger.info("collection %s (%s) via %s", collection,
                        "created" if created else "existing",
                        q.url or f"embedded {q.path}")
        stats = index_documents(
            docs(), dense=dense, sparse=sparse, client=client, collection=collection,
            cache=cache, names=names, upsert_batch_size=q.upsert_batch_size,
            require_cache=args.require_cache,
        )
        report = _summary(stats, client, collection if client else None, requested, seen)
    finally:
        if client is not None:
            client.close()  # embedded mode: releases the folder lock
    print(json.dumps(report, indent=2))
    return 1 if stats.docs_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
