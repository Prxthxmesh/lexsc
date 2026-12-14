"""Text -> vectors for indexing AND querying (Phase 5).

One module owns embedding, so the index side and the query side can never disagree on the
model, the query prefix or the sparse encoding. Two embedder kinds, each behind a Protocol:

    DenseEmbedder   BAAI/bge-base-en-v1.5 via fastembed  -> (dim,) float32, unit length
    SparseEmbedder  Qdrant/bm25 via fastembed            -> BM25 term weights WITHOUT IDF
                                                            (Qdrant adds IDF: modifier=IDF)

Facts measured on the dev laptop (fastembed 0.9.1), not assumed:
  - bge: query_embed(q) == embed(q) -> fastembed adds NO query prefix, so we add it here.
  - bge output: shape (768,), float32, L2 norm 1.0.
  - bm25: embed() gives saturated term frequencies (~1.6); query_embed() gives 1.0 per
    distinct term. Indices are int64 numpy -> converted to Python ints (Qdrant: uint32).
  - CPU throughput: batch 16 + 12 threads = 4.3 chunks/s (best); batch 32 = 1.2/s;
    parallel=0 = 3.2/s. Threads are machine-specific -> .env, not settings.yaml.

The real classes take the fastembed model object in __init__ (dependency injection) and
build it in .load(): tests pass a tiny stub model and check our logic (prefix, dim check,
type conversion) without downloading 1.5 GB. The Hashing* embedders are deterministic,
model-free stand-ins: tests use them, and index.py --fake-embeddings uses them to dry-run
the whole indexing pipeline in seconds.

Phase 6: FastEmbedDense.with_instruction(prefix) returns a copy that shares the loaded ONNX
model but uses another query prefix (query-instruction on/off ablation, no second model load).
HashingDenseEmbedder.with_instruction is a no-op so eval code can call it on fakes too.

Smoke test + throughput estimate on real chunks:
    uv run python -m lexsc.retrieval.embed --variant paragraph --n 64 [--fake]
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import re
import sys
import time
import zlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:  # type hints only: importing lexsc.config loads settings.yaml
    from lexsc.config import EmbeddingSettings

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------ types


@dataclass(frozen=True, slots=True)
class SparseVector:
    """Plain-Python sparse vector: what qdrant models.SparseVector(...) takes as-is."""

    indices: list[int]
    values: list[float]

    def __len__(self) -> int:
        return len(self.indices)


class DenseEmbedder(Protocol):
    @property
    def model_name(self) -> str: ...  # part of the embedding-cache key (index.py)

    @property
    def dim(self) -> int: ...

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """(len(texts), dim) float32. Passages get NO instruction prefix."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """(dim,) float32. The query instruction (if any) is prepended here, only here."""
        ...


class SparseEmbedder(Protocol):
    @property
    def model_name(self) -> str: ...

    def embed_passages(self, texts: Sequence[str]) -> list[SparseVector]: ...

    def embed_query(self, query: str) -> SparseVector:
        """May be EMPTY (e.g. "what is the law?" is all stopwords): callers must check."""
        ...


def normalize_query(query: str) -> str:
    """Collapse whitespace; reject empty input (an empty query has no meaning to embed)."""
    text = " ".join(query.split())
    if not text:
        raise ValueError("query is empty")
    return text


# ------------------------------------------------------------------------- fastembed


class FastEmbedDense:
    """bge via fastembed. `model` is anything with .embed(texts, batch_size=, parallel=)."""

    def __init__(
        self,
        model: Any,
        *,
        model_name: str,
        expected_dim: int,
        batch_size: int,
        parallel: int | None = None,
        query_instruction: str = "",
    ) -> None:
        self._model = model
        self._name = model_name
        self._batch_size = batch_size
        self._parallel = parallel
        self._instruction = query_instruction
        # Ask the model, don't trust the config: a wrong dense_dim would otherwise surface
        # only as a Qdrant upsert error after minutes of embedding.
        probe = self._embed(["dimension probe"], parallel=None)
        self._dim = int(probe.shape[1])
        if self._dim != expected_dim:
            raise ValueError(
                f"{model_name} outputs {self._dim}-d vectors but embedding.dense_dim is "
                f"{expected_dim}; fix settings.yaml"
            )

    @classmethod
    def load(
        cls,
        model_name: str,
        *,
        cache_dir: Path,
        expected_dim: int,
        batch_size: int,
        threads: int | None = None,
        parallel: int | None = None,
        query_instruction: str = "",
        cuda: bool = False,
    ) -> FastEmbedDense:
        from fastembed import TextEmbedding  # heavy (onnxruntime): import only when needed

        cache_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        model = TextEmbedding(model_name, cache_dir=str(cache_dir), threads=threads, cuda=cuda)
        logger.info("loaded %s in %.1fs (threads=%s, cuda=%s)", model_name,
                    time.perf_counter() - started, threads, cuda)
        return cls(model, model_name=model_name, expected_dim=expected_dim,
                   batch_size=batch_size, parallel=parallel,
                   query_instruction=query_instruction)

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def _embed(self, texts: list[str], *, parallel: int | None) -> np.ndarray:
        vectors = list(self._model.embed(texts, batch_size=self._batch_size, parallel=parallel))
        return np.asarray(vectors, dtype=np.float32)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:  # np.asarray([]) would be shape (0,), not (0, dim)
            return np.empty((0, self._dim), dtype=np.float32)
        return self._embed(list(texts), parallel=self._parallel)

    def embed_query(self, query: str) -> np.ndarray:
        # Asymmetric retrieval: short query + instruction vs. long passage without it.
        # parallel=None: starting worker processes for one string costs seconds.
        return self._embed([self._instruction + normalize_query(query)], parallel=None)[0]

    @property
    def query_instruction(self) -> str:
        return self._instruction

    def with_instruction(self, query_instruction: str) -> FastEmbedDense:
        """Same loaded model, different query prefix (Phase 6 instruction on/off ablation).
        A shallow copy shares the ONNX session: no second ~440 MB model load, and the
        original embedder keeps its prefix."""
        clone = copy.copy(self)
        clone._instruction = query_instruction
        return clone


def _to_sparse(embedding: Any) -> SparseVector:
    # .tolist() turns numpy int64/float32 into plain Python ints/floats (JSON/Qdrant-safe).
    return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


class FastEmbedSparse:
    """Qdrant/bm25 via fastembed. `model` has .embed(...) and .query_embed(query)."""

    def __init__(
        self, model: Any, *, model_name: str, batch_size: int, parallel: int | None = None
    ) -> None:
        self._model = model
        self._name = model_name
        self._batch_size = batch_size
        self._parallel = parallel

    @classmethod
    def load(
        cls,
        model_name: str,
        *,
        cache_dir: Path,
        batch_size: int,
        threads: int | None = None,
        parallel: int | None = None,
    ) -> FastEmbedSparse:
        from fastembed import SparseTextEmbedding

        cache_dir.mkdir(parents=True, exist_ok=True)
        model = SparseTextEmbedding(model_name, cache_dir=str(cache_dir), threads=threads)
        return cls(model, model_name=model_name, batch_size=batch_size, parallel=parallel)

    @property
    def model_name(self) -> str:
        return self._name

    def embed_passages(self, texts: Sequence[str]) -> list[SparseVector]:
        if not texts:
            return []
        embeddings = self._model.embed(
            list(texts), batch_size=self._batch_size, parallel=self._parallel
        )
        return [_to_sparse(e) for e in embeddings]

    def embed_query(self, query: str) -> SparseVector:
        # query_embed, NOT embed: the BM25 query side must not apply TF saturation or
        # document-length normalisation. And NO bge instruction here: its words
        # ("represent", "passages", ...) would become BM25 query terms.
        return _to_sparse(next(iter(self._model.query_embed(normalize_query(query)))))


# --------------------------------------------------------------------------- fakes

_WORD = re.compile(r"\w+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _bucket(token: str, n: int) -> int:
    # crc32, not hash(): Python's str hash is randomised per process, so vectors written
    # by one run would not match queries embedded by the next.
    return zlib.crc32(token.encode("utf-8")) % n


class HashingDenseEmbedder:
    """Bag-of-words hashed into `dim` buckets, L2-normalised. Word overlap ~ similarity,
    which is all retrieval tests need. Deterministic across processes and machines."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def model_name(self) -> str:
        return f"hashing-dense-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for token in _tokens(text):
            vec[_bucket(token, self._dim)] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._vector(normalize_query(query))

    @property
    def query_instruction(self) -> str:
        return ""

    def with_instruction(self, query_instruction: str) -> HashingDenseEmbedder:
        """No-op: the fake never applies a prefix (keeps eval code uniform)."""
        return self


class HashingSparseEmbedder:
    """Term counts for passages, 1.0 per distinct term for queries: the same shape of
    output as fastembed's BM25, so Qdrant's IDF modifier works on it unchanged."""

    N_BUCKETS = 2**20  # few collisions for test-sized vocabularies; fits uint32

    @property
    def model_name(self) -> str:
        return "hashing-sparse"

    def _vector(self, text: str, *, binary: bool) -> SparseVector:
        counts = Counter(_bucket(t, self.N_BUCKETS) for t in _tokens(text))
        indices = sorted(counts)
        values = [1.0 if binary else float(counts[i]) for i in indices]
        return SparseVector(indices=indices, values=values)

    def embed_passages(self, texts: Sequence[str]) -> list[SparseVector]:
        return [self._vector(t, binary=False) for t in texts]

    def embed_query(self, query: str) -> SparseVector:
        return self._vector(normalize_query(query), binary=True)


# ------------------------------------------------------------------------- factory


def load_embedders(
    cfg: EmbeddingSettings | None = None, *, fake: bool = False
) -> tuple[DenseEmbedder, SparseEmbedder]:
    """The one place that turns settings into embedders (index.py, hybrid.py, scripts)."""
    if cfg is None:
        from lexsc.config import settings

        cfg = settings.embedding
    if fake:
        # Same dim as the real model, so a fake dry run creates a correctly shaped collection.
        return HashingDenseEmbedder(dim=cfg.dense_dim), HashingSparseEmbedder()
    dense = FastEmbedDense.load(
        cfg.dense_model,
        cache_dir=cfg.cache_dir,
        expected_dim=cfg.dense_dim,
        batch_size=cfg.batch_size,
        threads=cfg.threads,
        parallel=cfg.parallel,
        query_instruction=cfg.query_instruction,
        cuda=cfg.cuda,
    )
    sparse = FastEmbedSparse.load(
        cfg.sparse_model,
        cache_dir=cfg.cache_dir,
        batch_size=cfg.batch_size,
        threads=cfg.threads,
        parallel=cfg.parallel,
    )
    return dense, sparse


# ----------------------------------------------------------------------------- CLI


def _read_texts(path: Path, n: int) -> list[str]:
    from lexsc.ingest.chunk import embed_text  # the exact text index.py will embed

    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in itertools.islice(f, n)]
    return [embed_text(r["header"], r["text"]) for r in records]


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def _rate(fn: Any, texts: Iterable[str]) -> float:
    items = list(texts)
    started = time.perf_counter()
    fn(items)
    return len(items) / max(time.perf_counter() - started, 1e-9)


def main(argv: list[str] | None = None) -> int:
    from lexsc.config import settings
    from lexsc.logging_setup import setup_logging

    parser = argparse.ArgumentParser(description="Embedder smoke test + throughput estimate.")
    parser.add_argument("--variant", default=settings.qdrant.variant)
    parser.add_argument("--year", type=int, default=settings.data.year_start)
    parser.add_argument("--n", type=int, default=64, help="chunks to time")
    parser.add_argument("--query", default="Is a dying declaration admissible without "
                                           "corroboration under Section 32 of the Evidence Act?")
    parser.add_argument("--fake", action="store_true", help="hashing embedders, no models")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    setup_logging(args.log_level, settings.log.json_logs)
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = settings.embedding
    print(f"dense={cfg.dense_model} sparse={cfg.sparse_model} batch={cfg.batch_size} "
          f"threads={cfg.threads} parallel={cfg.parallel} cuda={cfg.cuda} fake={args.fake}")
    dense, sparse = load_embedders(cfg, fake=args.fake)

    qv = dense.embed_query(args.query)
    sq = sparse.embed_query(args.query)
    print(f"query dense: dim={qv.shape[0]} norm={np.linalg.norm(qv):.4f} | "
          f"sparse terms={len(sq)}")
    print(f"instruction applied to queries: {bool(cfg.query_instruction) and not args.fake}")

    path = settings.data.chunks_dir / args.variant / f"year={args.year}.jsonl"
    texts = _read_texts(path, args.n)
    dense.embed_passages(texts[:4])  # warm-up: first ONNX run allocates buffers
    dense_rate = _rate(dense.embed_passages, texts)
    sparse_rate = _rate(sparse.embed_passages, texts)
    total = _count_lines(path)
    print(f"{len(texts)} chunks from {path.name} ({args.variant}): "
          f"dense {dense_rate:.1f}/s | sparse {sparse_rate:.1f}/s")
    print(f"full file = {total:,} chunks -> dense alone ~{total / dense_rate / 3600:.1f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
