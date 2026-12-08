"""Phase 5 end to end: embed -> index -> hybrid search -> rerank, with NO models and NO server.

Everything real except the models:
  - QdrantClient(":memory:")  = the real qdrant-client in local mode (named dense + sparse
    vectors, IDF modifier, filters, prefetch + RRF fusion all run for real)
  - HashingDense/SparseEmbedder = deterministic word-overlap embedders (embed.py)
  - OverlapReranker            = deterministic word-overlap cross-encoder (rerank.py)
So these tests check OUR logic (keys, cache, delete-then-upsert, filters, fusion wiring,
gate) in milliseconds; ranking QUALITY of the real models is Phase 6's job.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from lexsc.ingest.index import (
    CacheMissError,
    EmbeddingCache,
    VectorNames,
    bench_fields,
    embed_key,
    ensure_collection,
    index_documents,
    iter_docs,
    read_doc_ids,
)
from lexsc.retrieval.embed import (
    FastEmbedDense,
    FastEmbedSparse,
    HashingDenseEmbedder,
    HashingSparseEmbedder,
    SparseVector,
    normalize_query,
)
from lexsc.retrieval.hybrid import Candidate, HybridRetriever, SearchFilters
from lexsc.retrieval.rerank import OverlapReranker, RerankStage, gate, passage_text, sigmoid

# Local mode warns that payload indexes are server-only; expected here, not a problem.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")

DIM = 256  # few hash collisions -> word overlap decides ranking
COLL = "test_chunks"

# ----------------------------------------------------------------------------- corpus

DOCS = {
    # doc_id: (year, title, bench, [(method, para, text), ...])
    "2022_5_863_888": (2022, "UTTAM v. STATE OF MAHARASHTRA", ["M. R. SHAH", "B. V. NAGARATHNA"], [
        ("preamble", None, "Evidence Act s.32 dying declaration conviction corroboration"),
        ("paragraph", 16, "16. A dying declaration made voluntarily can be the sole basis of "
                          "conviction without corroboration."),
        ("paragraph", 22, "22. If the dying declaration suffers from infirmity it cannot be "
                          "the sole basis for conviction."),
    ]),
    "2023_3_511_522": (2023, "CHARAN SINGH v. STATE OF UTTARAKHAND", ["SANJIV KHANNA",
                                                                         "S. V. N. BHATTI"], [
        ("paragraph", 10, "10. Conviction under Section 498A IPC for cruelty and dowry demand."),
        ("paragraph", 11, "11. Harassment by husband and relatives for dowry under 498A."),
    ]),
    "2023_15_525_589": (2023, "PRIYA INDORIA v. STATE OF KARNATAKA", ["B. V. NAGARATHNA",
                                                                        "UJJAL BHUYAN"], [
        ("paragraph", 35, "35. Transit anticipatory bail under Section 438 CrPC."),
        ("paragraph", 36, "36. Limitation for appeal and condonation of delay."),
    ]),
    "2022_7_300_310": (2022, "ACME LTD v. INCOME TAX OFFICER", ["SANJAY KUMAR"], [
        ("paragraph", 4, "4. Reopening of assessment where income escaped assessment."),
    ]),
}
N_CHUNKS = sum(len(chunks) for *_, chunks in DOCS.values())


def make_records(docs: dict = DOCS) -> list[dict]:
    records = []
    for doc_id, (year, title, bench, chunks) in docs.items():
        header = f"{title}, [{year}] S.C.R. (decided {year}-01-01). Bench: {', '.join(bench)}."
        for i, (method, para, text) in enumerate(chunks):
            records.append({
                "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"lexsc:{doc_id}:paragraph:{i}")),
                "doc_id": doc_id, "chunk_index": i, "year": year, "method": method,
                "para_start": para, "para_end": para, "title": title,
                "citation": f"[{year}] S.C.R.", "bench": bench, "header": header, "text": text,
            })
    return records


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


class CountingDense(HashingDenseEmbedder):
    """Counts passages actually embedded: the cost the cache exists to avoid."""

    def __init__(self, dim: int = DIM) -> None:
        super().__init__(dim)
        self.embedded = 0

    def embed_passages(self, texts):
        self.embedded += len(texts)
        return super().embed_passages(texts)


class NoTermsSparse(HashingSparseEmbedder):
    """Simulates an all-stopword query: BM25 has no terms."""

    def embed_query(self, query: str) -> SparseVector:
        return SparseVector(indices=[], values=[])


@pytest.fixture
def client():
    c = QdrantClient(":memory:")
    yield c
    c.close()


@pytest.fixture
def setup(tmp_path, client):
    """A fully indexed collection + everything needed to re-run indexing."""
    dense, sparse = CountingDense(), HashingSparseEmbedder()
    cache = EmbeddingCache(tmp_path / "emb", "paragraph")
    path = write_jsonl(tmp_path / "year=all.jsonl", make_records())
    ensure_collection(client, COLL, dim=DIM, names=VectorNames())

    def run(p: Path = path, **kw):
        return index_documents(iter_docs([p]), dense=dense, sparse=sparse, client=client,
                               collection=COLL, cache=cache, **kw)

    stats = run()
    return {"client": client, "dense": dense, "sparse": sparse, "cache": cache, "path": path,
            "run": run, "stats": stats, "tmp": tmp_path}


@pytest.fixture
def retriever(setup):
    return HybridRetriever(setup["client"], COLL, setup["dense"], setup["sparse"],
                           prefetch_limit=20, top_k=10)


# ------------------------------------------------------------------------- embed.py


class _StubDenseModel:
    def __init__(self, dim: int) -> None:
        self.dim, self.calls = dim, []

    def embed(self, texts, batch_size, parallel):
        self.calls.append((list(texts), parallel))
        for _ in texts:
            yield np.ones(self.dim) / np.sqrt(self.dim)


def test_dense_prefix_on_queries_only():
    model = _StubDenseModel(8)
    dense = FastEmbedDense(model, model_name="m", expected_dim=8, batch_size=4, parallel=0,
                           query_instruction="Q: ")
    dense.embed_passages(["a passage"])
    dense.embed_query("  a   query ")
    assert model.calls[1] == (["a passage"], 0)  # [0] is the dimension probe
    assert model.calls[2] == (["Q: a query"], None)  # prefix + no worker processes


def test_dense_dim_mismatch_fails_at_load():
    with pytest.raises(ValueError, match="dense_dim"):
        FastEmbedDense(_StubDenseModel(8), model_name="m", expected_dim=768, batch_size=4)


def test_dense_empty_input_shape():
    dense = FastEmbedDense(_StubDenseModel(8), model_name="m", expected_dim=8, batch_size=4)
    assert dense.embed_passages([]).shape == (0, 8)


def test_sparse_converts_numpy_to_python_types():
    class E:
        indices = np.array([3, 7], dtype=np.int64)
        values = np.array([1.5, 1.5], dtype=np.float32)

    class Stub:
        def embed(self, texts, batch_size, parallel):
            return (E() for _ in texts)

        def query_embed(self, query):
            yield E()

    sparse = FastEmbedSparse(Stub(), model_name="bm25", batch_size=4)
    vec = sparse.embed_passages(["x"])[0]
    assert vec.indices == [3, 7] and type(vec.indices[0]) is int
    assert type(sparse.embed_query("q").values[0]) is float


def test_normalize_query_rejects_blank():
    assert normalize_query("  a \n b ") == "a b"
    with pytest.raises(ValueError):
        normalize_query("   ")


def test_hashing_embedders_are_deterministic_and_normalised():
    a, b = HashingDenseEmbedder(DIM), HashingDenseEmbedder(DIM)
    v1, v2 = a.embed_query("dying declaration"), b.embed_query("dying declaration")
    assert np.allclose(v1, v2) and np.isclose(np.linalg.norm(v1), 1.0)
    s = HashingSparseEmbedder()
    assert s.embed_passages(["court court"])[0].values == [2.0]
    assert s.embed_query("court court").values == [1.0]


# ------------------------------------------------------------------------- index.py


def test_embed_key_is_unambiguous():
    assert embed_key("ab", "c", "x") != embed_key("a", "bc", "x")
    assert embed_key("m", "s", "t") == embed_key("m", "s", "t")


def test_bench_fields():
    f = bench_fields(["M. R. SHAH", "M.R. SHAH", "B. V. NAGARATHNA", ""])
    assert f == {"bench_keys": ["B.V.NAGARATHNA", "M.R.SHAH"],
                 "bench_surnames": ["NAGARATHNA", "SHAH"]}
    assert bench_fields(None) == {"bench_keys": [], "bench_surnames": []}


def test_read_doc_ids_strips_bom_comments_blanks(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("﻿A\n# comment\n\n B \n", encoding="utf-8")
    assert read_doc_ids(p) == frozenset({"A", "B"})


def test_iter_docs_groups_and_filters(tmp_path):
    path = write_jsonl(tmp_path / "c.jsonl", make_records())
    groups = list(iter_docs([path]))
    assert [d for d, _ in groups] == list(DOCS)
    only = list(iter_docs([path], frozenset({"2022_7_300_310"})))
    assert [d for d, _ in only] == ["2022_7_300_310"]


def test_iter_docs_rejects_non_contiguous_doc(tmp_path):
    r = make_records()
    path = write_jsonl(tmp_path / "c.jsonl", [r[0], r[3], r[1]])  # doc 1, doc 2, doc 1 again
    with pytest.raises(ValueError, match="not contiguous"):
        list(iter_docs([path]))


def test_first_run_indexes_everything(setup):
    stats, client = setup["stats"], setup["client"]
    assert stats.docs_written == len(DOCS) and stats.docs_failed == []
    assert stats.cache_misses == N_CHUNKS and setup["dense"].embedded == N_CHUNKS
    assert client.count(COLL, exact=True).count == N_CHUNKS
    point = client.scroll(COLL, limit=1, with_payload=True)[0][0]
    assert len(point.payload["embed_key"]) == 64
    assert {"bench_keys", "bench_surnames", "text", "header"} <= point.payload.keys()


def test_second_run_skips_and_embeds_nothing(setup):
    stats = setup["run"]()
    assert stats.docs_skipped == len(DOCS) and stats.docs_written == 0
    assert setup["dense"].embedded == N_CHUNKS  # unchanged


def test_changed_doc_replaces_stale_points_and_reembeds_only_changes(setup):
    client = setup["client"]
    old = make_records()
    stale_id = old[2]["chunk_id"]  # Uttam chunk 2 will disappear
    changed = make_records({**DOCS, "2022_5_863_888": (
        2022, "UTTAM v. STATE OF MAHARASHTRA", ["M. R. SHAH", "B. V. NAGARATHNA"], [
            DOCS["2022_5_863_888"][3][0],  # unchanged chunk 0
            ("paragraph", 16, "16. EDITED text of paragraph sixteen."),  # changed chunk 1
        ])})
    stats = setup["run"](write_jsonl(setup["tmp"] / "v2.jsonl", changed))
    assert stats.docs_written == 1 and stats.docs_skipped == len(DOCS) - 1
    assert stats.cache_misses == 1 and stats.cache_hits == 1
    assert client.count(COLL, exact=True).count == N_CHUNKS - 1
    assert client.retrieve(COLL, ids=[stale_id]) == []  # delete-before-upsert worked


def test_recreate_rebuilds_from_cache_without_embedding(setup):
    client = setup["client"]
    ensure_collection(client, COLL, dim=DIM, names=VectorNames(), recreate=True)
    assert client.count(COLL, exact=True).count == 0
    stats = setup["run"](require_cache=True)
    assert stats.cache_misses == 0 and stats.cache_hits == N_CHUNKS
    assert setup["dense"].embedded == N_CHUNKS  # nothing re-embedded
    assert client.count(COLL, exact=True).count == N_CHUNKS


def test_require_cache_stops_on_missing_vectors(setup):
    new = [{**make_records()[0], "doc_id": "2099_1_1_1", "text": "brand new text",
            "chunk_id": str(uuid.uuid4())}]
    with pytest.raises(CacheMissError, match="2099_1_1_1"):
        setup["run"](write_jsonl(setup["tmp"] / "new.jsonl", new), require_cache=True)


def test_embed_only_fills_portable_cache(tmp_path):
    cache = EmbeddingCache(tmp_path / "emb", "paragraph")
    path = write_jsonl(tmp_path / "c.jsonl", make_records())
    stats = index_documents(iter_docs([path]), dense=HashingDenseEmbedder(DIM),
                            sparse=HashingSparseEmbedder(), client=None, collection=None,
                            cache=cache)
    assert stats.docs_written == len(DOCS) and stats.chunks_upserted == 0
    f = cache.path(2022, "2022_5_863_888")
    with np.load(f, allow_pickle=False) as data:  # plain arrays only: no pickle needed
        assert data["vectors"].shape == (3, DIM) and data["vectors"].dtype == np.float32
        assert len(data["keys"]) == 3


def test_incompatible_collection_is_refused(setup):
    with pytest.raises(ValueError, match="incompatible"):
        ensure_collection(setup["client"], COLL, dim=DIM * 2, names=VectorNames())


# ------------------------------------------------------------------------ hybrid.py


@pytest.mark.parametrize("mode", ["dense_only", "sparse_only", "hybrid"])
def test_every_mode_finds_the_matching_doc(retriever, mode):
    result = retriever.search("dying declaration corroboration", mode=mode)
    assert result.mode == mode and result.candidates
    assert result.candidates[0].doc_id == "2022_5_863_888"
    assert [c.rank for c in result.candidates] == list(range(1, len(result.candidates) + 1))


def test_exact_statute_token_via_bm25(retriever):
    top = retriever.search("498A", mode="sparse_only").candidates
    # Exactly two chunks contain the token, both in Charan Singh: they must lead.
    assert [c.doc_id for c in top[:2]] == ["2023_3_511_522"] * 2


def test_year_filter(retriever):
    hits = retriever.search("conviction appeal dowry bail",
                            filters=SearchFilters(year_from=2023, year_to=2023)).candidates
    assert hits and {c.payload["year"] for c in hits} == {2023}


def test_judge_filter_full_name_and_surname(retriever):
    full = retriever.search("conviction bail", filters=SearchFilters(judges=("B. V. Nagarathna",)))
    assert {c.doc_id for c in full.candidates} == {"2022_5_863_888", "2023_15_525_589"}
    surname = retriever.search("conviction dowry", filters=SearchFilters(judges=("Khanna",)))
    assert {c.doc_id for c in surname.candidates} == {"2023_3_511_522"}


def test_filters_combine(retriever):
    hits = retriever.search("conviction", filters=SearchFilters(
        year_from=2022, year_to=2022, judges=("Nagarathna",))).candidates
    assert {c.doc_id for c in hits} == {"2022_5_863_888"}


def test_reversed_year_range_rejected():
    with pytest.raises(ValueError, match="year_from"):
        SearchFilters(year_from=2023, year_to=2022)


def test_empty_sparse_query_falls_back_to_dense(setup):
    r = HybridRetriever(setup["client"], COLL, setup["dense"], NoTermsSparse(),
                        prefetch_limit=20, top_k=10)
    result = r.search("what is the")
    assert result.mode == "dense_only" and result.candidates
    assert "dense only" in result.notes[0]
    assert r.search("what is the", mode="sparse_only").candidates == []


def test_top_k_is_capped_by_prefetch_limit(retriever):
    assert len(retriever.search("conviction", top_k=500).candidates) <= retriever.prefetch_limit


def test_candidate_paragraph_labels():
    def c(payload):
        return Candidate(rank=1, score=0.0, point_id="x", payload={"doc_id": "d", "text": "t",
                                                                    **payload})
    assert c({"para_start": 11, "para_end": 13}).paragraphs == "paras 11-13"
    assert c({"para_start": 4, "para_end": 4}).paragraphs == "para 4"
    assert c({"para_start": None, "method": "preamble"}).paragraphs == "preamble"


# ------------------------------------------------------------------------ rerank.py


def _cands(*texts: str) -> list[Candidate]:
    return [Candidate(rank=i, score=0.0, point_id=str(i),
                      payload={"doc_id": f"d{i}", "text": t, "header": "Case X."})
            for i, t in enumerate(texts, 1)]


def test_rerank_reorders_by_logit_and_keeps_top_n():
    stage = RerankStage(OverlapReranker(), candidates=4, top_n=2, min_score=0.5)
    result = stage.run("dying declaration conviction",
                       _cands("tax", "dying declaration conviction", "dying declaration", "x"))
    assert [(p.retrieval_rank, p.rank) for p in result.passages] == [(2, 1), (3, 2)]
    assert result.passages[0].logit > result.passages[1].logit
    assert result.confident is True and result.n_scored == 4


def test_rerank_scores_only_the_candidate_pool():
    seen = []

    class Recording(OverlapReranker):
        def score(self, query, passages):
            seen.append(len(passages))
            return super().score(query, passages)

    RerankStage(Recording(), candidates=3, top_n=2).run("q", _cands(*"abcdef"))
    assert seen == [3]  # cost is bounded by `candidates`, not by retrieval top_k


def test_ties_keep_retrieval_order():
    result = RerankStage(OverlapReranker(), candidates=3, top_n=3).run("zzz", _cands("a", "b", "c"))
    assert [p.retrieval_rank for p in result.passages] == [1, 2, 3]


def test_gate_abstains_below_threshold():
    stage = RerankStage(OverlapReranker(), candidates=3, top_n=3, min_score=0.9)
    assert stage.run("dying declaration", _cands("tax", "costs", "bail")).confident is False
    assert gate([0.95, 0.2], min_score=0.9, min_sources=2) is False
    assert gate([0.95, 0.91], min_score=0.9, min_sources=2) is True


def test_no_candidates_means_abstain():
    assert RerankStage(OverlapReranker()).run("q", []).confident is False


def test_rerank_disabled_is_passthrough_with_gate_not_applicable():
    result = RerankStage(None, enabled=False, candidates=4, top_n=2).run("q", _cands(*"abcd"))
    assert [p.rank for p in result.passages] == [1, 2]
    assert result.confident is None and result.model is None
    assert all(p.score is None for p in result.passages)


def test_reranker_required_when_enabled():
    with pytest.raises(ValueError, match="reranker is required"):
        RerankStage(None)


def test_include_header_controls_reranker_input():
    c = _cands("body text")[0]
    assert passage_text(c, include_header=True) == "Case X.\n\nbody text"
    assert passage_text(c, include_header=False) == "body text"


def test_sigmoid_is_stable_and_monotonic():
    assert sigmoid(1000) == 1.0 and sigmoid(-1000) == 0.0 and sigmoid(0) == 0.5
    assert sigmoid(-2) < sigmoid(1) < sigmoid(4.6)


# ----------------------------------------------------------------------- end to end


def test_index_search_rerank_end_to_end(retriever):
    query = "Can a conviction rest solely on a dying declaration without corroboration?"
    hits = retriever.search(query)
    result = RerankStage(OverlapReranker(), candidates=5, top_n=2, min_score=0.5).run(
        query, hits.candidates)
    top = result.passages[0].candidate
    assert top.doc_id == "2022_5_863_888" and top.paragraphs == "para 16"
    assert result.confident is True
