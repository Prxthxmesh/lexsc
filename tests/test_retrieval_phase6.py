"""Phase 6 retrieval switches: headnote policies, exclude_methods filter, explicit RRF k.

Uses QdrantClient(':memory:') with a 2-d toy collection and stub embedders, plus
OverlapReranker: no models, no server.
"""

from __future__ import annotations

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from lexsc.retrieval.hybrid import Candidate, HybridRetriever, SearchFilters
from lexsc.retrieval.rerank import OverlapReranker, RerankStage, is_headnote


# --------------------------------------------------------------------------- helpers
def cand(rank: int, text: str, method: str = "paragraph", doc: str | None = None) -> Candidate:
    payload = {"doc_id": doc or f"D{rank}", "text": text, "header": "", "method": method}
    return Candidate(rank=rank, score=1.0 / rank, point_id=str(rank), payload=payload)


QUERY = "dying declaration conviction"
POOL = [
    cand(1, "dying declaration conviction sole basis", method="preamble", doc="D1"),  # 3/3
    cand(2, "dying declaration may support a conviction", doc="D1"),  # 3/3
    cand(3, "unrelated arbitration clause"),  # 0/3
    cand(4, "dying declaration recorded by magistrate"),  # 2/3
]


class StubDense:
    def embed_query(self, query: str) -> np.ndarray:
        return np.array([1.0, 0.0])


class StubSparseVec:
    indices = [1]
    values = [1.0]

    def __len__(self) -> int:
        return 1


class StubSparse:
    def embed_query(self, query: str) -> StubSparseVec:
        return StubSparseVec()


@pytest.fixture
def client() -> QdrantClient:
    c = QdrantClient(":memory:")
    c.create_collection(
        "t",
        vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    c.upsert(
        "t",
        [
            models.PointStruct(
                id=i,
                vector={
                    "dense": [1.0, i / 10],
                    "bm25": models.SparseVector(indices=[1], values=[1.0]),
                },
                payload={
                    "doc_id": f"D{i}",
                    "text": "t",
                    "year": 2022,
                    "method": "preamble" if i % 2 else "paragraph",
                },
            )
            for i in range(6)
        ],
    )
    return c


# --------------------------------------------------------------------------- hybrid
def test_exclude_methods_builds_must_not() -> None:
    f = SearchFilters(year_from=2022, exclude_methods=("preamble",)).to_qdrant()
    assert f is not None and f.must is not None and f.must_not is not None
    assert f.must_not[0].key == "method"
    assert f.must_not[0].match.any == ["preamble"]
    only = SearchFilters(exclude_methods=("preamble",)).to_qdrant()
    assert only is not None and only.must is None
    assert not SearchFilters(exclude_methods=("preamble",)).is_empty()
    assert SearchFilters().to_qdrant() is None


@pytest.mark.parametrize("mode", ["dense_only", "sparse_only", "hybrid"])
def test_drop_filter_removes_headnotes_in_every_mode(client: QdrantClient, mode: str) -> None:
    r = HybridRetriever(client, "t", StubDense(), StubSparse(), top_k=6, prefetch_limit=6)
    res = r.search("q", filters=SearchFilters(exclude_methods=("preamble",)), mode=mode)
    assert len(res.candidates) == 3
    assert all(c.payload["method"] == "paragraph" for c in res.candidates)


def test_fusion_query_default_and_explicit_k() -> None:
    default = HybridRetriever(object(), "t", StubDense(), StubSparse())  # type: ignore[arg-type]
    assert isinstance(default.fusion_query(), models.FusionQuery)
    k60 = HybridRetriever(object(), "t", StubDense(), StubSparse(), rrf_k=60)  # type: ignore[arg-type]
    q = k60.fusion_query()
    assert isinstance(q, models.RrfQuery) and q.rrf.k == 60
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(object(), "t", StubDense(), StubSparse(), rrf_k=0)  # type: ignore[arg-type]


def test_explicit_k_changes_fused_scores_not_membership(client: QdrantClient) -> None:
    def run(k: int | None) -> list[Candidate]:
        r = HybridRetriever(
            client, "t", StubDense(), StubSparse(), top_k=6, prefetch_limit=6, rrf_k=k
        )
        return r.search("q").candidates

    small, large = run(1), run(60)
    assert {c.doc_id for c in small} == {c.doc_id for c in large}
    assert small[0].score > large[0].score  # 1/(k + rank) shrinks as k grows


# --------------------------------------------------------------------------- rerank
def stage(**kw: object) -> RerankStage:
    return RerankStage(OverlapReranker(), candidates=4, top_n=2, **kw)  # type: ignore[arg-type]


def test_keep_ranks_everything_and_cites_headnote() -> None:
    res = stage().run(QUERY, POOL)
    assert [p.candidate.rank for p in res.ranked] == [1, 2, 4, 3]  # tie 1/2 keeps retrieval order
    assert [p.candidate.rank for p in res.passages] == [1, 2]
    assert is_headnote(res.passages[0].candidate)
    assert res.best_logit == pytest.approx(5.0)


def test_retrieval_only_never_cites_headnotes_but_ranks_them() -> None:
    res = stage(headnote="retrieval_only").run(QUERY, POOL)
    assert [p.candidate.rank for p in res.ranked] == [1, 2, 4, 3]  # ranking unchanged
    assert [p.candidate.rank for p in res.passages] == [2, 4]  # sources skip the headnote
    assert not any(is_headnote(p.candidate) for p in res.passages)


def test_downweight_moves_headnote_down_and_lowers_its_score() -> None:
    res = stage(headnote="downweight", headnote_penalty=4.0).run(QUERY, POOL)
    # logits: headnote 5 - 4 = 1, D2 5, D4 10*2/3 - 5 = 1.67, D3 -5
    assert [p.candidate.rank for p in res.ranked] == [2, 4, 1, 3]
    head = next(p for p in res.ranked if is_headnote(p.candidate))
    assert head.logit == pytest.approx(5.0) and head.adjusted_logit == pytest.approx(1.0)
    assert head.penalty == 4.0


def test_disabled_reranker_keeps_order_and_policy() -> None:
    res = RerankStage(None, enabled=False, candidates=4, top_n=2, headnote="retrieval_only").run(
        QUERY, POOL
    )
    assert [p.candidate.rank for p in res.ranked] == [1, 2, 3, 4]
    assert [p.candidate.rank for p in res.passages] == [2, 3]
    assert res.confident is None and res.best_logit is None


def test_stage_validation() -> None:
    with pytest.raises(ValueError, match="downweight"):
        RerankStage(None, enabled=False, candidates=4, top_n=2, headnote="downweight")
    with pytest.raises(ValueError, match="unknown headnote"):
        stage(headnote="hide")
    with pytest.raises(ValueError, match="penalty"):
        stage(headnote_penalty=-1.0)


# --------------------------------------------------------------------------- embed
class RecordingModel:
    """Stub fastembed model: records texts, returns a 3-d vector per text."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed(self, texts: list[str], batch_size: int, parallel: int | None):
        self.seen.extend(texts)
        return [np.array([1.0, 0.0, 0.0], dtype=np.float32) for _ in texts]


def test_with_instruction_shares_model_and_keeps_original() -> None:
    from lexsc.retrieval.embed import FastEmbedDense

    model = RecordingModel()
    dense = FastEmbedDense(
        model, model_name="stub", expected_dim=3, batch_size=4, query_instruction="Represent: "
    )
    off = dense.with_instruction("")
    dense.embed_query("dying   declaration")
    off.embed_query("dying declaration")
    assert model.seen[-2:] == ["Represent: dying declaration", "dying declaration"]
    assert off._model is dense._model  # shared session, no second load
    assert (dense.query_instruction, off.query_instruction) == ("Represent: ", "")


def test_hashing_with_instruction_is_noop() -> None:
    from lexsc.retrieval.embed import HashingDenseEmbedder

    fake = HashingDenseEmbedder(dim=8)
    assert fake.with_instruction("x") is fake and fake.query_instruction == ""


# --------------------------------------------------------------------------- determinism (D6.6)
def test_stable_order_breaks_ties_by_point_id() -> None:
    from types import SimpleNamespace

    from lexsc.retrieval.hybrid import stable_order

    pts = [SimpleNamespace(id=i, score=s) for i, s in [(7, 0.5), (3, 0.5), (9, 0.9), (1, 0.5)]]
    first = [p.id for p in stable_order(pts)]
    again = [p.id for p in stable_order(list(reversed(pts)))]
    assert first == again == [9, 1, 3, 7]


def test_search_order_is_independent_of_server_tie_order() -> None:
    from types import SimpleNamespace

    def point(pid: int, score: float) -> SimpleNamespace:
        return SimpleNamespace(id=pid, score=score, payload={"doc_id": f"D{pid}", "text": "t"})

    class ShufflingClient:
        """Returns the same tied points in a different order on each call."""

        def __init__(self) -> None:
            self.calls = 0

        def query_points(self, **kwargs):
            self.calls += 1
            pts = [point(1, 0.5), point(2, 0.5), point(3, 0.5)]
            return SimpleNamespace(points=pts if self.calls % 2 else pts[::-1])

    r = HybridRetriever(
        ShufflingClient(),
        "t",
        StubDense(),
        StubSparse(),
        top_k=3,  # type: ignore[arg-type]
        prefetch_limit=3,
    )
    runs = [[c.doc_id for c in r.search("q").candidates] for _ in range(4)]
    assert all(run == ["D1", "D2", "D3"] for run in runs)
