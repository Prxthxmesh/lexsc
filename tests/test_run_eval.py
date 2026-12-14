"""run_eval: pure helpers + the Runner end to end on a tiny in-memory corpus.

No models and no server: HashingDense/SparseEmbedder, OverlapReranker and
QdrantClient(':memory:') with two toy collections (paragraph + fixed).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models

from lexsc.evaluation.experiments import MINILM, ExperimentSpec
from lexsc.evaluation.golden import parse_golden
from lexsc.evaluation.run_eval import (
    Runner,
    apply_judgments,
    build_pool,
    doc_ranking,
    parse_judgments,
    search_filters,
    stage_policy,
    suite_refs,
)
from lexsc.retrieval.embed import HashingDenseEmbedder, HashingSparseEmbedder
from lexsc.retrieval.hybrid import Candidate
from lexsc.retrieval.rerank import OverlapReranker, RankedPassage, RerankResult

DIM = 32
CORPUS = [  # (doc_id, method, year, text)
    ("D1", "preamble", 2022, "headnote dying declaration sole basis of conviction"),
    ("D1", "paragraph", 2022, "a dying declaration can be the sole basis of conviction"),
    ("D2", "paragraph", 2023, "dying declaration recorded by a magistrate is reliable"),
    ("D3", "paragraph", 2022, "arbitration clause and the seat of arbitration"),
    ("D4", "paragraph", 2023, "anticipatory bail cancelled by the supreme court"),
    ("D5", "preamble", 2023, "headnote arbitration seat venue"),
]
GOLDEN = [
    {"id": "q-dd", "category": "doctrine", "answerable": True,
     "question": "Can a dying declaration be the sole basis of conviction?",
     "relevant_doc_ids": ["D1", "D2"], "answer_keypoints": ["yes if reliable"]},
    {"id": "q-arb", "category": "statute", "answerable": True,
     "question": "What decides the seat of arbitration?",
     "relevant_doc_ids": ["D3"], "answer_keypoints": ["seat vs venue"]},
    {"id": "q-yr", "category": "filtered", "answerable": True,
     "question": "Dying declaration rulings from 2023",
     "relevant_doc_ids": ["D2"], "answer_keypoints": ["magistrate"],
     "filters": {"year_from": 2023, "year_to": 2023}},
    {"id": "u-1", "category": "unanswerable", "answerable": False,
     "question": "What is the fine for jaywalking in Mumbai?"},
    {"id": "u-2", "category": "unanswerable", "answerable": False,
     "question": "Rules on cryptocurrency exchanges in India"},
]  # fmt: skip


def settings() -> SimpleNamespace:
    return SimpleNamespace(
        qdrant=SimpleNamespace(
            collection_for=lambda v: f"lexsc_judgments_{v.replace('-', '_')}",
            dense_vector_name="dense",
            sparse_vector_name="bm25",
        ),
        rerank=SimpleNamespace(include_header=True),
        gate=SimpleNamespace(min_rerank_score=0.3, min_sources=1),
    )


@pytest.fixture
def runner() -> Runner:
    dense, sparse = HashingDenseEmbedder(dim=DIM), HashingSparseEmbedder()
    client = QdrantClient(":memory:")
    for name in ("lexsc_judgments_paragraph", "lexsc_judgments_fixed"):
        client.create_collection(
            name,
            vectors_config={
                "dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        points = []
        for i, (doc, method, year, text) in enumerate(CORPUS):
            if name.endswith("fixed") and method == "preamble":
                continue
            sv = sparse.embed_passages([text])[0]
            points.append(
                models.PointStruct(
                    id=i,
                    vector={
                        "dense": dense.embed_passages([text])[0].tolist(),
                        "bm25": models.SparseVector(indices=sv.indices, values=sv.values),
                    },
                    payload={
                        "doc_id": doc,
                        "method": method,
                        "year": year,
                        "text": text,
                        "header": "",
                        "title": f"{doc} v. State",
                    },
                )
            )
        client.upsert(name, points)
    return Runner(
        settings(), client, dense, sparse, lambda name: OverlapReranker(), log=lambda msg: None
    )


QUESTIONS = parse_golden([json.dumps(g) for g in GOLDEN])


# --------------------------------------------------------------------------- pure helpers
def cand(rank: int, doc: str) -> Candidate:
    return Candidate(rank, 1.0, f"p{rank}", {"doc_id": doc, "text": "t", "method": "paragraph"})


def test_doc_ranking_puts_reranked_pool_first_then_tail() -> None:
    cands = [cand(1, "A"), cand(2, "B"), cand(3, "C"), cand(4, "D")]
    rr = RerankResult(
        "q",
        [],
        None,
        None,
        0,
        ranked=[RankedPassage(cands[1], 1, 2.0, 0.9), RankedPassage(cands[0], 2, 1.0, 0.7)],
    )
    assert doc_ranking(cands, rr) == ["B", "A", "C", "D"]


def test_filters_and_policy_mapping() -> None:
    drop = ExperimentSpec(name="d", label="d", reranker=MINILM, headnote="drop")
    f = search_filters(QUESTIONS[2], drop)
    assert (f.year_from, f.year_to, f.exclude_methods) == (2023, 2023, ("preamble",))
    assert stage_policy(drop) == "keep"
    keep = ExperimentSpec(name="k", label="k")
    assert search_filters(QUESTIONS[0], keep).is_empty()


def test_suite_refs_ablation_leave_one_out() -> None:
    from lexsc.evaluation.experiments import SUITES

    fake = [SimpleNamespace(spec=s) for s in SUITES["ablation"]]
    refs = suite_refs("ablation", fake)  # type: ignore[arg-type]
    assert refs["a3-hybrid"] == "a2-paragraph"
    assert refs["a5-no-headers"] == "a2-paragraph"
    assert suite_refs("rerankers", fake)["a5-no-headers"] == "a1-dense-fixed"  # type: ignore[arg-type]


def test_pool_sheet_roundtrip_and_apply() -> None:
    details = {
        "sys-a": {
            "q-dd": {
                "ranking": ["D1", "D9", "D1"],
                "previews": {
                    "D9": {"title": "D9 v. X", "where": "para 3", "headnote": False, "text": "snip"}
                },
            }
        },
        "sys-b": {"q-dd": {"ranking": ["D8"], "previews": {}}},
    }
    sheet = build_pool(QUESTIONS, details)
    assert "## q-dd" in sheet and "- [ ] D9 | D9 v. X | para 3" in sheet
    assert "D1 |" not in sheet  # already judged relevant: not shown again
    marked = sheet.replace("- [ ] D9", "- [r] D9").replace("- [ ] D8", "- [n] D8")
    marked += "\n## u-1 (unanswerable)\n- [r] D4 | x\n"
    judgments = parse_judgments(marked)
    assert judgments == {"q-dd": {"D9": "r", "D8": "n"}, "u-1": {"D4": "r"}}
    updated, log = apply_judgments(QUESTIONS, judgments)
    dd = next(q for q in updated if q.id == "q-dd")
    assert dd.relevant_doc_ids == ("D1", "D2", "D9")
    assert dd.nonrelevant_doc_ids == ("D8",)
    assert any("u-1" in line and "edit it by hand" in line for line in log)
    assert next(q for q in updated if q.id == "u-1").relevant_doc_ids == ()


def test_apply_skips_conflicts() -> None:
    updated, log = apply_judgments(QUESTIONS, {"q-dd": {"D1": "n"}, "nope": {"X": "r"}})
    assert next(q for q in updated if q.id == "q-dd").nonrelevant_doc_ids == ()
    assert any("conflicts" in line for line in log)
    assert any("unknown question id 'nope'" in line for line in log)


# --------------------------------------------------------------------------- runner
def test_run_spec_end_to_end_with_reranker(runner: Runner) -> None:
    spec = ExperimentSpec(
        name="r", label="r", reranker=MINILM, candidates=6, top_n=2, top_k=6, prefetch_limit=6
    )
    run = runner.run_spec(spec, QUESTIONS, repeats=2, warmup=1)
    res = run.result
    assert set(res.per_query) == {"q-dd", "q-arb", "q-yr"}  # answerable only
    assert res.per_query["q-dd"]["hit@5"] == 1.0
    assert res.per_query["q-yr"]["recall@10"] == 1.0
    assert set(run.details["q-yr"]["ranking"]) <= {"D2", "D4", "D5"}  # 2023 docs only
    assert res.latency["total"].n == 2 * len(QUESTIONS)  # repeats x questions, warmup excluded
    assert res.latency["rerank"].n == 2 * len(QUESTIONS)
    assert set(res.best_logits) == {q.id for q in QUESTIONS}
    assert run.calibration is not None and 0.0 <= run.calibration.auroc <= 1.0
    assert res.source_hit is not None and res.headnote_share is not None


def test_run_spec_without_reranker_has_no_calibration(runner: Runner) -> None:
    spec = ExperimentSpec(
        name="n",
        label="n",
        mode="dense_only",
        variant="fixed",
        top_k=5,
        candidates=5,
        top_n=2,
        prefetch_limit=5,
    )
    run = runner.run_spec(spec, QUESTIONS, repeats=1, warmup=0)
    assert run.calibration is None
    assert "rerank" not in run.result.latency
    assert all(v is None for v in run.result.best_logits.values())


def test_headnote_policies_change_sources_not_ranking(runner: Runner) -> None:
    base = dict(reranker=MINILM, candidates=6, top_n=2, top_k=6, prefetch_limit=6)
    keep = runner.run_spec(ExperimentSpec(name="k", label="k", **base), QUESTIONS, timed=False)
    ronly = runner.run_spec(
        ExperimentSpec(name="ro", label="ro", headnote="retrieval_only", **base),
        QUESTIONS,
        timed=False,
    )
    drop = runner.run_spec(
        ExperimentSpec(name="dr", label="dr", headnote="drop", **base), QUESTIONS, timed=False
    )
    assert keep.details["q-dd"]["ranking"] == ronly.details["q-dd"]["ranking"]
    assert not any(s["headnote"] for s in ronly.details["q-dd"]["sources"])
    assert ronly.result.headnote_share == 0.0
    assert drop.result.headnote_share == 0.0
    assert "D5" not in drop.details["q-arb"]["ranking"]  # D5 exists only as a headnote


def test_instruction_off_uses_a_copy(runner: Runner) -> None:
    spec = ExperimentSpec(name="i", label="i", mode="dense_only", query_instruction=False)
    assert runner.retriever(spec).dense is runner.dense  # hashing fake: with_instruction no-op
