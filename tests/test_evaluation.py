"""Tests for lexsc.evaluation.{golden, experiments, calibrate, report} (pure logic, no Qdrant)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from lexsc.evaluation.calibrate import (
    GateSample,
    auroc,
    calibrate,
    candidate_thresholds,
    choose_threshold,
    leave_one_out,
    logit,
    rates_at,
    sigmoid,
    youden_threshold,
)
from lexsc.evaluation.experiments import (
    MINILM,
    SUITES,
    ExperimentSpec,
    check_suite,
    get_suite,
    override,
)
from lexsc.evaluation.golden import (
    GoldenSetError,
    category_counts,
    coverage_problems,
    dump_golden,
    golden_fingerprint,
    load_golden,
    parse_golden,
    unknown_doc_ids,
)
from lexsc.evaluation.metrics import latency_summary, score_query, summarize
from lexsc.evaluation.report import (
    ExperimentResult,
    first_row_refs,
    metrics_table,
    paired_delta,
    previous_row_refs,
    render_report,
)

# =========================================================================== golden
ANS = {
    "id": "doc-001",
    "category": "doctrine",
    "answerable": True,
    "question": "When can a dying declaration alone sustain a conviction?",
    "relevant_doc_ids": ["D1"],
    "answer_keypoints": ["voluntary and reliable"],
}
UNANS = {
    "id": "unans-001",
    "category": "unanswerable",
    "answerable": False,
    "question": "What is the fine for jaywalking in Mumbai?",
}


def lines(*objs: dict) -> list[str]:
    return [json.dumps(o) for o in objs]


def test_parse_valid_and_blank_lines_skipped() -> None:
    qs = parse_golden([*lines(ANS), "", *lines(UNANS)])
    assert [q.id for q in qs] == ["doc-001", "unans-001"]
    assert qs[0].relevant_doc_ids == ("D1",)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"relevant_doc_ids": []}, "answerable must be true"),
        ({"category": "unanswerable"}, "requires answerable=false"),
        ({"category": "filtered"}, "requires filters"),
        ({"relevant_doc_ids": ["D1", "D1"]}, "duplicate doc ids"),
        ({"nonrelevant_doc_ids": ["D1"]}, "both relevant and nonrelevant"),
        ({"answer_keypoints": []}, "answer_keypoint"),
        ({"relevent_doc_ids": ["D1"]}, "Extra inputs"),  # typo must not load silently
        ({"id": "Doc 1"}, "id"),
    ],
)
def test_invalid_question_reports_line(change: dict, message: str) -> None:
    with pytest.raises(GoldenSetError, match=message) as exc:
        parse_golden([*lines(UNANS), json.dumps({**ANS, **change})], source="g.jsonl")
    assert str(exc.value).startswith("g.jsonl:2:")


def test_filters_validation() -> None:
    bad = {**ANS, "category": "filtered", "filters": {"year_from": 2023, "year_to": 2022}}
    with pytest.raises(GoldenSetError, match="year_from"):
        parse_golden(lines(bad))
    ok = {**ANS, "category": "filtered", "filters": {"year_from": 2022, "year_to": 2022}}
    assert parse_golden(lines(ok))[0].filters.year_to == 2022


def test_duplicate_id_and_bad_json() -> None:
    with pytest.raises(GoldenSetError, match="duplicate id 'doc-001' \\(line 1\\)"):
        parse_golden(lines(ANS, ANS))
    with pytest.raises(GoldenSetError, match=":1: invalid JSON"):
        parse_golden(["{not json"])


def test_roundtrip_bom_and_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text("\n".join(lines(ANS, UNANS)), encoding="utf-8-sig")  # BOM like PowerShell
    qs = load_golden(path)
    out = tmp_path / "out.jsonl"
    dump_golden(qs, out)
    again = load_golden(out)
    assert again == qs
    assert golden_fingerprint(again) == golden_fingerprint(qs)
    assert not out.with_suffix(".jsonl.tmp").exists()


def test_fingerprint_changes_with_labels() -> None:
    qs = parse_golden(lines(ANS))
    changed = parse_golden(lines({**ANS, "relevant_doc_ids": ["D2"]}))
    assert golden_fingerprint(qs) != golden_fingerprint(changed)


def test_unknown_doc_ids_and_coverage() -> None:
    qs = parse_golden(lines({**ANS, "nonrelevant_doc_ids": ["D9"]}, UNANS))
    assert unknown_doc_ids(qs, {"D1"}) == {"doc-001": ["D9"]}
    assert category_counts(qs)["doctrine"] == 1
    problems = coverage_problems(qs)
    assert "2 questions < 30" in problems
    assert "1 unanswerable < 10" in problems
    assert "no 'statute' questions" in problems


def test_real_golden_set_is_valid() -> None:
    path = Path("eval/golden_set.jsonl")
    if not path.exists():
        pytest.skip("golden set not present")
    qs = load_golden(path)
    assert coverage_problems(qs) == []


# =========================================================================== experiments
def test_all_suites_valid_and_unique() -> None:
    for name, specs in SUITES.items():
        check_suite(specs)
        assert get_suite(name) == specs
    assert [s.name for s in SUITES["rerankers"]] == [
        "r-none",
        "r-minilm",
        "r-jina-turbo",
        "r-bge-base",
    ]


def test_ablation_changes_one_thing_per_forward_row() -> None:
    a = SUITES["ablation"]
    fields = ("variant", "mode", "reranker")
    for prev, row in zip(a[:3], a[1:4], strict=True):
        changed = [f for f in fields if getattr(prev, f) != getattr(row, f)]
        assert len(changed) == 1, (row.name, changed)
    # leave-one-out row differs from a2 only by the header-less collection
    assert a[4].variant == "paragraph-noheader" and a[4].mode == a[1].mode


@pytest.mark.parametrize(
    "kwargs",
    [
        {"headnote": "downweight"},  # no reranker
        {"candidates": 60},  # > top_k
        {"top_n": 0},
        {"mode": "dense_only", "rrf_k": 60},
        {"rrf_k": 0},
        {"variant": "fixed", "headnote": "drop"},
        {"name": "Bad Name"},
        {"mode": "semantic"},
    ],
)
def test_invalid_specs_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ExperimentSpec(**{"name": "x", "label": "x", **kwargs})


def test_override_revalidates_and_short_names() -> None:
    spec = ExperimentSpec(name="x", label="x", reranker=MINILM)
    assert override(spec, candidates=50).candidates == 50
    with pytest.raises(ValueError):
        override(spec, candidates=5, top_n=6)
    assert spec.reranker_short == "minilm"
    assert override(spec, reranker=None).reranker_short == "none"
    with pytest.raises(ValueError, match="unknown suite"):
        get_suite("nope")


# =========================================================================== calibrate
S = [
    GateSample("a1", True, 5.0, True),
    GateSample("a2", True, 3.0, True),
    GateSample("a3", True, 1.0, False),
    GateSample("a4", True, -1.0, True),
    GateSample("u1", False, -4.0),
    GateSample("u2", False, -2.0),
    GateSample("u3", False, 2.0),
    GateSample("u4", False, None),
]


def test_sigmoid_logit_inverse_and_stable() -> None:
    assert logit(sigmoid(1.7)) == pytest.approx(1.7)
    assert sigmoid(-1000) == 0.0 and sigmoid(1000) == 1.0
    with pytest.raises(ValueError):
        logit(1.0)


def test_candidate_thresholds_are_midpoints() -> None:
    assert candidate_thresholds(S) == [-5.0, -3.0, -1.5, 0.0, 1.5, 2.5, 4.0, 6.0]


def test_rates_by_hand() -> None:
    r = rates_at(S, 0.0)  # answer a1, a2, a3; unanswerable u3 passes
    assert r.false_answer_rate == 0.25
    assert r.false_abstain_rate == 0.25
    assert r.answered_with_relevant_rate == 0.5  # a1, a2 (a3 answered without relevant source)
    assert r.correct_abstention_rate == 0.75


def test_choose_threshold_respects_budget() -> None:
    assert choose_threshold(S, 0.10).threshold_logit == -1.5
    assert choose_threshold(S, 0.50).threshold_logit == 2.5  # FA 0 once 2 blocks allowed
    assert youden_threshold(S).threshold_logit == -1.5


def test_auroc_by_hand_and_none_is_lowest() -> None:
    assert auroc(S) == pytest.approx(14 / 16)
    perfect = [GateSample("a", True, 1.0), GateSample("u", False, None)]
    assert auroc(perfect) == 1.0


def test_leave_one_out_and_small_classes() -> None:
    assert leave_one_out(S, 0.10) == (0.5, 0.25)
    tiny = [GateSample("a", True, 1.0), GateSample("b", True, 2.0), GateSample("u", False, 0.0)]
    with pytest.raises(ValueError, match=">= 2"):
        leave_one_out(tiny)
    rep = calibrate(tiny, "m")
    assert rep.loo_false_answer_rate is None


def test_calibrate_report_fields() -> None:
    rep = calibrate(S, "minilm", current_sigmoid=0.3)
    assert rep.current is not None
    assert rep.current.threshold_logit == pytest.approx(math.log(0.3 / 0.7))
    assert rep.unanswerable_max_logit == 2.0
    assert rep.answerable_min_logit == -1.0
    with pytest.raises(ValueError, match="answerable AND unanswerable"):
        calibrate([GateSample("a", True, 1.0)], "m")


# =========================================================================== report
GOLD = {"q1": {"D1"}, "q2": {"D2", "D3"}, "q3": {"D4"}}
RUNS = {
    "a1-dense-fixed": {"q1": ["X", "D1"], "q2": ["X", "Y", "D2"], "q3": ["X"]},
    "a2-paragraph": {"q1": ["D1"], "q2": ["X", "D2"], "q3": ["X", "D4"]},
}


def make_results() -> list[ExperimentResult]:
    out = []
    lat = {"embed": latency_summary([40, 42]), "total": latency_summary([150, 175])}
    for spec in SUITES["ablation"][:2]:
        pq = {q: score_query(RUNS[spec.name][q], rel) for q, rel in GOLD.items()}
        out.append(
            ExperimentResult(spec, pq, summarize(list(pq.values())), lat, {q: None for q in GOLD})
        )
    return out


def test_refs_helpers() -> None:
    res = make_results()
    assert previous_row_refs(res) == {"a1-dense-fixed": None, "a2-paragraph": "a1-dense-fixed"}
    assert first_row_refs(res) == {"a1-dense-fixed": None, "a2-paragraph": "a1-dense-fixed"}


def test_paired_delta_sign_and_mismatch() -> None:
    a1, a2 = make_results()
    diff, lo, hi = paired_delta(a2, a1, "recall@10")
    assert diff == pytest.approx((0 + 0 + 1) / 3)  # only q3 improves recall
    assert lo <= diff <= hi
    short = ExperimentResult(a2.spec, {"q1": a2.per_query["q1"]}, a2.summary, {}, {})
    with pytest.raises(ValueError, match="different questions"):
        paired_delta(short, a1, "recall@10")


def test_metrics_table_shape() -> None:
    tbl = metrics_table(make_results(), refs=None, ci=False)
    assert tbl[0].startswith("| Configuration | Recall@10 | MRR | nDCG@10 |")
    assert "| dense + fixed chunks (with headers) | 0.500 |" in tbl[2]
    assert "baseline" in tbl[2] and "(a1-dense-fixed)" in tbl[3]
    assert tbl[-1].startswith("n = 3 answerable")
    widths = {line.count("|") for line in tbl[:4]}
    assert len(widths) == 1  # every row as wide as the header


def test_render_report_sections() -> None:
    cal = calibrate(S, "minilm", current_sigmoid=0.3)
    md = render_report("T", make_results(), {"git": "abc"}, calibration=[cal])
    for heading in (
        "# T",
        "- **git**: abc",
        "## Retrieval quality",
        "## Latency by stage",
        "## Gate calibration",
    ):
        assert heading in md
    assert "## Headnotes as sources" not in md  # no headnote data in these results
