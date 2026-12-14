"""Hand-computed checks for lexsc.evaluation.metrics.

Every expected number here was worked out on paper first (see comments). If a metric
definition changes, these tests should be the first thing to break.
"""

from __future__ import annotations

import math

import pytest

from lexsc.evaluation.metrics import (
    bootstrap_ci,
    dedupe_docs,
    hit_at_k,
    latency_summary,
    metric_names,
    ndcg_at_k,
    paired_bootstrap_diff,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_query,
    summarize,
)

# Chunk-level ranking with a duplicate doc: A appears twice, E is relevant but never retrieved.
RANKED = ["A", "A", "B", "C", "D"]
RELEVANT = {"B", "D", "E"}


# --------------------------------------------------------------------------- dedupe + worked case
def test_dedupe_keeps_first_occurrence_order() -> None:
    assert dedupe_docs(["A", "B", "A", "C", "B"]) == ["A", "B", "C"]


def test_worked_example_k3() -> None:
    # dedupe -> [A, B, C, D]; top-3 = [A, B, C]; only B (rank 2) is relevant.
    # DCG = 1/log2(3); IDCG = 1 + 1/log2(3) + 1/log2(4)
    scores = score_query(RANKED, RELEVANT, ks=(3,))
    idcg = 1 + 1 / math.log2(3) + 0.5
    assert scores["recall@3"] == pytest.approx(1 / 3)
    assert scores["precision@3"] == pytest.approx(1 / 3)
    assert scores["hit@3"] == 1.0
    assert scores["ndcg@3"] == pytest.approx((1 / math.log2(3)) / idcg)
    assert scores["ndcg@3"] == pytest.approx(0.29608, abs=1e-5)
    assert scores["mrr"] == pytest.approx(0.5)


def test_metric_names_order_matches_score_query_keys() -> None:
    names = metric_names((5, 10))
    assert names[:4] == ["recall@5", "precision@5", "hit@5", "ndcg@5"]
    assert names[-1] == "mrr"
    assert list(score_query(RANKED, RELEVANT, ks=(5, 10))) == names


# --------------------------------------------------------------------------- edge cases
def test_duplicates_do_not_count_twice() -> None:
    # Three chunks of B are ONE doc: 1 of 2 relevant found; 1 hit over k=3 slots.
    assert recall_at_k(["B", "B", "B"], {"B", "D"}, 3) == pytest.approx(0.5)
    assert precision_at_k(["B", "B", "B"], {"B", "D"}, 3) == pytest.approx(1 / 3)


def test_precision_divides_by_k_on_short_list() -> None:
    assert precision_at_k(["B"], {"B"}, 5) == pytest.approx(0.2)


def test_k_larger_than_list() -> None:
    # dedupe -> [A, B, C, D]; B and D found of {B, D, E}.
    assert recall_at_k(RANKED, RELEVANT, 10) == pytest.approx(2 / 3)


def test_nothing_relevant_retrieved_scores_zero() -> None:
    scores = score_query(["X", "Y"], {"B"}, ks=(5,))
    assert all(v == 0.0 for v in scores.values())


def test_perfect_ranking_has_ndcg_one() -> None:
    ranked = ["B", "D", "E", "A"]
    assert ndcg_at_k(ranked, RELEVANT, 3) == pytest.approx(1.0)
    assert ndcg_at_k(ranked, RELEVANT, 10) == pytest.approx(1.0)


def test_ndcg_ideal_is_capped_by_k() -> None:
    # 5 relevant docs but k=2: two relevant docs in ranks 1-2 is already ideal.
    assert ndcg_at_k(["R1", "R2", "X"], {"R1", "R2", "R3", "R4", "R5"}, 2) == pytest.approx(1.0)


def test_reciprocal_rank_full_list_and_cutoff() -> None:
    assert reciprocal_rank(["A", "C", "B"], {"B"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["A", "C", "B"], {"B"}, k=2) == 0.0


@pytest.mark.parametrize(
    "fn",
    [
        lambda r, rel: recall_at_k(r, rel, 5),
        lambda r, rel: precision_at_k(r, rel, 5),
        lambda r, rel: hit_at_k(r, rel, 5),
        lambda r, rel: ndcg_at_k(r, rel, 5),
        lambda r, rel: reciprocal_rank(r, rel),
    ],
    ids=["recall", "precision", "hit", "ndcg", "rr"],
)
def test_empty_relevant_set_raises(fn) -> None:
    # Unanswerable questions must never reach the ranking metrics.
    with pytest.raises(ValueError, match="relevant"):
        fn(["A"], set())


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError, match="k must be"):
        recall_at_k(["A"], {"A"}, 0)


# --------------------------------------------------------------------------- latency
def test_percentile_nearest_rank() -> None:
    values = list(range(1, 21))  # 1..20
    assert percentile(values, 50) == 10  # ceil(0.50 * 20) = 10th value
    assert percentile(values, 95) == 19  # ceil(0.95 * 20) = 19th value
    assert percentile(values, 100) == 20
    assert percentile([7.5], 95) == 7.5


@pytest.mark.parametrize(("values", "p"), [([], 50), ([1.0], 0), ([1.0], 101)])
def test_percentile_rejects_bad_input(values, p) -> None:
    with pytest.raises(ValueError):
        percentile(values, p)


def test_latency_summary() -> None:
    s = latency_summary([100, 120, 130, 900, 110])
    assert (s.n, s.p50, s.p95, s.max) == (5, 120, 900, 900)
    assert s.mean == pytest.approx(272.0)


# --------------------------------------------------------------------------- uncertainty
def test_bootstrap_of_constant_is_degenerate() -> None:
    assert bootstrap_ci([0.4] * 10) == pytest.approx((0.4, 0.4))


def test_bootstrap_is_seeded_and_brackets_mean() -> None:
    vals = [0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 0.25, 0.75]
    lo, hi = bootstrap_ci(vals, seed=7)
    assert (lo, hi) == bootstrap_ci(vals, seed=7)
    assert 0.0 <= lo <= sum(vals) / len(vals) <= hi <= 1.0


def test_paired_diff_requires_equal_lengths() -> None:
    with pytest.raises(ValueError, match="length"):
        paired_bootstrap_diff([1.0, 0.0], [1.0])


def test_paired_diff_of_identical_systems_is_zero() -> None:
    a = [0.2, 0.9, 0.5]
    assert paired_bootstrap_diff(a, a) == pytest.approx((0.0, 0.0, 0.0))


def test_summarize_means_n_and_name_subset() -> None:
    per_query = [{"mrr": 1.0, "hit@5": 1.0}, {"mrr": 0.5, "hit@5": 1.0}, {"mrr": 0.0, "hit@5": 0.0}]
    out = summarize(per_query, names=["mrr"])
    assert list(out) == ["mrr"]
    assert out["mrr"].mean == pytest.approx(0.5)
    assert out["mrr"].n == 3
    assert out["mrr"].lo <= 0.5 <= out["mrr"].hi


def test_summarize_empty_raises() -> None:
    with pytest.raises(ValueError):
        summarize([])
