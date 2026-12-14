"""Document-level retrieval metrics, latency percentiles and bootstrap intervals (Phase 6).

Pure functions only: no I/O, no settings, no Qdrant. run_eval.py feeds them the ranked doc_ids
of each query's chunks (in retrieval/rerank order) and the golden set's relevant_doc_ids.

Conventions (documented once here, relied on everywhere):
- Every ranking metric first DEDUPES the ranked list to documents: a doc keeps the rank of its
  first chunk. A judgment with 5 matching chunks counts once, so it can't flood the top-k.
- Relevance is binary (a doc is relevant or not); the golden set has no graded labels.
- Precision@k divides by k even when fewer than k docs came back (a short list is penalised).
- Ranking metrics are defined only for answerable questions (non-empty relevant set);
  unanswerable questions are scored by the confidence gate, not here.
- Percentiles use the nearest-rank method: the result is always an observed value, which is
  what "p95 = 2.4 s" should mean when n is small.
"""

from __future__ import annotations

import math
import random
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

DEFAULT_KS: tuple[int, ...] = (5, 10)


# --------------------------------------------------------------------------- doc-level ranking
def dedupe_docs(doc_ids: Iterable[str]) -> list[str]:
    """Collapse a chunk-level ranking to a doc-level ranking, keeping first-occurrence order."""
    seen: set[str] = set()
    out: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def _relevant_set(relevant: Collection[str]) -> set[str]:
    rel = set(relevant)
    if not rel:
        # Silently returning 0.0 would drag averages down if an unanswerable question slipped
        # into the ranking metrics; failing loudly catches that bug in run_eval.
        raise ValueError("ranking metrics need at least one relevant doc (answerable question)")
    return rel


def _top_k(ranked: Iterable[str], k: int) -> list[str]:
    _check_k(k)
    return dedupe_docs(ranked)[:k]


def recall_at_k(ranked: Iterable[str], relevant: Collection[str], k: int) -> float:
    """Share of the relevant docs that appear in the top k docs."""
    rel = _relevant_set(relevant)
    return len(set(_top_k(ranked, k)) & rel) / len(rel)


def precision_at_k(ranked: Iterable[str], relevant: Collection[str], k: int) -> float:
    """Share of the k slots filled by relevant docs (denominator is k, not len(list))."""
    rel = _relevant_set(relevant)
    return len(set(_top_k(ranked, k)) & rel) / k


def hit_at_k(ranked: Iterable[str], relevant: Collection[str], k: int) -> float:
    """1.0 if any relevant doc is in the top k, else 0.0 (a.k.a. hit rate / success@k)."""
    rel = _relevant_set(relevant)
    return 1.0 if any(d in rel for d in _top_k(ranked, k)) else 0.0


def reciprocal_rank(
    ranked: Iterable[str], relevant: Collection[str], k: int | None = None
) -> float:
    """1 / rank of the first relevant doc (1-based), 0.0 if none within the cutoff.

    k=None looks at the whole returned list (top_k=50 docs at most in LexSC), which is the
    usual MRR definition; pass k to get MRR@k.
    """
    rel = _relevant_set(relevant)
    docs = dedupe_docs(ranked) if k is None else _top_k(ranked, k)
    for rank, doc_id in enumerate(docs, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Iterable[str], relevant: Collection[str], k: int) -> float:
    """Binary-gain nDCG@k: DCG = sum 1/log2(rank+1) over relevant hits, divided by the ideal.

    The ideal ranking puts min(len(relevant), k) relevant docs in ranks 1..n, so a question
    with 3 relevant docs can reach 1.0 only if all 3 occupy the top 3 slots.
    """
    rel = _relevant_set(relevant)
    docs = _top_k(ranked, k)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, d in enumerate(docs, start=1) if d in rel)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


def metric_names(ks: Sequence[int] = DEFAULT_KS) -> list[str]:
    """Stable column order for reports: per-k metrics for each k, then MRR."""
    names: list[str] = []
    for k in ks:
        names += [f"recall@{k}", f"precision@{k}", f"hit@{k}", f"ndcg@{k}"]
    return [*names, "mrr"]


def score_query(
    ranked: Sequence[str], relevant: Collection[str], ks: Sequence[int] = DEFAULT_KS
) -> dict[str, float]:
    """All ranking metrics for one answerable question, keyed like metric_names(ks)."""
    docs = dedupe_docs(ranked)  # dedupe once; the metric functions' own dedupe is then a no-op
    scores: dict[str, float] = {}
    for k in ks:
        scores[f"recall@{k}"] = recall_at_k(docs, relevant, k)
        scores[f"precision@{k}"] = precision_at_k(docs, relevant, k)
        scores[f"hit@{k}"] = hit_at_k(docs, relevant, k)
        scores[f"ndcg@{k}"] = ndcg_at_k(docs, relevant, k)
    scores["mrr"] = reciprocal_rank(docs, relevant)
    return scores


# --------------------------------------------------------------------------- latency
def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least p% of samples <= it."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 < p <= 100:
        raise ValueError(f"p must be in (0, 100], got {p}")
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))  # 1-based
    return ordered[rank - 1]


@dataclass(frozen=True)
class LatencySummary:
    n: int
    p50: float
    p95: float
    mean: float
    max: float


def latency_summary(values_ms: Sequence[float]) -> LatencySummary:
    """p50/p95/mean/max of per-query timings in ms. n is kept so reports can show it:
    with n=30, p95 is simply the 2nd-slowest query."""
    return LatencySummary(
        n=len(values_ms),
        p50=percentile(values_ms, 50),
        p95=percentile(values_ms, 95),
        mean=sum(values_ms) / len(values_ms),
        max=max(values_ms),
    )


# --------------------------------------------------------------------------- uncertainty
def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile-bootstrap CI for the mean of per-query scores.

    Resample the questions with replacement, recompute the mean, take the alpha/2 and
    1-alpha/2 quantiles of those means. A fixed seed makes every report reproducible.
    """
    if not values:
        raise ValueError("bootstrap of an empty sequence")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    alpha = 1 - confidence
    lo = means[math.floor(alpha / 2 * n_resamples)]
    hi = means[math.ceil((1 - alpha / 2) * n_resamples) - 1]
    return lo, hi


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of (b - a) per question plus its bootstrap CI: (diff, lo, hi).

    Pairing matters: both systems answered the SAME questions, so per-question differences
    cancel out question difficulty. If the CI excludes 0, b really beats (or loses to) a.
    """
    if len(a) != len(b):
        raise ValueError(f"paired samples differ in length: {len(a)} vs {len(b)}")
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    lo, hi = bootstrap_ci(diffs, n_resamples, confidence, seed)
    return sum(diffs) / len(diffs), lo, hi


@dataclass(frozen=True)
class MetricSummary:
    mean: float
    lo: float
    hi: float
    n: int


def summarize(
    per_query: Sequence[Mapping[str, float]],
    names: Sequence[str] | None = None,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, MetricSummary]:
    """Macro-average each metric over questions, with a bootstrap 95% CI."""
    if not per_query:
        raise ValueError("no per-query scores to summarize")
    keys = list(names) if names is not None else list(per_query[0])
    out: dict[str, MetricSummary] = {}
    for key in keys:
        vals = [q[key] for q in per_query]
        lo, hi = bootstrap_ci(vals, n_resamples=n_resamples, seed=seed)
        out[key] = MetricSummary(mean=sum(vals) / len(vals), lo=lo, hi=hi, n=len(vals))
    return out
