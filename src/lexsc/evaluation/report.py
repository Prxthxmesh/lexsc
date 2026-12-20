"""Result records and markdown rendering for Phase 6 reports (pure: no I/O).

run_eval.py fills one ExperimentResult per spec, writes them as JSON, and calls render_report()
for the markdown. The README tables are copied from these reports, never typed by hand.

Conventions:
- Metric cells: mean, optionally with the bootstrap 95% CI as "0.812 [0.71, 0.90]".
- Delta column: paired bootstrap of (row - reference) per question. "*" marks a CI that
  excludes 0; without the star a difference is within noise for this golden set.
- Latency in ms, nearest-rank percentiles, with n shown once per table.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from lexsc.evaluation.calibrate import CalibrationReport, GateRates
from lexsc.evaluation.experiments import ExperimentSpec
from lexsc.evaluation.metrics import LatencySummary, MetricSummary, paired_bootstrap_diff

STAGES: tuple[str, ...] = ("embed", "search", "rerank", "total")
HEADLINE: tuple[str, ...] = ("recall@10", "mrr", "ndcg@10")
PRETTY: dict[str, str] = {
    "recall@10": "Recall@10",
    "recall@5": "Recall@5",
    "precision@10": "P@10",
    "precision@5": "P@5",
    "hit@10": "Hit@10",
    "hit@5": "Hit@5",
    "ndcg@10": "nDCG@10",
    "ndcg@5": "nDCG@5",
    "mrr": "MRR",
}


@dataclass(frozen=True)
class ExperimentResult:
    spec: ExperimentSpec
    per_query: dict[str, dict[str, float]]  # answerable qid -> metric -> value (golden order)
    summary: dict[str, MetricSummary]
    latency: dict[str, LatencySummary]  # stage -> summary over all timed runs
    best_logits: dict[str, float | None]  # every qid -> best rerank logit (None: no reranker)
    source_hit: MetricSummary | None = None  # hit over the top_n cited sources (answerable)
    headnote_share: float | None = None  # share of cited sources that are headnotes
    notes: tuple[str, ...] = field(default=())


# --------------------------------------------------------------------------- formatting
def fmt_metric(m: MetricSummary | None, ci: bool = True) -> str:
    if m is None:
        return "-"
    return f"{m.mean:.3f} [{m.lo:.2f}, {m.hi:.2f}]" if ci else f"{m.mean:.3f}"


def fmt_ms(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x:,.0f}" if x >= 10 else f"{x:.1f}"


def fmt_pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def fmt_delta(diff: float, lo: float, hi: float) -> str:
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{diff:+.3f} [{lo:+.2f}, {hi:+.2f}]{star}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> list[str]:
    """align: one char per column, 'l' or 'r'."""
    if len(align) != len(header) or any(len(r) != len(header) for r in rows):
        raise ValueError("table header, alignment and rows must have the same width")
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


# --------------------------------------------------------------------------- deltas
def paired_delta(
    row: ExperimentResult, ref: ExperimentResult, metric: str, seed: int = 0
) -> tuple[float, float, float]:
    """(mean diff, lo, hi) of row - ref on the SAME answerable questions."""
    if row.per_query.keys() != ref.per_query.keys():
        raise ValueError(f"{row.spec.name} and {ref.spec.name} scored different questions")
    qids = list(ref.per_query)
    a = [ref.per_query[q][metric] for q in qids]
    b = [row.per_query[q][metric] for q in qids]
    return paired_bootstrap_diff(a, b, seed=seed)


def previous_row_refs(results: Sequence[ExperimentResult]) -> dict[str, str | None]:
    """Each row compared with the row above it (ablation style); the first has no reference."""
    names = [r.spec.name for r in results]
    return {n: (names[i - 1] if i else None) for i, n in enumerate(names)}


def first_row_refs(results: Sequence[ExperimentResult]) -> dict[str, str | None]:
    """Every row compared with the first row (benchmark style)."""
    first = results[0].spec.name
    return {r.spec.name: (None if r.spec.name == first else first) for r in results}


# --------------------------------------------------------------------------- tables
def metrics_table(
    results: Sequence[ExperimentResult],
    metrics: Sequence[str] = HEADLINE,
    refs: Mapping[str, str | None] | None = None,
    delta_metric: str = "ndcg@10",
    ci: bool = True,
    latency: bool = True,
) -> list[str]:
    """One row per experiment: metrics, delta vs its reference row, warm total latency."""
    by_name = {r.spec.name: r for r in results}
    refs = first_row_refs(results) if refs is None else refs
    header = ["Configuration", *(PRETTY.get(m, m) for m in metrics)]
    header.append(f"Δ {PRETTY.get(delta_metric, delta_metric)} (vs)")
    if latency:
        header += ["p50 ms", "p95 ms"]
    rows: list[list[str]] = []
    for r in results:
        row = [r.spec.label, *(fmt_metric(r.summary.get(m), ci) for m in metrics)]
        ref_name = refs.get(r.spec.name)
        if ref_name is None:
            row.append("baseline")
        else:
            d = paired_delta(r, by_name[ref_name], delta_metric)
            row.append(f"{fmt_delta(*d)} ({by_name[ref_name].spec.name})")
        if latency:
            total = r.latency.get("total")
            row += [fmt_ms(total and total.p50), fmt_ms(total and total.p95)]
        rows.append(row)
    align = "l" + "r" * (len(header) - 1)
    n = len(results[0].per_query) if results else 0
    return [*_table(header, rows, align), "", f"n = {n} answerable questions; [95% bootstrap CI]."]


def latency_table(results: Sequence[ExperimentResult]) -> list[str]:
    """p50 / p95 per stage, warm. A '-' stage did not run (e.g. rerank without a reranker)."""
    header = ["Configuration"]
    for s in STAGES:
        header += [f"{s} p50", f"{s} p95"]
    rows = []
    for r in results:
        row = [r.spec.label]
        for s in STAGES:
            lat = r.latency.get(s)
            row += [fmt_ms(lat and lat.p50), fmt_ms(lat and lat.p95)]
        rows.append(row)
    n = max((lat.n for r in results for lat in r.latency.values()), default=0)
    return [*_table(header, rows, "l" + "r" * (len(header) - 1)), "", f"ms, warm, n = {n} runs."]


def headnote_table(results: Sequence[ExperimentResult], ci: bool = True) -> list[str]:
    header = ["Configuration", "Recall@10", "nDCG@10", "source hit@top_n", "headnote share"]
    rows = [
        [
            r.spec.label,
            fmt_metric(r.summary.get("recall@10"), ci),
            fmt_metric(r.summary.get("ndcg@10"), ci),
            fmt_metric(r.source_hit, ci),
            fmt_pct(r.headnote_share),
        ]
        for r in results
    ]
    return _table(header, rows, "lrrrr")


def _rates(r: GateRates | None) -> str:
    if r is None:
        return "-"
    return f"{fmt_pct(r.false_answer_rate)} / {fmt_pct(r.false_abstain_rate)}"


def _current_label(reports: Sequence[CalibrationReport]) -> str:
    """The configured gate the 'current' column was computed at (same for every row)."""
    cur = next((c.current for c in reports if c.current is not None), None)
    return "-" if cur is None else f"sigmoid {cur.threshold_sigmoid:.3g}"


def calibration_table(reports: Sequence[CalibrationReport]) -> list[str]:
    header = [
        "Reranker",
        "AUROC",
        "threshold logit (sigmoid)",
        "false answer / false abstain",
        "LOO false answer / abstain",
        "answered with relevant source",
        f"at current gate ({_current_label(reports)})",
    ]
    rows = []
    for c in reports:
        t = c.chosen
        rows.append(
            [
                c.model,
                f"{c.auroc:.3f}",
                f"{t.threshold_logit:+.2f} ({t.threshold_sigmoid:.4f})",
                _rates(t),
                f"{fmt_pct(c.loo_false_answer_rate)} / {fmt_pct(c.loo_false_abstain_rate)}",
                fmt_pct(t.answered_with_relevant_rate),
                _rates(c.current),
            ]
        )
    budget = fmt_pct(reports[0].max_false_abstain) if reports else "-"
    note = (
        f"Rule: lowest false-answer rate with false abstain <= {budget}. "
        "LOO = each question gated by a threshold chosen without it."
    )
    return [*_table(header, rows, "lrrrrrr"), "", note]


def stamp(meta: Mapping[str, object]) -> list[str]:
    """Reproducibility block: date, commit, golden fingerprint, Qdrant version, counts..."""
    return [f"- **{k}**: {v}" for k, v in meta.items()]


def render_report(
    title: str,
    results: Sequence[ExperimentResult],
    meta: Mapping[str, object],
    refs: Mapping[str, str | None] | None = None,
    calibration: Sequence[CalibrationReport] = (),
) -> str:
    """Full markdown for one suite run."""
    lines = [f"# {title}", "", *stamp(meta), "", "## Retrieval quality", ""]
    lines += metrics_table(results, refs=refs)
    lines += ["", "## Latency by stage", "", *latency_table(results)]
    if any(r.headnote_share is not None for r in results):
        lines += ["", "## Headnotes as sources", "", *headnote_table(results)]
    if calibration:
        lines += ["", "## Gate calibration", "", *calibration_table(calibration)]
    notes = [f"- {r.spec.name}: {n}" for r in results for n in r.notes]
    if notes:
        lines += ["", "## Notes", "", *notes]
    return "\n".join(lines) + "\n"
