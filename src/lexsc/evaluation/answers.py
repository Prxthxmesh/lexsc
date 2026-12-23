"""End-to-end answer evaluation on the golden set (Phase 7).

    golden question -> retrieve + rerank + gate -> generate -> verify -> judge -> outcome
    outcomes -> summarize() -> render_answers_report()   (run_eval.py `answers` writes them)

Metrics, each with its own denominator (k / n is always shown, with a 95% Wilson interval):
- Correct abstention: unanswerable questions that abstained / unanswerable questions.
  False abstention: answerable questions that abstained / answerable questions. Both split by
  layer: the gate (below_threshold, no_citable_passage) vs the model (model_declined).
- Citation hygiene (deterministic, verify.py, over answered questions): invalid citation rate
  (pooled over citations), uncited claims (pooled over claim sentences), quote mismatches,
  strict pass rate (answers with no invalid label, no uncited claim, no bad quote).
- Judge metrics (judge.py): citation accuracy (pooled over (sentence, source) pairs),
  faithfulness (mean over answered questions; uncited claims score 0), key-point coverage
  (answerable answered questions; plus an end-to-end figure where an abstention covers 0).
- Grounding: answered answerable questions whose cited sources include a judgment labelled
  relevant in the golden set.
- Cost and latency: generator tokens / cost per query (the production cost) separately from
  judge tokens / cost (evaluation overhead); LLM time and time-to-first-token over live calls.

Pure: every expensive dependency (retrieval, generator, judge) is injected, so tests run the
whole loop with fakes.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from lexsc.evaluation.judge import (
    SUPPORT_VERDICTS,
    Judge,
    SupportPair,
    citation_accuracy,
    faithfulness,
    keypoint_coverage,
    pairs_from,
)
from lexsc.generation.verify import verify_answer

if TYPE_CHECKING:
    from lexsc.evaluation.golden import GoldenQuestion
    from lexsc.generation.generate import GenerationResult, Generator
    from lexsc.retrieval.rerank import RerankResult

Retrieve = Callable[["GoldenQuestion"], "tuple[RerankResult, dict[str, float]]"]
GATE_REASONS = ("below_threshold", "no_citable_passage")

# Rough per-question token use, for the budget check BEFORE a run (cache hits ignored, so
# the estimate is pessimistic). Measured on the first real answer: 2,258 + 271 tokens.
EST_GENERATION_TOKENS = 3_000
EST_PAIRS_PER_ANSWER = 8
EST_JUDGE_TOKENS_PER_CALL = 900


# --------------------------------------------------------------------------- records


@dataclass
class QuestionOutcome:
    qid: str
    category: str
    answerable: bool
    status: str  # "answered" | "abstained"
    abstain_reason: str | None
    answer: str
    sources: list[dict[str, Any]]  # label, reference, doc_id, relevant
    cited_relevant: bool | None  # answered + answerable: a cited source is a relevant doc
    verification: dict[str, Any] = field(default_factory=dict)
    uncited_sentences: list[str] = field(default_factory=list)
    pairs: list[dict[str, Any]] = field(default_factory=list)  # judged (sentence, source)
    keypoints: list[dict[str, Any]] = field(default_factory=list)
    faithfulness: float | None = None
    citation: dict[str, Any] = field(default_factory=dict)
    generation: dict[str, Any] = field(default_factory=dict)  # tokens, cost, cached, timings
    judge_usage: dict[str, Any] = field(default_factory=dict)
    retrieval_ms: dict[str, float] = field(default_factory=dict)

    @property
    def answered(self) -> bool:
        return self.status == "answered"


@dataclass
class AnswerRun:
    outcomes: list[QuestionOutcome]
    judged: list[tuple[SupportPair, str]]  # every (pair, judge verdict), for the label sheet

    def to_dict(self) -> dict[str, Any]:
        return {"outcomes": [asdict(o) for o in self.outcomes],
                "judged": [{"pair_id": p.pair_id, **asdict(p), "verdict": v}
                           for p, v in self.judged]}


# ------------------------------------------------------------------------- evaluator


class AnswerEvaluator:
    def __init__(self, retrieve: Retrieve, generator: Generator, judge: Judge | None = None,
                 *, log: Callable[[str], None] = print) -> None:
        self.retrieve, self.generator, self.judge, self.log = retrieve, generator, judge, log

    def run(self, questions: Sequence[GoldenQuestion]) -> AnswerRun:
        outcomes: list[QuestionOutcome] = []
        judged: list[tuple[SupportPair, str]] = []
        for i, q in enumerate(questions, 1):
            rr, retrieval_ms = self.retrieve(q)
            result = self.generator.answer(q.question, rr)
            outcome, pairs = self._score(q, result, retrieval_ms)
            outcomes.append(outcome)
            judged += pairs
            self.log(f"  [{i}/{len(questions)}] {q.id:<14} {outcome.status:<9} "
                     f"{outcome.abstain_reason or '':<19} faith={_fmt(outcome.faithfulness)}"
                     f"{' (cached)' if result.cached else ''}")
        return AnswerRun(outcomes, judged)

    def _score(self, q: GoldenQuestion, result: GenerationResult,
               retrieval_ms: dict[str, float]) -> tuple[QuestionOutcome, list]:
        relevant = set(q.relevant_doc_ids)
        sources = [{"label": s.label, "reference": s.reference, "doc_id": s.doc_id,
                    "relevant": s.doc_id in relevant} for s in result.sources]
        outcome = QuestionOutcome(
            qid=q.id, category=q.category, answerable=q.answerable, status=result.status,
            abstain_reason=result.abstain_reason, answer=result.answer, sources=sources,
            cited_relevant=None,
            generation={"model": result.model, "prompt_tokens": result.usage.prompt_tokens,
                        "completion_tokens": result.usage.completion_tokens,
                        "cost_usd": result.usage.cost_usd, "cached": result.cached,
                        "truncated": result.truncated, "finish_reason": result.finish_reason,
                        "timings_ms": dict(result.timings_ms)},
            retrieval_ms=dict(retrieval_ms),
        )
        if result.status != "answered":
            return outcome, []
        report = verify_answer(result.answer, result.sources)
        outcome.verification = report.summary()
        outcome.uncited_sentences = [s.text for s in report.uncited_claims]
        cited_docs = {c.doc_id for c in report.citations if c.valid}
        if q.answerable:
            outcome.cited_relevant = bool(cited_docs & relevant)
        if self.judge is None:
            return outcome, []

        tokens = Counter()
        judged = []
        verdicts: dict[tuple[int, str], str] = {}
        for pair in pairs_from(q.id, q.question, report, result.sources):
            v = self.judge.support(pair)
            verdicts[(pair.sentence_index, pair.label)] = v.verdict
            judged.append((pair, v.verdict))
            outcome.pairs.append({"pair_id": pair.pair_id, "label": pair.label,
                                  "doc_id": pair.doc_id, "location": pair.location,
                                  "sentence": pair.sentence, "verdict": v.verdict,
                                  "reason": v.reason})
            tokens.update(prompt=v.prompt_tokens, completion=v.completion_tokens,
                          calls=1, cached=int(v.cached))
            tokens["cost_usd_micro"] += round(v.cost_usd * 1e6)
        outcome.citation = citation_accuracy(verdicts.values())
        outcome.faithfulness = faithfulness(report, verdicts)["faithfulness"]
        if q.answerable:
            for keypoint in q.answer_keypoints:
                v = self.judge.keypoint(q.question, result.answer, keypoint)
                outcome.keypoints.append({"keypoint": keypoint, "verdict": v.verdict,
                                          "reason": v.reason})
                tokens.update(prompt=v.prompt_tokens, completion=v.completion_tokens,
                              calls=1, cached=int(v.cached))
                tokens["cost_usd_micro"] += round(v.cost_usd * 1e6)
        outcome.judge_usage = {"calls": tokens["calls"], "cached": tokens["cached"],
                               "prompt_tokens": tokens["prompt"],
                               "completion_tokens": tokens["completion"],
                               "cost_usd": tokens["cost_usd_micro"] / 1e6}
        return outcome, judged


# --------------------------------------------------------------------------- summary


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for k successes in n: sensible even for k = 0 or k = n."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": wilson(k, n)}


def _nearest_rank(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered), max(1, math.ceil(q / 100 * len(ordered)))) - 1]


def _mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def summarize(outcomes: Sequence[QuestionOutcome]) -> dict[str, Any]:
    ans = [o for o in outcomes if o.answerable]
    una = [o for o in outcomes if not o.answerable]
    answered = [o for o in outcomes if o.answered]
    answered_ans = [o for o in ans if o.answered]

    def layer(group: Sequence[QuestionOutcome], reasons: Sequence[str]) -> int:
        return sum(o.abstain_reason in reasons for o in group)

    citations = sum(o.verification.get("citations", 0) for o in answered)
    invalid = sum(o.verification.get("invalid_citations", 0) for o in answered)
    claims = sum(o.verification.get("claims", 0) for o in answered)
    uncited = sum(o.verification.get("uncited_claims", 0) for o in answered)
    pair_verdicts = [p["verdict"] for o in answered for p in o.pairs]
    kp_answered = [k["verdict"] for o in answered_ans for k in o.keypoints]
    # End to end: an abstained answerable question conveys none of its key points.
    end_to_end = [(keypoint_coverage([k["verdict"] for k in o.keypoints]) or 0.0)
                  if o.answered else 0.0 for o in ans]
    llm_calls = [o for o in outcomes if o.generation["model"]]  # incl. model_declined
    live = [o.generation for o in llm_calls if not o.generation["cached"]]
    gen_cost = sum(o.generation["cost_usd"] for o in outcomes)
    judge_cost = sum(o.judge_usage.get("cost_usd", 0.0) for o in outcomes)
    return {
        "questions": len(outcomes),
        "abstention": {
            "correct_abstention": _rate(sum(not o.answered for o in una), len(una)),
            "false_abstention": _rate(sum(not o.answered for o in ans), len(ans)),
            "false_answers": _rate(sum(o.answered for o in una), len(una)),
            "unanswerable_by_layer": {"gate": layer(una, GATE_REASONS),
                                      "model": layer(una, ("model_declined",))},
            "answerable_by_layer": {"gate": layer(ans, GATE_REASONS),
                                    "model": layer(ans, ("model_declined",))},
            "reasons": dict(Counter(o.abstain_reason for o in outcomes if not o.answered)),
        },
        "hygiene": {
            "answered": len(answered),
            "invalid_citations": _rate(invalid, citations),
            "uncited_claims": _rate(uncited, claims),
            "quote_mismatches": sum(o.verification.get("quote_mismatches", 0)
                                    for o in answered),
            "strict_pass": _rate(sum(bool(o.verification.get("passed")) for o in answered),
                                 len(answered)),
            "truncated": sum(o.generation["truncated"] for o in answered),
        },
        "judge": {
            "citation_accuracy": citation_accuracy(pair_verdicts),
            "faithfulness_mean": _mean([o.faithfulness for o in answered]),
            "keypoint_coverage_answered": keypoint_coverage(kp_answered),
            "keypoint_coverage_end_to_end": _mean(end_to_end) if ans else None,
            "judge_errors": sum(v == "error" for v in pair_verdicts),
        },
        "grounding": _rate(sum(bool(o.cited_relevant) for o in answered_ans),
                           len(answered_ans)),
        "cost": {
            "llm_calls": len(llm_calls),
            "cached_calls": sum(o.generation["cached"] for o in llm_calls),
            "generation_usd": gen_cost,
            "generation_usd_per_live_call": (gen_cost / len(live)) if live else None,
            "generation_usd_per_question": gen_cost / len(outcomes) if outcomes else None,
            "generation_tokens": sum(o.generation["prompt_tokens"]
                                     + o.generation["completion_tokens"] for o in outcomes),
            "judge_usd": judge_cost,
            "judge_calls": sum(o.judge_usage.get("calls", 0) for o in outcomes),
            "judge_tokens": sum(o.judge_usage.get("prompt_tokens", 0)
                                + o.judge_usage.get("completion_tokens", 0)
                                for o in outcomes),
        },
        "latency_ms": {
            "live_calls": len(live),
            "llm_p50": _nearest_rank([g["timings_ms"].get("llm", 0) for g in live], 50),
            "llm_p95": _nearest_rank([g["timings_ms"].get("llm", 0) for g in live], 95),
            "ttft_p50": _nearest_rank([g["timings_ms"]["ttft"] for g in live
                                       if "ttft" in g["timings_ms"]], 50),
            "retrieval_p50": _nearest_rank([o.retrieval_ms.get("total", 0)
                                            for o in outcomes], 50),
        },
    }


def estimate_run_tokens(questions: Sequence[GoldenQuestion], *, judge: bool) -> dict[str, int]:
    """Pessimistic token estimate (no cache hits) for the daily-budget check."""
    gen = len(questions) * EST_GENERATION_TOKENS
    judge_tokens = 0
    if judge:
        answerable = [q for q in questions if q.answerable]
        calls = len(answerable) * EST_PAIRS_PER_ANSWER + sum(
            len(q.answer_keypoints) for q in answerable)
        judge_tokens = calls * EST_JUDGE_TOKENS_PER_CALL
    return {"generation": gen, "judge": judge_tokens}


# ---------------------------------------------------------------------------- report


def _fmt(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "–"
    return f"{100 * x:.0f}%" if pct else f"{x:.3f}"


def _rate_cell(r: dict[str, Any]) -> str:
    if not r["n"]:
        return "–"
    lo, hi = r["ci95"]
    return f"{r['k']}/{r['n']} = {100 * r['rate']:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def render_answers_report(title: str, summary: dict[str, Any],
                          outcomes: Sequence[QuestionOutcome], meta: dict[str, object],
                          agreement: dict[str, Any] | None = None) -> str:
    a, h, j, c, lat = (summary[k] for k in ("abstention", "hygiene", "judge", "cost",
                                            "latency_ms"))
    lines = [f"# {title}", ""]
    lines += [f"- **{k}**: {v}" for k, v in meta.items()]
    lines += ["", "## Abstention (all questions)", "",
              "| Metric | k/n = rate [95% Wilson CI] | gate | model |", "|---|---|---:|---:|",
              f"| Correct abstention (unanswerable) | {_rate_cell(a['correct_abstention'])} | "
              f"{a['unanswerable_by_layer']['gate']} | {a['unanswerable_by_layer']['model']} |",
              f"| False answers (unanswerable answered) | "
              f"{_rate_cell(a['false_answers'])} | – | – |",
              f"| False abstention (answerable) | {_rate_cell(a['false_abstention'])} | "
              f"{a['answerable_by_layer']['gate']} | {a['answerable_by_layer']['model']} |",
              "", "## Answers (answered questions)", "",
              "| Metric | Value |", "|---|---|",
              f"| Answered | {h['answered']} |",
              f"| Invalid citations (of all citations) | {_rate_cell(h['invalid_citations'])} |",
              f"| Uncited claim sentences (of all claims) | {_rate_cell(h['uncited_claims'])} |",
              f"| Quote mismatches | {h['quote_mismatches']} |",
              f"| Strict pass (no invalid, uncited or misquoted) | "
              f"{_rate_cell(h['strict_pass'])} |",
              f"| Truncated answers | {h['truncated']} |",
              f"| Cites a relevant judgment (answerable answered) | "
              f"{_rate_cell(summary['grounding'])} |"]
    ca = j["citation_accuracy"]
    lines += [f"| Citation accuracy (judge; partial = ½) | {_fmt(ca['accuracy'])} over "
              f"{ca['pairs']} pairs (strict {_fmt(ca['strict'])}; "
              f"{ca['supported']}/{ca['partially_supported']}/{ca['not_supported']} s/p/n) |",
              f"| Faithfulness (judge; uncited = 0), mean | {_fmt(j['faithfulness_mean'])} |",
              f"| Key-point coverage, answered / end-to-end | "
              f"{_fmt(j['keypoint_coverage_answered'])} / "
              f"{_fmt(j['keypoint_coverage_end_to_end'])} |",
              f"| Judge errors (unparseable or truncated) | {j['judge_errors']} |"]
    lines += ["", "## Judge validation", ""]
    if agreement and agreement.get("n"):
        lines += [f"Human labels on {agreement['n']} pairs (stratified by judge verdict, so rare "
                  "verdicts are over-represented): agreement "
                  f"{_fmt(agreement['agreement'], True)}, Cohen's κ {_fmt(agreement['kappa'])}; "
                  f"supported-vs-not agreement {_fmt(agreement['binary_agreement'], True)}, "
                  f"κ {_fmt(agreement['binary_kappa'])}.", "",
                  "Confusion (human -> judge): " + ", ".join(
                      f"{k} {v}" for k, v in agreement["confusion"].items())]
    else:
        lines += ["**Not validated yet**: label the sheet written next to this report and "
                  "re-run with `--labels`. Judge-based numbers above are provisional."]
    lines += ["", "## Cost and latency", "",
              f"- Generation: {c['llm_calls']} LLM calls ({c['cached_calls']} cached), "
              f"{c['generation_tokens']:,} tokens, ${c['generation_usd']:.4f} "
              f"(${c['generation_usd_per_live_call'] or 0:.5f} per live call, "
              f"${c['generation_usd_per_question'] or 0:.5f} per question incl. gate "
              "abstentions; cached calls cost 0, so a re-run reports less than a cold run)",
              f"- Judge (evaluation only): {c['judge_calls']} calls, {c['judge_tokens']:,} "
              f"tokens, ${c['judge_usd']:.4f}",
              f"- LLM time over {lat['live_calls']} live calls: p50 {_fmt_ms(lat['llm_p50'])}, "
              f"p95 {_fmt_ms(lat['llm_p95'])}; time to first token p50 "
              f"{_fmt_ms(lat['ttft_p50'])}; retrieval + rerank p50 "
              f"{_fmt_ms(lat['retrieval_p50'])}",
              "", "## Per question", "",
              "| Question | Category | Outcome | Claims | Uncited | Invalid | Cit. acc. | "
              "Faith. | Key points | Relevant cited |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for o in outcomes:
        v = o.verification
        outcome = "answered" if o.answered else f"abstained ({o.abstain_reason})"
        kps = [k["verdict"] for k in o.keypoints]
        kp = f"{sum(k == 'covered' for k in kps)}/{len(kps)}" if kps else "–"
        rel = "–" if o.cited_relevant is None else ("yes" if o.cited_relevant else "**no**")
        flag = "" if o.answerable else " ⚠" if o.answered else ""
        lines.append(
            f"| {o.qid}{flag} | {o.category} | {outcome} | {v.get('claims', '–')} | "
            f"{v.get('uncited_claims', '–')} | {v.get('invalid_citations', '–')} | "
            f"{_fmt(o.citation.get('accuracy'))} | {_fmt(o.faithfulness)} | {kp} | {rel} |")
    lines += ["", "⚠ = unanswerable question that was answered (false answer).", ""]
    return "\n".join(lines)


def _fmt_ms(x: float | None) -> str:
    return "–" if x is None else f"{x / 1000:.2f} s" if x >= 1000 else f"{x:.0f} ms"


__all__ = [
    "SUPPORT_VERDICTS", "AnswerEvaluator", "AnswerRun", "QuestionOutcome",
    "estimate_run_tokens", "render_answers_report", "summarize", "wilson",
]
