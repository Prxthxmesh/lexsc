"""Confidence-gate calibration on the golden set (Phase 6). Pure: no I/O, no models.

The gate answers a question only if the best rerank score clears a threshold. Calibration picks
that threshold from data: the best scores of ANSWERABLE vs UNANSWERABLE golden questions.

Two error rates at a threshold t (answer iff best_logit >= t):
    false_answer_rate  = unanswerable questions that pass the gate / #unanswerable
    false_abstain_rate = answerable questions that are blocked     / #answerable
correct_abstention_rate = 1 - false_answer_rate (the Phase 7 metric of the same name).

Selection rule (stated up front, not tuned after looking): the threshold with the lowest
false-answer rate whose false-abstain rate stays within a budget (default 10%). For a legal tool
a confident wrong answer costs more than an abstention, but abstaining on everything is useless,
hence the budget. Youden's J (max TPR - FPR) is reported alongside as a neutral reference.

Everything is done on LOGITS. MiniLM's sigmoid saturates (0.996-0.999 for most hits), so a
sigmoid threshold would need 4+ decimals to mean anything; the sigmoid value is still reported
because settings.gate.min_rerank_score is on that scale today.

With ~38 questions an in-sample threshold is optimistic, so a leave-one-out estimate is given:
each question is scored by a threshold chosen WITHOUT it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

NEG_INF = float("-inf")


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)  # stable for large negative x
    return z / (1.0 + z)


def logit(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"logit needs 0 < p < 1, got {p}")
    return math.log(p / (1.0 - p))


@dataclass(frozen=True)
class GateSample:
    qid: str
    answerable: bool
    best_logit: float | None  # None: nothing retrieved/scored -> always abstain
    has_relevant_source: bool | None = None  # answerable only: a relevant doc among sources

    @property
    def score(self) -> float:
        return NEG_INF if self.best_logit is None else self.best_logit


@dataclass(frozen=True)
class GateRates:
    threshold_logit: float
    n_answerable: int
    n_unanswerable: int
    false_answer_rate: float
    false_abstain_rate: float
    answered_with_relevant_rate: float | None  # answered AND a relevant source / #answerable

    @property
    def threshold_sigmoid(self) -> float:
        return sigmoid(self.threshold_logit)

    @property
    def correct_abstention_rate(self) -> float:
        return 1.0 - self.false_answer_rate


def _split(samples: Sequence[GateSample]) -> tuple[list[GateSample], list[GateSample]]:
    pos = [s for s in samples if s.answerable]
    neg = [s for s in samples if not s.answerable]
    if not pos or not neg:
        raise ValueError("calibration needs answerable AND unanswerable questions")
    return pos, neg


def rates_at(samples: Sequence[GateSample], threshold_logit: float) -> GateRates:
    pos, neg = _split(samples)
    answered_pos = [s for s in pos if s.score >= threshold_logit]
    known = [s for s in pos if s.has_relevant_source is not None]
    useful = None
    if len(known) == len(pos):
        useful = sum(bool(s.has_relevant_source) for s in answered_pos) / len(pos)
    return GateRates(
        threshold_logit=threshold_logit,
        n_answerable=len(pos),
        n_unanswerable=len(neg),
        false_answer_rate=sum(s.score >= threshold_logit for s in neg) / len(neg),
        false_abstain_rate=1.0 - len(answered_pos) / len(pos),
        answered_with_relevant_rate=useful,
    )


def candidate_thresholds(samples: Sequence[GateSample]) -> list[float]:
    """Midpoints between consecutive distinct finite scores, plus one below and one above.

    Every threshold inside the same gap gives the same rates; the midpoint keeps the largest
    margin on both sides, which matters when the threshold is applied to new questions.
    """
    finite = sorted({s.score for s in samples if s.score != NEG_INF})
    if not finite:
        return [0.0]
    mids = [(a + b) / 2 for a, b in zip(finite, finite[1:], strict=False)]
    return [finite[0] - 1.0, *mids, finite[-1] + 1.0]


def sweep(samples: Sequence[GateSample]) -> list[GateRates]:
    return [rates_at(samples, t) for t in candidate_thresholds(samples)]


def choose_threshold(samples: Sequence[GateSample], max_false_abstain: float = 0.10) -> GateRates:
    """Lowest false-answer rate with false-abstain <= budget; ties -> fewer abstains, lower t."""
    feasible = [r for r in sweep(samples) if r.false_abstain_rate <= max_false_abstain + 1e-12]
    # The lowest candidate threshold answers everything (false_abstain 0), so feasible is never
    # empty unless some answerable question has no score at all and the budget is 0.
    if not feasible:
        raise ValueError(f"no threshold keeps false_abstain <= {max_false_abstain}")
    return min(
        feasible, key=lambda r: (r.false_answer_rate, r.false_abstain_rate, r.threshold_logit)
    )


def youden_threshold(samples: Sequence[GateSample]) -> GateRates:
    """Max J = TPR - FPR = (1 - false_abstain) - false_answer; ties -> lower threshold."""
    return max(
        sweep(samples),
        key=lambda r: (1 - r.false_abstain_rate - r.false_answer_rate, -r.threshold_logit),
    )


def auroc(samples: Sequence[GateSample]) -> float:
    """P(random answerable scores above random unanswerable); ties count 1/2. 1.0 = separable."""
    pos, neg = _split(samples)
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p.score > n.score else 0.5 if p.score == n.score else 0.0
    return wins / (len(pos) * len(neg))


def leave_one_out(
    samples: Sequence[GateSample], max_false_abstain: float = 0.10
) -> tuple[float, float]:
    """(false_answer_rate, false_abstain_rate) when each question's gate uses a threshold
    chosen on the OTHER questions. Honest small-sample estimate of the deployed rule."""
    pos, neg = _split(samples)
    if len(pos) < 2 or len(neg) < 2:
        # holding out the only member of a class leaves nothing to choose a threshold from
        raise ValueError("leave-one-out needs >= 2 answerable and >= 2 unanswerable questions")
    false_answers = false_abstains = 0
    for i, held in enumerate(samples):
        rest = [s for j, s in enumerate(samples) if j != i]
        t = choose_threshold(rest, max_false_abstain).threshold_logit
        passed = held.score >= t
        if held.answerable and not passed:
            false_abstains += 1
        elif not held.answerable and passed:
            false_answers += 1
    return false_answers / len(neg), false_abstains / len(pos)


@dataclass(frozen=True)
class CalibrationReport:
    model: str
    max_false_abstain: float
    auroc: float
    chosen: GateRates
    youden: GateRates
    loo_false_answer_rate: float | None  # None when a class has < 2 questions
    loo_false_abstain_rate: float | None
    current: GateRates | None  # rates at today's configured threshold, for comparison
    unanswerable_max_logit: float
    answerable_min_logit: float


def calibrate(
    samples: Sequence[GateSample],
    model: str,
    max_false_abstain: float = 0.10,
    current_sigmoid: float | None = None,
) -> CalibrationReport:
    pos, neg = _split(samples)
    current = None
    if current_sigmoid is not None:
        current = rates_at(samples, logit(current_sigmoid))
    loo_far: float | None = None
    loo_fab: float | None = None
    if len(pos) >= 2 and len(neg) >= 2:
        loo_far, loo_fab = leave_one_out(samples, max_false_abstain)
    return CalibrationReport(
        model=model,
        max_false_abstain=max_false_abstain,
        auroc=auroc(samples),
        chosen=choose_threshold(samples, max_false_abstain),
        youden=youden_threshold(samples),
        loo_false_answer_rate=loo_far,
        loo_false_abstain_rate=loo_fab,
        current=current,
        unanswerable_max_logit=max(s.score for s in neg),
        answerable_min_logit=min(s.score for s in pos),
    )
