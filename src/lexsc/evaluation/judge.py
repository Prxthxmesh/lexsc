"""LLM-as-judge for answer metrics, plus the tools to check the judge (Phase 7).

Evaluation only: nothing here runs at query time.

    verify.py report --pairs_from--> (claim sentence, ONE cited source) pairs
                     --Judge.support--> supported | partially_supported | not_supported
    golden answer_keypoints --Judge.keypoint--> covered | not_covered

Metrics (pure functions, so they can be recomputed from stored verdicts):
- citation_accuracy: over valid (sentence, source) pairs; partial = half credit. The strict
  share (partial = 0) is reported next to it.
- faithfulness: over CLAIM sentences. A claim is faithful if at least one of its cited sources
  supports it (partial only = half). An UNCITED claim counts as unfaithful: it cannot be
  faithful to a source (decision D7.x; "supportable from the sources" would be a different,
  weaker metric).
- keypoint_coverage: share of the golden key points the answer conveys.

The judge is itself measured: label_sheet() samples pairs for a human to label ([s] [p] [n]),
parse_labels() reads them back, agreement() reports raw agreement and Cohen's kappa. No judge
number should be reported without that agreement next to it.

One pair per call: small prompts (cheap, cacheable), and every verdict is attributable to one
sentence and one paragraph. Same plumbing as generate.py: injected completion function,
response cache, rate pacer, reasoning never requested or read.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

from lexsc.generation.generate import (
    CompleteFn,
    RatePacer,
    ResponseCache,
    _get,
    approx_tokens,
)
from lexsc.generation.prompts import Source
from lexsc.generation.verify import VerificationReport

if TYPE_CHECKING:
    from lexsc.config import JudgeSettings, Settings

SupportVerdict = Literal["supported", "partially_supported", "not_supported", "error"]
KeypointVerdict = Literal["covered", "not_covered", "error"]
SUPPORT_VERDICTS = ("supported", "partially_supported", "not_supported")
KEYPOINT_VERDICTS = ("covered", "not_covered")
_CREDIT = {"supported": 1.0, "partially_supported": 0.5, "not_supported": 0.0}
_MARKERS = re.compile(r"\s*\[\s*[Ss]\d+(?:\s*[,;]\s*[Ss]\d+)*\s*\]")
_JSON = re.compile(r"\{.*\}", re.S)


# --------------------------------------------------------------------------- prompts


@dataclass(frozen=True)
class JudgePrompt:
    version: str
    support_system: str
    support_user: str  # .format(question, sentence, case, location, passage)
    keypoint_system: str
    keypoint_user: str  # .format(question, keypoint, answer)


_SUPPORT_SYSTEM_V1 = """\
You check whether ONE passage from an Indian Supreme Court judgment supports ONE sentence \
written about the law. Judge only against the passage; ignore anything you know yourself.

- supported: the passage states or directly entails everything the sentence says, with the \
same attribution.
- partially_supported: part of the sentence is supported, but part is missing from the \
passage, overstated, or attributed differently.
- not_supported: the passage does not say it, contradicts it, or is unrelated.

Attribution matters. If the sentence says the Court held something but the passage only \
records counsel's submission or a lower court's view, it is not supported as stated.

Reply with JSON only: {"verdict": "supported" | "partially_supported" | "not_supported", \
"reason": "<one short sentence>"}"""

_SUPPORT_USER_V1 = """\
Question the answer was responding to: {question}

Sentence: {sentence}

Passage ({case}, {location}):
{passage}"""

_KEYPOINT_SYSTEM_V1 = """\
You check whether an answer to a legal question conveys one expected key point. It counts \
as covered if the answer states the same point in any wording; it is not covered if the \
point is missing, contradicted, or only hinted at.

Reply with JSON only: {"verdict": "covered" | "not_covered", "reason": "<one short sentence>"}"""

_KEYPOINT_USER_V1 = """\
Question: {question}

Key point: {keypoint}

Answer:
{answer}"""

JUDGE_PROMPTS: Mapping[str, JudgePrompt] = {
    "judge-v1": JudgePrompt("judge-v1", _SUPPORT_SYSTEM_V1, _SUPPORT_USER_V1,
                            _KEYPOINT_SYSTEM_V1, _KEYPOINT_USER_V1),
}


def judge_fingerprint(prompt: JudgePrompt) -> str:
    blob = "\x1f".join(asdict(prompt).values()).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


# ----------------------------------------------------------------------------- pairs


@dataclass(frozen=True)
class SupportPair:
    """One claim sentence and ONE of its cited sources."""

    question_id: str
    question: str
    sentence_index: int
    sentence: str  # markers removed: the judge sees the claim, not our labels
    label: str
    doc_id: str
    case: str
    location: str
    passage: str

    @property
    def pair_id(self) -> str:
        return f"{self.question_id}#{self.sentence_index}:{self.label}"


def strip_markers(text: str) -> str:
    return " ".join(_MARKERS.sub("", text).split())


def pairs_from(question_id: str, question: str, report: VerificationReport,
               sources: Sequence[Source]) -> list[SupportPair]:
    """Pairs for every valid citation of every claim sentence (invalid labels are already
    counted by verify.py; there is no passage to judge them against)."""
    by_label = {s.label: s for s in sources}
    pairs = []
    for sentence in report.claims:
        for label in sentence.labels:
            src = by_label.get(label)
            if src is None:
                continue
            pairs.append(SupportPair(question_id, question, sentence.index,
                                     strip_markers(sentence.text), label, src.doc_id,
                                     src.title, src.location, src.text))
    return pairs


# ------------------------------------------------------------------------- verdicts


@dataclass(frozen=True)
class Verdict:
    verdict: str  # one of SUPPORT_VERDICTS / KEYPOINT_VERDICTS, or "error"
    reason: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False


def parse_verdict(text: str, allowed: Sequence[str]) -> tuple[str, str]:
    """(verdict, reason) from the judge's reply. JSON first; then an exact verdict word
    anywhere (longest first, so 'partially_supported' wins over 'supported'); else error."""
    match = _JSON.search(text or "")
    if match:
        try:
            data = json.loads(match.group(0))
            verdict = str(data.get("verdict", "")).strip().lower()
            if verdict in allowed:
                return verdict, str(data.get("reason", "")).strip()
        except (ValueError, AttributeError):
            pass
    lowered = (text or "").lower()
    # "not supported" / "partially supported" / "not covered" -> the JSON spellings
    lowered = re.sub(r"\b(not|partially)[\s-]+(supported|covered)\b", r"\1_\2", lowered)
    for word in sorted(allowed, key=len, reverse=True):
        if re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", lowered):
            if word in ("supported", "covered") and re.search(rf"not[_ ]{word}", lowered):
                continue  # "not_supported" / "not covered" contain the shorter word
            return word, "unparsed reply: " + " ".join(lowered.split())[:120]
    return "error", "unparseable reply: " + " ".join((text or "").split())[:120]


class Judge:
    """Runs judge prompts through an injected completion function (cached, paced)."""

    def __init__(self, cfg: JudgeSettings, *, complete: CompleteFn,
                 cache: ResponseCache | None = None, pacer: RatePacer | None = None,
                 require_key: Callable[[], None] | None = None) -> None:
        if cfg.prompt_version not in JUDGE_PROMPTS:
            raise KeyError(f"unknown judge prompt_version {cfg.prompt_version!r}; "
                           f"known: {', '.join(sorted(JUDGE_PROMPTS))}")
        self.cfg = cfg
        self.prompt = JUDGE_PROMPTS[cfg.prompt_version]
        self.fingerprint = judge_fingerprint(self.prompt)
        self.complete, self.cache, self.pacer = complete, cache, pacer
        self.require_key = require_key or (lambda: None)

    @classmethod
    def from_settings(cls, settings: Settings, *, complete: CompleteFn | None = None,
                      use_cache: bool = True) -> Judge:
        cfg = settings.judge
        if complete is None:
            import litellm

            complete = litellm.completion

        def require_key() -> None:
            if settings.groq_api_key is None and cfg.model.startswith("groq/"):
                raise RuntimeError("GROQ_API_KEY is not set (.env or environment)")

        cache = ResponseCache(cfg.cache_dir) if use_cache and cfg.cache_dir else None
        pacer = RatePacer(cfg.tokens_per_minute, cfg.requests_per_minute)
        return cls(cfg, complete=complete, cache=cache, pacer=pacer, require_key=require_key)

    # -------------------------------------------------------------------- public
    def support(self, pair: SupportPair) -> Verdict:
        p = self.prompt
        user = p.support_user.format(question=pair.question, sentence=pair.sentence,
                                     case=pair.case, location=pair.location,
                                     passage=pair.passage)
        return self._ask(p.support_system, user, SUPPORT_VERDICTS)

    def keypoint(self, question: str, answer: str, keypoint: str) -> Verdict:
        p = self.prompt
        user = p.keypoint_user.format(question=question, keypoint=keypoint,
                                      answer=strip_markers(answer))
        return self._ask(p.keypoint_system, user, KEYPOINT_VERDICTS)

    # ----------------------------------------------------------------- internals
    def _ask(self, system: str, user: str, allowed: Sequence[str]) -> Verdict:
        c = self.cfg
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        key = ResponseCache.key({"messages": messages, "model": c.model,
                                 "temperature": c.temperature, "max_tokens": c.max_tokens,
                                 "reasoning_effort": c.reasoning_effort,
                                 "prompt_version": c.prompt_version,
                                 "prompt_fp": self.fingerprint})
        hit = self.cache.get(key) if self.cache else None
        if hit is not None:
            verdict, reason = parse_verdict(hit["text"], allowed)
            u = hit.get("usage", {})
            return Verdict(verdict, reason, int(u.get("prompt_tokens", 0)),
                           int(u.get("completion_tokens", 0)), 0.0, cached=True)
        self.require_key()
        estimate = approx_tokens(messages) + c.max_tokens // 2
        handle = self.pacer.acquire(estimate) if self.pacer else None
        response = self.complete(
            model=c.model, messages=messages, stream=False, temperature=c.temperature,
            max_tokens=c.max_tokens, reasoning_effort=c.reasoning_effort,
            timeout=c.timeout_s, num_retries=c.num_retries,
            extra_body={"include_reasoning": False},
        )
        choice = (_get(response, "choices") or [{}])[0]
        text = _get(_get(choice, "message"), "content") or ""  # never the reasoning field
        finish = _get(choice, "finish_reason")
        usage = _get(response, "usage") or {}
        pt = int(_get(usage, "prompt_tokens", 0) or 0)
        ct = int(_get(usage, "completion_tokens", 0) or 0)
        if handle is not None and self.pacer is not None:
            self.pacer.settle(handle, pt + ct or estimate)
        verdict, reason = parse_verdict(text, allowed)
        if finish == "length":
            verdict, reason = "error", "judge reply truncated (raise judge.max_tokens)"
        elif self.cache is not None and verdict != "error":
            self.cache.put(key, {"text": text, "usage": {"prompt_tokens": pt,
                                                         "completion_tokens": ct},
                                 "model": c.model, "prompt_version": c.prompt_version,
                                 "prompt_fingerprint": self.fingerprint})
        return Verdict(verdict, reason, pt, ct, c.cost_usd(pt, ct))


# --------------------------------------------------------------------------- metrics


def citation_accuracy(verdicts: Iterable[str]) -> dict[str, Any]:
    """Over judged (sentence, source) pairs. Errors are excluded from the rate and counted."""
    counts = Counter(verdicts)
    judged = sum(counts[v] for v in SUPPORT_VERDICTS)
    if not judged:
        return {"pairs": 0, "errors": counts["error"], "accuracy": None, "strict": None,
                **{v: 0 for v in SUPPORT_VERDICTS}}
    credit = sum(_CREDIT[v] * counts[v] for v in SUPPORT_VERDICTS)
    return {"pairs": judged, "errors": counts["error"], "accuracy": credit / judged,
            "strict": counts["supported"] / judged, **{v: counts[v] for v in SUPPORT_VERDICTS}}


def faithfulness(report: VerificationReport,
                 pair_verdicts: Mapping[tuple[int, str], str]) -> dict[str, Any]:
    """Per answer. pair_verdicts: (sentence_index, label) -> verdict. A claim earns its best
    credit over its cited sources; uncited claims earn 0; claims whose every verdict is an
    error are excluded and counted."""
    scores, errors = [], 0
    for sentence in report.claims:
        verdicts = [pair_verdicts.get((sentence.index, lb)) for lb in sentence.labels]
        verdicts = [v for v in verdicts if v is not None]
        if sentence.labels and verdicts and all(v == "error" for v in verdicts):
            errors += 1
            continue
        scores.append(max((_CREDIT.get(v, 0.0) for v in verdicts), default=0.0))
    return {"claims": len(scores), "errors": errors,
            "faithfulness": sum(scores) / len(scores) if scores else None,
            "fully_supported_claims": sum(s == 1.0 for s in scores)}


def keypoint_coverage(verdicts: Iterable[str]) -> float | None:
    judged = [v for v in verdicts if v in KEYPOINT_VERDICTS]
    return sum(v == "covered" for v in judged) / len(judged) if judged else None


# ------------------------------------------------------------- judge vs human labels

_SHEET_ITEM = re.compile(r"^- \[([spnSPN ])\] (\S+#\d+:S\d+)")
_LABEL_TO_VERDICT = {"s": "supported", "p": "partially_supported", "n": "not_supported"}


def sample_for_labelling(items: Sequence[tuple[SupportPair, str]], n: int, *, seed: int = 7,
                         min_per_class: int = 5) -> list[tuple[SupportPair, str]]:
    """Stratified by judge verdict: up to `min_per_class` of each verdict first (rare
    classes would otherwise be missing), then a seeded random fill. Deterministic."""
    rng = random.Random(seed)
    pool = sorted(items, key=lambda it: it[0].pair_id)
    chosen: list[tuple[SupportPair, str]] = []
    for verdict in SUPPORT_VERDICTS:
        group = [it for it in pool if it[1] == verdict]
        chosen += rng.sample(group, min(min_per_class, len(group)))
    rest = [it for it in pool if it not in chosen and it[1] != "error"]
    chosen += rng.sample(rest, max(0, min(n - len(chosen), len(rest))))
    return sorted(chosen[:n], key=lambda it: it[0].pair_id)


def label_sheet(sample: Sequence[tuple[SupportPair, str]]) -> str:
    """Markdown sheet. The judge's verdict is NOT shown: labels must be independent."""
    lines = ["# Judge validation sheet", "",
             "For each pair mark [s] supported, [p] partially supported, [n] not supported,",
             "judging ONLY against the passage shown. Leave [ ] to skip.", ""]
    for pair, _ in sample:
        lines += [f"- [ ] {pair.pair_id}",
                  f"  **Sentence:** {pair.sentence}",
                  f"  **Passage ({pair.case}, {pair.location}):** {pair.passage}", ""]
    return "\n".join(lines) + "\n"


def parse_labels(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        m = _SHEET_ITEM.match(line)
        if m and m.group(1).strip():
            out[m.group(2)] = _LABEL_TO_VERDICT[m.group(1).lower()]
    return out


def cohen_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Agreement beyond chance between two raters over the same items."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[c] * right[c] for c in set(left) | set(right)) / (n * n)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def agreement(human: Mapping[str, str], judge: Mapping[str, str]) -> dict[str, Any]:
    """Human vs judge on the pairs both labelled. Also binary (supported vs not) agreement,
    which is what citation_accuracy mostly depends on."""
    both = [(human[k], judge[k]) for k in sorted(human) if judge.get(k) in SUPPORT_VERDICTS]
    binary = [(h == "supported", j == "supported") for h, j in both]
    confusion = Counter(f"{h}->{j}" for h, j in both)
    return {
        "n": len(both),
        "agreement": sum(h == j for h, j in both) / len(both) if both else None,
        "kappa": cohen_kappa(both),
        "binary_agreement": sum(h == j for h, j in binary) / len(binary) if binary else None,
        "binary_kappa": cohen_kappa([(str(h), str(j)) for h, j in binary]),
        "confusion": dict(sorted(confusion.items())),
    }
