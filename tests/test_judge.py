"""Tests for lexsc.evaluation.judge: pairs, verdict parsing, the Judge client, metrics and
judge-vs-human agreement. No network: FakeJudge returns litellm-shaped (dict) responses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lexsc.config import settings
from lexsc.evaluation.judge import (
    JUDGE_PROMPTS,
    KEYPOINT_VERDICTS,
    SUPPORT_VERDICTS,
    Judge,
    SupportPair,
    agreement,
    citation_accuracy,
    cohen_kappa,
    faithfulness,
    keypoint_coverage,
    label_sheet,
    pairs_from,
    parse_labels,
    parse_verdict,
    sample_for_labelling,
    strip_markers,
)
from lexsc.generation.generate import ResponseCache
from lexsc.generation.prompts import make_sources
from lexsc.generation.verify import verify_answer

CFG = settings.judge.model_copy(update={"cache_dir": None})
SOURCES = make_sources([
    {"doc_id": "D1", "method": "paragraph", "para_start": 16, "para_end": 16,
     "title": "Uttam", "text": "a true and voluntary dying declaration can be the sole basis"},
    {"doc_id": "D2", "method": "paragraph", "para_start": 10, "para_end": 10,
     "title": "Veerpal", "text": "counsel submitted that corroboration is needed"},
])  # fmt: skip
ANSWER = ("A true and voluntary dying declaration can be the sole basis [S1]. "
          "The Court held corroboration is needed [S2][S9]. "
          "It is settled law. "
          "The sources do not address appeals.")
REPORT = verify_answer(ANSWER, SOURCES)


class FakeJudge:
    """Replies by passage: Uttam -> supported (JSON), Veerpal -> not_supported (wrapped)."""

    def __init__(self, finish: str = "stop") -> None:
        self.finish = finish
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        user = kwargs["messages"][1]["content"]
        if "Key point" in user:
            text = '{"verdict": "covered", "reason": "stated"}'
        elif "Uttam" in user:
            text = '{"verdict": "supported", "reason": "states it"}'
        else:
            text = 'Verdict: {"verdict": "not_supported", "reason": "only counsel"}'
        return {"choices": [{"message": {"content": text, "reasoning": "HIDDEN"},
                             "finish_reason": self.finish}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 60}}


# ----------------------------------------------------------------------------- pairs


def test_pairs_cover_valid_citations_of_claims_only() -> None:
    pairs = pairs_from("q1", "Can a DD be the sole basis?", REPORT, SOURCES)
    assert [p.pair_id for p in pairs] == ["q1#0:S1", "q1#1:S2"]  # S9 invalid: no passage
    assert pairs[1].sentence == "The Court held corroboration is needed."  # markers stripped
    assert (pairs[0].doc_id, pairs[0].case, pairs[0].location) == ("D1", "Uttam", "para 16")


def test_strip_markers() -> None:
    assert strip_markers("Held so [S1][S2, S3]. Done [ s4 ].") == "Held so. Done."


# --------------------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"verdict": "partially_supported", "reason": "x"}', "partially_supported"),
        ('Sure! {"verdict": "Supported", "reason": "x"} hope that helps', "supported"),
        ("Verdict: not_supported.", "not_supported"),
        ("not supported at all", "not_supported"),
        ("Partially supported: half of it", "partially_supported"),
        ("I think supported", "supported"),
        ('{"verdict": "maybe"}', "error"),
        ("??", "error"),
        ("", "error"),
    ],
)
def test_parse_support_verdict(text: str, expected: str) -> None:
    assert parse_verdict(text, SUPPORT_VERDICTS)[0] == expected


def test_parse_keypoint_verdict() -> None:
    assert parse_verdict("it is not covered", KEYPOINT_VERDICTS)[0] == "not_covered"
    assert parse_verdict('{"verdict": "covered"}', KEYPOINT_VERDICTS)[0] == "covered"


# ----------------------------------------------------------------------------- judge


def test_support_calls_are_costed_cached_and_never_read_reasoning(tmp_path: Path) -> None:
    fake = FakeJudge()
    judge = Judge(CFG, complete=fake, cache=ResponseCache(tmp_path))
    pairs = pairs_from("q1", "q?", REPORT, SOURCES)
    first = [judge.support(p) for p in pairs]
    assert [v.verdict for v in first] == ["supported", "not_supported"]
    assert first[1].reason == "only counsel" and "HIDDEN" not in first[0].reason
    assert first[0].cost_usd == pytest.approx(CFG.cost_usd(500, 60)) and not first[0].cached
    again = judge.support(pairs[0])
    assert again.cached and again.cost_usd == 0.0 and len(fake.calls) == 2
    sent = fake.calls[0]
    assert sent["stream"] is False and sent["extra_body"] == {"include_reasoning": False}
    assert "[S1]" not in sent["messages"][1]["content"]


def test_truncated_reply_is_an_error_and_not_cached(tmp_path: Path) -> None:
    judge = Judge(CFG, complete=FakeJudge(finish="length"), cache=ResponseCache(tmp_path))
    verdict = judge.support(pairs_from("q1", "q?", REPORT, SOURCES)[0])
    assert verdict.verdict == "error" and "truncated" in verdict.reason
    assert list(tmp_path.rglob("*.json")) == []


def test_keypoint_and_unknown_prompt_version() -> None:
    judge = Judge(CFG, complete=FakeJudge())
    assert judge.keypoint("q?", ANSWER, "no corroboration needed").verdict == "covered"
    with pytest.raises(KeyError, match="judge-v1"):
        Judge(CFG.model_copy(update={"prompt_version": "judge-v9"}), complete=FakeJudge())
    assert "judge-v1" in JUDGE_PROMPTS


def test_missing_key_fails_before_any_call() -> None:
    def no_key() -> None:
        raise RuntimeError("GROQ_API_KEY is not set")

    fake = FakeJudge()
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        Judge(CFG, complete=fake, require_key=no_key).support(
            pairs_from("q1", "q?", REPORT, SOURCES)[0])
    assert fake.calls == []


# --------------------------------------------------------------------------- metrics


def test_citation_accuracy_counts_partial_as_half_and_excludes_errors() -> None:
    result = citation_accuracy(["supported", "partially_supported", "not_supported",
                                "supported", "error"])
    assert result["pairs"] == 4 and result["errors"] == 1
    assert result["accuracy"] == pytest.approx(2.5 / 4)
    assert result["strict"] == pytest.approx(2 / 4)
    assert citation_accuracy([])["accuracy"] is None


def test_faithfulness_uncited_claims_score_zero() -> None:
    verdicts = {(0, "S1"): "supported", (1, "S2"): "not_supported"}
    result = faithfulness(REPORT, verdicts)
    # claims: S1-supported (1), S2/S9 not supported (0), "It is settled law." uncited (0);
    # the "sources do not address" sentence is meta and not a claim
    assert result == {"claims": 3, "errors": 0, "faithfulness": pytest.approx(1 / 3),
                      "fully_supported_claims": 1}


def test_faithfulness_takes_the_best_source_and_skips_all_error_claims() -> None:
    report = verify_answer("It can be the sole basis [S1][S2]. It needs no proof [S2].", SOURCES)
    verdicts = {(0, "S1"): "partially_supported", (0, "S2"): "supported", (1, "S2"): "error"}
    result = faithfulness(report, verdicts)
    assert result["claims"] == 1 and result["errors"] == 1
    assert result["faithfulness"] == 1.0


def test_keypoint_coverage() -> None:
    assert keypoint_coverage(["covered", "not_covered", "covered", "error"]) == pytest.approx(2 / 3)
    assert keypoint_coverage(["error"]) is None


# --------------------------------------------------------------- judge vs human labels


def pair(i: int) -> SupportPair:
    return SupportPair(f"q{i}", "q?", 0, f"sentence {i}", "S1", "D1", "Uttam", "para 1", "p")


def test_sampling_is_stratified_deterministic_and_skips_errors() -> None:
    items = ([(pair(i), "supported") for i in range(30)]
             + [(pair(100 + i), "not_supported") for i in range(3)]
             + [(pair(200 + i), "partially_supported") for i in range(2)]
             + [(pair(300), "error")])
    sample = sample_for_labelling(items, 12)
    verdicts = [v for _, v in sample]
    assert len(sample) == 12 and "error" not in verdicts
    assert verdicts.count("not_supported") == 3 and verdicts.count("partially_supported") == 2
    assert sample == sample_for_labelling(items, 12)  # seeded


def test_label_sheet_hides_verdicts_and_roundtrips() -> None:
    items = [(pair(1), "supported"), (pair(2), "not_supported")]
    sheet = label_sheet(items)
    assert "supported" not in sheet.split("Leave [ ] to skip.")[1]  # independent labelling
    marked = sheet.replace("- [ ] q1#0:S1", "- [s] q1#0:S1").replace("- [ ] q2#0:S1",
                                                                     "- [N] q2#0:S1")
    assert parse_labels(marked) == {"q1#0:S1": "supported", "q2#0:S1": "not_supported"}
    assert parse_labels(sheet) == {}  # unmarked items are skipped


def test_cohen_kappa_hand_computed() -> None:
    # observed 3/4; marginals a:2,b:2 vs a:1,b:3 -> expected (2*1 + 2*3)/16 = 0.5
    assert cohen_kappa([("a", "a"), ("b", "b"), ("a", "b"), ("b", "b")]) == pytest.approx(0.5)
    assert cohen_kappa([("a", "a"), ("a", "a")]) is None  # one class only: undefined
    assert cohen_kappa([]) is None


def test_agreement_reports_three_class_binary_and_confusion() -> None:
    human = {"a": "supported", "b": "partially_supported", "c": "not_supported", "d": "supported"}
    judge = {"a": "supported", "b": "not_supported", "c": "not_supported", "d": "error"}
    result = agreement(human, judge)
    assert result["n"] == 3  # the judge error is excluded
    assert result["agreement"] == pytest.approx(2 / 3)
    assert result["binary_agreement"] == 1.0  # partial vs not: both "not supported"
    assert result["confusion"] == {"not_supported->not_supported": 1,
                                   "partially_supported->not_supported": 1,
                                   "supported->supported": 1}
