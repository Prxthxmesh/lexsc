"""Tests for lexsc.generation.prompts and lexsc.generation.generate (Phase 7).

No network: FakeLLM yields litellm-shaped stream chunks (text prompts), FakeJSONLLM returns a
non-streamed structured answer (answer-v3), RatePacer gets a fake clock, ResponseCache writes
to tmp_path. Settings come from the real settings.yaml so the llm section is validated too;
each path pins its own prompt version, so switching the default does not change the tests.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

from lexsc.config import settings
from lexsc.generation.generate import (
    AbstainFilter,
    Generator,
    RatePacer,
    ResponseCache,
    is_abstain,
)
from lexsc.generation.prompts import (
    ABSTAIN_MESSAGES,
    ABSTAIN_TOKEN,
    DISCLAIMER,
    AnswerSentence,
    answer_schema,
    build_messages,
    get_prompt,
    location_of,
    make_sources,
    parse_structured,
    prompt_fingerprint,
    render_sentences,
)
from lexsc.generation.verify import verify_answer

PAYLOAD = {
    "doc_id": "2022_5_863_888", "chunk_id": "c1", "method": "paragraph", "para_start": 16,
    "para_end": 16, "opinion_index": 0, "title": "UTTAM versus THE STATE OF MAHARASHTRA",
    "citation": "[2022] 5 S.C.R. 863", "year": 2022, "decision_date": "2022-03-02",
    "text": "made voluntarily by the deceased,\nconviction can be based solely on it.",
}  # fmt: skip
CFG = settings.llm.model_copy(update={"cache_dir": None, "prompt_version": "answer-v2"})
CFG_JSON = settings.llm.model_copy(update={"cache_dir": None, "prompt_version": "answer-v3"})
QUESTION = "Can a conviction rest solely on a dying declaration?"


# ----------------------------------------------------------------------------- fakes


def chunk(text: str | None = None, finish: str | None = None) -> dict[str, Any]:
    delta = {"content": text, "reasoning_content": "HIDDEN-REASONING"}
    return {"choices": [{"delta": delta, "finish_reason": finish}], "usage": None}


class FakeLLM:
    """litellm.completion stand-in: streams `pieces`, then finish + usage chunks."""

    def __init__(self, pieces: list[str], finish: str = "stop") -> None:
        self.pieces, self.finish = pieces, finish
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any):
        self.calls.append(kwargs)
        for piece in self.pieces:
            yield chunk(piece)
        yield chunk(None, self.finish)
        yield {"choices": [], "usage": {"prompt_tokens": 3000, "completion_tokens": 600}}


def rerank_result(confident: bool | None = True, reason: str | None = None, n: int = 1):
    passages = [NS(candidate=NS(payload=PAYLOAD))] * n
    return NS(confident=confident, abstain_reason=reason, passages=passages)


def run(gen: Generator, rr) -> tuple[Any, str, list[str]]:
    events = list(gen.stream(QUESTION, rr))
    tokens = "".join(e.data for e in events if e.kind == "token")
    return events[-1].data, tokens, [e.kind for e in events]


class FakeClock:
    def __init__(self) -> None:
        self.now, self.slept = 0.0, []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


# --------------------------------------------------------------------------- prompts


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"method": "paragraph", "para_start": 16, "para_end": 16}, "para 16"),
        ({"method": "paragraph", "para_start": 9, "para_end": 10}, "paras 9-10"),
        ({"method": "paragraph", "para_start": 4, "para_end": 4, "opinion_index": 1},
         "opinion 2, para 4"),
        ({"method": "window", "page_start": 2, "page_end": 3}, "PDF pp. 2-3"),
        ({"method": "window", "page_start": 4, "page_end": 4}, "PDF p. 4"),
        ({}, "location unknown"),
    ],
)  # fmt: skip
def test_location_of(payload: dict, expected: str) -> None:
    assert location_of(payload) == expected


def test_make_sources_labels_and_reference() -> None:
    other = {**PAYLOAD, "doc_id": "D2", "citation": None, "title": "A v. B", "year": 2023}
    s1, s2 = make_sources([PAYLOAD, other])
    assert (s1.label, s2.label) == ("S1", "S2")
    assert s1.reference == "UTTAM versus THE STATE OF MAHARASHTRA, [2022] 5 S.C.R. 863, para 16"
    assert s2.reference == "A v. B, (2023), para 16"  # no law-report citation: year instead
    assert "\n" not in s1.text  # PDF line breaks collapsed


def test_build_messages_lists_labels_and_refuses_no_sources() -> None:
    prompt = get_prompt("answer-v1")
    messages = build_messages(f"  {QUESTION}  ", make_sources([PAYLOAD, PAYLOAD]), prompt)
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert user.startswith(f"Question: {QUESTION}\n")
    assert "cite as [S1], [S2]" in user and '<source id="S2">' in user
    assert ABSTAIN_TOKEN in messages[0]["content"]
    with pytest.raises(ValueError, match="abstain"):
        build_messages(QUESTION, [], prompt)


def test_prompt_registry_and_fingerprint() -> None:
    prompt = get_prompt("answer-v1")
    assert prompt_fingerprint(prompt) == prompt_fingerprint(get_prompt("answer-v1"))
    edited = replace(prompt, system=prompt.system + " Be brief.")
    assert prompt_fingerprint(edited) != prompt_fingerprint(prompt)  # edit without bump shows
    assert prompt_fingerprint(get_prompt("answer-v2")) != prompt_fingerprint(prompt)
    with pytest.raises(KeyError, match="answer-v1, answer-v2, answer-v3"):
        get_prompt("answer-v9")


def test_settings_select_a_registered_prompt() -> None:
    assert get_prompt(settings.llm.prompt_version).version == settings.llm.prompt_version


def test_answer_v2_states_the_rules_the_v1_smoke_run_broke() -> None:
    system = get_prompt("answer-v2").system
    assert ABSTAIN_TOKEN in system
    assert "before its full stop" in system and "Never collect labels" in system
    assert "no markdown" in system and "NOT barred" in system
    assert "about your own sourcing" in system


# ------------------------------------------------------------------- abstain detection


@pytest.mark.parametrize("text", [ABSTAIN_TOKEN, f" {ABSTAIN_TOKEN}.\n", f"`{ABSTAIN_TOKEN}`",
                                  ABSTAIN_TOKEN.lower()])
def test_is_abstain_tolerates_wrapping(text: str) -> None:
    assert is_abstain(text)


def test_is_abstain_rejects_answers_that_mention_it() -> None:
    assert not is_abstain(f"The sources are {ABSTAIN_TOKEN} for part (b) [S1].")


def test_abstain_filter_holds_only_while_ambiguous() -> None:
    f = AbstainFilter()
    assert [f.feed(x) for x in ["I", "n", " short, yes"]] == ["", "", "In short, yes"]
    assert f.feed(" more") == " more"  # pass-through once it diverged
    g = AbstainFilter()
    assert [g.feed(x) for x in ["INSUFF", "ICIENT_SOURCES"]] == ["", ""]


# -------------------------------------------------------------------------- generator


@pytest.mark.parametrize("reason", ["below_threshold", "no_citable_passage"])
def test_gate_abstention_makes_no_llm_call(reason: str) -> None:
    llm = FakeLLM(["never"])
    result, tokens, kinds = run(Generator(CFG, complete=llm), rerank_result(False, reason))
    assert kinds == ["sources", "done"] and tokens == "" and llm.calls == []
    assert (result.status, result.abstain_reason) == ("abstained", reason)
    assert result.display == ABSTAIN_MESSAGES[reason] and result.model is None


def test_no_sources_abstains_even_if_gate_passed() -> None:
    llm = FakeLLM(["never"])
    result, _, _ = run(Generator(CFG, complete=llm), rerank_result(True, None, n=0))
    assert result.abstain_reason == "below_threshold" and llm.calls == []


def test_answer_streams_accounts_and_hides_reasoning() -> None:
    llm = FakeLLM(["In ", "this case the Court held so [S1]."])
    result, tokens, kinds = run(Generator(CFG, complete=llm), rerank_result())
    assert kinds[0] == "sources" and kinds[-1] == "done" and "token" in kinds
    assert tokens == result.answer == "In this case the Court held so [S1]."
    assert result.display == f"{result.answer}\n\n{DISCLAIMER}"
    assert "HIDDEN-REASONING" not in tokens + result.display
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (3000, 600)
    assert result.usage.cost_usd == pytest.approx(CFG.cost_usd(3000, 600))
    assert result.finish_reason == "stop" and not result.truncated
    assert {"llm", "ttft"} <= set(result.timings_ms)
    sent = llm.calls[0]
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert sent["extra_body"] == {"include_reasoning": False}
    assert sent["reasoning_effort"] == CFG.reasoning_effort


def test_cache_replays_identical_request_at_zero_cost(tmp_path: Path) -> None:
    llm = FakeLLM(["Yes [S1]."])
    gen = Generator(CFG, complete=llm, cache=ResponseCache(tmp_path))
    first, tokens1, _ = run(gen, rerank_result())
    second, tokens2, _ = run(gen, rerank_result())
    assert len(llm.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.usage.cost_usd == 0.0 and second.usage.prompt_tokens == 3000
    assert tokens1 == tokens2 and second.answer == first.answer


def test_model_abstention_is_never_streamed() -> None:
    llm = FakeLLM(["INSUFF", "ICIENT_", "SOURCES"])
    result, tokens, _ = run(Generator(CFG, complete=llm), rerank_result())
    assert tokens == ""
    assert (result.status, result.abstain_reason) == ("abstained", "model_declined")
    assert result.usage.cost_usd > 0  # the call still cost money: accounted
    assert result.model == CFG.model


def test_truncated_answer_is_flagged_and_not_cached(tmp_path: Path) -> None:
    llm = FakeLLM(["The Court held [S1] that"], finish="length")
    result, _, _ = run(Generator(CFG, complete=llm, cache=ResponseCache(tmp_path)),
                       rerank_result())
    assert result.truncated and result.status == "answered"
    assert list(tmp_path.rglob("*.json")) == []


def test_gate_not_applicable_still_answers() -> None:
    result, _, _ = run(Generator(CFG, complete=FakeLLM(["Yes [S1]."])), rerank_result(None))
    assert result.status == "answered"


def test_missing_key_fails_before_any_call() -> None:
    def no_key() -> None:
        raise RuntimeError("GROQ_API_KEY is not set")

    llm = FakeLLM(["x"])
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        run(Generator(CFG, complete=llm, require_key=no_key), rerank_result())
    assert llm.calls == []


def test_prompt_version_must_match_settings() -> None:
    other = replace(get_prompt("answer-v1"), version="answer-v9")
    with pytest.raises(ValueError, match="prompt_version"):
        Generator(CFG, complete=FakeLLM([]), prompt=other)


# ------------------------------------------------------------------------------ pacer


def test_pacer_waits_for_requests_per_minute() -> None:
    clock = FakeClock()
    pacer = RatePacer(None, 2, clock=clock, sleep=clock.sleep)
    pacer.acquire(100)
    pacer.acquire(100)
    clock.now = 10.0
    pacer.acquire(100)  # third request in the minute: wait until the first expires
    assert clock.slept == [50.0]


def test_pacer_settles_estimates_and_waits_for_tokens() -> None:
    clock = FakeClock()
    pacer = RatePacer(8000, None, clock=clock, sleep=clock.sleep)
    first = pacer.acquire(5000)
    clock.now = 5.0
    pacer.settle(first, 3500)  # the real count was lower: frees budget
    pacer.acquire(4000)  # 3500 + 4000 <= 8000: no wait
    pacer.acquire(4000)  # would be 11500: wait until the t=0 entry expires
    assert clock.slept == [55.0]


# ---------------------------------------------------------------- structured (answer-v3)


def test_answer_schema_is_strict_with_a_label_enum() -> None:
    fmt = answer_schema(["S1", "S2"])
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["insufficient", "sentences"]
    item = schema["properties"]["sentences"]["items"]
    assert item["required"] == ["text", "sources"] and item["additionalProperties"] is False
    assert item["properties"]["sources"]["items"]["enum"] == ["S1", "S2"]
    with pytest.raises(ValueError):
        answer_schema([])


def test_parse_structured_is_defensive() -> None:
    raw = json.dumps({"insufficient": False, "sentences": [
        {"text": "It can be the sole basis [S1].", "sources": ["S1", "S9", "S1"]},
        {"text": "   ", "sources": ["S1"]},
        {"text": "The sources do not address appeals.", "sources": []},
    ]})  # fmt: skip
    parsed = parse_structured(raw, ["S1", "S2"])
    assert not parsed.insufficient
    assert parsed.sentences == (
        AnswerSentence("It can be the sole basis.", ("S1",)),  # inline marker stripped, S9 out
        AnswerSentence("The sources do not address appeals.", ()),
    )
    assert parse_structured('{"insufficient": true, "sentences": []}', ["S1"]).insufficient
    for bad in ("not json", '{"x": 1}', '{"sentences": [1]}'):
        with pytest.raises(ValueError):
            parse_structured(bad, ["S1"])


def test_render_sentences_places_markers_before_the_stop() -> None:
    text = render_sentences([
        AnswerSentence("It can be the sole basis of conviction.", ("S1", "S3")),
        AnswerSentence("It must be \u201ctrue and voluntary.\u201d", ("S2",)),
        AnswerSentence("Is it binding?", ("S2",)),
        AnswerSentence("The sources do not address appeals", ()),
    ])  # fmt: skip
    assert text == ("It can be the sole basis of conviction [S1][S3]. "
                    "It must be \u201ctrue and voluntary.\u201d [S2] "
                    "Is it binding [S2]? "
                    "The sources do not address appeals.")
    report = verify_answer(text, make_sources([PAYLOAD, PAYLOAD, PAYLOAD]))
    assert [s.labels for s in report.sentences] == [("S1", "S3"), ("S2",), ("S2",), ()]


class FakeJSONLLM:
    """Non-streamed structured reply (what Groq returns for response_format json_schema)."""

    def __init__(self, content: str, finish: str = "stop") -> None:
        self.content, self.finish = content, finish
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        message = {"content": self.content, "reasoning": "HIDDEN-REASONING"}
        return {"choices": [{"message": message, "finish_reason": self.finish}],
                "usage": {"prompt_tokens": 2800, "completion_tokens": 250}}


GOOD_JSON = json.dumps({"insufficient": False, "sentences": [
    {"text": "A dying declaration can be the sole basis of conviction.", "sources": ["S1"]},
    {"text": "Corroboration is a rule of prudence.", "sources": ["S2", "S1"]},
]})  # fmt: skip


def test_json_answer_is_constrained_rendered_and_sentence_streamed() -> None:
    llm = FakeJSONLLM(GOOD_JSON)
    result, tokens, kinds = run(Generator(CFG_JSON, complete=llm), rerank_result(n=2))
    assert kinds == ["sources", "token", "token", "done"]  # one event per sentence
    assert result.answer == ("A dying declaration can be the sole basis of conviction [S1]. "
                             "Corroboration is a rule of prudence [S2][S1].")
    assert tokens == result.answer and "HIDDEN-REASONING" not in result.display
    assert result.usage.cost_usd == pytest.approx(CFG_JSON.cost_usd(2800, 250))
    assert result.timings_ms["ttft"] == result.timings_ms["llm"]  # no streaming: honest TTFT
    sent = llm.calls[0]
    assert sent["stream"] is False and sent["extra_body"] == {"include_reasoning": False}
    enum = sent["response_format"]["json_schema"]["schema"]["properties"]["sentences"]
    assert enum["items"]["properties"]["sources"]["items"]["enum"] == ["S1", "S2"]
    assert verify_answer(result.answer, result.sources).uncited_claims == []


def test_json_insufficient_is_a_model_abstention() -> None:
    llm = FakeJSONLLM('{"insufficient": true, "sentences": []}')
    result, tokens, _ = run(Generator(CFG_JSON, complete=llm), rerank_result())
    assert (result.status, result.abstain_reason, tokens) == ("abstained", "model_declined", "")
    assert result.usage.cost_usd > 0


@pytest.mark.parametrize(("content", "finish"), [("{not json", "stop"), (GOOD_JSON[:40], "length")])
def test_bad_or_truncated_json_fails_closed_and_is_not_cached(tmp_path: Path, content: str,
                                                              finish: str) -> None:
    gen = Generator(CFG_JSON, complete=FakeJSONLLM(content, finish), cache=ResponseCache(tmp_path))
    result, tokens, _ = run(gen, rerank_result())
    assert (result.status, result.abstain_reason, tokens) == ("abstained", "invalid_output", "")
    assert result.truncated == (finish == "length")
    assert list(tmp_path.rglob("*.json")) == []
    assert result.display == ABSTAIN_MESSAGES["invalid_output"]


def test_json_answers_are_cached_and_replayed(tmp_path: Path) -> None:
    llm = FakeJSONLLM(GOOD_JSON)
    gen = Generator(CFG_JSON, complete=llm, cache=ResponseCache(tmp_path))
    first = gen.answer(QUESTION, rerank_result(n=2))
    second = gen.answer(QUESTION, rerank_result(n=2))
    assert (first.cached, second.cached, len(llm.calls)) == (False, True, 1)
    assert second.answer == first.answer and second.usage.cost_usd == 0.0


def test_text_and_json_prompts_never_share_cache_entries(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    run(Generator(CFG, complete=FakeLLM(["Yes [S1]."]), cache=cache), rerank_result())
    llm = FakeJSONLLM(GOOD_JSON)
    run(Generator(CFG_JSON, complete=llm, cache=cache), rerank_result(n=2))
    assert len(llm.calls) == 1 and len(list(tmp_path.rglob("*.json"))) == 2
