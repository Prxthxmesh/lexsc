"""Answer generation: gate -> sources -> LLM (streamed) -> answer or abstention (Phase 7).

    RerankResult --gate--> abstain (no LLM call)                 reason from the rerank stage
                 --else--> [S1]..[Sn] -> LLM -> ABSTAIN_TOKEN?   reason "model_declined"
                                              -> answer text     (verify.py checks it next)

Streaming as events, so Phase 8 can forward them as NDJSON unchanged:
    Event("sources", [Source, ...])  ->  Event("token", "text") ...  ->  Event("done", result)

Two paths, chosen by the prompt's mode (prompts.py, D7.x):
- text (answer-v1, v2): streamed completion; tokens are forwarded as they arrive.
- json (answer-v3): one non-streamed call with a strict JSON schema (Groq does not stream
  structured output); the answer is validated, rendered to "text [S1]." prose and emitted
  as one token event per SENTENCE. "insufficient": true -> abstention "model_declined";
  unparseable or truncated JSON -> abstention "invalid_output" (never cached).

Guarantees:
- No LLM call unless the gate passed and there is at least one citable source.
- Reasoning is never exposed. Groq is asked not to return it (include_reasoning=false), AND
  only `delta.content` is ever read: even if reasoning came back, no code path forwards it.
- The abstain token is never streamed to a user: output is held back while it could still be
  the start of ABSTAIN_TOKEN, then flushed (or turned into an abstention).
- Every call is accounted: provider token counts, cost from settings prices, time to first
  token, finish reason ("length" = truncated). Note: Groq does not document whether gpt-oss
  reasoning tokens are inside usage.completion_tokens; we record what the provider reports.
- Cached and paced: an identical request (model, prompt version + fingerprint, messages,
  sampling) is served from disk at zero cost; live calls are paced under tokens/requests per
  minute so evaluation runs do not hit 429s.

All I/O is injected (completion function, cache, pacer, clocks): tests run without network.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from lexsc.generation.prompts import (
    ABSTAIN_MESSAGES,
    ABSTAIN_TOKEN,
    DISCLAIMER,
    AnswerPrompt,
    Source,
    answer_schema,
    build_messages,
    get_prompt,
    make_sources,
    parse_structured,
    prompt_fingerprint,
    render_sentences,
)

if TYPE_CHECKING:
    from lexsc.config import LLMSettings, Settings
    from lexsc.retrieval.rerank import RerankResult

Status = Literal["answered", "abstained"]
AbstainReason = Literal["below_threshold", "no_citable_passage", "model_declined",
                        "invalid_output"]
CHARS_PER_TOKEN = 4  # rough English estimate, used only to pace requests BEFORE sending


class CompleteFn(Protocol):
    """litellm.completion-compatible: returns an iterable of streamed chunks."""

    def __call__(self, *, model: str, messages: list[dict[str, str]], **params: Any
                 ) -> Iterable[Any]: ...


# --------------------------------------------------------------------------- results


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0  # as reported by the provider (may include reasoning)
    cost_usd: float = 0.0  # 0 for cache hits: nothing was spent on this call


@dataclass
class GenerationResult:
    question: str
    status: Status
    abstain_reason: AbstainReason | None
    answer: str  # model text ("" when abstained); [S#] markers intact for verify.py
    display: str  # what the user sees: answer + disclaimer, or the abstention message
    sources: list[Source]
    model: str | None  # None when no LLM call was needed
    prompt_version: str
    prompt_fingerprint: str
    usage: Usage = field(default_factory=Usage)
    cached: bool = False
    finish_reason: str | None = None
    truncated: bool = False  # finish_reason == "length": the answer was cut off
    timings_ms: dict[str, float] = field(default_factory=dict)  # llm, ttft

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Event:
    kind: Literal["sources", "token", "done"]
    data: Any


# ------------------------------------------------------------------------- helpers


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from a pydantic/attr object OR a dict (LiteLLM chunks vary)."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def approx_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    return sum(len(m.get("content", "")) for m in messages) // CHARS_PER_TOKEN + 1


def is_abstain(text: str) -> bool:
    """The model declined: its whole reply is the token (tolerating quotes/punctuation)."""
    return text.strip().strip("`\"'.* ").upper() == ABSTAIN_TOKEN


class AbstainFilter:
    """Hold streamed text back while it could still be the abstain token.

    feed() returns the text that is safe to emit now. As soon as the output can no longer
    become ABSTAIN_TOKEN, everything is released and the filter turns into a pass-through.
    """

    def __init__(self) -> None:
        self.held = ""
        self.passing = False

    def feed(self, piece: str) -> str:
        if self.passing:
            return piece
        self.held += piece
        probe = self.held.lstrip().lstrip("`\"'*")
        if ABSTAIN_TOKEN.startswith(probe.upper()) or probe.upper().startswith(ABSTAIN_TOKEN):
            return ""  # still ambiguous (or already the full token): keep holding
        self.passing = True
        out, self.held = self.held, ""
        return out


# --------------------------------------------------------------------------- cache


class ResponseCache:
    """One JSON file per request: <root>/<key[:2]>/<key>.json, written atomically."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def key(payload: Mapping[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # corrupt entry: treat as a miss, it gets rewritten
            return None

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)


# --------------------------------------------------------------------------- pacing


class RatePacer:
    """Sliding 60-second window over requests and tokens (client-side rate limiting).

    acquire(estimate) blocks until one more request with `estimate` tokens fits, then
    reserves it; settle(handle, actual) replaces the estimate with the provider's count.
    Thread-safe; clock and sleep are injected for tests.
    """

    WINDOW_S = 60.0

    def __init__(self, tokens_per_minute: int | None, requests_per_minute: int | None, *,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.tpm, self.rpm = tokens_per_minute, requests_per_minute
        self.clock, self.sleep = clock, sleep
        self._log: deque[list[float]] = deque()  # [timestamp, tokens]
        self._lock = threading.Lock()
        self.waited_s = 0.0

    def _trim(self, now: float) -> None:
        while self._log and now - self._log[0][0] >= self.WINDOW_S:
            self._log.popleft()

    def _wait_needed(self, now: float, estimate: int) -> float:
        self._trim(now)
        if not self._log:
            return 0.0
        waits = [0.0]
        if self.rpm is not None and len(self._log) + 1 > self.rpm:
            waits.append(self._log[0][0] + self.WINDOW_S - now)
        if self.tpm is not None:
            used = sum(entry[1] for entry in self._log)
            freed = 0.0
            for stamp, tokens in self._log:  # oldest first: wait until enough expires
                if used - freed + estimate <= self.tpm:
                    break
                freed += tokens
                waits.append(stamp + self.WINDOW_S - now)
        return max(waits)

    def acquire(self, estimate: int) -> list[float]:
        while True:
            with self._lock:
                now = self.clock()
                wait = self._wait_needed(now, estimate)
                if wait <= 0:
                    entry = [now, float(estimate)]
                    self._log.append(entry)
                    return entry
            self.waited_s += wait
            self.sleep(wait)

    def settle(self, handle: list[float], actual_tokens: int) -> None:
        with self._lock:
            handle[1] = float(actual_tokens)


# ------------------------------------------------------------------------ generator


class Generator:
    """Turns a RerankResult into an answer or an abstention. Dependencies injected."""

    def __init__(
        self,
        cfg: LLMSettings,
        *,
        complete: CompleteFn,
        prompt: AnswerPrompt | None = None,
        cache: ResponseCache | None = None,
        pacer: RatePacer | None = None,
        require_key: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.cfg = cfg
        self.complete = complete
        self.prompt = prompt or get_prompt(cfg.prompt_version)
        if self.prompt.version != cfg.prompt_version:
            raise ValueError(f"prompt {self.prompt.version!r} != settings "
                             f"llm.prompt_version {cfg.prompt_version!r}")
        self.prompt_fp = prompt_fingerprint(self.prompt)
        self.cache = cache
        self.pacer = pacer
        self.require_key = require_key or (lambda: None)
        self.clock = clock

    @classmethod
    def from_settings(cls, settings: Settings, *, complete: CompleteFn | None = None,
                      use_cache: bool = True) -> Generator:
        cfg = settings.llm
        if complete is None:
            import litellm  # heavy import: only when a real model is needed

            complete = litellm.completion

        def require_key() -> None:
            if settings.groq_api_key is None and cfg.model.startswith("groq/"):
                raise RuntimeError("GROQ_API_KEY is not set (.env or environment)")

        cache = ResponseCache(cfg.cache_dir) if use_cache and cfg.cache_dir else None
        pacer = RatePacer(cfg.tokens_per_minute, cfg.requests_per_minute)
        return cls(cfg, complete=complete, cache=cache, pacer=pacer, require_key=require_key)

    # ------------------------------------------------------------------ public API
    def answer(self, question: str, rr: RerankResult) -> GenerationResult:
        """Non-streaming convenience: run stream() to the end and return the result."""
        result = None
        for event in self.stream(question, rr):
            if event.kind == "done":
                result = event.data
        assert result is not None  # stream() always ends with "done"
        return result

    def stream(self, question: str, rr: RerankResult) -> Iterator[Event]:
        sources = make_sources([p.candidate.payload for p in rr.passages])
        yield Event("sources", sources)
        if rr.confident is False or not sources:  # None = gate n/a (reranking disabled)
            reason = rr.abstain_reason or "below_threshold"
            yield Event("done", self._abstained(question, sources, reason))
            return

        messages = build_messages(question, sources, self.prompt)
        params = self._params()
        key = ResponseCache.key({"messages": messages, "prompt_fp": self.prompt_fp, **params})
        hit = self.cache.get(key) if self.cache else None
        if self.prompt.mode == "json":
            yield from self._json(question, sources, messages, key, hit)
            return
        if hit is not None:
            yield from self._replay(question, sources, hit)
            return
        yield from self._live(question, sources, messages, params, key)

    # ------------------------------------------------------------------ internals
    def _params(self) -> dict[str, Any]:
        c = self.cfg
        return {
            "model": c.model,
            "temperature": c.temperature,
            "max_tokens": c.max_tokens,
            "reasoning_effort": c.reasoning_effort,
            "prompt_version": c.prompt_version,
            "mode": self.prompt.mode,
        }

    def _abstained(self, question: str, sources: list[Source], reason: AbstainReason,
                   **extra: Any) -> GenerationResult:
        return GenerationResult(
            question=question, status="abstained", abstain_reason=reason, answer="",
            display=ABSTAIN_MESSAGES[reason], sources=sources,
            model=extra.pop("model", None), prompt_version=self.prompt.version,
            prompt_fingerprint=self.prompt_fp, **extra,
        )

    def _finish(self, question: str, sources: list[Source], text: str, *, usage: Usage,
                cached: bool, finish_reason: str | None, timings: dict[str, float]
                ) -> GenerationResult:
        common = dict(usage=usage, cached=cached, finish_reason=finish_reason,
                      truncated=finish_reason == "length", timings_ms=timings)
        if is_abstain(text):
            return self._abstained(question, sources, "model_declined",
                                   model=self.cfg.model, **common)
        answer = text.strip()
        return GenerationResult(
            question=question, status="answered", abstain_reason=None, answer=answer,
            display=f"{answer}\n\n{DISCLAIMER}", sources=sources, model=self.cfg.model,
            prompt_version=self.prompt.version, prompt_fingerprint=self.prompt_fp, **common,
        )

    def _replay(self, question: str, sources: list[Source], hit: Mapping[str, Any]
                ) -> Iterator[Event]:
        text = hit["text"]
        if not is_abstain(text):
            yield Event("token", text)
        u = hit.get("usage", {})
        usage = Usage(int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), 0.0)
        yield Event("done", self._finish(question, sources, text, usage=usage, cached=True,
                                         finish_reason=hit.get("finish_reason"),
                                         timings={"llm": 0.0}))

    def _json(self, question: str, sources: list[Source], messages: list[dict[str, str]],
              key: str, hit: Mapping[str, Any] | None) -> Iterator[Event]:
        """Structured answer: one call (or a cache hit), validate, render, sentence events."""
        labels = [s.label for s in sources]
        if hit is not None:
            raw, finish = hit["text"], hit.get("finish_reason")
            u = hit.get("usage", {})
            usage = Usage(int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)))
            cached, timings = True, {"llm": 0.0}
        else:
            self.require_key()
            estimate = approx_tokens(messages) + self.cfg.max_tokens // 2
            handle = self.pacer.acquire(estimate) if self.pacer else None
            t0 = self.clock()
            response = self.complete(
                model=self.cfg.model, messages=messages, stream=False,
                temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens,
                reasoning_effort=self.cfg.reasoning_effort, timeout=self.cfg.timeout_s,
                num_retries=self.cfg.num_retries, extra_body={"include_reasoning": False},
                response_format=answer_schema(labels),
            )
            elapsed = (self.clock() - t0) * 1000
            choice = (_get(response, "choices") or [{}])[0]
            raw = _get(_get(choice, "message"), "content") or ""  # never the reasoning field
            finish = _get(choice, "finish_reason")
            u = _get(response, "usage") or {}
            pt = int(_get(u, "prompt_tokens", 0) or 0)
            ct = int(_get(u, "completion_tokens", 0) or 0)
            if handle is not None and self.pacer is not None:
                self.pacer.settle(handle, pt + ct or estimate)
            usage = Usage(pt, ct, self.cfg.cost_usd(pt, ct))
            cached, timings = False, {"llm": elapsed, "ttft": elapsed}  # no stream: TTFT = all
        common = dict(usage=usage, cached=cached, finish_reason=finish,
                      truncated=finish == "length", timings_ms=timings, model=self.cfg.model)
        try:
            if finish == "length":
                raise ValueError("structured answer truncated at max_tokens")
            parsed = parse_structured(raw, labels)
        except ValueError:
            yield Event("done", self._abstained(question, sources, "invalid_output", **common))
            return
        if self.cache is not None and hit is None:
            self.cache.put(key, {"text": raw, "finish_reason": finish, "mode": "json",
                                 "usage": {"prompt_tokens": usage.prompt_tokens,
                                           "completion_tokens": usage.completion_tokens},
                                 "model": self.cfg.model, "prompt_version": self.prompt.version,
                                 "prompt_fingerprint": self.prompt_fp})
        if parsed.insufficient or not parsed.sentences:
            yield Event("done", self._abstained(question, sources, "model_declined", **common))
            return
        rendered = [render_sentences([sentence]) for sentence in parsed.sentences]
        for i, piece in enumerate(rendered):
            yield Event("token", piece if i == len(rendered) - 1 else piece + " ")
        answer = " ".join(rendered)
        common.pop("model")
        yield Event("done", GenerationResult(
            question=question, status="answered", abstain_reason=None, answer=answer,
            display=f"{answer}\n\n{DISCLAIMER}", sources=sources, model=self.cfg.model,
            prompt_version=self.prompt.version, prompt_fingerprint=self.prompt_fp, **common,
        ))

    def _live(self, question: str, sources: list[Source], messages: list[dict[str, str]],
              params: Mapping[str, Any], key: str) -> Iterator[Event]:
        self.require_key()
        estimate = approx_tokens(messages) + self.cfg.max_tokens // 2
        handle = self.pacer.acquire(estimate) if self.pacer else None
        t0 = self.clock()
        chunks = self.complete(
            model=self.cfg.model, messages=messages, stream=True,
            stream_options={"include_usage": True}, temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens, reasoning_effort=self.cfg.reasoning_effort,
            timeout=self.cfg.timeout_s, num_retries=self.cfg.num_retries,
            extra_body={"include_reasoning": False},
        )
        parts: list[str] = []
        gate = AbstainFilter()
        ttft: float | None = None
        finish_reason: str | None = None
        prompt_tokens = completion_tokens = 0
        for chunk in chunks:
            usage = _get(chunk, "usage")
            if usage:
                prompt_tokens = int(_get(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(_get(usage, "completion_tokens", 0) or 0)
            for choice in _get(chunk, "choices") or ():
                finish_reason = _get(choice, "finish_reason") or finish_reason
                piece = _get(_get(choice, "delta"), "content")  # never reasoning_content
                if not piece:
                    continue
                if ttft is None:
                    ttft = (self.clock() - t0) * 1000
                parts.append(piece)
                if out := gate.feed(piece):
                    yield Event("token", out)
        if gate.held and not is_abstain(gate.held):  # e.g. a one-word answer "INSUF..."
            yield Event("token", gate.held)
        elapsed = (self.clock() - t0) * 1000
        text = "".join(parts)
        if handle is not None and self.pacer is not None:
            self.pacer.settle(handle, prompt_tokens + completion_tokens or estimate)
        usage = Usage(prompt_tokens, completion_tokens,
                      self.cfg.cost_usd(prompt_tokens, completion_tokens))
        if self.cache is not None and finish_reason != "length":  # never cache a cut-off
            self.cache.put(key, {"text": text, "finish_reason": finish_reason,
                                 "usage": {"prompt_tokens": prompt_tokens,
                                           "completion_tokens": completion_tokens},
                                 "model": self.cfg.model, "prompt_version": self.prompt.version,
                                 "prompt_fingerprint": self.prompt_fp})
        timings = {"llm": elapsed, **({"ttft": ttft} if ttft is not None else {})}
        yield Event("done", self._finish(question, sources, text, usage=usage, cached=False,
                                         finish_reason=finish_reason, timings=timings))
