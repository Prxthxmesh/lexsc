"""Logging setup for LexSC entry points (scripts, pipeline, API, eval).

Rules:
- Library modules ONLY do:  log = logging.getLogger(__name__)
- Entry points call setup_logging() once.
- Pass structured fields via `extra`, not f-strings:
      log.info("extracted", extra={"doc_id": doc_id, "n_pages": n})
  Text mode renders them as key=value; JSON mode as top-level keys.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

_HANDLER_NAME = "lexsc"  # lets us find/replace our handler => idempotent setup

# Chatty third-party loggers: keep them at WARNING so our logs stay readable.
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock", "LiteLLM")

# Attributes every LogRecord has. Anything else on a record came from `extra`.
_RESERVED_ATTRS = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "taskName",  # added in Python 3.12
}


def _extras(record: logging.LogRecord) -> dict[str, Any]:
    """Fields passed via `extra={...}` (everything non-standard on the record)."""
    return {
        k: v
        for k, v in record.__dict__.items()
        if k not in _RESERVED_ATTRS and not k.startswith("_")
    }


class JsonFormatter(logging.Formatter):
    """One JSON object per line: easy to grep, parse, and aggregate."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            # UTC + ISO-8601: unambiguous across machines and time zones.
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(_extras(record))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # default=str: Paths, datetimes, etc. never crash logging.
        return json.dumps(payload, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Human-readable dev format; extras appended as key=value."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802 (stdlib name)
        # Override formatMessage (not format) so extras come BEFORE any
        # traceback, which the base class appends after the message.
        line = super().formatMessage(record)
        extras = _extras(record)
        if extras:
            line += " | " + " ".join(f"{k}={v}" for k, v in extras.items())
        return line


def setup_logging(level: str | None = None, json_logs: bool | None = None) -> None:
    """Configure root logging once. Safe to call repeatedly (idempotent).

    Args default to settings.log.* so behaviour is driven by config/env,
    but callers (tests, CLI flags) can override explicitly.
    """
    # Imported here, not at module top: importing this module stays free of
    # side effects (no config load) — e.g. tests can use the formatters alone.
    from lexsc.config import settings

    level = (level or settings.log.level).upper()
    json_logs = settings.log.json_logs if json_logs is None else json_logs

    # Windows consoles (cp1252) can't encode every character in case names;
    # escape instead of raising UnicodeEncodeError mid-run.
    reconfigure = getattr(sys.stderr, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")

    root = logging.getLogger()
    # Remove only OUR previous handler (idempotency) — leave others alone,
    # e.g. pytest's caplog handler.
    for handler in list(root.handlers):
        if handler.get_name() == _HANDLER_NAME:
            root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stderr)  # stdout stays clean for data
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter() if json_logs else TextFormatter())
    root.addHandler(handler)
    root.setLevel(level)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Route warnings.warn(...) (e.g. library deprecations) through logging.
    logging.captureWarnings(True)


__all__ = ["JsonFormatter", "TextFormatter", "setup_logging"]
