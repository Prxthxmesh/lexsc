"""Tests for lexsc.config and lexsc.logging_setup.

Principles:
- Build a fresh Settings() per test (the module-level singleton was created
  at import time, before monkeypatch changed anything).
- Assert invariants, not specific YAML values, so tuning the YAML never
  breaks tests.
- Test failure paths too: proving bad config is REJECTED is the point.
"""

import json
import logging
import os
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from lexsc.config import PROJECT_ROOT, Settings
from lexsc.logging_setup import JsonFormatter, setup_logging


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove LEXSC_* vars left in the developer's shell -> deterministic tests."""
    for key in list(os.environ):
        if key.upper().startswith("LEXSC_"):
            monkeypatch.delenv(key)


# --------------------------------------------------------------------- config


def test_settings_load_from_yaml() -> None:
    s = Settings()
    assert s.env in {"dev", "test", "prod"}
    assert s.data.years, "year range must be non-empty"
    assert s.data.years == sorted(s.data.years)
    assert s.rerank.top_n <= s.retrieval.top_k


def test_paths_are_absolute_and_under_project_root() -> None:
    s = Settings()
    for p in (s.data.raw_dir, s.data.extracted_dir, s.data.chunks_dir, s.qdrant.path):
        assert p.is_absolute()
        assert p.is_relative_to(PROJECT_ROOT)


def test_env_override_patches_single_key(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = Settings()
    monkeypatch.setenv("LEXSC_RERANK__TOP_N", "3")
    s = Settings()
    assert s.rerank.top_n == 3  # from env (string "3" coerced to int)
    assert s.rerank.model == baseline.rerank.model  # rest of section still from YAML


def test_invalid_literal_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEXSC_RETRIEVAL__MODE", "hybird")  # typo
    with pytest.raises(ValidationError, match="retrieval.mode"):
        Settings()


def test_cross_field_rule_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reranker can't return more passages than it receives.
    monkeypatch.setenv("LEXSC_RERANK__TOP_N", "1000000")
    with pytest.raises(ValidationError, match="top_n"):
        Settings()


def test_year_order_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEXSC_DATA__YEAR_START", "2025")
    monkeypatch.setenv("LEXSC_DATA__YEAR_END", "2020")
    with pytest.raises(ValidationError, match="year_end"):
        Settings()


def test_unknown_yaml_key_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Copy the real config, inject a typo'd key, point LEXSC_CONFIG_FILE at it.
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "settings.yaml").read_text("utf-8"))
    cfg["rerank"]["top_nn"] = 6
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv("LEXSC_CONFIG_FILE", str(bad))
    with pytest.raises(ValidationError, match="top_nn"):
        Settings()


def test_secret_is_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "sk-test-not-real")
    s = Settings()
    assert s.groq_api_key is not None
    assert s.groq_api_key.get_secret_value() == "sk-test-not-real"
    assert "sk-test-not-real" not in repr(s)
    assert "sk-test-not-real" not in s.model_dump_json()


# -------------------------------------------------------------------- logging


def test_json_formatter_includes_extras() -> None:
    record = logging.LogRecord("lexsc.t", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    record.doc_id = "d1"  # what `extra={"doc_id": "d1"}` does under the hood
    out = json.loads(JsonFormatter().format(record))
    assert out["msg"] == "hello world"
    assert out["level"] == "INFO"
    assert out["logger"] == "lexsc.t"
    assert out["doc_id"] == "d1"
    assert out["ts"].endswith("+00:00")  # UTC


def test_setup_logging_is_idempotent() -> None:
    root = logging.getLogger()
    try:
        setup_logging(level="INFO", json_logs=False)
        setup_logging(level="INFO", json_logs=False)
        ours = [h for h in root.handlers if h.get_name() == "lexsc"]
        assert len(ours) == 1
    finally:
        # Leave global logging state as we found it for other tests.
        for h in [h for h in root.handlers if h.get_name() == "lexsc"]:
            root.removeHandler(h)
