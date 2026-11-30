"""Typed, validated configuration for LexSC.

Sources (highest precedence first), deep-merged per key:
    1. kwargs passed to Settings(...)        (tests)
    2. environment variables  LEXSC_<SECTION>__<KEY>  (.env is loaded into the
       environment first; real shell variables win over .env)
    3. configs/settings.yaml                 (single source of default VALUES)

Code defines types and constraints, YAML defines values. Bad config fails at
startup with a precise error instead of deep inside a long pipeline run.

Usage:
    from lexsc.config import settings
    settings.rerank.top_n
"""

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# ----------------------------------------------------------------------------
# Project root + environment bootstrap
# ----------------------------------------------------------------------------


def _find_project_root() -> Path:
    """Locate the repo root so relative paths work from ANY working directory.

    Walk up from this file until we find pyproject.toml (works with the
    editable install). LEXSC_ROOT overrides it (e.g. inside Docker).
    """
    if env_root := os.environ.get("LEXSC_ROOT"):
        return Path(env_root).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()

# Put .env values into os.environ so third-party libraries (LiteLLM reads
# GROQ_API_KEY, HF reads HF_TOKEN) see them too. pydantic-settings' own
# env_file support would NOT do this. override=False => real env vars win.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _config_file() -> Path:
    """YAML path; LEXSC_CONFIG_FILE lets tests/experiments use another file."""
    path = Path(os.environ.get("LEXSC_CONFIG_FILE", "configs/settings.yaml"))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        # Fail loudly: silently running without config is worse than crashing.
        raise FileNotFoundError(f"LexSC config file not found: {path}")
    return path


def _resolve(path: Path) -> Path:
    """Relative config paths are relative to the project root, not the CWD."""
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _compile(pattern: str, *, needs_group: bool = False) -> re.Pattern[str]:
    """Compile a regex from config, turning errors into clear validation messages.

    needs_group: the pattern must capture the paragraph number in group 1, because
    chunk.py reads `int(match.group(1))`. A pattern without a group would only fail
    there, mid-run; checking here makes it fail at startup instead.
    """
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    if needs_group and compiled.groups < 1:
        raise ValueError(f"regex {pattern!r} must capture the paragraph number in group 1")
    return compiled


# ----------------------------------------------------------------------------
# Section models — one per pipeline stage, mirroring settings.yaml
# ----------------------------------------------------------------------------


class _Section(BaseModel):
    # Unknown keys (typos like `top_nn`) are errors, not silently ignored.
    model_config = ConfigDict(extra="forbid")


class DataSettings(_Section):
    s3_bucket: str
    s3_region: str
    language: str
    year_start: int = Field(ge=1950, le=2100)
    year_end: int = Field(ge=1950, le=2100)
    raw_dir: Path
    extracted_dir: Path
    chunks_dir: Path

    # --- Data facts confirmed in Phase 2 (evidence: docs/DATA_REPORT.md) ---------
    # They were `str | None = None` until confirmed. Now they're required: a config
    # without them is incomplete, and should fail at startup rather than run on guesses.

    # Join (DATA_REPORT §5): doc_id = metadata[metadata_join_key]
    #                              = PDF filename stem with pdf_stem_suffix removed.
    metadata_join_key: str = Field(min_length=1)
    pdf_stem_suffix: str  # "_EN" for the English tars; "" would mean "use the stem as-is"
    date_format: str = Field(min_length=2)  # decision_date is text; never let pandas guess

    # Paragraph numbering (DATA_REPORT §6). Every pattern captures the number in group 1.
    paragraph_regex: str
    paragraph_fallback_regexes: list[str]  # tried in order, per document
    min_numbered_paras: PositiveInt  # a strategy needs >= this many in-sequence paras

    # Where the court's own text starts (DATA_REPORT §6), tried tier by tier:
    #   1. body_start_markers (searched anywhere in a line)
    #   2. body_heading_regex (whole line, e.g. "ORDER" / "J U D G M E N T")
    #   3. the first line matching paragraph_regex whose number is 1 (needs no setting)
    body_start_markers: list[str] = Field(min_length=1)
    body_heading_regex: str

    @field_validator("paragraph_regex")
    @classmethod
    def _paragraph_regex_ok(cls, v: str) -> str:
        # Catch a broken regex at startup, not when chunking 10k documents.
        _compile(v, needs_group=True)
        return v

    @field_validator("paragraph_fallback_regexes")
    @classmethod
    def _fallbacks_ok(cls, v: list[str]) -> list[str]:
        for pattern in v:
            _compile(pattern, needs_group=True)
        return v

    @field_validator("body_start_markers")
    @classmethod
    def _markers_ok(cls, v: list[str]) -> list[str]:
        for pattern in v:
            _compile(pattern)
        return v

    @field_validator("body_heading_regex")
    @classmethod
    def _heading_ok(cls, v: str) -> str:
        _compile(v)
        return v

    @model_validator(mode="after")
    def _check_years(self) -> Self:
        if self.year_end < self.year_start:
            raise ValueError(f"year_end ({self.year_end}) < year_start ({self.year_start})")
        return self

    @property
    def years(self) -> list[int]:
        """Inclusive list of years to process."""
        return list(range(self.year_start, self.year_end + 1))


class ExtractionSettings(_Section):
    needs_ocr_chars_per_page: PositiveInt
    skip_existing: bool


class CleaningSettings(_Section):
    repeat_line_min_page_frac: float = Field(gt=0, le=1)
    min_pages_for_repeat_detection: int = Field(ge=2)


class ChunkingSettings(_Section):
    strategy: Literal["paragraph", "fixed"]
    tokenizer: str
    target_tokens: PositiveInt
    overlap_paragraphs: NonNegativeInt
    max_embed_tokens: PositiveInt
    fixed_size_tokens: PositiveInt
    fixed_overlap_tokens: NonNegativeInt
    include_context_header: bool

    @model_validator(mode="after")
    def _check_budgets(self) -> Self:
        # Cross-field rules a type alone can't express.
        if self.target_tokens > self.max_embed_tokens:
            raise ValueError("target_tokens must be <= max_embed_tokens (embedder would truncate)")
        if self.fixed_size_tokens > self.max_embed_tokens:
            raise ValueError("fixed_size_tokens must be <= max_embed_tokens")
        if self.fixed_overlap_tokens >= self.fixed_size_tokens:
            raise ValueError("fixed_overlap_tokens must be < fixed_size_tokens (infinite loop)")
        return self


class EmbeddingSettings(_Section):
    dense_model: str
    dense_dim: PositiveInt
    sparse_model: str
    batch_size: PositiveInt
    cache_dir: Path
    query_instruction: str = ""  # "" disables it (ablation)


class QdrantSettings(_Section):
    url: str | None = None  # None => local embedded mode at `path`
    api_key: SecretStr | None = None
    path: Path
    collection: str
    dense_vector_name: str
    sparse_vector_name: str
    upsert_batch_size: PositiveInt

    @property
    def use_server(self) -> bool:
        return self.url is not None


class RetrievalSettings(_Section):
    mode: Literal["dense_only", "sparse_only", "hybrid"]
    prefetch_limit: PositiveInt
    top_k: PositiveInt


class RerankSettings(_Section):
    enabled: bool
    model: str
    top_n: PositiveInt
    batch_size: PositiveInt
    max_length: PositiveInt


class GateSettings(_Section):
    min_rerank_score: float
    min_sources: PositiveInt


class LLMSettings(_Section):
    model: str
    temperature: float = Field(ge=0, le=2)
    reasoning_effort: Literal["low", "medium", "high"]
    max_tokens: PositiveInt
    timeout_s: float = Field(gt=0)
    num_retries: NonNegativeInt


class CacheSettings(_Section):
    redis_url: str | None = None  # None => in-memory TTL fallback
    ttl_s: PositiveInt
    max_items: PositiveInt
    config_version: str


class ApiSettings(_Section):
    host: str
    port: int = Field(ge=1, le=65535)
    cors_origins: list[str]
    max_question_chars: PositiveInt


class LogSettings(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    json_logs: bool


class EvalSettings(_Section):
    golden_set: Path
    reports_dir: Path
    k_values: list[PositiveInt]


# ----------------------------------------------------------------------------
# Root settings
# ----------------------------------------------------------------------------


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LEXSC_",  # avoid collisions with other tools' env vars
        env_nested_delimiter="__",  # LEXSC_RERANK__TOP_N -> rerank.top_n
        env_ignore_empty=True,  # `LEXSC_X=` (empty) means "unset", not ""
        extra="forbid",
    )

    env: Literal["dev", "test", "prod"]

    # Secret: read from GROQ_API_KEY (no prefix; LiteLLM uses the same name).
    # SecretStr => prints as '**********'. Optional so ingestion/tests run
    # without it; generation checks it explicitly.
    groq_api_key: SecretStr | None = Field(default=None, validation_alias="GROQ_API_KEY")

    data: DataSettings
    extraction: ExtractionSettings
    cleaning: CleaningSettings
    chunking: ChunkingSettings
    embedding: EmbeddingSettings
    qdrant: QdrantSettings
    retrieval: RetrievalSettings
    rerank: RerankSettings
    gate: GateSettings
    llm: LLMSettings
    cache: CacheSettings
    api: ApiSettings
    log: LogSettings
    eval: EvalSettings

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Order = precedence (first wins). dotenv/file secrets are dropped:
        # .env is already in os.environ via load_dotenv above.
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(
                settings_cls, yaml_file=_config_file(), yaml_file_encoding="utf-8"
            ),
        )

    @model_validator(mode="after")
    def _cross_section_checks_and_paths(self) -> Self:
        if self.rerank.top_n > self.retrieval.top_k:
            raise ValueError("rerank.top_n must be <= retrieval.top_k")

        # Make every path absolute (anchored at the project root) once, here,
        # so no other module ever has to think about the working directory.
        self.data.raw_dir = _resolve(self.data.raw_dir)
        self.data.extracted_dir = _resolve(self.data.extracted_dir)
        self.data.chunks_dir = _resolve(self.data.chunks_dir)
        self.embedding.cache_dir = _resolve(self.embedding.cache_dir)
        self.qdrant.path = _resolve(self.qdrant.path)
        self.eval.golden_set = _resolve(self.eval.golden_set)
        self.eval.reports_dir = _resolve(self.eval.reports_dir)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load once per process. Tests: build Settings() directly, or cache_clear()."""
    return Settings()


settings = get_settings()

__all__ = ["PROJECT_ROOT", "Settings", "get_settings", "settings"]
