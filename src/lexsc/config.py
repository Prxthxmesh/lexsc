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
    embeddings_dir: Path  # dense-vector cache written by index.py (portable .npz files)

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
    dense_dim: PositiveInt  # embed.py compares it with the model's real output size
    sparse_model: str
    batch_size: PositiveInt
    # ONNX Runtime intra-op threads; None => onnxruntime decides (usually all cores).
    threads: PositiveInt | None = None
    # fastembed data parallelism: None = one process, 0 = one worker per core, N = N workers.
    # 0 is a real value here, so the type is NonNegativeInt, not PositiveInt.
    parallel: NonNegativeInt | None = None
    # Run the dense model on an NVIDIA GPU (needs fastembed-gpu). Off locally; the Kaggle
    # run sets LEXSC_EMBEDDING__CUDA=true. BM25 is CPU tokenisation, so it ignores this.
    cuda: bool = False
    cache_dir: Path
    query_instruction: str = ""  # "" disables it (ablation)


# Chunk variants written by pipeline.py (data/processed/chunks/<variant>/). One Qdrant
# collection per variant: each has its own BM25 IDF statistics and its own ablation arm.
ChunkVariant = Literal["paragraph", "paragraph-noheader", "fixed"]


class QdrantSettings(_Section):
    url: str | None = None  # None => local embedded mode at `path`
    api_key: SecretStr | None = None  # env only: LEXSC_QDRANT__API_KEY (never in YAML)
    path: Path
    timeout_s: PositiveInt  # qdrant-client takes an int number of seconds
    # Qdrant collection names allow more characters, but restricting them to [A-Za-z0-9_]
    # keeps names safe in URLs, file paths and shell commands.
    collection_prefix: str = Field(pattern=r"^[A-Za-z0-9_]+$")
    variant: ChunkVariant
    dense_vector_name: str = Field(min_length=1)
    sparse_vector_name: str = Field(min_length=1)
    upsert_batch_size: PositiveInt

    @model_validator(mode="after")
    def _distinct_vector_names(self) -> Self:
        # Both vectors live on the same point under these names; equal names would make
        # Qdrant reject the collection, so fail here with a clearer message.
        if self.dense_vector_name == self.sparse_vector_name:
            raise ValueError("dense_vector_name and sparse_vector_name must differ")
        return self

    @property
    def use_server(self) -> bool:
        return self.url is not None

    def collection_for(self, variant: str) -> str:
        """'paragraph-noheader' -> 'lexsc_judgments_paragraph_noheader'.

        Takes any variant (not just self.variant) so search_demo/eval can compare arms.
        """
        return f"{self.collection_prefix}_{variant.replace('-', '_')}"

    @property
    def collection_name(self) -> str:
        """The collection this process indexes into / searches."""
        return self.collection_for(self.variant)


class RetrievalSettings(_Section):
    mode: Literal["dense_only", "sparse_only", "hybrid"]
    prefetch_limit: PositiveInt  # per-branch candidates in hybrid mode
    top_k: PositiveInt  # candidates handed to the reranker

    @model_validator(mode="after")
    def _top_k_fits_prefetch(self) -> Self:
        # In hybrid mode RRF can only rank what the prefetches returned. If dense and
        # sparse agree completely, the fused list has just prefetch_limit unique points, so
        # top_k > prefetch_limit could not be guaranteed. (Task P0, now built in.)
        if self.top_k > self.prefetch_limit:
            raise ValueError(
                f"top_k ({self.top_k}) must be <= prefetch_limit ({self.prefetch_limit})"
            )
        return self


# Mirrors rerank.HeadnotePolicy. Defined here, not imported: config must stay importable
# without the retrieval stack (qdrant-client, fastembed).
HeadnotePolicy = Literal["keep", "retrieval_only", "downweight", "drop"]


class RerankSettings(_Section):
    enabled: bool
    model: str  # any fastembed TextCrossEncoder; the gate threshold is calibrated per model
    candidates: PositiveInt  # retrieval hits that get cross-encoded (cost is linear in it)
    top_n: PositiveInt
    batch_size: PositiveInt
    include_header: bool  # score "header\n\ntext" like the embedder does (ablation)
    # No max_length: fastembed fixes truncation at 512 tokens (measured), so a key here
    # would claim a control we don't have.
    # Headnotes (payload method "preamble"), D5.10 + D6.12. retrieval_only: ranked and
    # counted by the gate, never cited. "drop" is applied at SEARCH time by the caller
    # (SearchFilters.exclude_methods); the stage itself then sees no headnotes.
    headnote: HeadnotePolicy = "retrieval_only"
    headnote_penalty: float = Field(default=2.0, ge=0)  # logits; used by "downweight" only

    @model_validator(mode="after")
    def _top_n_fits_candidates(self) -> Self:
        if self.top_n > self.candidates:
            raise ValueError(f"top_n ({self.top_n}) must be <= candidates ({self.candidates})")
        if self.headnote == "downweight" and not self.enabled:
            # Same rule as RerankStage, but at startup instead of at the first query.
            raise ValueError("rerank.headnote 'downweight' needs rerank.enabled (it shifts logits)")
        return self


class GateSettings(_Section):
    # Scale: sigmoid(cross-encoder logit) in [0, 1]. Outside that range the gate would
    # either never or always fire, so a typo like 3 instead of 0.3 must fail at startup.
    min_rerank_score: float = Field(ge=0, le=1)
    min_sources: PositiveInt  # confident <=> >= this many passages score >= threshold


class _LLMEndpoint(_Section):
    """One LLM role (generator or judge): model, sampling, limits, price, cache.

    Values live in settings.yaml; the API key is GROQ_API_KEY (env only, see Settings).
    """

    model: str = Field(min_length=1)  # any LiteLLM model string, e.g. groq/openai/gpt-oss-20b
    temperature: float = Field(ge=0, le=2)
    reasoning_effort: Literal["low", "medium", "high"]
    # gpt-oss counts its (hidden) reasoning tokens against max_tokens: leave room for both.
    max_tokens: PositiveInt
    timeout_s: float = Field(gt=0)
    num_retries: NonNegativeInt
    # Bump when the prompt text changes: part of the response-cache key and of every report,
    # so answers from different prompts are never mixed or compared as like for like.
    prompt_version: str = Field(min_length=1)
    # USD per 1M tokens, copied from the provider's price page (date in settings.yaml).
    # Used for cost/query in reports; 0 is allowed (local or free models).
    price_input_per_mtok: float = Field(ge=0)
    price_output_per_mtok: float = Field(ge=0)
    # Client-side pacing so a 38-question eval never trips the provider's limits. None = no
    # limit enforced. tokens_per_day is checked BEFORE a run (estimated), not mid-run.
    tokens_per_minute: PositiveInt | None = None
    requests_per_minute: PositiveInt | None = None
    tokens_per_day: PositiveInt | None = None
    # Response cache (one JSON file per request hash). None = no cache. Re-running an eval
    # with an unchanged model + prompt + sources then costs no tokens.
    cache_dir: Path | None = None

    @model_validator(mode="after")
    def _one_request_fits_the_minute(self) -> Self:
        # A request reserves max_tokens of output; if that alone exceeds the per-minute
        # budget, the pacer could never send it.
        if self.tokens_per_minute is not None and self.max_tokens >= self.tokens_per_minute:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) must be < tokens_per_minute "
                f"({self.tokens_per_minute})"
            )
        return self

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Price of one call from the provider's token counts (completion includes reasoning)."""
        return (prompt_tokens * self.price_input_per_mtok
                + completion_tokens * self.price_output_per_mtok) / 1_000_000


class LLMSettings(_LLMEndpoint):
    """The answer generator (Phase 7 generate.py)."""

    stream: bool = True  # stream tokens to the caller; verification runs on the full text


class JudgeSettings(_LLMEndpoint):
    """LLM-as-judge for answer metrics (Phase 7 evaluation only, never at query time)."""

    enabled: bool = True  # off => only the deterministic citation checks run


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
    judge: JudgeSettings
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
        if self.rerank.candidates > self.retrieval.top_k:
            raise ValueError("rerank.candidates must be <= retrieval.top_k")
        if self.gate.min_sources > self.rerank.top_n:
            # The gate counts passages among the reranked top_n; asking for more than
            # top_n would make every query abstain.
            raise ValueError("gate.min_sources must be <= rerank.top_n")

        # Make every path absolute (anchored at the project root) once, here,
        # so no other module ever has to think about the working directory.
        self.data.raw_dir = _resolve(self.data.raw_dir)
        self.data.extracted_dir = _resolve(self.data.extracted_dir)
        self.data.chunks_dir = _resolve(self.data.chunks_dir)
        self.data.embeddings_dir = _resolve(self.data.embeddings_dir)
        self.embedding.cache_dir = _resolve(self.embedding.cache_dir)
        self.qdrant.path = _resolve(self.qdrant.path)
        self.eval.golden_set = _resolve(self.eval.golden_set)
        self.eval.reports_dir = _resolve(self.eval.reports_dir)
        for endpoint in (self.llm, self.judge):
            if endpoint.cache_dir is not None:
                endpoint.cache_dir = _resolve(endpoint.cache_dir)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load once per process. Tests: build Settings() directly, or cache_clear()."""
    return Settings()


settings = get_settings()

__all__ = [
    "PROJECT_ROOT",
    "ChunkVariant",
    "HeadnotePolicy",
    "Settings",
    "get_settings",
    "settings",
]
