"""Experiment specs and named suites for Phase 6 (pure: no I/O, no Qdrant, no models).

One ExperimentSpec = one retrieval configuration run over the whole golden set. A suite is an
ordered tuple of specs that differ in ONE setting at a time, so each table row isolates one
effect. run_eval.py turns a spec into a HybridRetriever + RerankStage and records results.

Ranking that the metrics see (doc level, after dedupe):
    reranked candidates (all `candidates` scored, sorted by score)  +  the rest of the top_k
    retrieval list in retrieval order. Without a reranker it is the retrieval order.
Sources = the first `top_n` passages after the headnote policy; they are what Phase 7 would cite.

Headnote policies (D5.10; "headnote" = chunk with payload method == "preamble"):
    keep            baseline: headnotes compete everywhere.
    retrieval_only  headnotes rank docs, but are never sources (filtered out of the top_n).
                    Doc-level ranking metrics equal `keep`; what changes is source coverage.
    downweight      subtract `headnote_penalty` from headnote rerank LOGITS before sorting.
    drop            exclude headnotes at search time (Qdrant must_not filter).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Literal, get_args

Variant = Literal["paragraph", "paragraph-noheader", "fixed"]
Mode = Literal["dense_only", "sparse_only", "hybrid"]
HeadnotePolicy = Literal["keep", "retrieval_only", "downweight", "drop"]

VARIANTS: tuple[str, ...] = get_args(Variant)
MODES: tuple[str, ...] = get_args(Mode)  # run_eval asserts this equals retrieval.hybrid.MODES
HEADNOTE_POLICIES: tuple[str, ...] = get_args(HeadnotePolicy)

MINILM = "Xenova/ms-marco-MiniLM-L-6-v2"
JINA_TURBO = "jinaai/jina-reranker-v1-turbo-en"
BGE_BASE = "BAAI/bge-reranker-base"
RERANKERS: dict[str, str] = {"minilm": MINILM, "jina-turbo": JINA_TURBO, "bge-base": BGE_BASE}

_SLUG_BAD = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ExperimentSpec:
    name: str  # unique within a suite; used as the row key and in file names
    label: str  # human-readable row label for the README table
    variant: Variant = "paragraph"
    mode: Mode = "hybrid"
    reranker: str | None = None  # fastembed model name; None = no rerank stage
    candidates: int = 20  # how many retrieval hits the reranker scores
    top_n: int = 6  # sources kept for generation
    top_k: int = 50  # retrieval list length
    prefetch_limit: int = 50  # per-branch prefetch in hybrid mode
    headnote: HeadnotePolicy = "keep"
    headnote_penalty: float = 2.0  # logits subtracted under "downweight"
    query_instruction: bool = True  # bge query prefix on/off (dense branch only)
    rrf_k: int | None = None  # None = Qdrant's default RRF constant

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.+-]*", self.name):
            raise ValueError(f"bad experiment name {self.name!r}")
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.headnote not in HEADNOTE_POLICIES:
            raise ValueError(f"unknown headnote policy {self.headnote!r}")
        if not 1 <= self.top_n <= self.candidates <= self.top_k <= self.prefetch_limit:
            raise ValueError("need 1 <= top_n <= candidates <= top_k <= prefetch_limit")
        if self.headnote == "downweight" and self.reranker is None:
            raise ValueError("headnote='downweight' acts on rerank logits: needs a reranker")
        if self.headnote_penalty < 0:
            raise ValueError("headnote_penalty must be >= 0")
        if self.rrf_k is not None and (self.mode != "hybrid" or self.rrf_k < 1):
            raise ValueError("rrf_k needs mode='hybrid' and k >= 1")
        if self.variant == "fixed" and self.headnote != "keep":
            # fixed chunks are token windows (method "fixed"): there is no headnote to act on
            raise ValueError("headnote policies other than 'keep' need a paragraph variant")

    @property
    def reranker_short(self) -> str:
        if self.reranker is None:
            return "none"
        for short, full in RERANKERS.items():
            if full == self.reranker:
                return short
        return _SLUG_BAD.sub("-", self.reranker.lower()).strip("-")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


# --------------------------------------------------------------------------- suites
def _ablation() -> tuple[ExperimentSpec, ...]:
    # The fixed collection was embedded WITH context headers (checked: 77,324/77,324 chunks), and
    # there is no fixed-without-header collection. So the forward path keeps headers on and
    # changes one thing per row (a1 -> a4); the header effect is a leave-one-out row (a5 vs a2):
    # same paragraph chunks, dense only, headers removed. Rows a1-a3 and a5 have no reranker.
    return (
        ExperimentSpec(
            name="a1-dense-fixed",
            label="dense + fixed chunks (with headers)",
            variant="fixed",
            mode="dense_only",
        ),
        ExperimentSpec(
            name="a2-paragraph", label="+ paragraph chunks", variant="paragraph", mode="dense_only"
        ),
        ExperimentSpec(
            name="a3-hybrid", label="+ hybrid (BM25, RRF)", variant="paragraph", mode="hybrid"
        ),
        ExperimentSpec(
            name="a4-rerank",
            label="+ rerank (MiniLM-L-6)",
            variant="paragraph",
            mode="hybrid",
            reranker=MINILM,
        ),
        ExperimentSpec(
            name="a5-no-headers",
            label="a2 without context headers (leave-one-out)",
            variant="paragraph-noheader",
            mode="dense_only",
        ),
    )


def _rerankers() -> tuple[ExperimentSpec, ...]:
    rows = [ExperimentSpec(name="r-none", label="no reranker")]
    for short, model in RERANKERS.items():
        rows.append(ExperimentSpec(name=f"r-{short}", label=short, reranker=model))
    return tuple(rows)


def _candidates() -> tuple[ExperimentSpec, ...]:
    # bge-base at 50 pairs is ~27 s/query on this CPU: deliberately left out.
    return tuple(
        ExperimentSpec(
            name=f"c-{short}-{n}",
            label=f"{short}, {n} candidates",
            reranker=RERANKERS[short],
            candidates=n,
        )
        for short in ("minilm", "jina-turbo")
        for n in (20, 50)
    )


def _headnote() -> tuple[ExperimentSpec, ...]:
    return tuple(
        ExperimentSpec(
            name=f"h-{policy.replace('_', '-')}",
            label=f"headnotes: {policy}",
            reranker=MINILM,
            headnote=policy,
        )  # type: ignore[arg-type]
        for policy in HEADNOTE_POLICIES
    )


def _instruction() -> tuple[ExperimentSpec, ...]:
    return tuple(
        ExperimentSpec(
            name=f"i-{mode.split('_')[0]}-{'on' if on else 'off'}",
            label=f"{mode}, query instruction {'on' if on else 'off'}",
            mode=mode,
            query_instruction=on,
        )  # type: ignore[arg-type]
        for mode in ("dense_only", "hybrid")
        for on in (True, False)
    )


def _rrf() -> tuple[ExperimentSpec, ...]:
    return tuple(
        ExperimentSpec(
            name=f"k-{'default' if k is None else k}", label=f"RRF k = {k or 'default'}", rrf_k=k
        )
        for k in (None, 10, 60)
    )


SUITES: dict[str, tuple[ExperimentSpec, ...]] = {
    "ablation": _ablation(),
    "rerankers": _rerankers(),
    "candidates": _candidates(),
    "headnote": _headnote(),
    "instruction": _instruction(),
    "rrf": _rrf(),
}


def get_suite(name: str) -> tuple[ExperimentSpec, ...]:
    try:
        return SUITES[name]
    except KeyError:
        raise ValueError(f"unknown suite {name!r}; choose from {sorted(SUITES)}") from None


def check_suite(specs: Sequence[ExperimentSpec]) -> None:
    """Names unique within a suite (they key result rows and files)."""
    names = [s.name for s in specs]
    if dupes := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"duplicate experiment names: {dupes}")


def override(spec: ExperimentSpec, **changes: object) -> ExperimentSpec:
    """Copy with changes; validation runs again (frozen dataclass + __post_init__)."""
    return replace(spec, **changes)  # type: ignore[arg-type]


for _specs in SUITES.values():
    check_suite(_specs)
