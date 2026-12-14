"""Golden-set schema, loader, writer and checks (Phase 6).

eval/golden_set.jsonl holds one JSON object per line:

    {"id": "doc-001", "category": "doctrine", "answerable": true,
     "question": "...", "relevant_doc_ids": ["..."], "nonrelevant_doc_ids": [],
     "answer_keypoints": ["..."], "filters": null, "notes": "seed: <doc_id> p16"}

Rules (enforced by the model, so a bad line fails at load time with its line number):
- answerable <=> relevant_doc_ids is non-empty; category "unanswerable" => answerable false.
  Any other category may also be unanswerable (e.g. a filtered question whose filter excludes
  the only authority): that tests filters AND the gate.
- category "filtered" => filters is set; year_from <= year_to.
- relevant and nonrelevant doc ids are unique and disjoint. nonrelevant_doc_ids records docs
  YOU judged not relevant during pooling, so the next pooling round only shows unjudged docs.

This module knows nothing about Qdrant: doc-id existence is checked against a set the caller
passes in (run_eval builds it from the collection), and filters convert to SearchFilters there.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Category = Literal["doctrine", "statute", "case_specific", "filtered", "unanswerable"]
CATEGORIES: tuple[str, ...] = get_args(Category)

# Phase 6 commitments from the progress doc.
MIN_QUESTIONS = 30
MIN_UNANSWERABLE = 10


class GoldenSetError(ValueError):
    """Raised for any malformed golden-set file; message starts with path:line."""


class GoldenFilters(BaseModel):
    """Search filters a question is asked under; mirrors retrieval.hybrid.SearchFilters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    year_from: int | None = None
    year_to: int | None = None
    judges: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> GoldenFilters:
        if self.year_from is None and self.year_to is None and not self.judges:
            raise ValueError("filters given but empty; use null instead")
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError(f"year_from {self.year_from} > year_to {self.year_to}")
        return self


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    category: Category
    answerable: bool
    question: str = Field(min_length=10)
    relevant_doc_ids: tuple[str, ...] = ()
    nonrelevant_doc_ids: tuple[str, ...] = ()
    answer_keypoints: tuple[str, ...] = ()
    filters: GoldenFilters | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _check(self) -> GoldenQuestion:
        rel, non = self.relevant_doc_ids, self.nonrelevant_doc_ids
        if self.answerable != bool(rel):
            raise ValueError("answerable must be true exactly when relevant_doc_ids is non-empty")
        if self.category == "unanswerable" and self.answerable:
            raise ValueError("category 'unanswerable' requires answerable=false")
        if self.category == "filtered" and self.filters is None:
            raise ValueError("category 'filtered' requires filters")
        if len(set(rel)) != len(rel) or len(set(non)) != len(non):
            raise ValueError("duplicate doc ids in relevant/nonrelevant lists")
        if overlap := set(rel) & set(non):
            raise ValueError(f"doc ids both relevant and nonrelevant: {sorted(overlap)}")
        if any(not d.strip() for d in (*rel, *non)):
            raise ValueError("empty doc id")
        if self.answerable and not self.answer_keypoints:
            # Phase 7 scores answers against these; require them now while the case is fresh.
            raise ValueError("answerable questions need at least one answer_keypoint")
        return self

    @property
    def judged_doc_ids(self) -> frozenset[str]:
        return frozenset(self.relevant_doc_ids) | frozenset(self.nonrelevant_doc_ids)


# --------------------------------------------------------------------------- I/O
def parse_golden(lines: Iterable[str], source: str = "<golden>") -> list[GoldenQuestion]:
    """Parse JSONL text; blank lines are skipped. Errors carry source:line."""
    questions: list[GoldenQuestion] = []
    seen: dict[str, int] = {}
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            q = GoldenQuestion.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            raise GoldenSetError(f"{source}:{lineno}: invalid JSON: {exc.msg}") from exc
        except ValidationError as exc:
            errs = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or '<question>'}: {e['msg']}"
                for e in exc.errors()
            )
            raise GoldenSetError(f"{source}:{lineno}: {errs}") from exc
        if q.id in seen:
            raise GoldenSetError(f"{source}:{lineno}: duplicate id {q.id!r} (line {seen[q.id]})")
        seen[q.id] = lineno
        questions.append(q)
    if not questions:
        raise GoldenSetError(f"{source}: no questions")
    return questions


def load_golden(path: str | Path) -> list[GoldenQuestion]:
    path = Path(path)
    # utf-8-sig: Windows editors / PowerShell Out-File may prepend a BOM (same as read_doc_ids).
    return parse_golden(path.read_text(encoding="utf-8-sig").splitlines(), source=str(path))


def dump_golden(questions: Sequence[GoldenQuestion], path: str | Path) -> None:
    """Write JSONL atomically (tmp + replace) so an interrupted pooling run can't truncate it."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    body = "".join(
        json.dumps(q.model_dump(mode="json"), ensure_ascii=False) + "\n" for q in questions
    )
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)


def golden_fingerprint(questions: Sequence[GoldenQuestion]) -> str:
    """Short content hash for report stamps; ignores whitespace/formatting of the file."""
    canon = json.dumps([q.model_dump(mode="json") for q in questions], sort_keys=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- checks
def unknown_doc_ids(
    questions: Sequence[GoldenQuestion], known_doc_ids: Collection[str]
) -> dict[str, list[str]]:
    """question id -> doc ids (relevant or nonrelevant) not present in the corpus."""
    known = set(known_doc_ids)
    out: dict[str, list[str]] = {}
    for q in questions:
        missing = sorted(d for d in q.judged_doc_ids if d not in known)
        if missing:
            out[q.id] = missing
    return out


def category_counts(questions: Sequence[GoldenQuestion]) -> dict[str, int]:
    counts = Counter(q.category for q in questions)
    return {c: counts.get(c, 0) for c in CATEGORIES}


def coverage_problems(
    questions: Sequence[GoldenQuestion],
    min_questions: int = MIN_QUESTIONS,
    min_unanswerable: int = MIN_UNANSWERABLE,
) -> list[str]:
    """Human-readable gaps against the Phase 6 commitments (empty list = OK)."""
    problems: list[str] = []
    if len(questions) < min_questions:
        problems.append(f"{len(questions)} questions < {min_questions}")
    n_unans = sum(not q.answerable for q in questions)
    if n_unans < min_unanswerable:
        problems.append(f"{n_unans} unanswerable < {min_unanswerable}")
    counts = category_counts(questions)
    problems += [f"no '{c}' questions" for c in CATEGORIES if counts[c] == 0]
    return problems


def answerable(questions: Sequence[GoldenQuestion]) -> list[GoldenQuestion]:
    return [q for q in questions if q.answerable]


def unanswerable(questions: Sequence[GoldenQuestion]) -> list[GoldenQuestion]:
    return [q for q in questions if not q.answerable]


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m lexsc.evaluation.golden [path]`: validate and print a summary."""
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]) if args else Path("eval/golden_set.jsonl")
    try:
        questions = load_golden(path)
    except GoldenSetError as exc:
        print(f"INVALID {exc}")
        return 1
    print(f"{path}: {len(questions)} questions, fingerprint {golden_fingerprint(questions)}")
    print("by category:", category_counts(questions))
    print(f"answerable {len(answerable(questions))}, unanswerable {len(unanswerable(questions))}")
    for problem in coverage_problems(questions):
        print("COVERAGE", problem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
