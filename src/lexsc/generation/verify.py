"""Deterministic citation checks on a generated answer (Phase 7). Pure module, no LLM.

    answer text with [S#] markers + the Sources the model was given -> VerificationReport

What code can check without a model, and therefore always checks:
- INVALID citations: a marker whose label was not among the sources ("[S9]" with six sources).
- UNCITED claims: claim sentences with no marker. Sentences that only say what the sources do
  NOT cover are exempt (the prompt asks for them) and reported separately; so are questions
  ("Is corroboration required?"), which assert nothing.
- QUOTES: a phrase in quotation marks (3+ words) must occur in a source it cites, verbatim up to
  case, whitespace and punctuation (part by part if elided with "..."). A cheap, exact
  faithfulness check where the model claims to be using the Court's own words.
- The MAPPING label -> judgment -> paragraph for every valid citation, so the judge (and the
  user) see exactly which paragraph each sentence rests on.

What it cannot check: whether a cited passage actually SUPPORTS the sentence (valid is not
the same as supported). That needs the LLM judge (evaluation/judge.py), which consumes the
(sentence, cited sources) pairs produced here.

Sentence splitting is legal-aware: "v.", "s.", "Ors.", "No.", "paras.", initials ("M. R. Shah",
also inside markdown emphasis: "*B. R. Patil*") and dotted abbreviations ("S.C.R.", "Cr.P.C.")
do not end a sentence; markers placed after the full stop ("... held so. [S1]") are moved back
to the sentence they belong to. A citation block after the LAST sentence of a paragraph
("... reasoning. [S1][S5][S6]") therefore cites that last sentence only: by design, since a
reader cannot tell which earlier sentence each label was meant for.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from lexsc.generation.prompts import Source

# "[S1]", "[S1][S3]", "[S1, S3]", "[S1; S2]", "[s2]" (case-insensitive label)
_MARKER = re.compile(r"\[\s*([Ss]\d+(?:\s*[,;]\s*[Ss]\d+)*)\s*\]")
_LABEL = re.compile(r"[Ss](\d+)")
_LEADING_MARKERS = re.compile(r"^(?:\s*\[\s*[Ss]\d+(?:\s*[,;]\s*[Ss]\d+)*\s*\])+")

# Words that end in "." without ending a sentence (lower-case, without the dot).
ABBREVIATIONS = frozenset({
    "v", "vs", "s", "ss", "sec", "secs", "art", "arts", "no", "nos", "ors", "anr", "mr",
    "mrs", "ms", "dr", "ltd", "co", "pvt", "j", "jj", "cji", "viz", "cf", "para", "paras",
    "p", "pp", "cl", "r", "rr", "o", "ch", "vol", "hon'ble", "govt", "dept", "st", "sh",
    "smt", "ld", "id", "ibid", "supra", "u/s",
})
# Closers after the stop: quotes, brackets and markdown emphasis ("is **fatal.** Next").
_BOUNDARY = re.compile(r"[.?!][\"”’')\]*_]*(?=\s+|$)")
_EMPHASIS = "*_"
_BLOCK_SPLIT = re.compile(r"\n\s*\n|\n(?=\s*(?:[-*•]|\d{1,2}[.)])\s)")
_QUOTE = re.compile(r"[“\"]([^”\"]{3,}?)[”\"]")
_ELLIPSIS = re.compile(r"\s*(?:\.\s?\.\s?\.|…)\s*")
_MIN_QUOTE_WORDS = 3
_MIN_CLAIM_WORDS = 3
# A sentence about the LIMITS of the sources ("The sources do not address costs.").
_META = re.compile(
    r"(?i)\b(?:sources?|excerpts?|passages?|provided (?:judgments?|material))\b[^.]*?"
    r"\b(?:do(?:es)?\s+not|don['’]t|doesn['’]t|not|no|neither|nor)\b"
)


# --------------------------------------------------------------------------- records


@dataclass(frozen=True)
class Citation:
    label: str  # normalised "S3"
    sentence_index: int
    valid: bool
    doc_id: str | None  # None when invalid
    location: str | None  # "para 16"


@dataclass(frozen=True)
class Sentence:
    index: int
    text: str  # with its markers
    labels: tuple[str, ...]  # normalised, in order, duplicates removed
    is_claim: bool  # needs a citation
    is_meta: bool  # about what the sources do not cover

    @property
    def cited(self) -> bool:
        return bool(self.labels)


@dataclass(frozen=True)
class QuoteCheck:
    sentence_index: int
    quote: str
    found_in: tuple[str, ...]  # labels whose text contains it ("" if none)
    searched: tuple[str, ...]  # the sentence's valid labels, or all labels if uncited

    @property
    def ok(self) -> bool:
        return bool(self.found_in)


@dataclass
class VerificationReport:
    sentences: list[Sentence]
    citations: list[Citation]
    quotes: list[QuoteCheck]
    source_labels: tuple[str, ...]
    notes: list[str] = field(default_factory=list)

    # -- counts
    @property
    def claims(self) -> list[Sentence]:
        return [s for s in self.sentences if s.is_claim]

    @property
    def uncited_claims(self) -> list[Sentence]:
        return [s for s in self.claims if not s.cited]

    @property
    def invalid(self) -> list[Citation]:
        return [c for c in self.citations if not c.valid]

    # -- rates (None when undefined, never a misleading 0)
    @property
    def invalid_citation_rate(self) -> float | None:
        return len(self.invalid) / len(self.citations) if self.citations else None

    @property
    def uncited_claim_ratio(self) -> float | None:
        return len(self.uncited_claims) / len(self.claims) if self.claims else None

    @property
    def quote_mismatches(self) -> list[QuoteCheck]:
        return [q for q in self.quotes if not q.ok]

    @property
    def labels_used(self) -> list[str]:
        seen = dict.fromkeys(c.label for c in self.citations if c.valid)
        return list(seen)

    @property
    def passed(self) -> bool:
        """Strict deterministic pass: no invalid label, no uncited claim, no bad quote."""
        return not (self.invalid or self.uncited_claims or self.quote_mismatches)

    def summary(self) -> dict[str, object]:
        return {
            "sentences": len(self.sentences),
            "claims": len(self.claims),
            "uncited_claims": len(self.uncited_claims),
            "uncited_claim_ratio": self.uncited_claim_ratio,
            "citations": len(self.citations),
            "invalid_citations": len(self.invalid),
            "invalid_citation_rate": self.invalid_citation_rate,
            "quotes": len(self.quotes),
            "quote_mismatches": len(self.quote_mismatches),
            "labels_used": self.labels_used,
            "passed": self.passed,
        }


# -------------------------------------------------------------------------- splitting


def _ends_sentence(text: str, end: int) -> bool:
    """Is the punctuation run ending at `end` a real sentence boundary?"""
    before = text[:end].rstrip("\"”’')]" + _EMPHASIS)
    if not before or before[-1] in "?!":
        return True
    words = before[:-1].split()
    if not words:
        return False
    # Markdown emphasis must not hide the word: "*B. R. Patil*" has the initial "B".
    word = words[-1].lstrip("(\"“‘'[" + _EMPHASIS).rstrip(_EMPHASIS).lower()
    if word in ABBREVIATIONS or "." in word:  # "v", "no"; "s.c.r", "cr.p.c", "i.e"
        return False
    if len(word) == 1 and word.isalpha():  # initial: "M. R. Shah"
        return False
    if len(words) == 1 and word.isdigit():  # list item number: "1. Third point"
        return False
    nxt = text[end:].lstrip().lstrip(_EMPHASIS)
    return not nxt or not nxt[0].islower()  # "... u/s. 3 of the Act" continues


def split_sentences(text: str) -> list[str]:
    """Sentences of an answer, markers kept with the sentence they follow."""
    out: list[str] = []
    for block in _BLOCK_SPLIT.split(text.strip()):
        block = " ".join(block.split())
        start = 0
        for m in _BOUNDARY.finditer(block):
            if _ends_sentence(block, m.end()):
                out.append(block[start:m.end()].strip())
                start = m.end()
        if block[start:].strip():
            out.append(block[start:].strip())
    merged: list[str] = []
    for sentence in out:  # "... held so. [S1] Next" -> markers belong to the previous one
        lead = _LEADING_MARKERS.match(sentence)
        if lead and merged:
            merged[-1] = f"{merged[-1]} {lead.group(0).strip()}"
            sentence = sentence[lead.end():].strip()
        if sentence:
            merged.append(sentence)
    return merged


def labels_in(sentence: str) -> tuple[str, ...]:
    found = []
    for group in _MARKER.findall(sentence):
        found += [f"S{int(n)}" for n in _LABEL.findall(group)]
    return tuple(dict.fromkeys(found))


def _plain(text: str) -> str:
    """Comparison form: unicode-normalised, lower case, letters/digits/spaces only."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


# ---------------------------------------------------------------------------- verify


def verify_answer(answer: str, sources: Sequence[Source]) -> VerificationReport:
    by_label = {s.label: s for s in sources}
    sentences: list[Sentence] = []
    citations: list[Citation] = []
    quotes: list[QuoteCheck] = []
    plain_text = {s.label: _plain(s.text) for s in sources}
    notes: list[str] = []

    for i, text in enumerate(split_sentences(answer)):
        labels = labels_in(text)
        words = _MARKER.sub("", text).split()
        is_meta = bool(_META.search(text))
        is_question = " ".join(words).rstrip("\"”’')]" + _EMPHASIS).endswith("?")
        is_claim = (len(words) >= _MIN_CLAIM_WORDS and not is_question
                    and not (is_meta and not labels))
        sentences.append(Sentence(i, text, labels, is_claim, is_meta))
        for label in labels:
            src = by_label.get(label)
            citations.append(Citation(label, i, src is not None,
                                      src.doc_id if src else None,
                                      src.location if src else None))
        valid = tuple(lb for lb in labels if lb in by_label)
        searched = valid or tuple(by_label)
        for quote in _QUOTE.findall(_MARKER.sub("", text)):
            if len(quote.split()) < _MIN_QUOTE_WORDS:
                continue
            # An elided quote ("held ... that it can") must match part by part.
            parts = [_plain(x) for x in _ELLIPSIS.split(quote) if _plain(x)]
            found = tuple(lb for lb in searched
                          if parts and all(part in plain_text[lb] for part in parts))
            quotes.append(QuoteCheck(i, quote, found, searched))
    if not sentences:
        notes.append("empty answer")
    return VerificationReport(sentences, citations, quotes, tuple(by_label), notes)
