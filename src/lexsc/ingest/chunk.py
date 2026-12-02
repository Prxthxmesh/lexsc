"""Paragraph-aware chunking of cleaned Supreme Court judgments (Phase 4).

Input:  a CleanResult from lexsc.ingest.clean (text with lines kept, body_start,
        page_offsets, page_authors).
Output: a ChunkResult holding Chunk records that point back into CleanResult.text by
        character offsets, so every chunk can be cited by paragraph AND page.

Pure module: no file I/O, no logging, no global settings inside the logic. The only
settings reader is ChunkConfig.from_settings(), called by pipeline.py (same pattern as
CleanConfig in clean.py). Token counting is injected (count_tokens) so tests can use a
whitespace counter and the pipeline can use tiktoken.
"""

from __future__ import annotations

import re
import uuid
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby

from lexsc.ingest.clean import CleanResult

# A function that returns the number of tokens in a string.
# Pipeline: lambda s: len(enc.encode(s, disallowed_special=())) with tiktoken.
# Tests:    lambda s: len(s.split())  (exact, additive, no downloads).
CountTokens = Callable[[str], int]

# A paragraph chain may skip numbers (e.g. "4.The" glued in the source, so 4 never
# matches the regex). Next accepted number must be in (last, last + MAX_NUMBER_GAP].
MAX_NUMBER_GAP = 3

# Bump when chunk boundaries change for the same input; the pipeline writes it into
# every record so stale chunk files / index points can be detected.
CHUNKER_VERSION = 1

STRATEGIES = ("paragraph", "fixed")

_WORD = re.compile(r"\S+")


def _pattern(p: str | re.Pattern[str]) -> re.Pattern[str]:
    """Accept a pattern string or an already-compiled pattern (settings may hold either)."""
    return p if isinstance(p, re.Pattern) else re.compile(p)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class ChunkConfig:
    paragraph: re.Pattern[str]  # primary paragraph regex, group(1) = number
    paragraph_fallbacks: tuple[re.Pattern[str], ...] = ()  # tried in order if primary fails
    min_numbered_paras: int = 3  # fewer accepted paragraphs -> unnumbered doc
    target_tokens: int = 400  # budget for header + "\n\n" + chunk text
    overlap_paragraphs: int = 1  # whole paragraphs repeated from the previous chunk
    fixed_size_tokens: int = 400  # baseline chunker budget (also header-inclusive)
    fixed_overlap_tokens: int = 50  # token overlap for window chunking
    strategy: str = "paragraph"  # "paragraph" | "fixed"

    @classmethod
    def from_settings(cls, s=None) -> ChunkConfig:
        """Build from lexsc.config.settings. Check these attribute names against your
        config.py / settings.yaml `chunking:` block and adjust here if they differ."""
        if s is None:
            from lexsc.config import settings as s
        return cls(
            paragraph=_pattern(s.data.paragraph_regex),
            paragraph_fallbacks=tuple(_pattern(p) for p in s.data.paragraph_fallback_regexes),
            min_numbered_paras=s.data.min_numbered_paras,
            target_tokens=s.chunking.target_tokens,
            overlap_paragraphs=s.chunking.overlap_paragraphs,
            fixed_size_tokens=s.chunking.fixed_size_tokens,
            fixed_overlap_tokens=s.chunking.fixed_overlap_tokens,
            strategy=s.chunking.strategy,
        )


# --------------------------------------------------------------------------- records


@dataclass(frozen=True)
class Paragraph:
    """One numbered paragraph of the judgment body, as a span of CleanResult.text.

    Spans are contiguous: start = start of the numbered line (the FIRST paragraph starts
    at body_start, so the lead-in "JUDGMENT" / author line belongs to it); end = start of
    the next accepted paragraph, or len(text) for the last one.
    """

    number: int
    start: int
    end: int
    opinion_index: int  # 0 for the first opinion; +1 at each genuine restart at "1."


@dataclass(frozen=True)
class ParagraphScan:
    paragraphs: tuple[Paragraph, ...]
    pattern_index: int | None  # 0 = primary, 1.. = fallbacks[i-1], None = unnumbered
    n_skipped: int = 0  # regex matches NOT accepted (quotes, strays): a quality signal

    @property
    def n_opinions(self) -> int:
        return len({p.opinion_index for p in self.paragraphs})


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # uuid5(doc_id, strategy, chunk_index) -> stable across re-runs
    doc_id: str
    chunk_index: int  # 0..n-1 in document order
    strategy: str  # "paragraph" | "fixed"
    method: str  # "preamble" | "paragraph" | "window" | "fixed"
    text: str  # == clean.text[char_start:char_end], stripped; NO header
    char_start: int
    char_end: int
    page_start: int  # 1-based
    page_end: int
    para_start: int | None  # None for preamble / window / fixed chunks
    para_end: int | None
    opinion_index: int | None  # None unless method == "paragraph"
    split_part: int | None  # 1.. when one oversized paragraph was hard-split, else None
    n_tokens: int  # count_tokens(embed_text(header, text)) -> what the embedder sees


@dataclass(frozen=True)
class ChunkResult:
    chunks: tuple[Chunk, ...]
    scan: ParagraphScan | None  # None for the fixed strategy


# --------------------------------------------------------------------------- helpers


def embed_text(header: str, text: str) -> str:
    """The exact string that gets embedded. One definition, used for budgets AND Phase 5."""
    return f"{header}\n\n{text}" if header else text


def page_of(offset: int, page_offsets: Sequence[int]) -> int:
    """1-based page containing character `offset`.

    page_offsets[i] is where page i+1 starts. An empty page shares its start with the
    next page; bisect_right then returns the later (non-empty) page, which is what we want.
    """
    return max(1, bisect_right(page_offsets, offset))


def make_chunk_id(doc_id: str, strategy: str, index: int) -> str:
    """Deterministic UUID: same doc + strategy + index -> same ID on every run.
    Qdrant point IDs must be UUIDs or ints, and stable IDs make upserts idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"lexsc:{doc_id}:{strategy}:{index}"))


def effective_authors(page_authors: Sequence[str | None]) -> tuple[str | None, ...]:
    """Author for each page = the first running-header author AT OR AFTER that page.

    Why forward-looking: SCR prints "[NAME, J.]" only on alternate pages, and the page
    where an opinion begins usually has none (2023_4_916_938: Karol J.'s "1." is on p16,
    his name first appears on p18; Murari J.'s "1." is on p2, his name on p4).
    Pages after the last known author map to None (= unknown, never a restart signal).
    """
    out: list[str | None] = [None] * len(page_authors)
    upcoming: str | None = None
    for i in range(len(page_authors) - 1, -1, -1):  # walk backwards, carry the next name
        if page_authors[i] is not None:
            upcoming = page_authors[i]
        out[i] = upcoming
    return tuple(out)


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) so it starts and ends on non-whitespace."""
    segment = text[start:end]
    new_start = start + (len(segment) - len(segment.lstrip()))
    return new_start, new_start + len(text[new_start:end].rstrip())


# ------------------------------------------------------------------ paragraph detection


def _body_lines(text: str, body_start: int) -> Iterator[tuple[int, str]]:
    """Yield (absolute offset, line) for every line of the body."""
    pos = body_start
    for line in text[body_start:].split("\n"):
        yield pos, line
        pos += len(line) + 1  # +1 for the "\n" consumed by split


def _accept_chain(
    candidates: Sequence[tuple[int, int, str | None]],
) -> list[tuple[int, int, int]]:
    """Pick the judgment's own paragraphs out of regex candidates (offset, number, author).

    Returns accepted (offset, number, opinion_index). One left-to-right pass with a tiny
    state machine; the only extra state is `quote_last`, which is set while we are inside
    a quoted numbered run so the run can be skipped as a block (rule R6).
    """
    accepted: list[tuple[int, int, int]] = []
    last: int | None = None  # last accepted number in the current opinion
    opinion = 0
    opinion_author: str | None = None  # effective author of the opinion's first paragraph
    quote_last: int | None = None  # last number seen inside a quoted run

    for offset, number, author in candidates:
        if quote_last is not None:
            if number == quote_last + 1:  # the quote continues: 1, 2, 3, ...
                quote_last = number
                continue
            quote_last = None  # quote ended; judge this candidate normally below

        if last is None:  # R2: the chain may start at any number
            accepted.append((offset, number, opinion))
            last, opinion_author = number, author
        elif last < number <= last + MAX_NUMBER_GAP:  # R3: normal step (small gaps ok)
            accepted.append((offset, number, opinion))
            last = number
        elif number == 1:
            if author is not None and opinion_author is not None and author != opinion_author:
                opinion += 1  # R5: different judge -> separate opinion restarts numbering
                accepted.append((offset, number, opinion))
                last, opinion_author = 1, author
            else:
                quote_last = 1  # R6: same/unknown judge -> a quoted list starts here
        # else R4: stray number (e.g. "2. as stated above") -> stays inside current para
    return accepted


def find_paragraphs(clean: CleanResult, cfg: ChunkConfig) -> ParagraphScan:
    """Detect the judgment's own numbered paragraphs in the BODY (text[body_start:]).

    Patterns: cfg.paragraph, then each fallback in order. The first pattern whose
    accepted chain has >= cfg.min_numbered_paras paragraphs wins. None qualifies ->
    ParagraphScan((), None).

    Chain rules:
      R1  Headnote lines (before body_start) are never candidates.
      R2  The chain may start at any number (some docs start at 2, 5, ...).
      R3  Next accepted number n satisfies last < n <= last + MAX_NUMBER_GAP.
      R4  A stray lower/equal number (not "1") stays inside the current paragraph.
      R5  A "1." whose effective author (effective_authors) differs from the current
          opinion's starts a new opinion: accepted, opinion_index += 1.
      R6  A "1." without a known author change starts a quotation; the quoted run
          (1, 2, 3, ...) is skipped and the outer chain resumes at its own next number.
      R7  First paragraph starts at body_start; each ends where the next one starts;
          the last ends at len(clean.text).
    """
    text = clean.text
    authors = effective_authors(clean.page_authors)
    lines = list(_body_lines(text, clean.body_start))  # R1: body only
    patterns = (cfg.paragraph, *cfg.paragraph_fallbacks)

    for pattern_index, pattern in enumerate(patterns):
        candidates = []
        for offset, line in lines:
            match = pattern.match(line)
            if match:
                page = page_of(offset, clean.page_offsets)
                author = authors[page - 1] if page <= len(authors) else None
                candidates.append((offset, int(match.group(1)), author))

        accepted = _accept_chain(candidates)
        if len(accepted) < cfg.min_numbered_paras:
            continue  # try the next (fallback) pattern

        paragraphs = []
        for i, (offset, number, opinion) in enumerate(accepted):
            start = clean.body_start if i == 0 else offset  # R7: lead-in joins para 1
            end = accepted[i + 1][0] if i + 1 < len(accepted) else len(text)
            paragraphs.append(Paragraph(number, start, end, opinion))
        return ParagraphScan(tuple(paragraphs), pattern_index, len(candidates) - len(accepted))

    return ParagraphScan((), None)


# ----------------------------------------------------------------------- token windows


def split_by_tokens(
    text: str,
    start: int,
    end: int,
    *,
    budget: int,
    count_tokens: CountTokens,
    overlap_tokens: int = 0,
) -> list[tuple[int, int]]:
    """Split text[start:end] into greedy windows at WHITESPACE boundaries.

    Returns absolute (char_start, char_end) spans that start at a word and end at a word
    end, each with count_tokens(span) <= budget (a single word over budget is emitted
    alone). With overlap_tokens > 0 the next window starts at the earliest word whose
    tail up to the previous window's end fits in overlap_tokens.

    Binary search keeps tokenizer calls at ~log2(words) per window instead of one call
    per word: token count only grows as words are added, so "fits" is monotonic.
    """
    words = [(m.start() + start, m.end() + start) for m in _WORD.finditer(text[start:end])]
    n = len(words)

    def tokens(i: int, j: int) -> int:  # tokens in words[i..j] (inclusive), with spacing
        return count_tokens(text[words[i][0]:words[j][1]])

    spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        # Largest j >= i with tokens(i, j) <= budget (j = i even if word i alone is over).
        lo, hi = i, n - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2  # upper middle, so lo = mid always makes progress
            if tokens(i, mid) <= budget:
                lo = mid
            else:
                hi = mid - 1
        j = lo
        spans.append((words[i][0], words[j][1]))
        if j == n - 1:
            break  # reached the end: no trailing overlap-only window

        next_i = j + 1
        if overlap_tokens > 0:
            # Smallest k in (i, j+1] with tokens(k, j) <= overlap_tokens. k > i guarantees
            # progress; k = j + 1 means "no overlap fits".
            lo, hi = i + 1, j + 1
            while lo < hi:
                mid = (lo + hi) // 2
                if tokens(mid, j) <= overlap_tokens:
                    hi = mid
                else:
                    lo = mid + 1
            next_i = lo
        i = next_i
    return spans


# ---------------------------------------------------------------------------- chunkers


class _Builder:
    """Collects chunks for one document and fills in the bookkeeping fields once."""

    def __init__(self, doc_id: str, clean: CleanResult, header: str, strategy: str,
                 count_tokens: CountTokens) -> None:
        self.doc_id, self.clean, self.header = doc_id, clean, header
        self.strategy, self.count_tokens = strategy, count_tokens
        self.chunks: list[Chunk] = []

    def add(self, method: str, start: int, end: int, *, para_start: int | None = None,
            para_end: int | None = None, opinion_index: int | None = None,
            split_part: int | None = None) -> None:
        start, end = _trim(self.clean.text, start, end)
        if start >= end:
            return  # whitespace-only span: nothing to embed
        text = self.clean.text[start:end]
        index = len(self.chunks)
        offsets = self.clean.page_offsets
        self.chunks.append(Chunk(
            chunk_id=make_chunk_id(self.doc_id, self.strategy, index),
            doc_id=self.doc_id,
            chunk_index=index,
            strategy=self.strategy,
            method=method,
            text=text,
            char_start=start,
            char_end=end,
            page_start=page_of(start, offsets),
            page_end=page_of(end - 1, offsets),  # last character, not one past it
            para_start=para_start,
            para_end=para_end,
            opinion_index=opinion_index,
            split_part=split_part,
            n_tokens=self.count_tokens(embed_text(self.header, text)),
        ))


def _body_budget(header: str, target: int, count_tokens: CountTokens) -> int:
    """Tokens left for chunk text after the header and its "\n\n" separator."""
    budget = target - count_tokens(embed_text(header, ""))
    if budget < 1:
        raise ValueError(f"header uses the whole budget of {target} tokens: {header!r}")
    return budget


def chunk_paragraphs(
    doc_id: str,
    clean: CleanResult,
    *,
    header: str,
    cfg: ChunkConfig,
    count_tokens: CountTokens,
) -> ChunkResult:
    """Main chunker (strategy "paragraph"): preamble windows, then paragraph packs
    (or body windows for unnumbered docs). See tests/test_chunk.py for exact behaviour."""
    text = clean.text
    budget = _body_budget(header, cfg.target_tokens, count_tokens)
    out = _Builder(doc_id, clean, header, "paragraph", count_tokens)

    def windows(start: int, end: int, overlap: int) -> list[tuple[int, int]]:
        return split_by_tokens(text, start, end, budget=budget, count_tokens=count_tokens,
                               overlap_tokens=overlap)

    def fits(start: int, end: int) -> bool:  # count the TRIMMED text, as Chunk stores it
        return count_tokens(text[start:end].strip()) <= budget

    # 1. Headnote -> labelled preamble chunks (useful context, but not citable paras).
    for s, e in windows(0, clean.body_start, cfg.fixed_overlap_tokens):
        out.add("preamble", s, e)

    scan = find_paragraphs(clean, cfg)

    # 2a. Unnumbered judgment (short orders): plain token windows over the body.
    if scan.pattern_index is None:
        for s, e in windows(clean.body_start, len(text), cfg.fixed_overlap_tokens):
            out.add("window", s, e)
        return ChunkResult(tuple(out.chunks), scan)

    # 2b. Numbered judgment: greedy packing of whole paragraphs, one opinion at a time,
    #     so a chunk never mixes two judges' paragraph numbering.
    for opinion, group_iter in groupby(scan.paragraphs, key=lambda p: p.opinion_index):
        group = list(group_iter)
        previous: list[Paragraph] = []  # paragraphs of the previous chunk (overlap source)
        i = 0
        while i < len(group):
            para = group[i]

            if not fits(para.start, para.end):  # oversized: hard-split, no overlap
                spans = split_by_tokens(text, para.start, para.end, budget=budget,
                                        count_tokens=count_tokens)
                for part, (s, e) in enumerate(spans, start=1):
                    out.add("paragraph", s, e, para_start=para.number, para_end=para.number,
                            opinion_index=opinion, split_part=part)
                previous = []
                i += 1
                continue

            # Overlap: last N paragraphs of the previous chunk, dropped from the front
            # until overlap + the first NEW paragraph fits.
            n_overlap = cfg.overlap_paragraphs
            overlap = previous[-n_overlap:] if n_overlap > 0 else []
            while overlap and not fits(overlap[0].start, para.end):
                overlap = overlap[1:]

            members = [*overlap, para]
            j = i + 1
            while j < len(group) and fits(members[0].start, group[j].end):
                members.append(group[j])
                j += 1

            out.add("paragraph", members[0].start, members[-1].end,
                    para_start=members[0].number, para_end=members[-1].number,
                    opinion_index=opinion)
            previous = members
            i = j  # always > i: every chunk has at least one new paragraph

    return ChunkResult(tuple(out.chunks), scan)


def chunk_fixed(
    doc_id: str,
    clean: CleanResult,
    *,
    header: str,
    cfg: ChunkConfig,
    count_tokens: CountTokens,
) -> ChunkResult:
    """Ablation baseline (strategy "fixed"): the WHOLE text (headnote + body) in token
    windows of cfg.fixed_size_tokens (header-inclusive) with cfg.fixed_overlap_tokens
    overlap. Deliberately naive: it exists so the ablation can measure what paragraphs add.
    """
    budget = _body_budget(header, cfg.fixed_size_tokens, count_tokens)
    out = _Builder(doc_id, clean, header, "fixed", count_tokens)
    for s, e in split_by_tokens(clean.text, 0, len(clean.text), budget=budget,
                                count_tokens=count_tokens,
                                overlap_tokens=cfg.fixed_overlap_tokens):
        out.add("fixed", s, e)
    return ChunkResult(tuple(out.chunks), None)


# --------------------------------------------------------------------------- dispatch


def chunk_document(
    doc_id: str,
    clean: CleanResult,
    *,
    header: str,
    cfg: ChunkConfig,
    count_tokens: CountTokens,
) -> ChunkResult:
    """Entry point used by pipeline.py: picks the chunker from cfg.strategy."""
    if cfg.strategy == "paragraph":
        return chunk_paragraphs(
            doc_id, clean, header=header, cfg=cfg, count_tokens=count_tokens
        )
    if cfg.strategy == "fixed":
        return chunk_fixed(doc_id, clean, header=header, cfg=cfg, count_tokens=count_tokens)
    raise ValueError(f"unknown chunking strategy {cfg.strategy!r}; expected {STRATEGIES}")
