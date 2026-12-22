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
from dataclasses import dataclass, replace
from itertools import groupby

from lexsc.ingest.clean import CleanResult

# A function that returns the number of tokens in a string.
# Pipeline: lambda s: len(enc.encode(s, disallowed_special=())) with tiktoken.
# Tests:    lambda s: len(s.split())  (exact, additive, no downloads).
CountTokens = Callable[[str], int]

# Paragraph chain scoring (see _best_chain). Integers keep tie-breaking exact.
PARA_GAIN = 3  # an accepted paragraph number (v3: was 2; a quote must be >3x
#   longer than the real run it shadows to win, 2023_12_1034_1051)
QUOTED_GAIN = 1  # a candidate inside a quoted run that restarted at "1."
GAP_COST = 1  # per skipped number ("4.The" glued in the source never matches)
MAX_NUMBER_JUMP = 50  # larger jumps are never paragraph steps ("36." -> "112.")

# Quoted-run detection (R6, D6.1). The "trusted" number is the last paragraph number
# that continued the judgment's own sequence; it may only step forward by 1 or 2 (one
# glued "4.The" never matches). A candidate at or below it, or jumping further ahead,
# starts a quoted run; numbers continuing that run stay quoted (2022_10_827_902: an FIR
# quoted inside para 6 numbered 2..24 came BEFORE the real paras 7..24 and won the tie).
MAX_TRUSTED_STEP = 2

# “...” quotations: a numbered line inside one is quoted text. A span longer than this
# is treated as an unbalanced quote (a ” lost in the PDF) and ignored.
MAX_QUOTE_CHARS = 50_000
QUOTE_MARK = re.compile("[“”]")

# Trailing opinion (R5b, D6.1). A second opinion / order whose "1." is glued, unnumbered
# or has no recognisable author line (2022_12_391_481, 2022_2_925_960, 2023_6_590_600)
# continues AFTER the main chain ended, as its own run starting at 1 or 2. Quoted lists
# inside the last paragraph (final directions, bail factors) are shorter and are
# followed by more unnumbered text, hence the length and coverage tests.
MIN_TRAILING_PARAS = 10  # without an author line; with one, cfg.min_numbered_paras
MAX_TRAILING_START = 2
TRAILING_COVERAGE = 0.5  # (first -> last paragraph line) / (first line -> end of text)

# An annexure after the last paragraph is not part of it (R8; 2022_6_1_381: 306 chunks
# of SIT charts labelled "para 92"). Upper-case heading only: "Annexure P-3" is a cite.
ANNEXURE_LINE = re.compile(r"^ANNEXURE\b")

# A line naming the opinion's author right before its "1.": "SANJAY KAROL, J." /
# "DR. DHANANJAYA Y CHANDRACHUD, CJI". Signature lines ("....J.", "(M. R. SHAH)") and
# quotes ("per Krishna Iyer, J.:") don't match.
AUTHOR_LINE = re.compile(r"^[A-Z][A-Z .'’-]{2,60},\s*(?:J|CJI)\.?$")
OPINION_LOOKBACK_LINES = 6

# Table-of-contents entry ("8. Consequential Directions..........50"): never a paragraph.
# Long leaders only: a real paragraph's first line may hold a short elision ("....").
TOC_LINE = re.compile(r"(?:\.\s?){8,}|…{3,}")

# Inline footnotes left by clean.py (D3.11) look like space-numbered paragraphs
# ("2 For short, 'GPMC Act'", "3 (2018) 11 SCC 1") and number 1, 2, 3... through the
# whole judgment. Applied to FALLBACK patterns only (the primary "N." never matches them).
FOOTNOTE_TEXT = re.compile(
    r"(?i)\bfor short\b|\bhereinafter\b|\(supra\)"
    r"|^\s*(?:see|vide|cf\.|air|exhibit)\b|^\s*[(\[](?:18|19|20)\d\d[)\]]"
)

# A fallback pattern replaces a qualifying primary only if the primary found at most
# this fraction of the fallback's paragraph count (2022_5_657_677: 4 vs 22 -> paren).
PRIMARY_MIN_SHARE = 0.5

# In a multi-opinion doc, an "opinion" whose non-empty lines are at least this fraction
# dot-leader TOC lines is an INDEX, not an opinion.
TOC_LINE_FRACTION = 0.3

# Sub-paragraph line ("2.1 That ...", "35.2. The ...") = preferred split point inside an
# oversized paragraph. Sentence-ish break = a word ending in . ; : that is not one of
# these abbreviations or an initial ("M.", "S.").
SUB_PARA = re.compile(r"^\d{1,3}\.\d{1,2}\.?\s")
_ABBREVIATIONS = {"v.", "vs.", "no.", "nos.", "rs.", "mr.", "mrs.", "ms.", "dr.", "ltd.",
                  "co.", "art.", "arts.", "sec.", "s.", "ss.", "viz.", "i.e.", "e.g.",
                  "cl.", "para.", "paras.", "anr.", "ors.", "hon'ble.", "smt.", "sh.", "u/s."}

# Bump when chunk boundaries change for the same input; the pipeline writes it into
# every record so stale chunk files / index points can be detected.
CHUNKER_VERSION = 3  # v3: D6.1 quoted runs, trailing opinions, annexures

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
    at body_start, so the lead-in "JUDGMENT" / author line belongs to it; the first
    paragraph of a later opinion starts at its "NAME, J." line if there is one); end =
    start of the next accepted paragraph, or the annexure / len(text) for the last one.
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
    lead_in_end: int = 0  # offset of paragraph 1's own numbered line (lead-in = before it)
    tail_start: int | None = None  # annexure after the last paragraph (R8), else None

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

QuoteSpans = tuple[tuple[int, ...], tuple[int, ...]]  # (opens, closes), parallel + sorted


def _quote_spans(text: str, start: int) -> QuoteSpans:
    """“...” quotations in text[start:] as parallel sorted (opens, closes).

    A new “ while one is open discards the unclosed one, and a span longer than
    MAX_QUOTE_CHARS is dropped: a ” lost in the PDF must not swallow the rest of the
    judgment. Nested “ inside “ keeps only the inner span. Both failure modes just leave
    text unmarked, which is safe: a quote flag only LOWERS a candidate's score.
    """
    opens: list[int] = []
    closes: list[int] = []
    open_at: int | None = None
    for m in QUOTE_MARK.finditer(text, start):
        if m.group() == "“":
            open_at = m.start()
        elif open_at is not None:
            if m.start() - open_at <= MAX_QUOTE_CHARS:
                opens.append(open_at)
                closes.append(m.start())
            open_at = None
    return tuple(opens), tuple(closes)


def _in_quote(offset: int, spans: QuoteSpans) -> bool:
    opens, closes = spans
    i = bisect_right(opens, offset) - 1
    return i >= 0 and offset < closes[i]



@dataclass(frozen=True)
class _Candidate:
    """A body line matching the paragraph regex (not yet known to be a paragraph)."""

    offset: int  # absolute offset of the line in clean.text
    number: int
    author: str | None  # effective running-header author of its page
    after_author_line: bool  # a "NAME, J." line sits just above it (opinion-start signal)
    in_quote: bool = False  # its line starts inside a “...” quotation


def _body_lines(text: str, body_start: int) -> Iterator[tuple[int, str]]:
    """Yield (absolute offset, line) for every line of the body."""
    pos = body_start
    for line in text[body_start:].split("\n"):
        yield pos, line
        pos += len(line) + 1  # +1 for the "\n" consumed by split


def _candidates(clean: CleanResult, pattern: re.Pattern[str],
                lines: Sequence[tuple[int, str]], authors: Sequence[str | None],
                spans: QuoteSpans, *, is_fallback: bool) -> list[_Candidate]:
    out: list[_Candidate] = []
    prev_line = -1  # line index of the previous candidate
    for idx, (offset, line) in enumerate(lines):
        match = pattern.match(line)
        if not match or TOC_LINE.search(line):
            continue
        if is_fallback and FOOTNOTE_TEXT.search(line[match.end(1):]):
            continue
        page = page_of(offset, clean.page_offsets)
        # Look back at most OPINION_LOOKBACK_LINES, never past the previous candidate.
        window = lines[max(prev_line + 1, idx - OPINION_LOOKBACK_LINES):idx]
        out.append(_Candidate(
            offset=offset,
            number=int(match.group(1)),
            author=authors[page - 1] if page <= len(authors) else None,
            after_author_line=any(AUTHOR_LINE.match(text) for _, text in window),
            in_quote=_in_quote(offset, spans),
        ))
        prev_line = idx
    return out


def _split_opinions(cands: Sequence[_Candidate]) -> list[list[_Candidate]]:
    """Cut the candidate list where a new opinion starts.

    A "1." starts a new opinion (R5) if a "NAME, J." / "NAME, CJI" line sits just above
    it, or if its effective page author differs from the current opinion's. The text
    signal catches opinions that start mid-page under the previous judge's running
    header (2023_4_680_738); the page signal catches layouts without an author line.
    """
    segments: list[list[_Candidate]] = []
    author: str | None = None
    for c in cands:
        starts_opinion = c.number == 1 and (
            c.after_author_line
            or (c.author is not None and author is not None and c.author != author)
        )
        if not segments or (starts_opinion and segments[-1]):
            segments.append([])
            author = c.author
        if author is None:  # first known author of this opinion
            author = c.author
        segments[-1].append(c)
    return segments


def _quoted_flags(segment: Sequence[_Candidate]) -> list[bool]:
    """R6: which candidates look quoted. Flags are not prohibitions: _best_chain only
    scores them lower (QUOTED_GAIN), so a wrong flag can cost a tie, never a paragraph
    that has no competitor.

    - A line inside a “...” quotation is quoted.
    - Otherwise walk the numbers keeping `trusted`, the last number that continued the
      judgment's own sequence (steps of 1..MAX_TRUSTED_STEP). Any other number opens a
      run of consecutive numbers (2, 3, 4, ...); run members never move `trusted`.
    - A run that JUMPS AHEAD of `trusted` ("57." after para 7) is quoted.
    - A run that RESTARTS at or below `trusted` is quoted only with evidence: it starts
      at "1." (a quoted list) or climbs past `trusted` (2022_10_827_902: FIR items 2..24
      after para 6). A restart that stays at or below `trusted` is ambiguous and left
      to the chain (2023_4_289_323: stray "4." and "6." walked `trusted` to 6, and the
      REAL 3..6 that followed must not be penalised).
    """
    flags = [False] * len(segment)
    runs: list[tuple[list[int], int | None]] = []  # (members, trusted if a restart)
    trusted: int | None = None
    current: list[int] | None = None
    for i, c in enumerate(segment):
        if c.in_quote:
            flags[i], current = True, None  # a “...” block ends any unquoted run
            continue
        if current is not None and c.number == segment[current[-1]].number + 1:
            current.append(i)
            continue
        current = None
        if trusted is None or trusted < c.number <= trusted + MAX_TRUSTED_STEP:
            trusted = c.number
        else:
            current = [i]
            runs.append((current, trusted if c.number <= trusted else None))
    for members, opened_at in runs:
        numbers = [segment[k].number for k in members]
        ambiguous = opened_at is not None and numbers[0] != 1 and max(numbers) <= opened_at
        if not ambiguous:
            for k in members:
                flags[k] = True
    return flags


def _best_chain(segment: Sequence[_Candidate]) -> list[int]:
    """Indices of the highest-scoring increasing chain (dynamic programming).

    score = PARA_GAIN per accepted candidate (QUOTED_GAIN inside a quoted run)
            - GAP_COST per skipped number;  steps may jump at most MAX_NUMBER_JUMP.
    Ties: the EARLIEST next candidate wins (a quoted copy usually comes later, inside
    the paragraph it is quoted in), and the earliest best start wins.

    best[i] = best score of a chain STARTING at i, computed right to left, so each
    decision sees the whole future: one wrong early choice can't strand the rest.
    """
    quoted = _quoted_flags(segment)
    positions: dict[int, list[int]] = {}
    for i, c in enumerate(segment):
        positions.setdefault(c.number, []).append(i)  # ascending indices

    best = [0] * len(segment)
    nxt: list[int | None] = [None] * len(segment)
    for i in range(len(segment) - 1, -1, -1):
        number = segment[i].number
        tail, tail_k = 0, None
        for jump in range(1, MAX_NUMBER_JUMP + 1):
            later = positions.get(number + jump, ())
            for k in later[bisect_right(later, i):]:  # only candidates after i
                score = best[k] - (jump - 1) * GAP_COST
                if score > tail or (score == tail and tail_k is not None and k < tail_k):
                    tail, tail_k = score, k
        best[i] = (QUOTED_GAIN if quoted[i] else PARA_GAIN) + tail
        nxt[i] = tail_k

    chain: list[int] = []
    i: int | None = max(range(len(segment)), key=lambda x: (best[x], -x), default=None)
    while i is not None:
        chain.append(i)
        i = nxt[i]
    return chain


Accepted = list[tuple[int, int, int]]  # (offset, number, opinion_index)


def _scan_pattern(clean: CleanResult, pattern: re.Pattern[str],
                  lines: Sequence[tuple[int, str]], authors: Sequence[str | None],
                  cfg: ChunkConfig, spans: QuoteSpans, tail_marks: Sequence[int],
                  *, is_fallback: bool) -> tuple[Accepted, int]:
    """Best paragraph chain for ONE pattern -> (accepted, n_skipped candidates)."""
    cands = _candidates(clean, pattern, lines, authors, spans, is_fallback=is_fallback)
    segments = _merge_false_opinions(_split_opinions(cands))
    segments = _split_trailing_opinions(segments, len(clean.text), tail_marks,
                                        cfg.min_numbered_paras)
    chains = [[segment[i] for i in _best_chain(segment)] for segment in segments]
    chains = _drop_noise_opinions(chains, segments, clean.text, cfg.min_numbered_paras)
    accepted: Accepted = [(c.offset, c.number, opinion)
                          for opinion, chain in enumerate(chains) for c in chain]
    return accepted, len(cands) - len(accepted)


def _merge_false_opinions(segments: list[list[_Candidate]]) -> list[list[_Candidate]]:
    """An opinion must start at its own "1.". If the best chain of segment k does NOT
    begin with the "1." that opened it, that "1." was a quote: merge segment k back into
    k-1 (2022_15_104_136 "op1 1-13 | op2 14-20" is one opinion numbered 1-20)."""
    k = 1
    while k < len(segments):
        chain = _best_chain(segments[k])
        if chain and chain[0] == 0:
            k += 1
        else:
            segments[k - 1] = segments[k - 1] + segments[k]
            del segments[k]  # re-check the merged segment's successor at the same k
    return segments


def _trailing_cut(segment: Sequence[_Candidate], end: int, tail_marks: Sequence[int],
                  min_paras: int) -> int | None:
    """Index in `segment` where a trailing opinion starts (R5b), or None.

    Looks only at candidates AFTER the segment's best chain and before `end` (next
    segment, or an annexure after the chain). Their own best chain must start at 1 or
    2, have MIN_TRAILING_PARAS paragraphs (min_paras right after a "NAME, J." line) and
    run through at least TRAILING_COVERAGE of the remaining text.
    """
    chain = _best_chain(segment)
    if not chain:
        return None
    last = chain[-1]
    after = segment[last].offset
    end = min([end, *(m for m in tail_marks if m > after)])
    rest = [c for c in segment[last + 1:] if c.offset < end]  # a prefix of the tail
    sub = _best_chain(rest)
    if not sub:
        return None
    first, final = rest[sub[0]], rest[sub[-1]]
    needed = min_paras if first.after_author_line else MIN_TRAILING_PARAS
    if first.number > MAX_TRAILING_START or len(sub) < needed:
        return None
    if final.offset - first.offset < TRAILING_COVERAGE * (end - first.offset):
        return None
    return last + 1 + sub[0]


def _split_trailing_opinions(segments: list[list[_Candidate]], text_end: int,
                             tail_marks: Sequence[int],
                             min_paras: int) -> list[list[_Candidate]]:
    """Cut every trailing opinion off its segment (repeatedly: a third opinion can
    trail the second). Runs AFTER _merge_false_opinions: the new segment starts at its
    own chain's first candidate, so it would survive that check anyway."""
    out: list[list[_Candidate]] = []
    pending = list(segments)
    while pending:
        segment = pending.pop(0)
        end = pending[0][0].offset if pending and pending[0] else text_end
        cut = _trailing_cut(segment, end, tail_marks, min_paras)
        if cut is None:
            out.append(segment)
        else:
            out.append(segment[:cut])
            pending.insert(0, segment[cut:])
    return out


def _drop_noise_opinions(chains: list[list[_Candidate]], segments: list[list[_Candidate]],
                         text: str, min_paras: int) -> list[list[_Candidate]]:
    """Remove opinions that are lead-in noise or a table of contents (multi-opinion only).

    - First opinion with < min_paras paragraphs, followed by an opinion that starts at a
      "NAME, J." line: a stray number in the counsel block (2022_2_990_1000) or quoted
      lines of an unnumbered opinion (2022_15_265_286).
    - Any opinion whose span is mostly dot-leader lines (>= TOC_LINE_FRACTION): an
      INDEX whose entries wrap, "2. Background of the" / "........ 8" (2023_7_26_84).
      (Paragraph LENGTH is not a usable signal: 2023_1_1_230 has a 306-paragraph
      opinion averaging 859 chars next to one averaging 6,614.)
    Dropped lines become lead-in / tail text; they are never cited as paragraphs.
    """
    if len(chains) < 2:
        return chains
    ends = [seg[0].offset for seg in segments[1:]] + [len(text)]
    keep = []
    for k, chain in enumerate(chains):
        if not chain:
            continue
        lead_noise = (k == 0 and len(chain) < min_paras and segments[1][0].after_author_line)
        lines = [ln for ln in text[chain[0].offset:ends[k]].split("\n") if ln.strip()]
        toc_lines = sum(bool(TOC_LINE.search(ln)) for ln in lines)
        toc_like = toc_lines >= TOC_LINE_FRACTION * max(len(lines), 1)
        if not (lead_noise or toc_like):
            keep.append(chain)
    return keep or [max(chains, key=len)]


def _choose_pattern(results: Sequence[tuple[Accepted, int]], min_paras: int) -> int | None:
    """Index of the winning pattern (0 = primary), or None if none qualifies.

    The primary wins whenever it qualifies, unless a fallback finds more than
    1 / PRIMARY_MIN_SHARE times as many paragraphs (a sparse primary chain of quoted
    lines vs real "(1)", "(2)" paragraphs). Among fallbacks, the most paragraphs wins.
    """
    counts = [len(accepted) for accepted, _ in results]
    fallbacks = [i for i in range(1, len(counts)) if counts[i] >= min_paras]
    best_fallback = max(fallbacks, key=lambda i: (counts[i], -i), default=None)
    if counts[0] >= min_paras and (
        best_fallback is None or counts[0] > PRIMARY_MIN_SHARE * counts[best_fallback]
    ):
        return 0
    return best_fallback


def find_paragraphs(clean: CleanResult, cfg: ChunkConfig) -> ParagraphScan:
    """Detect the judgment's own numbered paragraphs in the BODY (text[body_start:]).

    Patterns: cfg.paragraph and every fallback are all tried (_choose_pattern): the
    primary wins if it qualifies and isn't dwarfed by a fallback; otherwise the
    fallback with the most paragraphs. None qualifies -> ParagraphScan((), None).
    TOC entries are never candidates; footnote-like lines never count for fallbacks.

    Rules:
      R1  Headnote lines (before body_start) are never candidates.
      R2  A chain may start at any number (some docs start at 2, 5, ...).
      R3  Numbers increase; skipped numbers cost score (glued "19.The" never matches),
          jumps > MAX_NUMBER_JUMP are impossible (a stray "112." can't join).
      R4  Strays / quoted copies lose to the real sequence (global best chain).
      R5  A "1." after a "NAME, J." line, or under a new page author, starts a new
          opinion; chunks never cross opinions.
      R5b After the main chain ends, a long run starting at 1 or 2 is a further
          opinion or order even without an author line (_trailing_cut).
      R6  Quoted candidates (inside “...”, or a run that restarts at/below the trusted
          number or jumps ahead of it) are scored lower, normally skipped.
      R7  First paragraph starts at body_start; each ends where the next one starts;
          the last ends at len(clean.text).
      R8  An ANNEXURE heading after the last paragraph ends it (tail_start).
      R9  A later opinion's first paragraph starts at its "NAME, J." line, if any.
    """
    text = clean.text
    authors = effective_authors(clean.page_authors)
    lines = list(_body_lines(text, clean.body_start))  # R1: body only
    patterns = (cfg.paragraph, *cfg.paragraph_fallbacks)
    spans = _quote_spans(text, clean.body_start)
    tail_marks = tuple(offset for offset, line in lines if ANNEXURE_LINE.match(line))

    results = [_scan_pattern(clean, pattern, lines, authors, cfg, spans, tail_marks,
                             is_fallback=i > 0)
               for i, pattern in enumerate(patterns)]
    best = _choose_pattern(results, cfg.min_numbered_paras)
    if best is None:
        return ParagraphScan((), None)
    accepted, n_skipped = results[best]
    starts = _paragraph_starts(accepted, lines, clean.body_start)
    tail = next((m for m in tail_marks if m > accepted[-1][0]), None)  # R8
    ends = [*starts[1:], len(text) if tail is None else tail]
    paragraphs = tuple(
        Paragraph(number, start, end, opinion)
        for (_, number, opinion), start, end in zip(accepted, starts, ends, strict=True)
    )
    return ParagraphScan(paragraphs, best, n_skipped, accepted[0][0], tail)


def _paragraph_starts(accepted: Accepted, lines: Sequence[tuple[int, str]],
                      body_start: int) -> list[int]:
    """Start offset of every accepted paragraph (R7 + R9).

    Para 1 starts at body_start (the lead-in joins it). The first paragraph of every
    later opinion starts at the LAST "NAME, J." line between the previous paragraph's
    line and its own, so the author line and an unnumbered opening ("1.This ..." glued)
    belong to the new opinion, not to the previous opinion's last paragraph.
    """
    line_index = {offset: i for i, (offset, _) in enumerate(lines)}
    starts: list[int] = []
    for i, (offset, _, opinion) in enumerate(accepted):
        start = offset
        if i == 0:
            start = body_start
        elif opinion != accepted[i - 1][2]:
            floor = line_index[accepted[i - 1][0]] + 1
            for j in range(line_index[offset] - 1, floor - 1, -1):
                if AUTHOR_LINE.match(lines[j][1]):
                    start = lines[j][0]
                    break
        starts.append(start)
    return starts


# ----------------------------------------------------------------------- token windows


def _is_break(word: str) -> bool:
    """Does `word` end a sentence-ish unit? "held." / "follows:" yes; "v." / "No." / "M."
    (initial) / "2.1" (sub-paragraph number) no."""
    if word[-1] not in ".;:":
        return False
    is_abbreviation = word.lower() in _ABBREVIATIONS
    is_initial_or_number = re.fullmatch(r"(?:[A-Z]\.)+|\d+(?:\.\d+)*\.?", word)
    return not (is_abbreviation or is_initial_or_number)


def split_by_tokens(
    text: str,
    start: int,
    end: int,
    *,
    budget: int,
    count_tokens: CountTokens,
    overlap_tokens: int = 0,
    snap_to_sentences: bool = False,
) -> list[tuple[int, int]]:
    """Split text[start:end] into greedy windows at WHITESPACE boundaries.

    Returns absolute (char_start, char_end) spans that start at a word and end at a word
    end, each with count_tokens(span) <= budget (a single word over budget is emitted
    alone). With overlap_tokens > 0 the next window starts at the earliest word whose
    tail up to the previous window's end fits in overlap_tokens. With snap_to_sentences,
    a window ends at the last sentence-ish break (_is_break) in its second half, if any,
    so a cut rarely lands mid-sentence.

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
        if snap_to_sentences and j < n - 1:
            for k in range(j, i + (j - i) // 2 - 1, -1):  # second half only
                if _is_break(text[words[k][0]:words[k][1]]):
                    j = k
                    break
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


def _pack(spans: Sequence[tuple[int, int]], fits: Callable[[int, int], bool],
          overlap_n: int) -> list[tuple[int, int]]:
    """Greedy packing of consecutive spans into (first, last) index ranges.

    Each range starts with up to `overlap_n` spans of the previous range (dropped from
    the front until they fit together with the first NEW span), then grows while the
    whole range fits. A span that alone doesn't fit comes back as (i, i): the caller
    splits it, and no overlap flows into or out of it.
    """
    groups: list[tuple[int, int]] = []
    previous: tuple[int, int] | None = None
    i = 0
    while i < len(spans):
        if not fits(*spans[i]):
            groups.append((i, i))
            previous = None
            i += 1
            continue
        first = i
        if previous is not None and overlap_n > 0:
            first = max(previous[0], previous[1] - overlap_n + 1)
            while first < i and not fits(spans[first][0], spans[i][1]):
                first += 1
        j = i + 1
        while j < len(spans) and fits(spans[first][0], spans[j][1]):
            j += 1
        groups.append((first, j - 1))
        previous = (first, j - 1)
        i = j  # always > i: every range has at least one new span
    return groups


def _sub_units(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Cut one paragraph span at sub-paragraph lines ("2.1 ...", "35.2. ...")."""
    cuts = [start]
    pos = start
    for line in text[start:end].split("\n"):
        if pos > start and SUB_PARA.match(line):
            cuts.append(pos)
        pos += len(line) + 1
    return [(a, b) for a, b in zip(cuts, [*cuts[1:], end], strict=True)]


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

    def windows(start: int, end: int) -> list[tuple[int, int]]:
        return split_by_tokens(text, start, end, budget=budget, count_tokens=count_tokens,
                               overlap_tokens=cfg.fixed_overlap_tokens,
                               snap_to_sentences=True)

    def fits(start: int, end: int) -> bool:  # count the TRIMMED text, as Chunk stores it
        return count_tokens(text[start:end].strip()) <= budget

    # 1. Headnote -> labelled preamble chunks (useful context, but not citable paras).
    for s, e in windows(0, clean.body_start):
        out.add("preamble", s, e)

    scan = find_paragraphs(clean, cfg)

    # 2a. Unnumbered judgment (short orders): token windows over the body.
    if scan.pattern_index is None:
        for s, e in windows(clean.body_start, len(text)):
            out.add("window", s, e)
        return ChunkResult(tuple(out.chunks), scan)

    # 2b. Lead-in (body text before paragraph 1's own line). Short ("JUDGMENT / NAME, J. /
    #     Leave granted.") -> stays in paragraph 1. Too long for one chunk (an unnumbered
    #     opinion, 2022_15_265_286) -> window chunks with NO paragraph number, so it is
    #     never cited as someone else's "para 1".
    paragraphs = list(scan.paragraphs)
    if not fits(clean.body_start, scan.lead_in_end):
        for s, e in windows(clean.body_start, scan.lead_in_end):
            out.add("window", s, e)
        paragraphs[0] = replace(paragraphs[0], start=scan.lead_in_end)

    # 2c. Numbered judgment: pack whole paragraphs, one opinion at a time, so a chunk
    #     never mixes two judges' paragraph numbering.
    for opinion, group_iter in groupby(paragraphs, key=lambda p: p.opinion_index):
        paras = list(group_iter)
        spans = [(p.start, p.end) for p in paras]
        for first, last in _pack(spans, fits, cfg.overlap_paragraphs):
            if first == last and not fits(*spans[first]):
                _split_paragraph(out, paras[first], opinion, cfg, fits, windows)
            else:
                out.add("paragraph", spans[first][0], spans[last][1],
                        para_start=paras[first].number, para_end=paras[last].number,
                        opinion_index=opinion)

    # 3. Annexure after the last paragraph (R8): windows with NO paragraph number, so
    #    it is searchable but never cited as the last paragraph.
    if scan.tail_start is not None:
        for s, e in windows(scan.tail_start, len(text)):
            out.add("window", s, e)

    return ChunkResult(tuple(out.chunks), scan)


def _split_paragraph(out: _Builder, para: Paragraph, opinion: int, cfg: ChunkConfig,
                     fits: Callable[[int, int], bool],
                     windows: Callable[[int, int], list[tuple[int, int]]]) -> None:
    """One paragraph over budget -> parts 1..k with the same paragraph number.
    First choice: whole sub-paragraphs ("2.1", "2.2", ...) packed like paragraphs.
    A sub-unit still too long -> overlapping windows ending at sentence breaks."""
    units = _sub_units(out.clean.text, para.start, para.end)
    part = 0
    for first, last in _pack(units, fits, cfg.overlap_paragraphs):
        if first == last and not fits(*units[first]):
            pieces = windows(*units[first])
        else:
            pieces = [(units[first][0], units[last][1])]
        for s, e in pieces:
            part += 1
            out.add("paragraph", s, e, para_start=para.number, para_end=para.number,
                    opinion_index=opinion, split_part=part)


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
