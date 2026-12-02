"""Tests for lexsc.ingest.chunk.

Synthetic docs use a whitespace token counter (wc) so every budget below is exact and
hand-checkable: a paragraph line "N. w w w ..." with k filler words has k + 1 tokens.
Fixture tests at the bottom run the real clean_pages() on committed PDFs.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest

from lexsc.ingest.chunk import (
    MAX_NUMBER_GAP,
    ChunkConfig,
    ChunkResult,
    chunk_document,
    chunk_fixed,
    chunk_paragraphs,
    effective_authors,
    embed_text,
    find_paragraphs,
    make_chunk_id,
    page_of,
    split_by_tokens,
)
from lexsc.ingest.clean import CleanResult

FIXTURES = Path(__file__).parent / "fixtures"

PRIMARY = r"^(\d{1,3})(?:\.0)?\.\s+\S"
FALLBACKS = (r"^\(?(\d{1,3})\)\s", r'^(\d{1,3})\s+[A-Z"“‘(]')

CFG = ChunkConfig(
    paragraph=re.compile(PRIMARY),
    paragraph_fallbacks=tuple(re.compile(p) for p in FALLBACKS),
    min_numbered_paras=3,
    target_tokens=40,
    overlap_paragraphs=1,
    fixed_size_tokens=40,
    fixed_overlap_tokens=5,
    strategy="paragraph",
)
HEADER = "H H H H H"  # 5 tokens -> body budget 40 - 5 = 35


def wc(s: str) -> int:
    return len(s.split())


# ----------------------------------------------------------------------------- builders


def make_clean(pages: list[list[str]], body_line: int, authors=None) -> CleanResult:
    """Build a CleanResult from pages of lines. body_line = global index of the first
    body line (0 -> no headnote). If your CleanResult has other required fields,
    adjust ONLY this helper."""
    lines, page_offsets, pos = [], [], 0
    body_start = None
    for page in pages:
        page_offsets.append(pos)
        for line in page:
            if len(lines) == body_line:
                body_start = pos
            lines.append(line)
            pos += len(line) + 1
    text = "\n".join(lines)
    if body_start is None:  # body_line == len(lines): empty body
        body_start = len(text)
    return CleanResult(
        text=text,
        body_start=body_start,
        body_start_method="marker" if body_line else "none",
        page_offsets=tuple(page_offsets),
        page_authors=tuple(authors) if authors else tuple(None for _ in pages),
        stats={},
    )


def p(n: int | str, words: int, filler: str = "w") -> str:
    """Numbered paragraph line with `words` filler words -> words + 1 tokens."""
    return f"{n}. " + " ".join([filler] * words)


HEADNOTE = ["Headnote: appeal against conviction.", "1. Point one of headnote.",
            "2. Point two of headnote."]


def numbers(scan) -> list[int]:
    return [para.number for para in scan.paragraphs]


def para_text(clean, para) -> str:
    return clean.text[para.start:para.end]


# ----------------------------------------------------------------------------- helpers


def test_embed_text_with_and_without_header():
    assert embed_text("Case (2022)", "body") == "Case (2022)\n\nbody"
    assert embed_text("", "body") == "body"


def test_page_of_maps_offsets_and_skips_empty_pages():
    offsets = (0, 10, 20, 20, 35)  # page 3 is empty: shares its start with page 4
    assert page_of(0, offsets) == 1
    assert page_of(9, offsets) == 1
    assert page_of(10, offsets) == 2
    assert page_of(20, offsets) == 4
    assert page_of(100, offsets) == 5


def test_chunk_id_is_deterministic_uuid_and_distinct():
    a = make_chunk_id("2022_1_1_10", "paragraph", 0)
    assert a == make_chunk_id("2022_1_1_10", "paragraph", 0)
    assert uuid.UUID(a).version == 5
    others = {
        make_chunk_id("2022_1_1_10", "paragraph", 1),
        make_chunk_id("2022_1_1_10", "fixed", 0),
        make_chunk_id("2022_1_1_11", "paragraph", 0),
    }
    assert a not in others and len(others) == 3


# ----------------------------------------------------------------------- find_paragraphs


def test_simple_chain_spans_are_contiguous_and_cover_body():
    clean = make_clean([HEADNOTE + ["JUDGMENT", p(1, 3), p(2, 3), p(3, 3), p(4, 3)]], 3)
    scan = find_paragraphs(clean, CFG)
    assert scan.pattern_index == 0
    assert numbers(scan) == [1, 2, 3, 4]
    paras = scan.paragraphs
    assert paras[0].start == clean.body_start  # lead-in "JUDGMENT" belongs to para 1
    assert para_text(clean, paras[0]).startswith("JUDGMENT\n1. ")
    for a, b in zip(paras, paras[1:], strict=False):
        assert a.end == b.start
    assert paras[-1].end == len(clean.text)
    for para in paras[1:]:
        assert clean.text[para.start:].startswith(f"{para.number}. ")


def test_headnote_numbers_are_ignored():
    clean = make_clean([HEADNOTE + [p(1, 3), p(2, 3), p(3, 3)]], 3)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3]
    assert all(para.start >= clean.body_start for para in scan.paragraphs)


def test_chain_may_start_above_one():
    clean = make_clean([[p(n, 3) for n in range(7, 13)]], 0)
    assert numbers(find_paragraphs(clean, CFG)) == [7, 8, 9, 10, 11, 12]


def test_sub_paragraphs_stay_inside_parent():
    lines = [p(1, 3), p(2, 3), p(3, 3), "3.1. sub point one", "3.2. sub point two", p(4, 3)]
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3, 4]
    assert "3.2. sub point two" in para_text(clean, scan.paragraphs[2])


def test_stray_lower_number_stays_inside_current_paragraph():
    lines = [p(1, 3), p(2, 3), p(3, 3), "2. as stated in para 2 above", p(4, 3), p(5, 3)]
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3, 4, 5]
    assert "as stated in para 2" in para_text(clean, scan.paragraphs[2])


def test_small_number_gap_is_tolerated():
    assert MAX_NUMBER_GAP >= 2
    lines = [p(1, 3), p(2, 3), p(3, 3), "4.The glued number never matches", p(5, 3), p(6, 3)]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert numbers(scan) == [1, 2, 3, 5, 6]


def test_quoted_restart_without_author_change_is_skipped():
    # Mirrors fixture 2023_10_913_916: body 1-4, quoted 1-6, body 5-10.
    quoted = [p(n, 2, "q") for n in range(1, 7)]
    lines = [p(n, 3) for n in range(1, 5)] + quoted + [p(n, 3) for n in range(5, 11)]
    clean = make_clean([lines[:8], lines[8:]], 0, authors=["A. ONE", "A. ONE"])
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == list(range(1, 11))
    assert scan.n_opinions == 1
    para4 = para_text(clean, scan.paragraphs[3])
    assert all(q in para4 for q in quoted)  # the whole quote, incl. quoted 5 and 6
    assert clean.text[scan.paragraphs[4].start:].startswith("5. w")  # body 5, not quoted 5


def test_effective_authors_look_forward():
    authors = [None, None, "A. ONE", None, None, "B. TWO", None]
    assert effective_authors(authors) == (
        "A. ONE", "A. ONE", "A. ONE", "B. TWO", "B. TWO", "B. TWO", None
    )
    assert effective_authors([]) == ()


def test_restart_with_author_change_starts_new_opinion():
    pages = [[p(1, 3), p(2, 3), p(3, 3)], [p(1, 3), p(2, 3), p(3, 3), p(4, 3)]]
    clean = make_clean(pages, 0, authors=["A. ONE", "B. TWO"])
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3, 1, 2, 3, 4]
    assert [para.opinion_index for para in scan.paragraphs] == [0, 0, 0, 1, 1, 1, 1]
    assert scan.n_opinions == 2


def test_restart_detected_when_names_only_on_alternate_pages():
    # Real SCR layout (2023_4_916_938): the page where an opinion starts has no running
    # header; the judge's name appears on a LATER page.
    pages = [[p(1, 3), p(2, 3)], [p(3, 3)], [p(1, 3), p(2, 3)], [p(3, 3)]]
    clean = make_clean(pages, 0, authors=[None, "A. ONE", None, "B. TWO"])
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3, 1, 2, 3]
    assert [para.opinion_index for para in scan.paragraphs] == [0, 0, 0, 1, 1, 1]


def test_skipped_candidates_are_counted():
    quoted = [p(n, 2, "q") for n in range(1, 4)]
    lines = [p(1, 3), p(2, 3)] + quoted + [p(3, 3), "1. stray", p(4, 3)]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert numbers(scan) == [1, 2, 3, 4]
    assert scan.n_skipped == 4  # three quoted + one stray "1."


def test_paren_fallback_pattern():
    lines = ["(1) The appeal is filed.", "(2) The facts are these.", "(3) We hold so."]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.pattern_index == 1
    assert numbers(scan) == [1, 2, 3]


def test_space_cap_fallback_pattern():
    lines = ["1 The appeal is filed.", "2 The facts are these.", "3 We hold so."]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.pattern_index == 2
    assert numbers(scan) == [1, 2, 3]


def test_too_few_numbered_paragraphs_means_unnumbered():
    lines = ["ORDER", p(1, 3), "Some text in between.", p(2, 3), "Appeal dismissed."]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.pattern_index is None
    assert scan.paragraphs == ()


# ----------------------------------------------------------------------- split_by_tokens


def _word_windows(text: str, spans) -> list[tuple[int, int]]:
    """Convert char spans back to (first_word_index, last_word_index) for readability."""
    starts = [m.start() for m in re.finditer(r"\S+", text)]
    ends = [m.end() for m in re.finditer(r"\S+", text)]
    return [(starts.index(s), ends.index(e)) for s, e in spans]


WORDS20 = " ".join(f"w{i}" for i in range(20))


def test_split_without_overlap():
    spans = split_by_tokens(WORDS20, 0, len(WORDS20), budget=8, count_tokens=wc)
    assert _word_windows(WORDS20, spans) == [(0, 7), (8, 15), (16, 19)]


def test_split_with_overlap():
    spans = split_by_tokens(
        WORDS20, 0, len(WORDS20), budget=8, count_tokens=wc, overlap_tokens=3
    )
    assert _word_windows(WORDS20, spans) == [(0, 7), (5, 12), (10, 17), (15, 19)]


def test_split_respects_range_and_trims_whitespace():
    text = "aa bb\n\n  cc dd ee  \nff"
    start = text.index("cc") - 2
    end = text.index("ff")
    assert split_by_tokens(text, start, end, budget=10, count_tokens=wc) == [
        (text.index("cc"), text.index("ee") + 2)
    ]


def test_split_empty_and_whitespace_ranges():
    assert split_by_tokens("   \n  ", 0, 6, budget=5, count_tokens=wc) == []
    assert split_by_tokens("abc", 1, 1, budget=5, count_tokens=wc) == []


def test_split_word_longer_than_budget_is_emitted_alone():
    def chars(s: str) -> int:  # 1 token per character: "abcdefgh" alone is over budget
        return len(s.replace(" ", ""))

    text = "ab abcdefgh cd"
    spans = split_by_tokens(text, 0, len(text), budget=4, count_tokens=chars)
    assert [text[s:e] for s, e in spans] == ["ab", "abcdefgh", "cd"]


# ---------------------------------------------------------------------- chunk_paragraphs


def run(clean, header=HEADER, cfg=CFG) -> ChunkResult:
    return chunk_paragraphs("doc", clean, header=header, cfg=cfg, count_tokens=wc)


def body_ranges(result: ChunkResult) -> list[tuple]:
    return [
        (c.para_start, c.para_end, c.split_part)
        for c in result.chunks
        if c.method == "paragraph"
    ]


def assert_invariants(clean: CleanResult, result: ChunkResult, header: str, cfg=CFG):
    target = cfg.target_tokens if cfg.strategy == "paragraph" else cfg.fixed_size_tokens
    assert [c.chunk_index for c in result.chunks] == list(range(len(result.chunks)))
    assert len({c.chunk_id for c in result.chunks}) == len(result.chunks)
    for c in result.chunks:
        assert c.text == clean.text[c.char_start:c.char_end]
        assert c.text == c.text.strip() and c.text
        assert c.n_tokens == wc(embed_text(header, c.text))
        assert c.n_tokens <= target
        assert c.chunk_id == make_chunk_id("doc", c.strategy, c.chunk_index)
        assert 1 <= c.page_start <= c.page_end <= len(clean.page_offsets)
        assert (c.para_start is None) == (c.method != "paragraph")
        assert (c.opinion_index is None) == (c.method != "paragraph")


def seven_paras():
    # lead-in "JUDGMENT" (1 token) + 7 paragraphs of 10 tokens each
    body = ["JUDGMENT"] + [p(n, 9) for n in range(1, 8)]
    return make_clean([HEADNOTE + body[:4], body[4:]], 3)


def test_preamble_chunk_comes_first():
    clean = seven_paras()
    result = run(clean)
    first = result.chunks[0]
    assert first.method == "preamble"
    assert first.text.startswith("Headnote:")
    assert first.char_end <= clean.body_start
    assert first.para_start is None
    assert_invariants(clean, result, HEADER)


def test_no_preamble_when_no_headnote():
    clean = make_clean([[p(n, 9) for n in range(1, 4)]], 0)
    assert all(c.method != "preamble" for c in run(clean).chunks)


def test_greedy_packing_with_one_paragraph_overlap():
    # body budget 35: 3 paragraphs (31 incl. lead-in, then 30) fit, 4 (40) do not
    clean = seven_paras()
    result = run(clean)
    assert body_ranges(result) == [(1, 3, None), (3, 5, None), (5, 7, None)]
    assert result.scan is not None and result.scan.pattern_index == 0
    assert_invariants(clean, result, HEADER)


def test_overlap_dropped_when_it_does_not_fit():
    clean = make_clean([[p(1, 29), p(2, 29), p(3, 9)]], 0)  # 30, 30, 10 tokens
    result = run(clean)
    assert body_ranges(result) == [(1, 1, None), (2, 2, None), (3, 3, None)]
    assert_invariants(clean, result, HEADER)


def test_oversized_paragraph_is_hard_split_without_overlap():
    clean = make_clean([[p(1, 9), p(2, 79), p(3, 9), p(4, 9)]], 0)  # 10, 80, 10, 10
    result = run(clean)
    assert body_ranges(result) == [
        (1, 1, None),
        (2, 2, 1),
        (2, 2, 2),
        (2, 2, 3),
        (3, 4, None),  # no overlap out of the split paragraph
    ]
    parts = [c for c in result.chunks if c.split_part]
    assert " ".join(c.text for c in parts).split() == p(2, 79).split()
    assert_invariants(clean, result, HEADER)


def test_chunks_never_span_opinions():
    pages = [[p(1, 4), p(2, 4), p(3, 4)], [p(1, 4), p(2, 4), p(3, 4)]]
    clean = make_clean(pages, 0, authors=["A. ONE", "B. TWO"])
    result = run(clean)
    assert body_ranges(result) == [(1, 3, None), (1, 3, None)]
    assert [c.opinion_index for c in result.chunks] == [0, 1]
    assert [(c.page_start, c.page_end) for c in result.chunks] == [(1, 1), (2, 2)]
    assert_invariants(clean, result, HEADER)


def test_unnumbered_doc_uses_windows_over_body():
    body = ["ORDER", " ".join(["w"] * 50), " ".join(["v"] * 50)]
    clean = make_clean([HEADNOTE + body], 3)
    result = run(clean)
    assert result.scan is not None and result.scan.pattern_index is None
    windows = [c for c in result.chunks if c.method == "window"]
    assert len(windows) >= 3
    assert windows[0].char_start == clean.body_start
    assert windows[-1].char_end == len(clean.text.rstrip())
    assert_invariants(clean, result, HEADER)


def test_header_is_counted_in_the_budget():
    clean = seven_paras()
    no_header = [c for c in run(clean, header="").chunks if c.method == "paragraph"]
    long_header = [c for c in run(clean, header="H " * 15).chunks if c.method == "paragraph"]
    assert len(long_header) > len(no_header)
    assert_invariants(clean, run(clean, header="H " * 15), "H " * 15)


def test_page_span_of_chunk_crossing_pages():
    clean = seven_paras()  # page 1: headnote + lead-in + paras 1-3, page 2: paras 4-7
    by_range = {(c.para_start, c.para_end): c for c in run(clean).chunks}
    assert (by_range[(1, 3)].page_start, by_range[(1, 3)].page_end) == (1, 1)
    assert (by_range[(3, 5)].page_start, by_range[(3, 5)].page_end) == (1, 2)


def test_chunking_is_deterministic():
    assert run(seven_paras()) == run(seven_paras())


# --------------------------------------------------------------- chunk_fixed / dispatch


def test_fixed_chunker_covers_whole_text():
    clean = seven_paras()
    cfg = replace(CFG, strategy="fixed")
    result = chunk_fixed("doc", clean, header=HEADER, cfg=cfg, count_tokens=wc)
    assert result.scan is None
    assert {c.method for c in result.chunks} == {"fixed"}
    assert {c.strategy for c in result.chunks} == {"fixed"}
    assert result.chunks[0].char_start == 0
    assert result.chunks[-1].char_end == len(clean.text.rstrip())
    assert_invariants(clean, result, HEADER, cfg)


def test_chunk_document_dispatch():
    clean = seven_paras()
    for strategy in ("paragraph", "fixed"):
        cfg = replace(CFG, strategy=strategy)
        result = chunk_document("doc", clean, header=HEADER, cfg=cfg, count_tokens=wc)
        assert {c.strategy for c in result.chunks} == {strategy}
    bad = replace(CFG, strategy="semantic")
    with pytest.raises(ValueError, match="semantic"):
        chunk_document("doc", clean, header=HEADER, cfg=bad, count_tokens=wc)


def test_config_matches_settings():
    """Drift guard: test regexes == confirmed settings (like test_clean.py)."""
    real = ChunkConfig.from_settings()
    assert real.paragraph.pattern == PRIMARY
    assert tuple(x.pattern for x in real.paragraph_fallbacks) == FALLBACKS
    assert real.min_numbered_paras == CFG.min_numbered_paras
    assert real.strategy in ("paragraph", "fixed")


# ------------------------------------------------------------------------- real fixtures
# Expectations come from Phase 2/3 notes. If one fails, inspect the doc before
# changing the test: the test may be wrong, or your chain rules may be.


@cache
def fixture_clean(doc_id: str) -> CleanResult:
    import pymupdf

    from lexsc.ingest.clean import CleanConfig, clean_pages

    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    entry = next(f for f in manifest["fixtures"] if f["doc_id"] == doc_id)
    with pymupdf.open(FIXTURES / entry["filename"]) as pdf:
        pages = [page.get_text() for page in pdf]
    return clean_pages(pages, CleanConfig.from_settings())


def test_fixture_paren_numbered():
    assert find_paragraphs(fixture_clean("2022_5_657_677"), CFG).pattern_index == 1


def test_fixture_unnumbered_order():
    clean = fixture_clean("2022_2_819_819")
    assert find_paragraphs(clean, CFG).pattern_index is None
    result = chunk_paragraphs("doc", clean, header=HEADER, cfg=CFG, count_tokens=wc)
    assert {c.method for c in result.chunks} <= {"preamble", "window"}


def test_fixture_one_point_zero():
    scan = find_paragraphs(fixture_clean("2022_1_182_196"), CFG)
    assert scan.pattern_index == 0
    assert numbers(scan) == list(range(1, len(scan.paragraphs) + 1))


def test_fixture_quoted_numbered_list():
    scan = find_paragraphs(fixture_clean("2023_10_913_916"), CFG)
    assert numbers(scan) == list(range(1, 11))
    assert scan.n_opinions == 1


def test_fixture_opinion_restart():
    scan = find_paragraphs(fixture_clean("2023_4_916_938"), CFG)
    first = [x.number for x in scan.paragraphs if x.opinion_index == 0]
    second = [x.number for x in scan.paragraphs if x.opinion_index == 1]
    assert scan.n_opinions == 2
    assert first == list(range(1, 46))
    assert second[:3] == [1, 2, 3] and max(second) >= 35


@pytest.mark.parametrize(
    "doc_id",
    ["2022_5_657_677", "2022_2_819_819", "2022_1_182_196", "2022_16_635_641",
     "2023_11_34_38", "2023_10_913_916", "2022_8_800_820", "2023_6_731_805",
     "2023_4_916_938"],
)
def test_fixture_chunk_invariants(doc_id):
    clean = fixture_clean(doc_id)
    cfg = replace(CFG, target_tokens=400)
    result = chunk_paragraphs(doc_id, clean, header=HEADER, cfg=cfg, count_tokens=wc)
    assert result.chunks
    for c in result.chunks:
        assert c.text == clean.text[c.char_start:c.char_end]
        assert c.n_tokens <= 400
    covered = {c.para_start for c in result.chunks if c.para_start is not None}
    assert covered <= {x.number for x in result.scan.paragraphs}
