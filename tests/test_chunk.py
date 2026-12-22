"""Tests for lexsc.ingest.chunk.

Synthetic docs use a whitespace token counter (wc) so every budget below is exact and
hand-checkable: a paragraph line "N. w w w ..." with k filler words has k + 1 tokens.
Fixture tests at the bottom run the real clean_pages() on committed PDFs.
D6.1 regression tests (chunker v3) mirror real documents named in each test.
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
    CHUNKER_VERSION,
    MAX_NUMBER_JUMP,
    MAX_QUOTE_CHARS,
    MIN_TRAILING_PARAS,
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
from lexsc.ingest.chunk import _quote_spans as quote_spans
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


def clean_text_of(lines, scan, i) -> str:
    """Text of the i-th accepted paragraph of a single-page doc built from `lines`."""
    clean = make_clean([lines], 0)
    return para_text(clean, scan.paragraphs[i])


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
    assert MAX_NUMBER_JUMP >= 3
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


def test_author_line_starts_new_opinion_mid_page():
    # 2023_4_680_738: the concurrence starts on a page whose running header still names
    # the first judge; the "NAME, J." line above its "1." is the signal.
    lines = [p(1, 3), p(2, 3), p(3, 3), "Appeal allowed.", "V. RAMASUBRAMANIAN, J.",
             p(1, 3), p(2, 3), p(3, 3), p(4, 3)]
    clean = make_clean([lines], 0, authors=["B. V. NAGARATHNA"])
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3, 1, 2, 3, 4]
    assert [x.opinion_index for x in scan.paragraphs] == [0, 0, 0, 1, 1, 1, 1]


def test_signature_and_quote_lines_are_not_author_lines():
    lines = [p(1, 3), p(2, 3), "....................J.", "(M. R. SHAH)",
             "per Krishna Iyer, J.:", p(1, 2, "q"), p(2, 2, "q"), p(3, 3)]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert numbers(scan) == [1, 2, 3]
    assert scan.n_opinions == 1


def test_quoted_jump_does_not_derail_the_chain():
    # 2022_19_1226_1354: after para 9 a quoted "12.-14." appeared BEFORE real 10, 11;
    # later 19-21 never matched (glued). Greedy v1 lost every paragraph after 18.
    quoted = [p(n, 2, "q") for n in (12, 13, 14)]
    lines = ([p(n, 3) for n in range(1, 10)] + quoted + [p(n, 3) for n in range(10, 19)]
             + [p(n, 3) for n in range(22, 31)])
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert numbers(scan) == list(range(1, 19)) + list(range(22, 31))
    para9 = clean_text_of(lines, scan, 8)
    assert all(q in para9 for q in quoted)


def test_stray_high_number_after_last_paragraph_is_ignored():
    lines = [p(n, 3) for n in range(1, 6)] + ["112. Birth during marriage, conclusive proof"]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert numbers(scan) == [1, 2, 3, 4, 5]


def test_quoted_copy_later_in_paragraph_loses_to_earlier_real_number():
    # 2023_4_680_738: real 12 (p30) and a quoted "12." (p37) both lead to real 13.
    lines = [p(n, 3) for n in range(10, 13)] + [p(n, 2, "q") for n in (7, 8, 9, 12)] \
        + [p(13, 3), p(14, 3)]
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [10, 11, 12, 13, 14]
    assert clean.text[scan.paragraphs[2].start:].startswith("12. w")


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


def test_pattern_with_most_paragraphs_wins_over_sparse_primary():
    # Fixture 2022_5_657_677: three quoted "14." / "17." / "19." lines match the primary
    # regex, but the judgment's own paragraphs are "(1)" ... "(6)".
    lines = ["(1) The appeal.", "(2) Facts.", "14. quoted rule one", "(3) More.",
             "17. quoted rule two", "(4) Held.", "19. quoted rule three", "(5) So.",
             "(6) Dismissed."]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.pattern_index == 1
    assert numbers(scan) == [1, 2, 3, 4, 5, 6]


def test_primary_wins_ties():
    lines = ["1. One.", "(1) quoted a", "2. Two.", "(2) quoted b", "3. Three.",
             "(3) quoted c"]
    assert find_paragraphs(make_clean([lines], 0), CFG).pattern_index == 0


def test_toc_entries_are_not_paragraphs():
    # 2023_7_26_84: a table of contents before the author line became "opinion 0".
    lines = ["Table of Contents*", "1. Introduction.........................3",
             "2. Facts...............................5", "3. Analysis……………………9",
             "PAMIDIGHANTAM SRI NARASIMHA, J.", p(1, 3), p(2, 3), p(3, 3)]
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3]
    assert scan.n_opinions == 1
    assert clean.text[scan.paragraphs[1].start:].startswith("2. w")


def test_short_elision_does_not_make_a_toc_line():
    lines = [p(1, 3), "2. The provision reads: “the Board may ..... decide”", p(3, 3)]
    assert numbers(find_paragraphs(make_clean([lines], 0), CFG)) == [1, 2, 3]


def test_stray_number_before_main_author_line_is_not_an_opinion():
    # 2022_2_990_1000: one stray "(2)" in the counsel block, then the real judgment.
    lines = ["2. Ms. X, Adv. for the Appellants.", "The Order of the Court was passed by",
             "S. ABDUL NAZEER, J.", p(1, 3), p(2, 3), p(3, 3), p(4, 3)]
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3, 4]
    assert scan.n_opinions == 1
    assert scan.paragraphs[0].start == clean.body_start  # stray stays in the lead-in


def test_real_separate_opinion_after_author_line_is_kept():
    # 2022_19_400_426: "... No costs." / "S. RAVINDRA BHAT, J." / "1. ..."
    lines = [p(1, 3), p(2, 3), p(3, 3), "No costs.", "S. RAVINDRA BHAT, J.", p(1, 3),
             p(2, 3)]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert [x.opinion_index for x in scan.paragraphs] == [0, 0, 0, 1, 1]


def test_inline_footnotes_do_not_beat_real_paragraphs():
    # 2022_6_382_726: footnotes "2 For short, ..." / "3 (2018) 11 SCC 1" numbered
    # through the whole judgment outnumber the real "N." paragraphs.
    notes = ["1 For short, 'ED'", "2 (2018) 11 SCC 1", "3 Hereinafter 'the Act'",
             "4 AIR 1963 SC 151", "5 See paragraph 14", "6 (supra)", "7 Vide Somawanti",
             "8 [2022] 5 SCR 1", "9 Exhibit P-1"]
    lines = [p(1, 3), notes[0], notes[1], p(2, 3), *notes[2:6], p(3, 3), *notes[6:]]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.pattern_index == 0
    assert numbers(scan) == [1, 2, 3]


def test_footnotes_alone_do_not_make_a_space_numbered_doc():
    # 2022_1_721_727: no real numbering; three footnotes must not become paragraphs.
    lines = ["ORDER", "Text of the order.", "2 'IPC' for short.",
             "3 Vide Somawanti v. State: AIR 1963 SC 151", "4 (2010) 2 SCC 114"]
    assert find_paragraphs(make_clean([lines], 0), CFG).pattern_index is None


def test_opinion_must_start_at_its_own_paragraph_one():
    # 2022_15_104_136: "op1 1-13 | op2 14-20" -- a quoted "1." after an author line
    # split one opinion; its chain started at 14, so the split is undone.
    lines = ([p(n, 3) for n in range(1, 14)] + ["B. TWO, J.", "1. quoted rule"]
             + [p(n, 3) for n in range(14, 21)])
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert numbers(scan) == list(range(1, 21))
    assert scan.n_opinions == 1


def test_index_with_wrapped_dot_leaders_is_not_an_opinion():
    # 2023_7_26_84: INDEX entries wrap, so the numbered line has no dots but the next
    # line does: "2. Background of the" / "pay commissions ........ 8".
    toc = []
    for n, title in enumerate(["Introduction", "Background", "Issues", "Analysis"], 1):
        toc += [f"{n}. {title} of the", "pay commissions ........................ 4"]
    body = [p(n, 30) for n in range(1, 6)]
    lines = ["INDEX*", *toc, "P. S. NARASIMHA, J.", *body]
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3, 4, 5]
    assert scan.n_opinions == 1
    assert scan.lead_in_end == clean.text.index("1. w")


def test_long_opinion_with_shorter_paragraphs_is_kept():
    # 2023_1_1_230: Gavai J. 306 paragraphs (avg 859 chars) then Nagarathna J. 24
    # paragraphs (avg 6,614). Paragraph length must not decide what an opinion is.
    first = [p(n, 5) for n in range(1, 31)]
    second = [p(n, 300) for n in range(1, 4)]
    lines = ["B. R. GAVAI, J.", *first, "NAGARATHNA, J.", *second]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert numbers(scan) == list(range(1, 31)) + [1, 2, 3]
    assert scan.n_opinions == 2


def test_long_unnumbered_lead_in_becomes_window_chunks():
    # 2022_15_265_286: an unnumbered opinion precedes the numbered one; it must not be
    # cited as the next judge's "para 1".
    unnumbered = [" ".join(["u"] * 30), " ".join(["u"] * 30)]  # 60 tokens > budget 35
    lines = ["BELA M. TRIVEDI, J.", *unnumbered, "S. RAVINDRA BHAT, J.", p(1, 5), p(2, 5),
             p(3, 5)]
    clean = make_clean([lines], 0)
    result = run(clean)
    windows = [c for c in result.chunks if c.method == "window"]
    paras = [c for c in result.chunks if c.method == "paragraph"]
    assert windows and all("u u" in c.text for c in windows)
    assert all(c.para_start is None for c in windows)
    assert paras[0].text.startswith("1. w")
    assert body_ranges(result) == [(1, 3, None)]
    assert_invariants(clean, result, HEADER)


def test_short_lead_in_stays_in_paragraph_one():
    clean = seven_paras()  # lead-in "JUDGMENT"
    first = next(c for c in run(clean).chunks if c.method == "paragraph")
    assert first.text.startswith("JUDGMENT\n1. ")


def test_too_few_numbered_paragraphs_means_unnumbered():
    lines = ["ORDER", p(1, 3), "Some text in between.", p(2, 3), "Appeal dismissed."]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.pattern_index is None
    assert scan.paragraphs == ()


# ------------------------------------------------------------- D6.1 regressions (v3)


def test_chunker_version_bumped_for_d61():
    assert CHUNKER_VERSION >= 3  # boundaries changed: stale chunk files must be detectable


def test_quote_spans_pairs_marks_and_drops_unbalanced():
    text = "a “one” b “lost c “two” d"
    opens, closes = quote_spans(text, 0)
    assert [text[o:c + 1] for o, c in zip(opens, closes, strict=True)] == ["“one”", "“two”"]
    long = "“" + "x" * (MAX_QUOTE_CHARS + 1) + "”"
    assert quote_spans(long, 0) == ((), ())
    assert quote_spans("“a” b", 3) == ((), ())  # only text[start:] is scanned


def test_quoted_list_before_real_paragraphs_loses():
    # 2022_10_827_902: para 6 quotes an FIR numbered 2..24 BEFORE the real paras 7..24.
    # v2 accepted the FIR items as paras 7..24 and labelled 70 real chunks "para 24".
    fir = [p(n, 2, "q") for n in range(2, 25)]
    lines = [p(n, 3) for n in range(1, 7)] + fir + [p(n, 3) for n in range(7, 30)]
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == list(range(1, 30))
    assert clean.text[scan.paragraphs[6].start:].startswith("7. w")  # real 7, not FIR 7
    assert all(q in para_text(clean, scan.paragraphs[5]) for q in fir)  # FIR stays in 6


def test_quotation_marks_flag_a_seamless_continuation():
    # 2023_12_1034_1051: a quoted judgment's paras 7..18 continue the numbering exactly
    # and close with ”; the real 7..11 follow. Only the quotation marks tell them apart.
    lines = ([p(n, 3) for n in range(1, 6)] + ["6. w w w “as held:"]
             + [p(n, 2, "q") for n in range(7, 19)] + ["q.”"]
             + [p(n, 3) for n in range(7, 12)])
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == list(range(1, 12))
    assert clean.text[scan.paragraphs[6].start:].startswith("7. w")


def test_quoted_jump_ahead_is_skipped():
    # 2022_12_97_116: quoted paras 57..65 sat between the real 7 and 8.
    lines = [p(n, 3) for n in range(1, 8)] + [p(n, 2, "q") for n in range(57, 66)] \
        + [p(8, 3)]
    assert numbers(find_paragraphs(make_clean([lines], 0), CFG)) == list(range(1, 9))


def test_stray_numbers_do_not_poison_the_trusted_number():
    # 2023_4_289_323: quoted rule items "4." and "6." (no quotation marks) came before
    # the real 3..6. v3.0 let them walk `trusted` to 6, flagged the real 3..6 and the
    # primary chain lost to a fallback pattern; the real numbering is 1..8.
    lines = ([p(1, 3), p(2, 3), p(4, 2, "r"), p(6, 2, "r")]
             + [p(n, 3) for n in range(3, 7)]
             + [p(n, 2, "r") for n in (4, 6, 5, 6, 43, 44)] + [p(7, 3), p(8, 3)])
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert scan.pattern_index == 0
    assert numbers(scan) == list(range(1, 9))
    assert clean.text[scan.paragraphs[2].start:].startswith("3. w")


def test_trailing_opinion_without_author_line_is_split():
    # 2022_12_391_481: "... Lordship Ajay Rastogi, J. While I concur ..." then 2..20.
    lines = ([p(n, 3) for n in range(1, 53)] + ["Lordship X, J. While I concur"]
             + [p(n, 3) for n in range(2, 21)] + ["Appeal dismissed."])
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert scan.n_opinions == 2
    assert [x.number for x in scan.paragraphs if x.opinion_index == 1] == list(range(2, 21))
    last_main = [x for x in scan.paragraphs if x.opinion_index == 0][-1]
    assert last_main.number == 52
    assert "\n2. w" not in para_text(clean, last_main)  # opinion 2 starts there


def test_short_trailing_opinion_after_author_line_starts_at_that_line():
    # 2022_17_236_262 / 2023_16_1209_1524: "NAME, J." then an unnumbered or glued "1."
    lines = ([p(n, 3) for n in range(1, 11)]
             + ["J. K. MAHESHWARI, J.", "Leave granted.", "1.This glued opening"]
             + [p(n, 3) for n in range(2, 7)])
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert scan.n_opinions == 2
    second = next(x for x in scan.paragraphs if x.opinion_index == 1)
    assert second.number == 2
    assert clean.text[second.start:].startswith("J. K. MAHESHWARI, J.\nLeave granted.")
    result = run(clean)
    assert_invariants(clean, result, HEADER)
    assert all("MAHESHWARI" not in c.text for c in result.chunks if c.opinion_index == 0)


def test_final_directions_list_is_not_an_opinion():
    # The common false positive for R5b: "We direct: 1. ... 7." at the very end.
    lines = ([p(n, 3) for n in range(1, 20)] + ["20. We direct:"]
             + [p(n, 2, "d") for n in range(1, MIN_TRAILING_PARAS - 2)] + ["Ordered."])
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.n_opinions == 1
    assert numbers(scan) == list(range(1, 21))


def test_long_list_followed_by_more_text_is_not_an_opinion():
    # Coverage rule: a 12-item list inside the last paragraph, then pages of prose.
    lines = ([p(n, 3) for n in range(1, 20)] + ["20. We direct:"]
             + [p(n, 2, "d") for n in range(1, 13)] + ["more text here"] * 40)
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.n_opinions == 1


def test_annexure_after_last_paragraph_becomes_window_chunks():
    # 2022_6_1_381: 306 chunks of SIT charts were labelled "para 92".
    lines = [p(n, 3) for n in range(1, 6)] + ["ANNEXURE-D", "FAX MESSAGE"] \
        + [p(n, 2, "a") for n in range(1, 4)]
    clean = make_clean([lines], 0)
    scan = find_paragraphs(clean, CFG)
    assert numbers(scan) == [1, 2, 3, 4, 5]
    assert scan.tail_start == clean.text.index("ANNEXURE-D")
    assert scan.paragraphs[-1].end == scan.tail_start
    result = run(clean)
    tail = [c for c in result.chunks if c.char_start >= scan.tail_start]
    assert tail and all(c.method == "window" and c.para_start is None for c in tail)
    assert "FAX MESSAGE" in tail[0].text
    assert_invariants(clean, result, HEADER)


def test_mixed_case_annexure_reference_is_not_a_cut():
    lines = [p(n, 3) for n in range(1, 4)] + ["Annexure P-3 was relied upon.", p(4, 3)]
    scan = find_paragraphs(make_clean([lines], 0), CFG)
    assert scan.tail_start is None
    assert numbers(scan) == [1, 2, 3, 4]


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


def test_split_snaps_to_sentence_breaks():
    text = "a b c. d e f g h. i j"
    spans = split_by_tokens(text, 0, len(text), budget=6, count_tokens=wc,
                            snap_to_sentences=True)
    assert [text[s:e] for s, e in spans] == ["a b c.", "d e f g h.", "i j"]


def test_split_does_not_snap_at_abbreviations_or_initials():
    text = "Ram v. Shyam No. 5 M. R. Shah held x y z"
    spans = split_by_tokens(text, 0, len(text), budget=8, count_tokens=wc,
                            snap_to_sentences=True)
    assert text[spans[0][0]:spans[0][1]] == "Ram v. Shyam No. 5 M. R. Shah"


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


def test_oversized_paragraph_is_split_with_overlap_and_no_outside_overlap():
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
    para2 = clean.text.index("2. ")
    assert parts[0].char_start == para2
    assert parts[-1].char_end == para2 + len(p(2, 79))
    for a, b in zip(parts, parts[1:], strict=False):
        assert b.char_start < a.char_end  # windows overlap (fixed_overlap_tokens = 5)
    assert_invariants(clean, result, HEADER)


def test_oversized_paragraph_splits_at_sub_paragraphs_first():
    lines = [p(1, 5), "2. Facts in a nutshell:", "2.1 " + "a " * 19, "2.2 " + "b " * 19,
             "2.3 " + "c " * 19, p(3, 5)]  # sub-paragraphs: 20 tokens each
    clean = make_clean([[x.strip() for x in lines]], 0)
    result = run(clean)
    parts = [c for c in result.chunks if c.split_part]
    assert [c.text.split()[0] for c in parts] == ["2.", "2.2", "2.3"]
    assert all(c.para_start == c.para_end == 2 for c in parts)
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
