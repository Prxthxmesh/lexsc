"""Tests for lexsc.ingest.clean: one synthetic test per rule + checks on the real fixtures."""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import Any

import pytest

from lexsc.ingest.clean import CleanConfig, clean_pages
from lexsc.ingest.extract import extract_pages

FIXTURES_DIR = Path(__file__).parent / "fixtures"
MANIFEST: list[dict[str, Any]] = json.loads(
    (FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8")
)["fixtures"]

# Confirmed in Phase 2 (DATA_REPORT). Explicit here so YAML edits can't change what we test;
# test_from_settings_matches_confirmed_values catches drift in the other direction.
CFG = CleanConfig(
    body_start_markers=(
        re.compile(r"(?i)\bof the Court (?:was|were) delivered\b"),
        re.compile(r"JUDGMENT\s*/\s*ORDER OF THE SUPREME COURT"),
    ),
    body_heading=re.compile(r"^(?:J\s*U\s*D\s*G\s*E?\s*M\s*E\s*N\s*T|O\s*R\s*D\s*E\s*R)$"),
    paragraph=re.compile(r"^(\d{1,3})(?:\.0)?\.\s+\S"),
)

LETTERS = list("ABCDEFGH")
BENCH = "[M. R. SHAH AND M. M. SUNDRESH, JJ.]"
TITLE_1 = "CENTRAL BUREAU OF INVESTIGATION v. P.S."
TITLE_2 = "JAYAPRAKASH ETC. ETC."
AUTHOR = "[M. R. SHAH, J.]"
LIGATURE = re.compile("[\ufb00-\ufb06]")
CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")
SCR_HEADER_LINE = re.compile(r"^\[\d{4}\] \d+ S\.C\.R\.$")


# ----------------------------------------------------------------------------- builders
def body(p: int) -> list[str]:
    # Lowercase prose whose digit-normalised form repeats on EVERY page: only the
    # header-shape guard stops the repetition rule from deleting it.
    return [f"{p}. Paragraph text on page {p} with ordinary prose.",
            "and a second line of the same paragraph."]


PAGE1_BODY = [
    "Criminal Procedure Code, 1973 – s.438 – anticipatory bail – held: set aside.",
    "The Judgment of the Court was delivered by",
    "M. R. SHAH, J.",
    "1. The first paragraph of the judgment.",
]


def synthetic_doc() -> list[str]:
    """6 pages shaped like old-layout SCR text (as PyMuPDF returns it)."""
    page1 = [*LETTERS, "601", "SUPREME COURT REPORTS", "[2022] 16 S.C.R.",
             "CENTRAL BUREAU OF INVESTIGATION", "v.", "P.S. JAYAPRAKASH ETC. ETC.",
             BENCH, *PAGE1_BODY]
    pages = ["\n".join(page1)]
    for p in range(2, 7):
        lines = [*LETTERS, str(600 + p)]
        if p % 2 == 0:  # even pages: SCR header at the top
            lines += ["SUPREME COURT REPORTS", "[2022] 16 S.C.R."]
        lines += body(p)
        if p % 2 == 1:  # odd pages: running title at the END; author only from page 5
            lines += [TITLE_1, f"{TITLE_2} {AUTHOR}" if p >= 5 else TITLE_2]
        pages.append("\n".join(lines))
    return pages


def expected_body_lines() -> list[str]:
    lines = list(PAGE1_BODY)
    for p in range(2, 7):
        lines += body(p)
    return lines


@functools.cache
def fixture_pages(category: str) -> tuple[str, ...]:
    """Extract a fixture PDF once per session (several tests share it)."""
    entry = next(e for e in MANIFEST if category in e["categories"])
    return tuple(extract_pages((FIXTURES_DIR / entry["filename"]).read_bytes()))


def clean_one(*lines: str):
    """Clean a single page made of these lines."""
    return clean_pages(["\n".join(lines)], CFG)


# ----------------------------------------------------------------------------- config
def test_from_settings_matches_confirmed_values() -> None:
    cfg = CleanConfig.from_settings()
    assert [p.pattern for p in cfg.body_start_markers] == [
        p.pattern for p in CFG.body_start_markers
    ]
    assert cfg.body_heading.pattern == CFG.body_heading.pattern
    assert cfg.paragraph.pattern == CFG.paragraph.pattern
    assert cfg.repeat_min_page_frac == 0.5
    assert cfg.min_pages_for_repeat == 3


# ----------------------------------------------------------------------------- furniture
def test_synthetic_furniture_removed_body_kept_in_order() -> None:
    res = clean_pages(synthetic_doc(), CFG)
    lines = res.text.split("\n")

    assert not any(ln in LETTERS for ln in lines)
    assert not any(ln.isdigit() for ln in lines)
    assert "SUPREME COURT REPORTS" not in lines
    assert TITLE_1 not in lines and TITLE_2 not in lines
    assert not any(AUTHOR in ln for ln in lines)

    expected = expected_body_lines()
    assert [ln for ln in lines if ln in set(expected)] == expected  # all kept, same order
    assert BENCH in lines  # page 1: bench line survives (JJ. is not an author header)
    assert "P.S. JAYAPRAKASH ETC. ETC." in lines  # page 1 title block survives

    s = res.stats
    assert s["removed_margin_letter"] == 48  # 8 x 6 pages
    assert s["removed_page_number"] == 6
    assert s["removed_scr_header"] == 8  # page 1 + pages 2, 4, 6
    assert s["removed_author_header"] == 1  # page 5
    assert s["removed_repeated_parity"] == 3  # page 3: both title lines; page 5: line 1
    assert s.get("removed_repeated_global", 0) == 0  # prose repeats, but fails the shape guard


def test_bare_title_matches_title_with_author() -> None:
    # Page 3 has "JAYAPRAKASH ETC. ETC.", page 5 has it + "[M. R. SHAH, J.]": same repeat key.
    res = clean_pages(synthetic_doc(), CFG)
    assert TITLE_2 not in res.text.split("\n")


def test_page_authors_recorded_from_running_headers() -> None:
    res = clean_pages(synthetic_doc(), CFG)
    assert res.page_authors == [None, None, None, None, "M. R. SHAH", None]


def test_page_offsets_point_at_each_page_start() -> None:
    res = clean_pages(synthetic_doc(), CFG)
    assert len(res.page_offsets) == 6
    assert res.page_offsets[0] == 0
    assert res.page_offsets == sorted(res.page_offsets)
    for p in range(2, 7):
        assert res.text[res.page_offsets[p - 1]:].startswith(f"{p}. Paragraph text on page")


def test_image_page_becomes_empty_and_keeps_offsets_valid() -> None:
    pages = synthetic_doc()
    pages.insert(3, "\n".join([*LETTERS, "699"]))  # furniture only: the body was an image
    res = clean_pages(pages, CFG)
    assert res.stats["pages_empty_after"] == 1
    assert res.page_offsets[3] == res.page_offsets[4]  # empty page -> next page's start


@pytest.mark.parametrize(("index", "kept"), [(0, False), (15, True)], ids=["edge", "mid_page"])
def test_margin_letter_removed_only_in_edge_zone(index: int, kept: bool) -> None:
    lines = [f"line {i} of ordinary text." for i in range(30)]
    lines[index] = "A"  # e.g. a list label in the middle of a page must survive
    res = clean_one(*lines)
    assert ("A" in res.text.split("\n")) is kept


def test_two_page_doc_keeps_repeated_title() -> None:
    # Documented limitation: 2 pages = too little evidence for any repetition rule.
    res = clean_pages(["SOME TITLE v. OTHER\nfirst page text",
                       "SOME TITLE v. OTHER\nsecond page text"], CFG)
    assert res.text.count("SOME TITLE v. OTHER") == 2


def test_page1_citation_line_survives() -> None:
    # SCR_HEADER is anchored: only the bare "[2023] 11 S.C.R." header is furniture.
    res = clean_one("[2023] 11 S.C.R. 34 : 2023 INSC 675", "CASE DETAILS")
    assert "[2023] 11 S.C.R. 34 : 2023 INSC 675" in res.text


# ----------------------------------------------------------------------------- text repairs
def test_ligature_splits_rejoined_then_nfkc() -> None:
    res = clean_one("the oﬀ ence was ﬁ led and the ﬁ rst ﬂ oor")
    assert res.text == "the offence was filed and the first floor"
    assert res.stats["ligature_splits"] == 4


def test_control_chars_and_whitespace_normalised() -> None:
    res = clean_one("\x01 Page:\u00a0441   here\t now")  # control char, NBSP, runs of spaces
    assert res.text == "Page: 441 here now"
    assert res.stats["control_chars"] == 1


@pytest.mark.parametrize(
    ("lines", "expected", "stat"),
    [
        (["the money-", "laundering case"], "the money-laundering case", "hyphen_kept"),
        (["Section 357-", "A applies"], "Section 357-A applies", "hyphen_kept"),
        (["the notifi-", "cation dated", "this notification holds"],
         "the notification dated\nthis notification holds", "hyphen_dropped"),
        (["a charge-", "sheet filed", "the charge-sheet or chargesheet"],
         "a charge-sheet filed\nthe charge-sheet or chargesheet", "hyphen_kept"),
    ],
    ids=["compound", "section_number", "doc_uses_joined_form", "doc_uses_both_forms"],
)
def test_line_end_hyphens(lines: list[str], expected: str, stat: str) -> None:
    res = clean_one(*lines)
    assert res.text == expected
    assert res.stats[stat] == 1


def test_dash_after_space_is_not_a_line_break_hyphen() -> None:
    res = clean_one("Held: -", "next line")
    assert res.text == "Held: -\nnext line"


def test_hyphen_across_page_break_joins_after_furniture_removal() -> None:
    p1 = "\n".join([*LETTERS, "601", "the money-"])
    p2 = "\n".join([*LETTERS, "602", "SUPREME COURT REPORTS", "[2022] 16 S.C.R.",
                    "laundering case"])
    res = clean_pages([p1, p2], CFG)
    assert res.text == "the money-laundering case"
    assert res.page_offsets == [0, len(res.text)]  # page 2's only line merged into page 1


@pytest.mark.parametrize("number", ["12.", "35.2."])
def test_number_only_line_joins_next_line(number: str) -> None:
    res = clean_one(number, "The appellant was convicted.")
    assert res.text == f"{number} The appellant was convicted."
    assert res.stats["joined_number_lines"] == 1


# ----------------------------------------------------------------------------- body_start
@pytest.mark.parametrize(
    ("lines", "method", "first_body_line"),
    [
        (["HEADNOTE text", "The Judgment of the Court was delivered by", "X, J.", "1. Body"],
         "marker", "The Judgment of the Court was delivered by"),
        (["CASE DETAILS", "JUDGMENT / ORDER OF THE SUPREME COURT", "1. Body"],
         "marker", "JUDGMENT / ORDER OF THE SUPREME COURT"),
        (["headnote", "J U D G M E N T", "1. Body"], "heading", "J U D G M E N T"),
        (["headnote held point", "1. The appeal", "2. More"], "first_para", "1. The appeal"),
        (["an order without any marker"], "none", "an order without any marker"),
    ],
    ids=["delivered", "judgment_order", "heading", "first_para", "none"],
)
def test_body_start_tiers(lines: list[str], method: str, first_body_line: str) -> None:
    res = clean_one(*lines)
    assert res.body_start_method == method
    assert res.body.split("\n")[0] == first_body_line
    assert res.headnote + res.body == res.text  # splitting at body_start loses nothing


# ----------------------------------------------------------------------------- purity
def test_clean_is_pure_and_deterministic() -> None:
    pages = synthetic_doc()
    before = list(pages)
    assert clean_pages(pages, CFG) == clean_pages(pages, CFG)
    assert pages == before  # input not mutated


# ----------------------------------------------------------------------------- real fixtures
@pytest.mark.parametrize("entry", MANIFEST, ids=lambda e: e["categories"][0])
def test_every_fixture_cleans_without_residue(entry: dict[str, Any]) -> None:
    pages = fixture_pages(entry["categories"][0])
    res = clean_pages(pages, CFG)
    lines = res.text.split("\n")
    assert len(res.page_offsets) == len(pages) == len(res.page_authors)
    assert res.page_offsets == sorted(res.page_offsets)
    assert not LIGATURE.search(res.text)
    assert not CONTROL.search(res.text)
    assert "SUPREME COURT REPORTS" not in lines
    assert not any(SCR_HEADER_LINE.match(ln) for ln in lines)
    assert 0 <= res.body_start <= len(res.text)


def test_old_layout_fixture() -> None:
    res = clean_pages(fixture_pages("old_layout"), CFG)
    lines = res.text.split("\n")
    assert res.body_start_method == "marker"
    assert lines[res.text[: res.body_start].count("\n")] == (
        "The Judgment of the Court was delivered by"
    )
    assert any(ln.startswith("1. Feeling aggrieved") for ln in lines)
    assert TITLE_2 not in lines  # the leak fixed by repeat_key
    assert "M. R. SHAH" in res.page_authors


def test_opinion_restart_fixture_records_both_authors_in_order() -> None:
    authors = clean_pages(fixture_pages("opinion_restart"), CFG).page_authors
    named = [a for a in authors if a]
    assert set(named) == {"KRISHNA MURARI", "SANJAY KAROL"}
    assert named.index("KRISHNA MURARI") < named.index("SANJAY KAROL")


def test_low_text_fixture_page_15_is_empty() -> None:
    res = clean_pages(fixture_pages("low_text_pages"), CFG)
    assert res.page_offsets[14] == res.page_offsets[15]  # page 15 had only furniture
    assert res.stats["pages_empty_after"] >= 1


def test_new_layout_fixture_keeps_citation_and_splits_headnote() -> None:
    res = clean_pages(fixture_pages("new_layout"), CFG)
    assert "[2023] 11 S.C.R. 34 : 2023 INSC 675" in res.text
    assert res.body_start_method == "marker"
    assert "HEADNOTES" in res.headnote


def test_dehyphen_fixture_has_no_line_break_hyphens_left() -> None:
    res = clean_pages(fixture_pages("dehyphen_heavy"), CFG)
    assert res.stats["hyphen_kept"] + res.stats.get("hyphen_dropped", 0) >= 61  # Phase 2 count
    assert not re.search(r"[A-Za-z0-9]-\n[A-Za-z0-9]", res.text)
