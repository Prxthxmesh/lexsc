"""Tests for lexsc.ingest.metadata.

Pure functions are tested on hand-written strings; load_metadata on tiny parquet files
written to tmp_path; bench parsing on the committed fixture PDFs.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest

from lexsc.ingest.metadata import (
    KEEP_COLUMNS,
    MAX_TITLE_CHARS,
    CaseMeta,
    _clean_value,
    build_case_meta,
    context_header,
    judges_agree,
    load_metadata,
    metadata_path,
    name_key,
    parse_bench_line,
    parse_date,
    short_title,
    split_judges,
    unmatched_rows,
)

FIXTURES = Path(__file__).parent / "fixtures"
FMT = "%d-%m-%Y"

ROW = {
    "path": "2022_1_182_196",
    "title": "THE RAJASTHAN MARUDHARA GRAMIN BANK (RMGB) & ANR. versus RAMESH CHANDRA "
    "MEENA & ANR.",
    "petitioner": "THE RAJASTHAN MARUDHARA GRAMIN BANK (RMGB) & ANR.",
    "respondent": "RAMESH CHANDRA MEENA & ANR.",
    "judge": "M.R. SHAH",
    "decision_date": "04-01-2022",
    "citation": "[2022] 1 S.C.R. 182",
    "case_id": "Civil Appeal No. 1 of 2022",
    "disposal_nature": "Appeal Allowed",
    "cnr": "SCIN010000012022",
    "scraped_at": "2025-01-01",
}
HEADNOTE = "THE RAJASTHAN BANK\nv.\nRAMESH\n(Civil Appeal No. 1 of 2022)\n" \
    "JANUARY 04, 2022\n[M. R. SHAH AND B. V. NAGARATHNA, JJ.]\nHEADNOTE text [Paras 3, 4]"


def meta(row=ROW, headnote=HEADNOTE, doc_id="2022_1_182_196") -> CaseMeta:
    return build_case_meta(doc_id, 2022, row, headnote, date_format=FMT)


# ------------------------------------------------------------------- value cleaning


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), (float("nan"), None), ("", None), ("   ", None),
     ("  A  B \n C ", "A B C"), (123, "123")],
)
def test_clean_value(value, expected):
    assert _clean_value(value) == expected


def test_clean_value_pandas_na():
    pd = pytest.importorskip("pandas")
    assert _clean_value(pd.NA) is None


def test_parse_date():
    assert parse_date("21-07-2022", FMT) == "2022-07-21"
    assert parse_date(" 04-01-2022 ", FMT) == "2022-01-04"
    assert parse_date("2022-07-21", FMT) is None  # wrong format -> None, not a crash
    assert parse_date("31-02-2022", FMT) is None  # impossible date
    assert parse_date(None, FMT) is None


# ------------------------------------------------------------------------- judges


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("M.R. SHAH", ("M.R. SHAH",)),
        ("D.Y. CHANDRACHUD, A.S. BOPANNA", ("D.Y. CHANDRACHUD", "A.S. BOPANNA")),
        ("M. R. SHAH AND M. M. SUNDRESH", ("M. R. SHAH", "M. M. SUNDRESH")),
        ("A & B", ("A", "B")),
        ("DR. DHANANJAYA Y CHANDRACHUD, CJI, J. B. PARDIWALA AND MANOJ MISRA",
         ("DR. DHANANJAYA Y CHANDRACHUD", "J. B. PARDIWALA", "MANOJ MISRA")),
        ("UDAY UMESH LALIT CJI, S. RAVINDRA BHAT AND SUDHANSHU DHULIA",
         ("UDAY UMESH LALIT", "S. RAVINDRA BHAT", "SUDHANSHU DHULIA")),
        ("", ()),
        (None, ()),
    ],
)
def test_split_judges(raw, expected):
    assert split_judges(raw) == expected


def test_parse_bench_line_two_judges():
    assert parse_bench_line(HEADNOTE) == ("M. R. SHAH", "B. V. NAGARATHNA")


def test_parse_bench_line_single_judge_and_cji():
    assert parse_bench_line("x\n[A. K. SIKRI, J.]\ny") == ("A. K. SIKRI",)
    assert parse_bench_line("[N. V. RAMANA, CJI.]") == ("N. V. RAMANA",)


def test_parse_bench_line_wrapped_over_two_lines():
    text = "[DR. DHANANJAYA Y CHANDRACHUD, CJI, J. B. PARDIWALA\nAND MANOJ MISRA, JJ.]"
    assert parse_bench_line(text) == (
        "DR. DHANANJAYA Y CHANDRACHUD", "J. B. PARDIWALA", "MANOJ MISRA"
    )


def test_parse_bench_line_ignores_other_brackets():
    text = "[2022] 1 S.C.R. 182\n[Paras 3, 4 and 12]\n[See: Section 9]\nno bench here"
    assert parse_bench_line(text) == ()


def test_parse_bench_line_first_match_wins():
    text = "[A. ONE AND B. TWO, JJ.]\nquoted later: [C. THREE, J.]"
    assert parse_bench_line(text) == ("A. ONE", "B. TWO")


def test_name_key_ignores_spacing_and_dots():
    assert name_key("M. R. SHAH") == name_key("M.R. SHAH") == name_key("m.r.  shah")
    assert name_key("M. R. SHAH") != name_key("M. M. SUNDRESH")


def test_judges_agree():
    assert judges_agree(meta()) is True  # "M.R. SHAH" in PDF bench "M. R. SHAH, ..."
    assert judges_agree(meta(row={**ROW, "judge": "X. Y. OTHER"})) is False
    assert judges_agree(meta(headnote="no bench")) is None  # source "metadata"
    assert judges_agree(meta(row={**ROW, "judge": None})) is None


# ------------------------------------------------------------------ build_case_meta


def test_build_matched_with_pdf_bench():
    m = meta()
    assert m.matched is True
    assert m.year == 2022
    assert m.decision_date == "2022-01-04"
    assert m.citation == "[2022] 1 S.C.R. 182"
    assert m.bench == ("M. R. SHAH", "B. V. NAGARATHNA")
    assert m.bench_source == "pdf"
    assert m.meta_judge == "M.R. SHAH"


def test_build_falls_back_to_metadata_bench():
    m = meta(headnote="ORDER without a bench line")
    assert m.bench == ("M.R. SHAH",)
    assert m.bench_source == "metadata"


def test_build_without_any_bench():
    m = meta(row={**ROW, "judge": None}, headnote="ORDER")
    assert m.bench == ()
    assert m.bench_source == "none"


def test_build_unmatched_doc_keeps_pdf_bench():
    m = meta(row=None, doc_id="2023_9_1_5")
    assert m.matched is False
    assert m.title is None and m.citation is None and m.decision_date is None
    assert m.bench == ("M. R. SHAH", "B. V. NAGARATHNA")
    assert m.bench_source == "pdf"


def test_build_normalises_missing_values():
    m = meta(row={**ROW, "cnr": float("nan"), "disposal_nature": "", "decision_date": "bad"})
    assert m.cnr is None and m.disposal_nature is None and m.decision_date is None


# ------------------------------------------------------------------------- header


def test_short_title():
    assert short_title("A & ORS. versus B") == "A & ORS. v. B"
    assert short_title("A VERSUS B") == "A v. B"
    long = short_title("X" * 500)
    assert len(long) == MAX_TITLE_CHARS and long.endswith("…")


def test_context_header_full():
    assert context_header(meta()) == (
        "THE RAJASTHAN MARUDHARA GRAMIN BANK (RMGB) & ANR. v. RAMESH CHANDRA MEENA & ANR., "
        "[2022] 1 S.C.R. 182 (decided 2022-01-04). Bench: M. R. SHAH, B. V. NAGARATHNA."
    )


def test_context_header_unmatched_fallback():
    m = meta(row=None, headnote="ORDER", doc_id="2023_9_1_5")
    assert context_header(m) == "Supreme Court judgment 2023_9_1_5."


def test_context_header_is_one_line():
    assert "\n" not in context_header(meta())


def test_payload_is_json_serialisable():
    payload = meta().payload()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["bench"] == ["M. R. SHAH", "B. V. NAGARATHNA"]
    assert payload["meta_matched"] is True
    assert "meta_judge" not in payload  # raw field stays out of the index payload


# ------------------------------------------------------------------------------- I/O


def test_metadata_path():
    assert metadata_path(Path("raw"), 2023) == Path(
        "raw/metadata/parquet/year=2023/metadata.parquet"
    )


def _write_parquet(tmp_path: Path, rows: list[dict]) -> Path:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    path = tmp_path / "metadata.parquet"
    pd.DataFrame(rows).astype("string").to_parquet(path)
    return path


def _row(path: str, **changes) -> dict:
    return {**ROW, "path": path, "raw_html": "<html>", "court": "SC", **changes}


def test_load_metadata_keeps_only_known_columns(tmp_path):
    path = _write_parquet(tmp_path, [_row("2022_1_182_196"), _row("2022_1_1_10")])
    rows = load_metadata(path)
    assert set(rows) == {"2022_1_182_196", "2022_1_1_10"}
    assert set(rows["2022_1_182_196"]) == set(KEEP_COLUMNS)  # raw_html, court dropped


def test_load_metadata_missing_values_become_none_in_meta(tmp_path):
    path = _write_parquet(tmp_path, [_row("2022_1_182_196", cnr=None, judge=None)])
    row = load_metadata(path)["2022_1_182_196"]
    m = build_case_meta("2022_1_182_196", 2022, row, "ORDER", date_format=FMT)
    assert m.cnr is None and m.meta_judge is None and m.bench_source == "none"


def test_load_metadata_rejects_duplicate_keys(tmp_path):
    path = _write_parquet(tmp_path, [_row("2022_1_1_10"), _row("2022_1_1_10")])
    with pytest.raises(ValueError, match="not unique"):
        load_metadata(path)


def test_load_metadata_rejects_missing_columns(tmp_path):
    row = _row("2022_1_1_10")
    del row["citation"]
    path = _write_parquet(tmp_path, [row])
    with pytest.raises(ValueError, match="citation"):
        load_metadata(path)


def test_unmatched_rows():
    meta_by_key = {"a": {}, "b": {}, "c": {}}
    assert unmatched_rows(meta_by_key, ["a", "c", "z"]) == ["b"]


# ------------------------------------------------------------------------- fixtures
# 2022_2_819_819 is one of the 32 docs with no PDF bench line (Phase 4 summary run).


@cache
def fixture_headnote(doc_id: str) -> str:
    import pymupdf

    from lexsc.ingest.clean import CleanConfig, clean_pages

    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    entry = next(f for f in manifest["fixtures"] if f["doc_id"] == doc_id)
    with pymupdf.open(FIXTURES / entry["filename"]) as pdf:
        pages = [page.get_text() for page in pdf]
    return clean_pages(pages, CleanConfig.from_settings()).headnote


@pytest.mark.parametrize(
    "doc_id",
    ["2022_5_657_677", "2022_1_182_196", "2022_16_635_641", "2023_11_34_38",
     "2023_10_913_916", "2022_8_800_820", "2023_6_731_805", "2023_4_916_938"],
)
def test_fixture_has_pdf_bench(doc_id):
    bench = parse_bench_line(fixture_headnote(doc_id))
    assert bench, f"no bench line in {doc_id}"
    assert all(2 <= len(name) <= 60 for name in bench)  # names, not swallowed text


def test_fixture_bench_contents():
    assert any("SHAH" in n for n in parse_bench_line(fixture_headnote("2022_1_182_196")))
    bench = {name_key(n) for n in parse_bench_line(fixture_headnote("2023_4_916_938"))}
    assert {name_key("KRISHNA MURARI"), name_key("SANJAY KAROL")} <= bench


def test_fixture_without_bench_line():
    assert parse_bench_line(fixture_headnote("2022_2_819_819")) == ()


def test_header_fits_budget_easily():
    # A worst-case title is capped, so even a long header leaves most of 400 tokens.
    m = meta(row={**ROW, "title": "WORD " * 300})
    assert len(context_header(m).split()) < 80
