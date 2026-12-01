"""Tests for lexsc.ingest.extract, on the real fixture PDFs and tiny tars built in tmp_path."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from lexsc.ingest.extract import (
    EXTRACTOR_VERSION,
    RunStats,
    build_record,
    doc_id_from_member,
    extract_year,
    output_path,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
MANIFEST: list[dict[str, Any]] = json.loads(
    (FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8")
)["fixtures"]

# Explicit values, NOT read from settings: config changes must not change what we test.
OCR_THRESHOLD = 200
YEAR = 2022
LANGUAGE = "english"
SUFFIX = "_EN"


# ----------------------------------------------------------------------------- helpers
def fixture_entry(category: str) -> dict[str, Any]:
    """Manifest entry by meaning ("low_text_pages"), not by hard-coded filename."""
    return next(e for e in MANIFEST if category in e["categories"])


def fixture_bytes(category: str) -> bytes:
    return (FIXTURES_DIR / fixture_entry(category)["filename"]).read_bytes()


def record_for(entry: dict[str, Any], *, ocr_threshold: int = OCR_THRESHOLD) -> dict[str, Any]:
    data = (FIXTURES_DIR / entry["filename"]).read_bytes()
    return build_record(
        data,
        doc_id=entry["doc_id"],
        year=entry["year"],
        source_tar=entry["source_tar"],
        member=entry["filename"],
        ocr_threshold=ocr_threshold,
    )


def make_tar(raw_dir: Path, tar_name: str, members: dict[str, bytes]) -> Path:
    """Build raw_dir/tar/year=YEAR/english/<tar_name>, the same layout as data/raw."""
    tar_path = raw_dir / "tar" / f"year={YEAR}" / LANGUAGE / tar_name
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, mode="w") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return tar_path


def run(raw_dir: Path, out_dir: Path, *, skip_existing: bool = True) -> RunStats:
    return extract_year(
        YEAR,
        raw_dir=raw_dir,
        out_dir=out_dir,
        language=LANGUAGE,
        stem_suffix=SUFFIX,
        ocr_threshold=OCR_THRESHOLD,
        skip_existing=skip_existing,
    )


BAD_ID = "9999_1_1_1"


@pytest.fixture
def small_tar(tmp_path: Path) -> tuple[Path, Path]:
    """A year tar with 2 real PDFs, 1 junk 'PDF' and 1 non-PDF member. Returns (raw, out)."""
    raw = tmp_path / "raw"
    make_tar(raw, "english.tar", {
        fixture_entry("old_layout")["filename"]: fixture_bytes("old_layout"),
        fixture_entry("unnumbered_order")["filename"]: fixture_bytes("unnumbered_order"),
        f"{BAD_ID}{SUFFIX}.pdf": b"definitely not a pdf",
        "README.txt": b"not a pdf, must be ignored",
    })
    return raw, tmp_path / "out"


# ----------------------------------------------------------------------------- doc_id
@pytest.mark.parametrize(
    ("member", "expected"),
    [
        ("2022_5_657_677_EN.pdf", "2022_5_657_677"),
        ("english/2022_5_657_677_EN.pdf", "2022_5_657_677"),  # folder prefix in the tar
        ("2022_5_657_677_EN.PDF", "2022_5_657_677"),  # extension case
        ("2022_5_657_677.pdf", "2022_5_657_677"),  # no suffix: stem kept
        ("README.txt", None),
        ("english/", None),
    ],
)
def test_doc_id_from_member(member: str, expected: str | None) -> None:
    assert doc_id_from_member(member, SUFFIX) == expected


def test_doc_id_from_member_empty_suffix_keeps_stem() -> None:
    assert doc_id_from_member("a_EN.pdf", "") == "a_EN"


# ----------------------------------------------------------------------------- build_record
@pytest.mark.parametrize("entry", MANIFEST, ids=lambda e: e["categories"][0])
def test_build_record_on_every_fixture(entry: dict[str, Any]) -> None:
    rec = record_for(entry)
    assert rec["error"] is None
    assert rec["sha256"] == entry["sha256"]  # checks fixture integrity AND our hashing
    assert rec["size_bytes"] == entry["size_bytes"]
    assert rec["doc_id"] == entry["doc_id"]
    assert rec["extractor_version"] == EXTRACTOR_VERSION
    assert rec["n_pages"] == len(rec["pages"]) == len(rec["chars_per_page"]) > 0
    assert rec["chars_per_page"] == [len(p.strip()) for p in rec["pages"]]
    assert rec["needs_ocr"] is False  # born-digital corpus: 0 flagged in Phase 2 + dev sample
    assert list(rec)[-1] == "pages"  # big field last, metadata readable at the top


def test_low_text_page_detected_but_doc_not_flagged() -> None:
    # 2022_8_800_820: page 15 is only page furniture (57 chars), the rest is normal text
    rec = record_for(fixture_entry("low_text_pages"))
    assert 15 in rec["low_text_pages"]
    assert rec["chars_per_page"][14] < OCR_THRESHOLD  # page 15 = index 14
    assert rec["needs_ocr"] is False  # one bad page doesn't sink a good average


def test_threshold_drives_both_flags() -> None:
    entry = fixture_entry("old_layout")
    high = record_for(entry, ocr_threshold=10**6)
    assert high["needs_ocr"] is True
    assert high["low_text_pages"] == list(range(1, high["n_pages"] + 1))  # 1-based pages
    low = record_for(entry, ocr_threshold=0)
    assert low["needs_ocr"] is False
    assert low["low_text_pages"] == []


@pytest.mark.parametrize(
    "data",
    [b"", b"%PDF-1.4\nthis is not a real pdf", b"\x00" * 64],
    ids=["empty", "fake_header", "zeros"],
)
def test_build_record_never_raises_on_bad_bytes(data: bytes) -> None:
    rec = build_record(
        data, doc_id="bad", year=YEAR, source_tar="t.tar", member="bad_EN.pdf",
        ocr_threshold=OCR_THRESHOLD,
    )
    assert rec["error"]  # e.g. "FileDataError: ..." or "ValueError: PDF has no pages"
    assert rec["n_pages"] == 0
    assert rec["pages"] == []
    assert rec["sha256"] == hashlib.sha256(data).hexdigest()  # provenance even on failure


# ----------------------------------------------------------------------------- extract_year
def test_extract_year_writes_one_json_per_pdf(small_tar: tuple[Path, Path]) -> None:
    raw, out = small_tar
    stats = run(raw, out)
    assert (stats.processed, stats.errors, stats.skipped) == (2, 1, 0)

    old = fixture_entry("old_layout")
    unnumbered = fixture_entry("unnumbered_order")
    written = sorted(p.name for p in (out / f"year={YEAR}").glob("*.json"))
    assert written == sorted([f"{old['doc_id']}.json", f"{unnumbered['doc_id']}.json",
                              f"{BAD_ID}.json"])  # README.txt ignored

    rec = json.loads(output_path(out, YEAR, old["doc_id"]).read_text(encoding="utf-8"))
    assert rec["source_tar"] == f"tar/year={YEAR}/{LANGUAGE}/english.tar"  # relative, '/'
    assert rec["member"] == old["filename"]
    assert rec["year"] == YEAR
    assert rec["sha256"] == old["sha256"]

    bad = json.loads(output_path(out, YEAR, BAD_ID).read_text(encoding="utf-8"))
    assert bad["error"]  # failure recorded on disk, run continued
    assert not list(out.rglob("*.tmp"))  # atomic writes leave no temp files


def test_rerun_skips_everything_and_rewrites_nothing(small_tar: tuple[Path, Path]) -> None:
    raw, out = small_tar
    run(raw, out)
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}

    stats = run(raw, out)
    assert (stats.processed, stats.errors, stats.skipped) == (0, 0, 3)
    after = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    assert after == before  # not one file touched: true idempotency, not just a counter


def test_skip_existing_false_reprocesses(small_tar: tuple[Path, Path]) -> None:
    raw, out = small_tar
    run(raw, out)
    stats = run(raw, out, skip_existing=False)  # what --force does
    assert (stats.processed, stats.errors, stats.skipped) == (2, 1, 0)


def test_duplicate_doc_id_across_tars_keeps_first(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    entry = fixture_entry("old_layout")
    data = fixture_bytes("old_layout")
    make_tar(raw, "part-1.tar", {entry["filename"]: data})  # split year, same PDF twice
    make_tar(raw, "part-2.tar", {entry["filename"]: data})

    stats = run(raw, tmp_path / "out")
    assert (stats.processed, stats.duplicates) == (1, 1)
    rec = json.loads(output_path(tmp_path / "out", YEAR, entry["doc_id"]).read_text("utf-8"))
    assert rec["source_tar"].endswith("part-1.tar")  # tars are sorted: first one wins


def test_missing_tars_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run(tmp_path / "raw", tmp_path / "out")


# ----------------------------------------------------------------------------- RunStats
def test_runstats_merge_and_summary() -> None:
    a = RunStats(processed=2, skipped=1, extract_ms=[10.0, 30.0])
    b = RunStats(processed=1, errors=1, extract_ms=[20.0])
    a.merge(b)
    assert (a.processed, a.skipped, a.errors) == (3, 1, 1)
    summary = a.summary()
    assert "processed 3" in summary
    assert "ms/pdf p50 20" in summary  # median of 10, 30, 20
