"""Extract raw per-page text from the judgment PDFs inside the year tars.

One JSON per judgment -> <extracted_dir>/year=YYYY/<doc_id>.json. PDFs are read from the tars
in memory (never unpacked). Raw text only: cleaning is clean.py's job, so cleaning rules can change
without re-reading 1,871 PDFs.

Run from the repo root:
    uv run python -m lexsc.ingest.extract                     # years from settings
    uv run python -m lexsc.ingest.extract --years 2023 --force
    dev sample: add --raw-dir data/sample/raw --out-dir data/sample/interim/extracted
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import statistics
import sys
import tarfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from lexsc.config import settings
from lexsc.logging_setup import setup_logging

try:
    import pymupdf
except ImportError:  # older PyMuPDF releases only expose the legacy name
    import fitz as pymupdf

# Bump when the record format or extraction logic changes; then re-run with --force.
EXTRACTOR_VERSION = 1

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- run stats
@dataclass
class RunStats:
    """Counters for one run. processed = extracted OK (errors are counted separately)."""

    processed: int = 0
    skipped: int = 0
    ocr_flagged: int = 0
    low_text_docs: int = 0  # docs with at least one page below the OCR threshold
    errors: int = 0
    duplicates: int = 0  # same doc_id in two tars of one year: first one wins
    extract_ms: list[float] = field(default_factory=list)  # fresh list per instance

    def merge(self, other: RunStats) -> None:
        self.processed += other.processed
        self.skipped += other.skipped
        self.ocr_flagged += other.ocr_flagged
        self.low_text_docs += other.low_text_docs
        self.errors += other.errors
        self.duplicates += other.duplicates
        self.extract_ms.extend(other.extract_ms)

    def summary(self) -> str:
        p50 = statistics.median(self.extract_ms) if self.extract_ms else 0.0
        worst = max(self.extract_ms, default=0.0)
        return (
            f"processed {self.processed} | skipped {self.skipped} | "
            f"ocr_flagged {self.ocr_flagged} | low_text_docs {self.low_text_docs} | "
            f"errors {self.errors} | duplicates {self.duplicates} | "
            f"ms/pdf p50 {p50:.0f} max {worst:.0f}"
        )


# ----------------------------------------------------------------------------- small helpers
def doc_id_from_member(member_name: str, stem_suffix: str) -> str | None:
    """'.../2022_5_657_677_EN.pdf' -> '2022_5_657_677' (the join key). None if not a PDF."""
    name = PurePosixPath(member_name).name  # tar member names always use '/'
    if not name.lower().endswith(".pdf"):
        return None
    stem = name[:-4]
    return stem[: -len(stem_suffix)] if stem_suffix and stem.endswith(stem_suffix) else stem


def year_tars(raw_dir: Path, year: int, language: str) -> list[Path]:
    """Every tar of a year (glob *.tar: large years may be split into part-*.tar)."""
    folder = raw_dir / "tar" / f"year={year}" / language
    tars = sorted(folder.glob("*.tar"))
    if not tars:
        raise FileNotFoundError(f"No *.tar under {folder}")
    return tars


def output_path(out_dir: Path, year: int, doc_id: str) -> Path:
    return out_dir / f"year={year}" / f"{doc_id}.json"


def write_json_atomic(path: Path, record: dict[str, Any]) -> None:
    """tmp file + os.replace: an existing JSON is always complete, so 'skip if exists' is safe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- core (pure)
def extract_pages(data: bytes) -> list[str]:
    """PDF bytes -> one text string per page. Raises on unreadable/encrypted/empty PDFs."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("PDF is encrypted")
        # "text" = plain text in PyMuPDF's reading order (verified OK on this corpus, Phase 2)
        pages = [page.get_text("text") for page in doc]
    if not pages:
        raise ValueError("PDF has no pages")
    return pages


def build_record(
    data: bytes,
    *,
    doc_id: str,
    year: int,
    source_tar: str,
    member: str,
    ocr_threshold: int,
) -> dict[str, Any]:
    """PDF bytes + provenance -> the JSON record. No file I/O; never raises for a bad PDF."""
    record: dict[str, Any] = {
        "extractor_version": EXTRACTOR_VERSION,
        "doc_id": doc_id,
        "year": year,
        "source_tar": source_tar,  # relative to raw_dir, '/' separators
        "member": member,  # exact path inside the tar
        "sha256": hashlib.sha256(data).hexdigest(),  # fingerprint of the PDF bytes
        "size_bytes": len(data),
        "pymupdf_version": pymupdf.VersionBind,  # text can differ across PyMuPDF versions
        "extracted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "extract_ms": None,
        "error": None,
        "n_pages": 0,
        "chars_per_page": [],
        "avg_chars_per_page": 0.0,
        "low_text_pages": [],
        "needs_ocr": False,
        "pages": [],  # last on purpose: the big field goes at the end of the file
    }
    start = time.perf_counter()
    try:
        pages = extract_pages(data)
    except Exception as exc:  # one bad PDF must not stop a 1,871-PDF run
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    record["extract_ms"] = round((time.perf_counter() - start) * 1000, 1)

    # Per-page counts, not just the average: one image page can hide inside a good average
    # (2022_8_800_820 page 15 = 57 chars of page furniture, doc avg is far above 200).
    chars = [len(text.strip()) for text in pages]
    avg = sum(chars) / len(chars)
    record.update(
        n_pages=len(pages),
        chars_per_page=chars,
        avg_chars_per_page=round(avg, 1),
        low_text_pages=[i for i, c in enumerate(chars, start=1) if c < ocr_threshold],
        needs_ocr=avg < ocr_threshold,  # doc-level rule from the brief (threshold in config)
        pages=pages,
    )
    return record


# ----------------------------------------------------------------------------- tar loop (I/O)
def iter_tar_pdfs(
    raw_dir: Path, year: int, language: str, stem_suffix: str
) -> Iterator[tuple[str, tarfile.TarFile, tarfile.TarInfo, str]]:
    """Yield (source_tar, open tar, member, doc_id) for every PDF of a year, one at a time."""
    for tar_path in year_tars(raw_dir, year, language):
        source_tar = tar_path.relative_to(raw_dir).as_posix()
        # "r:" = uncompressed tar we can seek in: extractfile() reads one member directly
        with tarfile.open(tar_path, mode="r:") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                doc_id = doc_id_from_member(member.name, stem_suffix)
                if doc_id is not None:
                    yield source_tar, tf, member, doc_id


def extract_year(
    year: int,
    *,
    raw_dir: Path,
    out_dir: Path,
    language: str,
    stem_suffix: str,
    ocr_threshold: int,
    skip_existing: bool = True,
) -> RunStats:
    """Extract every PDF of one year. Keyword-only args: callers (and tests) pass config in."""
    stats = RunStats()
    seen: set[str] = set()
    for source_tar, tf, member, doc_id in iter_tar_pdfs(raw_dir, year, language, stem_suffix):
        if doc_id in seen:
            stats.duplicates += 1
            log.warning("duplicate doc_id, keeping the first",
                        extra={"doc_id": doc_id, "source_tar": source_tar})
            continue
        seen.add(doc_id)

        out_path = output_path(out_dir, year, doc_id)
        if skip_existing and out_path.exists():
            stats.skipped += 1  # decided BEFORE reading the PDF bytes -> re-runs are fast
            continue

        fobj = tf.extractfile(member)
        if fobj is None:  # not a regular file; iter_tar_pdfs already filters these
            continue
        with fobj:
            data = fobj.read()

        record = build_record(data, doc_id=doc_id, year=year, source_tar=source_tar,
                              member=member.name, ocr_threshold=ocr_threshold)
        write_json_atomic(out_path, record)  # error records are written too: visible + skipped

        if record["error"]:
            stats.errors += 1
            log.error("extract failed", extra={"doc_id": doc_id, "error": record["error"]})
        else:
            stats.processed += 1
            stats.ocr_flagged += record["needs_ocr"]
            stats.low_text_docs += bool(record["low_text_pages"])
            stats.extract_ms.append(record["extract_ms"])

        done = stats.processed + stats.errors
        if done % 100 == 0:
            log.info("year %d: %d PDFs extracted so far", year, done)
    return stats


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract raw per-page text from judgment PDFs.")
    parser.add_argument("--years", type=int, nargs="+", default=list(settings.data.years))
    parser.add_argument("--raw-dir", type=Path, default=Path(settings.data.raw_dir))
    parser.add_argument("--out-dir", type=Path, default=Path(settings.data.extracted_dir))
    parser.add_argument("--force", action="store_true", help="re-extract existing JSONs too")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8")  # Windows console (Phase 2 lesson)
    setup_logging(level=args.log_level, json_logs=settings.log.json_logs)

    raw_dir, out_dir = args.raw_dir.resolve(), args.out_dir.resolve()
    skip_existing = settings.extraction.skip_existing and not args.force
    total = RunStats()
    for year in args.years:
        t0 = time.perf_counter()
        stats = extract_year(
            year,
            raw_dir=raw_dir,
            out_dir=out_dir,
            language=settings.data.language,
            stem_suffix=settings.data.pdf_stem_suffix,
            ocr_threshold=settings.extraction.needs_ocr_chars_per_page,
            skip_existing=skip_existing,
        )
        print(f"{year}: {stats.summary()}  ({time.perf_counter() - t0:.1f}s)")
        total.merge(stats)
    if len(args.years) > 1:
        print(f"total: {total.summary()}")
    print(f"output: {out_dir}")
    return 0  # PDF errors are recorded in their JSON + counted above; they don't fail the run


if __name__ == "__main__":
    raise SystemExit(main())
