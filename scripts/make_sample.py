"""Build test fixtures and a reproducible dev sample from the real judgment tars.

Run from the repo root:
    uv run python scripts/make_sample.py suggest   [--years 2022 2023] [--max-kib 1500]
    uv run python scripts/make_sample.py fixtures
    uv run python scripts/make_sample.py devsample [--n 200] [--seed 42] [--force]

suggest   : inspection only. Profiles every PDF and prints fixture candidates per category.
fixtures  : copies the pinned FIXTURES PDFs to tests/fixtures/ and writes manifest.json.
devsample : writes data/sample/raw/ with the SAME layout as data/raw/ (one tar per year plus
            the matching metadata rows), so the pipeline runs on it by changing raw_dir only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import random
import re
import sys
import tarfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lexsc.config import settings

try:
    import pymupdf
except ImportError:  # older PyMuPDF releases only expose the legacy name
    import fitz as pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
MANIFEST_NAME = "manifest.json"
FIXTURE_BUDGET_MIB = 15  # warn above this: fixtures are committed to git

# category -> doc_id. Every id was checked against real output (`suggest` + follow-up checks).
FIXTURES: dict[str, str | None] = {
    "paren_numbered": "2022_5_657_677",  # paragraphs numbered "(1)"
    "unnumbered_order": "2022_2_819_819",  # 1-page unnumbered order -> token fallback
    "one_point_zero": "2022_1_182_196",  # paragraphs numbered "1.0."
    "old_layout": "2022_16_635_641",  # SCR: A..H margin letters, page no., running headers
    "new_layout": "2023_11_34_38",  # 2023: CASE DETAILS / HEADNOTES layout
    "quoted_numbered_list": "2023_10_913_916",  # body 1-4, quoted 1-6, body 5-10
    "low_text_pages": "2022_8_800_820",  # page 15 = furniture only (57 chars)
    "dehyphen_heavy": "2023_6_731_805",  # 61 [a-z]-\n[a-z] breaks, 704 KiB
    "opinion_restart": "2023_4_916_938",  # 1-45 (Murari J.), then 1-35+ (Karol J.)
}

MARGIN_LETTER = re.compile(r"^[A-H]$")  # SCR margin letters, one per line (Phase 2)


# ----------------------------------------------------------------------------- tar access
def tar_paths(raw_dir: Path, year: int) -> list[Path]:
    """All tars for a year. Glob *.tar, because large years may be split into part-*.tar."""
    folder = raw_dir / "tar" / f"year={year}" / settings.data.language
    paths = sorted(folder.glob("*.tar"))
    if not paths:
        raise FileNotFoundError(f"No *.tar under {folder}. Run scripts/download_data.ps1 first.")
    return paths


def doc_id_from_member(member_name: str) -> str | None:
    """'.../2022_5_657_677_EN.pdf' -> '2022_5_657_677' (the join key). None if not a PDF."""
    name = PurePosixPath(member_name).name  # tar member names always use '/'
    if not name.lower().endswith(".pdf"):
        return None
    stem = name[:-4]
    suffix = settings.data.pdf_stem_suffix
    return stem[: -len(suffix)] if suffix and stem.endswith(suffix) else stem


def iter_pdfs(
    raw_dir: Path, year: int
) -> Iterator[tuple[Path, tarfile.TarFile, tarfile.TarInfo, str]]:
    """Yield (tar_path, open tar, member, doc_id) for every PDF of a year. Nothing is unpacked."""
    for tar_path in tar_paths(raw_dir, year):
        # "r:" = uncompressed tar we can seek in, so extractfile() reads one member directly
        with tarfile.open(tar_path, mode="r:") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                doc_id = doc_id_from_member(member.name)
                if doc_id is not None:
                    yield tar_path, tf, member, doc_id


def read_member(tf: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    fobj = tf.extractfile(member)
    if fobj is None:  # only happens for non-regular members, which iter_pdfs filters out
        raise ValueError(f"{member.name} is not a regular file")
    with fobj:
        return fobj.read()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write to a temp file, then rename. A crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)  # atomic on the same volume, including on Windows


# ----------------------------------------------------------------------------- suggest
@dataclass
class Profile:
    doc_id: str
    year: int
    size_kib: float
    n_pages: int = 0
    min_chars: int = 0
    low_pages: int = 0
    margin_letters: int = 0
    numbered: int = 0  # lines matching the confirmed paragraph_regex
    para_ones: int = 0  # how many of them are numbered "1" (more than 1 hints at a restart)
    new_layout: bool = False
    error: str | None = None


def profile_pdf(data: bytes, doc_id: str, year: int) -> Profile:
    """Cheap per-PDF features, only used to SUGGEST fixtures. Not pipeline logic."""
    prof = Profile(doc_id, year, len(data) / 1024)
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            pages = [page.get_text("text") for page in doc]
    except Exception as exc:  # one broken PDF must not stop the scan
        prof.error = f"{type(exc).__name__}: {exc}"
        return prof

    para_re = re.compile(settings.data.paragraph_regex)
    low = settings.extraction.needs_ocr_chars_per_page
    chars = [len(text.strip()) for text in pages]
    lines = [ln.strip() for text in pages for ln in text.splitlines()]
    numbers = [m.group(1) for ln in lines if (m := para_re.match(ln))]
    full = "\n".join(pages)

    prof.n_pages = len(pages)
    prof.min_chars = min(chars, default=0)
    prof.low_pages = sum(c < low for c in chars)
    prof.margin_letters = sum(bool(MARGIN_LETTER.match(ln)) for ln in lines)
    prof.numbered = len(numbers)
    prof.para_ones = numbers.count("1")
    prof.new_layout = "CASE DETAILS" in full and "HEADNOTES" in full  # Phase 2 markers
    return prof


# Rough rules, on purpose: they shortlist candidates and YOU make the final pick.
CATEGORY_RULES: dict[str, Callable[[Profile], bool]] = {
    "old_layout": lambda p: (
        not p.new_layout and p.margin_letters >= p.n_pages and p.numbered >= 5 and p.para_ones == 1
    ),
    "new_layout": lambda p: p.new_layout and p.numbered >= 5 and p.para_ones == 1,
    "opinion_restart": lambda p: p.para_ones >= 2 and p.numbered >= 10,
    "low_text_pages": lambda p: p.low_pages >= 1 and p.n_pages >= 3,
}


def cmd_suggest(args: argparse.Namespace) -> None:
    profiles: list[Profile] = []
    too_big = 0
    for year in args.years:
        n_year = 0
        for _tar, tf, member, doc_id in iter_pdfs(args.raw_dir, year):
            n_year += 1
            # Pinned fixtures are always profiled so we can report their size.
            pinned = doc_id in FIXTURES.values()
            if member.size > args.max_kib * 1024 and not pinned:
                too_big += 1
                continue
            profiles.append(profile_pdf(read_member(tf, member), doc_id, year))
        print(f"scanned {year}: {n_year} PDFs")

    ok = [p for p in profiles if p.error is None]
    errors = [p for p in profiles if p.error is not None]
    print(f"profiled {len(profiles)} | over {args.max_kib:.0f} KiB skipped {too_big} | "
          f"errors {len(errors)}")

    header = f"{'doc_id':<22}{'KiB':>8}{'pages':>7}{'min_ch':>8}{'low':>5}" \
             f"{'margin':>8}{'paras':>7}{'ones':>6}"
    for category, rule in CATEGORY_RULES.items():
        hits = sorted((p for p in ok if rule(p)), key=lambda p: p.size_kib)  # small first
        print(f"\n== {category}: {len(hits)} candidates, smallest {args.top} ==")
        print(header)
        for p in hits[: args.top]:
            print(f"{p.doc_id:<22}{p.size_kib:>8.0f}{p.n_pages:>7}{p.min_chars:>8}"
                  f"{p.low_pages:>5}{p.margin_letters:>8}{p.numbered:>7}{p.para_ones:>6}")

    by_id = {p.doc_id: p for p in profiles}
    print("\n== pinned fixtures ==")
    for category, doc_id in FIXTURES.items():
        if doc_id is None:
            print(f"{category:<18} (not set: choose from the candidates above)")
        elif doc_id in by_id:
            p = by_id[doc_id]
            print(f"{category:<18} {doc_id:<22} {p.size_kib:>7.0f} KiB  {p.n_pages} pages"
                  f"{'  ERROR ' + p.error if p.error else ''}")
        else:
            print(f"{category:<18} {doc_id:<22} NOT FOUND in years {args.years}")


# ----------------------------------------------------------------------------- fixtures
def cmd_fixtures(args: argparse.Namespace) -> None:
    unset = [cat for cat, doc_id in FIXTURES.items() if doc_id is None]
    if unset:
        sys.exit(f"Set FIXTURES ids first (run `suggest`): {', '.join(unset)}")

    wanted: dict[str, list[str]] = {}  # doc_id -> categories (one PDF may cover several)
    for category, doc_id in FIXTURES.items():
        if doc_id is not None:
            wanted.setdefault(doc_id, []).append(category)

    entries: list[dict[str, object]] = []
    years = sorted({int(doc_id[:4]) for doc_id in wanted})  # names are YYYY_VOL_START_END
    for year in years:
        for tar_path, tf, member, doc_id in iter_pdfs(args.raw_dir, year):
            if doc_id not in wanted:
                continue
            data = read_member(tf, member)
            digest = sha256_hex(data)
            dest = FIXTURES_DIR / PurePosixPath(member.name).name  # keep the real "_EN.pdf" name
            if dest.exists() and sha256_hex(dest.read_bytes()) == digest:
                status = "unchanged"  # idempotent: identical bytes are already there
            else:
                atomic_write_bytes(dest, data)
                status = "written"
            entries.append({
                "doc_id": doc_id,
                "categories": wanted[doc_id],
                "filename": dest.name,
                "year": year,
                "source_tar": tar_path.relative_to(args.raw_dir).as_posix(),
                "sha256": digest,
                "size_bytes": len(data),
            })
            print(f"{status:<9} {dest.name:<28} {len(data) / 1024:>7.0f} KiB  "
                  f"{', '.join(wanted[doc_id])}")

    missing = sorted(set(wanted) - {str(e["doc_id"]) for e in entries})
    if missing:
        sys.exit(f"Not found in the tars: {', '.join(missing)}")

    entries.sort(key=lambda e: str(e["doc_id"]))
    manifest = {
        "source": "s3://indian-supreme-court-judgments (CC-BY-4.0)",
        "fixtures": entries,
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    atomic_write_bytes(FIXTURES_DIR / MANIFEST_NAME, text.encode("utf-8"))

    total_mib = sum(int(e["size_bytes"]) for e in entries) / 2**20
    print(f"\n{len(entries)} fixtures, {total_mib:.1f} MiB -> {FIXTURES_DIR}")
    if total_mib > FIXTURE_BUDGET_MIB:
        print(f"WARNING: over {FIXTURE_BUDGET_MIB} MiB. Pick smaller PDFs before committing.")


# ----------------------------------------------------------------------------- devsample
def cmd_devsample(args: argparse.Namespace) -> None:
    out_root: Path = args.out.resolve()
    language = settings.data.language
    base, rem = divmod(args.n, len(args.years))

    for i, year in enumerate(args.years):
        k = base + (1 if i < rem else 0)  # 200 over 2 years -> 100 + 100
        out_tar = out_root / "tar" / f"year={year}" / language / "sample.tar"
        out_meta = out_root / "metadata" / "parquet" / f"year={year}" / "metadata.parquet"
        if out_tar.exists() and out_meta.exists() and not args.force:
            print(f"skip {year}: sample exists (use --force to rebuild)")
            continue

        # One RNG per year: skipping 2022 must not change which PDFs 2023 gets.
        rng = random.Random(f"{args.seed}-{year}")
        candidates = sorted(
            (doc_id, tar_path, member.name)
            for tar_path, _tf, member, doc_id in iter_pdfs(args.raw_dir, year)
        )  # sort first: the sample depends only on seed + content, not on tar order
        chosen = sorted(rng.sample(candidates, min(k, len(candidates))))

        # Write the tar: open each source tar once, copy the chosen members in doc_id order.
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        tmp_tar = out_tar.with_name(out_tar.name + ".tmp")
        sources: dict[Path, tarfile.TarFile] = {}
        # ExitStack = a `with` that can hold a variable number of open tars (one per source
        # tar, opened lazily); every one of them is closed on exit, even after an exception.
        with contextlib.ExitStack() as stack, tarfile.open(tmp_tar, mode="w") as out:
            for _doc_id, tar_path, name in chosen:
                if tar_path not in sources:
                    sources[tar_path] = stack.enter_context(tarfile.open(tar_path, mode="r:"))
                src = sources[tar_path]
                member = src.getmember(name)
                data = read_member(src, member)
                info = tarfile.TarInfo(name)  # keep the original member path
                info.size = len(data)
                info.mtime = member.mtime  # copy the original mtime: identical bytes on rerun
                info.mode = 0o644
                out.addfile(info, io.BytesIO(data))
        os.replace(tmp_tar, out_tar)

        # Matching metadata rows, so Phase 4's join also works on the sample.
        ids = [doc_id for doc_id, _, _ in chosen]
        src_meta = args.raw_dir / "metadata" / "parquet" / f"year={year}" / "metadata.parquet"
        if src_meta.exists():
            table = pq.read_table(src_meta)
            key = settings.data.metadata_join_key
            subset = table.filter(pc.is_in(table[key], value_set=pa.array(ids)))
            out_meta.parent.mkdir(parents=True, exist_ok=True)
            tmp_meta = out_meta.with_name(out_meta.name + ".tmp")
            pq.write_table(subset, tmp_meta)
            os.replace(tmp_meta, out_meta)
            meta_note = f"metadata rows {subset.num_rows}/{len(ids)}"
        else:
            meta_note = f"WARNING: no metadata at {src_meta}"

        print(f"{year}: {len(chosen)} PDFs -> {out_tar.relative_to(out_root.parent.parent)} | "
              f"{meta_note}")


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console + Tee-Object (Phase 2 lesson)

    # Shared flags go AFTER the subcommand: `make_sample.py suggest --years 2023`
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--raw-dir", type=Path, default=Path(settings.data.raw_dir))
    common.add_argument("--years", type=int, nargs="+", default=list(settings.data.years))

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sug = sub.add_parser("suggest", parents=[common], help="print fixture candidates")
    p_sug.add_argument("--max-kib", type=float, default=1500, help="ignore bigger PDFs")
    p_sug.add_argument("--top", type=int, default=5)
    p_sug.set_defaults(func=cmd_suggest)

    p_fix = sub.add_parser("fixtures", parents=[common], help="copy pinned fixtures")
    p_fix.set_defaults(func=cmd_fixtures)

    p_dev = sub.add_parser("devsample", parents=[common], help="build data/sample/raw")
    p_dev.add_argument("--n", type=int, default=200)
    p_dev.add_argument("--seed", type=int, default=42)
    p_dev.add_argument("--out", type=Path,
                       default=Path(settings.data.raw_dir).parent / "sample" / "raw")
    p_dev.add_argument("--force", action="store_true")
    p_dev.set_defaults(func=cmd_devsample)

    args = parser.parse_args(argv)
    args.raw_dir = args.raw_dir.resolve()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
