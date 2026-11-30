"""Phase 2 data exploration for LexSC (inspection only; no pipeline code).

This script inspects the raw data and prints facts about it. Those facts go into
docs/DATA_REPORT.md and then into configs/settings.yaml (data.metadata_join_key,
data.paragraph_regex). It assumes no column names or JSON layout, because those
are the facts we are trying to find out.

Subcommands:
    meta   -> profile metadata/parquet/year=YYYY/metadata.parquet       (stage 1)
    index  -> profile tar/year=YYYY/english/*.index.json                (stage 1)
    stage1 -> meta + index
    tar    -> profile tar members: count, names, sizes, magic bytes     (stage 2)
    text   -> extract sample PDFs in memory: pages, chars/page, headers (stage 3)
    join   -> metadata.path <-> PDF filename: key rule, match rate, dupes   (stage 4)
    paras  -> paragraph-number regex candidates, coverage, false positives (stage 5)

Usage (from the repo root):
    uv run python scripts/explore_data.py stage1 --years 2022 2023
    uv run python scripts/explore_data.py meta --years 2022 --save
    uv run python scripts/explore_data.py tar --years 2022 2023 --save
    uv run python scripts/explore_data.py text --years 2022 2023 --n 20 --show 2 --save
    uv run python scripts/explore_data.py join --years 2022 2023 --save
    uv run python scripts/explore_data.py paras --years 2022 2023 --n 100 --save
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tarfile
import time
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

# WHY not `from lexsc.config import settings`: exploration *produces* the facts the
# config will hold (join key, paragraph regex). Keeping this script independent means
# it still runs while those config values are null or wrong.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "interim" / "explore"  # git-ignored (data/)

EXAMPLE_WIDTH = 60  # truncate example values so the tables fit a terminal
WIDE_DICT_KEYS = 15  # a dict with more keys than this is treated as a mapping (id -> record)


# --------------------------------------------------------------------------- helpers


def section(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def short(value: Any, width: int = EXAMPLE_WIDTH) -> str:
    text = repr(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def rel(path: Path) -> Path:
    """Show paths relative to the repo root so the output is short and has no username."""
    return path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path


def as_hashable(value: Any) -> Any:
    """Make any cell hashable so nunique()/duplicated() work.

    Parquet can store list/struct columns. pandas returns them as numpy arrays or
    dicts, which can't be hashed, so nunique() would raise TypeError on them.
    """
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)


def metadata_path(raw_dir: Path, year: int) -> Path:
    return raw_dir / "metadata" / "parquet" / f"year={year}" / "metadata.parquet"


def index_paths(raw_dir: Path, year: int) -> list[Path]:
    # Glob, don't hard-code english.index.json. Split years could have one index per
    # part tar (regional/ already uses part-*.tar).
    return sorted((raw_dir / "tar" / f"year={year}" / "english").glob("*.index.json"))


# --------------------------------------------------------------------------- metadata


def date_parse_rate(values: pd.Series) -> float:
    """Share of sampled string values that pandas can parse as a date (0..1)."""
    sample = values.head(200).astype(str)
    with warnings.catch_warnings():
        # pandas warns when it has to guess the format per element. Here we only
        # want a yes/no hint, so the warning is noise.
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) if len(sample) else 0.0


def profile_column(s: pd.Series) -> dict[str, Any]:
    n = len(s)
    non_null = s.dropna()
    keyed = non_null.map(as_hashable)
    n_unique = int(keyed.nunique())
    strings = non_null[non_null.map(lambda v: isinstance(v, str))]

    hints: list[str] = []
    if n and n_unique == n and len(non_null) == n:
        hints.append("UNIQUE")  # every row distinct + no nulls -> join-key candidate
    if len(strings):
        lowered = strings.str.lower()
        pdf_rate = float(lowered.str.contains(".pdf", regex=False).mean())
        path_rate = float(lowered.str.contains(r"[/\\]", regex=True).mean())
        if pdf_rate > 0:
            hints.append(f"pdf-like {pdf_rate:.0%}")
        if path_rate > 0:
            hints.append(f"path-like {path_rate:.0%}")
        # Only check for dates on short strings. Long text (titles, headnotes) is never a date.
        if strings.str.len().median() <= 40:
            rate = date_parse_rate(strings)
            if rate >= 0.8:
                hints.append(f"date-like {rate:.0%}")

    return {
        "column": s.name,
        "dtype": str(s.dtype),
        "py_types": dict(Counter(type(v).__name__ for v in non_null.head(1000))),
        "null_pct": round(100 * (n - len(non_null)) / n, 2) if n else 0.0,
        "empty_str_pct": round(100 * float((strings.str.strip() == "").sum()) / n, 2) if n else 0.0,
        "n_unique": n_unique,
        "max_len": int(strings.str.len().max()) if len(strings) else None,
        "hints": ", ".join(hints),
        "examples": [short(v) for v in keyed.drop_duplicates().head(3)],
    }


def profile_metadata_year(path: Path) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    # Read the Arrow schema from the file footer before loading the data. It keeps
    # the real types (e.g. timestamp vs string, list<string>) that pandas may convert.
    arrow_schema = {field.name: str(field.type) for field in pf.schema_arrow}
    df = pf.read().to_pandas()

    print(f"file        : {rel(path)}")
    print(f"size        : {human_bytes(path.stat().st_size)}")
    print(f"rows x cols : {len(df):,} x {df.shape[1]}  (row groups: {pf.metadata.num_row_groups})")

    print("\n-- Arrow schema (types as stored in the file) --")
    for name, typ in arrow_schema.items():
        print(f"  {name:<35} {typ}")

    profiles = [profile_column(df[c]) for c in df.columns]
    print("\n-- Column profile --")
    table = pd.DataFrame(profiles).drop(columns=["examples", "py_types"])
    print(table.to_string(index=False))

    print("\n-- Example values (3 distinct non-null per column) --")
    for p in profiles:
        print(f"  {p['column']:<35} {p['py_types']}")
        for ex in p["examples"]:
            print(f"      {ex}")

    # Fully duplicated rows would show up as duplicate chunks/citations later.
    n_dupes = int(df.map(as_hashable).duplicated().sum())
    print(f"\n-- Exact duplicate rows: {n_dupes:,}")

    print("\n-- 2 random sample rows (transposed) --")
    # to_string() ignores the display.max_colwidth option, so a 5 KB raw_html cell padded
    # every line to 10k characters. Pass the width to to_string() directly instead.
    print(df.sample(min(2, len(df)), random_state=42).T.to_string(max_colwidth=90))

    return {
        "path": str(path),
        "rows": len(df),
        "size_bytes": path.stat().st_size,
        "arrow_schema": arrow_schema,
        "columns": profiles,
        "duplicate_rows": n_dupes,
    }


def compare_schemas(per_year: dict[int, dict[str, str]]) -> None:
    """Show columns that are missing or typed differently across years.

    The pipeline will read every year with one code path, so any schema drift
    between years has to be known before we write metadata.py.
    """
    section("METADATA: schema consistency across years")
    if len(per_year) < 2:
        print("only one year loaded, nothing to compare")
        return
    all_cols = sorted(set().union(*(s.keys() for s in per_year.values())))
    drift = False
    for col in all_cols:
        types = {year: schema.get(col, "<missing>") for year, schema in per_year.items()}
        if len(set(types.values())) > 1:
            drift = True
            print(f"  {col:<35} {types}")
    if not drift:
        print(f"identical columns and types across {sorted(per_year)}")


def run_meta(raw_dir: Path, years: list[int]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    schemas: dict[int, dict[str, str]] = {}
    for year in years:
        section(f"METADATA year={year}")
        path = metadata_path(raw_dir, year)
        if not path.exists():
            print(f"MISSING: {path}\n  -> run scripts/download_data.ps1 for this year")
            continue
        results[str(year)] = profile_metadata_year(path)
        schemas[year] = results[str(year)]["arrow_schema"]
    compare_schemas(schemas)
    return results


# --------------------------------------------------------------------------- index.json


def describe(obj: Any, name: str = "<root>", depth: int = 0, max_depth: int = 5) -> Iterator[str]:
    """Yield an indented outline of an unknown JSON structure.

    A wide dict (many keys) is usually a mapping such as filename -> record, so we
    show a few sample keys and describe one value. A narrow dict is a record, so we
    describe each field. For a list we describe its first element.
    """
    pad = "  " * depth
    if depth > max_depth:
        yield f"{pad}{name}: ... (max depth)"
        return
    if isinstance(obj, dict):
        value_types = Counter(type(v).__name__ for v in obj.values())
        yield f"{pad}{name}: dict[{len(obj):,} keys] value types={dict(value_types)}"
        if len(obj) > WIDE_DICT_KEYS:
            keys = list(obj)
            yield f"{pad}  sample keys: {[k[:50] for k in keys[:5]]}"  # JSON keys are always str
            yield from describe(obj[keys[0]], f"[{short(keys[0], 40)}]", depth + 1, max_depth)
        else:
            for k, v in obj.items():
                yield from describe(v, str(k), depth + 1, max_depth)
    elif isinstance(obj, list):
        elem_types = Counter(type(v).__name__ for v in obj)
        yield f"{pad}{name}: list[{len(obj):,}] element types={dict(elem_types)}"
        if obj:
            yield from describe(obj[0], "[0]", depth + 1, max_depth)
    else:
        yield f"{pad}{name}: {type(obj).__name__} = {short(obj)}"


def walk_strings(obj: Any) -> Iterator[str]:
    """Yield every string in the JSON, both dict keys and leaf values."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_strings(v)
    elif isinstance(obj, str):
        yield obj


def profile_index_file(path: Path) -> dict[str, Any]:
    # Always pass encoding: on Windows the default is cp1252, and case names with
    # non-ASCII characters would decode wrongly or fail.
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    print(f"file : {rel(path)}")
    print(f"size : {human_bytes(path.stat().st_size)}")

    print("\n-- Structure outline --")
    outline = list(describe(data))
    for line in outline:
        print(line)

    # Hint for the join stage: how many PDF names does the index mention, and in what
    # form (bare name, path, with/without extension)?
    pdf_strings = [s for s in walk_strings(data) if s.lower().endswith(".pdf")]
    distinct = sorted(set(pdf_strings))
    print(f"\n-- Strings ending in .pdf: {len(pdf_strings):,} total, {len(distinct):,} distinct")
    for s in distinct[:5]:
        print(f"      {short(s, 90)}")

    print("\n-- Raw excerpt (first 1500 chars, pretty-printed) --")
    excerpt = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    print(excerpt[:1500] + ("\n..." if len(excerpt) > 1500 else ""))

    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "outline": outline,
        "pdf_strings_total": len(pdf_strings),
        "pdf_strings_distinct": len(distinct),
        "pdf_examples": distinct[:10],
    }


def run_index(raw_dir: Path, years: list[int]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for year in years:
        section(f"INDEX.JSON year={year}")
        paths = index_paths(raw_dir, year)
        if not paths:
            print(f"MISSING: no *.index.json under {raw_dir / 'tar' / f'year={year}' / 'english'}")
            continue
        results[str(year)] = [profile_index_file(p) for p in paths]
    return results


# --------------------------------------------------------------------------- tar


def name_shape(name: str) -> str:
    """Reduce a filename to its shape: digit runs -> '9', letter runs -> 'a'.

    '2022_10_123.pdf' -> '9_9_9.a'. Counting shapes shows the naming scheme(s) and
    any odd files in one small table, without guessing a regex up front.
    """
    out: list[str] = []
    for ch in name:
        token = "9" if ch.isdigit() else "a" if ch.isalpha() else ch
        if not out or out[-1] != token or token not in "9a":
            out.append(token)
    return "".join(out)


def tar_paths(raw_dir: Path, year: int) -> list[Path]:
    # Glob *.tar, same reason as index_paths: a large year could be split into part-*.tar.
    return sorted((raw_dir / "tar" / f"year={year}" / "english").glob("*.tar"))


def profile_tar(path: Path, index_strings: set[str], sample_n: int, seed: int) -> dict[str, Any]:
    # Mode "r:*" reads any compression (or none). We only read member headers and
    # a few bytes from each sampled member. Nothing is written to disk, which is the
    # same rule the real pipeline will follow ("read PDFs from tars in memory").
    with tarfile.open(path, "r:*") as tf:
        members = tf.getmembers()  # headers only; cheap even for a 400 MiB tar
        files = [m for m in members if m.isfile()]
        kinds = Counter("file" if m.isfile() else "dir" if m.isdir() else "other" for m in members)

        # Check magic bytes: is every member really a PDF? A file named .pdf can be an
        # HTML error page or empty. Real PDFs start with b"%PDF-".
        # Sample at random (seeded, so the output is reproducible) and always include
        # the 5 smallest files, since tiny files are the most likely to be broken.
        rng = random.Random(seed)
        by_size = sorted(files, key=lambda m: m.size)
        sample = {m.name: m for m in rng.sample(files, min(sample_n, len(files)))}
        sample.update({m.name: m for m in by_size[:5]})
        bad_magic: list[tuple[str, bytes]] = []
        for m in sample.values():
            fh = tf.extractfile(m)
            head = fh.read(5) if fh else b""
            if head != b"%PDF-":
                bad_magic.append((m.name, head))

    print(f"file    : {rel(path)}  ({human_bytes(path.stat().st_size)})")
    print(f"members : {dict(kinds)}")

    ext = Counter(PurePosixPath(m.name).suffix.lower() or "<none>" for m in files)
    print(f"ext     : {dict(ext.most_common(10))}")

    # Folders inside the tar. Tar member names always use '/', on Windows too.
    dirs = Counter(str(PurePosixPath(m.name).parent) for m in files)
    print(f"dirs    : {len(dirs)} distinct, top: {dirs.most_common(3)}")

    basenames = Counter(PurePosixPath(m.name).name for m in files)
    dup_basenames = {b: c for b, c in basenames.items() if c > 1}
    # If the same basename appears in two folders, we can't use the basename alone
    # as a document ID.
    print(f"dup basenames: {len(dup_basenames)}  e.g. {list(dup_basenames)[:3]}")

    print("\n-- Filename shapes (basename; 9=digits, a=letters) --")
    shapes: dict[str, list[str]] = {}
    for m in files:
        shapes.setdefault(name_shape(PurePosixPath(m.name).name), []).append(m.name)
    for shape, names in sorted(shapes.items(), key=lambda kv: -len(kv[1]))[:10]:
        print(f"  {len(names):>6,}  {shape:<30} e.g. {names[0]}")

    sizes = pd.Series([m.size for m in files], dtype="int64")
    q = sizes.quantile([0.0, 0.05, 0.5, 0.95, 1.0]) if len(sizes) else pd.Series(dtype="float64")
    print("\n-- Member size distribution --")
    if len(sizes):
        print(
            "  min {} | p5 {} | p50 {} | p95 {} | max {} | total {}".format(
                *(human_bytes(v) for v in q), human_bytes(sizes.sum())
            )
        )
        print("  smallest:", [(m.name, human_bytes(m.size)) for m in by_size[:5]])
        print("  largest :", [(m.name, human_bytes(m.size)) for m in by_size[-3:]])

    print(f"\n-- Magic-byte check on {len(sample)} members: {len(bad_magic)} not %PDF-")
    for name, head in bad_magic[:10]:
        print(f"      {name}  starts with {head!r}")

    # Compare with the .pdf strings found in index.json. This doesn't assume the index
    # layout: we compare every .pdf string in the index against the tar member names,
    # first as full paths and then as basenames.
    full = {m.name for m in files}
    base = set(basenames)
    idx_base = {PurePosixPath(s).name for s in index_strings}
    overlap = {
        "index_pdf_strings": len(index_strings),
        "match_full_path": len(full & index_strings),
        "match_basename": len(base & idx_base),
        "tar_not_in_index(basename)": len(base - idx_base),
        "index_not_in_tar(basename)": len(idx_base - base),
    }
    print(f"\n-- Tar vs index.json .pdf strings: {overlap}")

    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "member_kinds": dict(kinds),
        "extensions": dict(ext),
        "n_dirs": len(dirs),
        "dup_basenames": len(dup_basenames),
        "shapes": {s: {"count": len(n), "example": n[0]} for s, n in shapes.items()},
        "size_quantiles": q.to_dict(),
        "bad_magic": [(n, repr(h)) for n, h in bad_magic],
        "index_overlap": overlap,
    }


def load_index_pdf_strings(raw_dir: Path, year: int) -> set[str]:
    strings: set[str] = set()
    for p in index_paths(raw_dir, year):
        with p.open(encoding="utf-8") as f:
            strings.update(s for s in walk_strings(json.load(f)) if s.lower().endswith(".pdf"))
    return strings


def run_tar(raw_dir: Path, years: list[int], sample_n: int, seed: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for year in years:
        section(f"TAR year={year}")
        paths = tar_paths(raw_dir, year)
        if not paths:
            print(f"MISSING: no *.tar under {raw_dir / 'tar' / f'year={year}' / 'english'}")
            continue
        index_strings = load_index_pdf_strings(raw_dir, year)
        results[str(year)] = [profile_tar(p, index_strings, sample_n, seed) for p in paths]
    return results


# --------------------------------------------------------------------------- text

# Brief: flag a PDF as needs_ocr if avg chars/page < 200. The real value will live in
# settings.yaml (extraction section). Here it is a CLI flag, so we can see how many docs
# each threshold would flag before we commit to one.
DEFAULT_OCR_THRESHOLD = 200
DIGITS = re.compile(r"\d+")
HYPHEN_BREAK = re.compile(r"[a-z]-\n[a-z]")  # "judg-\nment": a word split across lines


def extract_pages(pdf_bytes: bytes) -> tuple[list[str], dict[str, Any]]:
    """Return per-page text plus PDF info. The only function that touches PyMuPDF.

    stream=... opens the PDF from bytes in memory. The file never touches disk,
    which is the same approach extract.py will use in Phase 3.
    """
    # PyMuPDF's import name changed from `fitz` to `pymupdf` (1.24.3+). Support both.
    try:
        import pymupdf
    except ImportError:  # pragma: no cover - older PyMuPDF
        import fitz as pymupdf  # type: ignore[no-redef]

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        info = {
            "encrypted": bool(doc.is_encrypted),
            # Which tool produced the PDF. If producers vary, text layout may vary too.
            "producer": (doc.metadata or {}).get("producer") or "",
        }
        # get_text("text") gives plain text in the PDF's own content order. If the
        # reading order looks scrambled, the fix is get_text(sort=True). Check that
        # against these samples before deciding.
        pages = [page.get_text("text") for page in doc]
    return pages, info


def norm_line(line: str) -> str:
    """Normalise a line for header/footer detection: trim spaces, digits -> '#'.

    'Page 3 of 12' and 'Page 4 of 12' both become 'Page # of #', so a running
    footer with a changing page number counts as one repeated line.
    """
    return DIGITS.sub("#", " ".join(line.split()))


def repeated_lines(pages: list[str], min_share: float = 0.5) -> list[tuple[str, int]]:
    """Lines (normalised) that appear on more than `min_share` of the pages.

    This previews the clean.py rule ("drop lines repeating on >50% of pages") on
    real data, so we can see what it would remove before we write it.
    """
    if len(pages) < 3:  # with 1–2 pages "repeats on >50% of pages" means nothing
        return []
    per_page = Counter()
    for text in pages:
        per_page.update({norm_line(ln) for ln in text.splitlines() if ln.strip()})
    cutoff = min_share * len(pages)
    return sorted(
        ((ln, c) for ln, c in per_page.items() if c > cutoff), key=lambda kv: (-kv[1], kv[0])
    )


def text_stats(pages: list[str], ocr_threshold: int) -> dict[str, Any]:
    chars = [len(p.strip()) for p in pages]
    n = len(pages)
    avg = sum(chars) / n if n else 0.0
    full = "\n".join(pages)
    return {
        "n_pages": n,
        "chars_total": sum(chars),
        "avg_chars_per_page": round(avg, 1),
        "min_page_chars": min(chars) if chars else 0,
        "empty_pages": sum(c < 20 for c in chars),  # blank or only a page number
        "needs_ocr": avg < ocr_threshold,
        "hyphen_breaks": len(HYPHEN_BREAK.findall(full)),
        "repeated_lines": repeated_lines(pages),
    }


def pick_text_sample(files: list[tarfile.TarInfo], n: int, seed: int) -> list[tarfile.TarInfo]:
    """The 2 smallest + the 2 largest + random members, up to n in total.

    The extremes are the most likely to be unusual: tiny ones may be scanned or
    nearly empty, huge ones may be long multi-part judgments.
    """
    by_size = sorted(files, key=lambda m: m.size)
    picked = {m.name: m for m in by_size[:2] + by_size[-2:]}
    rest = [m for m in files if m.name not in picked]
    rng = random.Random(seed)
    for m in rng.sample(rest, max(0, min(n - len(picked), len(rest)))):
        picked[m.name] = m
    return sorted(picked.values(), key=lambda m: m.size)


def profile_text_year(
    tar_path: Path, n: int, show: int, seed: int, ocr_threshold: int, text_dir: Path | None
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    shown = 0
    repeated_across = Counter()  # in how many docs each repeated line appears
    with tarfile.open(tar_path, "r:*") as tf:
        files = [m for m in tf.getmembers() if m.isfile()]
        for m in pick_text_sample(files, n, seed):
            fh = tf.extractfile(m)
            data = fh.read() if fh else b""
            t0 = time.perf_counter()
            try:
                pages, info = extract_pages(data)
            except Exception as exc:  # exploration: record any failure, keep going
                rows.append({"name": m.name, "error": f"{type(exc).__name__}: {exc}"})
                continue
            ms = (time.perf_counter() - t0) * 1000
            stats = text_stats(pages, ocr_threshold)
            repeated_across.update(ln for ln, _ in stats["repeated_lines"])
            rows.append(
                {"name": m.name, "size": m.size, "extract_ms": round(ms, 1), **info, **stats}
            )

            if text_dir is not None:
                # Save the full text with page markers, so you can open it in VS Code and
                # look at paragraph numbering yourself (that's what stage 5 needs).
                text_dir.mkdir(parents=True, exist_ok=True)
                marked = "".join(f"\n<<<PAGE {i}>>>\n{p}" for i, p in enumerate(pages, 1))
                (text_dir / f"{PurePosixPath(m.name).stem}.txt").write_text(marked, "utf-8")

            if shown < show:
                shown += 1
                print(f"\n-- Text preview: {m.name} ({stats['n_pages']} pages) --")
                print("   page 1, first 1500 chars:")
                print(pages[0][:1500] if pages else "<no pages>")
                if len(pages) > 1:
                    # The top of page 2 shows the running header, if there is one.
                    print("   page 2, first 300 chars:")
                    print(pages[1][:300])

    ok = [r for r in rows if "error" not in r]
    print(f"\n-- Per-document stats ({len(ok)} ok, {len(rows) - len(ok)} errors) --")
    if ok:
        cols = ["name", "size", "n_pages", "avg_chars_per_page", "min_page_chars",
                "empty_pages", "needs_ocr", "hyphen_breaks", "extract_ms", "encrypted"]  # fmt: skip
        print(pd.DataFrame(ok)[cols].to_string(index=False))
        df = pd.DataFrame(ok)
        print("\n-- Summary --")
        print(f"  pages      : p50 {df.n_pages.median():.0f} | max {df.n_pages.max()}")
        print(f"  chars/page : p5 {df.avg_chars_per_page.quantile(0.05):.0f} | "
              f"p50 {df.avg_chars_per_page.median():.0f}")  # fmt: skip
        print(f"  needs_ocr  : {int(df.needs_ocr.sum())}/{len(df)} (threshold {ocr_threshold})")
        print(f"  encrypted  : {int(df.encrypted.sum())}/{len(df)}")
        print(f"  producers  : {dict(Counter(df.producer).most_common(5))}")
        print(f"  extract ms : p50 {df.extract_ms.median():.0f} | max {df.extract_ms.max():.0f}")
    for r in rows:
        if "error" in r:
            print(f"  ERROR {r['name']}: {r['error']}")

    print("\n-- Lines repeating on >50% of a doc's pages (digits -> #), by # docs --")
    for line, docs in repeated_across.most_common(15):
        print(f"  {docs:>3} docs  {short(line, 80)}")

    return {"tar": str(tar_path), "docs": rows, "repeated_across": dict(repeated_across)}


def run_text(
    raw_dir: Path, years: list[int], n: int, show: int, seed: int, ocr_threshold: int, save: bool
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for year in years:
        section(f"TEXT year={year}")
        paths = tar_paths(raw_dir, year)
        if not paths:
            print(f"MISSING: no *.tar under {raw_dir / 'tar' / f'year={year}' / 'english'}")
            continue
        text_dir = DEFAULT_OUT_DIR / "text" / f"year={year}" if save else None
        results[str(year)] = [
            profile_text_year(p, n, show, seed, ocr_threshold, text_dir) for p in paths
        ]
    return results


# --------------------------------------------------------------------------- join

# Shapes seen in stages 1–3. Here we only use them to measure, never to assume:
# every rate below is computed on every row.
PATH_SHAPE = re.compile(r"^\d{4}_\d+_\d+_\d+$")  # 2022_15_1066_1116 (year_vol_start_end)
CITATION_SHAPE = re.compile(r"^\[(\d{4})\]\s+(\d+)\s+S\.C\.R\.\s+(\d+)$")  # [2022] 15 S.C.R. 1066
CASE_ID_SHAPE = re.compile(r"^\d{4} INSC \d+$")  # 2022 INSC 737
DATE_FORMAT = "%d-%m-%Y"  # 21-07-2022; explicit, so 04-01-2022 can't become 1 April

# Candidate rules for turning a PDF stem into the metadata key. We measure each one
# and use the best, so the chosen rule is backed by numbers.
KEY_CANDIDATES: dict[str, Any] = {
    "path == stem": lambda stem: stem,
    "path == stem minus trailing _EN": lambda stem: re.sub(r"_EN$", "", stem),
}


def load_metadata(raw_dir: Path, year: int) -> pd.DataFrame | None:
    path = metadata_path(raw_dir, year)
    return pd.read_parquet(path) if path.exists() else None


def tar_stems(raw_dir: Path, year: int) -> list[str]:
    stems: list[str] = []
    for tar_path in tar_paths(raw_dir, year):
        with tarfile.open(tar_path, "r:*") as tf:
            stems += [PurePosixPath(m.name).stem for m in tf.getmembers() if m.isfile()]
    return stems


def citation_key(citation: str) -> str | None:
    """'[2022] 15 S.C.R. 1066' -> '2022_15_1066' (year_vol_startpage), else None."""
    m = CITATION_SHAPE.match(" ".join(str(citation).split()))
    return "_".join(m.groups()) if m else None


def choose_key(meta_paths: pd.Series, stems: list[str]) -> tuple[str, dict[str, Any]]:
    scores: dict[str, Any] = {}
    for name, fn in KEY_CANDIDATES.items():
        pdf_keys = {fn(s) for s in stems}
        scores[name] = {
            "meta_matched": int(meta_paths.isin(pdf_keys).sum()),
            "pdf_matched": len(pdf_keys & set(meta_paths)),
        }
    best = max(scores, key=lambda k: scores[k]["meta_matched"])
    return best, scores


def split_path(path: str) -> tuple[int, int, int, int] | None:
    if not PATH_SHAPE.match(path):
        return None
    y, vol, start, end = (int(x) for x in path.split("_"))
    return y, vol, start, end


def consecutive(paths: list[str]) -> bool:
    """True if the page ranges follow on from each other in one volume (1–381, 382–726)."""
    parts = sorted(p for p in (split_path(x) for x in paths) if p)
    if len(parts) != len(paths) or len(parts) < 2:
        return False
    return all(b[1] == a[1] and b[2] == a[3] + 1 for a, b in zip(parts, parts[1:], strict=False))


def profile_join_year(meta: pd.DataFrame, stems: list[str], year: int) -> dict[str, Any]:
    meta = meta.copy()
    meta["path"] = meta["path"].astype(str).str.strip()

    # 1. Which key rule matches best?
    best, scores = choose_key(meta["path"], stems)
    print("-- Key candidates (metadata.path vs PDF filename stem) --")
    for name, s in scores.items():
        mark = "  <- best" if name == best else ""
        print(f"  {name:<34} meta {s['meta_matched']:>5}/{len(meta)} | "
              f"pdf {s['pdf_matched']:>5}/{len(stems)}{mark}")  # fmt: skip

    to_key = KEY_CANDIDATES[best]
    pdf_by_key = {to_key(s): s for s in stems}
    meta["matched"] = meta["path"].isin(pdf_by_key)
    unmatched_pdfs = sorted(set(pdf_by_key) - set(meta["path"]))
    rate = 100 * meta["matched"].mean() if len(meta) else 0.0
    pdf_rate = 100 * (len(pdf_by_key) - len(unmatched_pdfs)) / len(pdf_by_key) if stems else 0.0
    print(f"\n-- Match rate: metadata rows {rate:.2f}% | PDFs {pdf_rate:.2f}%")

    show_cols = [c for c in ("path", "citation", "case_id", "decision_date", "title") if c in meta]
    unmatched_meta = meta.loc[~meta["matched"], show_cols]
    print(f"\n-- Metadata rows with no PDF: {len(unmatched_meta)}")
    if len(unmatched_meta):
        print(unmatched_meta.to_string(index=False, max_colwidth=60))
    print(f"\n-- PDFs with no metadata row: {len(unmatched_pdfs)}  {unmatched_pdfs[:10]}")

    # 2. Odd path values (stage 1: 2023 path max_len 20 vs normal 17).
    odd = meta.loc[~meta["path"].str.match(PATH_SHAPE.pattern), show_cols]
    print(f"\n-- path values not shaped YYYY_VOL_START_END: {len(odd)}")
    if len(odd):
        print(odd.to_string(index=False, max_colwidth=60))

    # 3. Cross-check: does `citation` say the same year/volume/start page as `path`?
    # Two independent fields agreeing is evidence that `path` is reliable.
    cit = meta["citation"].map(citation_key)
    path_prefix = meta["path"].map(lambda p: "_".join(p.split("_")[:3]))
    agree = cit == path_prefix
    print(f"\n-- citation vs path (year_vol_start): {int(agree.sum())}/{len(meta)} agree, "
          f"{int(cit.isna().sum())} citations unparseable")  # fmt: skip
    if (~agree).any():
        print(meta.loc[~agree, ["path", "citation"]].head(10).to_string(index=False))

    # 4. Duplicate neutral citations (stage 1: case_id not unique). Hypothesis: one
    # judgment split into consecutive SCR page ranges, so the PDFs follow on.
    case_ok = meta["case_id"].astype(str).str.match(CASE_ID_SHAPE.pattern)
    print(f"\n-- case_id shaped 'YYYY INSC N': {int(case_ok.sum())}/{len(meta)}")
    dup_groups = [g for _, g in meta.groupby("case_id") if len(g) > 1]
    n_consec = sum(consecutive(g["path"].tolist()) for g in dup_groups)
    print(f"-- Duplicate case_id groups: {len(dup_groups)} "
          f"({n_consec} with consecutive page ranges)")  # fmt: skip
    dup_cols = [c for c in ("case_id", "path", "decision_date", "judge", "title") if c in meta]
    for g in dup_groups[:8]:
        tag = "consecutive" if consecutive(g["path"].tolist()) else "NOT consecutive"
        print(f"\n   [{tag}]")
        print(g[dup_cols].to_string(index=False, max_colwidth=50))

    # 5. Dates and year semantics. The folder year is the SCR *report* year. A case
    # decided in Dec 2021 can be reported in 2022. If that happens, the year filter
    # has to say which year it means.
    dates = pd.to_datetime(meta["decision_date"], format=DATE_FORMAT, errors="coerce")
    bad_dates = int(dates.isna().sum())
    # dates.notna(): NaT != year is True, so without it unparseable dates would also be
    # counted as off-year. Those are already reported separately as bad_dates.
    off_year = meta.loc[dates.notna() & (dates.dt.year != year), ["path", "decision_date"]]
    meta_year_off = int((meta["year"].astype(str) != str(year)).sum()) if "year" in meta else -1
    print(f"\n-- decision_date unparseable with {DATE_FORMAT!r}: {bad_dates}")
    print(f"-- decision year != folder year {year}: {len(off_year)}  "
          f"(metadata.year != folder year: {meta_year_off})")  # fmt: skip
    if len(off_year):
        print(off_year.head(10).to_string(index=False))
    if dates.notna().any():
        print(f"-- decision_date range: {dates.min():%Y-%m-%d} .. {dates.max():%Y-%m-%d}")

    return {
        "best_key_rule": best,
        "key_scores": scores,
        "meta_rows": len(meta),
        "pdfs": len(stems),
        "meta_match_pct": round(rate, 3),
        "pdf_match_pct": round(pdf_rate, 3),
        "unmatched_meta": unmatched_meta.to_dict("records"),
        "unmatched_pdfs": unmatched_pdfs,
        "odd_paths": odd.to_dict("records"),
        "citation_path_agree": int(agree.sum()),
        "dup_case_id_groups": [g["path"].tolist() for g in dup_groups],
        "dup_groups_consecutive": n_consec,
        "bad_dates": bad_dates,
        "decision_year_off": off_year.to_dict("records"),
    }


def run_join(raw_dir: Path, years: list[int]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for year in years:
        section(f"JOIN year={year}")
        meta = load_metadata(raw_dir, year)
        stems = tar_stems(raw_dir, year)
        if meta is None or not stems:
            print(f"MISSING: metadata={'ok' if meta is not None else 'missing'}, "
                  f"pdfs={len(stems)}")  # fmt: skip
            continue
        results[str(year)] = profile_join_year(meta, stems, year)
    return results


# --------------------------------------------------------------------------- paras

# Regex candidates for "this line starts a numbered paragraph". Each is measured on
# real text below, and we keep the best. Every one is anchored at the start of a line
# (^) and allows 1–3 digits only, so years like "2291 of 2011." can never match.
PARA_CANDIDATES: dict[str, re.Pattern[str]] = {
    "num_dot_space": re.compile(r"^(\d{1,3})\.\s+\S"),  # "1. Feeling aggrieved"
    # Run 2 found judgments numbered "1.0. Feeling ...", "2.0. ..." (sub-paras are 1.1, 1.2).
    "num_dot_space_or_0": re.compile(r"^(\d{1,3})(?:\.0)?\.\s+\S"),  # "1. X" or "1.0. X"
    "num_dot_alone": re.compile(r"^(\d{1,3})\.$"),  # "1." alone; text on the next line
    "num_paren": re.compile(r"^\(?(\d{1,3})\)\s"),  # "(1) " or "1) " style
    # Run 2 found judgments numbered "1 The interpretation ..." (no dot). Risky as a primary,
    # because footnotes look like "11 Hereinafter ...". Measured here as a fallback only.
    "num_space_cap": re.compile(r"^(\d{1,3})\s+[A-Z\"“‘(]"),
}
# Per-doc strategy to measure: use the first of these that finds >= MIN_NUMBERED paras.
FALLBACK_ORDER = ["num_dot_space_or_0", "num_paren", "num_space_cap"]
SUBPARA = re.compile(r"^(\d{1,3})\.(\d{1,2})\.?\s")  # "4.1 " sub-paragraphs: counted only
# Where the court's own text starts (stage 3). Anything before this is SCR editorial
# material (headnotes, counsel) whose numbered lists aren't judgment paragraphs.
# Run 2 hints showed: plural "The Judgments of the Court were delivered by", "The
# following Judgment of the Court was delivered :" (no "by"), and bare heading lines
# "ORDER" / "O R D E R" / "JUDGMENT" / "JUDGEMENT". Tiers are tried in order: phrase
# markers first, because a heading line is a weaker signal.
BODY_MARKERS: dict[str, re.Pattern[str]] = {
    "delivered": re.compile(r"\bof the Court (?:was|were) delivered\b", re.IGNORECASE),
    "judgment_order_of_sc": re.compile(r"JUDGMENT\s*/\s*ORDER OF THE SUPREME COURT"),
}
# Whole line, upper case only: lowercase "order dated ..." in prose must not match.
HEADING_MARKER = re.compile(r"^(?:J\s*U\s*D\s*G\s*E?\s*M\s*E\s*N\s*T|O\s*R\s*D\s*E\s*R)$")
FIRST_PARA = re.compile(r"^1(?:\.0)?\.\s+\S")  # last resort: body starts at the first "1."
HEADNOTE_PARA_REF = re.compile(r"\[\s*Paras?\s[^\]]{1,40}\]")  # "[Paras 16 and 17]"
# For docs where no BODY_MARKER matched: lines that look like other ways a judgment's
# text can start, so we can find the missing marker(s) instead of guessing them.
MARKER_HINT = re.compile(
    r"deliver|^(?:J\s*U\s*D\s*G\s*(?:E\s*)?M\s*E\s*N\s*T|O\s*R\s*D\s*E\s*R)\b", re.IGNORECASE
)
MIN_NUMBERED = 3  # a doc counts as "numbered" with >= this many in-sequence paragraphs
JUMP_TOLERANCE = 3  # expected 5, saw 7: accept, count 1 jump (we probably missed "6.")


def body_start(lines: list[str]) -> tuple[int, str | None]:
    """Index of the first line of the court's text, and which marker found it."""
    for i, line in enumerate(lines):
        for name, pattern in BODY_MARKERS.items():
            if pattern.search(line):
                return i + 1, name
    for i, line in enumerate(lines):
        if HEADING_MARKER.match(line):
            return i + 1, "heading_line"
    for i, line in enumerate(lines):
        if FIRST_PARA.match(line):
            return i, "first_para_1"  # i, not i + 1: the "1." line is part of the body
    return 0, None  # nothing found: analyse the whole text and report the doc


def sequence_stats(nums: list[int]) -> dict[str, Any]:
    """Follow the 1, 2, 3, ... sequence through the matched numbers.

    - in_seq: the number we expected next (or a small jump ahead): a real paragraph
    - restart: back to 1 after reaching > 1, usually a separate opinion that starts
      its own numbering. That matters, because "para 5" then exists twice in one doc.
    - jump: we skipped ahead a little, so the regex probably missed a paragraph
    - out_of_seq: anything else, e.g. numbered items in a quoted judgment or a
      numbered list. These are the false positives.
    """
    expected, in_seq, restarts, jumps = 1, 0, 0, 0
    out_of_seq: list[int] = []
    for i, n in enumerate(nums):
        if n == expected:
            in_seq, expected = in_seq + 1, n + 1
        elif n == 1 and expected > 2:
            in_seq, restarts, expected = in_seq + 1, restarts + 1, 2
        elif expected < n <= expected + JUMP_TOLERANCE:
            in_seq, jumps, expected = in_seq + 1, jumps + n - expected, n + 1
        else:
            out_of_seq.append(i)
    return {
        "in_seq": in_seq,
        "restarts": restarts,
        "jumps": jumps,
        "out_of_seq": out_of_seq,
        "last": expected - 1,
    }


def analyse_paras(name: str, pages: list[str]) -> dict[str, Any]:
    lines = [ln.strip() for p in pages for ln in p.splitlines()]
    start, marker = body_start(lines)
    body = lines[start:]
    doc: dict[str, Any] = {
        "name": name,
        "n_pages": len(pages),
        "marker": marker,
        "body_lines": len(body),
        "subparas": sum(bool(SUBPARA.match(ln)) for ln in body),
        "headnote_para_refs": len(HEADNOTE_PARA_REF.findall("\n".join(lines[:start]))),
        "candidates": {},
        "marker_hints": (
            [ln for ln in lines if MARKER_HINT.search(ln)][:4] if marker is None else []
        ),
    }
    for cname, pattern in PARA_CANDIDATES.items():
        hits = [(i, int(m.group(1))) for i, ln in enumerate(body) if (m := pattern.match(ln))]
        stats = sequence_stats([n for _, n in hits])
        stats["matches"] = len(hits)
        # Keep the offending lines themselves, so we can read the false positives.
        stats["fp_lines"] = [body[hits[k][0]] for k in stats.pop("out_of_seq")]
        doc["candidates"][cname] = stats
    doc["_body"] = body  # used for the preview only; removed before saving
    return doc


def summarise_candidates(docs: list[dict[str, Any]]) -> tuple[str, pd.DataFrame]:
    rows = []
    for cname in PARA_CANDIDATES:
        stats = [d["candidates"][cname] for d in docs]
        in_seq = sum(s["in_seq"] for s in stats)
        fps = sum(len(s["fp_lines"]) for s in stats)
        rows.append(
            {
                "candidate": cname,
                "docs_numbered_%": round(
                    100 * sum(s["in_seq"] >= MIN_NUMBERED for s in stats) / len(docs), 1
                ),
                "paras_in_seq": in_seq,
                "false_pos": fps,
                "precision_%": round(100 * in_seq / (in_seq + fps), 1) if in_seq + fps else 0.0,
                "jumps(missed)": sum(s["jumps"] for s in stats),
                "docs_w_restart": sum(s["restarts"] > 0 for s in stats),
            }
        )
    table = pd.DataFrame(rows)
    # Best = covers the most docs; ties broken by precision.
    best = table.sort_values(["docs_numbered_%", "precision_%"], ascending=False).iloc[0]
    return str(best["candidate"]), table


def preview_body(doc: dict[str, Any], pattern: re.Pattern[str], n_lines: int = 40) -> None:
    """Print ~40 lines from the middle of the body. '>>' marks a paragraph-start match."""
    body = doc["_body"]
    mid = max(0, len(body) // 2 - n_lines // 2)
    print(f"\n-- Mid-body preview: {doc['name']} (lines {mid}..{mid + n_lines}) --")
    for i, line in enumerate(body[mid : mid + n_lines], start=mid):
        flag = ">>" if pattern.match(line) else "  "
        print(f"{flag} {i:>5} | {short(line, 110)[1:-1]}")


def run_paras(raw_dir: Path, years: list[int], n: int, show: int, seed: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for year in years:
        section(f"PARAS year={year}")
        paths = tar_paths(raw_dir, year)
        if not paths:
            print(f"MISSING: no *.tar under {raw_dir / 'tar' / f'year={year}' / 'english'}")
            continue

        docs: list[dict[str, Any]] = []
        errors: list[str] = []
        for tar_path in paths:
            with tarfile.open(tar_path, "r:*") as tf:
                files = [m for m in tf.getmembers() if m.isfile()]
                # n <= 0 means every PDF. A random seeded sample is the default, because
                # all ~1,000 PDFs take about a minute.
                chosen = files if n <= 0 else random.Random(seed).sample(files, min(n, len(files)))
                for m in chosen:
                    fh = tf.extractfile(m)
                    try:
                        pages, _ = extract_pages(fh.read() if fh else b"")
                    except Exception as exc:  # exploration: record any failure, keep going
                        errors.append(f"{m.name}: {type(exc).__name__}: {exc}")
                        continue
                    docs.append(analyse_paras(m.name, pages))
        if not docs:
            print("no documents analysed")
            continue

        markers = Counter(d["marker"] or "<none>" for d in docs)
        print(f"docs analysed: {len(docs)}  (errors: {len(errors)})")
        print(f"body-start marker: {dict(markers)}")
        print(f"docs with sub-paragraphs (e.g. '4.1 '): {sum(d['subparas'] > 0 for d in docs)}")
        print(f"docs with headnote para refs ('[Paras 16 and 17]'): "
              f"{sum(d['headnote_para_refs'] > 0 for d in docs)}")  # fmt: skip

        best, table = summarise_candidates(docs)
        print("\n-- Paragraph regex candidates --")
        print(table.to_string(index=False))
        print(f"\nbest: {best}  ->  {PARA_CANDIDATES[best].pattern}")

        # What the pipeline would actually do: try the primary regex first, then each
        # fallback per document, and count which one each judgment ends up using.
        strategy = Counter()
        for d in docs:
            used = next(
                (c for c in FALLBACK_ORDER if d["candidates"][c]["in_seq"] >= MIN_NUMBERED),
                "token_fallback",
            )
            d["strategy"] = used
            strategy[used] += 1
        print(f"\n-- Per-doc strategy {FALLBACK_ORDER} -> token_fallback --")
        for name in [*FALLBACK_ORDER, "token_fallback"]:
            print(f"  {name:<20} {strategy[name]:>5}  ({100 * strategy[name] / len(docs):.1f}%)")
        for d in [d for d in docs if d["strategy"] == "token_fallback"][:10]:
            first = next((ln for ln in d["_body"] if len(ln) > 20), "")
            print(
                f"     token_fallback: {d['name']:<26} pages={d['n_pages']:<4} {short(first, 50)}"
            )

        # False positives for the best candidate: read these to judge the regex.
        print(f"\n-- Out-of-sequence matches for {best} (likely false positives) --")
        fp_shown = 0
        for d in docs:
            for line in d["candidates"][best]["fp_lines"]:
                if fp_shown < 20:
                    print(f"  {d['name']:<26} {short(line, 80)}")
                fp_shown += 1
        if fp_shown > 20:
            print(f"  ... {fp_shown - 20} more")

        unnumbered = [d for d in docs if d["candidates"][best]["in_seq"] < MIN_NUMBERED]
        print(f"\n-- Docs below {MIN_NUMBERED} in-sequence paras (need fallback chunking): "
              f"{len(unnumbered)}/{len(docs)}")  # fmt: skip
        for d in unnumbered[:10]:
            first = next((ln for ln in d["_body"] if len(ln) > 20), "")
            print(f"  {d['name']:<26} pages={d['n_pages']:<4} marker={d['marker']} "
                  f"| {short(first, 60)}")  # fmt: skip

        no_marker = [d for d in docs if d["marker"] is None]
        print(f"\n-- Docs with no body-start marker: {len(no_marker)} "
              f"(lines that might be the missing marker) --")  # fmt: skip
        for d in no_marker[:12]:
            hints = " || ".join(short(h, 60)[1:-1] for h in d["marker_hints"]) or "<no hint lines>"
            print(f"  {d['name']:<26} pages={d['n_pages']:<4} {hints}")

        restarted = [d for d in docs if d["candidates"][best]["restarts"] > 0]
        print(f"\n-- Docs where numbering restarts at 1 (separate opinions?): {len(restarted)}")
        for d in restarted[:5]:
            c = d["candidates"][best]
            print(f"  {d['name']:<26} restarts={c['restarts']} last_para={c['last']}")

        for d in sorted(docs, key=lambda d: -d["body_lines"])[: max(0, show)]:
            preview_body(d, PARA_CANDIDATES[best])

        for d in docs:
            d.pop("_body", None)
        results[str(year)] = {
            "best": best,
            "pattern": PARA_CANDIDATES[best].pattern,
            "table": table.to_dict("records"),
            "markers": dict(markers),
            "errors": errors,
            "docs": docs,
        }
    return results


# --------------------------------------------------------------------------- CLI


def save(out_dir: Path, name: str, payload: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), "utf-8")
    print(f"\nsaved -> {out}")


def build_parser() -> argparse.ArgumentParser:
    # The shared options live in a parent parser so every subcommand (including
    # later stages) accepts the same flags.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--years", type=int, nargs="+", default=[2022, 2023])
    common.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    common.add_argument("--save", action="store_true", help=f"write JSON to {DEFAULT_OUT_DIR}")

    parser = argparse.ArgumentParser(description="LexSC Phase 2 data exploration")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("meta", parents=[common], help="profile metadata parquet")
    sub.add_parser("index", parents=[common], help="profile english *.index.json")
    sub.add_parser("stage1", parents=[common], help="meta + index")
    tar_p = sub.add_parser("tar", parents=[common], help="profile english *.tar members")
    tar_p.add_argument("--sample", type=int, default=200, help="members to magic-byte check")
    tar_p.add_argument("--seed", type=int, default=42)
    text_p = sub.add_parser("text", parents=[common], help="extract + profile sample PDFs")
    text_p.add_argument("--n", type=int, default=20, help="PDFs per year to extract")
    text_p.add_argument("--show", type=int, default=2, help="PDFs per year to preview")
    text_p.add_argument("--seed", type=int, default=42)
    text_p.add_argument("--ocr-threshold", type=int, default=DEFAULT_OCR_THRESHOLD)
    sub.add_parser("join", parents=[common], help="metadata <-> PDF join key + match rate")
    paras_p = sub.add_parser("paras", parents=[common], help="paragraph numbering regex")
    paras_p.add_argument("--n", type=int, default=100, help="PDFs per year; 0 = all")
    paras_p.add_argument("--show", type=int, default=1, help="mid-body previews per year")
    paras_p.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    # When output is redirected (`> out.txt`, Tee-Object), Windows Python encodes stdout
    # as cp1252 and crashes on the first non-ASCII case title. Force UTF-8 instead.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    args = build_parser().parse_args(argv)
    found = False

    if args.command in ("meta", "stage1"):
        meta = run_meta(args.raw_dir, args.years)
        found |= bool(meta)
        if args.save and meta:
            save(DEFAULT_OUT_DIR, "stage1_metadata.json", meta)

    if args.command in ("index", "stage1"):
        index = run_index(args.raw_dir, args.years)
        found |= bool(index)
        if args.save and index:
            save(DEFAULT_OUT_DIR, "stage1_index.json", index)

    if args.command == "tar":
        tars = run_tar(args.raw_dir, args.years, args.sample, args.seed)
        found |= bool(tars)
        if args.save and tars:
            save(DEFAULT_OUT_DIR, "stage2_tar.json", tars)

    if args.command == "text":
        texts = run_text(
            args.raw_dir, args.years, args.n, args.show, args.seed, args.ocr_threshold, args.save
        )
        found |= bool(texts)
        if args.save and texts:
            save(DEFAULT_OUT_DIR, "stage3_text.json", texts)

    if args.command == "join":
        joins = run_join(args.raw_dir, args.years)
        found |= bool(joins)
        if args.save and joins:
            save(DEFAULT_OUT_DIR, "stage4_join.json", joins)

    if args.command == "paras":
        paras = run_paras(args.raw_dir, args.years, args.n, args.show, args.seed)
        found |= bool(paras)
        if args.save and paras:
            save(DEFAULT_OUT_DIR, "stage5_paras.json", paras)

    # Non-zero exit if nothing was found, so a wrong --raw-dir can't pass silently.
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
