"""Inspect extracted text to design the clean.py rules from real data (Phase 3).

Reads <extracted_dir>/year=YYYY/*.json only (no PDFs), so it runs in seconds.
Sections (all by default; pick some with --section):
  low        what the near-empty pages contain (furniture only? last page? other?)
  hyphen     line-end hyphens: soft breaks to join vs real hyphens to keep, judged by
             how often each form appears in the corpus itself
  headers    lines repeating on >= frac of pages globally vs on odd OR even pages only
  ligatures  ligature code points and the "<ligature> <lowercase>" split pattern

Run from the repo root:
    uv run python scripts/inspect_cleaning.py
    uv run python scripts/inspect_cleaning.py --section hyphen --examples 12
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from lexsc.config import settings

Record = dict[str, Any]
SECTIONS = ("low", "hyphen", "headers", "ligatures")
HYPHEN_OUTLIERS = {"2022_6_382_726", "2023_6_731_805"}  # 131 / 61 breaks (Phase 2)

FURNITURE = [
    re.compile(r"^[A-H]$"),  # SCR margin letters
    re.compile(r"^\d{1,4}$"),  # printed page number
    re.compile(r"^SUPREME COURT REPORTS$"),
    re.compile(r"^\[\d{4}\]\s+\d+\s+S\.C\.R\."),  # "[2022] 11 S.C.R." (+ ": 2023 INSC 675")
]
WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")  # keeps in-line hyphenated words whole
LINE_BREAK_HYPHEN = re.compile(r"([A-Za-z]+)-[ \t]*\n[ \t]*([A-Za-z]+)")
DIGIT_BREAK_HYPHEN = re.compile(r"(\d+)-[ \t]*\n[ \t]*([A-Za-z0-9]+)")  # "357-\nA"
LIGATURE = re.compile("[\ufb00-\ufb06]")
LIGATURE_SPLIT = re.compile("([\ufb00-\ufb06]) ([a-z])")  # "ﬁ ne"


# ----------------------------------------------------------------------------- helpers
def load_records(extracted_dir: Path, years: Iterable[int]) -> list[Record]:
    records: list[Record] = []
    for year in years:
        folder = extracted_dir / f"year={year}"
        paths = sorted(folder.glob("*.json"))
        if not paths:
            sys.exit(f"No JSONs in {folder}. Run: uv run python -m lexsc.ingest.extract")
        for path in paths:
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec["error"] is None:
                records.append(rec)
    return records


def nonempty_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def preview(lines: list[str], width: int = 150) -> str:
    text = " ⏎ ".join(lines)  # ⏎ marks a line break in the one-line preview
    return text if len(text) <= width else text[: width - 1] + "…"


def heading(name: str) -> None:
    print(f"\n{'=' * 20} {name} {'=' * max(70 - len(name), 4)}")


def is_furniture(line: str) -> bool:
    return any(p.match(line) for p in FURNITURE)


# ----------------------------------------------------------------------------- low
def section_low(records: list[Record], examples: int) -> None:
    heading("low: near-empty pages")
    kinds: Counter[str] = Counter()
    samples: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        for page_no in rec["low_text_pages"]:
            text = rec["pages"][page_no - 1]
            lines = nonempty_lines(text)
            if not lines:
                kind = "blank"
            elif all(is_furniture(ln) for ln in lines):
                kind = "furniture_only"  # body is probably an image (table, map, scan)
            elif page_no == rec["n_pages"]:
                kind = "last_page"  # e.g. only the end of the judgment / signature
            elif page_no == 1:
                kind = "first_page"
            else:
                kind = "other"
            kinds[kind] += 1
            if len(samples[kind]) < examples:
                samples[kind].append(
                    f"{rec['doc_id']} p{page_no}/{rec['n_pages']} "
                    f"({len(text.strip())} ch): {preview(lines)}"
                )
    n_docs = sum(bool(r["low_text_pages"]) for r in records)
    print(f"{sum(kinds.values())} low-text pages in {n_docs} docs")
    for kind, n in kinds.most_common():
        print(f"  {kind:<15} {n}")
    for kind, lines in samples.items():
        print(f"\n-- {kind} --")
        for line in lines:
            print(f"  {line}")


# ----------------------------------------------------------------------------- hyphen
def section_hyphen(records: list[Record], examples: int) -> None:
    heading("hyphen: line-end hyphens")
    vocab: Counter[str] = Counter()  # the corpus is its own dictionary
    for rec in records:
        for page in rec["pages"]:
            vocab.update(w.lower() for w in WORD.findall(page))

    verdicts: Counter[str] = Counter()
    upper_right: Counter[str] = Counter()
    samples: dict[str, list[str]] = defaultdict(list)
    outlier_samples: list[str] = []
    docs_with_breaks = digit_breaks = page_end_hyphens = 0
    for rec in records:
        found = False
        for page in rec["pages"]:
            digit_breaks += len(DIGIT_BREAK_HYPHEN.findall(page))
            lines = nonempty_lines(page)
            if lines and lines[-1].endswith("-"):
                page_end_hyphens += 1  # word continues on the NEXT page, after furniture
            for m in LINE_BREAK_HYPHEN.finditer(page):
                found = True
                left, right = m.group(1), m.group(2)
                joined = vocab[(left + right).lower()]
                hyphen = vocab[f"{left}-{right}".lower()]
                if joined > hyphen:
                    verdict = "join"
                elif hyphen > joined:
                    verdict = "keep"
                elif joined == 0:
                    verdict = "unknown"  # neither form seen elsewhere
                else:
                    verdict = "tie"
                verdicts[verdict] += 1
                if right[0].isupper():
                    upper_right[verdict] += 1
                line = f"{rec['doc_id']}: {left}-|{right}  joined={joined} hyphen={hyphen}"
                if len(samples[verdict]) < examples:
                    samples[verdict].append(line)
                if rec["doc_id"] in HYPHEN_OUTLIERS and len(outlier_samples) < 2 * examples:
                    outlier_samples.append(f"[{verdict}] {line}")
        docs_with_breaks += found

    print(f"{sum(verdicts.values())} letter-hyphen-newline-letter breaks in "
          f"{docs_with_breaks}/{len(records)} docs")
    for verdict, n in verdicts.most_common():
        print(f"  {verdict:<8} {n:>6}   (next part starts uppercase: {upper_right[verdict]})")
    print(f"digit-hyphen-newline breaks (e.g. '357-' + 'A'): {digit_breaks}")
    print(f"pages whose last line ends with '-': {page_end_hyphens}")
    for verdict, lines in samples.items():
        print(f"\n-- {verdict} --")
        for line in lines:
            print(f"  {line}")
    print("\n-- outlier docs --")
    for line in outlier_samples:
        print(f"  {line}")


# ----------------------------------------------------------------------------- headers
def norm_line(line: str) -> str:
    """Collapse spaces and replace digits with '#': page numbers 220/222 -> one line '#'."""
    return re.sub(r"\d+", "#", " ".join(line.split()))


def page_counts(pages: list[set[str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update(lines)  # a set per page: count pages, not occurrences
    return counts


def repeats(counts: Counter[str], n_pages: int, frac: float) -> set[str]:
    # k >= 2 guards small groups: in a 2-page group one page is already 50%
    return {ln for ln, k in counts.items() if k >= 2 and k / n_pages >= frac}


def section_headers(
    records: list[Record], examples: int, doc_id: str, frac: float, min_pages: int
) -> None:
    heading("headers: repeated lines, global vs odd/even-only")
    eligible = [r for r in records if r["n_pages"] >= max(min_pages, 4)]
    global_docs: Counter[str] = Counter()
    parity_docs: Counter[str] = Counter()
    docs_with_parity_only = 0
    for rec in eligible:
        pages = [{norm_line(ln) for ln in nonempty_lines(p)} for p in rec["pages"]]
        odd, even = pages[0::2], pages[1::2]  # 1-based pages 1,3,5... and 2,4,6...
        global_rep = repeats(page_counts(pages), len(pages), frac)
        parity_rep = repeats(page_counts(odd), len(odd), frac) | repeats(
            page_counts(even), len(even), frac
        )
        parity_only = parity_rep - global_rep  # what a plain >= frac rule misses
        global_docs.update(global_rep)
        parity_docs.update(parity_only)
        docs_with_parity_only += bool(parity_only)

    print(f"{len(eligible)} docs with >= {max(min_pages, 4)} pages; "
          f"{docs_with_parity_only} have odd/even-only repeated lines (frac {frac})")
    print("\n-- caught by the plain rule (line -> number of docs) --")
    for line, n in global_docs.most_common(15):
        print(f"  {n:>5}  {line!r}")
    print("\n-- odd/even-only, generic (line -> number of docs) --")
    for line, n in parity_docs.most_common(20):
        print(f"  {n:>5}  {line!r}")
    singles = [ln for ln, k in parity_docs.items() if k == 1][: 2 * examples]
    print("\n-- odd/even-only, doc-specific (titles, authors?) --")
    for line in singles:
        print(f"  {line!r}")

    rec = next((r for r in records if r["doc_id"] == doc_id), None)
    if rec is None:
        print(f"\n(doc {doc_id} not found)")
        return
    print(f"\n-- {doc_id}: first 6 / last 3 lines of each page --")
    for i, page in enumerate(rec["pages"], start=1):
        lines = nonempty_lines(page)
        print(f"  p{i:>2} {'odd ' if i % 2 else 'even'} head: {preview(lines[:6], 110)}")
        print(f"          tail: {preview(lines[-3:], 110)}")


# ----------------------------------------------------------------------------- ligatures
def section_ligatures(records: list[Record], examples: int) -> None:
    heading("ligatures")
    chars: Counter[str] = Counter()
    docs = splits = 0
    samples: list[str] = []
    for rec in records:
        text = "\n".join(rec["pages"])
        found = LIGATURE.findall(text)
        if found:
            docs += 1
            chars.update(found)
        for m in LIGATURE_SPLIT.finditer(text):
            splits += 1
            if len(samples) < examples:
                start = max(m.start() - 15, 0)
                samples.append(f"{rec['doc_id']}: {text[start:m.end() + 12]!r}")
    print(f"{docs}/{len(records)} docs contain ligatures; {sum(chars.values())} in total; "
          f"'<ligature> <lowercase>' splits: {splits}")
    for ch, n in chars.most_common():
        nfkc = unicodedata.normalize("NFKC", ch)
        print(f"  U+{ord(ch):04X} {ch!r} -> NFKC {nfkc!r}: {n}")
    print("\n-- split examples --")
    for line in samples:
        print(f"  {line}")


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console + Tee-Object
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extracted-dir", type=Path,
                        default=Path(settings.data.extracted_dir))
    parser.add_argument("--years", type=int, nargs="+", default=list(settings.data.years))
    parser.add_argument("--section", choices=SECTIONS, nargs="+", default=list(SECTIONS))
    parser.add_argument("--examples", type=int, default=6)
    parser.add_argument("--doc", default="2022_16_635_641", help="doc shown page by page")
    args = parser.parse_args(argv)

    records = load_records(args.extracted_dir.resolve(), args.years)
    print(f"loaded {len(records)} docs from {args.extracted_dir}")
    if "low" in args.section:
        section_low(records, args.examples)
    if "hyphen" in args.section:
        section_hyphen(records, args.examples)
    if "headers" in args.section:
        section_headers(records, args.examples, args.doc,
                        frac=settings.cleaning.repeat_line_min_page_frac,
                        min_pages=settings.cleaning.min_pages_for_repeat_detection)
    if "ligatures" in args.section:
        section_ligatures(records, args.examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
