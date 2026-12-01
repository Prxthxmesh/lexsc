"""Clean raw per-page judgment text: page furniture, ligatures, line-end hyphens, body start.

The cleaning path is pure (no file I/O). The Phase 4 pipeline calls
clean_pages(record["pages"], CleanConfig.from_settings()) on each extracted JSON.
Every rule is backed by a measurement in docs/DATA_REPORT.md (scripts/inspect_cleaning.py).

Inspect from the repo root:
    uv run python -m lexsc.ingest.clean --doc 2022_16_635_641 --page 3   # before / after
    uv run python -m lexsc.ingest.clean --summary                        # all extracted docs
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lexsc.config import settings

Tagged = list[tuple[int, str]]  # (0-based page index, line)

# --- explicit page furniture: exact shapes seen in the data ----------------------------------
MARGIN_LETTER = re.compile(r"^[A-H]$")  # SCR margin letters, 8 per page (old layout)
PAGE_NUMBER = re.compile(r"^\d{1,4}$")  # printed SCR page number
# Exact header lines only: the page-1 citation "[2023] 11 S.C.R. 34 : 2023 INSC 675" survives.
SCR_HEADER = re.compile(r"^(?:SUPREME COURT REPORTS|\[\d{4}\] \d+ S\.C\.R\.)$")
# Running-header author, alone or glued to the title's last line: "ORS. [M. R. SHAH, J.]".
# "JJ." is deliberately NOT matched: that's the bench line on page 1, which we keep.
AUTHOR_HEADER = re.compile(r"\[(?P<name>[A-Z][A-Z.'\s-]*?),\s*(?:J\.|CJI\.?)\]$")

# --- text repairs ----------------------------------------------------------------------------
LIGATURE_SPLIT = re.compile("([\ufb00-\ufb06]) (?=[a-z])")  # "oﬀ ence" -> "oﬀence" (32,898/33,372)
NUMBER_ONLY = re.compile(r"^\d{1,3}(?:\.\d{1,3})*\.$")  # "12." or "35.2." alone on a line
LINE_END_HYPHEN = re.compile(r"([A-Za-z0-9]+)-$")  # "money-" / "357-", not " -" or "--"
LEADING_WORD = re.compile(r"^([A-Za-z0-9]+)")
WORD = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")  # keeps "sub-section" whole
DIGITS = re.compile(r"\d+")

# Control chars (e.g. '\x01 Page: 441'). Keeps \t \n \r and \x0b \x0c, which splitlines() uses.
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")


def _pattern(p: str | re.Pattern[str]) -> re.Pattern[str]:
    """Accept a str or an already-compiled pattern (config may hold either)."""
    return p if isinstance(p, re.Pattern) else re.compile(p)


@dataclass(frozen=True)
class CleanConfig:
    body_start_markers: tuple[re.Pattern[str], ...]
    body_heading: re.Pattern[str]
    paragraph: re.Pattern[str]
    repeat_min_page_frac: float = 0.5
    min_pages_for_repeat: int = 3
    edge_top_lines: int = 14  # A..H (8) + page no. + 2 SCR header lines + spare
    edge_bottom_lines: int = 4  # running title (1-3 lines) sits at the END of odd pages
    header_upper_ratio: float = 0.7  # running titles are UPPER CASE; body prose is not

    @classmethod
    def from_settings(cls) -> CleanConfig:
        return cls(
            body_start_markers=tuple(_pattern(p) for p in settings.data.body_start_markers),
            body_heading=_pattern(settings.data.body_heading_regex),
            paragraph=_pattern(settings.data.paragraph_regex),
            repeat_min_page_frac=settings.cleaning.repeat_line_min_page_frac,
            min_pages_for_repeat=settings.cleaning.min_pages_for_repeat_detection,
        )


@dataclass(frozen=True)
class CleanResult:
    text: str  # cleaned text, one line per original line (lines NOT reflowed)
    body_start: int  # char offset where the court's judgment starts (0 = not found)
    body_start_method: str  # "marker" | "heading" | "first_para" | "none"
    page_offsets: list[int]  # page_offsets[i] = where 1-based page i+1 starts in `text`
    page_authors: list[str | None]  # running-header author per page, e.g. "M. R. SHAH"
    stats: dict[str, int]  # how many times each rule fired

    @property
    def headnote(self) -> str:
        """Everything before the body: SCR editorial headnote, counsel, case details."""
        return self.text[: self.body_start]

    @property
    def body(self) -> str:
        return self.text[self.body_start :]


# ----------------------------------------------------------------------------- furniture
def norm_key(line: str) -> str:
    """Digits -> '#', so page numbers and volume refs count as one repeated line."""
    return DIGITS.sub("#", line)

def repeat_key(line: str) -> str:
    """Key for repetition counting: a title line is the same line with or without the author
    glued on (p3 'X ETC. ETC.' vs p5 'X ETC. ETC. [M. R. SHAH, J.]')."""
    return norm_key(AUTHOR_HEADER.sub("", line).rstrip())


def looks_like_header(line: str, min_upper_ratio: float) -> bool:
    letters = [c for c in line if c.isalpha()]
    if not letters:
        return False
    return sum(c.isupper() for c in letters) / len(letters) >= min_upper_ratio


def frequent_keys(page_keys: list[set[str]], frac: float) -> set[str]:
    """Keys on >= frac of these pages AND on >= 2 pages (one page of a 2-page group is 50%)."""
    if not page_keys:
        return set()
    counts: Counter[str] = Counter()
    for keys in page_keys:
        counts.update(keys)
    return {k for k, c in counts.items() if c >= 2 and c / len(page_keys) >= frac}


def repeated_lines(
    pages: list[list[str]], cfg: CleanConfig
) -> tuple[set[str], dict[int, set[str]]]:
    """(repeated on all pages, repeated within each parity group of pages 2..n)."""
    keys = [{repeat_key(ln) for ln in lines} - {""} for lines in pages]
    n = len(keys)
    global_rep = (
        frequent_keys(keys, cfg.repeat_min_page_frac) if n >= cfg.min_pages_for_repeat else set()
    )
    # Page 1 has its own title block, so parity groups start at page 2 (index 1).
    parity: dict[int, set[str]] = {}
    for bit in (0, 1):
        group = [keys[i] for i in range(1, n) if i % 2 == bit]
        parity[bit] = frequent_keys(group, cfg.repeat_min_page_frac) if len(group) >= 2 else set()
    return global_rep, parity


def furniture_rule(
    line: str,
    page_index: int,
    global_rep: set[str],
    parity_rep: dict[int, set[str]],
    cfg: CleanConfig,
) -> str | None:
    """Name of the rule that removes this edge-zone line, or None to keep it."""
    if MARGIN_LETTER.match(line):
        return "margin_letter"
    if PAGE_NUMBER.match(line):
        return "page_number"
    if SCR_HEADER.match(line):
        return "scr_header"
    if page_index == 0:
        return None  # page 1: only the explicit furniture above; keep title + bench line
    if AUTHOR_HEADER.search(line):
        return "author_header"
    if looks_like_header(line, cfg.header_upper_ratio):  # shape guard protects body prose
        key = repeat_key(line)
        if key in global_rep:
            return "repeated_global"
        if key in parity_rep[page_index % 2]:
            return "repeated_parity"
    return None


def remove_furniture(
    pages: list[list[str]], cfg: CleanConfig, stats: Counter[str]
) -> tuple[list[list[str]], list[str | None]]:
    global_rep, parity_rep = repeated_lines(pages, cfg)
    kept_pages: list[list[str]] = []
    authors: list[str | None] = [None] * len(pages)
    for i, lines in enumerate(pages):
        n = len(lines)
        kept: list[str] = []
        for j, line in enumerate(lines):
            in_edge = j < cfg.edge_top_lines or j >= n - cfg.edge_bottom_lines
            rule = furniture_rule(line, i, global_rep, parity_rep, cfg) if in_edge else None
            if rule is None:
                kept.append(line)
                continue
            stats[f"removed_{rule}"] += 1
            if i > 0 and (m := AUTHOR_HEADER.search(line)):
                authors[i] = " ".join(m.group("name").split())  # keep the signal for chunk.py
        kept_pages.append(kept)
    return kept_pages, authors


# ----------------------------------------------------------------------------- line joins
def join_number_lines(tagged: Tagged, stats: Counter[str]) -> Tagged:
    """'12.' alone on a line + next line -> '12. text' (6.5-9.6% of docs, Phase 2)."""
    out: Tagged = []
    i = 0
    while i < len(tagged):
        page, line = tagged[i]
        if NUMBER_ONLY.match(line) and i + 1 < len(tagged):
            out.append((page, f"{line} {tagged[i + 1][1]}"))
            stats["joined_number_lines"] += 1
            i += 2
        else:
            out.append((page, line))
            i += 1
    return out


def join_line_hyphens(tagged: Tagged, stats: Counter[str]) -> Tagged:
    """'money-' + 'laundering' -> 'money-laundering': drop the newline, KEEP the hyphen.

    80% of line-end hyphens are real compounds (corpus vote, DATA_REPORT). The hyphen is
    dropped only if THIS document uses the joined word and never the hyphenated form.
    """
    vocab = Counter(w.lower() for _, line in tagged for w in WORD.findall(line))
    out: Tagged = []
    for page, line in tagged:
        if out and (end := LINE_END_HYPHEN.search(out[-1][1])) and (
            lead := LEADING_WORD.match(line)
        ):
            prev_page, prev = out[-1]
            left, right = end.group(1), lead.group(1)
            if vocab[(left + right).lower()] and not vocab[f"{left}-{right}".lower()]:
                out[-1] = (prev_page, prev[:-1] + line)
                stats["hyphen_dropped"] += 1
            else:
                out[-1] = (prev_page, prev + line)
                stats["hyphen_kept"] += 1
            continue
        out.append((page, line))
    return out


# ----------------------------------------------------------------------------- assemble
def assemble(tagged: Tagged, n_pages: int) -> tuple[str, list[int]]:
    """Join lines with '\\n'; page_offsets[i] = start of page i+1 (empty page -> next start)."""
    first: dict[int, int] = {}
    pos = 0
    for page, line in tagged:
        first.setdefault(page, pos)
        pos += len(line) + 1
    text = "\n".join(line for _, line in tagged)
    offsets = [0] * n_pages
    nxt = len(text)
    for p in range(n_pages - 1, -1, -1):
        nxt = first.get(p, nxt)
        offsets[p] = nxt
    return text, offsets


def find_body_start(text: str, cfg: CleanConfig) -> tuple[int, str]:
    """Tiers from Phase 2: delivered/JUDGMENT-ORDER marker > heading line > first para '1.'."""
    hits = [m.start() for p in cfg.body_start_markers if (m := p.search(text))]
    if hits:
        return text.rfind("\n", 0, min(hits)) + 1, "marker"  # start of the marker's line
    lines = text.split("\n")
    offset = 0
    for line in lines:
        if cfg.body_heading.match(line):
            return offset, "heading"
        offset += len(line) + 1
    offset = 0
    for line in lines:
        m = cfg.paragraph.match(line)
        if m and m.group(1) == "1":
            return offset, "first_para"
        offset += len(line) + 1
    return 0, "none"


# ----------------------------------------------------------------------------- entry point
def clean_pages(pages: Sequence[str], cfg: CleanConfig) -> CleanResult:
    """Raw page texts of one judgment -> CleanResult. Pure: same input, same output."""
    stats: Counter[str] = Counter()
    norm_pages: list[list[str]] = []
    for page in pages:
        page, n = LIGATURE_SPLIT.subn(r"\1", page)  # before NFKC: needs the ligature char
        stats["ligature_splits"] += n
        page = unicodedata.normalize("NFKC", page)  # "ﬁ" -> "fi", NBSP -> space, ...
        page, n_ctrl = CONTROL_CHARS.subn("", page)
        stats["control_chars"] += n_ctrl
        norm_pages.append([" ".join(ln.split()) for ln in page.splitlines() if ln.strip()])

    kept_pages, authors = remove_furniture(norm_pages, cfg, stats)
    stats["pages_empty_after"] = sum(1 for p in kept_pages if not p)

    tagged: Tagged = [(i, line) for i, lines in enumerate(kept_pages) for line in lines]
    tagged = join_number_lines(tagged, stats)
    tagged = join_line_hyphens(tagged, stats)  # after furniture: page-end hyphens now join

    text, page_offsets = assemble(tagged, len(pages))
    body_start, method = find_body_start(text, cfg)
    return CleanResult(text, body_start, method, page_offsets, authors, dict(stats))


# ----------------------------------------------------------------------------- CLI (reads only)
def _load(extracted_dir: Path, doc_id: str) -> dict:
    matches = sorted(extracted_dir.glob(f"year=*/{doc_id}.json"))
    if not matches:
        sys.exit(f"{doc_id}.json not found under {extracted_dir}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def show_doc(extracted_dir: Path, doc_id: str, page: int, cfg: CleanConfig) -> None:
    rec = _load(extracted_dir, doc_id)
    res = clean_pages(rec["pages"], cfg)
    n = len(rec["pages"])
    if not 1 <= page <= n:
        sys.exit(f"--page must be 1..{n}")
    start = res.page_offsets[page - 1]
    end = res.page_offsets[page] if page < n else len(res.text)
    print(f"===== {doc_id} page {page}/{n}: RAW =====")
    print(rec["pages"][page - 1].rstrip())
    print(f"\n===== CLEANED (chars {start}:{end}) =====")
    print(res.text[start:end].rstrip() or "(empty after cleaning)")
    authors = sorted({a for a in res.page_authors if a})
    print(f"\nbody_start {res.body_start} via {res.body_start_method} | authors {authors}")
    print("stats:", dict(sorted(res.stats.items())))
    print(f"\n----- first 300 chars of body -----\n{res.body[:300]}")


def summary(extracted_dir: Path, years: list[int], cfg: CleanConfig) -> None:
    totals: Counter[str] = Counter()
    methods: Counter[str] = Counter()
    docs = docs_with_empty_pages = 0
    t0 = time.perf_counter()
    for year in years:
        for path in sorted((extracted_dir / f"year={year}").glob("*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec["error"]:
                continue
            res = clean_pages(rec["pages"], cfg)
            docs += 1
            totals.update(res.stats)
            methods[res.body_start_method] += 1
            docs_with_empty_pages += res.stats.get("pages_empty_after", 0) > 0
    secs = time.perf_counter() - t0
    ms_per_doc = 1000 * secs / max(docs, 1)
    print(f"{docs} docs cleaned in {secs:.1f}s ({ms_per_doc:.1f} ms/doc incl. JSON)")
    print(f"body_start: {dict(methods.most_common())}")
    print(f"docs with pages empty after cleaning: {docs_with_empty_pages}")
    for key, n in sorted(totals.items()):
        print(f"  {key:<24} {n:>9,}")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console
    parser = argparse.ArgumentParser(description="Inspect cleaning on extracted JSONs.")
    parser.add_argument("--extracted-dir", type=Path, default=Path(settings.data.extracted_dir))
    parser.add_argument("--years", type=int, nargs="+", default=list(settings.data.years))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--doc", help="doc_id to show raw vs cleaned")
    mode.add_argument("--summary", action="store_true", help="clean every doc, print totals")
    parser.add_argument("--page", type=int, default=2, help="1-based page for --doc")
    args = parser.parse_args(argv)

    cfg = CleanConfig.from_settings()
    extracted_dir = args.extracted_dir.resolve()
    if args.summary:
        summary(extracted_dir, args.years, cfg)
    else:
        show_doc(extracted_dir, args.doc, args.page, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
