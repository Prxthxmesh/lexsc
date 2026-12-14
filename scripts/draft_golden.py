"""Pull candidate passages from the chunk JSONL to draft golden-set questions (Phase 6).

Read-only helper: it streams data/processed/chunks/<variant>/year=YYYY.jsonl

Subcommands
  doctrine  body paragraphs that state a settled principle (one per doc, seeded sample)
  statute   "Section N of the X Act" mentions cited in 2..max_docs docs (multi-doc questions)
  case      per-doc metadata + the paragraph that states the holding (case-specific questions)
  years     topic counts per year -> topics for year-filtered questions
  grep      which docs mention a term: builds relevant_doc_ids, and 0 hits => a near-miss
            unanswerable question is really unanswerable

Headnote (method == "preamble") chunks are never used as SEEDS: they are written by the law
reporter (D5.10), and questions should come from the Court's own words. grep still counts them,
split body/preamble, because a doc is relevant at doc level however it is found.

Examples
  uv run python scripts/draft_golden.py doctrine --n 12 --out eval/drafts/doctrine.md
  uv run python scripts/draft_golden.py grep "dying declaration" "multiple dying declarations"
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CHUNKS = Path("data/processed/chunks/paragraph")

DOCTRINE_RE = re.compile(
    r"\b(?:well[- ]settled|trite (?:law|that)|settled (?:law|position|principle|proposition)"
    r"|principles? (?:governing|laid down|applicable)|the (?:test|ratio) (?:is|for|of|laid)"
    r"|law is (?:now )?(?:well )?settled)\b",
    re.IGNORECASE,
)
HOLDING_RE = re.compile(
    r"\b(?:we (?:therefore )?hold|we are (?:of the )?(?:considered )?(?:view|opinion)"
    r"|in (?:the )?(?:result|view of the above)|the appeals? (?:is|are|stands?) "
    r"(?:allowed|dismissed|disposed))\b",
    re.IGNORECASE,
)
# "Section 482 of the Code of Criminal Procedure, 1973" / "section 34 of the Arbitration ... Act"
STATUTE_RE = re.compile(
    r"\b[Ss]ection\s+(\d{1,4}[A-Z]{0,3})(?:\s*\(\d+\))*\s+of\s+the\s+"
    r"((?:(?:[A-Z][\w'()-]*|of|the|and|for|to|in)[\s,]+){0,9}?"
    r"(?:Act|Code|Procedure|Sanhita|Adhiniyam|Rules|Regulations))"
    # stop at the LAST name word: "Code" in "Code of Criminal Procedure" must not end it
    r"(?!\s+(?:of\b|[A-Z]))"
    r"(?:,?\s*(\d{4}))?"
)
GENERIC_ACTS = frozenset({"Act", "Code", "Rules", "Regulations", "said Act", "said Code"})
DEFAULT_TOPICS = (
    "dying declaration", "circumstantial evidence", "last seen", "anticipatory bail",
    "res judicata", "specific performance", "promissory estoppel", "arbitral award",
    "compassionate appointment", "quashing", "limitation", "reservation", "acquittal",
    "cheque", "land acquisition", "service jurisprudence", "electoral", "environment",
)

_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------- pure helpers
@dataclass(frozen=True)
class Chunk:
    doc_id: str
    year: int
    chunk_index: int
    method: str
    text: str
    para_start: int | None
    para_end: int | None
    title: str
    citation: str
    decision_date: str
    bench: tuple[str, ...] = field(default=())
    disposal: str = ""

    @property
    def is_preamble(self) -> bool:
        return self.method == "preamble"

    @property
    def paras(self) -> str:
        if self.para_start is None:
            return f"chunk {self.chunk_index} ({self.method})"
        if self.para_end in (None, self.para_start):
            return f"para {self.para_start}"
        return f"paras {self.para_start}-{self.para_end}"


def chunk_from_record(rec: dict) -> Chunk:
    return Chunk(
        doc_id=rec["doc_id"],
        year=int(rec["year"]),
        chunk_index=int(rec["chunk_index"]),
        method=rec.get("method") or "",
        text=rec.get("text") or "",
        para_start=rec.get("para_start"),
        para_end=rec.get("para_end"),
        title=rec.get("title") or "?",
        citation=rec.get("citation") or "",
        decision_date=rec.get("decision_date") or "",
        bench=tuple(rec.get("bench") or ()),
        disposal=rec.get("disposal_nature") or "",
    )


def snippet(text: str, start: int = 0, end: int | None = None, width: int = 700) -> str:
    """Whitespace-collapsed window of ~width chars centred on text[start:end]."""
    end = len(text) if end is None else end
    centre = (start + end) // 2
    lo = max(0, min(centre - width // 2, len(text) - width))
    hi = min(len(text), lo + width)
    body = _WS.sub(" ", text[lo:hi]).strip()
    return ("... " if lo > 0 else "") + body + (" ..." if hi < len(text) else "")


def normalize_act(name: str, year: str | None) -> str:
    name = _WS.sub(" ", name).strip(" ,")
    return f"{name}, {year}" if year else name


def heading(tag: str, c: Chunk) -> str:
    cite = f" ({c.citation})" if c.citation else ""
    return f"### {tag} | {c.doc_id} | {c.year} | {c.title}{cite} | {c.paras}"


def compile_terms(terms: Sequence[str], regex: bool) -> list[re.Pattern[str]]:
    # (?<!\w)/(?!\w) instead of \b: "36(1)(va)" ends in ")", where \b would never match.
    return [
        re.compile(t if regex else r"(?<!\w)" + re.escape(t) + r"(?!\w)", re.IGNORECASE)
        for t in terms
    ]


# --------------------------------------------------------------------------- I/O
def iter_chunks(chunks_dir: Path, years: Sequence[int] | None = None) -> Iterator[Chunk]:
    files = sorted(chunks_dir.glob("year=*.jsonl"))
    if not files:
        raise SystemExit(f"no year=*.jsonl files in {chunks_dir}")
    for path in files:
        year = int(path.stem.split("=", 1)[1])
        if years and year not in years:
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield chunk_from_record(json.loads(line))


# --------------------------------------------------------------------------- subcommands
def cmd_doctrine(args: argparse.Namespace) -> list[str]:
    first_per_doc: dict[str, tuple[Chunk, re.Match[str]]] = {}
    for c in iter_chunks(args.chunks_dir, args.years):
        if c.is_preamble or c.doc_id in first_per_doc:
            continue
        if m := DOCTRINE_RE.search(c.text):
            first_per_doc[c.doc_id] = (c, m)
    rng = random.Random(args.seed)
    picks = rng.sample(sorted(first_per_doc), min(args.n, len(first_per_doc)))
    out = [f"## doctrine candidates ({len(first_per_doc)} docs matched, seed {args.seed})"]
    for i, doc_id in enumerate(picks, start=1):
        c, m = first_per_doc[doc_id]
        out += [heading(f"D{i:02d}", c), snippet(c.text, m.start(), m.end(), args.chars), ""]
    return out


def cmd_statute(args: argparse.Namespace) -> list[str]:
    hits: dict[tuple[str, str], dict[str, tuple[Chunk, re.Match[str]]]] = defaultdict(dict)
    for c in iter_chunks(args.chunks_dir, args.years):
        if c.is_preamble:
            continue
        for m in STATUTE_RE.finditer(c.text):
            if m.group(2).strip() in GENERIC_ACTS:
                continue  # "Section 3 of the Act": which Act is unknowable from the match
            key = (m.group(1), normalize_act(m.group(2), m.group(3)))
            hits[key].setdefault(c.doc_id, (c, m))
    eligible = sorted(k for k, docs in hits.items() if 2 <= len(docs) <= args.max_docs)
    rng = random.Random(args.seed)
    picks = rng.sample(eligible, min(args.n, len(eligible)))
    out = [
        f"## statute candidates ({len(hits)} section/act pairs, {len(eligible)} cited in "
        f"2..{args.max_docs} docs, seed {args.seed})"
    ]
    for i, (section, act) in enumerate(picks, start=1):
        docs = hits[(section, act)]
        out.append(f"## S{i:02d} Section {section} of the {act}: {len(docs)} docs")
        for c, m in list(docs.values())[: args.per_key]:
            out += [heading(f"S{i:02d}", c), snippet(c.text, m.start(), m.end(), args.chars), ""]
    return out


def cmd_case(args: argparse.Namespace) -> list[str]:
    holding: dict[str, tuple[Chunk, re.Match[str] | None]] = {}
    for c in iter_chunks(args.chunks_dir, args.years):
        if c.is_preamble:
            continue
        m = HOLDING_RE.search(c.text)
        prev = holding.get(c.doc_id)
        # Prefer the LAST chunk with a holding phrase; else fall back to the last chunk seen.
        if prev is None or m is not None or prev[1] is None:
            holding[c.doc_id] = (c, m)
    rng = random.Random(args.seed)
    picks = rng.sample(sorted(holding), min(args.n, len(holding)))
    out = [f"## case-specific candidates ({len(holding)} docs, seed {args.seed})"]
    for i, doc_id in enumerate(picks, start=1):
        c, m = holding[doc_id]
        bench = "; ".join(c.bench) or "?"
        out += [
            heading(f"C{i:02d}", c),
            f"decided {c.decision_date} | bench: {bench} | disposal: {c.disposal or '?'}",
            snippet(c.text, *(m.span() if m else (0, len(c.text))), width=args.chars),
            "",
        ]
    return out


def cmd_years(args: argparse.Namespace) -> list[str]:
    patterns = compile_terms(args.topics, regex=False)
    docs: dict[str, dict[int, set[str]]] = {t: defaultdict(set) for t in args.topics}
    years: set[int] = set()
    for c in iter_chunks(args.chunks_dir, args.years):
        years.add(c.year)
        if c.is_preamble:
            continue
        for term, pat in zip(args.topics, patterns, strict=True):
            if pat.search(c.text):
                docs[term][c.year].add(c.doc_id)
    cols = sorted(years)
    out = ["## docs per topic per year (body chunks only)", ""]
    out.append("| topic | " + " | ".join(map(str, cols)) + " |")
    out.append("|---|" + "---:|" * len(cols))
    for term in args.topics:
        out.append(f"| {term} | " + " | ".join(str(len(docs[term][y])) for y in cols) + " |")
    return out


def cmd_grep(args: argparse.Namespace) -> list[str]:
    patterns = compile_terms(args.terms, args.regex)
    out: list[str] = []
    for term, pat in zip(args.terms, patterns, strict=True):
        body: Counter[str] = Counter()
        pre: Counter[str] = Counter()
        first: dict[str, tuple[Chunk, re.Match[str]]] = {}
        for c in iter_chunks(args.chunks_dir, args.years):
            m = pat.search(c.text)
            if not m:
                continue
            (pre if c.is_preamble else body)[c.doc_id] += 1
            if not c.is_preamble:
                first.setdefault(c.doc_id, (c, m))
        doc_ids = sorted(set(body) | set(pre), key=lambda d: (-body[d], -pre[d], d))
        out += [f"## grep {term!r}: {len(doc_ids)} docs", ""]
        if not doc_ids:
            out += ["(no matches: safe basis for a near-miss unanswerable question)", ""]
            continue
        out += ["| doc_id | year | title | body hits | preamble hits | first body hit |"]
        out += ["|---|---:|---|---:|---:|---|"]
        for d in doc_ids[: args.limit]:
            c = first[d][0] if d in first else None
            title = c.title if c else "(preamble only)"
            year = str(c.year) if c else "?"
            where = c.paras if c else "-"
            out.append(f"| {d} | {year} | {title} | {body[d]} | {pre[d]} | {where} |")
        if len(doc_ids) > args.limit:
            out.append(f"| ... {len(doc_ids) - args.limit} more | | | | | |")
        for d in [d for d in doc_ids if d in first][: args.show]:
            c, m = first[d]
            out += ["", heading("G", c), snippet(c.text, m.start(), m.end(), args.chars)]
        out.append("")
    return out


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS)
    p.add_argument("--years", type=int, nargs="*", help="restrict to these SCR years")
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--chars", type=int, default=700, help="snippet width")
    p.add_argument("--out", type=Path, help="write markdown here (utf-8) instead of stdout")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("doctrine")
    s.add_argument("--n", type=int, default=12)
    s = sub.add_parser("statute")
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--max-docs", type=int, default=6)
    s.add_argument("--per-key", type=int, default=3, help="snippets shown per section/act")
    s = sub.add_parser("case")
    s.add_argument("--n", type=int, default=10)
    s = sub.add_parser("years")
    s.add_argument("--topics", nargs="+", default=list(DEFAULT_TOPICS))
    s = sub.add_parser("grep")
    s.add_argument("terms", nargs="+")
    s.add_argument("--regex", action="store_true", help="terms are regexes, not phrases")
    s.add_argument("--limit", type=int, default=25, help="max table rows per term")
    s.add_argument("--show", type=int, default=0, help="also print N body snippets per term")
    return p


COMMANDS = {
    "doctrine": cmd_doctrine,
    "statute": cmd_statute,
    "case": cmd_case,
    "years": cmd_years,
    "grep": cmd_grep,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    lines = COMMANDS[args.cmd](args)
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(lines)} lines)")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
