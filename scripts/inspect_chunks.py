"""Inspect Phase 4 chunk output (read-only): opinions, splits, truncation, one doc's chain.

    uv run python scripts/inspect_chunks.py                       # sections 1-3
    uv run python scripts/inspect_chunks.py --doc 2023_4_680_738  # + section 4 for one doc

1. Multi-opinion docs: paragraph range per opinion (spot false restarts).
2. Hard splits: parts per split paragraph, and how many contain sub-paragraph lines.
3. Worst bge-truncated chunks: what kind of text blows up WordPiece.
4. (--doc) Every paragraph-regex candidate with page, effective author, accepted or not.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from lexsc.config import settings
from lexsc.ingest.chunk import ChunkConfig, effective_authors, find_paragraphs, page_of
from lexsc.ingest.clean import CleanConfig, clean_pages
from lexsc.ingest.pipeline import DEFAULT_EMBED_TOKENIZER, make_embed_counter

SUB_PARA = re.compile(r"^\d{1,3}\.\d{1,2}\.?\s", re.M)  # "2.1 That ..." / "35.2. The ..."


def load(chunks_dir: Path, variant: str, years: list[int]) -> list[dict]:
    records = []
    for year in years:
        path = chunks_dir / variant / f"year={year}.jsonl"
        with path.open(encoding="utf-8") as fh:
            records.extend(json.loads(line) for line in fh)
    return records


def opinions(records: list[dict]) -> None:
    by_doc: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["opinion_index"] is not None:
            by_doc[r["doc_id"]][r["opinion_index"]] += [r["para_start"], r["para_end"]]
    multi = {d: ops for d, ops in by_doc.items() if len(ops) > 1}
    print(f"\n[1] multi-opinion docs: {len(multi)}")
    for doc_id in sorted(multi):
        spans = " | ".join(f"op{k} {min(v)}-{max(v)}" for k, v in sorted(multi[doc_id].items()))
        print(f"  {doc_id}: {spans}")


def splits(records: list[dict]) -> None:
    parts: Counter = Counter()
    texts: dict[tuple, list[str]] = defaultdict(list)
    for r in records:
        if r["split_part"] is not None:
            key = (r["doc_id"], r["opinion_index"], r["para_start"])
            parts[key] += 1
            texts[key].append(r["text"])
    n_para = sum(r["method"] == "paragraph" for r in records)
    with_sub = sum(bool(SUB_PARA.search("\n".join(t))) for t in texts.values())
    dist = Counter(parts.values())
    print(f"\n[2] split chunks {sum(parts.values())} of {n_para} paragraph chunks "
          f"({100 * sum(parts.values()) / max(n_para, 1):.1f}%) from {len(parts)} paragraphs")
    print(f"  split paragraphs containing sub-paragraph lines: {with_sub} "
          f"({100 * with_sub / max(len(parts), 1):.1f}%)")
    print(f"  parts per split paragraph: {dict(sorted(dist.items())[:12])} "
          f"max {max(dist, default=0)}")
    worst = parts.most_common(3)
    print(f"  most-split: {[(f'{d} para {p}', n) for (d, _, p), n in worst]}")


def truncation(records: list[dict], max_tokens: int, show: int) -> None:
    counter = make_embed_counter(DEFAULT_EMBED_TOKENIZER)
    if counter is None:
        print("\n[3] skipped: embedding tokenizer unavailable")
        return
    texts = [f"{r['header']}\n\n{r['text']}" if r["header"] else r["text"] for r in records]
    counts = counter(texts)
    over = sorted(((c, i) for i, c in enumerate(counts) if c > max_tokens), reverse=True)
    print(f"\n[3] chunks over {max_tokens} bge tokens: {len(over)}")
    kinds: Counter = Counter()
    for _count, i in over:
        r = records[i]
        letters = sum(ch.isalpha() and ch.isascii() for ch in r["text"])
        digits = sum(ch.isdigit() for ch in r["text"])
        non_ascii = sum(not ch.isascii() for ch in r["text"])
        kind = ("non_ascii" if non_ascii > 0.2 * len(r["text"])
                else "digits" if digits > letters else "other")
        kinds[kind] += 1
    print(f"  kinds: {dict(kinds)}")
    for c, i in over[:show]:
        r = records[i]
        print(f"  {r['doc_id']} #{r['chunk_index']} [{r['method']}] bge={c} "
              f"tiktoken={r['n_tokens']} chars={len(r['text'])}: {r['text'][:140]!r}")


def chain(doc_id: str) -> None:
    year = doc_id[:4]
    path = next((Path(settings.data.extracted_dir) / f"year={year}").glob(f"{doc_id}*.json"))
    rec = json.loads(path.read_text(encoding="utf-8"))
    clean = clean_pages(rec["pages"], CleanConfig.from_settings())
    cfg = ChunkConfig.from_settings()
    scan = find_paragraphs(clean, cfg)
    accepted = {p.start: p for p in scan.paragraphs}
    authors = effective_authors(clean.page_authors)
    print(f"\n[4] {doc_id}: pattern {scan.pattern_index}, opinions {scan.n_opinions}, "
          f"skipped {scan.n_skipped}")
    print(f"  page_authors: {list(clean.page_authors)}")
    first = scan.paragraphs[0] if scan.paragraphs else None
    first_marked = False
    pos = clean.body_start
    for line in clean.text[clean.body_start:].split("\n"):
        m = cfg.paragraph.match(line)
        if m:
            page = page_of(pos, clean.page_offsets)
            para = accepted.get(pos)
            # Paragraph 1's span starts at body_start, not at its own line: match by number.
            if para is None and first and not first_marked and int(m.group(1)) == first.number:
                para, first_marked = first, True
            mark = f"op{para.opinion_index}" if para else "skip"
            print(f"  p{page:>3} {authors[page - 1] or '-':<22} {mark:<4} | {line[:60]}")
        pos += len(line) + 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks-dir", type=Path, default=Path(settings.data.chunks_dir))
    parser.add_argument("--variant", default="paragraph")
    parser.add_argument("--years", type=int, nargs="+", default=list(settings.data.years))
    parser.add_argument("--show", type=int, default=8, help="truncated chunks to print")
    parser.add_argument("--doc", help="doc_id for section 4 (candidate chain)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    records = load(args.chunks_dir, args.variant, args.years)
    print(f"{len(records)} chunks in variant {args.variant!r}")
    opinions(records)
    splits(records)
    truncation(records, settings.chunking.max_embed_tokens, args.show)
    if args.doc:
        chain(args.doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
