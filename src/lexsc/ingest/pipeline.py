"""Phase 4 pipeline: extracted JSON -> clean -> metadata -> chunk -> JSONL (+ report).

    uv run python -m lexsc.ingest.pipeline                      # all configured years
    uv run python -m lexsc.ingest.pipeline --years 2022 --strategy fixed --no-header
    uv run python -m lexsc.ingest.pipeline --raw-dir data/sample/raw \
        --extracted-dir data/sample/interim/extracted --chunks-dir data/sample/processed/chunks

Output: <chunks_dir>/<variant>/year=YYYY.jsonl, one JSON object per chunk, plus
<chunks_dir>/<variant>/report.json. variant = strategy (+ "-noheader"), so the ablation
variants (fixed / paragraph-noheader / paragraph) live side by side.

Idempotency: each year file is rebuilt from scratch and replaced atomically. Every step
is deterministic and records carry no timestamps, so re-running on unchanged input
produces byte-identical files (cheap: clean + chunk is a few ms per doc).

This is the only Phase 4 module that reads settings and touches the filesystem;
clean.py, chunk.py and metadata.py stay pure.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from lexsc.ingest.chunk import (
    CHUNKER_VERSION,
    ChunkConfig,
    ChunkResult,
    CountTokens,
    chunk_document,
    embed_text,
)
from lexsc.ingest.clean import CleanConfig, clean_pages
from lexsc.ingest.metadata import (
    CaseMeta,
    build_case_meta,
    context_header,
    load_metadata,
    metadata_path,
    unmatched_rows,
)

logger = logging.getLogger(__name__)

PATTERN_NAMES = {0: "primary", 1: "paren", 2: "space_cap", None: "unnumbered"}
DEFAULT_EMBED_TOKENIZER = "BAAI/bge-base-en-v1.5"
N_SAMPLES = 3


# ---------------------------------------------------------------------- tokenizers


def make_token_counter(name: str) -> CountTokens:
    """tiktoken counter for chunk budgets. `name` is an encoding ("cl100k_base") or a
    model name ("gpt-4o"); both appear in configs, so accept either."""
    import tiktoken

    try:
        enc = tiktoken.get_encoding(name)
    except ValueError:
        enc = tiktoken.encoding_for_model(name)
    # disallowed_special=(): judgments may literally contain "<|endoftext|>"-like text;
    # count it as plain text instead of raising.
    return lambda text: len(enc.encode(text, disallowed_special=()))


def make_embed_counter(name: str) -> Callable[[list[str]], list[int]] | None:
    """Batch counter with the EMBEDDING model's own tokenizer (WordPiece for bge),
    including [CLS]/[SEP] like the model sees. Used only to measure truncation.
    Returns None (report says 'skipped') if the tokenizer can't be loaded, e.g. offline."""
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained(name)
    except Exception as exc:  # optional measurement: never fail the pipeline for it
        logger.warning("embedding tokenizer %s unavailable (%s); truncation check skipped",
                       name, exc)
        return None
    tok.no_truncation()
    return lambda texts: [len(e.ids) for e in tok.encode_batch(texts)]


# --------------------------------------------------------------------- per document


@dataclass(frozen=True)
class DocOutput:
    meta: CaseMeta
    result: ChunkResult
    records: list[dict]


def chunk_records(meta: CaseMeta, header: str, result: ChunkResult, *, variant: str,
                  lineage: dict) -> list[dict]:
    """Flatten chunks into JSONL records: chunk fields + case payload + lineage.
    `header` is stored separately; Phase 5 embeds embed_text(header, text)."""
    payload = meta.payload()
    return [
        {
            **asdict(chunk),
            "header": header,
            "variant": variant,
            "chunker_version": CHUNKER_VERSION,
            **payload,
            **lineage,
        }
        for chunk in result.chunks
    ]


def process_doc(
    record: dict,
    *,
    year: int,
    meta_rows: dict[str, dict],
    clean_cfg: CleanConfig,
    chunk_cfg: ChunkConfig,
    count_tokens: CountTokens,
    include_header: bool,
    date_format: str,
    variant: str,
) -> DocOutput:
    """One extracted record -> chunk records. Order matters: metadata BEFORE chunking,
    because the header is part of every chunk's token budget."""
    doc_id = record["doc_id"]
    clean = clean_pages(record["pages"], clean_cfg)
    meta = build_case_meta(doc_id, year, meta_rows.get(doc_id), clean.headnote,
                           date_format=date_format)
    header = context_header(meta) if include_header else ""
    result = chunk_document(doc_id, clean, header=header, cfg=chunk_cfg,
                            count_tokens=count_tokens)
    lineage = {
        "source_tar": record.get("source_tar"),
        "sha256": record.get("sha256"),
        "extractor_version": record.get("extractor_version"),
    }
    records = chunk_records(meta, header, result, variant=variant, lineage=lineage)
    return DocOutput(meta, result, records)


# -------------------------------------------------------------------------- report


def percentile(values: Sequence[int], q: float) -> int:
    """Nearest-rank percentile (q in 0..100). Fine for reports; no numpy needed."""
    if not values:
        return 0
    ordered = sorted(values)
    rank = max(1, round(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


@dataclass
class YearStats:
    """Accumulates everything the Phase 4 'done' report asks for."""

    year: int
    docs: int = 0
    skipped_error: int = 0
    failed: list[str] = field(default_factory=list)
    matched: int = 0
    no_pdf: list[str] = field(default_factory=list)
    bench_source: Counter = field(default_factory=Counter)
    pattern: Counter = field(default_factory=Counter)  # docs per paragraph pattern
    methods: Counter = field(default_factory=Counter)  # chunks per method
    split_chunks: int = 0
    multi_opinion: list[str] = field(default_factory=list)
    skipped_candidates: list[tuple[int, str]] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)  # tiktoken n_tokens per chunk
    over_target: int = 0
    embed_tokens: list[int] = field(default_factory=list)  # bge tokens per chunk
    seconds: float = 0.0

    def add(self, out: DocOutput, target: int) -> None:
        self.docs += 1
        self.matched += out.meta.matched
        self.bench_source[out.meta.bench_source] += 1
        scan = out.result.scan
        if scan is not None:
            self.pattern[PATTERN_NAMES.get(scan.pattern_index, str(scan.pattern_index))] += 1
            if scan.n_opinions > 1:
                self.multi_opinion.append(out.meta.doc_id)
            self.skipped_candidates.append((scan.n_skipped, out.meta.doc_id))
        for chunk in out.result.chunks:
            self.methods[chunk.method] += 1
            self.split_chunks += chunk.split_part is not None
            self.tokens.append(chunk.n_tokens)
            self.over_target += chunk.n_tokens > target

    def summary(self, max_embed_tokens: int) -> dict:
        n_chunks = len(self.tokens)
        truncated = sum(t > max_embed_tokens for t in self.embed_tokens)
        numbered = sum(v for k, v in self.pattern.items() if k != "unnumbered")
        return {
            "year": self.year,
            "docs": self.docs,
            "skipped_error_records": self.skipped_error,
            "failed_docs": self.failed,
            "chunks": n_chunks,
            "chunks_per_doc": round(n_chunks / max(self.docs, 1), 1),
            "tokens": {
                "avg": round(sum(self.tokens) / max(n_chunks, 1), 1),
                "p50": percentile(self.tokens, 50),
                "p95": percentile(self.tokens, 95),
                "max": max(self.tokens, default=0),
                "over_target": self.over_target,
            },
            "methods": dict(self.methods),
            "split_paragraph_chunks": self.split_chunks,
            "docs_by_pattern": dict(self.pattern),
            "pct_docs_paragraph_chunked": round(100 * numbered / max(self.docs, 1), 2),
            "multi_opinion_docs": self.multi_opinion,
            "most_skipped_candidates": sorted(self.skipped_candidates, reverse=True)[:5],
            "metadata_match_rate": round(100 * self.matched / max(self.docs, 1), 2),
            "no_pdf_rows": self.no_pdf,
            "bench_source": dict(self.bench_source),
            "embed_truncation": (
                {
                    "max_tokens": max_embed_tokens,
                    "truncated_chunks": truncated,
                    "rate_pct": round(100 * truncated / max(len(self.embed_tokens), 1), 3),
                    "p95": percentile(self.embed_tokens, 95),
                    "max": max(self.embed_tokens, default=0),
                }
                if self.embed_tokens
                else "skipped"
            ),
            "seconds": round(self.seconds, 1),
        }


def pick_samples(records: list[dict], n: int = N_SAMPLES) -> list[dict]:
    """Deterministic, varied samples: a preamble, a multi-paragraph chunk, a split part."""
    wanted = [
        lambda r: r["method"] == "preamble",
        lambda r: r["method"] == "paragraph" and r["para_end"] != r["para_start"],
        lambda r: r["split_part"] is not None,
    ]
    picked = []
    for predicate in wanted[:n]:
        match = next((r for r in records if predicate(r) and r not in picked), None)
        if match:
            picked.append(match)
    return picked


def format_sample(r: dict) -> str:
    paras = f"paras {r['para_start']}-{r['para_end']}" if r["para_start"] else "no paras"
    part = f" part {r['split_part']}" if r["split_part"] else ""
    text = r["text"] if len(r["text"]) <= 600 else r["text"][:600] + " …"
    return (
        f"--- {r['doc_id']} #{r['chunk_index']} [{r['method']}] {paras}{part}, "
        f"pages {r['page_start']}-{r['page_end']}, {r['n_tokens']} tokens\n"
        f"HEADER: {r['header'] or '(none)'}\n{text}\n"
    )


# ------------------------------------------------------------------------------ I/O


def iter_extracted(extracted_dir: Path, year: int) -> Iterable[tuple[Path, dict]]:
    for path in sorted((extracted_dir / f"year={year}").glob("*.json")):
        yield path, json.loads(path.read_text(encoding="utf-8"))


def write_jsonl_atomic(path: Path, records: Iterable[dict]) -> int:
    """Write to a temp file, then os.replace(): readers never see a half-written file,
    and a crash leaves the previous complete file in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


# ----------------------------------------------------------------------------- run


@dataclass(frozen=True)
class RunConfig:
    years: tuple[int, ...]
    raw_dir: Path
    extracted_dir: Path
    chunks_dir: Path
    strategy: str
    include_header: bool
    tokenizer: str
    embed_tokenizer: str | None  # None -> skip truncation check
    max_embed_tokens: int
    limit: int | None  # first N docs per year (debugging)

    @property
    def variant(self) -> str:
        return self.strategy + ("" if self.include_header else "-noheader")


def run_year(year: int, rc: RunConfig, *, clean_cfg: CleanConfig, chunk_cfg: ChunkConfig,
             count_tokens: CountTokens, embed_counter, date_format: str,
             join_key: str) -> tuple[YearStats, list[dict]]:
    started = time.perf_counter()
    stats = YearStats(year)
    meta_rows = load_metadata(metadata_path(rc.raw_dir, year), join_key=join_key)
    all_records: list[dict] = []
    seen: list[str] = []

    for i, (path, record) in enumerate(iter_extracted(rc.extracted_dir, year)):
        if rc.limit is not None and i >= rc.limit:
            break
        if record.get("error"):
            stats.skipped_error += 1
            continue
        seen.append(record["doc_id"])
        try:
            out = process_doc(
                record, year=year, meta_rows=meta_rows, clean_cfg=clean_cfg,
                chunk_cfg=chunk_cfg, count_tokens=count_tokens,
                include_header=rc.include_header, date_format=date_format,
                variant=rc.variant,
            )
        except Exception:  # one bad doc must not kill a 1,000-doc run; it is reported
            logger.exception("failed: %s", path.name)
            stats.failed.append(record["doc_id"])
            continue
        stats.add(out, chunk_cfg.target_tokens if rc.strategy == "paragraph"
                  else chunk_cfg.fixed_size_tokens)
        all_records.extend(out.records)

    if rc.limit is None:  # with --limit, "no PDF" would list every unread row
        stats.no_pdf = unmatched_rows(meta_rows, seen)
        for doc_id in stats.no_pdf:
            logger.info("no_pdf: metadata row %s has no extracted PDF", doc_id)

    if embed_counter is not None and all_records:
        texts = [embed_text(r["header"], r["text"]) for r in all_records]
        stats.embed_tokens = embed_counter(texts)

    out_path = rc.chunks_dir / rc.variant / f"year={year}.jsonl"
    n = write_jsonl_atomic(out_path, all_records)
    stats.seconds = time.perf_counter() - started
    logger.info("year=%s: %s docs -> %s chunks -> %s", year, stats.docs, n, out_path)
    return stats, all_records


def run(rc: RunConfig, *, clean_cfg: CleanConfig, chunk_cfg: ChunkConfig,
        date_format: str, join_key: str) -> dict:
    count_tokens = make_token_counter(rc.tokenizer)
    embed_counter = make_embed_counter(rc.embed_tokenizer) if rc.embed_tokenizer else None
    report = {"variant": rc.variant, "chunker_version": CHUNKER_VERSION,
              "tokenizer": rc.tokenizer, "chunk_config": {
                  "strategy": chunk_cfg.strategy, "target_tokens": chunk_cfg.target_tokens,
                  "overlap_paragraphs": chunk_cfg.overlap_paragraphs,
                  "fixed_size_tokens": chunk_cfg.fixed_size_tokens,
                  "fixed_overlap_tokens": chunk_cfg.fixed_overlap_tokens},
              "years": []}
    samples: list[dict] = []
    for year in rc.years:
        stats, records = run_year(
            year, rc, clean_cfg=clean_cfg, chunk_cfg=chunk_cfg, count_tokens=count_tokens,
            embed_counter=embed_counter, date_format=date_format, join_key=join_key,
        )
        report["years"].append(stats.summary(rc.max_embed_tokens))
        if not samples:
            samples = pick_samples(records)
    report_path = rc.chunks_dir / rc.variant / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    report["samples"] = samples  # printed, not saved (report.json stays small)
    return report


def print_report(report: dict) -> None:
    print(f"\nvariant={report['variant']} chunker_version={report['chunker_version']} "
          f"tokenizer={report['tokenizer']}")
    for y in report["years"]:
        t = y["tokens"]
        print(f"\nyear={y['year']}: docs {y['docs']} (error records {y['skipped_error_records']},"
              f" failed {len(y['failed_docs'])}) -> chunks {y['chunks']} "
              f"({y['chunks_per_doc']}/doc) in {y['seconds']} s")
        print(f"  tokens avg {t['avg']} | p50 {t['p50']} | p95 {t['p95']} | max {t['max']} "
              f"| over target {t['over_target']}")
        print(f"  methods {y['methods']} | split-paragraph chunks "
              f"{y['split_paragraph_chunks']}")
        print(f"  docs by pattern {y['docs_by_pattern']} -> paragraph-chunked "
              f"{y['pct_docs_paragraph_chunked']}%")
        print(f"  multi-opinion docs {y['multi_opinion_docs']}")
        print(f"  most skipped candidates {y['most_skipped_candidates']}")
        print(f"  metadata match {y['metadata_match_rate']}% | no_pdf {y['no_pdf_rows']} | "
              f"bench {y['bench_source']}")
        print(f"  embed truncation {y['embed_truncation']}")
    print("\nSAMPLE CHUNKS")
    for sample in report.get("samples", []):
        print(format_sample(sample))


def main(argv: list[str] | None = None) -> int:
    from lexsc.config import settings
    from lexsc.logging_setup import setup_logging

    d, c = settings.data, settings.chunking
    parser = argparse.ArgumentParser(description="Clean + metadata + chunk -> JSONL.")
    parser.add_argument("--years", type=int, nargs="+", default=list(d.years))
    parser.add_argument("--raw-dir", type=Path, default=Path(d.raw_dir))
    parser.add_argument("--extracted-dir", type=Path, default=Path(d.extracted_dir))
    parser.add_argument("--chunks-dir", type=Path, default=Path(d.chunks_dir))
    parser.add_argument("--strategy", choices=("paragraph", "fixed"), default=c.strategy)
    parser.add_argument("--no-header", action="store_true",
                        help="ablation: chunk without the context header")
    parser.add_argument("--embed-tokenizer", default=DEFAULT_EMBED_TOKENIZER,
                        help="HF tokenizer for the truncation check ('' to skip)")
    parser.add_argument("--limit", type=int, default=None, help="first N docs per year")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    setup_logging(args.log_level, settings.log.json_logs)
    sys.stdout.reconfigure(encoding="utf-8")

    include_header = c.include_context_header and not args.no_header
    rc = RunConfig(
        years=tuple(args.years),
        raw_dir=args.raw_dir,
        extracted_dir=args.extracted_dir,
        chunks_dir=args.chunks_dir,
        strategy=args.strategy,
        include_header=include_header,
        tokenizer=c.tokenizer,
        embed_tokenizer=args.embed_tokenizer or None,
        max_embed_tokens=c.max_embed_tokens,
        limit=args.limit,
    )
    chunk_cfg = replace(ChunkConfig.from_settings(), strategy=args.strategy)
    report = run(rc, clean_cfg=CleanConfig.from_settings(), chunk_cfg=chunk_cfg,
                 date_format=d.date_format, join_key=d.metadata_join_key)
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
