"""Phase 5 "done when" evidence: 5 queries x (dense | sparse | hybrid | hybrid + rerank).

For each query it shows the top results of every configuration side by side (short case
title + pinpoint paragraphs + score), the gate verdict, and warm per-stage latency, and
writes the same as a markdown report you can commit and link from the README:

    uv run python scripts/search_demo.py [--variant paragraph] [--top 5]
        [--rerank-model NAME ...] [--queries-file FILE.jsonl] [--out docs/search_demo.md]

Default queries cover the golden-set categories planned for Phase 6: doctrine, statute,
case-specific, filtered, and one question the corpus cannot answer (must ABSTAIN).
This is a qualitative look; the measured comparison (Recall/MRR/nDCG, p50/p95) is Phase 6.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from lexsc.config import PROJECT_ROOT, settings
from lexsc.logging_setup import setup_logging
from lexsc.retrieval.hybrid import MODES, Candidate, HybridRetriever, SearchFilters
from lexsc.retrieval.rerank import FastEmbedReranker, RerankStage

DEFAULT_QUERIES = [
    {"category": "doctrine", "query": "Can a conviction rest solely on a dying declaration?"},
    {"category": "statute", "query": "Section 498A IPC cruelty and dowry demand"},
    {"category": "case-specific",
     "query": "Can a High Court grant transit anticipatory bail for an FIR in another state?"},
    {"category": "filtered", "query": "anticipatory bail", "year_from": 2023, "year_to": 2023},
    {"category": "unanswerable",
     "query": "What is the fine for jaywalking in Mumbai under the Motor Vehicles Act?"},
]


@dataclass
class Column:
    """One configuration's answer to one query."""

    name: str
    rows: list[tuple[Candidate, float | None]]  # (candidate, displayed score)
    ms: dict[str, float]
    verdict: str = ""
    notes: list[str] = field(default_factory=list)


def short_title(title: str | None, doc_id: str, n: int = 24) -> str:
    """'UTTAM versus THE STATE OF MAHARASHTRA' -> 'Uttam' (first party, readable width)."""
    if not title:
        return doc_id
    first = re.split(r"\s+(?:versus|v\.?|vs\.?)\s+", title, maxsplit=1, flags=re.I)[0]
    first = first.split("@")[0].strip().title()
    return first if len(first) <= n else first[: n - 1] + "…"


def cell(c: Candidate, score: float | None) -> str:
    para = c.paragraphs.replace("paras ", "p").replace("para ", "p")
    s = "" if score is None else f" ({score:.3g})"  # 0.999 stays 0.999, 29.09 -> 29.1
    return f"{short_title(c.payload.get('title'), c.doc_id)} {para}{s}"


def run_query(
    spec: dict, retriever: HybridRetriever, stages: dict[str, RerankStage], top: int
) -> list[Column]:
    filters = SearchFilters(spec.get("year_from"), spec.get("year_to"),
                            tuple(spec.get("judges", ())))
    q = spec["query"]
    columns = []
    for mode in MODES:
        res = retriever.search(q, filters=filters, mode=mode)
        columns.append(Column(mode, [(c, c.score) for c in res.candidates[:top]],
                              dict(res.timings_ms), notes=res.notes))
    hybrid = retriever.search(q, filters=filters, mode="hybrid")  # same input for every reranker
    for label, stage in stages.items():
        rr = stage.run(q, hybrid.candidates)
        verdict = {True: "CONFIDENT", False: "ABSTAIN", None: "n/a"}[rr.confident]
        best = "-" if rr.best_score is None else f"{rr.best_score:.3f}"
        columns.append(Column(label, [(p.candidate, p.score) for p in rr.passages[:top]],
                              {**hybrid.timings_ms, **rr.timings_ms},
                              verdict=f"{verdict} (best {best})"))
    return columns


def total_ms(col: Column) -> float:
    return sum(col.ms.values())


def render_markdown(results: list[tuple[dict, list[Column]]], variant: str, top: int) -> str:
    out = [f"# Phase 5 search demo ({date.today().isoformat()})", "",
           f"Collection `{settings.qdrant.collection_for(variant)}`, top {top} per "
           f"configuration. Cell = first party, pinpoint paragraphs (`p16`, `p9-10`) or chunk "
           f"type, score. Scores are NOT comparable across columns (cosine / BM25 / RRF / "
           f"sigmoid of cross-encoder logit). Latency = warm, in-process, query embedding + "
           f"search (+ rerank).", ""]
    for spec, cols in results:
        flt = {k: spec[k] for k in ("year_from", "year_to", "judges") if spec.get(k)}
        out += [f"## [{spec['category']}] {spec['query']}" + (f"  — filter {flt}" if flt else ""),
                ""]
        out.append("| # | " + " | ".join(c.name for c in cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        for i in range(top):
            cells = [cell(*c.rows[i]) if i < len(c.rows) else "" for c in cols]
            out.append(f"| {i + 1} | " + " | ".join(cells) + " |")
        out.append("| ms | " + " | ".join(f"{total_ms(c):.0f}" for c in cols) + " |")
        gates = [f"{c.name}: {c.verdict}" for c in cols if c.verdict]
        notes = [f"{c.name}: {'; '.join(c.notes)}" for c in cols if c.notes]
        out += ["", "Gate: " + " · ".join(gates)] if gates else [""]
        out += ["Notes: " + " · ".join(notes)] if notes else []
        out.append("")
    # Latency summary across the queries (informational; Phase 6 reports p50/p95 properly).
    names = [c.name for c in results[0][1]]
    out += ["## Latency across these queries (ms, warm)", "",
            "| configuration | median | max |", "|---|---|---|"]
    for i, name in enumerate(names):
        t = [total_ms(cols[i]) for _, cols in results]
        out.append(f"| {name} | {statistics.median(t):.0f} | {max(t):.0f} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5 qualitative search demo.")
    parser.add_argument("--variant", default=settings.qdrant.variant)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--rerank-model", action="append", default=[],
                        help="extra cross-encoder(s) to compare, e.g. BAAI/bge-reranker-base")
    parser.add_argument("--queries-file", type=Path,
                        help="JSONL: {category, query, year_from?, year_to?, judges?}")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "search_demo.md")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)
    setup_logging(args.log_level, settings.log.json_logs)
    sys.stdout.reconfigure(encoding="utf-8")

    queries = DEFAULT_QUERIES
    if args.queries_file:
        lines = args.queries_file.read_text(encoding="utf-8-sig").splitlines()
        queries = [json.loads(line) for line in lines if line.strip()]

    t0 = time.perf_counter()
    retriever = HybridRetriever.from_settings(settings, variant=args.variant)
    stages = {f"hybrid+{settings.rerank.model.split('/')[-1]}": RerankStage.from_settings(settings)}
    r = settings.rerank
    for name in args.rerank_model:
        model = FastEmbedReranker.load(name, cache_dir=settings.embedding.cache_dir,
                                       threads=settings.embedding.threads, batch_size=r.batch_size)
        stages[f"hybrid+{name.split('/')[-1]}"] = RerankStage(
            model, candidates=r.candidates, top_n=r.top_n, include_header=r.include_header,
            min_score=settings.gate.min_rerank_score, min_sources=settings.gate.min_sources)
    print(f"models loaded in {time.perf_counter() - t0:.1f}s; warming up...")
    # Warm-up: first query pays connection + ONNX buffer allocation; keep it out of timings.
    warm = retriever.search(queries[0]["query"])
    for stage in stages.values():
        stage.run(queries[0]["query"], warm.candidates)

    results = []
    try:
        for spec in queries:
            cols = run_query(spec, retriever, stages, args.top)
            results.append((spec, cols))
            print(f"\n[{spec['category']}] {spec['query']}")
            for c in cols:
                top1 = cell(*c.rows[0]) if c.rows else "(no results)"
                print(f"  {c.name:<34} {total_ms(c):7.0f} ms  top1: {top1}  {c.verdict}")
    finally:
        retriever.client.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(results, args.variant, args.top), encoding="utf-8")
    print(f"\nreport -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
