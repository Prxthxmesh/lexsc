"""Case metadata for chunks: parquet join + bench + context header (Phase 4).

Joins each extracted judgment to its row in metadata/parquet/year=YYYY/metadata.parquet
on the confirmed key (parquet `path` == PDF stem minus "_EN" == our doc_id), parses the
bench from the judgment's own page-1 line "[A AND B, JJ.]", and builds the context header
that is prepended to every chunk before embedding.

Pure functions except load_metadata() (reads parquet) and main() (summary CLI).
Unmatched docs are never dropped: they get matched=False and a fallback header.

CLI (summary over extracted docs; read-only):
    uv run python -m lexsc.ingest.metadata --years 2022 2023 [--examples 5]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Columns confirmed in Phase 2 as worth keeping (DATA_REPORT column mapping).
KEEP_COLUMNS = (
    "path", "title", "petitioner", "respondent", "judge", "decision_date", "citation",
    "case_id", "disposal_nature", "cnr", "scraped_at",
)

# Long titles would eat the chunk budget (the header is counted in the 400 tokens).
MAX_TITLE_CHARS = 200

# Page-1 bench line kept by clean.py, e.g. "[M. R. SHAH AND M. M. SUNDRESH, JJ.]" or
# "[DR. DHANANJAYA Y CHANDRACHUD, CJI, J. B. PARDIWALA AND MANOJ MISRA, JJ.]".
# [^\[\]] stops at brackets, so "[2022] 15 S.C.R. 1066" and "[Paras 3, 4]" never match
# (no J./JJ./CJI before "]"). re.S: long benches wrap onto a second line.
BENCH_LINE = re.compile(r"\[([^\[\]]{3,400}?),\s*(?:JJ|J|CJI)\.?\s*\]", re.S)
_NAME_SEPARATORS = re.compile(r",|\s+AND\s+|\s*&\s*")
_ROLE_TOKENS = {"J", "J.", "JJ", "JJ.", "CJI", "CJI."}
_TRAILING_ROLE = re.compile(r"\s+(?:CJI|JJ?)\.?$", re.I)


@dataclass(frozen=True)
class CaseMeta:
    doc_id: str
    year: int  # SCR volume year (from the doc_id / tar), not the decision year
    matched: bool  # False -> no parquet row; header falls back to doc_id
    title: str | None
    petitioner: str | None
    respondent: str | None
    citation: str | None  # "[2022] 1 S.C.R. 182"
    decision_date: str | None  # ISO "2022-01-04" (parsed from DD-MM-YYYY)
    case_id: str | None  # NOT unique (companion matters): payload only, never a key
    cnr: str | None
    disposal_nature: str | None
    meta_judge: str | None  # raw parquet `judge` (seems to be author(s), not full bench)
    bench: tuple[str, ...]  # judges, PDF line preferred
    bench_source: str  # "pdf" | "metadata" | "none"

    def payload(self) -> dict:
        """Fields stored with every chunk (Qdrant payload / JSONL)."""
        return {
            "doc_id": self.doc_id,
            "year": self.year,
            "meta_matched": self.matched,
            "title": self.title,
            "petitioner": self.petitioner,
            "respondent": self.respondent,
            "citation": self.citation,
            "decision_date": self.decision_date,
            "case_id": self.case_id,
            "cnr": self.cnr,
            "disposal_nature": self.disposal_nature,
            "bench": list(self.bench),
            "bench_source": self.bench_source,
        }


# --------------------------------------------------------------------------- parsing


def _clean_value(value: object) -> str | None:
    """pandas gives pd.NA / NaN / "" for missing strings; normalise all of them to None."""
    if value is None:
        return None
    try:
        if value != value:  # NaN is the only value not equal to itself
            return None
    except (TypeError, ValueError):  # pd.NA raises on bool(): treat as missing
        return None
    text = " ".join(str(value).split())
    return text or None


def parse_date(value: str | None, fmt: str) -> str | None:
    """'21-07-2022' with '%d-%m-%Y' -> '2022-07-21'. Bad/missing -> None (logged by caller)."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), fmt).date().isoformat()
    except ValueError:
        return None


def split_judges(names: str | None) -> tuple[str, ...]:
    """'D.Y. CHANDRACHUD, A.S. BOPANNA' or 'A AND B, JJ' -> ('D.Y. CHANDRACHUD', ...)."""
    if not names:
        return ()
    parts = (" ".join(part.split()) for part in _NAME_SEPARATORS.split(names))
    # "UDAY UMESH LALIT CJI" (no comma before the role) -> "UDAY UMESH LALIT"
    parts = (_TRAILING_ROLE.sub("", p) for p in parts)
    return tuple(p for p in parts if p and p.upper() not in _ROLE_TOKENS)


def parse_bench_line(headnote: str) -> tuple[str, ...]:
    """Judges from the FIRST "[..., J./JJ./CJI]" bracket in the headnote, or ()."""
    match = BENCH_LINE.search(headnote)
    return split_judges(match.group(1)) if match else ()


def name_key(name: str) -> str:
    """Spacing-insensitive key: 'M. R. SHAH' and 'M.R. SHAH' -> 'M.R.SHAH'."""
    return re.sub(r"[\s.]+", ".", name.upper()).strip(".")


def judges_agree(meta: CaseMeta) -> bool | None:
    """Do all parquet judge names appear in the PDF bench? None if not comparable.
    Reported by the pipeline as a data-quality signal, never used to pick a value."""
    if meta.bench_source != "pdf" or not meta.meta_judge:
        return None
    bench_keys = {name_key(b) for b in meta.bench}
    return all(name_key(j) in bench_keys for j in split_judges(meta.meta_judge))


# ---------------------------------------------------------------------- build + header


def build_case_meta(
    doc_id: str,
    year: int,
    row: Mapping[str, object] | None,
    headnote: str,
    *,
    date_format: str,
) -> CaseMeta:
    """Combine one parquet row (or None) with the judgment's headnote text."""
    get = (lambda key: _clean_value(row.get(key))) if row is not None else (lambda key: None)

    bench = parse_bench_line(headnote)
    bench_source = "pdf"
    if not bench:  # fall back to parquet `judge` (may be author-only)
        bench = split_judges(get("judge"))
        bench_source = "metadata" if bench else "none"

    return CaseMeta(
        doc_id=doc_id,
        year=year,
        matched=row is not None,
        title=get("title"),
        petitioner=get("petitioner"),
        respondent=get("respondent"),
        citation=get("citation"),
        decision_date=parse_date(get("decision_date"), date_format),
        case_id=get("case_id"),
        cnr=get("cnr"),
        disposal_nature=get("disposal_nature"),
        meta_judge=get("judge"),
        bench=bench,
        bench_source=bench_source,
    )


def short_title(title: str) -> str:
    """'A & ORS. versus B' -> 'A & ORS. v. B', capped at MAX_TITLE_CHARS."""
    title = re.sub(r"\s+versus\s+", " v. ", title, flags=re.I)
    if len(title) > MAX_TITLE_CHARS:
        title = title[: MAX_TITLE_CHARS - 1].rstrip() + "…"
    return title


def context_header(meta: CaseMeta) -> str:
    """One line of case context prepended to every chunk before embedding.

    'RAJASTHAN MARUDHARA GRAMIN BANK v. RAMESH CHANDRA MEENA, [2022] 1 S.C.R. 182
     (decided 2022-01-04). Bench: M. R. SHAH, B. V. NAGARATHNA.'
    Why: "appeal dismissed" or "we agree with the High Court" is unsearchable without
    knowing which case it belongs to; the header puts that context into the vector.
    """
    title = short_title(meta.title) if meta.title else f"Supreme Court judgment {meta.doc_id}"
    parts = [title]
    if meta.citation:
        parts.append(f", {meta.citation}")
    if meta.decision_date:
        parts.append(f" (decided {meta.decision_date})")
    parts.append(".")
    if meta.bench:
        parts.append(f" Bench: {', '.join(meta.bench)}.")
    return "".join(parts)


# --------------------------------------------------------------------------------- I/O


def metadata_path(raw_dir: Path, year: int) -> Path:
    return raw_dir / "metadata" / "parquet" / f"year={year}" / "metadata.parquet"


def load_metadata(path: Path, *, join_key: str = "path") -> dict[str, dict]:
    """Read one year's parquet -> {join_key value: row dict} with only KEEP_COLUMNS.

    Raises if columns are missing or the join key is not unique: both would silently
    attach the wrong case to a judgment, which is worse than failing.
    """
    import pandas as pd  # local import: pure functions above stay importable without it

    df = pd.read_parquet(path)
    missing = [c for c in (*KEEP_COLUMNS, join_key) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    dupes = df[join_key][df[join_key].duplicated()].tolist()
    if dupes:
        raise ValueError(f"{path}: join key {join_key!r} not unique, e.g. {dupes[:3]}")
    columns = list(dict.fromkeys((*KEEP_COLUMNS, join_key)))
    rows = df[columns].to_dict("records")
    return {str(row[join_key]): row for row in rows}


def unmatched_rows(meta_by_key: Mapping[str, dict], doc_ids: Iterable[str]) -> list[str]:
    """Parquet rows with no PDF (the known 2023 'no_pdf' cases), sorted."""
    return sorted(set(meta_by_key) - set(doc_ids))


# --------------------------------------------------------------------------------- CLI


def _summary(years: list[int], examples: int) -> None:
    """Join report over already-extracted docs. Read-only; pipeline.py does the real run."""
    from lexsc.config import settings
    from lexsc.ingest.clean import CleanConfig, clean_pages

    clean_cfg = CleanConfig.from_settings()
    data = settings.data
    for year in years:
        meta_by_key = load_metadata(metadata_path(Path(data.raw_dir), year),
                                    join_key=data.metadata_join_key)
        files = sorted((Path(data.extracted_dir) / f"year={year}").glob("*.json"))
        sources, agree, seen, shown = Counter(), Counter(), [], 0
        n_matched = 0
        for f in files:
            record = json.loads(f.read_text(encoding="utf-8"))
            if record.get("error"):
                continue
            doc_id = record["doc_id"]
            seen.append(doc_id)
            clean = clean_pages(record["pages"], clean_cfg)
            meta = build_case_meta(doc_id, year, meta_by_key.get(doc_id), clean.headnote,
                                   date_format=data.date_format)
            n_matched += meta.matched
            sources[meta.bench_source] += 1
            agree[judges_agree(meta)] += 1
            if shown < examples:
                print(f"  {doc_id}: {context_header(meta)}")
                shown += 1
            if meta.bench_source != "pdf":
                logger.info("no PDF bench line: %s (source=%s)", doc_id, meta.bench_source)
        no_pdf = unmatched_rows(meta_by_key, seen)
        print(f"year={year}: docs {len(seen)} | matched {n_matched} "
              f"({n_matched / max(len(seen), 1):.1%}) | no_pdf rows {no_pdf}")
        print(f"  bench_source {dict(sources)} | parquet judges in PDF bench "
              f"yes={agree[True]} no={agree[False]} n/a={agree[None]}")


def main(argv: list[str] | None = None) -> int:
    from lexsc.config import settings
    from lexsc.logging_setup import setup_logging

    parser = argparse.ArgumentParser(description="Metadata join summary (read-only).")
    parser.add_argument("--years", type=int, nargs="+", default=list(settings.data.years))
    parser.add_argument("--examples", type=int, default=5, help="headers to print per year")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)
    setup_logging(args.log_level, settings.log.json_logs)
    sys.stdout.reconfigure(encoding="utf-8")
    _summary(args.years, args.examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
