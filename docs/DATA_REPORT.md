# LexSC — Data Report - Data exploration (2022–2023)

Source: public bucket `s3://indian-supreme-court-judgments` (CC-BY-4.0, ap-south-1).
Snapshot: tars 2026-01-15 (index.json `created_at` 2026-01-14), metadata parquet scraped
2025-06-12/13. Years profiled: **2022, 2023**. Every number below comes from
`scripts/explore_data.py` runs (JSON in `data/interim/explore/`); nothing is assumed.

| Stage | Command | Coverage |
|---|---|---|
| 1 | `explore_data.py stage1` | all metadata rows, both index.json files |
| 2 | `explore_data.py tar` | all tar members; magic bytes on ~200 + 5 smallest per year |
| 3 | `explore_data.py text --n 20` | 20 PDFs per year (2 smallest, 2 largest, 16 random, seed 42) |
| 4 | `explore_data.py join` | all rows / all PDFs |
| 5 | `explore_data.py paras --n 0` | **all 1,871 PDFs** |

---

## 1. Metadata parquet

`data/raw/metadata/parquet/year=YYYY/metadata.parquet`. One row group, about 1 MiB per year.

| | 2022 | 2023 |
|---|---|---|
| rows | 1,017 | 856 |
| columns | 18 | 18 (identical names + types) |
| exact duplicate rows | 0 | 0 |

**All 18 columns are Arrow `string`**: dates and years too, so parse them explicitly.

| column | null % | empty % | distinct (2022 / 2023) | notes |
|---|---|---|---|---|
| `title` | 0 | 0 | 1013 / 853 | `PETITIONER versus RESPONDENT`, upper case; double spaces; `@` aliases |
| `petitioner` | 0 | 0 | 940 / 793 | |
| `respondent` | 0 | 0 | 889 / 708 | |
| `description` | 0 | **100** | 1 | always `""` → drop |
| `judge` | 0 | 0 / 0.58 | 58 / 74 | inconsistent: `M.R. SHAH` vs `BHUSHAN RAMKRISHNA GAVAI`; sometimes 1 name, sometimes full bench |
| `author_judge` | **100** | — | 0 | → drop |
| `citation` | 0 | 0 | **unique** | `[2022] 15 S.C.R. 1066` (SCR year, volume, start page) |
| `case_id` | 0 | 0 | 1012 / 851 | neutral citation `2022 INSC 737`; **not unique** (§5) |
| `cnr` | 0 | 0 | **unique** | `ESCR010008062022` |
| `decision_date` | 0 | 0 | 201 / 180 | `DD-MM-YYYY` text, 100% parse with `%d-%m-%Y` |
| `disposal_nature` | 0 | 0.88 / 1.29 | 9 / 11 | e.g. `Appeal(s) allowed`, `Disposed off` (sic) |
| `court` | 0 | 0 | 1 | constant `Supreme Court of India` → drop |
| `available_languages` | 0 | 0 | 32 / 69 | `ENG,HIN,PUN` |
| `raw_html` | 0 | 0 | unique | scraped `<select>` widget (≤5.8 KB); only repeats `path` → drop |
| `path` | 0 | 0 | **unique** | `2022_15_1066_1116` = **join key** (§5) |
| `nc_display` | 0 | 0 | 1012 / 851 | `2022INSC737`, `case_id` without spaces |
| `scraped_at` | 0 | 0 | unique | ISO timestamp, lineage |
| `year` | 0 | 0 | 1 | equals folder year |

## 2. index.json

`data/raw/tar/year=YYYY/english/english.index.json` (33.8 / 28.4 KiB). It's a fixed-schema
manifest, not metadata:

```json
{"year": 2022, "archive_type": "english", "file_count": 1017, "total_size": 450959360,
 "total_size_human": "430.07 MB", "created_at": "...", "updated_at": "...",
 "parts": [{"name": "english.tar", "files": ["2022_13_1064_1072_EN.pdf", "..."],
            "file_count": 1017, "size": 450959360, "size_human": "...", "created_at": "..."}]}
```

`parts[].files` lists exactly the tar members (both years: 1017/1017, 854/854). It is useful
only for years split into several `part-*.tar` files, to find which tar holds a PDF. It
plays no part in the metadata join.

## 3. Tar contents

| | 2022 | 2023 |
|---|---|---|
| tar size | 430.1 MiB | 382.3 MiB |
| members | 1,017 files, 0 dirs | 854 files, 0 dirs |
| extensions | 100% `.pdf` | 100% `.pdf` |
| folders inside tar | 1 (root) | 1 (root) |
| duplicate basenames | 0 | 0 |
| filename shape | 100% `YYYY_VOL_START_END_EN.pdf` | 100% same |
| size min / p50 / p95 / max | 39 KiB / 275 KiB / 1.2 MiB / 10.2 MiB | 89 KiB / 303 KiB / 1.1 MiB / 8.3 MiB |
| magic-byte check (`%PDF-`) | 204/204 OK | 203/203 OK |

The filename is the *Supreme Court Reports* page range: `2022_13_1064_1072` = 2022, volume 13,
pp. 1064–1072.

## 4. Sample judgment text

PyMuPDF `get_text("text")`, PDFs read from the tar in memory. 20 per year.

| | 2022 | 2023 |
|---|---|---|
| extraction errors / encrypted | 0 / 0 | 0 / 0 |
| pages p50 / max | 16 / 381 | 12 / 222 |
| avg chars/page p5 / p50 | 1,787 / 2,219 | 1,666 / 2,103 |
| `needs_ocr` (avg < 200 chars/page) | 0 / 20 | 0 / 20 |
| extraction time p50 / max | 27 / 599 ms | 16 / 527 ms |
| producers | iLovePDF 17, PDFium 3 | iLovePDF 18, Ghostscript 1, Online2PDF 1 |

Reading order is correct with the default `get_text("text")`.

**Two page layouts:**
- **Old SCR print layout** (all 2022 samples, ~12/20 of 2023):
  - margin line letters `A`…`H` as separate lines on every page
  - a page-number line
  - **running headers that alternate between pages**: `SUPREME COURT REPORTS` + `[2022] 16 S.C.R.` on
    one side, case title + `[AUTHOR, J.]` on the other
  - headnote → `Case Law Reference` → jurisdiction/counsel →
    `The Judgment of the Court was delivered by` / `M. R. SHAH, J.` → `1. …`
- **New 2023 layout:**
  - `[2023] 11 S.C.R. 34 : 2023 INSC 675`
  - `CASE DETAILS`, `HEADNOTES`, `Issue for consideration` (headnotes cite `[Paras 16 and 17]`)
  - `OTHER CASE DETAILS INCLUDING IMPUGNED ORDER AND APPEARANCES`
  - `JUDGMENT / ORDER OF THE SUPREME COURT` → `1. …`

**What cleaning must handle** (input to Phase 3 `clean.py`):

| issue | evidence | consequence |
|---|---|---|
| margin letters A–H, page-number lines | repeat on >50% of pages in 19–20/20 docs | removed by the ">50% of pages" rule |
| running headers | alternate odd/even pages (~50% each) | **missed** by a plain >50% rule → odd/even-aware rule or explicit SCR header patterns |
| page furniture mid-paragraph | case title, `[AUTHOR, J.]`, A–H, page no., SCR header between two halves of a sentence | must be removed so paragraphs flow across pages |
| ligatures + stray space | `oﬀ ence`, `ﬁ ne`, `identiﬁ ed` (U+FB00/FB01) | NFKC alone gives `fi ne`; also rejoin ligature + space + lowercase. Otherwise BM25 indexes the tokens `fi`, `ne` |
| line-break hyphenation | 0–5/doc typical; outliers 131 and 61 | inspect before de-hyphenating; real hyphens exist (`357-A`) |
| inline footnotes | `11 Hereinafter also referred to as …`; markers glued to numbers (`Evidence Act, 187211`) | known issue; footnote lines resemble `1 The…` paragraphs |
| image-heavy pages | `2023_6_992_1045`: 7.6 MiB, 54 pages, avg 430 chars/page; some pages ~57 chars | doc-level average hides them → store chars **per page** |
| headnotes are editorial | written by SCR editors, not the court | headnote = its own labelled chunk; paragraph numbers apply to the body only |

## 5. Join key and match rate

**Confirmed: `doc_id = metadata.path = PDF filename stem minus "_EN"`.**

| | key rule | metadata rows matched | PDFs matched | `citation` agrees with `path` |
|---|---|---|---|---|
| 2022 | `path == stem` | 0 / 1017 | 0 / 1017 | |
| 2022 | **`path == stem − "_EN"`** | **1017 / 1017 (100%)** | **1017 / 1017 (100%)** | 1017 / 1017 |
| 2023 | **`path == stem − "_EN"`** | **854 / 856 (99.77%)** | **854 / 854 (100%)** | 856 / 856 |

**Metadata rows with no PDF (2023)**: these are missing from the source dataset itself (not in the tar or in index.json):
- `2023_10_160_288`: *Mohd. Naushad v. State (NCT of Delhi)*, 2023 INSC 605
- `2023_3_30_compressed`: *Roopwanti v. State of Haryana*, 2023 INSC 157 (malformed path)

→ `metadata.py` skips these and logs them as `no_pdf`. It never guesses or repairs a path.

**`case_id` is not a judgment ID.** Duplicate groups: 4 (2022), 3 (2023).
- **Companion matters** (same date + judge, different parties, separate reports): 2022 INSC 614,
  2022 INSC 872, 2023 INSC 108 (4 PDFs), 2023 INSC 496.
- **Apparent metadata errors**:
  - 2022 INSC 1180 = *Bikram Chatterji v. Union of India* (two consecutive PDFs
    `9_207_238` + `9_239_254`) **plus** an unrelated *T.J. Parameshwarappa* row (different date, judge).
  - 2022 INSC 740 = *X v. Principal Secretary, Health* on **two different dates** (21-07 and 29-09-2022).
- **Unresolved**: 2023 INSC 399 (MSEDCL; same date + judge; vols 7 and 5). It's either a companion matter or the same judgment published twice.

→ `case_id` is stored on each chunk but never used to group or deduplicate. In evaluation, `relevant_doc_ids` are `path`
values. A judgment split across PDFs (Bikram Chatterji) lists every part.

**Dates.** 0 unparseable with `%d-%m-%Y`. Decision year equals the folder (SCR report) year for every row:
2022-01-03..2022-12-16 and 2023-01-02..2023-12-15. Re-check this when adding years. The year filter
uses the year of `decision_date`.

## 6. Paragraph numbering

Measured on **all 1,017 + 854 PDFs**, body text only.

**Body start**, tried tier by tier:

| tier | pattern | 2022 | 2023 |
|---|---|---|---|
| 1 phrase | `(?i)\bof the Court (?:was\|were) delivered\b` | 926 | 525 |
| 1 phrase | `JUDGMENT\s*/\s*ORDER OF THE SUPREME COURT` | — | 306 |
| 2 heading line (whole line, caps) | `^(?:J\s*U\s*D\s*G\s*E?\s*M\s*E\s*N\s*T\|O\s*R\s*D\s*E\s*R)$` | 52 | 13 |
| 3 first paragraph | `^1(?:\.0)?\.\s+\S` | 35 | 7 |
| none (whole text used) | | 4 | 3 |

**Candidates**: % of docs with ≥ 3 paragraphs in sequence, and greedy precision:

| candidate | regex | 2022 | 2023 |
|---|---|---|---|
| **primary** | `^(\d{1,3})(?:\.0)?\.\s+\S` | 98.3% / 76.2% | 98.6% / 79.8% |
| `1.` only | `^(\d{1,3})\.\s+\S` | 97.9% / 76.1% | 98.6% / 79.8% |
| number alone on line | `^(\d{1,3})\.$` | 6.5% / 78.4% | 9.6% / 89.1% |
| `(1)` / `1)` | `^\(?(\d{1,3})\)\s` | 28.3% / 71.2% | 28.2% / 74.1% |
| `1 The` (no dot) | `^(\d{1,3})\s+[A-Z"“‘(]` | 44.4% / 71.3% | 24.7% / **48.8%** |

**Strategy actually used per judgment** (first with ≥ 3 in sequence):

| method | 2022 | 2023 | total |
|---|---|---|---|
| primary `1.` / `1.0.` | 1,000 | 842 | **1,842 (98.45%)** |
| `(1)` / `1)` | 12 | 6 | 18 |
| `1 The` | 1 | 2 | 3 |
| token chunks, page citations | 4 | 4 | **8 (0.43%)** |

Token-fallback judgments are short orders in unnumbered prose (e.g. `2022_2_819_819`, a 1-page corrigendum).

**Why greedy precision (~76–80%) understates the true figure:** the measuring tracker never
re-examines a decision, so one wrong accept makes it flag the real paragraphs that follow as false positives. The real
false-positive sources are:
- quoted paragraphs from other judgments or reports (look identical, e.g. `53.`–`60.` from a Law Commission report)
- quoted statute sections ending in `.—` (`18. Jurisdiction of Rent Tribunal.—`)
- elided quotes (`16. ….. the loan`, `9. xxx`)
- leading zeros (`03. That this complaint`)
- numbered ALL-CAPS section headings (`2. THE SNJPC’S REPORT …`)
- table-of-contents lines with dot leaders (`8. Consequential Directions……50`)

**Structure:**
- sub-paragraphs `35.2.`, `31.2.1.`: 508/1017 and 404/854 docs. They stay inside their parent paragraph.
- numbering restarts at 1: 127/1017 (12.5%) and 116/854 (13.6%). These are separate opinions, plus some fake list `1.`s. The odd-page running header names the author (`[DINESH MAHESHWARI, J.]`).
- headnote paragraph references `[Paras …]`: 769/1017 and 640/854 docs. A possible evaluation signal.

## 7. Confirmed decisions

| decision | value | evidence |
|---|---|---|
| join key | `doc_id = path = stem − "_EN"`; no-PDF rows skipped + logged | §5 |
| `case_id` | stored only; never group/dedupe on it | §5 |
| dates | `decision_date` parsed with `%d-%m-%Y`; year filter on decision year | §5 |
| paragraph regex | `^(\d{1,3})(?:\.0)?\.\s+\S` on cleaned body lines | §6 |
| fallbacks | `(1)` → `1 The` → token chunks with page citations; each only if the previous finds < 3 paragraphs in sequence | §6 |
| body start | tiered markers (§6) | §6 |
| column mapping | title/petitioner/respondent, judge, decision_date, citation + case_id, disposal_nature, cnr + scraped_at; drop description, author_judge, court, raw_html, nc_display, available_languages, year | §1 |

**Carried into Phase 3–4:**
- `clean.py`:
  - remove alternating headers, page furniture, A–H letters and page numbers
  - fix ligatures
  - join a line that is just `N.` to the next line
  - de-hyphenate only after checking examples
- `extract.py`: chars per page plus share of low-text pages, not only the doc average
- `chunk.py`:
  - select a sequence-consistent numbering chain, not greedy
  - skip `.—` statute headings, ALL-CAPS headings and dot-leader TOC lines
  - record an opinion/restart index
  - headnote as its own labelled chunk
- `metadata.py`: bench from the PDF `[… JJ.]` line vs the `judge` column; name normalisation

## 8. Open issues / caveats

- Stage 3 text statistics come from a sample (40 PDFs). Paragraph and join statistics cover every PDF.
- 2023 INSC 399: companion matter or the same judgment published twice? Unresolved.
- Two `case_id` groups look like metadata errors in the source data (2022 INSC 1180, 740).
- All facts are for 2022–2023 only. Re-run `join`, `paras` and `text` when extending to 2010–2025
  or adding pre-2000 OCR'd judgments, whose layout, numbering and OCR needs will differ.
- `needs_ocr` threshold 200 flagged nothing. Per-page checks are still needed (`2023_6_992_1045`).
- Inline footnotes look like `1 The…` paragraphs and stick to numbers (`187211`). Not handled yet.
- Bench: the metadata `judge` column is inconsistent. The PDF bench line is a better source; verify in Phase 4.

## Extraction (Phase 3, extractor_version 1, PyMuPDF 2.2)
- 2022: 1,017 PDFs, 2023: 854 PDFs -> 1,871 JSONs; 0 errors, 0 duplicates.
- needs_ocr (avg chars/page < 200): 0 docs.
- Docs with >=1 page under 200 chars: 29 (2022), 24 (2023) = 53 (2.8%).
- Speed: p50 22 ms/PDF, max 595 ms (first call includes warm-up); full run ~67 s.

## Cleaning inputs (Phase 3, scripts/inspect_cleaning.py)
- Near-empty pages: 316 in 53 docs; ~311 are image-only (furniture + running header, body is an
  image: tables/annexures) -> content missing from text; per-page OCR backlog. 5 = real last pages.
- Line-end hyphens: 7,036 in 1,368/1,871 docs. Corpus vote: keep 5,603 (80%), join 726, unknown
  689, tie 18 -> mostly real compounds (sub-section, money-laundering). Digit breaks ("357-"/"A"):
  1,638. Pages ending in "-": 257.
- Repeated lines (frac 0.5): page number in 1,846/1,846 docs (>=4 pages), A..H in 1,542, SCR header
  globally in 1,277 but odd/even-only in 568. Author headers "[NAME, J.]" odd/even-only, often glued
  to the title line; running title sits at the END of odd-page text. Parity repetition also flags
  body sentences quoted in the headnote -> must be restricted.
- Ligatures: 304 docs (16%), 39,990 (ﬁ 23,959, ﬀ 9,385, ﬃ 5,335, ﬂ 1,261, ﬄ 50); 33,372 followed
  by a stray space ("conﬁ rming", "oﬀ ences").Vocabulary vote: join 32,898, apart 318, unknown 156;
  manual review of top apart/unknown cases: all artifacts (plaintiff|s, fl|ed, off|end, Muzaffarabad)
  -> rule: always rejoin "<ligature> <lowercase>", then NFKC.

## Cleaning results (Phase 3, clean.py on all 1,871 docs)
- body_start: marker 1,757 | heading 65 | first_para 42 | none 7 (= Phase 2 counts).
- Removed: margin letters 274,026; page numbers 44,313; SCR header lines 41,434; author headers
  15,355; repeated titles (odd/even-only) 17,960; repeated titles (global) 4,702.
  (Repeat keys ignore a trailing "[AUTHOR, J.]": +1,824 title lines vs the first version.)
- Repaired: ligature splits 33,372; control chars 1,219; "N." line joins 2,103;
  line-end hyphens kept 8,955 / dropped 299.
- Pages empty after cleaning: 288 in 45 docs (image-only pages). Non-empty near-empty pages (28)
  reviewed by hand: table/annexure headings, sign-offs, body text

## Chunking (Phase 4, chunker v2)
| variant | 2022 chunks | 2023 chunks | avg / p95 tokens | bge truncation |
|---|---|---|---|---|
| paragraph | 52,092 | 44,645 | 325 / 398 | 0.10% / 0.14% |
| paragraph-noheader | 43,063 | 36,873 | 307 / 398 | 0.10% / 0.15% |
| fixed | 41,751 | 35,573 | 396 / 400 | 0.17% / 0.25% |

Docs by paragraph pattern: primary 998/846, paren 12/4, space_cap 2/1, unnumbered 5/3
(99.51% / 99.65% paragraph-chunked). Multi-opinion docs: 6 / 20. Metadata match 100%;
no_pdf rows 2023_10_160_288, 2023_3_30_compressed; bench from PDF line 998/1017, 841/854.