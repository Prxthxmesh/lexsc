## — Data exploration (2022–2023)

Evidence for every decision: `docs/DATA_REPORT.md` (section in brackets).

### D2.1 doc_id = metadata `path` = PDF filename stem minus `_EN` [§5]
- **Why:** 100% of PDFs match in both years (1017/1017, 854/854). It agrees with the separate
  `citation` field on every row (1,873/1,873). It's unique, and it's in the filename, so the
  ID is known as soon as a PDF is read from the tar.
- **Rejected:** `case_id` (neutral citation). It isn't unique: companion matters share one,
  and there are two apparent data errors. `cnr` is unique but doesn't appear in filenames.
- **Consequence:** 2 metadata rows with no PDF (2023) are skipped and logged as `no_pdf`,
  never repaired. `case_id` is stored on each chunk only. In evaluation, `relevant_doc_ids`
  are `path` values, and a judgment split across PDFs lists every part.

### D2.2 Dates parsed with an explicit `%d-%m-%Y` [§5]
- **Why:** dates are `DD-MM-YYYY` text. If pandas guesses the format, `04-01-2022` can become
  1 April. With the explicit format, 0 of 1,873 rows fail to parse.
- **Year filter = decision year.** It equals the report year for every row in 2022–2023, but
  that's not guaranteed for other years.

### D2.3 Paragraph regex `^(\d{1,3})(?:\.0)?\.\s+\S` with per-document fallbacks [§6]
- **Why:** measured on all 1,871 PDFs, the primary regex covers 98.45% of judgments.
  Fallbacks `(1)` → `1 The` → token chunks leave 8 (0.43%) for token chunking, all short
  unnumbered orders. `1.0.` support adds 4 judgments. A looser regex (`^(\d{1,3})\.(?!\d)`)
  covered only 0.1 percentage points more but added about 1,400 false positives a year.
- **Rejected as primary:** `^(\d{1,3})\s+[A-Z…]` (no dot). Only 48.8% precision in 2023,
  because footnotes have the same form.
- **Consequence:** a regex alone can't tell quoted paragraphs from the court's own, so
  `chunk.py` must choose matches by sequence, not greedily (D2.5).

### D2.4 Body start is found with tiered markers [§6]
- **Why:** numbered lists in headnotes and counsel lists aren't judgment paragraphs. Phrase
  markers → whole-line `ORDER`/`JUDGMENT` heading → first `1.` line. That leaves only 7 of
  1,871 PDFs with no marker (it was 164 with the first marker list).

### D2.5 Recorded for Phase 3–4 (not implemented yet) [§4, §6]
- Headnotes are written by SCR editors, not the court: they become their own labelled chunk
  and never carry paragraph citations.
- Running headers alternate odd/even pages, so a plain ">50% of pages" rule misses them.
  `clean.py` needs an odd/even-aware rule or explicit patterns.
- Ligatures with a stray space (`ﬁ ne`): NFKC alone isn't enough.
- `extract.py` stores chars per page. A doc-level average hid image-heavy pages.
- Numbering restarts at 1 in about 13% of judgments (separate opinions), so `chunk.py`
  records an opinion/restart index.