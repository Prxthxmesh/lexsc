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

  ## Phase 4 — Chunk + metadata + pipeline

D4.1 Chunks are offset spans into CleanResult.text (text == slice, stripped); chunk.py is pure
     with an injected token counter (tests: whitespace counter; pipeline: tiktoken cl100k_base).
D4.2 Budget = 400 tokens INCLUDING "header\n\n"; embed_text() is the single definition used for
     budgets and (Phase 5) embedding. bge truncation measured separately: 0.10–0.14%.
D4.3 Paragraph chain = per-opinion dynamic programming (+2 per paragraph, +1 inside a quoted run
     restarting at "1.", −1 per skipped number, max jump 50, ties -> earliest next candidate).
     Replaced greedy v1 (+3 gap limit), which lost paras 22–198 of 2022_19_1226_1354.
D4.4 Opinion starts: "1." after a "NAME, J."/"NAME, CJI" line (<= 6 lines above) OR a forward
     page-author change (names print on alternate pages; 2023_4_680_738 needed the text signal).
     An opinion must begin with its own "1." (else merged back: 2022_15_104_136). Dropped as
     noise: a first opinion < 3 paras before an author-line opinion (2022_2_990_1000), and any
     opinion whose lines are >= 30% dot leaders (INDEX: 2023_7_26_84). Rejected: a paragraph-
     length TOC rule — it dropped Gavai J.'s 306-para opinion in 2023_1_1_230.
D4.5 Pattern choice: all patterns scanned; primary wins unless a fallback finds > 2x its
     paragraphs (2022_5_657_677: 4 vs 22 -> paren). TOC lines are never candidates; footnote-
     like lines never count for fallbacks (inline footnotes had beaten 187 real paragraphs).
D4.6 Packing: whole paragraphs, 1-paragraph overlap (dropped if it doesn't fit), never across
     opinions. Oversized paragraph -> sub-paragraph units -> windows with 50-token overlap that
     end at sentence breaks; parts keep the paragraph number + split_part.
D4.7 Headnote -> "preamble" chunks (para None). Long lead-in before paragraph 1 -> "window"
     chunks (no false "para 1" citation; 2022_15_265_286 unnumbered opinion). Unnumbered docs ->
     windows.
D4.8 Metadata: left join on path, raise on duplicate key / missing columns; bench from the PDF
     page-1 line (98%), parquet `judge` (≈ author) as fallback; judges_agree is a metric only
     (name variants). Header format exact and tested; year = SCR volume year; dates ISO.
D4.9 Pipeline: clean -> metadata -> chunk (header before budget); output per variant folder
     (paragraph / paragraph-noheader / fixed) — deviates from the brief's path; deterministic
     rebuild + atomic writes; chunker_version + lineage on every record; per-doc failures logged.
D4.10 `fixed` baseline deliberately naive (whole text, no sentence snapping) — control group.
D4.11 Known issues: TOC dot leaders inflate WordPiece (collapse dot runs in clean.py later);
     inline footnotes stay in chunk text; a quoted copy BEFORE the real paragraph wins the tie
     (boundary shifts, number right); unverified short later opinions (2022_14_1_409 op1 1-3,
     2023_8_581_802 op1 1-5, 2023_6_655_668 op1 1-2); 2022_6_1_381 para 92 -> 306 parts;
     preamble chunks ≈ 17% of the index (Phase 6 to measure); bench names need a canonical key
     before bench filtering (Phase 5).