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

## Phase 5 — Index, hybrid retrieval, rerank (2026-12-05 → 2026-12-09)

**D5.1 One Qdrant collection per chunk variant.**
`<collection_prefix>_<variant>` (`lexsc_judgments_paragraph`, `_paragraph_noheader`, `_fixed`),
selected by `qdrant.variant` (also selects `data/processed/chunks/<variant>/`).
Why: BM25 IDF is per collection; mixing variants would mix term statistics and triple each
text. Ablation = switch an env var, not code.

**D5.2 Embeddings: fastembed `BAAI/bge-base-en-v1.5` (768-d, cosine) + `Qdrant/bm25` sparse
with `modifier=IDF`.** fastembed computes only BM25's TF part; Qdrant applies IDF per
collection. Measured: fastembed adds **no** BGE query prefix → `embed.py` prepends
`query_instruction` to queries only (ablation switch). Sparse queries use `query_embed`
(1.0 per term) and never get the instruction. One module (`embed.py`) serves index and query
side so they cannot drift.

**D5.3 Content-addressed embedding cache + document-level idempotency.**
`embed_key = sha256(dense model | sparse model | exact embedded text)` is both the cache key
(`data/processed/embeddings/<variant>/year=YYYY/<doc_id>.npz`, keys + float32, no pickle) and
the up-to-date check: a doc is skipped iff its key set in Qdrant equals the JSONL's.
Otherwise delete-by-doc_id, then upsert (chunk ids are index-based; stale higher indices
must go). Flags: `--embed-only`, `--require-cache`, `--recreate`, `--fake-embeddings`
(collection suffix `_fake`, no cache), `--doc-ids`.

**D5.4 Bulk embedding on a Kaggle T4, not the laptop.**
Measured on the dev CPU: 4.5 chunks/s cool → ~1/s sustained (thermal throttling;
batch 16 + 12 threads best, batch 32 3.6× slower, `parallel=0` no gain) → ~27 h for the
paragraph variant alone. Kaggle chosen over Colab (published ~30 GPU-h/week quota, batch
"Save & Run All" without idle timeout, persistent datasets/outputs). Same code
(`index.py --embed-only`, `LEXSC_EMBEDDING__CUDA=true`) → all 3 variants (253,997 chunks)
cached; parity check CPU vs GPU on 217 chunks. Runbook: `scripts/kaggle_embed.md`.
Threads are machine-specific → `.env` (`LEXSC_EMBEDDING__THREADS=12`), not settings.yaml.

**D5.5 Qdrant: Docker server for real data, embedded mode for tests only.**
Container `lexsc-qdrant`, named volume `lexsc_qdrant`; `.env`
`LEXSC_QDRANT__URL=http://127.0.0.1:6333` (`localhost` hits the Windows IPv6 fallback:
worse first-call and p95). Indexed points: 96,737 / 79,936 / 77,324, 0 cache misses,
status green. Embedded mode on Windows cannot delete an open collection's SQLite file
(`delete_collection` ignores errors) → `--recreate` now verifies emptiness and purges by id.

**D5.6 Hybrid = one Query API call: dense + BM25 prefetches (50 each) fused by RRF, top_k 50.**
Filters go inside each prefetch (filtered search, not post-filtering). Empty BM25 query
(all stopwords) → dense only, recorded in `notes`/`mode`; sparse_only → no results.
Observed: Qdrant's default RRF scores fit `1/(1 + rank)` per branch (small constant, not the
paper's 60) → top ranks dominate; tune in Phase 6 if the server supports it.
Warm in-process search latency: sparse p50 ~34 ms, dense ~115 ms, hybrid ~200 ms.

**D5.7 Filters: year range + judges (best-effort).**
`year` = SCR volume year (≈ decision year, not identical). Judges: full name →
`name_key` (`M.R.SHAH`) on `bench_keys`; single word → `bench_surnames` (looser, can collide).
Replaced by a canonical judge key in task P4.

**D5.8 Reranker: `Xenova/ms-marco-MiniLM-L-6-v2` (provisional), 20 candidates → top 6.**
Measured, 50 real pairs on CPU: bge-reranker-base 27.5 s, jina-reranker-v1-turbo-en 7.0 s,
MiniLM-L-6 6.0 s. `rerank.candidates` added (top_n ≤ candidates ≤ retrieval.top_k);
`rerank.max_length` removed (fastembed fixes truncation at 512, longest_first). bge/jina one
config line away; Phase 6 benchmarks all three + no reranker.

**D5.9 Gate = sigmoid(logit) ≥ threshold for ≥ min_sources passages; threshold is per model.**
Top logits for one query: bge ~4.6, jina ~1.2, MiniLM ~7.2 → change model ⇒ recalibrate.
`min_rerank_score` 0.3 is a placeholder (Phase 6 calibrates on unanswerable questions;
MiniLM's sigmoid saturates at 0.996–0.999 for relevant passages, so a logit threshold may be
better). Reranking disabled ⇒ `confident=None` ("gate not applicable" ≠ "passed").
Control query (jaywalking fine) abstains at 0.065.

<!-- **D5.10 (OPEN) Headnotes are retrievable but not citable.**
Preamble/headnote chunks (~17%) dominate BM25 and score high with every reranker (bge also
lifts the "CASE DETAILS" block), but they are written by the law reporter, not the Court, and
have no paragraph numbers. Options for Phase 6/7: retrieval-only (never a cited source),
down-weight, or drop. Decide by measurement. -->

**D5.10 (CLOSED) Headnotes: retrieval-only.** headnote suite (fp 1b2f3bcb25bf, n=27, MiniLM): keep
and retrieval_only rank identically (nDCG@10 0.934, MRR 0.981); retrieval_only cuts the headnote
share of cited sources 18% -> 0% with source hit@6 still 1.000. downweight (0.931, MRR 0.963, 4%)
and drop (0.930, MRR 0.963, 0%) lose a little MRR.

**D5.11 Ablations on the full corpus.**
The GPU cache made full-corpus ablations cheap; `eval/ablation_doc_ids.txt` (200 dev-sample
docs, 100/100 years, 10 new-layout) stays for fast iteration (`--doc-ids`).

**D5.12 Known issues / open measurements.**
- In `search_demo`, `dense_only` (~1.1 s incl. query embedding) runs slower than `hybrid`
  (~0.5 s) — it always runs right after the previous reranking. Hypothesis (unverified):
  ONNX Runtime thread spinning between the two sessions. Phase 6 times stages separately.
- `paragraph_noheader` 1,403 and `fixed` 157 chunks have no BM25 terms (dense-only reachable).
- Several chunks per case in top results (e.g. 4/5 Priya Indoria) → doc-level metrics in
  Phase 6, grouping by case in Phase 7. Split paragraphs appear twice (para 16 ×2).
- One-query CLI runs pay a cold start (0.5–0.8 s search); Phase 6/8 report warm p50/p95.

<!--
**D6.1 (OPEN) Oversized paragraph runs: fix before Phase 7 citations.**
Found while curating the golden set: in 2022_10_827_902 (Mohammad Irfan) the chunks labelled
para 24 (70 chunks) contain the text of paras 17-23 and quoted High Court paragraphs.
Probe over the paragraph variant: single-paragraph runs p50 1 / p90 4 / p99 13 chunks, max 306
(2022_6_1_381 para 92). Runs with >= 20 chunks, or >= 5 after a numbering gap: 137 runs in 98
docs, 4,315 of 79,823 body chunks (5.4%). The top runs show NO numbering gap, so the mechanism is
not "skipped numbers"; candidate: an earlier (quoted) occurrence takes the labels (cf. D4.11).
Phase 4's "99.5% of docs paragraph-chunked" statistic did not reveal this.
Decision: Phase 6 runs on the current index (doc-level metrics are unaffected; the
+paragraph ablation gain is a conservative estimate). Diagnose chunk.py, re-chunk, re-embed
and re-index at the start of Phase 7, then re-run the Phase 6 suites and update the README.

**D6.2 Ablation order adapted to the indexed collections.**
The fixed collection was embedded with context headers (77,324/77,324 chunks), so
fixed -> paragraph-noheader would change two things at once. Forward path keeps headers on:
dense+fixed -> +paragraph -> +hybrid RRF -> +rerank; the header effect is a leave-one-out row
(paragraph-noheader vs paragraph, dense only). A fixed-noheader collection was judged not
worth a re-embed.

**D6.3 Reranker: Xenova/ms-marco-MiniLM-L-6-v2, 20 candidates.**
rerankers suite (fp 1b2f3bcb25bf, n=27): nDCG@10 0.888 -> 0.934 [+0.01, +0.10]*, MRR 0.910 -> 0.981;
jina-turbo ties on quality (0.934) but is slower (rerank p50 1.54 s vs 1.34 s); bge-reranker-base
is not significantly better than no rerank (+0.006 ns) at 5.1 s. Gate AUROC: MiniLM 0.946, jina 0.949, bge 0.939.

**D6.4 Gate threshold: MiniLM logit +2.72 (sigmoid 0.938), replacing 0.3.**
Rule: lowest false-answer rate with false abstain <= 10%. In-sample: 2/11 false answers (18%),
2/27 false abstains (7%); leave-one-out 27% / 11%. The old 0.3 answered 6/11 unanswerable (55%).
Only 11 negatives: re-calibrate once the golden set grows.
-->

<!-- 
**D6.5 (OPEN) Context headers do not improve doc-level dense retrieval.**
a5 (no headers) vs a2: nDCG@10 +0.008 ns, Recall@10 0.893 -> 0.941. Hypothesis: a judgment-wide
header pulls all of its chunks together and dilutes topic. Per-category check pending; headers
still feed the reranker and LLM context. -->

<!--
**D6.5 Context headers kept (doc-level effect not significant, category trade-off).**
a2 (headers) vs a5 (none), dense only, n=27: nDCG@10 overall +0.008 ns in favour of no headers;
statute 0.715 vs 0.771 (hurt), doctrine 0.874 vs 0.891, filtered 0.963 vs 0.867 (help, n=4),
case-specific 1.000 both. Headers stay: no evidence that removing them helps, and the reranker
and LLM use them as context.
-->

<!-- **D6.6 (OPEN) Hybrid RRF is not deterministic across calls.**
Ties in fused scores (dense rank i + BM25 rank j vs j + i) reorder between calls; only RRF specs
are affected. Metrics are taken from   1; size of the noise measured separately. -->

<!-- **D6.6 RRF ties made hybrid retrieval non-deterministic -> fixed by stable_order().**
5 identical hybrid runs: nDCG@10 0.8877-0.8931 (spread 0.0054, ~10% of the reranker effect).
Cause: equal RRF scores (dense rank i + BM25 rank j vs j + i) returned in call-dependent order.
Fix: sort by (score desc, point id) in HybridRetriever.search. Hybrid suites re-run after the fix. -->

<!--
**D6.6 addendum.** stable_order() fixed the ordering; the remaining variation is membership: equal
BM25 scores at the prefetch cut-off. After the fix: 0-2 questions' top-10 changed per configuration,
mostly at candidates=50. Documented, not fixed.
-->

<!-- **D6.7 D5.12 confirmed: the reranker inflates other stages.**
With MiniLM, query embedding p50 rises from ~30 to ~200 ms and Qdrant search from ~20 to ~250 ms.
Hypothesis: ONNX thread spinning on 12 threads; P5 (--pause-s) quantifies; fix in Phase 8. -->

<!--
**D6.7 (CONFIRMED, P5) Reranking causes CPU contention.** MiniLM back-to-back vs 2 s pause between
questions: embed p50 195 -> 34 ms, search 225 -> 30 ms, rerank ~1.3-1.4 s both, total 1,770 -> 1,496 ms.
About 0.3 s per query is contention (consistent with ONNX intra-op threads spin-waiting).
Fix in Phase 8 (spinning off / fewer intra-op threads), then re-measure.

**D6.8 Golden-set limitation: case-specific questions are at the ceiling.**
All systems score nDCG@10 = 1.000 on the 7 case-specific questions (they name the case).
They test the plumbing, not ranking; v5 should phrase them by facts, not party names.

**D6.9 bge query instruction stays on.** dense 0.873 vs 0.855, hybrid 0.893 vs 0.869
(MRR 0.929 vs 0.890) with it on; same direction in both modes, neither significant alone.

**D6.10 RRF k: Qdrant default.** k=10: 0.887 (n.s.), k=60: 0.872 (delta -0.021*, significant).
Small k (top ranks dominate) suits this corpus. Latencies in that run were disturbed; not used.

**D6.11 Rerank candidates stay at 20.** MiniLM 50: +0.005 n.s. for rerank p50 1.39 -> 2.63 s;
jina 50: 0.925 (worse).

**D6.12 (Phase 7) Gate on ranked passages, cite body paragraphs only.** Gating only the citable
(non-headnote) sources lowers AUROC 0.946 -> 0.933 and at 0.938 blocks 3/27 answerable (11%).
keep and retrieval_only rank identically, so gating on ranked[:top_n] (headnotes included) while
citing passages (headnotes excluded) keeps AUROC 0.946 and 2/11 false answers, 2/27 false abstains,
with 0% headnote citations. Implement in RerankStage in Phase 7.
-->

**D6.1 (OPEN -> Phase 7) Paragraph-number bug.** Some paragraph-variant chunks carry the wrong para
label (2022_10_827_902: 70 chunks labelled para 24 hold paras 17-23). 137 suspect runs in 98 docs,
4,315/79,823 body chunks (5.4%); no numbering gap, mechanism unknown. Doc-level metrics unaffected;
fix before citations, then re-run ablation/rerankers/headnote.

**D6.2 Ablation order adapted.** Fixed chunks were embedded WITH headers, so the forward path keeps
headers on (fixed -> paragraph -> hybrid -> rerank) and the header effect is a leave-one-out row.

**D6.3 Reranker: MiniLM-L-6, 20 candidates.** nDCG@10 0.893 -> 0.934 (+0.041*), MRR 0.929 -> 0.981,
rerank p50 1.30 s. jina-turbo ties (0.934) but slower; bge-base +0.001 ns at 5.18 s.

**D6.4 Gate: MiniLM logit +2.72 (sigmoid 0.938).** Rule: lowest false-answer rate with false abstain
<= 10%. 2/11 false answers, 2/27 false abstains; LOO 3/11, 3/27; old 0.3 answered 6/11.

**D6.5 Context headers kept.** No headers vs headers (dense): +0.008 ns overall; statute 0.771 vs
0.715, filtered 0.867 vs 0.963 (n=4). No evidence for removal; reranker/LLM use them.

**D6.6 RRF ties -> stable_order().** 5 identical hybrid runs varied 0.8877-0.8931; sort by
(score desc, point id) fixed the order. Residual: BM25 ties at the prefetch cut-off change
membership for 0-2 questions per configuration, mostly at candidates=50. Documented.

**D6.7 (CONFIRMED) Reranker-induced CPU contention.** 2 s pause: embed 195 -> 34 ms, search 225 -> 30
ms, total 1,770 -> 1,496 ms. Fix in Phase 8 (ONNX spinning/threads), re-measure.

**D6.8 Golden-set limits.** Case-specific questions name the case (1.000 for all systems); 14 pooled
docs unjudged; n=27 answerable / 11 unanswerable. v5: fact-based case questions, more negatives.

**D5.10 (CLOSED) Headnotes: retrieval-only.** Same ranking as keep (0.934 / 0.981), headnote share
of citations 18% -> 0%, source hit@6 1.000. downweight/drop lose MRR (0.963).

**D6.9 Query instruction on.** dense 0.873 vs 0.855, hybrid 0.893 vs 0.869 (same direction, ns).

**D6.10 RRF k: Qdrant default.** k=10 0.887 ns, k=60 0.872 (-0.021*).

**D6.11 Candidates stay 20.** MiniLM 50: +0.005 ns for 2x rerank time; jina 50: 0.925.

**D6.12 (Phase 7) Gate on ranked, cite body.** Gating citable passages only: AUROC 0.946 -> 0.933,
3/27 false abstains at 0.938. Gate on ranked[:top_n] (headnotes included), cite with
retrieval_only: keeps 0.946 and 2/11, 2/27, with 0% headnote citations.

**D6.13 Provenance.** headnote/instruction/rrf/candidates/P5 reports ran at b346b53 with
uncommitted changes limited to DECISIONS.md and report.py (calibration column label only);
results unaffected. Ablation/rerankers finals at a478b59.