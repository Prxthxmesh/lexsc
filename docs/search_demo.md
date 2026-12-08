# Phase 5 search demo

Collection `lexsc_judgments_paragraph`, top 5 per configuration. Cell = first party, pinpoint paragraphs (`p16`, `p9-10`) or chunk type, score. Scores are NOT comparable across columns (cosine / BM25 / RRF / sigmoid of cross-encoder logit). Latency = warm, in-process, query embedding + search (+ rerank).

## [doctrine] Can a conviction rest solely on a dying declaration?

| # | dense_only | sparse_only | hybrid | hybrid+ms-marco-MiniLM-L-6-v2 |
|---|---|---|---|---|
| 1 | Uttam p16 (0.76) | Irfan preamble (29.1) | Uttam p16 (0.643) | Uttam p16 (0.999) |
| 2 | Irfan p58 (0.727) | Irfan preamble (28.7) | Irfan preamble (0.5) | Irfan preamble (0.999) |
| 3 | Uttam p22 (0.719) | Phulel Singh p9-10 (27.2) | Irfan preamble (0.476) | Uttam p21 (0.998) |
| 4 | Paranagouda And Another p11 (0.715) | Irfan p66-69 (24.7) | Irfan p58 (0.379) | State Of U.P. p10 (0.998) |
| 5 | Uttam p13 (0.715) | Paranagouda And Another p11 (24.2) | Paranagouda And Another p11 (0.367) | Phulel Singh p9-10 (0.997) |
| ms | 1099 | 64 | 602 | 3194 |

Gate: hybrid+ms-marco-MiniLM-L-6-v2: CONFIDENT (best 0.999)

## [statute] Section 498A IPC cruelty and dowry demand

| # | dense_only | sparse_only | hybrid | hybrid+ms-marco-MiniLM-L-6-v2 |
|---|---|---|---|---|
| 1 | Paranagouda And Another p20 (0.771) | Charan Singh p4 (43.6) | Paranagouda And Another p18 (0.667) | Paranagouda And Another p18 (0.998) |
| 2 | Paranagouda And Another p18 (0.757) | Paranagouda And Another p18 (42.1) | Charan Singh p4 (0.562) | Paranagouda And Another p20 (0.998) |
| 3 | Kamalakar p7 (0.714) | Charan Singh p10 (41.5) | Paranagouda And Another p20 (0.545) | Kamalakar p7 (0.998) |
| 4 | Supriyo p114 (0.712) | Paranagouda And Another preamble (40.9) | Charan Singh p11 (0.333) | Charan Singh p11 (0.998) |
| 5 | Charan Singh p11 (0.701) | Charan Singh p11 (40.8) | Charan Singh p10 (0.317) | Charan Singh p5 (0.997) |
| ms | 1298 | 52 | 622 | 2969 |

Gate: hybrid+ms-marco-MiniLM-L-6-v2: CONFIDENT (best 0.998)

## [case-specific] Can a High Court grant transit anticipatory bail for an FIR in another state?

| # | dense_only | sparse_only | hybrid | hybrid+ms-marco-MiniLM-L-6-v2 |
|---|---|---|---|---|
| 1 | Priya Indoria p37-38 (0.749) | Priya Indoria p39 (43.7) | Priya Indoria p39 (0.75) | Priya Indoria p44 (0.999) |
| 2 | Priya Indoria p35 (0.741) | Priya Indoria p35 (42.4) | Priya Indoria p37-38 (0.556) | Priya Indoria p35 (0.999) |
| 3 | Priya Indoria p39 (0.74) | Priya Indoria preamble (41.3) | Priya Indoria p35 (0.5) | Priya Indoria p45 (0.998) |
| 4 | Priya Indoria p45 (0.74) | Priya Indoria preamble (41.2) | Priya Indoria p35 (0.383) | Priya Indoria p17 (0.997) |
| 5 | Priya Indoria p35 (0.739) | Priya Indoria p45 (41.1) | Priya Indoria preamble (0.282) | Priya Indoria p35 (0.997) |
| ms | 1268 | 66 | 298 | 2759 |

Gate: hybrid+ms-marco-MiniLM-L-6-v2: CONFIDENT (best 0.999)

## [filtered] anticipatory bail  — filter {'year_from': 2023, 'year_to': 2023}

| # | dense_only | sparse_only | hybrid | hybrid+ms-marco-MiniLM-L-6-v2 |
|---|---|---|---|---|
| 1 | Priya Indoria preamble (0.721) | Priya Indoria p35 (19) | Priya Indoria p35 (0.542) | Priya Indoria p10 (1) |
| 2 | Ramesh Kumar p27 (0.72) | Priya Indoria p45 (18.8) | Priya Indoria preamble (0.5) | Ramesh Kumar p27 (0.999) |
| 3 | Priya Indoria p36 (0.706) | Priya Indoria preamble (18.8) | Ramesh Kumar p27 (0.361) | Priya Indoria p35 (0.999) |
| 4 | Priya Indoria p35 (0.705) | Priya Indoria p7 (18.5) | Priya Indoria p45 (0.333) | Priya Indoria p36 (0.999) |
| 5 | Priya Indoria p10 (0.704) | Priya Indoria p36 (18.5) | Priya Indoria p35 (0.311) | Priya Indoria p10 (0.999) |
| ms | 1035 | 23 | 349 | 2673 |

Gate: hybrid+ms-marco-MiniLM-L-6-v2: CONFIDENT (best 1.000)

## [unanswerable] What is the fine for jaywalking in Mumbai under the Motor Vehicles Act?

| # | dense_only | sparse_only | hybrid | hybrid+ms-marco-MiniLM-L-6-v2 |
|---|---|---|---|---|
| 1 | Ishwarji Nagaji Mali p2 (0.62) | All Kerala Distributors… p11 (23.8) | Ishwarji Nagaji Mali p2 (0.5) | The State Of Himachal P… p17 (0.0646) |
| 2 | Dr. Abraham Patani Of M… p39-40 (0.618) | The State Of Himachal P… preamble (23.5) | All Kerala Distributors… p11 (0.5) | All Kerala Distributors… p38 (0.0195) |
| 3 | Municipal Corporation O… p9 (0.617) | The State Of Himachal P… p18 (23.2) | The State Of Himachal P… preamble (0.333) | Dr. Abraham Patani Of M… p39-40 (0.0158) |
| 4 | Municipal Corporation O… p22 (0.613) | All Kerala Distributors… p11 (22.9) | Dr. Abraham Patani Of M… p39-40 (0.333) | The State Of Himachal P… p18 (0.00628) |
| 5 | Gohar Mohammed p4-5 (0.612) | The State Of Himachal P… p17 (22.5) | The State Of Himachal P… p18 (0.327) | The State Of Himachal P… p23 (0.0055) |
| ms | 1161 | 49 | 542 | 2550 |

Gate: hybrid+ms-marco-MiniLM-L-6-v2: ABSTAIN (best 0.065)

## Latency across these queries (ms, warm)

| configuration | median | max |
|---|---|---|
| dense_only | 1161 | 1298 |
| sparse_only | 52 | 66 |
| hybrid | 542 | 622 |
| hybrid+ms-marco-MiniLM-L-6-v2 | 2759 | 3194 |
