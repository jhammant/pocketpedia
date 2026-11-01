# Retrieval v2: results on the dev set

Dev = the 300 PopQA ids in `popqa_sample_ids.json` (seed 20260101, 60 per popularity quintile). **Nothing here touches any other PopQA question.**
Every number below was computed from files in `data/dev_v2/` (`retrieval.json`, `runs/*.jsonl`, `report.json`) by `scripts/popqa.py report`.
Dev was used to design and select the variants, so **dev numbers are optimistic** (selection effect); the held-out test set is the honest figure.
Reader: `google/gemma-3-4b` via LM Studio, temperature 0, `max_tokens` 64, `reasoning_effort` "none", 4 concurrent requests, same prompt as the spike.

## Variants compared
| Name | What it does |
|---|---|
| `boosted` | v1 baseline: exact-title question span first, then BM25 over leads, top 5 leads. Re-run here under identical settings (reproduces the spike: 36.7% recall, 33.7% accuracy). |
| `ap` | (a) Article-then-passage, BM25 only. Candidates = title span, up to 15 `Span (...)` pages (longest first), BM25 top-30 leads. Their full text is split into 120-200-word passages; top-5 passages by BM25 against the question (title prepended). |
| `ae` | `ap` plus (b) an embedding re-rank of the candidate articles: nomic embedding of each lead vs the question, keep the best 5 articles (up to 30 `Span (...)` pages), then BM25 passages. |
| `aep` (**frozen as v2**) | `ae` plus an embedding re-rank of passages: top-30 BM25 passages re-ranked by nomic embedding, top 5 returned. |

Embeddings: `text-embedding-nomic-embed-text-v1.5`, prefixes `search_query: ` / `search_document: `, cached on disk (`data/embcache.sqlite`).
The `Span (...)` candidates use only the question text (the title span found in the question) and article length as a notability prior.
Gold fields are used only for scoring.

## Retrieval quality (n=300)
| Variant | Gold page strict @5 | Lenient @5 | Answer in passages | Retrieval s/q mean (p95), warm cache |
|---|---|---|---|---|
| boosted | 36.7% | 73.0% | 39.3% | 0.16 (0.66) |
| ap | 37.3% | 69.0% | 51.3% | 0.19 (0.69) |
| ae | 50.7% | 76.3% | 56.0% | 0.18 (0.68) |
| aep | 59.0% | 79.0% | 66.7% | 0.18 (0.71) |

Strict = the spike's definition (gold `s_wiki_title` equals a retrieved title, case-insensitive). Lenient = equal after removing a trailing parenthetical
disambiguator from both titles. Answer in passages = a gold answer string appears in the 5 passages (paper-style substring match).
For passage variants, the retrieved titles are the articles of the 5 passages (several passages can come from one article).

Strict gold-page recall by popularity quintile:

| Variant | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| boosted | 56.7% | 33.3% | 30.0% | 33.3% | 30.0% |
| ap | 53.3% | 33.3% | 28.3% | 30.0% | 41.7% |
| ae | 63.3% | 46.7% | 48.3% | 43.3% | 51.7% |
| aep | 68.3% | 58.3% | 60.0% | 55.0% | 53.3% |

## gemma-3-4b open-book accuracy (n=300; 95% CI about +/-5 points overall, +/-12 per quintile)
| Condition | Paper metric | Word-boundary | Q1 | Q2 | Q3 | Q4 | Q5 | Gained / lost vs closed | Gold retrieved: acc (n) | Gold missed: acc (n) | s/request |
|---|---|---|---|---|---|---|---|---|---|---|---|
| closed | 17.7% | 17.0% | 6.7% | 15.0% | 6.7% | 11.7% | 48.3% | - | - | - | 0.78 |
| boosted | 33.7% | 33.0% | 46.7% | 26.7% | 25.0% | 30.0% | 40.0% | 64 / 16 | 72.7% (110) | 11.1% (190) | 1.76 |
| ap | 34.7% | 34.7% | 43.3% | 36.7% | 21.7% | 28.3% | 43.3% | 65 / 14 | 68.8% (112) | 14.4% (188) | 3.80 |
| ae | 38.7% | 38.7% | 51.7% | 45.0% | 25.0% | 31.7% | 40.0% | 78 / 15 | 64.5% (152) | 12.2% (148) | 3.81 |
| aep | 47.7% | 47.3% | 65.0% | 43.3% | 41.7% | 36.7% | 51.7% | 104 / 14 | 71.2% (177) | 13.8% (123) | 4.00 |
| boosted+entity | 34.7% | 34.3% | 50.0% | 26.7% | 25.0% | 30.0% | 41.7% | 65 / 14 | 73.6% (110) | 12.1% (190) | 1.87 |
| aep+entity | 48.3% | 48.0% | 63.3% | 46.7% | 40.0% | 40.0% | 51.7% | 105 / 13 | 71.2% (177) | 15.4% (123) | 4.23 |

"+entity" rows are the reader-prompt variant (c), reported separately below; they are not retrieval variants.
No answer was empty, truncated, or carried a reasoning field in any condition. "s/request" is LM Studio wall time per request with 4 in flight, and other
sessions may share LM Studio; it is relative only. It roughly doubled for the passage variants (about 4 s vs 1.8 s); I did not investigate why (prompt size is the likely factor).

## Latency of retrieval (per question, one thread, local SQLite plus LM Studio embeddings)
| Setting | Mean | Median | p95 |
|---|---|---|---|
| `aep`, cold embedding cache (every lead and passage embedded; every 3rd dev question, n=100) | 1.11 s | 0.97 s | 2.09 s |
| `aep`, warm cache (same 100 questions again) | 0.14 s | 0.09 s | 0.53 s |
| `boosted` (BM25 + title lookup, from `retrieval.json`, all 300) | 0.16 s | n/a | 0.66 s |

The 0.18 s mean in the first table is a warm-cache number (the sweep had already embedded these texts), so it understates real use. A new question always
pays the cold cost, about 1.1 s, which is slightly above the 1 s aim. Most of it is two sequential embedding calls (about 35 leads, then 30 passages) to LM Studio;
a faster embedding backend or a smaller passage pool (`pool` 15 gave 58.0% strict on the sweep, vs 59.0%) would cut it.

## Why `aep` was frozen
- Primary criterion, dev gemma-3-4b open-book accuracy (paper metric): `aep` 47.7% vs `boosted` 33.7% (+14.0), `ae` 38.7%, `ap` 34.7%. The gap to the runner-up (`ae`) is 9 points, far beyond the 2-point "prefer the simpler" threshold, and the paired flips agree (aep gained 104 / lost 14 against closed-book, vs 64 / 16 for boosted).
- Tie-break, strict recall@5: `aep` 59.0% is also the highest (boosted 36.7%).
- Where the gain comes from: the biggest step is the embedding article re-rank plus the `Span (...)` candidates (strict 37.3% to 50.7%), which fixes the bare-name ambiguity ("Who was the director of Encounter?" gold is "Encounter (2013 film)"); BM25 over full-text passages alone (`ap`) found answers deeper in articles (answer-in-passages 39.3% to 51.3%) but did not find the right article more often (strict 37.3%) and added only 1 accuracy point.
- The open-book regression on the most popular quintile is gone on dev: Q5 closed-book 48.3%, `boosted` 40.0%, `aep` 51.7% (each cell n=60, so +/-12 points; this is suggestive, not conclusive).
- Reading is not the bottleneck: with `aep`, accuracy is 71.2% when the gold page was retrieved (n=177) and 13.8% when missed (n=123).

Pre-registered bar 3 (gold page in the top 5 for at least 60% of questions): `aep` is at 59.0% strict on dev, just under, and dev is optimistic, so the test set is likely lower. Lenient recall is 79.0%.
Bar 2 (lift of at least 15 points): +30.0 points on dev (17.7% to 47.7%).

## Reader-prompt variant (c): not a retrieval change
The system prompt gets an extra sentence telling the model to ignore passages that are not about the entity in the question and answer from its own knowledge (`SYS_ENTITY` in `popqa.py`, run condition suffix `+entity`).
Result on dev: `boosted` 33.7% to 34.7% (+1.0), `aep` 47.7% to 48.3% (+0.7). Both are within noise (CI about +/-5), so it is **not** adopted into the frozen config.
It would need the test set, or a larger dev run, to say anything.

## Everything tried (for transparency about selection)
31 retrieval configurations were swept on dev before the four above went to the LLM (recall and answer-in-passages only, no LLM calls; raw logs in `data/dev_v2/explore_logs/`).
The sweep varied: candidate count (20/30/50), `Span (...)` candidates (0/10/15/30), at most 1/2/5 passages per article, full vs basic stoplist, an article-length prior, embedding re-rank of
articles (5/8/12/3/4 kept) and of passages (embedding alone, or RRF with BM25; pool 15/30/50). Strict recall ranged from 28.3% (plain `ap`, n_cand 30) to 59.0%.
Many of the final configurations differ by 1-3 points, which is inside the noise (SE about 2.8 points on n=300), so the exact `n_art`, `pool` and stoplist values are not meaningfully better than neighbouring values.
Caveat: the first sweep file (`ex1.log`) ran with an earlier `Span (...)` selection (alphabetical instead of longest-first) before it was changed.
Passage ranking by RRF of BM25 and embeddings was worse than embedding alone (53.0% vs 58.3% strict at 8 articles).

## Caps and limitations
- Passages come from the first 8,000 words of each article (`max_words`); 17 of 1,490 articles passed to the passage stage on dev (1.1%) were longer and were cut.
- At most 30 `Span (...)` pages are considered, chosen longest first, and the BM25 candidate pool is 30; articles beyond that cannot be found.
- A single reader model (`gemma-3-4b`), one seed, n=300, so per-quintile cells have +/-12 point CIs.
- Dev was used both to design and to select; expect the test numbers to be lower than the dev numbers here.
- The relation words of the question (director, author...) are removed by the lead-BM25 stoplist but kept for passage and embedding ranking; no PopQA template or gold field is used.
- `popqa.py` parses the whole PopQA TSV only to rank `s_pop` for the quintiles; no other question's text is examined or run.
