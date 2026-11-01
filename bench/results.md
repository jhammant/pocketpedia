# Results: Pocketpedia benchmark round (held-out PopQA test set and SimpleQA)

Run 2026-10-31. Every number below was computed by `scripts/openbook.py report` (open-book arms, plus the closed-book rows from `scripts/closed.py`) from the per-question files in `data/open_runs/` and `data/closed_runs/` (gitignored), into `data/test_v2/report.json`; this page is rendered from that file by `scripts/results_md.py`. Pre-registered plan and bar: [../BENCHMARK_PLAN.md](../BENCHMARK_PLAN.md) (with Amendment 1). Bar check, item by item: [bar-check.md](bar-check.md). Closed-book arms in detail: [results-closed.md](results-closed.md). Dev set (spike and retrieval tuning): [results-dev.md](results-dev.md), [results-spike.md](results-spike.md).

Samples were drawn and saved before any model call: `popqa_test_ids.json` (1,000 PopQA questions, 200 per popularity quintile, seed 20261031, disjoint from the 300 dev ids) and `simpleqa_ids.json` (300 SimpleQA questions, seed 20261031). Retrieval v2 is frozen in `retrieval_v2.json` (chosen on dev with gemma-3-4b only); it was not changed for this round.

## Headline: a 4B model with Wikipedia vs the best large local model from memory

On the **same 500 PopQA test questions** (100 per quintile; the subset the large models were run on), `gemma-3-4b` with offline Wikipedia (retrieval v2) scores **49.6%** (95% Wilson CI 45.2-54.0). The best large local model answering from memory, `gpt-oss-120b`, scores **34.4%** (CI 30.4-38.7) after Unicode normalisation and 19.8% (CI 16.5-23.5) on the pre-registered raw metric; `qwen3.8-27b` scores 24.8% (CI 21.2-28.8). The small model with Wikipedia is ahead of every local model tested closed-book, including the 35B-A3B (`qwen3.5-35b-a3b`, 28.8% on these 500). On all 1,000 questions gemma-3-4b goes from 16.0% closed-book to **52.8%** with Wikipedia (CI 49.7-55.9), a paired lift of +36.8 points (bootstrap CI +33.4 to +40.2). `mistral-medium-3.5-128b` could not be loaded (see caps), so "best large local model" means best of the two that ran.

| Arm (PopQA test, same 500 ids) | Model | n | Paper metric [95% CI] | After NFKC [95% CI] |
|---|---|---|---|---|
| gemma-3-4b + Wikipedia (v2) | 4B, 3.0 GB | 500 | 49.6% [45.2-54.0] | 49.6% [45.2-54.0] |
| qwen3.5-35b-a3b + Wikipedia (v2) | 35B (3B active), 22 GB | 500 | 57.8% [53.4-62.1] | 57.8% [53.4-62.1] |
| gpt-oss-120b + Wikipedia (v2) | 120B, 63 GB | 500 | 27.2% [23.5-31.3] | 56.8% [52.4-61.1] |
| gpt-oss-120b closed-book | 120B, 63 GB | 500 | 19.8% [16.5-23.5] | 34.4% [30.4-38.7] |
| qwen3.8-27b closed-book | 27B, 16 GB | 500 | 24.8% [21.2-28.8] | 24.8% [21.2-28.8] |
| qwen3.5-35b-a3b closed-book | 35B (3B active), 22 GB | 500 | 28.8% [25.0-32.9] | 28.8% [25.0-32.9] |
| gemma-3-4b + Wikipedia (v1 boosted) | 4B, 3.0 GB | 500 | 36.2% [32.1-40.5] | 36.2% [32.1-40.5] |
| gemma-3-4b closed-book | 4B, 3.0 GB | 500 | 15.6% [12.7-19.0] | 15.6% [12.7-19.0] |
| deepseek-flash + Wikipedia (v2) | hosted API | 500 | 62.2% [57.9-66.3] | 62.2% [57.9-66.3] |
| deepseek-flash closed-book | hosted API | 500 | 55.6% [51.2-59.9] | 55.6% [51.2-59.9] |

The NFKC column is my addition, not the pre-registered metric. About half of `gpt-oss-120b`'s PopQA answers contain U+202F (narrow no-break space) inside names, which breaks the plain substring test; NFKC turns it into a plain space. It changes nothing for the other arms. The comparison above is made against the better (NFKC) gpt-oss number, so it is the harder test for the small model. The gpt-oss open-book (ceiling) row is on all 500 ids. Note that the ceiling is not the best open-book arm: with the same retrieval, qwen3.5-35b-a3b and deepseek-flash score higher than gpt-oss-120b on these 500 ids, so a bigger model does not automatically use the passages better.

![PopQA accuracy by popularity quintile](results-popqa-quintiles.png)

## PopQA test set, full tables

Per-quintile cells have n=200 (n=100 for gpt-oss-120b and qwen3.8-27b), so a 95% CI is about +/-6 to 9 points per cell, +/-3 overall at n=1000 and +/-4 at n=500. Mixed-n rows are not directly comparable overall; use the like-for-like table above.

### Paper metric (any possible answer is a case-insensitive substring of the reply)

| Arm | n | Overall [95% CI] | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency | Empty | Truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma-3-4b closed-book | 1000 | 16.0% [13.9-18.4] | 12.0% | 10.0% | 9.5% | 8.0% | 40.5% | 0.5 s | 0 | 0 |
| gemma-3-4b + Wikipedia (v1 boosted) | 1000 | 38.3% [35.3-41.4] | 56.5% | 36.5% | 32.0% | 26.0% | 40.5% | 1.4 s | 0 | 0 |
| gemma-3-4b + Wikipedia (v2) | 1000 | 52.8% [49.7-55.9] | 62.5% | 48.0% | 53.0% | 47.5% | 53.0% | 3.3 s | 0 | 0 |
| qwen3.5-35b-a3b closed-book | 1000 | 30.5% [27.7-33.4] | 22.5% | 19.0% | 21.5% | 26.0% | 63.5% | 0.7 s | 0 | 0 |
| qwen3.5-35b-a3b + Wikipedia (v2) | 1000 | 61.3% [58.2-64.3] | 71.0% | 54.0% | 62.0% | 52.5% | 67.0% | 5.8 s | 0 | 1 |
| qwen3.8-27b closed-book | 500 | 24.8% [21.2-28.8] | 24.0% | 12.0% | 16.0% | 19.0% | 53.0% | 25.7 s | 1 | 1 |
| gpt-oss-120b closed-book | 500 | 19.8% [16.5-23.5] | 29.0% | 13.0% | 15.0% | 13.0% | 29.0% | 25.9 s | 0 | 0 |
| gpt-oss-120b + Wikipedia (v2) | 500 | 27.2% [23.5-31.3] | 44.0% | 27.0% | 22.0% | 12.0% | 31.0% | 13.3 s | 0 | 0 |
| deepseek-flash closed-book | 1000 | 57.1% [54.0-60.1] | 42.5% | 48.0% | 56.0% | 59.5% | 79.5% | 3.1 s | 39 | 39 |
| deepseek-flash + Wikipedia (v2) | 1000 | 64.7% [61.7-67.6] | 69.5% | 55.5% | 64.0% | 60.0% | 74.5% | 2.4 s | 11 | 11 |

### Paper metric after NFKC normalisation

| Arm | n | Overall [95% CI] | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency | Empty | Truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma-3-4b closed-book | 1000 | 16.0% [13.9-18.4] | 12.0% | 10.0% | 9.5% | 8.0% | 40.5% | 0.5 s | 0 | 0 |
| gemma-3-4b + Wikipedia (v1 boosted) | 1000 | 38.3% [35.3-41.4] | 56.5% | 36.5% | 32.0% | 26.0% | 40.5% | 1.4 s | 0 | 0 |
| gemma-3-4b + Wikipedia (v2) | 1000 | 52.8% [49.7-55.9] | 62.5% | 48.0% | 53.0% | 47.5% | 53.0% | 3.3 s | 0 | 0 |
| qwen3.5-35b-a3b closed-book | 1000 | 30.5% [27.7-33.4] | 22.5% | 19.0% | 21.5% | 26.0% | 63.5% | 0.7 s | 0 | 0 |
| qwen3.5-35b-a3b + Wikipedia (v2) | 1000 | 61.3% [58.2-64.3] | 71.0% | 54.0% | 62.0% | 52.5% | 67.0% | 5.8 s | 0 | 1 |
| qwen3.8-27b closed-book | 500 | 24.8% [21.2-28.8] | 24.0% | 12.0% | 16.0% | 19.0% | 53.0% | 25.7 s | 1 | 1 |
| gpt-oss-120b closed-book | 500 | 34.4% [30.4-38.7] | 33.0% | 22.0% | 34.0% | 26.0% | 57.0% | 25.9 s | 0 | 0 |
| gpt-oss-120b + Wikipedia (v2) | 500 | 56.8% [52.4-61.1] | 66.0% | 50.0% | 57.0% | 48.0% | 63.0% | 13.3 s | 0 | 0 |
| deepseek-flash closed-book | 1000 | 57.1% [54.0-60.1] | 42.5% | 48.0% | 56.0% | 59.5% | 79.5% | 3.1 s | 39 | 39 |
| deepseek-flash + Wikipedia (v2) | 1000 | 64.7% [61.7-67.6] | 69.5% | 55.5% | 64.0% | 60.0% | 74.5% | 2.4 s | 11 | 11 |

### Word-boundary variant

| Arm | n | Overall [95% CI] | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency | Empty | Truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma-3-4b closed-book | 1000 | 15.7% [13.6-18.1] | 11.5% | 10.0% | 9.0% | 7.5% | 40.5% | 0.5 s | 0 | 0 |
| gemma-3-4b + Wikipedia (v1 boosted) | 1000 | 38.1% [35.1-41.2] | 56.5% | 36.5% | 32.0% | 25.0% | 40.5% | 1.4 s | 0 | 0 |
| gemma-3-4b + Wikipedia (v2) | 1000 | 52.4% [49.3-55.5] | 62.5% | 48.0% | 53.0% | 46.5% | 52.0% | 3.3 s | 0 | 0 |
| qwen3.5-35b-a3b closed-book | 1000 | 30.4% [27.6-33.3] | 22.5% | 19.0% | 21.5% | 25.5% | 63.5% | 0.7 s | 0 | 0 |
| qwen3.5-35b-a3b + Wikipedia (v2) | 1000 | 61.2% [58.1-64.2] | 71.0% | 54.0% | 62.0% | 52.5% | 66.5% | 5.8 s | 0 | 1 |
| qwen3.8-27b closed-book | 500 | 24.4% [20.8-28.4] | 23.0% | 12.0% | 16.0% | 18.0% | 53.0% | 25.7 s | 1 | 1 |
| gpt-oss-120b closed-book | 500 | 19.8% [16.5-23.5] | 29.0% | 13.0% | 15.0% | 13.0% | 29.0% | 25.9 s | 0 | 0 |
| gpt-oss-120b + Wikipedia (v2) | 500 | 27.0% [23.3-31.1] | 44.0% | 27.0% | 22.0% | 12.0% | 30.0% | 13.3 s | 0 | 0 |
| deepseek-flash closed-book | 1000 | 57.0% [53.9-60.0] | 42.5% | 48.0% | 56.0% | 59.0% | 79.5% | 3.1 s | 39 | 39 |
| deepseek-flash + Wikipedia (v2) | 1000 | 64.6% [61.6-67.5] | 69.5% | 55.5% | 64.0% | 59.5% | 74.5% | 2.4 s | 11 | 11 |

### Lift from Wikipedia (paired, same questions, same model; NFKC paper metric)

| Arm | n | Closed-book | With Wikipedia | Lift [bootstrap 95% CI] | Gained / lost | Lift Q1 | Q2 | Q3 | Q4 | Q5 | Lift Q1+Q2 minus Q3-Q5 [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma-3-4b + Wikipedia (v1 boosted) | 1000 | 16.0% | 38.3% | +22.3 [+19.3, +25.4] | 266 / 43 | +44.5 | +26.5 | +22.5 | +18.0 | +0.0 | +22.0 [+16.1, +28.3] |
| gemma-3-4b + Wikipedia (v2) | 1000 | 16.0% | 52.8% | +36.8 [+33.4, +40.2] | 406 / 38 | +50.5 | +38.0 | +43.5 | +39.5 | +12.5 | +12.4 [+5.8, +19.5] |
| qwen3.5-35b-a3b + Wikipedia (v2) | 1000 | 30.5% | 61.3% | +30.8 [+27.3, +34.2] | 358 / 50 | +48.5 | +35.0 | +40.5 | +26.5 | +3.5 | +18.2 [+11.2, +25.3] |
| gpt-oss-120b + Wikipedia (v2) | 500 | 34.4% | 56.8% | +22.4 [+18.0, +27.2] | 138 / 26 | +33.0 | +28.0 | +23.0 | +22.0 | +6.0 | +13.5 [+4.3, +23.0] |
| deepseek-flash + Wikipedia (v2) | 1000 | 57.1% | 64.7% | +7.6 [+4.6, +10.5] | 148 / 72 | +27.0 | +7.5 | +8.0 | +0.5 | -5.0 | +16.1 [+10.2, +22.1] |

Lifts are in percentage points. The last column is the mean lift on the two least-popular quintiles minus the mean lift on the other three, with a paired bootstrap (2,000 resamples, seed 0).

## Retrieval quality (PopQA test, n=1000, recall@5 of the gold page)

| Retrieval | Gold page in top 5, strict [95% CI] | Q1 | Q2 | Q3 | Q4 | Q5 | Lenient | A gold answer string in the 5 passages | Retrieval s/question, cold cache (mean, p95) |
|---|---|---|---|---|---|---|---|---|---|
| v1 boosted (title span + BM25 leads) | 43.1% [40.1-46.2] | 63.5% | 42.5% | 36.5% | 37.5% | 35.5% | 76.9% | 44.1% | 0.11 (0.44) |
| v2 (frozen) | 63.9% [60.9-66.8] | 75.5% | 59.5% | 66.5% | 64.0% | 54.0% | 80.2% | 72.2% | 0.93 (1.75) |

Strict = the gold `s_wiki_title` equals a retrieved article title (case-insensitive). Lenient = equal after removing a trailing parenthetical disambiguator from both titles. The test-set embedding cache started empty for these questions, so v2's retrieval time is a cold-cache figure (of which 0.74 s is the two LM Studio embedding calls). v1 boosted is stdlib-only SQLite; v2 also needs LM Studio serving the nomic embedding model.

On SimpleQA, a gold answer string appears in the 5 passages for 45.3% of the 300 questions with v2 and 20.0% with v1 boosted (a crude measure there, since many SimpleQA answers are numbers or dates; there is no gold page to score recall against).

## SimpleQA (300 sampled questions; 150 for gpt-oss-120b)

Graded correct / incorrect / not attempted with the official `simple-evals` grader template, but by a **local grader, `gpt-oss-120b`** (temperature 0, reasoning effort low), not the official GPT-4o grader. Scores are not comparable with published SimpleQA numbers. gpt-oss-120b also grades its own answers, which allows self-preference; that was not measured. F-score = harmonic mean of correct and correct-given-attempted, as in the official eval. 95% Wilson CI on "correct" is about +/-5 to 6 points at n=300.

| Arm | n | Correct [95% CI] | Incorrect | Not attempted | Correct given attempted | F-score | Mean latency | Empty answers |
|---|---|---|---|---|---|---|---|---|
| gemma-3-4b closed-book | 300 | 3.3% [1.8-6.0] | 94.3% | 2.3% | 3.4% | 0.034 | 0.6 s | 0 |
| gemma-3-4b + Wikipedia (v1 boosted) | 300 | 14.3% [10.8-18.8] | 30.3% | 55.3% | 32.1% | 0.198 | 2.0 s | 0 |
| gemma-3-4b + Wikipedia (v2) | 300 | 40.3% [34.9-46.0] | 25.3% | 34.3% | 61.4% | 0.487 | 3.6 s | 0 |
| qwen3.5-35b-a3b closed-book | 300 | 17.3% [13.5-22.0] | 76.3% | 6.3% | 18.5% | 0.179 | 0.9 s | 0 |
| qwen3.5-35b-a3b + Wikipedia (v2) | 300 | 46.7% [41.1-52.3] | 6.3% | 47.0% | 88.1% | 0.610 | 6.4 s | 0 |
| qwen3.8-27b closed-book | 150 | 6.7% [3.7-11.8] | 56.7% | 36.7% | 10.5% | 0.082 | 31.9 s | 0 |
| gpt-oss-120b closed-book | 150 | 9.3% [5.6-15.1] | 47.3% | 43.3% | 16.5% | 0.119 | 30.5 s | 0 |
| gpt-oss-120b + Wikipedia (v2) | 150 | 51.3% [43.4-59.2] | 16.0% | 32.7% | 76.2% | 0.614 | 14.5 s | 0 |
| deepseek-flash closed-book | 300 | 43.0% [37.5-48.7] | 41.7% | 15.3% | 50.8% | 0.466 | 5.0 s | 21 |
| deepseek-flash + Wikipedia (v2) | 300 | 65.0% [59.4-70.2] | 21.3% | 13.7% | 75.3% | 0.698 | 3.2 s | 8 |

## Cost and sizes

| Item | Size |
|---|---|
| `google/gemma-3-4b` (LM Studio, 4B) | 3.03 GB |
| `text-embedding-nomic-embed-text-v1.5` (retrieval v2 only) | 84 MB |
| `qwen/qwen3.5-35b-a3b` | 22.07 GB |
| `qwen/qwen3.8-27b` | 16.08 GB |
| `openai/gpt-oss-120b` | 63.39 GB |
| Search index `index.sqlite` (FTS5 over title + lead, 6.4M articles) | 4.5 GB |
| Full text `fulltext.sqlite` (zstd per article, used by v2 passages) | 9.9 GB |
| Embedding cache after this round (dev + test + SimpleQA queries and passages) | 368 MB |
| Everything under `data/` (including the 11 GB source parquet and the downloads) | about 26 GB |

So the small system (gemma-3-4b + nomic + index + full text) needs about 17.5 GB on disk, versus 63 GB for gpt-oss-120b alone. Latency per question (4 requests in flight, shared machine, so relative only): gemma-3-4b closed-book 0.5 s, gemma-3-4b + Wikipedia (v2) 3.3 s, qwen3.5-35b-a3b + Wikipedia (v2) 5.8 s, gpt-oss-120b closed-book 25.9 s, deepseek-flash + Wikipedia (v2) 2.4 s. Retrieval v2 adds about 0.9 s cold. DeepSeek completion tokens, open-book v2 PopQA: 156,559; prompt tokens: 994,710.

## Dev set (spike and retrieval tuning, n=300)

The 300 PopQA questions of the spike (seed 20260101) are the dev set; retrieval was designed and frozen on them, so dev numbers are optimistic. They are kept here for reference only and are not part of any headline. On dev, gemma-3-4b went from 17.7% closed-book to 33.7% with v1 boosted retrieval and 47.7% with v2 (`aep`); strict gold-page recall@5 went from 36.7% (v1) to 59.0% (v2). Test-set values for the same quantities are above. Full dev tables: [results-dev.md](results-dev.md). The original spike page (qwen3.5 open-book on dev, HotpotQA stretch, index build costs) is kept as [results-spike.md](results-spike.md).

## Settings

- Open-book prompt: the spike's, `Answer the question with only the answer: a few words, no explanation, no full sentence. Use the passages if they help; if they do not contain the answer, answer from your own knowledge.` (SimpleQA: its closed-book prompt with the same sentence appended, so "I don't know" stays allowed.) Passages: top 5, as `[n] Title: text`, from frozen retrieval v2 or v1 boosted.
- Each arm has exactly its closed-book settings (same code path, `closed.ask`): gemma-3-4b and qwen3.5-35b-a3b temperature 0, `max_tokens` 64, `reasoning_effort` none; gpt-oss-120b and the closed-book qwen3.8-27b `reasoning_effort` low, `max_tokens` 2048; deepseek-flash through the `deepseek ask` CLI, `--max-tokens 2048 --temperature 0`. Models loaded with context 8192, 4 parallel slots; 4 concurrent requests everywhere; one unscored warm-up call per run. `<think>` blocks stripped before scoring.
- Retrieval v2: frozen config `retrieval_v2.json`. Embeddings: `text-embedding-nomic-embed-text-v1.5`. Metrics: PopQA paper metric (primary), word-boundary variant and NFKC variant. Wilson 95% intervals for proportions, paired bootstrap for lifts.
- SimpleQA grader: `openai/gpt-oss-120b`, temperature 0, `reasoning_effort` low, `max_tokens` 4096 (12000 on retry), official `GRADER_TEMPLATE` (simple-evals commit 5e623c2b), official parse. Identical (question, answer) pairs are graded once.
- DeepSeek spend: `deepseek balance` read $10.34 before the closed-book round, $10.06 after it and before this round, and $9.71 after this round, so about $0.35 for this round and $0.63 in total, under the $3 cap (the balance endpoint may lag by a few cents).
- Model loading: I loaded and unloaded `qwen/qwen3.5-35b-a3b` and `openai/gpt-oss-120b` myself, one large model at a time. Other sessions' models were not touched.

## Caps and deviations (nothing silent)

- `mistral-medium-3.5-128b` was not run (closed-book round: LM Studio's resource guardrail refused to load it), so it has no open-book arm and the "best large local model" is the best of two.
- `gpt-oss-120b` and `qwen3.8-27b` ran closed-book on a stratified 50% subset (500 PopQA ids, 150 SimpleQA ids). Only `gpt-oss-120b` was run open-book (as the ceiling, chosen as the best large local model by the NFKC metric; on the raw pre-registered metric `qwen3.8-27b` would be the better one), on 500 PopQA ids of that subset and 150 SimpleQA ids.
- `deepseek-flash` open-book: 11 PopQA and 8 SimpleQA answers ran out of the 2,048-token budget while reasoning and came back empty; they are scored wrong / not attempted and were not retried, so its accuracy is slightly understated (closed-book had 39 and 21). A sensitivity re-ask of the PopQA empties with `--max-tokens 8192` (`data/sensitivity/deepseek_popqa_retry8192.jsonl`, 50 calls, about 130k completion tokens) answered 48 of 50 and found the gold string in 5 of the 39 closed-book ones and 3 of the 11 open-book ones: deepseek PopQA would be 57.6% closed-book and 65.0% open-book instead of 57.1% and 64.7%. The reported numbers keep the pre-set 2,048 budget; SimpleQA empties were not re-asked.
- The gemma-3-4b v1-boosted arm and the qwen3.5 / deepseek / gpt-oss v2 arms were run once each (no repeats); temperature 0 but LM Studio is not guaranteed deterministic.
- qwen3.5-35b-a3b and deepseek-flash open-book were run with v2 only; qwen3.8-27b, mistral and gpt-oss were not run with v1 boosted. v1 boosted is the reference arm for gemma-3-4b only.
- A bug in my first launch of the gpt-oss SimpleQA open-book run ignored the 150-question subset and started on the first 300 sorted ids. I stopped it after about 155 answers, kept the 78 answers that belong to the subset and moved the other 77 to `data/test_v2/discarded_gptoss_simpleqa_nonhalf.jsonl` (not scored); the run then resumed on the subset. This changed no result.
- The embedding cache was cold for the test questions, so v2 retrieval latency is cold-cache. Machine shared with other sessions throughout; latencies are relative only.
- Retrieval passages come from the first 8,000 words of each article (the frozen config); the dev run cut 1.1% of articles that way. Not re-measured on test.

## Limitations

- One sample, one seed, one prompt per benchmark. Retrieval v2 was tuned on dev, which does not overlap test; test numbers are therefore the honest ones; no second test draw was made.
- PopQA's gold titles and answers date from earlier Wikidata, the corpus is a 2023-11 dump, and PopQA is built from Wikipedia-linked entities, which favours a Wikipedia retriever more than a general QA benchmark would. The benchmark measures lookup of facts that are in the corpus, not general question answering.
- The reader prompt for PopQA has no "I don't know" option, so reasoning models that decline (e.g. qwen3.8-27b, 28 of 500 closed-book) are scored wrong.
- SimpleQA is graded by a local gpt-oss-120b, which also appears as a graded arm; the closed-book spot check found it sometimes gives "not attempted" to confident wrong guesses (about 2% of questions per arm). Not comparable with published numbers. For the open-book runs I read 30 randomly chosen grades (seed 7) against the gold answers and found 0 disagreements; that is a small check, not a guarantee.
- Substring scoring can reward a long or hedged answer and punishes answers with different spelling; the word-boundary and NFKC variants are reported to show the sensitivity (word-boundary moves overall accuracy by at most 0.4 points on any arm; NFKC by at most 0.0 points on any arm except gpt-oss, where it matters a lot).
- Reader and retrieval are confounded in the "best large local model" comparison only through the metric: closed-book models see no Wikipedia at all, so the headline compares a system (small model + 14.4 GB of index and full text + embedding model) with a bare model.
- FRAMES was not run (stretch). Fresh-clone reproduction (bar item 4) was not tested in this round.
