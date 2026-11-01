# Bar check on the held-out test set

Bar as pre-registered in [../BENCHMARK_PLAN.md](../BENCHMARK_PLAN.md) (not edited; Amendment 1 applies). All numbers are from the PopQA **test** set (1,000 questions, 200 per quintile, seed 20261031, disjoint from dev), computed in `data/test_v2/report.json` and shown in [results.md](results.md). Retrieval v2 is the frozen `retrieval_v2.json`. 95% intervals are Wilson (proportions) or paired bootstrap (lifts).

| # | Item | Verdict |
|---|---|---|
| 1 | Headline: small model + Wikipedia >= best large local model from memory | **PROVISIONAL PASS**: holds against the two large models that ran; mistral-medium-3.5-128b was never run |
| 2 | Lift >= 15 points overall, bigger on the two least-popular quintiles | **PASS** overall; **PASS on the pooled reading** of the quintile clause, with a non-monotone detail below |
| 3 | Gold article in the top 5 for >= 60% of questions | **PASS**, narrowly (63.9%, CI lower bound 60.9%) |
| 4 | Fresh clone reproduces the README numbers | **PASS** (headline arms, 2026-11-01) |

## (1) Headline: PROVISIONAL PASS
Compared on the same 500 test ids (the subset the large models were run on, 100 per quintile):

| Arm | PopQA, paper metric [95% CI] | After NFKC [95% CI] |
|---|---|---|
| gemma-3-4b + Wikipedia (v2) | **49.6%** [45.2, 54.0] | 49.6% [45.2, 54.0] |
| gpt-oss-120b closed-book | 19.8% [16.5, 23.5] | **34.4%** [30.4, 38.7] |
| qwen3.8-27b closed-book | 24.8% [21.2, 28.8] | 24.8% [21.2, 28.8] |

- The best large local model from memory is gpt-oss-120b on the NFKC metric (34.4%) and qwen3.8-27b on the pre-registered raw metric (24.8%). gemma-3-4b + Wikipedia beats both: by +15.2 points over the stronger figure (34.4%), with non-overlapping intervals, and by +24.8 points over the best raw-metric figure.
- On all 1,000 test questions gemma-3-4b + Wikipedia scores 52.8% [49.7, 55.9]; the 35B-A3B closed-book (qwen3.5-35b-a3b) scores 30.5% [27.7, 33.4] (28.8% on the shared 500).
- **Caveats, not softened:** `mistral-medium-3.5-128b` was never run (LM Studio refused to load it), so "best large local model" is the best of the two that ran. The large models were run on a 500-id half sample, so the comparison uses 500 ids, not 1,000. The NFKC metric is my addition because gpt-oss-120b emits U+202F in about half its PopQA answers; the raw pre-registered metric would make the margin larger, and I used the harder comparison.

## (2) Lift: PASS
- Overall lift for gemma-3-4b: 16.0% closed-book to 52.8% with v2 = **+36.8 points** [bootstrap 95% CI +33.4, +40.2], against the bar of +15. 406 questions gained, 38 lost. (v1 boosted, the reference arm: 38.3%, +22.3 points [+19.3, +25.4], also above 15.)
- Lift by quintile for v2 (percentage points): Q1 +50.5, Q2 +38.0, Q3 +43.5, Q4 +39.5, Q5 +12.5.
- "Bigger lift on the two least-popular quintiles": the mean lift on Q1+Q2 is +44.3 against +31.8 on Q3-Q5, a difference of +12.4 [+5.8, +19.5], so it holds **on the pooled reading**. It does **not** hold quintile by quintile: Q2's lift (+38.0) is smaller than Q3's (+43.5) and Q4's (+39.5). The pooled difference is carried by Q1 (+50.5) and by the small lift in Q5 (+12.5, where gemma already knew 40.5% from memory).
- For reference, the dev run reported the same quantity as "Q1-Q2 lift" under the pooled reading; I used the same reading.

## (3) Retrieval: PASS, narrowly
- Strict recall@5 (the gold `s_wiki_title` is the title of an article among the 5 passages) with frozen v2: **63.9%** [60.9, 66.8] on 1,000 test questions, against the bar of 60%. By quintile: Q1 75.5%, Q2 59.5%, Q3 66.5%, Q4 64.0%, Q5 54.0%. Two quintiles (Q2 and Q5) are below 60% individually.
- Lenient recall (ignoring a trailing "(...)" disambiguator): 80.2%. A gold answer string appears in the 5 passages for 72.2% of questions.
- v1 boosted (reference): strict 43.1% [40.1, 46.2], which would miss the bar.
- On dev, v2 scored 59.0% strict, just under 60%; the test figure is higher, which is within the sampling noise of n=300 on dev (about +/-5.5 points). The margin over the bar on test is small, so the pass should not be over-read.

## (4) Reproducibility: PASS (headline arms)
On 2026-11-01 a fresh clone of commit `d7112e2` followed `bench/README.md` from a clean virtual environment.
The corpus download was skipped, as the plan allows, by pointing at the already-downloaded parquet shards.

| Step | Result |
|---|---|
| `pip install -e '.[build]'`, package tests | pass |
| `pocketpedia build` from parquet | 6,407,814 articles, 4 min 8 s, 14 GB index |
| Regenerate `popqa_test_ids.json` (seed 20261031, 200 per quintile, excluding dev) | byte-identical (`cmp`) |
| Retrieval v2 on the 1,000 test ids, cold embedding cache | 10 min |
| gemma-3-4b closed-book, 1,000 test ids | **16.0%** (published 16.0%) |
| gemma-3-4b + v2, 1,000 test ids | **52.8%** (published 52.8%) |

Scope: the headline gemma-3-4b arms only. The other arms (qwen3.5, gpt-oss-120b, qwen3.8-27b, DeepSeek)
and SimpleQA were not replayed; their report and tables are reproduced exactly from the stored run files.

## Decision rule
Plan: "Open-source if (1) or (2) holds and (4) holds." On the test set (1) (provisionally), (2), (3) and (4) hold, so the rule is met: open-source. SimpleQA, DeepSeek and FRAMES do not gate the decision (SimpleQA and DeepSeek are reported in results.md; FRAMES was not run).
