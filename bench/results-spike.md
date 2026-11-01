# Results: offline Wikipedia lookups for small local LLMs

Spike run on 2026-10-31. Everything below was measured in this run; nothing is estimated.
Reproduce with [README.md](README.md). Raw per-question outputs are in `data/` (gitignored).

## Setup in one paragraph
Corpus: full `wikimedia/wikipedia` 20231101.en (6,407,814 articles), no fallback needed. Retrieval: SQLite FTS5 BM25 over title + lead
(first two paragraphs, at most 1,500 chars), k=5, passages inserted into the prompt. Benchmark: PopQA, 300 questions, 60 from each
popularity quintile (Q1 = rarest, Q5 = most popular, by `s_pop` rank over all 14,267 questions, seed 20260101, ids in `popqa_sample_ids.json`).
Metric: PopQA paper's (any `possible_answers` entry appears case-insensitively in the answer). Models: `google/gemma-3-4b` and
`qwen/qwen3.5-35b-a3b` (the fallback was not needed) through LM Studio, temperature 0, `max_tokens` 64, thinking disabled.
"Boosted" retrieval puts the article whose title equals the longest matching span of the question first, then fills with BM25.

## PopQA accuracy (paper metric, n=300; 95% CI about +/-4 to 5.5 points overall, about +/-12 per quintile)

| Model | Condition | Overall | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency/question |
|---|---|---|---|---|---|---|---|---|
| gemma-3-4b | closed-book | 17.7% | 6.7% | 15.0% | 6.7% | 11.7% | 48.3% | 0.53 s |
| gemma-3-4b | open, plain BM25 | 29.0% | 46.7% | 23.3% | 16.7% | 23.3% | 35.0% | 1.24 s |
| gemma-3-4b | open, title-boosted | 33.7% | 46.7% | 26.7% | 25.0% | 30.0% | 40.0% | 1.24 s |
| qwen3.5-35b-a3b | closed-book | 30.0% | 20.0% | 25.0% | 15.0% | 28.3% | 61.7% | 0.67 s |
| qwen3.5-35b-a3b | open, plain BM25 | 36.3% | 50.0% | 31.7% | 20.0% | 28.3% | 51.7% | 2.08 s |
| qwen3.5-35b-a3b | open, title-boosted | 39.0% | 50.0% | 36.7% | 28.3% | 30.0% | 50.0% | 2.21 s |

Latency is wall time per request with 4 requests in flight on one machine, so it is relative, not a single-user figure.
Retrieval itself took 0.08 s per question (SQLite, local). Open-book latency is higher because the prompt carries about 5 passages.

Per-question changes against the same model's closed-book answer (gained = wrong then right, lost = right then wrong):

| Model | Condition | Gained | Lost |
|---|---|---|---|
| gemma-3-4b | plain | 53 | 19 |
| gemma-3-4b | boosted | 64 | 16 |
| qwen3.5-35b-a3b | plain | 44 | 25 |
| qwen3.5-35b-a3b | boosted | 50 | 23 |

## Retrieval recall@5 (did the gold page come back?)

| Retrieval | Gold page (`s_wiki_title`) in top 5 | Q1 | Q2 | Q3 | Q4 | Q5 | A gold answer string appears in the 5 passages |
|---|---|---|---|---|---|---|---|
| plain BM25 | 27.7% | 55.0% | 30.0% | 21.7% | 23.3% | 8.3% | 32.3% |
| title-boosted | 36.7% | 56.7% | 33.3% | 30.0% | 33.3% | 30.0% | 39.3% |

The boost found some article with an exactly matching title for 83% of questions. Gold-page recall is a strict title match,
so it undercounts: PopQA names the specific page (e.g. "Pixels (2015 film)", "Empire (Card novel)") while the question only says
"Pixels" or "Empire", and a title match often lands on a different page with the same name.

Reading vs retrieval failures (paper metric, accuracy split by whether the gold page was retrieved):

| Model | Retrieval | Gold page retrieved | Gold page missed |
|---|---|---|---|
| gemma-3-4b | plain | 69.9% (n=83) | 13.4% (n=217) |
| gemma-3-4b | boosted | 72.7% (n=110) | 11.1% (n=190) |
| qwen3.5-35b-a3b | plain | 77.1% (n=83) | 20.7% (n=217) |
| qwen3.5-35b-a3b | boosted | 80.0% (n=110) | 15.3% (n=190) |

## Word-boundary guard
Matching with word boundaries instead of bare substrings changed 2 of 300 answers for gemma boosted, 2 for gemma closed, 1 for qwen boosted
and none elsewhere. Overall accuracy moved by at most 0.7 points (gemma boosted 33.7% to 33.0%; gemma closed 17.7% to 17.0%; qwen boosted
39.0% to 38.7%). The removed matches were true false positives, for example gold "Louis XV" inside the answer "Louis XVI". 31 of the 300
sampled questions have a possible answer of two characters or fewer, so the guard matters in principle, but it barely did in practice.
No answer was empty or truncated, and no model returned a reasoning field once `reasoning_effort: none` was set.

## Index and corpus
| Item | Value |
|---|---|
| Source | `wikimedia/wikipedia` 20231101.en, 41 parquet shards, 11.6 GB listed by the HF API, 11 GB on disk |
| Download | about 2 min (3 parallel curl) |
| Articles indexed | 6,407,814 (6,402,346 distinct lowercase titles in the lookup table; 5,468 case-collisions were dropped) |
| Index build | 300 s (about 5 min), one pass, single process |
| `index.sqlite` (docs + titles + contentless FTS5, porter) | 4.9 GB |
| `fulltext.sqlite` (zstd per article) | 11 GB (fit the budget, but is not used by the experiments) |
| Total under `data/` | 25 GB of the 40 GB budget (including the 11 GB parquet) |

## Stretch: HotpotQA (n=100, distractor validation questions only, seed 20260101)
Containment match after normalising case, punctuation and articles. 71 bridge and 29 comparison questions. "One-step" = BM25 top-5 on the question.
"Two-step" = the model writes a search query from the question and the first 5 passages, then context is the first 3 passages plus up to 3 new ones.
Comparison questions are mostly yes/no or pick-one, so chance is high there. With n=100 the 95% CI is about +/-9 to 10 points.

| Model | Closed | One-step | Two-step | Bridge (closed / one / two) |
|---|---|---|---|---|
| gemma-3-4b | 14% | 31% | 29% | 1% / 21% / 21% |
| qwen3.5-35b-a3b | 28% | 43% | 47% | 11% / 31% / 37% |

## Interpretation (honest version)
- Open-book clearly helped on this benchmark. Overall gains were +16 points for the 4B model and +9 for the 35B-A3B (title-boosted, paper metric),
  and more questions were gained than lost for every model and condition. With a CI of about 5 points the gemma gain is solid and the qwen gain is real but smaller.
- The gain is concentrated on rare entities. On Q1 (long tail) gemma went 6.7% to 46.7% and qwen 20% to 50%: the lookup replaces knowledge the models do not have.
  This is the case the idea is for, and it works.
- On the most popular quintile open-book was worse than closed-book for both models (gemma 48% to 40%, qwen 62% to 50%). Each quintile has only 60 questions,
  so no single cell is conclusive, but the direction is the same for both models and both retrieval variants. Likely cause: popular names are ambiguous
  ("Pixels", "Blue", "Empire"), retrieval returns the wrong article with the same name (plain gold recall in Q5 is 8%), and the model trusts it over what it already knew.
  I did not test that explanation directly. A "check if the passage is about the right entity" step, or a prompt that favours own knowledge, is untested.
- Retrieval is the bottleneck, not reading. When the gold page was retrieved, accuracy was 70-80%; when it was missed, 11-21%. Only 28% (plain) to 37% (boosted)
  of questions got the gold page in the top 5. The cheap title boost added 9 recall points and 3-5 accuracy points, which is a good return for a table lookup.
  Better entity linking or disambiguation (prefer pages with the most inbound links, use the question's relation word) is where more headroom is.
- The bigger model profits less from retrieval (it already knows more) but still beats the small one with retrieval. Gemma-3-4b plus boosted retrieval (33.7%) is
  about level with qwen3.5-35b-a3b closed-book (30.0%, difference within noise), although per-question latency is not lower (1.2 s vs 0.7 s) because of the longer prompt; the 4B model's advantage is memory, which was not measured here.
  Do not read that as the small model matching the large one: with retrieval qwen is still ahead (39.0%).
- Multi-hop (stretch, small n): retrieval roughly doubled gemma and raised qwen by 15 points. A second retrieval step added about 4 points for qwen on 100 questions,
  which is inside the noise, and nothing for gemma. This does not show that two-step retrieval helps.
- Costs: open-book latency was about 2.3x (gemma) to 3.3x (qwen) closed-book under 4 concurrent requests, driven by the longer prompt. Retrieval itself is negligible.

## Limitations
- One 300-question sample, one seed, one prompt; per-quintile cells have n=60. No prompt tuning was done for either model.
- Corpus is a 2023-11 dump; PopQA's gold titles and answers date from earlier Wikidata, so some answers have changed or pages were renamed. This lowers both conditions.
- Leads only (at most 1,500 chars) are retrieved. The zstd full text was built but never used, so facts that appear only deeper in an article cannot be found.
  Whether full-article retrieval would help was not tested.
- Gold-page recall uses exact title equality and understates retrieval quality when a different page with the same name has the answer; the answer-in-passages column is the looser view.
- The title boost is a heuristic (longest exact-title question span); the stopword list was written up front, but the title-span tokenisation was fixed once (hyphenated names such as "La Chapelle-en-Vercors" matched a bogus "La" page) after I inspected 8 retrievals from the evaluation sample, a mild form of tuning on the sample. Retrieval was re-run before any LLM call, so no model answers influenced it.
- Latency is under 4 concurrent requests and includes whatever else LM Studio was doing. The first request per model (model load) was excluded.
- HotpotQA used the distractor-set questions only; the supplied context was ignored, so retrieval came from the full Wikipedia index. Its 2017 gold answers can be stale against a 2023 dump.
