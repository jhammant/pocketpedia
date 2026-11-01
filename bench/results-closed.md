# Results: closed-book arms (PopQA test, SimpleQA)

Run 2026-10-31. Every number below was computed by `scripts/closed.py report` from the per-question files in `data/closed_runs/` (gitignored); tables are rendered by `scripts/closed_md.py` from `data/closed_report.json`.
No retrieval is involved. Plan: [../BENCHMARK_PLAN.md](../BENCHMARK_PLAN.md) (Amendment 1).

## Samples (drawn and saved before any model call)
| File | What | sha256 |
|---|---|---|
| `popqa_test_ids.json` | 1,000 PopQA ids, 200 per rank-based popularity quintile, seed 20261031, asserted disjoint from dev | `fdf18316313bc0bca34e10d1a550a19268c8cf0cb09ef0351c22f43dc7d3cca7` |
| `simpleqa_ids.json` | 300 row indices of the official SimpleQA CSV (4,326 rows), seed 20261031 | `756397bd0c078fe017bb42139144ba63a179ab3f16608d0701ced96c8dcd39cd` |
| `popqa_sample_ids.json` (dev, unchanged) | 300 ids | `e42506fb6c32ef08365517e029e836f00203c0365e8a8c22140b4d54f4e0b459` |
| `data/simpleqa/simple_qa_test_set.csv` | official download | `feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032` |
| `scripts/simpleqa_grader_template.py` | GRADER_TEMPLATE, verbatim | `d577bb407a82e20714e890ca6c8c57a0f4402e327a1e70e587dc68b86cf52a96` |

## Settings
- Prompts: PopQA reuses the spike's closed-book system prompt ("Answer the question with only the answer: a few words, no explanation, no full sentence."). SimpleQA, identical for all arms: `Answer the question concisely with only the answer: a few words, no explanation. If you are not sure, answer "I don't know".` The PopQA prompt has no "I don't know" option, so reasoning models that decline there (qwen3.8-27b: 28 of 500 answers mention not knowing or not being certain) are scored wrong.
- Temperature 0, 4 concurrent requests, a warm-up call before each run (not scored). `<think>` blocks stripped.
- gemma-3-4b, qwen3.5-35b-a3b: spike settings (`max_tokens` 64, `reasoning_effort: none`).
- gpt-oss-120b: `reasoning_effort: low`, `max_tokens` 2048. qwen3.8-27b: `reasoning_effort: low` (a probe showed it does reason at `low`, and not at `none`), `max_tokens` 2048. LM Studio returns the reasoning in a separate field, so `content` holds only the answer.
- deepseek-flash via the `deepseek ask --json --max-tokens 2048 --temperature 0` CLI (its own reasoning, no effort setting exposed). Spend: balance went from $10.34 to $10.06 (about $0.28 including probes; 1,300 questions, 444k completion tokens), under the $3 cap.
- Latency is wall time per request with 4 in flight on a shared, busy machine (other sessions were using LM Studio; load average about 90-100), so it is relative only. The reasoning arms' latency in particular swung by several times during the run.
- Metric: PopQA paper metric (any possible answer is a case-insensitive substring); word-boundary variant; and a third, NFKC variant (see the gpt-oss note).

## Caps and deviations (nothing silent)
- **gpt-oss-120b and qwen3.8-27b ran on a stratified 50% subset**: 500 PopQA ids (100 per quintile, every other id of each quintile's random draw) and 150 SimpleQA ids (every other sorted index). Reason: measured throughput was about 3-10 questions a minute (gpt-oss stalled for stretches while another session used the GPU), projecting over 2.5 hours for the full 1,300. The other arms ran the full 1,000 / 300. To compare like for like, the table below restricts every arm to the same 500 ids.
- **mistral-medium-3.5-128b was not run.** LM Studio's resource guardrail refused to load it (estimated 101.75 GiB regardless of context length, parallel slots or GPU offload ratio, with other sessions' models resident). I did not override the guardrail and did not unload models that were not mine. This arm is missing from the table.
- deepseek-flash: 39 PopQA and 21 SimpleQA answers (4.6% overall) ran out of the 2,048-token budget while reasoning and came back empty. They are scored wrong / not attempted as they are, not retried with a larger budget. DeepSeek's accuracy is therefore slightly understated. A sensitivity re-ask of the PopQA empties with `--max-tokens 8192` (`data/sensitivity/deepseek_popqa_retry8192.jsonl`, 50 calls, about 130k completion tokens) answered 48 of 50 and found the gold string in 5 of the 39 closed-book ones and 3 of the 11 open-book ones: deepseek PopQA would be 57.6% closed-book and 65.0% open-book instead of 57.1% and 64.7%. The reported numbers keep the pre-set 2,048 budget; SimpleQA empties were not re-asked.
- qwen3.8-27b: 1 PopQA answer truncated and empty. qwen3.5-35b-a3b: 1 SimpleQA answer hit the 64-token limit (non-empty). gpt-oss: no truncation.
- Models gemma-3-4b and qwen3.5-35b-a3b were already loaded by other sessions; I did not load or unload them. I loaded and unloaded gpt-oss-120b (twice) and qwen3.8-27b myself; all are unloaded now. qwen3.5-35b-a3b (22 GB) counts as a >=27B model and was resident alongside my large model at times, a small departure from the one-large-model rule that I did not control.


### PopQA test, paper metric (case-insensitive substring)

| Arm | n | Overall | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency | Empty | Truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| google/gemma-3-4b | 1000 | 16.0% | 12.0% | 10.0% | 9.5% | 8.0% | 40.5% | 0.5 s | 0 | 0 |
| qwen/qwen3.5-35b-a3b | 1000 | 30.5% | 22.5% | 19.0% | 21.5% | 26.0% | 63.5% | 0.7 s | 0 | 0 |
| qwen/qwen3.8-27b | 500 | 24.8% | 24.0% | 12.0% | 16.0% | 19.0% | 53.0% | 25.7 s | 1 | 1 |
| openai/gpt-oss-120b | 500 | 19.8% | 29.0% | 13.0% | 15.0% | 13.0% | 29.0% | 25.9 s | 0 | 0 |
| deepseek-flash | 1000 | 57.1% | 42.5% | 48.0% | 56.0% | 59.5% | 79.5% | 3.1 s | 39 | 39 |

### PopQA test, word-boundary variant

| Arm | n | Overall | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency | Empty | Truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| google/gemma-3-4b | 1000 | 15.7% | 11.5% | 10.0% | 9.0% | 7.5% | 40.5% | 0.5 s | 0 | 0 |
| qwen/qwen3.5-35b-a3b | 1000 | 30.4% | 22.5% | 19.0% | 21.5% | 25.5% | 63.5% | 0.7 s | 0 | 0 |
| qwen/qwen3.8-27b | 500 | 24.4% | 23.0% | 12.0% | 16.0% | 18.0% | 53.0% | 25.7 s | 1 | 1 |
| openai/gpt-oss-120b | 500 | 19.8% | 29.0% | 13.0% | 15.0% | 13.0% | 29.0% | 25.9 s | 0 | 0 |
| deepseek-flash | 1000 | 57.0% | 42.5% | 48.0% | 56.0% | 59.0% | 79.5% | 3.1 s | 39 | 39 |

### PopQA test, paper metric after Unicode NFKC normalisation (turns U+202F and similar into plain spaces)

| Arm | n | Overall | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency | Empty | Truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| google/gemma-3-4b | 1000 | 16.0% | 12.0% | 10.0% | 9.5% | 8.0% | 40.5% | 0.5 s | 0 | 0 |
| qwen/qwen3.5-35b-a3b | 1000 | 30.5% | 22.5% | 19.0% | 21.5% | 26.0% | 63.5% | 0.7 s | 0 | 0 |
| qwen/qwen3.8-27b | 500 | 24.8% | 24.0% | 12.0% | 16.0% | 19.0% | 53.0% | 25.7 s | 1 | 1 |
| openai/gpt-oss-120b | 500 | 34.4% | 33.0% | 22.0% | 34.0% | 26.0% | 57.0% | 25.9 s | 0 | 0 |
| deepseek-flash | 1000 | 57.1% | 42.5% | 48.0% | 56.0% | 59.5% | 79.5% | 3.1 s | 39 | 39 |

### SimpleQA (gpt-oss-120b grader, official GRADER_TEMPLATE)

| Arm | n | Correct | Incorrect | Not attempted | Correct given attempted | F-score | Mean latency | Empty answers | Truncated | Grader unparsed |
|---|---|---|---|---|---|---|---|---|---|---|
| google/gemma-3-4b | 300 | 3.3% | 94.3% | 2.3% | 3.4% | 0.034 | 0.6 s | 0 | 0 | 0 |
| qwen/qwen3.5-35b-a3b | 300 | 17.3% | 76.3% | 6.3% | 18.5% | 0.179 | 0.9 s | 0 | 1 | 0 |
| qwen/qwen3.8-27b | 150 | 6.7% | 56.7% | 36.7% | 10.5% | 0.082 | 31.9 s | 0 | 0 | 0 |
| openai/gpt-oss-120b | 150 | 9.3% | 47.3% | 43.3% | 16.5% | 0.119 | 30.5 s | 0 | 0 | 0 |
| deepseek-flash | 300 | 43.0% | 41.7% | 15.3% | 50.8% | 0.466 | 5.0 s | 21 | 21 | 0 |


## gpt-oss-120b output quirk (changes its PopQA number a lot)
gpt-oss emits U+202F (narrow no-break space) between words in 270 of its 500 PopQA answers (for example "Gordon\u202fRamsay"). The spike's metric lowercases and does a plain substring test, so these answers can never match a gold string with an ordinary space: 19.8% on the paper metric. After NFKC normalisation of both sides, it scores 34.4%. I report both and treat the NFKC figure as the fair one, because the model did give the right name; but the pre-registered metric is the paper one, and a reader should know the headline for this model depends on the choice. SimpleQA is unaffected (the LLM grader reads the text).

## PopQA, same 500 ids for every arm (NFKC paper metric, apples to apples)
| Arm | Accuracy |
|---|---|
| deepseek-flash | 55.6% |
| openai/gpt-oss-120b | 34.4% |
| qwen/qwen3.5-35b-a3b | 28.8% |
| qwen/qwen3.8-27b | 24.8% |
| google/gemma-3-4b | 15.6% |

Best large local model closed-book on PopQA test: **openai/gpt-oss-120b**, but only under the NFKC metric (34.4% on the 500-id subset). On the raw paper metric it is 19.8% and qwen3.8-27b (24.8%) is ahead. The small MoE qwen3.5-35b-a3b (not on the "large" list) scores 28.8% on the same subset. mistral-medium-3.5-128b was not run, so "best large" is among two models only. With n=500 the 95% CI is about +/-4 points (about +/-9 per quintile), so gpt-oss vs qwen3.5-35b-a3b (34.4% vs 28.8%) is suggestive, not conclusive.

## SimpleQA grading
- Grader: local `openai/gpt-oss-120b`, temperature 0, `reasoning_effort: low`, `max_tokens` 4096 (retry with 12,000 if the reply was empty), official GRADER_TEMPLATE copied verbatim from openai/simple-evals `simpleqa_eval.py` at commit `5e623c2b400af62a1278e23595f95b0853d7fe8a` (2025-05-12), https://github.com/openai/simple-evals/blob/5e623c2b400af62a1278e23595f95b0853d7fe8a/simpleqa_eval.py. Verdict parse = the official `re.search("(A|B|C)")` on the reply, default C. 1,200 gradings, 0 unparsed, 0 truncated. Identical (question, answer) pairs across arms were graded once and reused.
- F-score = harmonic mean of correct and correct-given-attempted, as in the official script (it calls this `f1`).
- **Limitations:** the official grader is GPT-4o; this is a different, local model, so numbers are not comparable with published SimpleQA scores. gpt-oss-120b is also one of the arms being graded (possible self-preference; I have no measurement of it). With n=300 (150 for two arms) the 95% CI on "correct" is about +/-4 points (+/-5 to 6 for n=150).
- **Manual spot check:** I read 45 grades (3 each of A, B, C for each of 5 arms, random seed 7; not a statistically representative sample). I disagree with 7 and consider 1 borderline. Six disagreements are the grader giving C (not attempted) to a wrong guess that names a different title or quote, where B is right (e.g. gold "Best", answer "Sneeuwschuiver"; gold "Kindly accept my respectful obeisances.", answer "My dear Sir"). The seventh is A for "1.33 GB/s" against gold 1.328, which misses the gold's last significant figure. The borderline one is A for "Granite" against gold "Stone". Bound on the C problem: across all arms, only 6 (deepseek), 5 (gemma), 6 (qwen3.5), 1 (gpt-oss) and 0 (qwen3.8) of the C grades have a non-empty answer without any "don't know"-style phrase, so at most about 2% of an arm's questions could move from not-attempted to incorrect. That would not change the correct % and would only lower correct-given-attempted slightly. Correct % is the figure to trust most.
- DeepSeek's 21 empty (truncated) answers are graded C.

## What this says (and does not)
- Closed-book, only deepseek-flash is clearly strong: 57% on PopQA and 43% correct / F 0.47 on SimpleQA. Among local models, answers from memory are weak: 16-35% on PopQA, 3-17% on SimpleQA (qwen3.5-35b-a3b best locally at 17%).
- Popularity matters enormously for every non-DeepSeek model (e.g. gemma 12% on Q1 vs 40.5% on Q5), which is the gap offline retrieval is meant to fill.
- Reasoning models abstain far more on SimpleQA (gpt-oss 43% not attempted, qwen3.8 37%) than non-reasoning ones (gemma 2%, qwen3.5 6%) under the same "say I don't know" prompt, so the F-score and correct % rank them differently: gpt-oss and qwen3.8 are better calibrated (lower incorrect rate) but not more often correct than qwen3.5-35b-a3b. The two reasoning models ran on half the ids, so their intervals are wider.
- I did not run any open-book arm; no claim here about retrieval.

## Reproduce
```bash
python3 -I scripts/popqa.py sample data/popqa/test.tsv popqa_test_ids.json 20261031 200 popqa_sample_ids.json
mkdir -p data/simpleqa && curl -sSL -o data/simpleqa/simple_qa_test_set.csv https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv
python3 -I scripts/simpleqa.py sample data/simpleqa/simple_qa_test_set.csv simpleqa_ids.json
python3 -I scripts/closed.py run <arm> popqa|simpleqa [half]     # resumable, data/closed_runs/*.jsonl
python3 -I scripts/closed.py grade openai/gpt-oss-120b            # needs the grader loaded in LM Studio
python3 -I scripts/closed.py report data/closed_report.json && python3 -I scripts/closed_md.py data/closed_report.json
```
