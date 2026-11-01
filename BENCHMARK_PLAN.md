# Benchmark plan (written 2026-10-31, before any results)

Benchmark harness: [bench/README.md](bench/README.md). Recorded results:
[bench/results.md](bench/results.md); [bar check](bench/bar-check.md).

The question: can a small local model with offline Wikipedia match or beat a much larger
model answering from memory alone? If it can, Pocketpedia is worth open-sourcing.

## Arms

| Arm | Model | Wikipedia lookups |
|---|---|---|
| Small, closed-book | `google/gemma-3-4b` | no |
| Small, open-book | `google/gemma-3-4b` | yes, top-5 passages |
| Small MoE, closed / open | `qwen/qwen3.5-35b-a3b` | no / yes |
| Large local, closed-book | `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `mistral-medium-3.5-128b` | no |
| Large local, open-book (ceiling) | best of the large local models | yes |
| Hosted, closed / open | DeepSeek API | no / yes |

Every arm gets the same questions, temperature 0, and the same answer budget. Reasoning
output is stripped before scoring.

## Benchmarks

- **PopQA**: the same stratified sample across popularity quintiles for every arm. Scored with the
  paper's metric (any listed answer appears in the reply), with word-boundary matching.
- **SimpleQA**: a fixed random sample, graded correct / incorrect / not attempted with the
  official grader prompt, using a local grader model (named in the results). This is not the
  official GPT-4o grader, and the results will say so.
- **FRAMES** (stretch): multi-hop questions with two retrieval steps.

## Bar for "good enough to open-source" (pre-registered)

1. **Headline:** the small model with Wikipedia scores at least as high on PopQA overall as the
   best large local model answering from memory.
2. **Lift:** Wikipedia lifts the small model's PopQA score by 15 points or more overall, with a
   bigger lift on the two least-popular quintiles.
3. **Retrieval:** the right article is among the top 5 passages for at least 60% of PopQA questions.
4. **Reproducible:** a fresh clone reproduces the numbers from the README (the corpus download
   excluded from the time).

Open-source if (1) or (2) holds and (4) holds. SimpleQA, FRAMES and DeepSeek are reported
either way and do not gate the decision. If the bar is missed, the results are still written
up honestly, and publishing them as a negative result is a separate decision.

## Amendment 1 (2026-10-31, after the spike, before the benchmark round)

The spike's 300 PopQA questions (seed 20260101, 60 per quintile) were used to fix the title-boost
tokenisation, so they are now the **dev set**. Retrieval changes may be tuned on dev only.

- **Test set:** 1,000 PopQA questions (200 per quintile, seed 20261031), disjoint from dev, drawn
  and saved before any run on them. All headline numbers come from this set.
- **SimpleQA:** 300 questions, seed 20261031, drawn and saved before any run.
- **Retrieval v2** (e.g. ranking articles, then picking passages from their full text, or an
  embedding re-rank) is chosen on dev recall@5 and dev accuracy with `gemma-3-4b` only, then
  frozen before the test runs.
- **Reasoning models** (`gpt-oss-120b`, `qwen3.8-27b`, DeepSeek) may reason, since that is
  their strength, with a larger token budget. The settings are recorded and reasoning is
  stripped before scoring.

Dev-set status of the bar at this point: (2) met (+16.0 points, Q1–Q2 lift +25.9), (3) missed
(recall@5 36.7%), (1) and (4) not yet tested.

## What goes public

The offline-Wikipedia tool, its MCP server and this benchmark harness.
