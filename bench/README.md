# Pocketpedia benchmark: does offline Wikipedia help a small local LLM?

Benchmark harness for Pocketpedia. Closed-book vs open-book (local Wikipedia dump, retrieval v2) on PopQA and SimpleQA, for small and large local models and a hosted DeepSeek reference. It began as a BM25 spike (results kept in [results-spike.md](results-spike.md)).
Results: [results.md](results.md); bar check: [bar-check.md](bar-check.md); dev-set retrieval work: [results-dev.md](results-dev.md). Nothing here is committed or published by the scripts.

## Requirements
Python 3.12+, the installed Pocketpedia package with its build extra, `uv`, `curl`, LM Studio at `http://localhost:1234/v1`. Models used by the benchmark round:
`google/gemma-3-4b` (the small reader), `text-embedding-nomic-embed-text-v1.5` (retrieval v2 needs it at query time),
`qwen/qwen3.5-35b-a3b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b` (also the SimpleQA grader). Load at most one large model at a time.
`mistral-medium-3.5-128b` was planned but LM Studio refused to load it on a 128 GB machine, so it was not run.
The `deepseek-flash` arm needs the `deepseek` CLI (it injects the API key; set `DEEPSEEK_CLI` to its path, default `~/dev/skills/deepseek-skill/skill/scripts/deepseek`); skip that arm if you have no key.
About 26 GB of disk (11 GB parquet + 14 GB SQLite + caches).
All commands run from `bench/` in an activated virtual environment. Install from the repository root first with `pip install -e ".[build]"`. `data/` is gitignored; each download lives in its own directory and is read with `python -I`.

## Reproduce
```bash
mkdir -p data/wikipedia data/popqa data/hotpot data/index data/runs data/hotpot_runs

# 1. Corpus: wikimedia/wikipedia 20231101.en, 41 parquet shards, 11.6 GB (about 2 min on a fast link)
pocketpedia download --dir "$PWD/data/wikipedia"
curl -sSL -o data/popqa/test.tsv https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv
curl -sSL -o data/hotpot/validation.parquet https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet

# 2. Index: FTS5 BM25 over title + lead, exact-title table, zstd full text (about 5 min, 6.4M articles)
pocketpedia build --parquet data/wikipedia --out data/index

# 3. PopQA: stratified sample (fixed seed, ids saved in popqa_sample_ids.json), retrieval, LLM runs, report
python3 -I scripts/popqa.py sample   data/popqa/test.tsv popqa_sample_ids.json
mkdir -p data/dev_v2/runs
python3 -I scripts/popqa.py retrieve data/popqa/test.tsv popqa_sample_ids.json data/index data/dev_v2/retrieval.json --variants plain,boosted,ap,ae,aep
python3 -I scripts/popqa.py run      data/popqa/test.tsv popqa_sample_ids.json data/dev_v2/retrieval.json google/gemma-3-4b data/dev_v2/runs closed,boosted,ap,ae,aep
python3 -I scripts/popqa.py report   data/popqa/test.tsv popqa_sample_ids.json data/dev_v2/retrieval.json data/dev_v2/runs data/dev_v2/report.json
# frozen retrieval v2 (retrieval_v2.json) on any ids file; needs LM Studio serving text-embedding-nomic-embed-text-v1.5
python3 -I scripts/popqa.py retrieve data/popqa/test.tsv IDS.json data/index OUT/retrieval.json --retrieval v2
python3 -I scripts/popqa.py run      data/popqa/test.tsv IDS.json OUT/retrieval.json google/gemma-3-4b OUT/runs closed,v2

# 4. Stretch: HotpotQA, 100 questions, closed / 1-step / 2-step retrieve
for m in google/gemma-3-4b qwen/qwen3.5-35b-a3b; do
  python3 -I scripts/hotpot.py data/hotpot/validation.parquet data/index $m data/hotpot_runs
done
# 5. Benchmark round (held-out test ids, frozen retrieval v2): see results.md and bar-check.md
mkdir -p data/test_v2 data/closed_runs data/open_runs data/simpleqa
# 5a. Samples (already saved in the repo; these commands regenerate them byte for byte, check with cmp).
#     PopQA test: seed 20261031, 200 per quintile, excluding the dev ids. SimpleQA: 300 row indices, seed 20261031.
python3 -I scripts/popqa.py sample data/popqa/test.tsv popqa_test_ids.json 20261031 200 popqa_sample_ids.json
curl -sSL -o data/simpleqa/simple_qa_test_set.csv https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv  # sha256 feee3f7e...c032
python3 -I scripts/simpleqa.py sample data/simpleqa/simple_qa_test_set.csv simpleqa_ids.json
# The SimpleQA grader template (scripts/simpleqa_grader_template.py) is lines 13-92 of openai/simple-evals simpleqa_eval.py
# at commit 5e623c2b400af62a1278e23595f95b0853d7fe8a (see results-closed.md).
# 5b. Closed-book arms, one model loaded at a time. "half" = the stratified 50% subset (every other id of each quintile's draw)
#     used for the two large reasoning models (gpt-oss-120b, qwen3.8-27b); the other arms run all ids.
for arm in google/gemma-3-4b qwen/qwen3.5-35b-a3b deepseek-flash; do for b in popqa simpleqa; do python3 -I scripts/closed.py run $arm $b; done; done
for arm in qwen/qwen3.8-27b openai/gpt-oss-120b; do for b in popqa simpleqa; do python3 -I scripts/closed.py run $arm $b half; done; done
# 5c. Open-book arms and grading
for b in popqa simpleqa; do for v in v2 boosted; do python3 -I scripts/openbook.py retrieve $b $v; done; done   # needs the nomic embedding model in LM Studio
python3 -I scripts/openbook.py run google/gemma-3-4b popqa v2        # also: boosted; simpleqa; qwen/qwen3.5-35b-a3b; deepseek-flash
python3 -I scripts/openbook.py run openai/gpt-oss-120b popqa v2 half # "half" = the stratified 50% subset used closed-book
python3 -I scripts/openbook.py grade openai/gpt-oss-120b             # SimpleQA, official template, local grader (grades the closed- and open-book runs)
python3 -I scripts/closed.py report data/closed_report.json && python3 -I scripts/closed_md.py data/closed_report.json   # results-closed.md tables
python3 -I scripts/openbook.py report data/test_v2/report.json
python3 -I scripts/results_md.py data/test_v2/report.json > results.md
uv run --isolated --with matplotlib python -I scripts/chart.py data/test_v2/report.json results-popqa-quintiles.png
```
`retrieve` and `run` resume from what is already on disk, so they are safe to interrupt. The spike's original files in `data/runs/` and `data/popqa_retrieval.json` use the older retrieval-file format (before the variants were stored side by side) and are not read by the current `popqa.py`.

If a request, save or progress report fails during a run or grading, queued
requests are cancelled. The runner waits for active calls and tries to save
each successful response once before raising the original error. Check any
reported write failures before resuming. A failed write may already be on disk.

## Layout
- `scripts/download.sh`: resumable shard download, 3 in parallel.
- `scripts/build_index.py`: compatibility entry point into the package builder; SQLite `index.sqlite` (`docs`, `titles`, contentless FTS5 `fts`) and `fulltext.sqlite` (zstd).
- `scripts/popqa.py`: sampling, retrieval imported from `pocketpedia.retrieve` (plain, title-boosted, and article-then-passage variants), LM Studio calls, scoring, report.
- `scripts/explore_retrieval.py`: dev-only recall sweep over variant parameters (no LLM calls).
- `retrieval_v2.json`: the frozen retrieval v2 config (chosen on dev). Dev results: [results-dev.md](results-dev.md).
- `scripts/openbook.py`, `scripts/closed.py`, `scripts/results_md.py`, `scripts/chart.py`: the benchmark round (open-book arms, closed-book arms, results page, chart). Results: [results.md](results.md), bar check: [bar-check.md](bar-check.md).
- `scripts/hotpot.py`: stretch experiment.
- `popqa_sample_ids.json`: the 300 sampled PopQA ids (60 per popularity quintile, seed 20260101).

## Design notes
- The corpus is independent of the benchmark: the full Wikipedia dump, not PopQA gold pages.
- Passage = `Title: lead` where lead = first two non-empty paragraphs capped at 1,500 characters.
- Plain retrieval = FTS5 BM25 (`bm25(fts, 5.0, 1.0)`, title weighted 5x) over the question's non-stopword tokens OR-ed together.
- Boosted retrieval = the longest question span that exactly equals an article title (case-insensitive) goes first, then BM25 fills to k=5.
  The entity is found from the question text only, never from PopQA's gold fields.
- Retrieval v2 (frozen in `retrieval_v2.json`): candidate articles re-ranked by nomic embedding of the lead, then 120-200 word passages from the full text, BM25 top-30 re-ranked by embedding, top 5 to the reader.
- Thinking is disabled with `"reasoning_effort": "none"` (the only setting that stopped qwen3.5 from thinking in LM Studio);
  `<think>` blocks are also stripped before scoring. Empty or truncated answers are counted as wrong and reported per arm: none for gemma and qwen3.5, but `deepseek-flash` had 39 of 1,000 PopQA closed-book answers (11 open-book) run out of its 2,048-token budget and come back empty (see results.md for the sensitivity).
- Requests: temperature 0, `max_tokens` 64, 4 concurrent. Latency is wall time per request under that concurrency.

## Package parity and existing data

The ranking functions and `Retriever` now come from `pocketpedia.retrieve`.
Benchmark runs use the strict `retrieve()` method: an embedding failure stops the
run instead of recording v1 results under a v2 label. Interactive CLI/MCP search
uses `search()`, which warns and falls back. The frozen config in this directory
and the packaged config are identical. Default k=5 preserves the recorded ranking.
The package's builder retains the original tables, tokeniser, leads and full text;
it builds into temporary files and refuses to overwrite an existing index.

Run package tests from the repository root with `python -m unittest discover -s tests`.
The v1 parity test reads 20 dev questions and the original spike's stored document
IDs, resolves their exact leads, and compares every returned title and passage.
The v2 fixture golden results were generated with the original benchmark code
and the deterministic fake embedder in `tests/fixtures.py`.
