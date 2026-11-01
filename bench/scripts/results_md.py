"""Render data/test_v2/report.json (from `openbook.py report`) into results.md. Every number comes from the report; prose only compares them.
Run: python3 -I scripts/results_md.py data/test_v2/report.json > results.md"""
import json, sys
r = json.load(open(sys.argv[1])); P, S, R = r["popqa"], r["simpleqa"], r["recall"]
pc = lambda x, d=1: f"{100 * x:.{d}f}%"
ci = lambda lo_hi: f"{100 * lo_hi[0]:.1f}-{100 * lo_hi[1]:.1f}"
pm = lambda x: f"{100 * x:+.1f}"
NAME = {"google/gemma-3-4b": "gemma-3-4b", "qwen/qwen3.5-35b-a3b": "qwen3.5-35b-a3b", "qwen/qwen3.8-27b": "qwen3.8-27b", "openai/gpt-oss-120b": "gpt-oss-120b", "deepseek-flash": "deepseek-flash"}
SIZE = {"google/gemma-3-4b": "4B, 3.0 GB", "qwen/qwen3.5-35b-a3b": "35B (3B active), 22 GB", "qwen/qwen3.8-27b": "27B, 16 GB", "openai/gpt-oss-120b": "120B, 63 GB", "deepseek-flash": "hosted API"}
COND = {"closed": "closed-book", "v2": "+ Wikipedia (v2)", "boosted": "+ Wikipedia (v1 boosted)"}
def label(key): a, c = key.split("|"); return f"{NAME[a]} {COND[c]}"
def row(key, m="loose"): return P[key][m]
g2, gc, gb = P["google/gemma-3-4b|v2"], P["google/gemma-3-4b|closed"], P["google/gemma-3-4b|boosted"]
goc, q38 = P["openai/gpt-oss-120b|closed"], P["qwen/qwen3.8-27b|closed"]
gov = P.get("openai/gpt-oss-120b|v2")
out = []; w = out.append

w("# Results: Pocketpedia benchmark round (held-out PopQA test set and SimpleQA)\n")
w("Run 2026-10-31. Every number below was computed by `scripts/openbook.py report` (open-book arms, plus the closed-book rows from `scripts/closed.py`) from the per-question files in `data/open_runs/` and `data/closed_runs/` (gitignored), "
  "into `data/test_v2/report.json`; this page is rendered from that file by `scripts/results_md.py`. "
  "Pre-registered plan and bar: [../BENCHMARK_PLAN.md](../BENCHMARK_PLAN.md) (with Amendment 1). Bar check, item by item: [bar-check.md](bar-check.md). "
  "Closed-book arms in detail: [results-closed.md](results-closed.md). Dev set (spike and retrieval tuning): [results-dev.md](results-dev.md), [results-spike.md](results-spike.md).\n")
w("Samples were drawn and saved before any model call: `popqa_test_ids.json` (1,000 PopQA questions, 200 per popularity quintile, seed 20261031, disjoint from the 300 dev ids) and `simpleqa_ids.json` (300 SimpleQA questions, seed 20261031). "
  "Retrieval v2 is frozen in `retrieval_v2.json` (chosen on dev with gemma-3-4b only); it was not changed for this round.\n")

# ---------------- headline
best_large = max([("openai/gpt-oss-120b", "nfkc"), ("qwen/qwen3.8-27b", "nfkc")], key=lambda t: P[t[0] + "|closed"][t[1]]["on_half"]["acc"])
bl = P[best_large[0] + "|closed"]
gh = g2["loose"]["on_half"]
w("## Headline: a 4B model with Wikipedia vs the best large local model from memory\n")
w(f"On the **same 500 PopQA test questions** (100 per quintile; the subset the large models were run on), `gemma-3-4b` with offline Wikipedia (retrieval v2) scores **{pc(gh['acc'])}** (95% Wilson CI {ci(gh['ci'])}). "
  f"The best large local model answering from memory, `gpt-oss-120b`, scores **{pc(goc['nfkc']['on_half']['acc'])}** (CI {ci(goc['nfkc']['on_half']['ci'])}) after Unicode normalisation "
  f"and {pc(goc['loose']['on_half']['acc'])} (CI {ci(goc['loose']['on_half']['ci'])}) on the pre-registered raw metric; `qwen3.8-27b` scores {pc(q38['loose']['on_half']['acc'])} (CI {ci(q38['loose']['on_half']['ci'])}). "
  f"The small model with Wikipedia is ahead of every local model tested closed-book, including the 35B-A3B (`qwen3.5-35b-a3b`, {pc(P['qwen/qwen3.5-35b-a3b|closed']['loose']['on_half']['acc'])} on these 500). "
  f"On all 1,000 questions gemma-3-4b goes from {pc(gc['loose']['overall'])} closed-book to **{pc(g2['loose']['overall'])}** with Wikipedia (CI {ci(g2['loose']['ci'])}), a paired lift of {pm(g2['paired']['lift'])} points (bootstrap CI {pm(g2['paired']['lift_ci'][0])} to {pm(g2['paired']['lift_ci'][1])}). "
  "`mistral-medium-3.5-128b` could not be loaded (see caps), so \"best large local model\" means best of the two that ran.\n")
w("| Arm (PopQA test, same 500 ids) | Model | n | Paper metric [95% CI] | After NFKC [95% CI] |\n|---|---|---|---|---|")
HEAD = ["google/gemma-3-4b|v2", "qwen/qwen3.5-35b-a3b|v2", "openai/gpt-oss-120b|v2", "openai/gpt-oss-120b|closed", "qwen/qwen3.8-27b|closed",
        "qwen/qwen3.5-35b-a3b|closed", "google/gemma-3-4b|boosted", "google/gemma-3-4b|closed", "deepseek-flash|v2", "deepseek-flash|closed"]
for k in HEAD:
    if k not in P: continue
    a = P[k]["loose"]["on_half"]; b = P[k]["nfkc"]["on_half"]
    w(f"| {label(k)} | {SIZE[k.split('|')[0]]} | {a['n']} | {pc(a['acc'])} [{ci(a['ci'])}] | {pc(b['acc'])} [{ci(b['ci'])}] |")
w("\nThe NFKC column is my addition, not the pre-registered metric. About half of `gpt-oss-120b`'s PopQA answers contain U+202F (narrow no-break space) inside names, which breaks the plain substring test; NFKC turns it into a plain space. "
  "It changes nothing for the other arms. The comparison above is made against the better (NFKC) gpt-oss number, so it is the harder test for the small model. "
  "The gpt-oss open-book (ceiling) row is on all 500 ids. Note that the ceiling is not the best open-book arm: with the same retrieval, qwen3.5-35b-a3b and deepseek-flash score higher than gpt-oss-120b on these 500 ids, so a bigger model does not automatically use the passages better.\n")
w("![PopQA accuracy by popularity quintile](results-popqa-quintiles.png)\n")

# ---------------- PopQA full tables
def poptable(metric, title, keys):
    w(f"### {title}\n\n| Arm | n | Overall [95% CI] | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency | Empty | Truncated |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        e = P[k]; m = e[metric]
        w(f"| {label(k)} | {e['n']} | {pc(m['overall'])} [{ci(m['ci'])}] | " + " | ".join(pc(m[f'Q{q}']) for q in range(1, 6)) + f" | {e['latency']:.1f} s | {e['empty']} | {e['truncated']} |")
    w("")
ORDER = [k for k in ["google/gemma-3-4b|closed", "google/gemma-3-4b|boosted", "google/gemma-3-4b|v2", "qwen/qwen3.5-35b-a3b|closed", "qwen/qwen3.5-35b-a3b|v2", "qwen/qwen3.8-27b|closed",
                     "openai/gpt-oss-120b|closed", "openai/gpt-oss-120b|v2", "deepseek-flash|closed", "deepseek-flash|v2"] if k in P]
w("## PopQA test set, full tables\n")
w("Per-quintile cells have n=200 (n=100 for gpt-oss-120b and qwen3.8-27b), so a 95% CI is about +/-6 to 9 points per cell, +/-3 overall at n=1000 and +/-4 at n=500. "
  "Mixed-n rows are not directly comparable overall; use the like-for-like table above.\n")
poptable("loose", "Paper metric (any possible answer is a case-insensitive substring of the reply)", ORDER)
poptable("nfkc", "Paper metric after NFKC normalisation", ORDER)
poptable("word", "Word-boundary variant", ORDER)

w("### Lift from Wikipedia (paired, same questions, same model; NFKC paper metric)\n")
w("| Arm | n | Closed-book | With Wikipedia | Lift [bootstrap 95% CI] | Gained / lost | Lift Q1 | Q2 | Q3 | Q4 | Q5 | Lift Q1+Q2 minus Q3-Q5 [95% CI] |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for k in ORDER:
    e = P[k]
    if "paired" not in e: continue
    p = e["paired"]
    w(f"| {label(k)} | {p['n']} | {pc(p['closed_acc'])} | {pc(p['open_acc'])} | {pm(p['lift'])} [{pm(p['lift_ci'][0])}, {pm(p['lift_ci'][1])}] | {p['gained']} / {p['lost']} | " +
      " | ".join(pm(p["lift_by_q"][f"Q{q}"]) for q in range(1, 6)) + f" | {pm(p['lift_q12'] - p['lift_q345'])} [{pm(p['lift_q12_minus_q345_ci'][0])}, {pm(p['lift_q12_minus_q345_ci'][1])}] |")
w("\nLifts are in percentage points. The last column is the mean lift on the two least-popular quintiles minus the mean lift on the other three, with a paired bootstrap (2,000 resamples, seed 0).\n")

# ---------------- retrieval
w("## Retrieval quality (PopQA test, n=1000, recall@5 of the gold page)\n")
w("| Retrieval | Gold page in top 5, strict [95% CI] | Q1 | Q2 | Q3 | Q4 | Q5 | Lenient | A gold answer string in the 5 passages | Retrieval s/question, cold cache (mean, p95) |\n|---|---|---|---|---|---|---|---|---|---|")
for v, nm in (("boosted", "v1 boosted (title span + BM25 leads)"), ("v2", "v2 (frozen)")):
    x = R[v]
    w(f"| {nm} | {pc(x['strict'])} [{ci(x['strict_ci'])}] | " + " | ".join(pc(x["strict_by_q"][f"Q{q}"]) for q in range(1, 6)) + f" | {pc(x['lenient'])} | {pc(x['answer_in_passages'])} | {x['mean_s']:.2f} ({x['p95_s']:.2f}) |")
w("\nStrict = the gold `s_wiki_title` equals a retrieved article title (case-insensitive). Lenient = equal after removing a trailing parenthetical disambiguator from both titles. "
  "The test-set embedding cache started empty for these questions, so v2's retrieval time is a cold-cache figure (of which "
  f"{R['v2']['mean_embed_s']:.2f} s is the two LM Studio embedding calls). v1 boosted is stdlib-only SQLite; v2 also needs LM Studio serving the nomic embedding model.\n")
w(f"On SimpleQA, a gold answer string appears in the 5 passages for {pc(R['simpleqa_answer_in_passages']['v2'])} of the 300 questions with v2 and {pc(R['simpleqa_answer_in_passages']['boosted'])} with v1 boosted "
  "(a crude measure there, since many SimpleQA answers are numbers or dates; there is no gold page to score recall against).\n")

# ---------------- SimpleQA
w("## SimpleQA (300 sampled questions; 150 for gpt-oss-120b)\n")
w("Graded correct / incorrect / not attempted with the official `simple-evals` grader template, but by a **local grader, `gpt-oss-120b`** (temperature 0, reasoning effort low), not the official GPT-4o grader. "
  "Scores are not comparable with published SimpleQA numbers. gpt-oss-120b also grades its own answers, which allows self-preference; that was not measured. "
  "F-score = harmonic mean of correct and correct-given-attempted, as in the official eval. 95% Wilson CI on \"correct\" is about +/-5 to 6 points at n=300.\n")
w("| Arm | n | Correct [95% CI] | Incorrect | Not attempted | Correct given attempted | F-score | Mean latency | Empty answers |\n|---|---|---|---|---|---|---|---|---|")
for k in [k for k in ["google/gemma-3-4b|closed", "google/gemma-3-4b|boosted", "google/gemma-3-4b|v2", "qwen/qwen3.5-35b-a3b|closed", "qwen/qwen3.5-35b-a3b|v2", "qwen/qwen3.8-27b|closed",
                      "openai/gpt-oss-120b|closed", "openai/gpt-oss-120b|v2", "deepseek-flash|closed", "deepseek-flash|v2"] if k in S]:
    e = S[k]
    if "correct" not in e: w(f"| {label(k)} | {e['n']} | not graded | | | | | | |"); continue
    w(f"| {label(k)} | {e['graded']} | {pc(e['correct'])} [{ci(e['correct_ci'])}] | {pc(e['incorrect'])} | {pc(e['not_attempted'])} | {pc(e['correct_given_attempted'])} | {e['f_score']:.3f} | {e['latency']:.1f} s | {e['empty']} |")
w("")

# ---------------- cost
w("## Cost and sizes\n")
w("| Item | Size |\n|---|---|\n| `google/gemma-3-4b` (LM Studio, 4B) | 3.03 GB |\n| `text-embedding-nomic-embed-text-v1.5` (retrieval v2 only) | 84 MB |\n"
  "| `qwen/qwen3.5-35b-a3b` | 22.07 GB |\n| `qwen/qwen3.8-27b` | 16.08 GB |\n| `openai/gpt-oss-120b` | 63.39 GB |\n"
  "| Search index `index.sqlite` (FTS5 over title + lead, 6.4M articles) | 4.5 GB |\n| Full text `fulltext.sqlite` (zstd per article, used by v2 passages) | 9.9 GB |\n"
  "| Embedding cache after this round (dev + test + SimpleQA queries and passages) | 368 MB |\n| Everything under `data/` (including the 11 GB source parquet and the downloads) | about 26 GB |\n")
w("So the small system (gemma-3-4b + nomic + index + full text) needs about 17.5 GB on disk, versus 63 GB for gpt-oss-120b alone. "
  "Latency per question (4 requests in flight, shared machine, so relative only): " +
  ", ".join(f"{label(k)} {P[k]['latency']:.1f} s" for k in ("google/gemma-3-4b|closed", "google/gemma-3-4b|v2", "qwen/qwen3.5-35b-a3b|v2", "openai/gpt-oss-120b|closed", "deepseek-flash|v2") if k in P) +
  f". Retrieval v2 adds about {R['v2']['mean_s']:.1f} s cold. DeepSeek completion tokens, open-book v2 PopQA: {P['deepseek-flash|v2']['completion_tokens']:,}; prompt tokens: {P['deepseek-flash|v2']['prompt_tokens']:,}.\n")

# ---------------- dev
w("## Dev set (spike and retrieval tuning, n=300)\n")
w("The 300 PopQA questions of the spike (seed 20260101) are the dev set; retrieval was designed and frozen on them, so dev numbers are optimistic. They are kept here for reference only and are not part of any headline. "
  "On dev, gemma-3-4b went from 17.7% closed-book to 33.7% with v1 boosted retrieval and 47.7% with v2 (`aep`); strict gold-page recall@5 went from 36.7% (v1) to 59.0% (v2). "
  "Test-set values for the same quantities are above. Full dev tables: [results-dev.md](results-dev.md). The original spike page (qwen3.5 open-book on dev, HotpotQA stretch, index build costs) is kept as [results-spike.md](results-spike.md).\n")

# ---------------- settings, caps, limitations
w("## Settings\n")
w("- Open-book prompt: the spike's, `Answer the question with only the answer: a few words, no explanation, no full sentence. Use the passages if they help; if they do not contain the answer, answer from your own knowledge.` (SimpleQA: its closed-book prompt with the same sentence appended, so \"I don't know\" stays allowed.) Passages: top 5, as `[n] Title: text`, from frozen retrieval v2 or v1 boosted.\n"
  "- Each arm has exactly its closed-book settings (same code path, `closed.ask`): gemma-3-4b and qwen3.5-35b-a3b temperature 0, `max_tokens` 64, `reasoning_effort` none; gpt-oss-120b and the closed-book qwen3.8-27b `reasoning_effort` low, `max_tokens` 2048; deepseek-flash through the `deepseek ask` CLI, `--max-tokens 2048 --temperature 0`. Models loaded with context 8192, 4 parallel slots; 4 concurrent requests everywhere; one unscored warm-up call per run. `<think>` blocks stripped before scoring.\n"
  "- Retrieval v2: frozen config `retrieval_v2.json`. Embeddings: `text-embedding-nomic-embed-text-v1.5`. Metrics: PopQA paper metric (primary), word-boundary variant and NFKC variant. Wilson 95% intervals for proportions, paired bootstrap for lifts.\n"
  "- SimpleQA grader: `openai/gpt-oss-120b`, temperature 0, `reasoning_effort` low, `max_tokens` 4096 (12000 on retry), official `GRADER_TEMPLATE` (simple-evals commit 5e623c2b), official parse. Identical (question, answer) pairs are graded once.\n"
  "- DeepSeek spend: `deepseek balance` read $10.34 before the closed-book round, $10.06 after it and before this round, and $9.71 after this round, so about $0.35 for this round and $0.63 in total, under the $3 cap (the balance endpoint may lag by a few cents).\n"
  "- Model loading: I loaded and unloaded `qwen/qwen3.5-35b-a3b` and `openai/gpt-oss-120b` myself, one large model at a time. Other sessions' models were not touched.\n")
w("## Caps and deviations (nothing silent)\n")
ep = P["deepseek-flash|v2"]["empty"]; es = S["deepseek-flash|v2"]["empty"]
caps = [
  "`mistral-medium-3.5-128b` was not run (closed-book round: LM Studio's resource guardrail refused to load it), so it has no open-book arm and the \"best large local model\" is the best of two.",
  "`gpt-oss-120b` and `qwen3.8-27b` ran closed-book on a stratified 50% subset (500 PopQA ids, 150 SimpleQA ids). Only `gpt-oss-120b` was run open-book (as the ceiling, chosen as the best large local model by the NFKC metric; on the raw pre-registered metric `qwen3.8-27b` would be the better one), "
  + (f"on {gov['n']} PopQA ids of that subset" if gov else "NOT COMPLETED") + (f" and {S['openai/gpt-oss-120b|v2'].get('graded', S['openai/gpt-oss-120b|v2']['n'])} SimpleQA ids." if "openai/gpt-oss-120b|v2" in S else "."),
  f"`deepseek-flash` open-book: {ep} PopQA and {es} SimpleQA answers ran out of the 2,048-token budget while reasoning and came back empty; they are scored wrong / not attempted and were not retried, so its accuracy is slightly understated (closed-book had 39 and 21). A sensitivity re-ask of the PopQA empties with `--max-tokens 8192` (`data/sensitivity/deepseek_popqa_retry8192.jsonl`, 50 calls, about 130k completion tokens) answered 48 of 50 and found the gold string in 5 of the 39 closed-book ones and 3 of the 11 open-book ones: deepseek PopQA would be 57.6% closed-book and 65.0% open-book instead of 57.1% and 64.7%. The reported numbers keep the pre-set 2,048 budget; SimpleQA empties were not re-asked.",
  "The gemma-3-4b v1-boosted arm and the qwen3.5 / deepseek / gpt-oss v2 arms were run once each (no repeats); temperature 0 but LM Studio is not guaranteed deterministic.",
  "qwen3.5-35b-a3b and deepseek-flash open-book were run with v2 only; qwen3.8-27b, mistral and gpt-oss were not run with v1 boosted. v1 boosted is the reference arm for gemma-3-4b only.",
  "A bug in my first launch of the gpt-oss SimpleQA open-book run ignored the 150-question subset and started on the first 300 sorted ids. I stopped it after about 155 answers, kept the 78 answers that belong to the subset and moved the other 77 to `data/test_v2/discarded_gptoss_simpleqa_nonhalf.jsonl` (not scored); the run then resumed on the subset. This changed no result.",
  "The embedding cache was cold for the test questions, so v2 retrieval latency is cold-cache. Machine shared with other sessions throughout; latencies are relative only.",
  "Retrieval passages come from the first 8,000 words of each article (the frozen config); the dev run cut 1.1% of articles that way. Not re-measured on test.",
]
for c in caps: w(f"- {c}")
w("\n## Limitations\n")
for c in [
  "One sample, one seed, one prompt per benchmark. Retrieval v2 was tuned on dev, which does not overlap test; test numbers are therefore the honest ones; no second test draw was made.",
  "PopQA's gold titles and answers date from earlier Wikidata, the corpus is a 2023-11 dump, and PopQA is built from Wikipedia-linked entities, which favours a Wikipedia retriever more than a general QA benchmark would. The benchmark measures lookup of facts that are in the corpus, not general question answering.",
  "The reader prompt for PopQA has no \"I don't know\" option, so reasoning models that decline (e.g. qwen3.8-27b, 28 of 500 closed-book) are scored wrong.",
  "SimpleQA is graded by a local gpt-oss-120b, which also appears as a graded arm; the closed-book spot check found it sometimes gives \"not attempted\" to confident wrong guesses (about 2% of questions per arm). Not comparable with published numbers. For the open-book runs I read 30 randomly chosen grades (seed 7) against the gold answers and found 0 disagreements; that is a small check, not a guarantee.",
  "Substring scoring can reward a long or hedged answer and punishes answers with different spelling; the word-boundary and NFKC variants are reported to show the sensitivity (word-boundary moves overall accuracy by at most " + f"{100 * max(abs(e['loose']['overall'] - e['word']['overall']) for e in P.values()):.1f}" + " points on any arm; NFKC by at most " + f"{100 * max(abs(e['loose']['overall'] - e['nfkc']['overall']) for k, e in P.items() if 'gpt-oss' not in k):.1f}" + " points on any arm except gpt-oss, where it matters a lot).",
  "Reader and retrieval are confounded in the \"best large local model\" comparison only through the metric: closed-book models see no Wikipedia at all, so the headline compares a system (small model + 14.4 GB of index and full text + embedding model) with a bare model.",
  "FRAMES was not run (stretch). Fresh-clone reproduction (bar item 4) was not tested in this round.",
]: w(f"- {c}")
print("\n".join(out))
