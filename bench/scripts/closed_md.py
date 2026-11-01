"""Render the closed-book report json into markdown tables (stdout). Run with `python -I scripts/closed_md.py data/closed_report.json`."""
import json, sys
r = json.load(open(sys.argv[1])); pct = lambda x: f"{100 * x:.1f}%"
ORDER = ["google/gemma-3-4b", "qwen/qwen3.5-35b-a3b", "mistral-medium-3.5-128b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b", "deepseek-flash"]
arms = [a for a in ORDER if a in r["popqa"]]
for metric, title in (("loose", "paper metric (case-insensitive substring)"), ("word", "word-boundary variant"), ("nfkc", "paper metric after Unicode NFKC normalisation (turns U+202F and similar into plain spaces)")):
    print(f"\n### PopQA test, {title}\n\n| Arm | n | Overall | Q1 rare | Q2 | Q3 | Q4 | Q5 popular | Mean latency | Empty | Truncated |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        e = r["popqa"][a]; m = e[metric]
        print(f"| {a} | {e['n']} | {pct(m['overall'])} | " + " | ".join(pct(m[f'Q{k}']) for k in range(1, 6)) + f" | {e['latency']:.1f} s | {e['empty']} | {e['truncated']} |")
print("\n### SimpleQA (gpt-oss-120b grader, official GRADER_TEMPLATE)\n\n| Arm | n | Correct | Incorrect | Not attempted | Correct given attempted | F-score | Mean latency | Empty answers | Truncated | Grader unparsed |\n|---|---|---|---|---|---|---|---|---|---|---|")
for a in [a for a in ORDER if a in r["simpleqa"]]:
    e = r["simpleqa"][a]
    if "correct" not in e: print(f"| {a} | {e['n']} | not graded | | | | | | | | |"); continue
    print(f"| {a} | {e['graded']} | {pct(e['correct'])} | {pct(e['incorrect'])} | {pct(e['not_attempted'])} | {pct(e['correct_given_attempted'])} | {e['f_score']:.3f} | {e['latency']:.1f} s | {e['empty']} | {e['truncated']} | {e['unparsed']} |")
