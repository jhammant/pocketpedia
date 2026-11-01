"""PopQA test accuracy by popularity quintile, one line per arm (solid = open-book v2, dashed = closed-book).
Run: uv run --isolated --with matplotlib python -I scripts/chart.py data/test_v2/report.json results-popqa-quintiles.png"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open(sys.argv[1]))["popqa"]; Q = [f"Q{k}" for k in range(1, 6)]
# (key, label, colour, linestyle, metric): gpt-oss closed uses the NFKC metric (see results.md); all others the paper metric
ARMS = [("google/gemma-3-4b|v2", "gemma-3-4b + Wikipedia (v2)", "#1b6ca8", "-", "loose"),
        ("google/gemma-3-4b|closed", "gemma-3-4b closed-book", "#1b6ca8", "--", "loose"),
        ("qwen/qwen3.5-35b-a3b|v2", "qwen3.5-35b-a3b + Wikipedia", "#2a9d8f", "-", "loose"),
        ("qwen/qwen3.5-35b-a3b|closed", "qwen3.5-35b-a3b closed-book", "#2a9d8f", "--", "loose"),
        ("openai/gpt-oss-120b|closed", "gpt-oss-120b closed-book (NFKC, n=500)", "#c1440e", "--", "nfkc"),
        ("openai/gpt-oss-120b|v2", "gpt-oss-120b + Wikipedia (NFKC, ceiling)", "#c1440e", "-", "nfkc"),
        ("deepseek-flash|v2", "deepseek-flash + Wikipedia", "#6a4c93", "-", "loose"),
        ("deepseek-flash|closed", "deepseek-flash closed-book", "#6a4c93", "--", "loose")]
fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
for key, label, col, ls, m in ARMS:
    if key not in r: continue
    y = [100 * r[key][m][q] for q in Q]
    ax.plot(Q, y, ls, color=col, marker="o" if ls == "-" else "s", ms=5, lw=2.2 if ls == "-" else 1.6, label=f"{label} ({100 * r[key][m]['overall']:.1f}% overall)")
ax.set_xticks(range(5)); ax.set_xticklabels(["Q1\nleast popular", "Q2", "Q3", "Q4", "Q5\nmost popular"])
ax.set_ylabel("PopQA accuracy (%)"); ax.set_ylim(0, 100); ax.grid(alpha=.25)
ax.set_title("PopQA test set: accuracy by entity popularity\nsolid = with Wikipedia (retrieval v2), dashed = from memory", fontsize=12)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, framealpha=.95)
fig.text(.01, .003, "n=1000 (200 per quintile) except gpt-oss-120b, n=500 (100 per quintile) and its open-book arm (see results.md). Per-point 95% CI about +/-6 to 9 points.", fontsize=7)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(sys.argv[2])
