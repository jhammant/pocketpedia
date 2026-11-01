# /// script
# dependencies = ["pyarrow"]
# ///
"""Stretch: HotpotQA (distractor validation, questions+answers only) closed vs 1-step vs 2-step retrieval.
Usage: hotpot.py <validation.parquet> <index_dir> <model> <out_dir> [n=100]"""
import json, os, random, re, sqlite3, sys, string
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import popqa, pyarrow.parquet as pq

pq_path, index_dir, model, out_dir = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 100
rows = pq.read_table(pq_path, columns=["id", "question", "answer", "type"]).to_pylist()
rows = random.Random(20260101).sample(rows, n)

def norm(s):
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower().translate(str.maketrans("", "", string.punctuation)))
    return " ".join(s.split())
def correct(pred, gold): return bool(re.search(r"(?<!\w)" + re.escape(norm(gold)) + r"(?!\w)", norm(pred)))

REWRITE = ("Given the question and the passages found so far, write ONE short search query (names/keywords only, no explanation) "
           "for the Wikipedia page holding the information still missing.")
def rewrite(question, psgs):
    ctx = "\n\n".join(f"[{i+1}] {t}: {l[:400]}" for i, (t, l) in enumerate(psgs))
    msgs = [{"role": "system", "content": REWRITE}, {"role": "user", "content": f"Question: {question}\n\nPassages:\n{ctx}"}]
    return (popqa.chat(model, msgs)[0].splitlines() or [""])[0]

def job(args):
    r, cond = args
    db = sqlite3.connect(f"file:{index_dir}/index.sqlite?mode=ro", uri=True)
    q, psgs = r["question"], None
    if cond != "closed":
        ids1 = popqa.bm25(db, q, 5); psgs = popqa.passages(db, ids1)
        if cond == "twostep":
            q2 = rewrite(q, psgs)
            ids2 = [d for d in popqa.bm25(db, q2, 5) if d not in ids1]
            psgs = popqa.passages(db, ids1[:3] + ids2[:3])
    ans, lat, _, fin = popqa.chat(model, popqa.messages(q, psgs))
    return {"id": r["id"], "type": r["type"], "q": q, "gold": r["answer"], "answer": ans, "latency": lat, "ok": correct(ans, r["answer"])}

popqa.chat(model, popqa.messages("What is the capital of France?", None))
summary = {}
for cond in ("closed", "onestep", "twostep"):
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(job, [(r, cond) for r in rows]))
    path = f"{out_dir}/{model.replace('/', '_')}__{cond}.jsonl"
    open(path, "w").write("\n".join(json.dumps(x) for x in res) + "\n")
    summary[cond] = {"acc": sum(x["ok"] for x in res) / n, "latency": sum(x["latency"] for x in res) / n,
                     **{t: sum(x["ok"] for x in res if x["type"] == t) / max(1, sum(x["type"] == t for x in res)) for t in ("bridge", "comparison")}}
    print(model, cond, summary[cond], flush=True)
json.dump(summary, open(f"{out_dir}/{model.replace('/', '_')}__summary.json", "w"), indent=1)
