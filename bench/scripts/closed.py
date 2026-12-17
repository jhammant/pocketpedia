"""Closed-book arms on the PopQA test set and a SimpleQA sample, plus SimpleQA grading and reports. Run with `python -I`.
  closed.py run    <arm> <bench> [subset]   bench = popqa | simpleqa; subset = "half" runs a stratified 50% (recorded in the report)
  closed.py grade  <grader_model>           grade every SimpleQA run with the official GRADER_TEMPLATE
  closed.py report <out_json>
Resumable: one jsonl per arm and benchmark in data/closed_runs/, finished ids are skipped."""
import json, os, re, subprocess, sys, time, unicodedata, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import popqa, simpleqa
from runner import run_jobs
from simpleqa_grader_template import GRADER_TEMPLATE

RUNS = f"{ROOT}/data/closed_runs"
DEEPSEEK = os.environ.get("DEEPSEEK_CLI") or os.path.expanduser("~/dev/skills/deepseek-skill/skill/scripts/deepseek")  # the `deepseek` CLI that injects the API key
SYS = {"popqa": popqa.SYS,
       "simpleqa": "Answer the question concisely with only the answer: a few words, no explanation. If you are not sure, answer \"I don't know\"."}
# spike settings for non-reasoning arms; reasoning arms get a bigger budget and a low reasoning effort
NONREASON = {"max_tokens": 64, "reasoning_effort": "none"}
ARMS = {"google/gemma-3-4b": NONREASON, "qwen/qwen3.5-35b-a3b": NONREASON, "mistral-medium-3.5-128b": NONREASON,
        "openai/gpt-oss-120b": {"max_tokens": 2048, "reasoning_effort": "low"},
        "qwen/qwen3.8-27b": {"max_tokens": 2048, "reasoning_effort": "low"},
        "deepseek-flash": {"max_tokens": 2048}}
STATS = ["Q1", "Q2", "Q3", "Q4", "Q5"]

def post(path, body, timeout=900):
    req = urllib.request.Request(popqa.API + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)

def ask(arm, system, question):
    """-> (answer, latency, finish, reasoning_chars, completion_tokens)"""
    t0 = time.time(); cfg = ARMS[arm]
    if arm == "deepseek-flash":
        out = subprocess.run([DEEPSEEK, "ask", "--json", "--model", arm, "--system", system, "--max-tokens", str(cfg["max_tokens"]),
                              "--temperature", "0", question], capture_output=True, text=True, timeout=900)
        d = json.loads(out.stdout)  # a non-JSON reply raises and stops the run (the key is never in stdout)
        return popqa.clean(d["content"]), time.time() - t0, d["finish_reason"], d.get("reasoning_chars", 0), d["usage"]
    d = post("/chat/completions", {"model": arm, "temperature": 0, "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}], **cfg})
    m, c = d["choices"][0]["message"], d["choices"][0]
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    return popqa.clean(m.get("content")), time.time() - t0, c["finish_reason"], len(reasoning), d.get("usage", {})

def questions(bench):
    if bench == "popqa":
        rows = popqa.load(f"{ROOT}/data/popqa/test.tsv"); by = {r["id"]: r for r in rows}
        ids = json.load(open(f"{ROOT}/popqa_test_ids.json")); q = popqa.quintiles(rows)
        return ids, {i: by[i]["question"] for i in ids}, {i: by[i] for i in ids}, {i: q[i] for i in ids}
    rows = simpleqa.load(f"{ROOT}/data/simpleqa/simple_qa_test_set.csv"); ids = json.load(open(f"{ROOT}/simpleqa_ids.json"))
    return ids, {i: rows[i]["problem"] for i in ids}, {i: rows[i] for i in ids}, {}

def pick(bench, ids, subset):
    """'half' = every other id; popqa ids are stored 200 per quintile in random order, so this keeps 100 per quintile."""
    if subset != "half": return ids
    return [i for k in range(0, len(ids), 200 if bench == "popqa" else len(ids)) for i in ids[k:k + (200 if bench == "popqa" else len(ids))][::2]]

def run(arm, bench, subset=None):
    os.makedirs(RUNS, exist_ok=True)
    ids, qs, _, _ = questions(bench); ids = pick(bench, ids, subset)
    path = f"{RUNS}/{arm.replace('/', '_')}__{bench}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    todo = [i for i in ids if i not in done]
    ask(arm, SYS[bench], "What is the capital of France?")  # warm-up, not timed or scored
    def job(i):
        a, lat, fin, rc, usage = ask(arm, SYS[bench], qs[i])
        return {"id": i, "answer": a, "latency": lat, "finish": fin, "reasoning_chars": rc, "usage": usage}
    with open(path, "a") as f:
        n = 0
        def save(rec):
            nonlocal n
            f.write(json.dumps(rec) + "\n"); f.flush()
            if n % 25 == 0: print(arm, bench, n, "/", len(todo), flush=True)
            n += 1
        run_jobs(todo, job, save)

# ---------- SimpleQA grading ----------
def grade(grader):
    ids, qs, rows, _ = questions("simpleqa"); cache = {}  # (id, answer) -> grade record: identical answers (e.g. "I don't know") are graded once
    for fn in sorted(os.listdir(RUNS)):
        if not fn.endswith("__simpleqa.jsonl"): continue
        gpath = f"{RUNS}/{fn[:-len('.jsonl')]}.grades.jsonl"
        done = {json.loads(l)["id"] for l in open(gpath)} if os.path.exists(gpath) else set()
        recs = [json.loads(l) for l in open(f"{RUNS}/{fn}")]; todo = [r for r in recs if r["id"] not in done]
        def job(r):
            if (r["id"], r["answer"]) in cache: return {**cache[(r["id"], r["answer"])], "cached": True}
            prompt = GRADER_TEMPLATE.format(question=qs[r["id"]], target=rows[r["id"]]["answer"], predicted_answer=r["answer"])
            for budget in (4096, 12000):  # retry once with a bigger budget if the grader ran out of tokens while reasoning
                d = post("/chat/completions", {"model": grader, "temperature": 0, "reasoning_effort": "low", "max_tokens": budget,
                                               "messages": [{"role": "user", "content": prompt}]})
                text = popqa.clean(d["choices"][0]["message"].get("content"))
                if text: break
            m = re.search(r"(A|B|C)", text)  # the official parse; the official default for no match is C
            return {"id": r["id"], "answer": r["answer"], "grade": m.group(0) if m else "C", "unparsed": m is None, "raw": text[:200], "finish": d["choices"][0]["finish_reason"]}
        with open(gpath, "a") as f:
            n = 0
            def save(g):
                nonlocal n
                cache[(g["id"], g["answer"])] = g
                f.write(json.dumps(g) + "\n"); f.flush()
                if n % 50 == 0: print("grade", fn, n, "/", len(todo), flush=True)
                n += 1
            run_jobs(todo, job, save)

# ---------- reports ----------
def report(out):
    res = {"popqa": {}, "simpleqa": {}}
    _, _, prow, quint = questions("popqa")
    for fn in sorted(os.listdir(RUNS)):
        if not fn.endswith(".jsonl") or fn.endswith(".grades.jsonl"): continue
        arm, bench = fn[:-6].split("__"); arm = arm.replace("_", "/", 1) if "/" not in arm and arm in {a.replace("/", "_") for a in ARMS} else arm; recs = {}
        for l in open(f"{RUNS}/{fn}"): r = json.loads(l); recs[r["id"]] = r
        e = {"n": len(recs), "latency": sum(r["latency"] for r in recs.values()) / len(recs),
             "empty": sum(not r["answer"] for r in recs.values()), "truncated": sum(r["finish"] == "length" for r in recs.values()),
             "with_reasoning": sum(r["reasoning_chars"] > 0 for r in recs.values()),
             "completion_tokens": sum((r["usage"] or {}).get("completion_tokens", 0) for r in recs.values())}
        if bench == "popqa":
            nk = lambda x: unicodedata.normalize("NFKC", x)  # gpt-oss emits U+202F (narrow no-break space) inside names
            for name, f_ in (("loose", popqa.hit_loose), ("word", popqa.hit_word), ("nfkc", lambda a, g: popqa.hit_loose(nk(a), [nk(x) for x in g]))):
                ok = {i: f_(r["answer"], prow[i]["answers"]) for i, r in recs.items()}
                e[name] = {"overall": sum(ok.values()) / len(ok), **{f"Q{k}": sum(v for i, v in ok.items() if quint[i] == k) / max(1, sum(quint[i] == k for i in ok)) for k in range(1, 6)}}
            half = set(pick("popqa", list(prow), "half")); okn = [f_(r["answer"], prow[i]["answers"]) for i, r in recs.items() if i in half]
            e["nfkc_on_half_subset"] = {"n": len(okn), "acc": sum(okn) / max(1, len(okn))}  # same 500 ids for every arm, for like-for-like comparison
            e["n_per_quintile"] = {f"Q{k}": sum(quint[i] == k for i in recs) for k in range(1, 6)}
        else:
            gp = f"{RUNS}/{fn[:-6]}.grades.jsonl"
            if os.path.exists(gp):
                g = {json.loads(l)["id"]: json.loads(l) for l in open(gp)}
                n = len(g); c = sum(x["grade"] == "A" for x in g.values()); w = sum(x["grade"] == "B" for x in g.values()); na = sum(x["grade"] == "C" for x in g.values())
                cga = c / (c + w) if c + w else 0; cr = c / n
                e.update({"graded": n, "correct": cr, "incorrect": w / n, "not_attempted": na / n, "correct_given_attempted": cga,
                          "f_score": 2 * cga * cr / (cga + cr) if cga + cr else 0, "unparsed": sum(x["unparsed"] for x in g.values()),
                          "grader_truncated": sum(x["finish"] == "length" for x in g.values())})
        res[bench][arm] = e
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "run": run(a[0], a[1], a[2] if len(a) > 2 else None)
    elif c == "grade": grade(a[0])
    elif c == "report": report(a[0])
