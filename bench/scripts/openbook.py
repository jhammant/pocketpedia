"""Open-book arms on the PopQA test set and the SimpleQA sample, plus the combined report. Run with `python -I`.
  openbook.py retrieve <bench> <retrieval>        bench = popqa | simpleqa; retrieval = v2 | boosted (frozen config, no changes)
  openbook.py run      <arm> <bench> <retrieval> [subset]   subset "half" = the same stratified 50% the closed-book run used
  openbook.py grade    <grader_model>             grade every open-book SimpleQA run (official GRADER_TEMPLATE, same code as closed.py)
  openbook.py report   <out_json>                 accuracy (with Wilson 95% CIs), recall@5, SimpleQA grades, closed-book rows
Reuses closed.ask (so each arm has exactly its closed-book settings) and popqa.messages (so the prompt is the spike's open-book prompt).
Resumable: one jsonl per arm / benchmark / retrieval in data/open_runs/, finished ids are skipped."""
import json, os, random, sys, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import closed, popqa
from runner import run_jobs

RUNS, OUT = f"{ROOT}/data/open_runs", f"{ROOT}/data/test_v2"
SYS_OPEN = {b: s + " Use the passages if they help; if they do not contain the answer, answer from your own knowledge." for b, s in closed.SYS.items()}

def bench_rows(bench):
    """-> ids, rows in popqa.retrieve's shape (id, question, answers). SimpleQA ids become 'sq<row>' so json keys round-trip."""
    if bench == "popqa":
        ids = json.load(open(f"{ROOT}/popqa_test_ids.json")); by = {r["id"]: r for r in popqa.load(f"{ROOT}/data/popqa/test.tsv")}
        return ids, [by[i] for i in ids]
    sq = closed.simpleqa.load(f"{ROOT}/data/simpleqa/simple_qa_test_set.csv"); ids = json.load(open(f"{ROOT}/simpleqa_ids.json"))
    return [f"sq{i}" for i in ids], [{"id": f"sq{i}", "question": sq[i]["problem"], "answers": [sq[i]["answer"]]} for i in ids]

def retr_path(bench): return f"{OUT}/retrieval_{bench}.json"

def interleave(ids, per_block):
    """Reorder blocks of `per_block` ids (one popularity quintile each) round-robin, so any prefix of a run is stratified."""
    blocks = [ids[k:k + per_block] for k in range(0, len(ids), per_block)]
    return [b[j] for j in range(per_block) for b in blocks if j < len(b)]

def run(arm, bench, variant, subset=None):
    os.makedirs(RUNS, exist_ok=True)
    ids, rows = bench_rows(bench); qs = {r["id"]: r["question"] for r in rows}; ret = json.load(open(retr_path(bench)))
    if bench == "popqa": ids = interleave(closed.pick("popqa", ids, subset), 100 if subset == "half" else 200)
    else: ids = ["sq%d" % i for i in closed.pick("simpleqa", [int(i[2:]) for i in ids], subset)]
    path = f"{RUNS}/{arm.replace('/', '_')}__{variant}__{bench}.jsonl"   # ends in __<bench>.jsonl, which closed.grade looks for
    rid = lambda i: int(i[2:]) if bench == "simpleqa" else i   # run records use closed.py's ids (SimpleQA row index)
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    todo = [i for i in ids if rid(i) not in done]
    closed.ask(arm, closed.SYS[bench], "What is the capital of France?")  # warm-up, not timed or scored
    def job(i):
        m = popqa.messages(qs[i], [tuple(p) for p in ret[i]["v"][variant]["passages"]])
        a, lat, fin, rc, usage = closed.ask(arm, SYS_OPEN[bench], m[1]["content"])
        return {"id": rid(i), "answer": a, "latency": lat, "finish": fin, "reasoning_chars": rc, "usage": usage}
    with open(path, "a") as f:
        n = 0
        def save(rec):
            nonlocal n
            f.write(json.dumps(rec) + "\n"); f.flush()
            if n % 25 == 0: print(arm, bench, variant, n, "/", len(todo), flush=True)
            n += 1
        run_jobs(todo, job, save)

def wilson(k, n, z=1.96):
    if not n: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5
    return ((c - h) / d, (c + h) / d)

def report(out):
    res = {"popqa": {}, "simpleqa": {}, "recall": {}}
    prow = {r["id"]: r for r in popqa.load(f"{ROOT}/data/popqa/test.tsv")}; quint = popqa.quintiles(list(prow.values()))
    nk = lambda x: unicodedata.normalize("NFKC", x)
    pids, _ = bench_rows("popqa"); half = set(closed.pick("popqa", pids, "half"))
    ret = json.load(open(retr_path("popqa")))
    for v in ("v2", "boosted"):  # recall@5 of the gold page (strict = exact title, lenient = title without a trailing "(...)")
        t = [[x.lower() for x in ret[i]["v"][v]["titles"]] for i in pids]
        st = [prow[i]["s_wiki_title"].lower() in tt for i, tt in zip(pids, t)]
        le = [popqa.base_title(prow[i]["s_wiki_title"]) in [popqa.base_title(x) for x in tt] for i, tt in zip(pids, t)]
        ai = [ret[i]["v"][v]["ans_in_ctx"] for i in pids]
        by_q = lambda flags: {f"Q{k}": sum(f for f, i in zip(flags, pids) if quint[i] == k) / sum(quint[i] == k for i in pids) for k in range(1, 6)}
        res["recall"][v] = {"n": len(pids), "strict": sum(st) / len(st), "strict_ci": wilson(sum(st), len(st)), "strict_by_q": by_q(st),
                            "lenient": sum(le) / len(le), "lenient_by_q": by_q(le), "answer_in_passages": sum(ai) / len(ai),
                            "mean_s": sum(ret[i]["v"][v]["t"] for i in pids) / len(pids), "p95_s": sorted(ret[i]["v"][v]["t"] for i in pids)[int(.95 * len(pids))],
                            "mean_embed_s": sum(ret[i]["v"][v]["t_embed"] for i in pids) / len(pids)}
    sret = json.load(open(retr_path("simpleqa")))
    res["recall"]["simpleqa_answer_in_passages"] = {v: sum(e["v"][v]["ans_in_ctx"] for e in sret.values()) / len(sret) for v in ("v2", "boosted")}
    sources = [(f"{closed.RUNS}/{fn}", fn[:-6].split("__")[0], "closed") for fn in sorted(os.listdir(closed.RUNS)) if fn.endswith(".jsonl") and not fn.endswith(".grades.jsonl")] + \
              [(f"{RUNS}/{fn}", fn[:-6].split("__")[0], fn[:-6].split("__")[1]) for fn in sorted(os.listdir(RUNS)) if fn.endswith(".jsonl") and not fn.endswith(".grades.jsonl")]
    for path, arm, cond in sources:
        arm = next(a for a in closed.ARMS if a.replace("/", "_") == arm); bench = os.path.basename(path)[:-6].split("__")[-1]
        recs = {}
        for l in open(path): r = json.loads(l); recs[r["id"]] = r
        e = {"n": len(recs), "latency": sum(r["latency"] for r in recs.values()) / len(recs), "empty": sum(not r["answer"] for r in recs.values()),
             "truncated": sum(r["finish"] == "length" for r in recs.values()), "completion_tokens": sum((r["usage"] or {}).get("completion_tokens", 0) for r in recs.values()),
             "prompt_tokens": sum((r["usage"] or {}).get("prompt_tokens", 0) for r in recs.values())}
        if bench == "popqa":
            for name, f_ in (("loose", popqa.hit_loose), ("word", popqa.hit_word), ("nfkc", lambda a, g: popqa.hit_loose(nk(a), [nk(x) for x in g]))):
                ok = {i: f_(r["answer"], prow[i]["answers"]) for i, r in recs.items()}
                sel = lambda sub: [ok[i] for i in sub]
                e[name] = {"overall": sum(ok.values()) / len(ok), "ci": wilson(sum(ok.values()), len(ok)),
                           **{f"Q{k}": sum(v for i, v in ok.items() if quint[i] == k) / max(1, sum(quint[i] == k for i in ok)) for k in range(1, 6)},
                           "n_by_q": {f"Q{k}": sum(quint[i] == k for i in ok) for k in range(1, 6)},
                           "ci_by_q": {f"Q{k}": wilson(sum(v for i, v in ok.items() if quint[i] == k), sum(quint[i] == k for i in ok)) for k in range(1, 6)}}
                h = [v for i, v in ok.items() if i in half]
                e[name]["on_half"] = {"n": len(h), "acc": sum(h) / max(1, len(h)), "ci": wilson(sum(h), len(h))}
        else:
            gp = path[:-6] + ".grades.jsonl"
            if os.path.exists(gp):
                g = {json.loads(l)["id"]: json.loads(l) for l in open(gp)}; n = len(g)
                A, B, C = (sum(x["grade"] == k for x in g.values()) for k in "ABC")
                cga = A / (A + B) if A + B else 0; cr = A / n
                e.update({"graded": n, "correct": cr, "correct_ci": wilson(A, n), "incorrect": B / n, "not_attempted": C / n, "correct_given_attempted": cga,
                          "f_score": 2 * cga * cr / (cga + cr) if cga + cr else 0, "unparsed": sum(x["unparsed"] for x in g.values())})
        res[bench][f"{arm}|{cond}"] = e
    # paired gains of open-book over closed-book for the same arm on PopQA (same ids), so lift is not confounded by subset
    for key, e in res["popqa"].items():
        arm, cond = key.split("|")
        if cond == "closed" or f"{arm}|closed" not in res["popqa"]: continue
        cl = {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(f"{closed.RUNS}/{arm.replace('/', '_')}__popqa.jsonl")}
        op = {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(f"{RUNS}/{arm.replace('/', '_')}__{cond}__popqa.jsonl")}
        ids = [i for i in op if i in cl]; ok = lambda a, i: popqa.hit_loose(nk(a), [nk(x) for x in prow[i]["answers"]])
        d = {i: int(ok(op[i], i)) - int(ok(cl[i], i)) for i in ids}   # per-question change: +1 gained, -1 lost
        lo_q = [d[i] for i in ids if quint[i] <= 2]; hi_q = [d[i] for i in ids if quint[i] >= 3]; rng = random.Random(0)
        boot = lambda xs: [sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(2000)]   # bootstrap means, 2000 resamples
        ci = lambda xs: (sorted(xs)[50], sorted(xs)[1949])
        e["paired"] = {"lift": sum(d.values()) / len(d), "lift_ci": ci(boot(list(d.values()))), "lift_q12": sum(lo_q) / len(lo_q), "lift_q345": sum(hi_q) / len(hi_q),
                       "lift_q12_minus_q345_ci": ci([a - b for a, b in zip(boot(lo_q), boot(hi_q))]), "n": len(ids), "closed_acc": sum(ok(cl[i], i) for i in ids) / len(ids), "open_acc": sum(ok(op[i], i) for i in ids) / len(ids),
                       "gained": sum(ok(op[i], i) and not ok(cl[i], i) for i in ids), "lost": sum(ok(cl[i], i) and not ok(op[i], i) for i in ids),
                       "lift_by_q": {f"Q{k}": (sum(ok(op[i], i) for i in ids if quint[i] == k) - sum(ok(cl[i], i) for i in ids if quint[i] == k)) / max(1, sum(quint[i] == k for i in ids)) for k in range(1, 6)}}
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "retrieve":
        ids, rows = bench_rows(a[0]); os.makedirs(OUT, exist_ok=True)
        popqa.retrieve(rows, ids, f"{ROOT}/data/index", retr_path(a[0]), [a[1]])
    elif c == "run": run(a[0], a[1], a[2], a[3] if len(a) > 3 else None)
    elif c == "grade": closed.RUNS = RUNS; closed.grade(a[0])
    elif c == "report": report(a[0])
