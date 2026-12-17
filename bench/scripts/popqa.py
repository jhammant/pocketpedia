"""PopQA closed-book vs open-book experiment, using installed Pocketpedia retrieval. Run with `python -I`.
  popqa.py sample   <popqa_tsv> <sample_json> [seed n_per_quintile exclude_json]   (defaults: the dev draw)
  popqa.py retrieve <popqa_tsv> <sample_json> <index_dir> <retrieval_json> [--retrieval v2 | --variants a,b,c]
  popqa.py run      <popqa_tsv> <sample_json> <retrieval_json> <model> <out_dir> [conditions]
  popqa.py report   <popqa_tsv> <sample_json> <retrieval_json> <out_dir> <report_json>
Retrieval variants (VARIANTS below) are stored side by side in <retrieval_json>; a run condition is a variant name
(or "closed"), optionally suffixed "+entity" for the reader-prompt variant. `--retrieval v2` retrieves with the frozen
config in retrieval_v2.json (stored under the variant name "v2")."""
import csv, json, random, re, sys, time, os
from pocketpedia.config import EMBED_MODEL as EMB_MODEL
from pocketpedia.retrieve import (
    K, STOP, BASIC_STOP, PASSAGE, VARIANTS, Embedder, Retriever,
    words, bm25_query, bm25, title_hit, disambig_ids, split_passages,
    stem, toks, bm25_rank, ranks, variant_params,
)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from runner import run_jobs

csv.field_size_limit(10**8)
N_PER_Q, SEED = 60, 20260101
API = "http://localhost:1234/v1"

def load(tsv):
    with open(tsv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["s_pop"] = int(r["s_pop"]); r["answers"] = json.loads(r["possible_answers"])
    return rows

def quintiles(rows):
    """quintile 1 = least popular ... 5 = most popular, equal-sized by rank of s_pop over the full dataset"""
    order = sorted(rows, key=lambda r: (r["s_pop"], r["id"]))
    return {r["id"]: i * 5 // len(order) + 1 for i, r in enumerate(order)}

def sample(rows, seed=SEED, n_per_q=N_PER_Q, exclude=()):
    """Stratified draw, n_per_q per popularity quintile, never returning an id in `exclude`."""
    q, rng, ids = quintiles(rows), random.Random(seed), []
    for k in range(1, 6):
        ids += rng.sample(sorted(r["id"] for r in rows if q[r["id"]] == k and r["id"] not in exclude), n_per_q)
    assert len(ids) == len(set(ids)) == 5 * n_per_q and not set(ids) & set(exclude)
    return ids

# ---------- retrieval ----------
# Ranking is shared with the installed package. The strict retrieve() API preserves
# benchmark failures instead of silently labelling a v1 fallback as v2.
def ctx_hit(psgs, answers): return hit_loose(" ".join(t + " " + x for t, x in psgs), answers)

def passages(db, ids):
    """Lead passages in ID order, also used by the HotpotQA harness."""
    return [db.execute("SELECT title, lead FROM docs WHERE id=?", (i,)).fetchone() for i in ids]

def retrieve(rows, ids, index_dir, out, names):
    R, by_id = Retriever(index_dir), {r["id"]: r for r in rows}
    res = json.load(open(out)) if os.path.exists(out) else {}
    for n, i in enumerate(ids):
        r = by_id[i]; e = res.setdefault(i, {"v": {}})
        if "title_hit" not in e:
            hit = title_hit(R.db, r["question"]); e["title_hit"] = hit is not None; e["hit_id"] = hit
        for name in names:
            if name in e["v"]: continue
            R.emb.spent = 0.0; t0 = time.time()
            psgs = R.retrieve(r["question"], variant_params(name), e["hit_id"])
            e["v"][name] = {"titles": [t for t, _ in psgs], "passages": psgs, "ans_in_ctx": ctx_hit(psgs, r["answers"]),
                            "t": time.time() - t0, "t_embed": R.emb.spent}
        if n % 25 == 0: print("retrieved", n, flush=True); json.dump(res, open(out, "w"))
    json.dump(res, open(out, "w"))

# ---------- LLM ----------
SYS = "Answer the question with only the answer: a few words, no explanation, no full sentence."
SYS_OPEN = SYS + " Use the passages if they help; if they do not contain the answer, answer from your own knowledge."

# Reader-prompt variant (not a retrieval change): ignore passages that are about a different entity.
SYS_ENTITY = SYS + (" The passages come from a search and may be about a different entity with a similar name. Use them only if they are"
                    " clearly about the entity the question asks about; otherwise ignore them and answer from your own knowledge.")

def messages(question, psgs, system=SYS_OPEN):
    if psgs is None: return [{"role": "system", "content": SYS}, {"role": "user", "content": question}]
    ctx = "\n\n".join(f"[{i+1}] {t}: {lead}" for i, (t, lead) in enumerate(psgs))
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {question}"}]

def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return re.sub(r"^.*</think>", "", text, flags=re.S).strip()  # unterminated/leading think blocks

def chat(model, msgs):
    import urllib.request
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 64,
            "reasoning_effort": "none"}  # LM Studio: only "none" truly disables qwen3.5 thinking
    req = urllib.request.Request(f"{API}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as resp: d = json.load(resp)
    m = d["choices"][0]["message"]
    return clean(m.get("content")), time.time() - t0, bool(m.get("reasoning_content")), d["choices"][0]["finish_reason"]

def run(rows, ids, ret_path, model, out_dir, conds):
    ret, by_id = json.load(open(ret_path)), {r["id"]: r for r in rows}
    chat(model, messages("What is the capital of France?", None))  # warm-up / JIT load, not timed or scored
    for cond in conds:
        variant, _, prompt = cond.partition("+")  # e.g. "boosted+entity"
        system = {"": SYS_OPEN, "entity": SYS_ENTITY}[prompt]
        path = f"{out_dir}/{model.replace('/', '_')}__{cond}.jsonl"
        done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
        def job(i):
            ans, lat, had_reasoning, fin = chat(model, messages(by_id[i]["question"], ctx[i], system))
            return {"id": i, "answer": ans, "latency": lat, "reasoning_field": had_reasoning, "finish": fin}
        todo = [i for i in ids if i not in done]
        ctx = {i: None if cond == "closed" else [tuple(p) for p in ret[i]["v"][variant]["passages"]] for i in todo}
        with open(path, "a") as f:
            n = 0
            def save(rec):
                nonlocal n
                f.write(json.dumps(rec) + "\n"); f.flush()
                if n % 25 == 0: print(model, cond, n, "/", len(todo), flush=True)
                n += 1
            run_jobs(todo, job, save)

# ---------- scoring / report ----------
def norm(s): return s.lower()
def hit_loose(ans, golds): return any(norm(g) in norm(ans) for g in golds if g.strip())
def hit_word(ans, golds):
    return any(re.search(r"(?<![\w])" + re.escape(norm(g)) + r"(?![\w])", norm(ans)) for g in golds if g.strip())

def base_title(t): return re.sub(r"\s*\([^)]*\)\s*$", "", t).lower()  # drop a trailing "(disambiguator)"

def report(rows, ids, ret_path, out_dir, out):
    by_id, q, ret = {r["id"]: r for r in rows}, quintiles(rows), json.load(open(ret_path))
    qs = lambda f, sub: {"overall": sum(f(i) for i in sub) / max(1, len(sub)),
                         **{f"Q{k}": sum(f(i) for i in sub if q[i] == k) / max(1, sum(q[i] == k for i in sub)) for k in range(1, 6)}}
    strict = lambda v: lambda i: by_id[i]["s_wiki_title"].lower() in [t.lower() for t in ret[i]["v"][v]["titles"]]
    lenient = lambda v: lambda i: base_title(by_id[i]["s_wiki_title"]) in [base_title(t) for t in ret[i]["v"][v]["titles"]]
    res = {"n": len(ids), "retrieval": {}, "acc": {}, "title_hit_rate": sum(ret[i]["title_hit"] for i in ids) / len(ids)}
    variants = sorted({v for i in ids for v in ret[i]["v"]})
    for v in variants:
        ts = sorted(ret[i]["v"][v]["t"] for i in ids)
        res["retrieval"][v] = {"strict": qs(strict(v), ids), "lenient": qs(lenient(v), ids),
                               "answer_in_passages": qs(lambda i: ret[i]["v"][v]["ans_in_ctx"], ids),
                               "mean_s": sum(ts) / len(ts), "p95_s": ts[int(.95 * len(ts))],
                               "mean_embed_s": sum(ret[i]["v"][v]["t_embed"] for i in ids) / len(ids)}
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".jsonl"): continue
        model, cond = fn[:-6].split("__")
        recs = {json.loads(l)["id"]: json.loads(l) for l in open(f"{out_dir}/{fn}")}
        e = {"n": len(recs), "latency": sum(r["latency"] for r in recs.values()) / len(recs),
             "empty": sum(not r["answer"] for r in recs.values()), "truncated": sum(r["finish"] == "length" for r in recs.values()),
             "reasoning_field": sum(r["reasoning_field"] for r in recs.values())}
        for name, fn_ in (("loose", hit_loose), ("word", hit_word)):
            ok = {i: fn_(r["answer"], by_id[i]["answers"]) for i, r in recs.items()}
            e[name] = qs(lambda i: ok[i], list(recs))
        if cond != "closed":
            v = cond.partition("+")[0]
            g = {True: [], False: []}  # accuracy split by whether the gold page was retrieved (reading vs retrieval failure)
            for i, r in recs.items(): g[strict(v)(i)].append(hit_loose(r["answer"], by_id[i]["answers"]))
            e["acc_given_gold_retrieved"] = [sum(g[True]) / max(1, len(g[True])), len(g[True])]
            e["acc_given_gold_missed"] = [sum(g[False]) / max(1, len(g[False])), len(g[False])]
            cl = {json.loads(l)["id"]: json.loads(l) for l in open(f"{out_dir}/{model}__closed.jsonl")}  # paired flips vs closed-book
            ok = lambda rec, i: hit_loose(rec["answer"], by_id[i]["answers"])
            e["gained"] = sum(ok(recs[i], i) and not ok(cl[i], i) for i in recs)
            e["lost"] = sum(ok(cl[i], i) and not ok(recs[i], i) for i in recs)
        p_ = e["loose"]["overall"]; e["ci95_halfwidth"] = 1.96 * (p_ * (1 - p_) / len(recs)) ** 0.5  # normal-approx 95% CI
        res["acc"][f"{model}|{cond}"] = e
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    flags = {}
    argv = sys.argv[1:]
    while "--retrieval" in argv or "--variants" in argv:
        for f in ("--retrieval", "--variants"):
            if f in argv: j = argv.index(f); flags[f] = argv[j + 1]; del argv[j:j + 2]
    cmd, a = argv[0], argv[1:]
    rows = load(a[0])
    if cmd == "sample":
        kw = {}
        if len(a) > 2: kw["seed"] = int(a[2])
        if len(a) > 3: kw["n_per_q"] = int(a[3])
        if len(a) > 4: kw["exclude"] = set(json.load(open(a[4])))
        ids = sample(rows, **kw)
        json.dump(ids, open(a[1], "w")); print("sampled", len(ids))
    else:
        ids = json.load(open(a[1]))
        if cmd == "retrieve":
            names = [flags["--retrieval"]] if "--retrieval" in flags else flags.get("--variants", "plain,boosted").split(",")
            retrieve(rows, ids, a[2], a[3], names)
        elif cmd == "run": run(rows, ids, a[2], a[3], a[4], (a[5] if len(a) > 5 else "closed,plain,boosted").split(","))
        elif cmd == "report": report(rows, ids, a[2], a[3], a[4])
