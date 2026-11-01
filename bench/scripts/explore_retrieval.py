"""Dev-only retrieval sweep: strict/lenient gold-page recall@5 and answer-in-passages for a JSON dict of variant params.
Usage: python3 -I scripts/explore_retrieval.py '{"name": {"kind": "passage", "disambig": 15}, ...}' [n_ids]
Reads only the ids in popqa_sample_ids.json (the dev set); no LLM calls (embeddings only, cached in data/embcache.sqlite)."""
import importlib.util, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("popqa", f"{HERE}/popqa.py"); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
ids = json.load(open(f"{W}/popqa_sample_ids.json"))[:int(sys.argv[2]) if len(sys.argv) > 2 else 300]
keep = set(ids); by = {r["id"]: r for r in P.load(f"{W}/data/popqa/test.tsv") if r["id"] in keep}
R = P.Retriever(f"{W}/data/index")
hits = {i: P.title_hit(R.db, by[i]["question"]) for i in ids}
for name, params in json.loads(sys.argv[1]).items():
    s = l = a = 0; t0 = time.time()
    for i in ids:
        ps = R.retrieve(by[i]["question"], params, hits[i]); ts = [t for t, _ in ps]; g = by[i]["s_wiki_title"]
        s += g.lower() in [t.lower() for t in ts]; l += P.base_title(g) in [P.base_title(t) for t in ts]; a += P.ctx_hit(ps, by[i]["answers"])
    n = len(ids); print(f"{name:40s} strict {s/n:.3f} lenient {l/n:.3f} ans {a/n:.3f}  {(time.time()-t0)/n:.2f}s/q", flush=True)
