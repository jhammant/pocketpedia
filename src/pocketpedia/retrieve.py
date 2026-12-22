"""Benchmark retrieval, with offline article access and an optional embedding client.

The ranking and tokenisation below are extracted from the PopQA benchmark.
``retrieve`` remains strict for benchmark runs; ``search`` adds v2 fallback.
"""

import array
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from http.client import HTTPException
from importlib.resources import files
from pathlib import Path

from . import _zstd as zstd
from .config import EMBED_MODEL, EMBED_URL, embed_url

K = 5
STOP = set(
    """a an the of in on at to for by with from and or is are was were be been what who whom whose which where when
how did does do has have had that this these those it its as his her their s name named born located occupation country
genre sport religion capital author director producer composer screenwriter performer place birth father mother color
colour language original official city town people person known part type title""".split()
)


def words(text):
    return re.findall(r"[A-Za-z0-9À-ɏ]+", text)


def bm25_query(question):
    toks = [w for w in words(question) if w.lower() not in STOP]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


def bm25(db, question, k):
    q = bm25_query(question)
    if not q:
        return []
    return [
        r[0]
        for r in db.execute(
            "SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, 5.0, 1.0) LIMIT ?", (q, k)
        )
    ]


def _legacy_title_ids(db, title):
    # Legacy titles retain just one article per lowercase key.
    lowered = title.lower()
    row = db.execute(
        "SELECT d.id, d.title FROM titles t JOIN docs d ON d.id=t.id WHERE t.title_lc=?",
        (lowered,),
    ).fetchone()
    if row is None:
        return []
    if row[1] == title:
        return [row[0]]

    # FTS still indexes every title. Quote the entire phrase and check the
    # original spelling because FTS also matches stems and unaccented forms.
    phrase = 'title : ^"' + title.replace('"', '""') + '"'
    matches = [row[0]]
    for doc_id, candidate in db.execute(
        "SELECT d.id, d.title FROM fts JOIN docs d ON d.id=fts.rowid WHERE fts MATCH ?",
        (phrase,),
    ):
        if candidate == title:
            return [doc_id]
        if doc_id != row[0] and candidate.lower() == lowered:
            matches.append(doc_id)  # An exact match can still occur later.
    return matches


def title_ids(db, title):
    """The article with exactly this title, otherwise every article differing only by case."""
    try:
        row = db.execute("SELECT id FROM titles WHERE title=?", (title,)).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc):
            raise
        return _legacy_title_ids(db, title)
    if row:
        return [row[0]]
    return [
        r[0]
        for r in db.execute("SELECT id FROM titles WHERE title_lc=? ORDER BY id", (title.lower(),))
    ]


def title_hit(db, question):
    """Longest question span that is an article title, preferring exact case.

    A span matching several titles by case alone still boosts the first of them. Skipping it
    would drop the boost, or give it to a shorter, unrelated span, for lowercase questions.
    """
    w = [x.strip('.,?!:;"()') for x in re.sub(r"['\u2019]s\b", "", question).split()]
    w = [x for x in w if x]
    for n in range(min(8, len(w)), 0, -1):
        for i in range(len(w) - n + 1):
            span = w[i : i + n]
            if all(x.lower() in STOP for x in span):
                continue
            if hits := title_ids(db, " ".join(span)):
                return hits[0]
    return None


# Variants. "lead" = spike retrieval (lead of each article). "passage" = article-then-passage: candidate articles
# (exact-title span, "Span (...)" disambiguation pages, BM25 over leads), then ~120-200-word passages of their FULL text
# ranked by BM25 against the question ("bm25"), by nomic embedding ("embed") or reciprocal-rank fusion of both ("rrf").
PASSAGE = dict(
    kind="passage",
    boost=True,
    n_cand=30,
    disambig=0,
    words=[120, 200],
    stop="full",
    rank="bm25",
    pool=30,
    rrf_k=60,
    max_words=8000,
    prior=0.0,
    per_article=K,
    art_rank="bm25",
    n_art=0,
)
VARIANTS = {
    "plain": dict(kind="lead", boost=False),
    "boosted": dict(kind="lead", boost=True),
    "ap": dict(kind="passage", disambig=15, stop="basic"),  # (a) BM25 passages of full text
    "ae": dict(
        kind="passage", disambig=30, stop="basic", art_rank="embed", n_art=5
    ),  # + embedding article re-rank
    "aep": dict(
        kind="passage", disambig=30, stop="basic", art_rank="embed", n_art=5, rank="embed", pool=30
    ),
}  # + embedding passage re-rank


def disambig_ids(db, full, span_lc, limit):
    """Articles titled 'span (...)' (the specific page PopQA names, e.g. 'Pixels (2015 film)', for a bare question span),
    the `limit` longest first: article length is a cheap notability prior."""
    rows = db.execute(
        "SELECT id FROM titles WHERE title_lc >= ? AND title_lc < ? LIMIT 300",
        (span_lc + " (", span_lc + " )"),
    ).fetchall()
    sizes = [
        (full.execute("SELECT length(z) FROM full WHERE id=?", (r[0],)).fetchone() or (0,))[0]
        for r in rows
    ]
    return [r[0] for _, r in sorted(zip(sizes, rows), key=lambda x: -x[0])][:limit]


def split_passages(text, lo, hi, max_words):
    """Pack paragraphs into passages of lo..hi words; a paragraph longer than hi is cut into windows of (lo+hi)/2 words."""
    out, cur, n, seen, win = [], [], 0, 0, (lo + hi) // 2

    def flush():
        nonlocal cur, n
        if cur:
            out.append("\n".join(cur))
        cur, n = [], 0

    for para in text.split("\n"):
        w = para.split()
        if not w:
            continue
        remaining = max_words - seen
        if remaining <= 0:
            break
        truncated = len(w) > remaining
        if truncated:
            w = w[:remaining]
            para = " ".join(w)
        seen += len(w)
        if len(w) > hi:
            flush()
            out += [" ".join(w[j : j + win]) for j in range(0, len(w), win)]
        else:
            if n + len(w) > hi:
                flush()
            cur.append(para)
            n += len(w)
            if n >= lo:
                flush()
        if truncated:
            break
    flush()
    return out


BASIC_STOP = set(
    "a an the of in on at to for by with from and or is are was were be been what who whom whose which where when how did does do has have had that this these those it its as his her their s".split()
)


def stem(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def toks(text, stop):
    return [stem(w) for w in map(str.lower, words(text)) if w.lower() not in stop]


def bm25_rank(query_toks, docs_toks, k1=1.2, b=0.75):
    """Okapi BM25 of each tokenised doc against the query; IDF is computed over the candidate pool itself."""
    N, avg = len(docs_toks), sum(map(len, docs_toks)) / max(1, len(docs_toks))
    df = {t: sum(t in set(d) for d in docs_toks) for t in set(query_toks)}
    out = []
    for d in docs_toks:
        tf, s = {}, 0.0
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        for t in set(query_toks):
            if t in tf:
                s += (
                    math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                    * tf[t]
                    * (k1 + 1)
                    / (tf[t] + k1 * (1 - b + b * len(d) / avg))
                )
        out.append(s)
    return out


def ranks(scores):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    r = [0] * len(scores)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


class EmbeddingError(RuntimeError):
    """The embedding service is unavailable or returned unusable vectors."""


def request_embeddings(texts, url, model, timeout=30):
    body = {"model": model, "input": texts}
    req = urllib.request.Request(
        f"{url}/embeddings", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)["data"]
        data = sorted(data, key=lambda d: d["index"])
        if [d["index"] for d in data] != list(range(len(texts))):
            raise ValueError("expected one indexed embedding per input")
        vectors = [d["embedding"] for d in data]
        for vector in vectors:
            if not vector or not all(
                isinstance(x, (int, float)) and math.isfinite(x) for x in vector
            ):
                raise ValueError("expected finite, nonempty embedding vectors")
        if len({len(v) for v in vectors}) > 1:
            raise ValueError("inconsistent embedding dimensions")
        return vectors
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        raise EmbeddingError(f"embeddings unavailable ({type(exc).__name__})") from exc


class AmbiguousTitle(LookupError):
    """Several articles differ from the requested title only by case."""


class Embedder:
    """OpenAI-compatible embeddings, normalised and cached as float32 in SQLite."""

    def __init__(self, path, url=None, model=EMBED_MODEL, timeout=30):
        self.url, self.model, self.timeout = embed_url(url), model, timeout
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS e(h TEXT PRIMARY KEY, v BLOB)")
        self.spent = 0.0
        # Reuse the benchmark's cache for its original endpoint/model. Other models
        # and endpoints need distinct keys, even when the input text is identical.
        self.namespace = (
            ""
            if (self.url, model) == (EMBED_URL, EMBED_MODEL)
            else (self.url + "\0" + model + "\0")
        )

    def embed(self, texts, prefix):
        if not texts:
            return []
        t0 = time.time()
        keys = [hashlib.sha1((self.namespace + prefix + t).encode()).hexdigest() for t in texts]
        have = {
            h: v
            for h, v in self.db.execute(
                f"SELECT h,v FROM e WHERE h IN ({','.join('?' * len(keys))})", keys
            )
        }
        need = [(h, t) for h, t in dict(zip(keys, texts)).items() if h not in have]
        for j in range(0, len(need), 32):
            chunk = need[j : j + 32]
            vectors = request_embeddings(
                [prefix + t[:6000] for _, t in chunk], self.url, self.model, self.timeout
            )
            for (h, _), v in zip(chunk, vectors):
                nrm = math.sqrt(sum(x * x for x in v)) or 1.0
                have[h] = array.array("f", [x / nrm for x in v]).tobytes()
                self.db.execute("INSERT OR REPLACE INTO e VALUES(?,?)", (h, have[h]))
        self.db.commit()
        self.spent += time.time() - t0
        out = []
        for h in keys:
            a = array.array("f")
            a.frombytes(have[h])
            out.append(a)
        return out

    def close(self):
        self.db.close()


def variant_params(name):
    if name == "v2":
        return json.loads(files("pocketpedia").joinpath("retrieval_v2.json").read_text())["params"]
    return VARIANTS["boosted" if name == "v1" else name].copy()


def positive_int(value, name, maximum=None):
    if type(value) is not int or value < 1 or (maximum is not None and value > maximum):
        suffix = f" between 1 and {maximum}" if maximum else " greater than zero"
        raise ValueError(f"{name} must be an integer{suffix}")
    return value


def nonempty_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


class Retriever:
    def __init__(
        self, index_dir, emb_path=None, *, embedder=None, embed_url=None, embed_model=EMBED_MODEL
    ):
        index_dir = Path(index_dir).resolve()
        for name in ("index.sqlite", "fulltext.sqlite"):
            if not (index_dir / name).is_file():
                raise FileNotFoundError(f"Missing {index_dir / name}; run pocketpedia build first")
        self.db = sqlite3.connect((index_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
        try:
            self.full = sqlite3.connect(
                (index_dir / "fulltext.sqlite").as_uri() + "?mode=ro", uri=True
            )
        except sqlite3.Error:
            self.db.close()
            raise
        self._emb = embedder
        self._owns_emb = embedder is None
        self._emb_path = emb_path if emb_path is not None else index_dir.parent / "embcache.sqlite"
        self._embed_url, self._embed_model = embed_url, embed_model
        self._fallback = False
        self._retrieval = "v2"

    @property
    def retrieval(self):
        return self._retrieval

    @property
    def emb(self):
        # v1/read/lookup never create or change the embedding cache.
        if self._emb is None:
            self._emb = Embedder(self._emb_path, self._embed_url, self._embed_model)
        return self._emb

    def close(self):
        self.db.close()
        self.full.close()
        if self._owns_emb and self._emb is not None:
            self._emb.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def title(self, d):
        return self.db.execute("SELECT title FROM docs WHERE id=?", (d,)).fetchone()[0]

    def lead(self, d):
        return self.db.execute("SELECT title, lead FROM docs WHERE id=?", (d,)).fetchone()

    def _title_id(self, title):
        nonempty_text(title, "title")
        ids = title_ids(self.db, title)
        if len(ids) > 1:
            names = ", ".join(sorted(self.title(i) for i in ids))
            raise AmbiguousTitle(f"Several articles match {title!r}. Use one of: {names}")
        return ids[0] if ids else None

    def lookup(self, title):
        doc_id = self._title_id(title)
        if doc_id is None:
            return None
        canonical, lead = self.lead(doc_id)
        return {"title": canonical, "lead": lead}

    def read(self, title, max_chars=20000, offset=0):
        if max_chars is not None:
            positive_int(max_chars, "max_chars")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer")
        doc_id = self._title_id(title)
        if doc_id is None:
            raise LookupError(f"Article not found: {title}")
        row = self.full.execute("SELECT z FROM full WHERE id=?", (doc_id,)).fetchone()
        if row is None:
            raise LookupError(f"Full text not found: {title}")
        text = zstd.decompress(row[0]).decode()
        end = len(text) if max_chars is None else min(offset + max_chars, len(text))
        return {
            "title": self.title(doc_id),
            "text": text[offset:end],
            "offset": offset,
            "total_chars": len(text),
            "next_offset": end if end < len(text) else None,
        }

    def search(self, question, k=K, retrieval="v2"):
        nonempty_text(question, "query")
        positive_int(k, "k", 100)
        if retrieval not in ("v1", "v2"):
            raise ValueError("retrieval must be v1 or v2")
        hit = title_hit(self.db, question)
        if retrieval == "v2" and not self._fallback:
            try:
                passages = self.retrieve(question, variant_params("v2"), hit, k)
            except (EmbeddingError, OSError, HTTPException) as exc:
                print(
                    f"Warning: v2 embeddings unavailable ({type(exc).__name__}); "
                    "falling back to v1 for this session.",
                    file=sys.stderr,
                )
                self._fallback = True
            else:
                self._retrieval = "v2"
                return passages
        passages = self.retrieve(question, variant_params("v1"), hit, k)
        self._retrieval = "v1"
        return passages

    def retrieve(self, question, P, hit, k=K):
        P = {**PASSAGE, **P} if P["kind"] == "passage" else P
        if P["kind"] == "lead":
            docs = [hit] if hit and P["boost"] else []
            docs = (docs + [d for d in bm25(self.db, question, k) if d != hit])[:k]
            return [self.lead(d) for d in docs]
        cand = [hit] if hit and P["boost"] else []
        if hit and P["disambig"]:
            cand += [
                d
                for d in disambig_ids(
                    self.db, self.full, self.title(hit).lower().split(" (")[0], P["disambig"]
                )
                if d not in cand
            ]
        cand += [d for d in bm25(self.db, question, P["n_cand"]) if d not in cand]
        stop = STOP if P["stop"] == "full" else BASIC_STOP
        if (
            P["art_rank"] != "bm25"
        ):  # re-rank candidate articles by the embedding of their lead, keep the best n_art
            leads = [self.lead(d) for d in cand]
            q = self.emb.embed([question], "search_query: ")[0]
            dv = self.emb.embed(
                [t + ": " + " ".join(x.split()[:200]) for t, x in leads], "search_document: "
            )
            cos = [sum(a * b for a, b in zip(q, v)) for v in dv]
            if P["art_rank"] == "rrf":
                cos = [
                    1 / (P["rrf_k"] + j) + 1 / (P["rrf_k"] + r)
                    for j, r in zip(range(len(cos)), ranks(cos))
                ]
            keep = sorted(range(len(cand)), key=lambda j: -cos[j])[: P["n_art"] or len(cand)]
            cand = [cand[j] for j in keep]
        pas, meta = [], []  # (title, text), (doc id, article byte size)
        for d in cand:
            z = self.full.execute("SELECT z FROM full WHERE id=?", (d,)).fetchone()
            if not z:
                continue
            title = self.title(d)
            for x in split_passages(zstd.decompress(z[0]).decode(), *P["words"], P["max_words"]):
                pas.append((title, x))
                meta.append((d, len(z[0])))
        qt = toks(question, stop)
        s = bm25_rank(qt, [toks(t + " " + x, stop) for t, x in pas])
        if P["prior"]:
            s = [v * (1 + P["prior"] * math.log10(m[1])) for v, m in zip(s, meta)]
        order = sorted(range(len(pas)), key=lambda i: -s[i])
        if P["rank"] != "bm25":
            order = order[: P["pool"]]
            q = self.emb.embed([question], "search_query: ")[0]
            dv = self.emb.embed(
                [t + ": " + x for t, x in (pas[i] for i in order)], "search_document: "
            )
            cos = [sum(a * b for a, b in zip(q, v)) for v in dv]
            if P["rank"] == "embed":
                new = sorted(range(len(order)), key=lambda j: -cos[j])
            else:
                rb, re_ = range(len(order)), ranks(cos)
                new = sorted(rb, key=lambda j: -(1 / (P["rrf_k"] + j) + 1 / (P["rrf_k"] + re_[j])))
            order = [order[j] for j in new]
        picked, per = [], {}  # at most per_article passages from one article
        for i in order:
            if per.get(meta[i][0], 0) < P["per_article"]:
                picked.append(i)
                per[meta[i][0]] = per.get(meta[i][0], 0) + 1
            if len(picked) == k:
                break
        return [pas[i] for i in picked]
