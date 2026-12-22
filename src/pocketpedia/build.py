"""Build the benchmark's SQLite schema from parquet shards or an article iterable."""

import itertools
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

from . import _zstd as zstd
from .download import SHARD_MANIFEST, ShardMismatch, verify_shard

LEAD_CHARS = 1500
CORPUS = "wikipedia-20231101.en"
SCHEMA = """
CREATE TABLE docs(id INTEGER PRIMARY KEY, title TEXT, lead TEXT);
CREATE TABLE titles(title TEXT, title_lc TEXT, id INTEGER,
    PRIMARY KEY(title_lc, id)) WITHOUT ROWID;
CREATE INDEX titles_exact ON titles(title);
CREATE VIRTUAL TABLE fts USING fts5(title, lead, content='',
    tokenize='porter unicode61 remove_diacritics 2');
"""


def lead(text):
    paras = [p for p in text.split("\n") if p.strip()][:2]
    return "\n".join(paras)[:LEAD_CHARS]


def _build(batches, out, corpus=None):
    out = Path(out)
    names = ("index.sqlite", "fulltext.sqlite", "build_stats.json")
    if any((out / name).exists() for name in names):
        raise FileExistsError(f"Index already exists at {out}; choose a new --out directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    start, count = time.monotonic(), 0
    # Publish only a completed build; an interrupted run cannot look like a usable index.
    with tempfile.TemporaryDirectory(prefix=".pocketpedia-build-", dir=out.parent) as temp:
        temp = Path(temp)
        idx = sqlite3.connect(temp / "index.sqlite")
        full = sqlite3.connect(temp / "fulltext.sqlite")
        try:
            for db in (idx, full):
                db.executescript(
                    "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-1000000;"
                )
            idx.executescript(SCHEMA)
            full.execute("CREATE TABLE full(id INTEGER PRIMARY KEY, z BLOB)")
            for label, rows in batches:
                leads = [(int(i), title, lead(text)) for i, title, text in rows]
                idx.executemany("INSERT OR IGNORE INTO docs VALUES(?,?,?)", leads)
                idx.executemany(
                    "INSERT OR IGNORE INTO titles VALUES(?,?,?)",
                    [(title, title.lower(), i) for i, title, _ in leads],
                )
                idx.executemany("INSERT INTO fts(rowid,title,lead) VALUES(?,?,?)", leads)
                full.executemany(
                    "INSERT OR IGNORE INTO full VALUES(?,?)",
                    [(int(i), zstd.compress(text.encode())) for i, _, text in rows],
                )
                count += len(rows)
                idx.commit()
                full.commit()
                print(
                    f"{label}: articles={count} elapsed={time.monotonic() - start:.0f}s",
                    file=sys.stderr,
                )
        finally:
            idx.close()
            full.close()
        stats = {
            "docs": count,
            "build_seconds": time.monotonic() - start,
            "corpus": corpus or {"kind": "custom", "partial": True, "shards": []},
        }
        (temp / "build_stats.json").write_text(json.dumps(stats) + "\n", encoding="utf-8")
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            (temp / name).rename(out / name)
    return stats


def build_articles(articles, out):
    """Build from (id, title, text) tuples, also used by the offline test fixture."""

    def batches():
        rows = iter(articles)
        while batch := list(itertools.islice(rows, 20000)):
            yield "articles", batch

    return _build(batches(), out)


def build(parquet, out, max_shards=None, allow_partial=False):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            'Parquet builds require pyarrow: pip install "pocketpedia[build]"'
        ) from exc
    available = sorted(Path(parquet).glob("*.parquet"))
    if not available:
        raise FileNotFoundError(
            f"No parquet shards found in {parquet}; run pocketpedia download first"
        )
    partial = allow_partial or max_shards is not None
    expected = set(SHARD_MANIFEST)
    names = {shard.name for shard in available}
    if not partial and names != expected:
        details = []
        if missing := sorted(expected - names):
            details.append(f"missing {len(missing)} shards: {', '.join(missing[:3])}")
        if extra := sorted(names - expected):
            details.append(f"unexpected files: {', '.join(extra[:3])}")
        raise ValueError(
            f"Incomplete/custom Wikipedia corpus ({'; '.join(details)}); "
            "use --allow-partial for a partial or custom corpus"
        )
    shards = available[:max_shards]
    corpus = {"kind": CORPUS, "partial": partial, "shards": [shard.name for shard in shards]}

    def batches():
        if not partial:
            # Check everything first: a damaged last shard should not waste the whole build.
            print(f"Verifying {len(shards)} shards", file=sys.stderr, flush=True)
            for shard in shards:
                try:
                    verify_shard(shard, shard.name)
                except ShardMismatch as exc:
                    raise ShardMismatch(f"{exc}; run pocketpedia download to replace it") from exc
            corpus["verified_manifest"] = SHARD_MANIFEST
        for shard in shards:
            with pq.ParquetFile(shard) as pf:
                for batch in pf.iter_batches(batch_size=20000, columns=["id", "title", "text"]):
                    yield shard.name, list(zip(*(column.to_pylist() for column in batch.columns)))

    return _build(batches(), out, corpus)
