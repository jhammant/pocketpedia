"""Command line entry point. Optional dependencies are imported by build only."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

from . import __version__
from .config import EMBED_MODEL, data_dir, embed_url
from .retrieve import EmbeddingError, Retriever, request_embeddings


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def _options(parser):
    # Suppressed defaults let options work before or after the subcommand.
    parser.add_argument(
        "--data-dir", default=argparse.SUPPRESS, help="index home (or POCKETPEDIA_HOME)"
    )
    parser.add_argument(
        "--embed-url", default=argparse.SUPPRESS, help="embedding API base URL ending in /v1"
    )
    parser.add_argument(
        "--embed-model", default=argparse.SUPPRESS, help=f"embedding model (default: {EMBED_MODEL})"
    )


def parser():
    p = argparse.ArgumentParser(description="Offline English Wikipedia for LLMs")
    p.add_argument("--version", action="version", version=f"pocketpedia {__version__}")
    _options(p)
    sub = p.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="download the 41 resumable Wikipedia parquet shards")
    download.add_argument(
        "--dir", type=Path, help="parquet directory (default: DATA_DIR/wikipedia)"
    )
    build = sub.add_parser("build", help="build SQLite indexes from parquet")
    build.add_argument(
        "--parquet", type=Path, help="parquet directory (default: DATA_DIR/wikipedia)"
    )
    build.add_argument("--out", type=Path, help="output directory (default: DATA_DIR/index)")
    build.add_argument(
        "--allow-partial",
        action="store_true",
        help="allow a partial or custom parquet corpus",
    )
    search = sub.add_parser("search", help="retrieve Wikipedia passages")
    search.add_argument("query")
    search.add_argument("-k", type=_positive, default=5)
    search.add_argument("--retrieval", choices=("v1", "v2"), default="v2")
    search.add_argument("--json", action="store_true")
    read = sub.add_parser("read", help="read by title (exact case resolves ambiguous matches)")
    read.add_argument("title")
    read.add_argument(
        "--max-chars", type=_positive, help="limit text length (default: full article)"
    )
    mcp = sub.add_parser("mcp", help="serve MCP over stdio")
    doctor = sub.add_parser("doctor", help="check the index and embedding service")
    for cmd in (download, build, search, read, mcp, doctor):
        _options(cmd)
    return p


def doctor(home, url, model):
    healthy = True
    print(f"Data directory: {home}")
    for name in ("index.sqlite", "fulltext.sqlite"):
        path = home / "index" / name
        if path.is_file():
            print(f"{name}: {path.stat().st_size:,} bytes ({path.stat().st_size / 2**30:.2f} GiB)")
        else:
            print(f"{name}: MISSING (run pocketpedia download, then pocketpedia build)")
            healthy = False
    if healthy:
        try:
            with Retriever(home / "index") as retriever:
                count = retriever.db.execute("SELECT count(*) FROM docs").fetchone()[0]
                retriever.db.execute("SELECT id FROM titles LIMIT 1").fetchone()
                retriever.db.execute(
                    "SELECT rowid FROM fts WHERE fts MATCH 'Wikipedia' LIMIT 1"
                ).fetchone()
                retriever.full.execute("SELECT id FROM full LIMIT 1").fetchone()
                print(f"Articles: {count:,}")
        except sqlite3.Error as exc:
            print(f"Index check failed: {exc}")
            healthy = False
    if healthy:
        try:
            from .build import CORPUS
            from .download import SHARD_MANIFEST

            stats = json.loads((home / "index/build_stats.json").read_text(encoding="utf-8"))
            corpus = stats["corpus"]
            if corpus["kind"] == "custom":
                print("Corpus: custom")
            elif corpus["kind"] != CORPUS:
                raise ValueError("unrecognised corpus")
            elif corpus["partial"]:
                print(f"Corpus: partial ({len(corpus['shards'])} shards, explicitly allowed)")
            elif len(corpus["shards"]) != len(SHARD_MANIFEST) or set(corpus["shards"]) != set(
                SHARD_MANIFEST
            ):
                raise ValueError("recorded shard manifest is incomplete")
            elif corpus.get("verified_manifest") != SHARD_MANIFEST:
                raise ValueError("shard sizes and checksums are unverified or out of date")
            else:
                print(f"Corpus: complete ({len(SHARD_MANIFEST)} shards)")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            print(f"Corpus: UNKNOWN ({exc}; rebuild to record the shard manifest)")
            healthy = False
    try:
        request_embeddings(["search_query: Wikipedia"], url, model, timeout=3)
        print(f"Embeddings: available ({model})")
    except EmbeddingError:
        print("Embeddings: unavailable; v1 works offline, v2 will warn and fall back to v1")
    return 0 if healthy else 1


def main(argv=None):
    args = parser().parse_args(argv)
    home = data_dir(getattr(args, "data_dir", None))
    url = embed_url(getattr(args, "embed_url", None))
    model = getattr(args, "embed_model", EMBED_MODEL)
    try:
        if args.command == "download":
            from .download import download

            download(args.dir or home / "wikipedia")
        elif args.command == "build":
            from .build import build

            stats = build(
                args.parquet or home / "wikipedia",
                args.out or home / "index",
                allow_partial=args.allow_partial,
            )
            print(f"Built {stats['docs']:,} articles in {stats['build_seconds']:.1f}s")
        elif args.command == "doctor":
            return doctor(home, url, model)
        elif args.command == "mcp":
            from .mcp_server import serve

            serve(home / "index", embed_url=url, embed_model=model)
        else:
            with Retriever(home / "index", embed_url=url, embed_model=model) as retriever:
                if args.command == "search":
                    passages = retriever.search(args.query, args.k, args.retrieval)
                    if args.json:
                        print(
                            json.dumps(
                                [{"title": t, "text": x} for t, x in passages], ensure_ascii=False
                            )
                        )
                    else:
                        for i, (title, text) in enumerate(passages, 1):
                            print(f"[{i}] {title}\n{text}\n")
                else:
                    article = retriever.read(args.title, max_chars=args.max_chars)
                    print(f"{article['title']}\n\n{article['text']}")
    except (OSError, sqlite3.Error, ValueError, LookupError, RuntimeError) as exc:
        print(f"pocketpedia: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
