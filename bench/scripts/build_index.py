"""Compatibility entry point for the benchmark index builder.
Usage: build_index.py <parquet_dir> <out_dir> [max_shards]
Install the repository with its build extra first.
"""
import sys
from pocketpedia.build import build

if __name__ == "__main__":
    stats = build(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    print("BUILD DONE", stats["docs"], stats["build_seconds"], flush=True)
