#!/bin/bash
# Usage: download.sh <outdir>   Downloads all 41 shards of wikimedia/wikipedia 20231101.en (11.6 GB), 3 at a time, resumable.
out="$1"; base="https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en"
dl() { n=$(printf "%05d" $1); f="$out/train-$n-of-00041.parquet"
  curl -sSL -C - --retry 5 -o "$f" "$base/train-$n-of-00041.parquet" && echo "$(date +%T) done shard $n $(du -h "$f"|cut -f1)"; }
export -f dl; export out base
seq 0 40 | xargs -P 3 -I{} bash -c 'dl {}'
echo "$(date +%T) ALL DONE"
