#!/usr/bin/env bash
# Run in an empty results directory containing the binaries and a data symlink.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
arch=$(uname -m)
: "${CPU:?one logical CPU}" "${GROUP:?four distinct physical cores}" "${NODE:?memory node}"
sha256sum {base,cand}-$arch{,-ids,-batch} >manifest
numactl --physcpubind="$CPU" --membind="$NODE" python3 "$here/../matrix.py" \
    ./base-$arch ./cand-$arch ./base-$arch-ids ./cand-$arch-ids data latency 10
for i in {0..9}; do
    order="base cand"
    if (( i % 2 )); then order="cand base"; fi
    for v in $order; do
        numactl --physcpubind="$GROUP" --membind="$NODE" ./$v-$arch-batch \
            data/models/qwen25/tokenizer.json latency/fixtures > "$v-$i.txt"
    done
done
for v in base cand; do
    numactl --physcpubind="$CPU" --membind="$NODE" ./$v-$arch measure encode \
        --model qwen25 --engine pipeline --compare-to hf-tokenizers \
        --corpus chinese --corpus english --corpus mixed --corpora latency/fixtures \
        --reps 5 --no-memory --out "$v-encode.json"
done
case "$arch" in
    x86_64) size=16384; samples=250 ;;
    aarch64) size=512; samples=1000 ;;
    *) exit 2 ;;
esac
numactl --physcpubind="$CPU" --membind="$NODE" python3 "$here/repeat.py" english "$size" "$samples" 40
python3 "$here/collect.py"
