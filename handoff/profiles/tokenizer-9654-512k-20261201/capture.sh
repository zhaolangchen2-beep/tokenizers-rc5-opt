#!/usr/bin/env bash
set -euo pipefail

work=$(realpath "$1")
out=$(realpath "$2")
blocks=$3
cpu=$4
scripts=$(cd "$(dirname "$0")" && pwd)
python="$work/venv/bin/python"
overlay="$work/four_classics/hf1_avx512_opt/timing"
export LC_ALL=C DEBUGINFOD_URLS=

for product in perf.data windows.jsonl capture.json perf-script.txt.gz; do
    test ! -e "$out/$product"
done
mkfifo "$out/perf.ctl" "$out/perf.ack"
trap 'rm -f -- "$out/perf.ctl" "$out/perf.ack"' EXIT
exec 7<>"$out/perf.ctl"
exec 8<>"$out/perf.ack"

{
    uname -mr
    perf version
    "$python" --version
    siblings=$(cat "/sys/devices/system/cpu/cpu$cpu/topology/thread_siblings_list")
    printf "%s\n" "$siblings"
    mpstat -P "$siblings" 1 2
} > "$out/environment.txt"

timeout 150 perf record -D -1 --control fd:7,8 --clockid mono \
    -e task-clock -c 1000000 --call-graph dwarf,8192 --no-buildid-cache \
    -o "$out/perf.data" -- \
    env -i PATH=/usr/bin:/bin HOME="$out" LC_ALL=C \
    PYTHONPATH="$overlay" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    HF_FUSED_AVX512=1 HF_NFC_AVX512=1 \
    taskset -c "$cpu" "$python" "$scripts/profile_tokenizer.py" \
    --work "$work" --out "$out" --blocks "$blocks" --cpu "$cpu" \
    > "$out/capture.log" 2> "$out/perf-record.log"

perf script -i "$out/perf.data" --ns --demangle \
    -F comm,pid,tid,time,event,period,ip,sym,dso,symoff \
    | gzip -n > "$out/perf-script.txt.gz"
perf report -i "$out/perf.data" --stdio --header-only > "$out/perf-header.txt"
perf buildid-list -i "$out/perf.data" > "$out/buildids.txt"
elf="$overlay/tokenizers/tokenizers.abi3.so"
cp -- "$elf" "$out/tokenizers.abi3.so"
nm -n --defined-only "$elf" > "$out/tokenizer-symbols.txt"
nm -nC --defined-only "$elf" > "$out/tokenizer-symbols-demangled.txt"
perf evlist -v -i "$out/perf.data" > "$out/perf-events.txt"
perf report -i "$out/perf.data" --stdio --stats > "$out/perf-statistics.txt"
cat "$out/capture.log" "$out/perf-record.log"
