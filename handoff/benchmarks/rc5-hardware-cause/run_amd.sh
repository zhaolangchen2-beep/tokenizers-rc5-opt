#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
work=/home/tokenizer-opt-512k.MeGiVuXZ
support=/tmp/tok-rc5-bpe-exp.1nIJs2A3
export PYTHONPATH=$support/incremental-overlays/combined-bpe
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_NFC_SIMD=1 HF_FUSED_SIMD=1
if [[ "${1:-}" == simd ]]; then
    for round in 1 2 3; do
        if (( round == 2 )); then flags=(1 0); else flags=(0 1); fi
        for workers in 8 1; do
            if (( workers == 8 )); then cpus=80-87; export HF_PAR_BPE=1; else cpus=80; export HF_PAR_BPE=0; fi
            for flag in "${flags[@]}"; do
                export HF_NFC_SIMD="$flag" HF_FUSED_SIMD="$flag"
                result="$root/amd-simd-$flag-$workers-$round.json"
                [[ -f "$result" ]] && continue
                chrt --idle 0 numactl --physcpubind="$cpus" --membind=3 \
                    "$work/venv/bin/python" measure_roi.py --work "$work" --support "$support" \
                    --repeats 6 --output "$result"
            done
        done
    done
    exit 0
fi
for round in 1 2 3 4; do
    case "$round" in
        1|4) order=(1 8 16);;
        2) order=(8 16 1);;
        3) order=(16 1 8);;
    esac
    for workers in "${order[@]}"; do
        result="$root/amd-$workers-$round.json"
        [[ -f "$result" ]] && continue
        case "$workers" in
            1) cpus=80; export HF_PAR_BPE=0;;
            8) cpus=80-87; export HF_PAR_BPE=1;;
            16) cpus=80-87,272-279; export HF_PAR_BPE=1;;
        esac
        chrt --idle 0 numactl --physcpubind="$cpus" --membind=3 \
            "$work/venv/bin/python" measure_roi.py --work "$work" --support "$support" \
            --repeats 6 --output "$result"
    done
done
