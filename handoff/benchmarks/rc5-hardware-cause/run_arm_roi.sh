#!/usr/bin/env bash
set -euo pipefail
# Run inside the isolated directory containing measure_roi.py and guard_arm.py.
root=/tmp/tok-rc5-sve2.Uci20nvR
ulimit -c 0
export MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_FUSED_SIMD=1 HF_NFC_SIMD=1
variant=combined-bpe
case ${1:?expected base, simd-off, or best} in
    base) lanes_set=(1 8 16); prefix=arm ;;
    simd-off) lanes_set=(8); prefix=arm-simd-off; export HF_FUSED_SIMD=0 HF_NFC_SIMD=0 ;;
    best) lanes_set=(16); prefix=arm-best; variant=arm-crc-finer ;;
    *) exit 2 ;;
esac
export PYTHONPATH="$root/bpe-pair-queue-20261202/overlay/$variant"
for round in 1 2 3; do
    for lanes in "${lanes_set[@]}"; do
        stem="$prefix-$lanes-r$round"
        if test -s "$stem.json"; then continue; fi
        if test "$lanes" = 1; then export HF_PAR_BPE=0; else export HF_PAR_BPE=1; fi
        for attempt in {1..10}; do
            draft="$stem.$$.a$attempt.json"
            if taskset -c 274 /usr/bin/python3.11 guard_arm.py --deploy "$root" --lanes "$lanes" \
                --proof arm-proof.jsonl --label "$stem" -- /usr/bin/python3.11 measure_roi.py \
                --work "$root/inputs" --support "$root/inputs" --output "$draft" --repeats 6 \
                >"$stem.$$.log" 2>&1; then
                mv "$draft" "$stem.json"
                echo "$stem OK"
                break
            fi
            if ! grep -Eq "RuntimeError: (Foreign work|Candidate cores or memory are busy)" "$stem.$$.log"; then
                cat "$stem.$$.log"
                exit 1
            fi
            tail -1 "$stem.$$.log"
            sleep 3
        done
        test -s "$stem.json" || exit 3
    done
done
