"""Measure checked Han-cut coverage and paired RC5 latency on pinned inputs."""
import argparse
from array import array
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from bench_rc5 import load_inputs


def worker(work, seed, timing):
    from tokenizers import Tokenizer, tokenizers

    overlay = Path(os.environ["PYTHONPATH"]).resolve()
    if not Path(tokenizers.__file__).resolve().is_relative_to(overlay):
        raise RuntimeError("Incorrect wheel loaded")
    model, rows, reference = load_inputs(work)
    compiled = Tokenizer.from_file(str(model)).compile()
    if timing:
        compiled.encode(rows[0]["prompt"], add_special_tokens=False)
        compiled.encode(rows[-1]["prompt"], add_special_tokens=False)
    random.Random(seed).shuffle(rows)
    results = []
    for row in rows:
        before_cpu = process_time_ns()
        before = perf_counter_ns()
        encoding = compiled.encode(row["prompt"], add_special_tokens=False)
        wall_ns = perf_counter_ns() - before
        cpu_ns = process_time_ns() - before_cpu
        if array("I", encoding.ids).tobytes() != reference[row["id"]]:
            raise ValueError(f"ID mismatch for {row['id']}")
        results.append({"request": row["id"], "wall_ns": wall_ns, "cpu_ns": cpu_ns})
    print(json.dumps({"affinity": sorted(os.sched_getaffinity(0)), "measurements": results}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("diag", "timing", "worker"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--overlays", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=539)
    parser.add_argument("--warm", action="store_true")
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args.work, args.seed, args.warm)
        return
    cases = ("han-control", "han-cut")
    with args.output.open("w", encoding="utf-8") as stream:
        for block in range(1 if args.mode == "diag" else args.blocks):
            ordered = cases if block % 2 == 0 else cases[::-1]
            results = {}
            for case in ordered:
                if args.mode == "diag" and case != "han-cut":
                    continue
                env = dict(os.environ, PYTHONPATH=str(args.overlays / case), PYTHONNOUSERSITE="1",
                           HF_FUSED_SIMD="1", HF_NFC_SIMD="1",
                           HF_PAR_BPE=str(int(len(os.sched_getaffinity(0)) > 1)))
                command = [sys.executable, __file__, "worker", "--work", str(args.work),
                           "--seed", str(args.seed + block)]
                if args.mode == "diag":
                    env["HF_HAN_CUT_DIAG"] = "1"
                else:
                    env.pop("HF_HAN_CUT_DIAG", None)
                    command.append("--warm")
                result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=45)
                if result.returncode:
                    raise RuntimeError(result.stderr)
                results[case] = json.loads(result.stdout)
                if args.mode == "diag":
                    reports = [json.loads(line.removeprefix("HAN_CUT ")) for line in result.stderr.splitlines()
                               if line.startswith("HAN_CUT ")]
                    if len(reports) != 5 or reports[-1][-1] == 0:
                        raise RuntimeError("Missing Han-cut counters or index")
                    results[case]["cumulative_counters"] = reports
            stream.write(json.dumps(results) + "\n")
            stream.flush()
            print(f"{args.mode} block {block + 1}", flush=True)


if __name__ == "__main__":
    main()
