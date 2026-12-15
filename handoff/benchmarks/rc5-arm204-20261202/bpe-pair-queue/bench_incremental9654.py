"""Paired native-encode benchmark and untimed diagnostics on 9654."""
import argparse
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from bench_rc5 import load_inputs


def short_rows(block):
    rng = random.Random(164329 + block)
    return [{"id": f"ascii-{length}-{i}", "prompt": " ".join(
        "".join(rng.choices("aeiostnrcldpmg", k=length)) for _ in range(24))}
        for length in (7, 11, 17, 23) for i in range(32)]


def worker(args):
    from tokenizers import Tokenizer, tokenizers

    if not Path(tokenizers.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
        raise ValueError("Unexpected wheel imported")
    model, rows, expected = load_inputs(args.work)
    if args.workload == "short":
        rows, expected = short_rows(args.block), {}
    elif args.workload in ("calibration", "holdout"):
        rows = sorted(rows, key=lambda row: row["id"])
        rows = rows[:2] if args.workload == "calibration" else rows[2:]
    random.Random(60071 + args.block).shuffle(rows)
    start = perf_counter_ns()
    compiled = Tokenizer.from_file(str(model)).compile()
    compiled_ns = perf_counter_ns() - start
    if not args.diag:
        for row in rows[:2]:
            compiled.encode(row["prompt"], add_special_tokens=False)
    values = []
    digest = sha256()
    for row in rows:
        cpu = process_time_ns()
        now = perf_counter_ns()
        encoding = compiled.encode(row["prompt"], add_special_tokens=False)
        wall_ns = perf_counter_ns() - now
        cpu_ns = process_time_ns() - cpu
        ids = array("I", encoding.ids).tobytes()
        if row["id"] in expected and ids != expected[row["id"]]:
            raise ValueError(f"ID mismatch: {row['id']}")
        digest.update(len(ids).to_bytes(8, "little"))
        digest.update(ids)
        values.append({"request": row["id"], "block": args.block, "wall_ns": wall_ns, "cpu_ns": cpu_ns})
    print(json.dumps({"case": args.cases[0], "measurements": values, "digest": digest.hexdigest(),
                      "compile_ns": compiled_ns, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      "affinity": sorted(os.sched_getaffinity(0))}))


def collect(args):
    diag = args.mode == "diag"
    with args.output.open("w", encoding="utf-8") as out:
        for block in range(1 if diag else args.blocks):
            ordered = list(args.cases)
            random.Random(41591 + block).shuffle(ordered)
            arm = []
            for case in ordered:
                env = dict(os.environ, PYTHONPATH=str(args.overlays / case), PYTHONNOUSERSITE="1",
                           PYTHONDONTWRITEBYTECODE="1", HF_FUSED_SIMD="1", HF_NFC_SIMD="1",
                           HF_PAR_BPE=str(int(len(os.sched_getaffinity(0)) > 1)))
                command = [sys.executable, __file__, "worker", "--work", str(args.work), "--workload",
                           args.workload, "--block", str(block), "--cases", case]
                if diag:
                    command.append("--diag")
                run = subprocess.run(command, capture_output=True, text=True, env=env, timeout=30)
                if run.returncode:
                    raise RuntimeError(run.stderr)
                row = json.loads(run.stdout)
                if diag:
                    for kind in ("KINDS", "HEAP"):
                        prefix = f"BPE_INCREMENTAL_{kind} "
                        records = [json.loads(line.removeprefix(prefix)) for line in run.stderr.splitlines()
                                   if line.startswith(prefix)]
                        if len(records) != len(row["measurements"]):
                            raise ValueError(f"Incomplete diagnostic counters: {kind}")
                        row[kind] = records
                arm.append(row)
            if len({item["digest"] for item in arm}) != 1:
                raise ValueError("Candidate IDs differ")
            print(json.dumps(arm), file=out, flush=True)
            print(f"{args.mode} {args.workload} {block + 1}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("worker", "timing", "diag"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--overlays", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workload", choices=("long", "short", "calibration", "holdout"), default="long")
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--diag", action="store_true")
    args = parser.parse_args()
    (worker if args.mode == "worker" else collect)(args)
