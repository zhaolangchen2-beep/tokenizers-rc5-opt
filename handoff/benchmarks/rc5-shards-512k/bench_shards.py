"""Pair stock and BPE-sharded RC5 runs on the five pinned 512K prompts."""

import argparse
from array import array
import gc
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rc5-512k"))
from bench_rc5 import WARM, load_inputs, ordered_stream


def worker(work, cpus, block):
    if version("tokenizers") != "1.0.0rc5":
        raise RuntimeError("expected RC5")
    if os.sched_getaffinity(0) != set(cpus):
        raise RuntimeError(f"unexpected CPU affinity: {os.sched_getaffinity(0)}")
    from tokenizers import Tokenizer, tokenizers

    with Path(tokenizers.__file__).open("rb") as extension:
        elf_sha = file_digest(extension, "sha256").hexdigest()
    model, rows, expected = load_inputs(work)
    tokenizer = Tokenizer.from_file(str(model)).compile()
    for _ in range(8):
        tokenizer.encode(WARM, add_special_tokens=False).ids
    gc.collect()
    results = []
    for row in ordered_stream(rows, block):
        if os.environ.get("HF_PAR_BPE_TRACE") == "1":
            print(f"REQUEST {row['id']}", file=sys.stderr, flush=True)
        cpu_start = time.process_time_ns()
        start = time.perf_counter_ns()
        encoding = tokenizer.encode(row["prompt"], add_special_tokens=False)
        split = time.perf_counter_ns()
        ids = encoding.ids
        end = time.perf_counter_ns()
        cpu_ns = time.process_time_ns() - cpu_start
        if array("I", ids).tobytes() != expected[row["id"]]:
            raise ValueError(f"ID mismatch: {row['id']} on {cpus}")
        results.append({
            "request": row["id"], "tokens": len(ids), "encode_ns": split - start,
            "ids_ns": end - split, "total_ns": end - start, "cpu_ns": cpu_ns,
        })
        del ids, encoding
    print(json.dumps({"elf_sha256": elf_sha, "results": results}))


def run_case(args, mode, cpus, block, trace):
    overlay = args.stock if mode == "stock" else args.candidate
    env = dict(os.environ, PYTHONPATH=str(overlay), HF_PAR_BPE=str(int(mode == "shards-on")),
               HF_PAR_BPE_TRACE=str(int(trace)), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    isolated = ",".join(map(str, cpus))
    result = subprocess.run(
        ["taskset", "-c", isolated, sys.executable, __file__, "worker",
         "--work", str(args.work), "--cpus", isolated, "--block", str(block)],
        env=env, text=True, capture_output=True, timeout=25,
    )
    if result.returncode:
        raise RuntimeError(f"{mode} affinity={isolated}\n{result.stderr}")
    row = json.loads(result.stdout)
    if trace:
        trace_rows = {}
        for line in result.stderr.splitlines():
            if line.startswith("REQUEST "):
                request = line.split(maxsplit=1)[1]
                trace_rows[request] = []
            elif line.startswith("PAR_BPE "):
                trace_rows[request].append(list(map(int, line.split()[1:])))
        if any(
            not trace_rows.get(record["request"])
            or any(workers != len(cpus) or n < 2
                   for _, _, workers, n in trace_rows[record["request"]])
            for record in row["results"]
        ):
            raise RuntimeError(f"expected sharding for every request: {trace_rows}")
        row["shards"] = trace_rows
    return dict(row, mode=mode, cpus=cpus, block=block)


def run_matrix(args):
    counts = (1, 2, 4, 8)
    modes = ("stock", "shards-off", "shards-on")
    rng = random.Random(18126)
    data = []
    with args.out.open("x", encoding="utf-8", buffering=1) as raw:
        for block in range(args.blocks):
            setups = [(n, mode) for n in counts for mode in modes]
            rng.shuffle(setups)
            for n, mode in setups:
                row = run_case(args, mode, args.cpus[:n], block, trace=False)
                raw.write(json.dumps(row) + "\n")
                data.append(row)
            print(f"completed block {block + 1}/{args.blocks}", flush=True)
    digest_by_mode = {mode: {row["elf_sha256"] for row in data if row["mode"] == mode} for mode in modes}
    assert all(len(hashes) == 1 for hashes in digest_by_mode.values())
    assert digest_by_mode["shards-off"] == digest_by_mode["shards-on"] != digest_by_mode["stock"]
    summary = {}
    for n in counts:
        rows = {(row["block"], row["mode"]): row["results"] for row in data if len(row["cpus"]) == n}
        assert len(rows) == args.blocks * len(modes)
        by_mode = {}
        for mode in modes:
            blocks = [rows[block, mode] for block in range(args.blocks)]
            stats = {
                phase + "_p50_ms": statistics.median(
                    statistics.median(row[phase + "_ns"] for row in block) for block in blocks
                ) / 1e6
                for phase in ("encode", "ids", "total", "cpu")
            }
            stats["total_p95_ms"] = statistics.quantiles(
                [row["total_ns"] for block in blocks for row in block], n=100, method="inclusive"
            )[94] / 1e6
            by_mode[mode] = stats
        reductions = []
        for block in range(args.blocks):
            for off, on in zip(rows[block, "shards-off"], rows[block, "shards-on"], strict=True):
                if off["request"] != on["request"]:
                    raise ValueError("paired request order differs")
                reductions.append((off["total_ns"] - on["total_ns"]) / off["total_ns"])
        by_mode["paired_on_off_total_reduction_pct"] = 100 * statistics.median(reductions)
        summary[n] = by_mode
    results = {"blocks": args.blocks, "full_id_checks": sum(len(row["results"]) for row in data),
               "cpu_sets": {n: args.cpus[:n] for n in counts}, "measurements": summary}
    with args.out.with_suffix(".summary.json").open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2)
        output.write("\n")
    print(json.dumps(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("worker", "proof", "matrix"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cpus", type=lambda s: [int(x) for x in s.split(",")], required=True)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "worker":
        worker(args.work, args.cpus, args.block)
        return
    if len(set(args.cpus)) != 8 or len(args.cpus) != 8 or args.blocks < 1 or not (
        args.stock and args.candidate and args.out
    ):
        parser.error("provide eight distinct CPU IDs, a positive block count, both overlays and an output")
    if args.action == "matrix":
        run_matrix(args)
    else:
        rows = [run_case(args, "shards-on", args.cpus[:n], 0, trace=True) for n in (2, 4, 8)]
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(rows, output, indent=2)
            output.write("\n")
        print(json.dumps([{key: value for key, value in row.items() if key != "results"} for row in rows]))


if __name__ == "__main__":
    main()
