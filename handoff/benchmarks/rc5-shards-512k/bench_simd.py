"""Pair the two RC5 SIMD switches on the established 512K requests."""

import argparse
import json
import os
from pathlib import Path
import random
from statistics import median, quantiles
import subprocess
import sys


MODES = {
    "off": ("0", "0"),
    "pretoken": ("1", "0"),
    "nfc": ("0", "1"),
    "both": ("1", "1"),
}
CORE_COUNTS = (1, 4, 8)


def run(args, count, mode, block, proof):
    fused, nfc = MODES[mode]
    cpu_list = ",".join(map(str, args.cpus[:count]))
    trace = str(int(proof))
    env = dict(
        os.environ,
        PYTHONPATH=str(args.overlay),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_PAR_BPE=str(int(count > 1)),
        HF_PAR_BPE_TRACE=trace,
        HF_FUSED_AVX512=fused,
        HF_FUSED_TRACE=trace,
        HF_NFC_AVX512=nfc,
        HF_NFC_TRACE=trace,
    )
    result = subprocess.run(
        ["taskset", "-c", cpu_list, sys.executable, str(Path(__file__).with_name("bench_shards.py")),
         "worker", "--work", str(args.work), "--cpus", cpu_list, "--block", str(block)],
        env=env, text=True, capture_output=True, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"{count} CPU, {mode}, block {block}\n{result.stderr}")
    row = json.loads(result.stdout)
    if len(row["results"]) != 5 or any(r["tokens"] != 524288 for r in row["results"]):
        raise ValueError("expected five validated 512K requests")
    row.update(count=count, cpus=args.cpus[:count], mode=mode, block=block)
    if proof:
        routes = {}
        for line in result.stderr.splitlines():
            kind, _, rest = line.partition(" ")
            if kind == "REQUEST":
                current = routes.setdefault(rest, {"FUSED_QWEN": [], "NFC_AVX512": [], "PAR_BPE": []})
            elif kind in ("FUSED_QWEN", "NFC_AVX512", "PAR_BPE"):
                current[kind].append(rest)
        for sample in row["results"]:
            route = routes[sample["request"]]
            if bool(route["FUSED_QWEN"]) != (fused == "1") or bool(route["NFC_AVX512"]) != (nfc == "1"):
                raise ValueError(f"unexpected SIMD route: {route}")
            if fused == "1" and not any(int(entry.split()[1]) > 0 for entry in route["FUSED_QWEN"]):
                raise ValueError(f"no fused blocks: {route}")
            if nfc == "1" and not any(int(entry.split()[2]) > 0 for entry in route["NFC_AVX512"]):
                raise ValueError(f"no vector NFC prefix: {route}")
            if bool(route["PAR_BPE"]) != (count > 1):
                raise ValueError(f"unexpected BPE route: {route}")
        row["routes"] = routes
    return row


def summarize(rows, blocks):
    binary, = {row["elf_sha256"] for row in rows}
    output = {"blocks": blocks, "full_id_checks": 5 * len(rows), "elf_sha256": binary, "measurements": {}}
    for count in CORE_COUNTS:
        modes = {
            mode: [row["results"] for row in rows if row["count"] == count and row["mode"] == mode]
            for mode in MODES
        }
        if any(len(results) != blocks for results in modes.values()):
            raise ValueError("incomplete matrix")
        output["measurements"][count] = stats = {}
        for mode, results in modes.items():
            stats[mode] = {
                "p50_ms": {
                    phase: median(median(r[f"{phase}_ns"] for r in block) for block in results) / 1e6
                    for phase in ("encode", "ids", "total", "cpu")
                },
                "total_p95_ms": quantiles(
                    [r["total_ns"] for block in results for r in block], n=100, method="inclusive"
                )[94] / 1e6,
            }
            deltas = []
            for baseline, candidate in zip(modes["off"], results, strict=True):
                for old, new in zip(baseline, candidate, strict=True):
                    if old["request"] != new["request"]:
                        raise ValueError("paired request order differs")
                    deltas.append((old["total_ns"] - new["total_ns"]) / old["total_ns"] * 100)
            stats[mode]["paired_total_reduction_pct"] = median(deltas)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("proof", "matrix"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", type=lambda x: [int(cpu) for cpu in x.split(",")], required=True)
    parser.add_argument("--blocks", type=int, default=8)
    args = parser.parse_args()
    if len(args.cpus) != 8 or len(set(args.cpus)) != 8 or args.blocks < 1:
        parser.error("supply eight distinct CPUs and a positive number of blocks")
    if args.action == "proof":
        choices = [(1, mode) for mode in MODES] + [(4, "both"), (8, "both")]
        with args.out.open("x", encoding="utf-8") as out:
            json.dump([run(args, n, mode, 0, proof=True) for n, mode in choices], out, indent=2)
        print(f"Validated {len(choices) * 5} requests and confirmed the enabled routes")
        return

    rows = []
    rng = random.Random(56021)
    with args.out.open("x", encoding="utf-8", buffering=1) as out:
        for block in range(args.blocks):
            choices = [(n, mode) for n in CORE_COUNTS for mode in MODES]
            rng.shuffle(choices)
            for n, mode in choices:
                row = run(args, n, mode, block, proof=False)
                rows.append(row)
                out.write(json.dumps(row) + "\n")
            print(f"completed block {block + 1}/{args.blocks}", flush=True)
    with args.out.with_suffix(".summary.json").open("x", encoding="utf-8") as out:
        json.dump(summarize(rows, args.blocks), out, indent=2)


if __name__ == "__main__":
    main()
