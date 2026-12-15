"""Guarded 950-204 diagnostics and paired experiments on the existing five requests."""

from array import array
from hashlib import file_digest
import json
import os
from pathlib import Path
import random
import resource
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns


DEPLOY = Path("/tmp/tok-rc5-sve2.Uci20nvR")
ROOT = Path(__file__).resolve().parent
BASELINE = DEPLOY / "encode-output-s8FX8NjH" / "overlay"
CASES = ("baseline", "cache", "gate8", "gate16", "gate24", "gate48", "gate96")


def worker(case, cores, block):
    sys.path.insert(0, str(DEPLOY / "inputs"))
    from bench_rc5 import load_inputs, ordered_stream
    from tokenizers import Tokenizer, tokenizers

    model, rows, expected = load_inputs(DEPLOY / "inputs")
    compile_start = perf_counter_ns()
    compiled = Tokenizer.from_file(str(model)).compile()
    compile_ns = perf_counter_ns() - compile_start
    if not Path(tokenizers.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
        raise RuntimeError("The extension did not load from the designated overlay")
    if not case.startswith("diagnostics"):
        compiled.encode(rows[0]["prompt"], add_special_tokens=False)
    measurements = []
    rounds = 1 if case.startswith("diagnostics") else 2
    for order in range(rounds):
        for row in ordered_stream(rows, 2 * block + order):
            cpu_start = process_time_ns()
            start = perf_counter_ns()
            encoding = compiled.encode(row["prompt"], add_special_tokens=False)
            duration = perf_counter_ns() - start
            cpu = process_time_ns() - cpu_start
            if array("I", encoding.ids).tobytes() != expected[row["id"]]:
                raise RuntimeError(f"Full ID mismatch in {case} for {row['id']}")
            measurements.append({"block": 2 * block + order, "request": row["id"], "wall_ns": duration, "cpu_ns": cpu})
            del encoding
    with open(tokenizers.__file__, "rb") as extension:
        digest = file_digest(extension, "sha256").hexdigest()
    print(json.dumps({
        "case": case, "cores": cores, "elf_sha256": digest, "measurements": measurements,
        "compile_ns": compile_ns, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }))


def run(guard, baseline, case, cores, block):
    wheel, gate = case, ""
    if case.startswith("gate"):
        wheel, gate = "gate", case.removeprefix("gate")
    if case.startswith("low"):
        wheel, gate = "gate-low", case.removeprefix("low")
    overlay = BASELINE if case == "baseline" else ROOT / "overlay" / wheel
    env = dict(
        os.environ, PYTHONPATH=str(overlay), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
        HF_PAR_BPE=str(int(cores > 1)), HF_FUSED_SIMD="1", HF_NFC_SIMD="1",
        HF_FUSED_TRACE="0", HF_NFC_TRACE="0", HF_PAR_BPE_TRACE="0",
        RC5_EXPERIMENT_E4_E9_GATE=gate,
    )
    stdout, stderr = guard.guarded(
        [sys.executable, str(Path(__file__)), "worker", case, str(cores), str(block)],
        guard.CPUS[:cores], env, baseline,
    )
    row = json.loads(stdout)
    if case.startswith("diagnostics"):
        if stderr.count("BPE_DIAG_END") != 5:
            raise RuntimeError("Expected diagnostics after all five requests")
        (ROOT / f"{case}.log").write_text(stderr)
    return row


def collect(mode, rounds, extra_cases):
    sys.path.insert(0, str(DEPLOY))
    import verify204 as guard

    baseline = guard.protected()
    busy = guard.ensure_window()
    print(f"Idle-window check: {busy}", flush=True)
    if mode.startswith("diagnostics"):
        row = run(guard, baseline, mode, 1, 0)
        (ROOT / f"{mode}-proof.json").write_text(json.dumps(row, indent=2))
        print("Five full ID checks passed", flush=True)
    else:
        cases = tuple(extra_cases) or CASES
        cores = 1 if mode.endswith("1c") else 8
        path = ROOT / f"{mode}.jsonl"
        completed = len(path.read_text().splitlines()) if path.exists() else 0
        with path.open("a") as out:
            for block in range(completed, rounds):
                ordered = list(cases)
                if mode == "block-tail-8c":
                    ordered = ordered if block % 2 == 0 else ordered[::-1]
                else:
                    random.Random(24563 + block).shuffle(ordered)
                results = [run(guard, baseline, case, cores, block) for case in ordered]
                print(json.dumps(results), file=out, flush=True)
                print(f"{mode} {block + 1}/{rounds}", flush=True)
    if guard.protected() != baseline:
        raise RuntimeError("Protected container state changed")


def summary(paths):
    for path in paths:
        if path.endswith(".log"):
            diagnostic_summary(Path(path))
            continue
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        modes = sorted({row["case"] for group in rows for row in group})
        stats = {}
        for mode in modes:
            values = [x for group in rows for row in group if row["case"] == mode for x in row["measurements"]]
            paired = []
            for group in rows:
                base = next(row for row in group if row["case"] == "baseline")["measurements"]
                candidate = next(row for row in group if row["case"] == mode)["measurements"]
                paired.extend(100 * (test["wall_ns"] / reference["wall_ns"] - 1)
                              for test, reference in zip(candidate, base, strict=True)
                              if (test["block"], test["request"]) == (reference["block"], reference["request"]))
            if len(paired) != len(values):
                raise ValueError("Output is not paired by request")
            stats[mode] = {
                "requests": len(values), "wall_p50_ms": round(median(v["wall_ns"] for v in values) / 1e6, 4),
                "wall_p95_ms": round(sorted(v["wall_ns"] for v in values)[(95 * len(values) + 99) // 100 - 1] / 1e6, 4),
                "cpu_p50_ms": round(median(v["cpu_ns"] for v in values) / 1e6, 4),
                "paired_change_pct": round(median(paired), 3),
                "paired_change_by_round_pct": [
                    round(median(paired[start:start + 10]), 3) for start in range(0, len(paired), 10)
                ],
            }
        print(json.dumps({"source": path, "rounds": len(rows), "comparisons": stats}, indent=2))


COUNTERS = (
    "spans", "bytes", "dense_hits", "dense_misses", "cold_hits", "cold_misses",
    "repeated_misses", "cache_256_hits", "cache_1024_hits", "cache_4096_hits", "queue_pops", "stale_pops", "rewrites",
)


def diagnostic_summary(path):
    lines = path.read_text().splitlines()
    ends = [i for i, line in enumerate(lines) if line == "BPE_DIAG_END"]
    if len(ends) != 5:
        raise ValueError("Expected five complete requests")
    last = lines[ends[-2] + 1:ends[-1]]
    unique_misses = int(next(line.split()[1] for line in last if line.startswith("BPE_DIAG_BEGIN ")))
    rows = []
    for line in last:
        if not line.startswith("BPE_DIAG_ROW "):
            continue
        _, kind, engine, upper, *values = line.split()
        rows.append(dict(lead=kind, engine=engine, span_bytes_at_most=int(upper),
                         **dict(zip(COUNTERS, map(int, values), strict=True))))
    totals = {key: sum(row[key] for row in rows) for key in COUNTERS}
    if totals["cold_misses"] - totals["repeated_misses"] != unique_misses or not totals["queue_pops"]:
        raise ValueError("Inconsistent diagnostic totals")
    filtered = next((int(line.split()[1]) for line in last if line.startswith("BPE_DIAG_FILTER_REJECTS ")), 0)
    print(json.dumps({"source": str(path), "requests": len(ends), "unique_cold_misses": unique_misses, "filter_rejects": filtered,
                      "totals": totals, "span_buckets": rows}, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "summary":
        summary(sys.argv[2:])
    else:
        collect(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1, sys.argv[3:])
