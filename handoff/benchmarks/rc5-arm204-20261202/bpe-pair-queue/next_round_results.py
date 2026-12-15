"""Summarize the guarded next-round timings and separate diagnostic build."""

import argparse
import json
from pathlib import Path
import random
from statistics import median


def quantile(values, pct):
    ordered = sorted(values)
    return ordered[(len(ordered) * pct + 99) // 100 - 1]


def diagnostics(log):
    lines = log.read_text(encoding="utf-8").splitlines()
    site_names = ("multi-init", "multi-step", "multi-write", "queue-init", "queue-left", "queue-right")
    site_columns = ("dense_hits", "dense_misses", "cold_hits", "cold_misses", "filter_rejects", "role_rejects", "overlap")
    trace = {
        "requests": lines.count("BPE_DIAG_END"),
        "sites": {
            site: dict(zip(site_columns, json.loads(next(line.split(" ", 2)[2] for line in reversed(lines)
                                                      if line.startswith(f"BPE_NEXT_SITE {site} "))), strict=True))
            for site in site_names
        },
    }
    for name, prefix in (("band_keys", "BPE_NEXT_BAND_KEYS"), ("band_calls", "BPE_NEXT_BANDS"), ("lazy", "BPE_NEXT_LAZY")):
        trace[name] = json.loads(next(line.split(" ", 1)[1] for line in reversed(lines) if line.startswith(prefix)))
    trace["band_upper_exclusive"] = [1024, 2048, 4096, 8192, 16384, 32768, 65536, None]
    trace["band_call_columns"] = ["cold_hits", "cold_misses", "filter_rejects"]
    trace["lazy"] = dict(zip(("cold_rewrites", "role_rejects", "superseded_before_bound",
                              "finite_bound_misses", "hits_above_bound"), trace["lazy"], strict=True))
    assert trace["requests"] == 5
    totals = {column: sum(site[column] for site in trace["sites"].values()) for column in site_columns}
    assert totals["filter_rejects"] == int(next(line.split()[1] for line in reversed(lines)
                                               if line.startswith("BPE_DIAG_FILTER_REJECTS ")))
    trace["totals"] = totals
    return trace


def timings(path, comparisons=None):
    blocks = [{row["case"]: row for row in json.loads(line)} for line in path.read_text().splitlines()]
    if not blocks:
        raise ValueError(f"No completed rounds in {path}")
    rng = random.Random(270929)
    samples = [rng.choices(range(len(blocks)), k=len(blocks)) for _ in range(4000)]
    output = {}
    for case in blocks[0]:
        default_control = "filter-block" if case.endswith("-filter") else "baseline"
        control = (comparisons or {}).get(case, default_control)
        reference = []
        candidate = []
        cpu = []
        peak_rss = []
        compile_time = []
        for block in blocks:
            ref = block[control]["measurements"]
            test = block[case]["measurements"]
            assert [(r["block"], r["request"]) for r in ref] == [(r["block"], r["request"]) for r in test]
            reference.append([r["wall_ns"] for r in ref])
            candidate.append([r["wall_ns"] for r in test])
            cpu.extend(r["cpu_ns"] for r in test)
            peak_rss.append(block[case]["peak_rss_kib"])
            compile_time.append(block[case]["compile_ns"])
        flattened = [time for block in candidate for time in block]
        ref_flat = [time for block in reference for time in block]
        paired = [100 * (test / ref - 1) for ref, test in zip(ref_flat, flattened, strict=True)]
        candidate_stats = {
            "control": control,
            "requests": len(flattened),
            "paired_ms_change_pct": round(median(paired), 3),
            "p50_ms": median(flattened) / 1e6,
            "p95_ms": quantile(flattened, 95) / 1e6,
            "control_p95_ms": quantile(ref_flat, 95) / 1e6,
            "cpu_p50_ms": median(cpu) / 1e6,
            "compile_p50_ms": median(compile_time) / 1e6,
            "peak_rss_p50_mib": median(peak_rss) / 1024,
        }
        if len(blocks) >= 4:
            bootstrap = [
                100 * (quantile([x for i in draw for x in candidate[i]], 95)
                       / quantile([x for i in draw for x in reference[i]], 95) - 1)
                for draw in samples
            ]
            ordered = sorted(bootstrap)
            candidate_stats["p95_change_pct_bootstrap95"] = [round(ordered[99], 3), round(ordered[3899], 3)]
        output[case] = candidate_stats
    return {"rounds": len(blocks), "cases": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("timings", "diagnostics"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--compare", action="append", default=[], metavar="CANDIDATE:CONTROL")
    args = parser.parse_args()
    comparisons = dict(item.split(":", 1) for item in args.compare)
    summary = timings(args.path, comparisons) if args.mode == "timings" else diagnostics(args.path)
    print(json.dumps(summary, indent=2))
