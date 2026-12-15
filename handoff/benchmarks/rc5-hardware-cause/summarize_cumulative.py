"""Produce a P50/P95 table and paired step deltas from the matched rounds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median, quantiles


def intervals(groups):
    rng = random.Random(4701)
    draws = sorted(median(value for group in rng.choices(groups, k=len(groups)) for value in group)
                   for _ in range(3000))
    return [draws[74], draws[2924]]


def summarize(path):
    rounds = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["block"] for r in rounds] == list(range(len(rounds)))
    output = {}
    for workload in ("512k", "ascii"):
        buckets = defaultdict(list)
        for record in rounds:
            expected = {row["samples"][workload]["ids"] for row in record["rows"].values()}
            assert len(expected) == 1
            for name, row in record["rows"].items():
                buckets[name].append(row["samples"][workload]["ns"])
        names = sorted(name for name in buckets if "-control-" not in name and not name.startswith("drop-"))
        comparisons = list(zip(names, names[1:]))
        if "schedule-16-current-qwen" in buckets:
            comparisons = [("schedule-16-current-qwen", name) for name in names
                           if name != "schedule-16-current-qwen"]
        elif cache_arms := [name for name in names if "-cache" in name]:
            baseline = max(cache_arms, key=lambda name: int(name.split("-")[2][5:]))
            comparisons = [(baseline, name) for name in cache_arms if name != baseline]
        elif "wave-048-serial-qwen" in buckets:
            comparisons = []
            for name in names:
                prefix, count, mode, suffix = name.split("-")
                before = f"{prefix}-{count}-serial-{suffix}" if mode != "serial" else "wave-048-serial-qwen"
                if before in buckets and before != name:
                    comparisons.append((before, name))
        if "02-control-fine-8" in buckets:
            comparisons += [("01-shard", "02-control-fine-8"), ("02-control-fine-8", "02-fine-smt")]
        if "02-neon-16x32-qwen" in buckets:
            comparisons += [("01-pin-16x32-qwen", "02-neon-16x32-qwen")]
        comparisons += [(names[-1], name) for name in buckets if name.startswith("drop-")]
        results = {}
        for name, blocks in buckets.items():
            all_ns = [v for block in blocks for v in block.values()]
            results[name] = dict(n=len(all_ns), p50_ms=median(all_ns)/1e6,
                                 p95_ms=quantiles(all_ns, n=100, method="inclusive")[94]/1e6)
        deltas = {}
        for before, after in comparisons:
            paired = []
            for left, right in zip(buckets[before], buckets[after], strict=True):
                assert left.keys() == right.keys()
                paired.append([100 * (right[key] / value - 1) for key, value in left.items()])
            deltas[f"{before} -> {after}"] = {
                "paired_pct": median(x for group in paired for x in group), "ci_pct": intervals(paired)
            }
        output[workload] = dict(stages=results, comparisons=deltas)
    return dict(rounds=len(rounds), workloads=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({path.stem: summarize(path) for path in args.inputs}, indent=2))
