"""Summarize matched benchmark rounds, checking requests, affinity and wheel provenance."""

import argparse
import json
from statistics import median
from pathlib import Path
import random

from next_round_results import quantile


def summarize(path):
    blocks = [{row["case"]: row for row in json.loads(line)} for line in path.read_text().splitlines()]
    reference = "combined-bpe"
    cases = set(blocks[0])
    if reference not in cases or any(set(block) != cases for block in blocks):
        raise ValueError("Inconsistent benchmark arms")
    modes = blocks[0][reference]["measurements"]
    rng = random.Random(18381)
    samples = [rng.choices(range(len(blocks)), k=len(blocks)) for _ in range(4000)]
    result = {}
    for case in sorted(cases):
        arms = [block[case] for block in blocks]
        profiles = {(tuple(row["affinity"]), row["elf_sha256"], row["numpy"]) for row in arms}
        if len(profiles) != 1:
            raise ValueError("CPU, ELF or NumPy changed between rounds")
        affinity, elf, numpy = profiles.pop()
        metrics = {}
        for mode in modes:
            timings, control = [], []
            for block in blocks:
                arm, baseline = block[case], block[reference]
                values, expected = arm["measurements"][mode], baseline["measurements"][mode]
                if (arm["digests"] != baseline["digests"]
                        or [row["request"] for row in values] != [row["request"] for row in expected]):
                    raise ValueError("Request or output mismatch")
                timings.append([row["wall_ns"] for row in values])
                control.append([row["wall_ns"] for row in expected])
            flat = [value for group in timings for value in group]
            paired = [[100 * (a / b - 1) for a, b in zip(test, base, strict=True)]
                      for test, base in zip(timings, control, strict=True)]
            distribution = sorted(median(p for i in sample for p in paired[i]) for sample in samples)
            tail_distribution = sorted(
                100 * (quantile([value for i in sample for value in timings[i]], 95)
                       / quantile([value for i in sample for value in control[i]], 95) - 1)
                for sample in samples
            )
            metrics[mode] = {
                "requests": len(flat), "p50_ms": median(flat) / 1e6,
                "p95_ms": quantile(flat, 95) / 1e6,
                "paired_change_pct": median(value for group in paired for value in group),
                "paired_change_ci_pct": [distribution[99], distribution[3899]],
                "p95_change_ci_pct": [tail_distribution[99], tail_distribution[3899]],
            }
        result[case] = {"affinity": affinity, "elf_sha256": elf, "numpy": numpy, "modes": metrics}
    return {"rounds": len(blocks), "arms": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    print(json.dumps(summarize(parser.parse_args().path), indent=2))
