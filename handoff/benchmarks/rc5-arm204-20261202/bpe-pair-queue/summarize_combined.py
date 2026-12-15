"""Report combined candidate latency against all three fixed controls."""

import json
from pathlib import Path
import random
from statistics import median
import sys

from next_round_results import quantile


def summarize(path):
    blocks = [{arm["case"]: arm for arm in json.loads(line)} for line in path.read_text().splitlines()]
    assert blocks and all(set(block) == {"stock", "branch", "splitmix-filter", "combined-bpe"} for block in blocks)
    assert all(len({tuple(sorted(arm["digests"].items())) for arm in block.values()}) == 1 for block in blocks)
    rng = random.Random(32414)
    draws = [rng.choices(range(len(blocks)), k=len(blocks)) for _ in range(4000)]
    modes = blocks[0]["combined-bpe"]["measurements"]
    results = {}
    for mode in modes:
        rates = {}
        for case in blocks[0]:
            series = []
            for block in blocks:
                test = block[case]["measurements"][mode]
                ref = block["combined-bpe"]["measurements"][mode]
                assert [row["request"] for row in test] == [row["request"] for row in ref]
                series.append([row["wall_ns"] for row in test])
            rates[case] = series
        result = {}
        candidate = rates["combined-bpe"]
        for case, arm in rates.items():
            flat = [item for block in arm for item in block]
            shares = [100 * (a / b - 1) for cand, control in zip(candidate, arm, strict=True)
                      for a, b in zip(cand, control, strict=True)]
            intervals = sorted(100 * (
                quantile([v for i in draw for v in candidate[i]], 95)
                / quantile([v for i in draw for v in arm[i]], 95) - 1) for draw in draws)
            result[case] = {"requests": len(flat), "p50_ms": median(flat) / 1e6,
                            "p95_ms": quantile(flat, 95) / 1e6,
                            "combined_paired_change_pct": median(shares),
                            "combined_p95_change_interval_pct": [intervals[99], intervals[3899]]}
        results[mode] = result
    return {"rounds": len(blocks), "modes": results}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
