"""Summarize matched benchmark arms in milliseconds."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

for name in sys.argv[1:]:
    path = Path(name)
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row["case"]].append(row)
    print(path.name)
    for case, rounds in sorted(groups.items()):
        assert sorted(r["block"] for r in rounds) == list(range(len(rounds)))
        times = {"before": [], "after": []}
        ratios = []
        for row in rounds:
            before, after = row["before"], row["after"]
            assert before["digest"] == after["digest"]
            for a,b in zip(before["measurements"], after["measurements"], strict=True):
                assert a["request"] == b["request"]
                times["before"].append(a["wall_ns"] / 1e6)
                times["after"].append(b["wall_ns"] / 1e6)
                ratios.append(100 * (b["wall_ns"] / a["wall_ns"] - 1))
        print(f"{case:12} n={len(ratios):4} {median(times['before']):9.4f} -> "
              f"{median(times['after']):9.4f} ms ({median(ratios):+.2f}% paired)")
