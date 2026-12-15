import json
import random
from pathlib import Path
from statistics import median, quantiles
import sys

blocks = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert [b["block"] for b in blocks] == list(range(12))
for mode in ("encode", "list", "numpy"):
    samples = {"idle": [], "normal": []}
    changes = []
    for block in blocks:
        rows = block["rows"]
        sets = [rows[policy]["measurements"][mode] for policy in samples]
        assert len(sets[0]) == len(sets[1]) == 5
        assert [x["request"] for x in sets[0]] == [x["request"] for x in sets[1]]
        changes.append([100 * (n["wall_ns"] / i["wall_ns"] - 1)
                        for i, n in zip(*sets, strict=True)])
        for policy, values in zip(samples, sets, strict=True):
            samples[policy].extend(x["wall_ns"] / 1e6 for x in values)
    rng = random.Random(812)
    distribution = sorted(median(x for group in rng.choices(changes,k=12) for x in group)
                          for _ in range(5000))
    print(mode, {k: (round(median(v),3), round(quantiles(v,n=100,method="inclusive")[94],3))
                 for k,v in samples.items()}, "paired %", round(median(x for g in changes for x in g),2),
          "CI", round(distribution[124],2), round(distribution[4874],2))
