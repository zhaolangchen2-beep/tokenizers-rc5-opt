"""Check diagnostic hashes, print queue counters and paired P50 changes."""
from pathlib import Path
from statistics import median
import json
import random

root = Path(__file__).resolve().parent
ids = {}


def check(key, digest):
    if ids.setdefault(key, digest) != digest:
        raise ValueError(f"Token-stream digest mismatch in {key}")


def delta(x, y):
    assert len(x) == len(y) == 10
    return [100 * (1 - j[0] / i[0]) for i, j in zip(x, y)]


for version in ["rc", "main"]:
    for line in (root / (version + ".count")).read_text().splitlines():
        lang, width, digest, _, _, rest = line.split(maxsplit=5)
        check(f"{lang}-{width}", digest)
        d = json.loads(rest)
        assert len(d) == 20 and d[7] == sum(d[8:17]) == d[18] + d[19]
        assert d[17] % 8 == 0
        print(version, lang, width, "spans, fold, queue, multipass, pushes, spills, inline pops, heap pops",
              d[0], d[1], d[3], d[6], d[7], d[17] // 8, d[18], d[19])
assert len(ids) == 9
for host in [root, root / "arm"]:
    pair, adapt = [json.loads((host / (key + ".json")).read_text()) for key in ("pair", "adapt")]
    assert pair.keys() == adapt.keys() == ids.keys()
    print(host.name, "RC5, main, gap in pp [95% interval], gate, single, short")
    for key, x in sorted(pair.items()):
        y = adapt[key]
        check(key, x["digest"])
        check(key, y["digest"])
        a, b = delta(x["rc"], x["rc8"]), delta(x["main"], x["main8"])
        rng = random.Random(2026)
        gaps = []
        for _ in range(5000):
            ix = rng.choices(range(10), k=10)
            gaps.append(median(b[i] for i in ix) - median(a[i] for i in ix))
        gaps.sort()
        print(key, f"{median(a):+.2f} {median(b):+.2f} {median(b)-median(a):+.2f} "
              f"[{gaps[124]:+.2f},{gaps[4874]:+.2f}]",
              *(f"{median(delta(y['main8'], y[v])):+.2f}" for v in ["gate", "single", "short"]))
