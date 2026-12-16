"""Use --calibrated for PR checks. Two-arm reports reproduce the historical screen."""
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

from matrix import SIZES


def compare(rows, index):
    effects = [100 * (1 - r["candidate"][index] / r["baseline"][index]) for r in rows]
    rng = random.Random(51)
    simulated = sorted(median(rng.choices(effects, k=len(rows))) for _ in range(5000))
    return median(effects), simulated[124], simulated[4874]


def report(path, blocks):
    return screen([json.loads(line) for line in Path(path).read_text().splitlines()], blocks)


def screen(records, blocks):
    if blocks < 2:
        raise ValueError("Expected at least two paired blocks")
    if len(records) != 9 * blocks:
        raise ValueError("Incomplete matrix")
    passed = True
    for corpus in ("chinese", "english", "mixed"):
        for size, samples in SIZES:
            rows = [r for r in records if r["corpus"] == corpus and r["bytes"] == size]
            if sorted(r["block"] for r in rows) != list(range(blocks)):
                raise ValueError("Missing or duplicated block")
            for r in rows:
                if r["samples"] != samples:
                    raise ValueError("Unexpected sample count")
                for key in ("baseline", "candidate"):
                    p50, p99 = r[key]
                    if not (0 < p50 <= p99 and math.isfinite(p99)):
                        raise ValueError("Invalid latency")
            stats = [compare(rows, i) for i in (0, 1)]
            status = "pass" if min(s[1] for s in stats) >= 0 else "uncertain"
            if min(s[2] for s in stats) < 0:
                status = "regression"
            passed &= status == "pass"
            print(corpus, size, *(f"{m:+.2f}% [{lo:+.2f},{hi:+.2f}]" for m, lo, hi in stats), status)
    return passed


if __name__ == "__main__":
    if sys.argv[1:2] == ["--calibrated"]:
        from calibration import calibrated, load_run, load_repeat
        _, records = load_run(sys.argv[2])
        sys.exit(0 if calibrated(records, repeat=load_repeat(sys.argv[2])) else 1)
    sys.exit(0 if report(sys.argv[1], int(sys.argv[2])) else 1)
