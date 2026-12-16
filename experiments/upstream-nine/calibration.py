"""Paired A/B changes against per-cell A/A repeatability."""
from collections import Counter
from itertools import permutations, product
import json
import math
from pathlib import Path
import random
from statistics import median

from matrix import SIZES

CELLS = [f"{lang}-{size}" for lang in ("chinese", "english", "mixed") for size, _ in SIZES]
METRICS = ("p50", "p99", "batch_rate")


def effect(values, batch):
    # Time per fixed amount of work. Invert ratios for rates.
    return 100 * math.expm1(-median(values)) if batch else -100 * math.expm1(median(values))


def metric(rows, index):
    batch = index == 2
    noise = [math.log(r["C"][index] / r["A"][index]) for r in rows]
    changes = [math.log(r["B"][index] / r["A"][index]) for r in rows]
    # Swap the two identical controls within each block, preserving its noise magnitude.
    if len(noise) == 12:
        null = sorted(abs(median(x)) for x in product(*[(n, -n) for n in noise]))
    elif len(noise) == 24:
        flips = random.Random(818)
        null = sorted(abs(median(n if flips.getrandbits(1) else -n for n in noise))
                      for _ in range(32768))
    else:
        raise ValueError("Expected 12 or 24 blocks")
    radius = null[math.ceil(0.95 * len(null)) - 1]
    limit = -effect([radius], batch)
    rng = random.Random(51)
    boot = sorted(effect(rng.choices(changes, k=len(rows)), batch) for _ in range(5000))
    value = effect(changes, batch)
    lo, hi = boot[124], boot[4874]
    status = "pass"
    if value < -limit:
        status = "regression" if hi < -limit else "repeat"
    return value, limit, lo, hi, status


def validate_design(records):
    expected = Counter({"".join(p): 2 for p in permutations("ABC")})
    if sorted(r["block"] for r in records) != list(range(12)):
        raise ValueError("Need 12 distinct blocks")
    if Counter(r["order"] for r in records) != expected:
        raise ValueError("Unbalanced execution order")
    for block in records:
        if set(block["rows"]) != set(CELLS):
            raise ValueError("Missing or extra cell")
        for row in block["rows"].values():
            if set(row) != set("ABC"):
                raise ValueError("Missing control or candidate")


def calibrated(records, emit=print, repeat=None):
    validate_design(records)
    tokens = {}
    for block in records:
        for cell, row in block["rows"].items():
            for values in row.values():
                p50, p99, ns, count = values
                if not (0 < p50 <= p99 and math.isfinite(p99) and ns > 0 and math.isfinite(ns)):
                    raise ValueError("Invalid timing")
                if not isinstance(count, int) or count <= 0 or count != tokens.setdefault(cell, count):
                    raise ValueError("Batch token count mismatch")
    if repeat is not None:
        validate_design(repeat)
        for block in repeat:
            for cell, row in block["rows"].items():
                for ns, count in row.values():
                    if not 0 < ns < math.inf or count != tokens[cell]:
                        raise ValueError("Invalid batch repeat")
    ok = True
    for cell in CELLS:
        rows = [r["rows"][cell] for r in records]
        for i, name in enumerate(METRICS):
            sample = rows
            if repeat is not None and i == 2:
                extra = [{arm: [None, None, v[0]] for arm, v in r["rows"][cell].items()}
                         for r in repeat]
                sample = rows + extra
            value, threshold, lo, hi, status = metric(sample, i)
            emit(f"{cell} {name} {value:+.3f}% noise {threshold:.3f}% "
                 f"CI [{lo:+.3f}, {hi:+.3f}] {status}")
            ok &= status == "pass"
    return ok


def load_run(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    if set(meta["hashes"]) != set(CELLS) or len(meta["binaries"]) != 6:
        raise ValueError("Incomplete verification manifest")
    for digest in [*meta["hashes"].values(), *meta["binaries"].values()]:
        if len(bytes.fromhex(digest)) != 32:
            raise ValueError("Invalid digest")
    return meta, [json.loads(s) for s in (folder / "triples.jsonl").read_text().splitlines()]


def load_repeat(folder):
    path = Path(folder) / "repeat.jsonl"
    if path.exists():
        return [json.loads(s) for s in path.read_text().splitlines()]
    return None
