"""Validate archived results. Never combine smoke data with acceptance data."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

from run import BPE, CONTROLS, CORPORA, ORDERS, PASSES, digest, encode, plan, require

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream-nine"))
from calibration import calibrated, load_repeat, load_run


def validate(rows, smoke):
    cells = plan(smoke)
    orders = ORDERS[:1] if smoke else ORDERS
    require(len(rows) == len(orders) * len(cells), "Missing or duplicate records")
    ids, series = {}, {}
    for i, row in enumerate(rows):
        b, offset = divmod(i, len(cells))
        m, c = cells[(offset + b) % len(cells)]
        require((row["block"], row["order"], row["model"], row["corpus"]) ==
                (b, orders[b], m, c), "Incorrect block, order or cell")
        require("".join(row["arms"]) == orders[b], "Missing or reordered arm")
        metrics = ("encode", *PASSES) if m in BPE else ("encode",)
        for arm, results in row["arms"].items():
            require(set(results) == set(metrics), "Missing or extra metric")
            for metric, (rate, signature, tokens) in results.items():
                require(math.isfinite(rate) and rate > 0 and tokens > 0, "Invalid rate or count")
                key = (m, c, "encode" if metric == "encode" else "long")
                require(len(bytes.fromhex(signature)) == (8 if metric == "encode" else 32)
                        and ids.setdefault(key, (signature, tokens)) == (signature, tokens),
                        f"ID mismatch in {key}")
                series.setdefault((m, c, metric), {a: [] for a in "ABC"})[arm].append(rate)
    return series, ids


def load(folder, smoke=False):
    meta = json.loads((folder / "meta.json").read_text())
    require(meta["smoke"] is smoke, "Smoke and full runs cannot be mixed")
    require(meta["base"] != meta["candidate"] and all(meta[k] for k in
            ("base", "candidate", "host", "os", "build")), "Missing run provenance")
    expected = {f"models/{m}/tokenizer.json" for m, _ in plan(smoke)}
    expected.update(f"fixtures/{c}.txt" for _, c in plan(smoke))
    require(set(meta["inputs"]) == expected, "Invalid input manifest")
    require(set(meta["binaries"]) == {f"{a}/{t}" for a in "ABC" for t in ("tokbench", "long_run")},
            "Missing binary digest")
    for value in (*meta["inputs"].values(), *meta["binaries"].values()):
        require(len(bytes.fromhex(value)) == 32, "Invalid SHA-256")
    path = folder / "rows.jsonl"
    require((folder / "complete").read_text().strip() == digest(path), "Unfinished run")
    rows = list(map(json.loads, path.read_text().splitlines()))
    series, ids = validate(rows, smoke)
    for row in rows:
        m, c = row["model"], row["corpus"]
        for arm, results in row["arms"].items():
            raw = folder / f"{row['block']}-{m}-{c}-{arm}.json"
            require(encode(raw, m, c) == results["encode"], f"Changed raw output: {raw}")
    return meta, series, ids


def stats(arms):
    a, b, c = (arms[k] for k in "ABC")
    logs = [math.log(y / x) for x, y in zip(a, b)]
    aa = [math.log(z / x) for x, z in zip(a, c)]
    rng = random.Random(2765)
    samples = sorted(median(rng.choices(logs, k=len(logs))) for _ in range(4000))
    return tuple(100 * math.expm1(x) for x in (median(logs), samples[99], samples[3899], median(aa)))


def geometric(values):
    return 100 * math.expm1(sum(math.log1p(v / 100) for v in values) / len(values))


def render(meta, series):
    print(f"## {meta['host']} ({meta['arch']}, {meta['os']})\n")
    print(f"Build {meta['build']}. Base {meta['base']}, candidate {meta['candidate']}.\n")
    scores = {key: stats(v) for key, v in series.items()}
    print("| Model | Encode | Pass 1 | Pass 2 | Pass 3 | Encode C/A |")
    print("|---|---:|---:|---:|---:|---:|")
    for model in BPE + CONTROLS:
        line = []
        for metric, i in [(k, 0) for k in ("encode", *PASSES)] + [("encode", 3)]:
            points = [v[i] for (m, _, k), v in scores.items() if m == model and k == metric]
            line.append(f"{geometric(points):+.2f}%" if points else "—")
        print("|", model, "|", " | ".join(line), "|")
    print("\n| Model | Corpus | Measure | A MiB/s | B MiB/s | B/A | 95% CI | C/A |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for key, (change, lo, hi, noise) in scores.items():
        a, b = (median(series[key][k]) for k in "AB")
        print(f"| {' | '.join(key)} | {a:.2f} | {b:.2f} | {change:+.2f}% | "
              f"[{lo:+.2f}, {hi:+.2f}]% | {noise:+.2f}% |")
    print()


def report(root, nine):
    previous = None
    passed = True
    for arch in ("x86_64", "aarch64"):
        meta, series, ids = load(root / arch)
        require(meta["arch"] == arch, "Architecture mismatch")
        path = nine / arch
        old, records = load_run(path)
        extra = load_repeat(path)
        require(old["arch"] == arch and extra is not None, "Need complete 24-block Batch run")
        for arm, name in [("A", "base"), ("B", "cand")]:
            require(meta["binaries"][arm + "/tokbench"] == old["binaries"][name + "-" + arch],
                    "Different nine-case executable")
        evidence = meta["base"], meta["candidate"], meta["inputs"], ids, old["hashes"]
        require(previous is None or previous == evidence, "Host inputs, revisions or IDs differ")
        previous = evidence
        render(meta, series)
        print("### Qwen regression gate\n\n```")
        passed &= calibrated(records, repeat=extra)
        print("```\n")
    print("Review performance trade-offs before submission." if passed else "HOLD: Qwen regression or repeat.")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--nine", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        load(args.root, True)
        print("Smoke verified. No PR decision.")
    elif not args.nine:
        parser.error("--nine is required for a full report")
    elif not report(args.root, args.nine):
        sys.exit(1)
