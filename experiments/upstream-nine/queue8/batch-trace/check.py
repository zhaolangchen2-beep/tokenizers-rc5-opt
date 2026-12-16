"""Verify the English diagnostics separately from the uninstrumented PR gate."""
import json
import random
from pathlib import Path
from statistics import median
import sys

from breakdown import BATCHES, summarize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reuse.audit import audit
from calibration import CELLS, load_run


def paired(rows, control, candidate):
    return [median(100 * (row[control][cell] / row[candidate][cell] - 1)
                   for row in rows) for cell in CELLS]


def dual(path, counts):
    rows = [{"heap": {}, "eight": {}} for _ in range(12)]
    lines = path.read_text().splitlines()
    if len(lines) != 216:
        raise ValueError("Expected 12 blocks, 2 modes, 9 cases")
    for i, line in enumerate(lines):
        block, mode, lang, width, n, tokens, ns = line.split()
        b = i // 18
        expected = ("heap", "eight")[(b + i // 9) % 2]
        cell = f"{lang}-{width}"
        if (int(block) != b or expected != mode or cell in rows[b][mode]
                or int(n) != BATCHES[int(width)] or int(ns) <= 0 or int(tokens) != counts[cell]):
            raise ValueError(line)
        rows[b][mode][cell] = int(ns)
    return rows


def interval(rows, cell):
    values = [100 * (r["heap"][cell] / r["eight"][cell] - 1) for r in rows]
    rng = random.Random(613)
    dist = sorted(median(rng.choices(values, k=len(values))) for _ in range(10000))
    return median(values), dist[249], dist[9749]


def prior(path, counts):
    rows = {name: [{"base": {}, "iso8": {}} for _ in range(8)]
            for name in ("latency/fixtures", "english-prior")}
    lines = path.read_text().splitlines()
    if len(lines) != 288:
        raise ValueError("Incomplete prior-corpus screen")
    for line in lines:
        block, before, variant, lang, size, n, tokens, ns = line.split()
        dest = rows[before][int(block)][variant]
        cell = f"{lang}-{size}"
        reference = f"english-{size}" if before == "english-prior" and lang == "chinese" else cell
        if (cell in dest or int(tokens) != counts[reference] or int(ns) <= 0
                or int(n) != BATCHES[int(size)]):
            raise ValueError(line)
        dest[cell] = int(ns)
    return {key: paired(values, "base", "iso8")[3:6] for key, values in rows.items()}


def verify(arch):
    folder = ROOT / arch
    meta, records = load_run(folder)
    previous = load_run(ROOT.parent / "reuse" / arch)[0]
    for name, digest in meta["binaries"].items():
        if name.startswith("cand-") and digest == previous["binaries"][name]:
            raise ValueError("Old vector candidate reused")
    counts = {cell: row["A"][3] for cell, row in records[0]["rows"].items()}
    for size, mode, a, b, gain in summarize(folder / "trace.out"):
        print(arch, size, mode, f"{gain:+.2f}%")
    print("Diagnostic rates in order", CELLS)
    for name in ("fold", "res", "iso"):
        rows = list(map(json.loads, (folder / (name + ".jsonl")).read_text().splitlines()))
        if len(rows) != 8:
            raise ValueError("Incomplete screen")
        for v in rows[0]:
            if v != "base":
                print(v, [round(x, 2) for x in paired(rows, "base", v)])
    matched = dual(folder / "dual.out", counts)
    print("Same binary", [round(x, 2) for x in paired(matched, "heap", "eight")])
    for cell in CELLS:
        print(cell, "dual", *(round(x, 3) for x in interval(matched, cell)))
    if arch == "x86_64":
        print("Preceding corpus", prior(folder / "prior.out", counts))
        for size, mode, a, b, gain in summarize(folder / "trace-iso.out", "tiso8"):
            print(arch, "isolation", size, mode, f"{gain:+.2f}%")
    return audit(arch, ROOT), matched


if __name__ == "__main__":
    (x, _), (a, _) = map(verify, ("x86_64", "aarch64"))
    if x[1:] != a[1:]:
        raise ValueError("Cross-architecture token mismatch")
    print("ID cross-check passed")
    sys.exit(0 if x[0] and a[0] else 1)
