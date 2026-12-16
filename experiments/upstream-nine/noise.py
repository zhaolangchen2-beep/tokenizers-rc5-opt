"""Calibrate noise and measure a candidate on the same host in balanced triples."""
from itertools import permutations
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from hashlib import sha256

from matrix import SIZES


def run(cpu, group, node, out):
    out = Path(out)
    out.mkdir()
    arch = platform.machine()
    names = {"A": "base", "B": "cand", "C": "base"}
    binaries = {f"{v}-{arch}{suffix}" for v in names.values() for suffix in ("", "-batch", "-ids")}
    fingerprints = {p: sha256(Path(p).read_bytes()).hexdigest() for p in sorted(binaries)}
    cells = [(k, w, n) for k in ("english", "chinese", "mixed") for w, n in SIZES]
    hashes = {}
    for key, w, n in cells:
        data = ["data/models/qwen25/tokenizer.json", f"latency/fixtures/{key}.txt", str(w), str(n)]
        a, b = [subprocess.check_output(["numactl", "--physcpubind="+cpu, "--membind="+node,
                                         f"./{v}-{arch}-ids", *data]) for v in ("base", "cand")]
        if not a or a != b:
            raise ValueError((key, w))
        hashes[f"{key}-{w}"] = sha256(a).hexdigest()
    meta = dict(cpu=cpu, group=group, node=node, arch=arch, binaries=fingerprints, hashes=hashes)
    (out / "meta.json").write_text(json.dumps(meta))
    orders = ["".join(p) for p in permutations("ABC")] * 2
    random.Random(9841).shuffle(orders)
    with (out / "triples.jsonl").open("x") as log:
        for block, order in enumerate(orders):
            random.Random(2026 + block).shuffle(cells)
            record = {f"{k}-{w}": {} for k, w, n in cells}
            for key, w, n in cells:
                for arm in order:
                    dest = out / f"{block}-{key}-{w}-{arm}.json"
                    subprocess.run(["numactl", "--physcpubind="+cpu, "--membind="+node,
                                    f"./{names[arm]}-{arch}", "measure", "latency", "--engine",
                                    "pipeline", "--model", "qwen25", "--corpora", "latency/fixtures",
                                    "--corpus", key, "--latency-bytes", str(w), "--latency-samples",
                                    str(n), "--no-memory", "--out", dest], check=True)
                    r, = json.loads(dest.read_text())["results"]
                    if r["latency_samples"] != n or r["tokenizer_name"] != "pipeline":
                        raise ValueError(dest)
                    record[f"{key}-{w}"][arm] = [r["latency_p50_us"], r["latency_p99_us"]]
            for arm in order:
                output = subprocess.check_output(["numactl", "--physcpubind="+group, "--membind="+node,
                    f"./{names[arm]}-{arch}-batch", "data/models/qwen25/tokenizer.json",
                    "latency/fixtures"], text=True)
                for row in output.splitlines():
                    k, w, count, tokens, ns = row.split()
                    if int(count) != {512: 250, 16384: 62, 262144: 3}[int(w)]:
                        raise ValueError(row)
                    record[f"{k}-{w}"][arm].extend([int(ns), int(tokens)])
            print(json.dumps(dict(block=block, order=order, rows=record)), file=log, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
