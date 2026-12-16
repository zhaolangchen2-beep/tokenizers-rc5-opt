import json
from hashlib import sha256
from pathlib import Path
from itertools import permutations
import random
import subprocess

root = Path("calibrated")
meta = json.loads((root / "meta.json").read_text())
orders = ["".join(p) for p in permutations("ABC")] * 2
random.Random(741).shuffle(orders)
with (root / "repeat.jsonl").open("x") as log:
    for i, order in enumerate(orders):
        rows = {}
        for arm in order:
            binary = ("cand" if arm == "B" else "base") + "-" + meta["arch"] + "-batch"
            if sha256(Path(binary).read_bytes()).hexdigest() != meta["binaries"][binary]:
                raise ValueError(binary)
            result = subprocess.check_output(["numactl", "--physcpubind=" + meta["group"],
                "--membind=" + meta["node"], "./" + binary, "data/models/qwen25/tokenizer.json",
                "latency/fixtures"], text=True)
            for line in result.splitlines():
                lang, size, batches, count, ns = line.split()
                if int(batches) != {512: 250, 16384: 62, 262144: 3}[int(size)]:
                    raise ValueError(line)
                rows.setdefault(f"{lang}-{size}", {})[arm] = [int(ns), int(count)]
        print(json.dumps(dict(block=i, order=order, rows=rows)), file=log, flush=True)
