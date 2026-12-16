"""Run from the benchmark directory. Pin the parent with taskset."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

HASHES = {
    "chinese": "bb23e89d06cd374d3c2d912a6bcd251ee0ab3aaf25817cc67b8c90691b152318",
    "english": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "qwen25": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
}
SIZES = [(512, 1000), (16384, 250), (262144, 18)]


def checked(path, name):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(name)
    return data.decode("utf-8")


def chunks(text):
    data = text.encode()
    pos = 0
    while pos + 255 <= len(data):
        end = pos + 255
        while end < len(data) and data[end] & 192 == 128:
            end -= 1
        yield data[pos:end].decode()
        pos = end


def run(base, cand, ids_a, ids_b, data, out, rounds):
    out = Path(out)
    out.mkdir()
    data = Path(data)
    model = data / "models/qwen25/tokenizer.json"
    checked(model, "qwen25")
    corpora = out / "fixtures"
    corpora.mkdir()
    texts = {k: checked(data / f"fixtures/{k}.txt", k) for k in ("chinese", "english")}
    texts["mixed"] = "\n".join(s for pair in zip(*(chunks(t) for t in texts.values())) for s in pair)
    for key, text in texts.items():
        (corpora / f"{key}.txt").write_bytes(text.encode())
    cells = [(key, width, n) for key in texts for width, n in SIZES]
    with (out / "results.jsonl").open("x") as log:
        for block in range(int(rounds)):
            random.Random(2026 + block).shuffle(cells)
            for key, width, n in cells:
                if block == 0:
                    args = [model, corpora / f"{key}.txt", str(width), str(n)]
                    a, b = [subprocess.check_output([binary, *args]) for binary in (ids_a, ids_b)]
                    if not a or a != b:
                        raise ValueError(f"ID mismatch {key} {width}")
                    digest = hashlib.sha256(a).hexdigest()
                    (out / f"{key}-{width}.sha256").write_text(digest)
                row = dict(block=block, corpus=key, bytes=width, samples=n)
                order = [("baseline", base), ("candidate", cand)]
                if block % 2:
                    order.reverse()
                for label, exe in order:
                    path = out / f"{block}-{key}-{width}-{label}.json"
                    subprocess.run([exe, "measure", "latency", "--engine", "pipeline",
                                    "--model", "qwen25", "--models", data / "models",
                                    "--corpora", corpora, "--corpus", key, "--latency-bytes",
                                    str(width), "--latency-samples", str(n), "--no-memory",
                                    "--out", path], check=True, stdout=subprocess.DEVNULL)
                    result, = json.loads(path.read_text())["results"]
                    if result["latency_samples"] != n or result["tokenizer_name"] != "pipeline":
                        raise ValueError(path)
                    row[label] = [result["latency_p50_us"], result["latency_p99_us"]]
                print(json.dumps(row), file=log, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 8:
        raise SystemExit("matrix.py BASE CAND BASE_IDS CAND_IDS DATA NEW_OUTPUT ROUNDS")
    run(*sys.argv[1:])
