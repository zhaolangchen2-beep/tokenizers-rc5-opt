"""Audit both hosts and summarize the 4-way batch throughput experiment."""
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from report import compare, screen
from matrix import SIZES
from calibration import calibrated, load_run, load_repeat

LANG = ("chinese", "english", "mixed")
CELLS = {(lang, size) for lang in LANG for size, _ in SIZES}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def batch(path, lines):
    result = {}
    for line in lines:
        lang, size, count, tokens, ns = line.split()
        size, count, tokens, ns = map(int, (size, count, tokens, ns))
        require(count == {512: 250, 16384: 62, 262144: 3}[size], path)
        require(ns > 0 and tokens > 0 and (lang, size) not in result, path)
        result[lang, size] = tokens, ns
    require(result.keys() == CELLS, path)
    return result


def audit(arch):
    print(arch)
    data = json.loads((ROOT / f"{arch}.json").read_text())
    require(len(set(line.split()[0] for line in data["manifest"])) == 6, arch)
    print("Historical A/B evidence only")
    screen(data["latency"], 10)
    extra = data["repeat"]
    width = 16384 if arch == "x86_64" else 512
    require([r["block"] for r in extra] == list(range(40)), arch)
    require(all(r["corpus"] == "english" and r["bytes"] == width and
                r["samples"] == dict(SIZES)[width] for r in extra), arch)
    print("English repeat", width, compare(extra, 0), compare(extra, 1))
    hashes = {}
    for lang, size in sorted(CELLS):
        digest = data["checks"][f"{lang}-{size}"]
        require(len(bytes.fromhex(digest)) == 32, digest)
        hashes[lang, size] = digest
    batches = {key: [] for key in CELLS}
    for block in range(10):
        base, cand = [batch(arm, data["batch"][f"{arm}-{block}"]) for arm in ("base", "cand")]
        for key in CELLS:
            require(base[key][0] == cand[key][0], key)
            batches[key].append(100 * (base[key][1] / cand[key][1] - 1))
    for key, rates in sorted(batches.items()):
        print("batch", *key, f"{median(rates):+.2f}%")
    ids = {}
    for arm in ("base", "cand"):
        runs = data["encode"][arm]
        require(len(runs) == 3, arm)
        for run in runs:
            meta = run["dataset_metadata"]
            lang = meta["corpus"]
            require(meta["model"] == "qwen25" and meta["reps"] == 5, meta)
            engines = {r["tokenizer_name"]: r for r in run["results"]}
            require(engines.keys() == {"pipeline", "hf-tokenizers"}, lang)
            for result in engines.values():
                require(result["verified"] is True and result["total_tokens_produced"] > 0, lang)
                require(ids.setdefault(lang, result["ids_hash"]) == result["ids_hash"], lang)
            print(arm, lang, round(engines["pipeline"]["mbps"], 2), "MB/s")
    require(ids.keys() == set(LANG), arch)
    meta, records = load_run(ROOT / "calibrated" / arch)
    require(meta["arch"] == arch, arch)
    require(meta["hashes"] == data["checks"], "Different inputs or IDs")
    binaries = {name: digest for digest, name in (s.split() for s in data["manifest"])}
    require(meta["binaries"] == binaries, "Different binaries")
    print("Calibrated PR screen", arch)
    repeat = load_repeat(ROOT / "calibrated" / arch)
    require(repeat is not None, "Missing batch confirmation")
    ok = calibrated(records, repeat=repeat)
    return ok, hashes, ids


if __name__ == "__main__":
    x, a = (audit(arch) for arch in ("x86_64", "aarch64"))
    require(x[1:] == a[1:], "Cross-architecture token mismatch")
    print("ID cross-check passed")
    sys.exit(0 if x[0] and a[0] else 1)
