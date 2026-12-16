"""Verify the main control and output streams before evaluating queue reuse."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from calibration import calibrated, load_repeat, load_run


def audit(arch, root=ROOT):
    folder = root / arch
    meta, rows = load_run(folder)
    old, _ = load_run(ROOT.parent / "calibrated" / arch)
    if meta["arch"] != arch or any(meta[k] != old[k] for k in
                                   ("arch", "cpu", "group", "node", "hashes")):
        raise ValueError("Host, affinity or token stream changed")
    if meta["binaries"].keys() != old["binaries"].keys():
        raise ValueError("Unexpected executable names")
    for name, digest in meta["binaries"].items():
        if name.startswith("base-") != (digest == old["binaries"][name]):
            raise ValueError(f"Control changed or old candidate reused: {name}")
    ids = {}
    print(arch)
    for arm in ("base", "cand"):
        runs = json.loads((folder / f"{arm}-encode.json").read_text())["runs"]
        if sorted(r["dataset_metadata"]["corpus"] for r in runs) != ["chinese", "english", "mixed"]:
            raise ValueError("Missing tokbench corpus")
        for run in runs:
            info = run["dataset_metadata"]
            lang = info["corpus"]
            engines = {r["tokenizer_name"]: r for r in run["results"]}
            if (info["model"] != "qwen25" or info["reps"] != 5 or
                    set(engines) != {"hf-tokenizers", "pipeline"}):
                raise ValueError(info)
            for r in engines.values():
                key = r["ids_hash"], r["total_tokens_produced"]
                if not key[0] or key[1] <= 0 or r["verified"] is not True or ids.setdefault(lang, key) != key:
                    raise ValueError(f"Reference mismatch: {lang}")
            print(arm, lang, round(engines["pipeline"]["mbps"], 2), "MB/s")
    extra = load_repeat(folder)
    if extra is None:
        raise ValueError("Missing batch confirmation")
    return calibrated(rows, repeat=extra), meta["hashes"], ids


if __name__ == "__main__":
    x, a = map(audit, ("x86_64", "aarch64"))
    if x[1:] != a[1:]:
        raise ValueError("Cross-architecture token mismatch")
    print("ID cross-check passed")
    sys.exit(0 if x[0] and a[0] else 1)
