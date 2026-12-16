"""Collect the outputs of one isolated nine-cell run. Run in the results parent."""
import json
from pathlib import Path
import platform

root = Path("latency")
checks = {f.stem: f.read_text().strip() for f in root.glob("*.sha256")}
records = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
repeat, = Path(".").glob("repeat-*/results.jsonl")
extra = [json.loads(line) for line in repeat.read_text().splitlines()]
files = {p.stem: p.read_text().splitlines() for p in Path(".").glob("*-[0-9].txt")}
encode = {}
for name in ("base", "cand"):
    runs = json.loads(Path(f"{name}-encode.json").read_text())["runs"]
    encode[name] = [{
        "dataset_metadata": run["dataset_metadata"],
        "results": [{key: engine[key] for key in
                     ("tokenizer_name", "verified", "ids_hash", "total_tokens_produced", "mbps")}
                    for engine in run["results"]],
    } for run in runs]
with Path(platform.machine() + ".json").open("x") as out:
    for_json = dict(manifest=Path("manifest").read_text().splitlines(), checks=checks,
                    latency=records, batch=files, encode=encode, repeat=extra)
    print(json.dumps(for_json, indent=1), file=out)
