import json
import platform
import subprocess
import sys
from pathlib import Path

lang, width, n, rounds = sys.argv[1:]
out = Path(f"repeat-{lang}-{width}")
out.mkdir()
with (out/"results.jsonl").open("x") as stream:
    for block in range(int(rounds)):
        row = dict(block=block,corpus=lang,bytes=int(width),samples=int(n))
        arms = [("baseline","base"),("candidate","cand")]
        for label, name in (arms if block % 2 else arms[::-1]):
            dst = out/f"{block}-{name}.json"
            subprocess.run([f"./{name}-{platform.machine()}", "measure", "latency", "--engine", "pipeline",
                            "--model", "qwen25", "--models", "data/models", "--corpora", "latency/fixtures",
                            "--corpus", lang, "--latency-bytes", width, "--latency-samples", n,
                            "--no-memory", "--out", dst], check=True)
            r, = json.loads(dst.read_text())["results"]
            assert r["latency_samples"] == int(n)
            row[label] = [r["latency_p50_us"],r["latency_p99_us"]]
        print(json.dumps(row),file=stream,flush=True)
