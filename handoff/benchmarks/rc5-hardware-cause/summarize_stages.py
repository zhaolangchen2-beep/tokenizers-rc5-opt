"""Report exclusive wall-clock stages of the one-long-segment 512K prompts."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys


def per_request(row):
    times = {key: 0 for key in ("wall", "normalize", "pretokenize", "bpe", "concat")}
    times["wall"] = row["wall_ns"]
    pools = [e for e in row["phases"] if e["stage"] == "pool"]
    segments = [e for e in row["phases"] if e["stage"] == "serial"] + pools
    if len(segments) != 1:
        raise ValueError("Expected a single timed model segment")
    for event in row["phases"]:
        key = {"norm": "normalize", "pretok": "pretokenize", "pool": "bpe", "serial": "bpe"}[event["stage"]]
        times[key] += event["ns"]
        times["concat"] += event.get("concat_ns", 0)
    times["other"] = times["wall"] - sum(v for k, v in times.items() if k != "wall")
    if times["other"] < 0:
        raise ValueError("Overlapping stage timings")
    if pools:
        shards = pools[0]["shards"]
        ends = sorted(end for _, end in shards)
        times["last_shard_alone"] = ends[-1] - ends[-2]
        times["sum_shards"] = sum(end - start for start, end in shards)
    return {k: v / 1e6 for k, v in times.items()}


def summarize(path):
    groups = defaultdict(list)
    seen = set()
    for line in path.read_text().splitlines():
        block = json.loads(line)
        group = len(block["affinity"])
        for row in block["rows"]:
            key = group, block["round"], row.get("repeat", 0), row["request"]
            if key in seen:
                raise ValueError(f"Duplicate phase observation {key}")
            seen.add(key)
            groups[group].append(per_request(row))
    return {group: {"n": len(rows), **{k: mean(x[k] for x in rows) for k in rows[0]}}
            for group, rows in groups.items()}


if __name__ == "__main__":
    print(json.dumps({Path(f).stem: summarize(Path(f)) for f in sys.argv[1:]}, indent=2))
