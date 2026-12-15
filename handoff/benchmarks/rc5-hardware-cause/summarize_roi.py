"""Pool equal-prompt encode windows and report the factors of wall time per token."""

import argparse
import json
from pathlib import Path
import re
from statistics import median


def cppc_ghz(row):
    def numbers(text):
        return [int(x) for x in re.findall(r"\d+", text)]

    r0, d0 = numbers(row["cppc_before"])
    r1, d1 = numbers(row["cppc_after"])
    props = row["cppc_static"]
    return ((d1 - d0) / (r1 - r0) * int(props["reference_perf"])
            / int(props["nominal_perf"]) * int(props["nominal_freq"]) / 1000)


def summarize(files):
    rows = [json.loads(p.read_text(encoding="utf-8-sig")) for p in files]
    first = rows[0]
    for row in rows:
        for key in ("affinity", "requests", "library_sha256", "scheduler", "repeats"):
            if row[key] != first[key]:
                raise ValueError(f"Mismatch in {key}")
        if row["verified_ids"] != 5 * 524288 or row["tokens"] != row["verified_ids"] * row["repeats"]:
            raise ValueError("Unexpected corpus or ROI size")
        if len(row["request_wall_ns"]) != 5 * row["repeats"]:
            raise ValueError("Unexpected ROI request count")
    tokens = sum(row["tokens"] for row in rows)
    count = tokens / 524288
    wall, user = (sum(row[key] for row in rows) for key in ("wall_ns", "user_ns"))
    cycles, ins, branches, misses = (
        sum(row["perf"][key + ":u"] for row in rows)
        for key in ("cycles", "instructions", "branches", "branch-misses")
    )
    per_request = [t / 1e6 for row in rows for t in row["request_wall_ns"]]
    return {
        "files": [p.name for p in files], "logical_cpus": first["affinity"],
        "elf": first["library_sha256"], "requests": int(count),
        "mean_ms": wall / count / 1e6, "p50_ms": median(per_request),
        "round_mean_ms": [row["wall_ns"] / (row["repeats"] * 5) / 1e6 for row in rows],
        "cycles_per_token": cycles / tokens, "instructions_per_token": ins / tokens,
        "ipc": ins / cycles, "branch_misses_per_token": misses / tokens,
        "branch_miss_fraction": misses / branches, "effective_ghz": cycles / user,
        "cppc_one_cpu_ghz": [cppc_ghz(row) for row in rows],
        "effective_user_cores": user / wall,
        "kernel_time_fraction": sum(row["sys_ns"] for row in rows) / wall,
        "per_prompt_p50_ms": {
            label: median(t / 1e6 for row in rows for t in row["request_wall_ns"][i::5])
            for i, label in enumerate(first["requests"])
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    groups = {}
    for path in sorted(args.directory.glob("**/*.json")):
        match = re.fullmatch(r"(.+)-r?(\d+)\.json", path.name)
        if not match:
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict) and data.get("perf") and "cppc_before" in data:
            groups.setdefault(match[1], []).append(path)
    print(json.dumps({name: summarize(files) for name, files in groups.items()}, indent=2))
