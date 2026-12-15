"""Summarize the A/B encode benchmark and separate instrumented span statistics."""
import argparse
import json
from pathlib import Path
from statistics import mean

from summarize_cumulative import summarize


MODES = ("serial", "foldfirst", "skip17", "batchinitial")
BUCKETS = ("1–7", "8–16", "17–32", "33–64", "65–128", "129+")


def stages(path):
    counts = [[0] * 5 for _ in BUCKETS]
    rows = []
    active = False
    for line in path.read_text().splitlines():
        if line.startswith("SCREEN_"):
            active = line.startswith("SCREEN_BEGIN")
        if not active:
            continue
        if line.startswith("BPE_SPANS "):
            stats = json.loads(line.split(" ", 1)[1])
            for dst, src in zip(counts, stats, strict=True):
                for i, value in enumerate(src):
                    dst[i] += value
        if line.startswith("QWEN_STAGES "):
            _, prepare, pool, copy, samples = line.split(" ", 4)
            windows = json.loads(samples)
            rows.append({
                "shards": len(windows),
                "prepare_ms": int(prepare) / 1e6,
                "first_worker_start_ms": min(w[0] for w in windows) / 1e6,
                "last_worker_finish_ms": max(w[4] for w in windows) / 1e6,
                "pool_ms": int(pool) / 1e6,
                "after_last_shard_ms": (int(pool) - max(w[4] for w in windows)) / 1e6,
                "copy_ms": int(copy) / 1e6,
            })
    if len(rows) != 5 or any(n != i + s + f + m for n, i, s, f, m in counts):
        raise ValueError(f"Incomplete instrumentation in {path}")
    buckets = dict(zip(BUCKETS, (
        dict(spans=n, inline_hit=i, spilled_hit=s, fold=f, merge=m,
             cache_hit_pct=100 * (i + s) / n if n else None)
        for n, i, s, f, m in counts
    ), strict=True))
    return dict(buckets=buckets, diagnostic_stage_mean={k: mean(row[k] for row in rows) for k in rows[0]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    paths = {host: args.directory / f"screen-{host}.jsonl" for host in ("x86", "arm")}
    records = {host: [json.loads(line) for line in path.read_text().splitlines()] for host, path in paths.items()}
    rounds = len(records["arm"])
    assert rounds == 12 and len(records["x86"]) == rounds
    names = {mode: f"wave-048-{mode}-qwen" for mode in MODES}
    for i in range(rounds):
        for workload in ("512k", "ascii"):
            assert len({rows[i]["rows"][key]["samples"][workload]["ids"]
                        for rows in records.values() for key in names.values()}) == 1
    output = dict(rounds=rounds, ids_match=True, cache_slots=1024, hosts={})
    for host, path in paths.items():
        workloads = summarize(path)["workloads"]
        results = output["hosts"][host] = dict(
            instrumentation=stages(args.directory / f"screen-stats-{host}.log"))
        for workload, details in workloads.items():
            baseline = details["stages"][names["serial"]]
            result = results[workload] = dict(baseline=baseline)
            for mode in MODES[1:]:
                current = dict(details["stages"][names[mode]])
                pair = details["comparisons"][f"{names['serial']} -> {names[mode]}"]
                current.update(p50_improvement_pct=100*(1-current["p50_ms"]/baseline["p50_ms"]),
                               paired_improvement_pct=-pair["paired_pct"],
                               paired_95_ci_pct=[-x for x in reversed(pair["ci_pct"])])
                result[mode] = current
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
