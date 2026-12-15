"""Summarize paired results from the public-input Tokenizers benchmark."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median, quantiles
import tarfile


ROOT = Path(__file__).resolve().parent
BASELINE = ("baseline", 65536, 16)


def paired_summary(blocks):
    rng = random.Random(4701)
    draws = [
        median(value for block in rng.choices(blocks, k=len(blocks)) for value in block)
        for _ in range(3000)
    ]
    percentiles = quantiles(draws, n=1000, method="inclusive")
    return {
        "paired_pct": median(value for block in blocks for value in block),
        "ci95_pct": [percentiles[24], percentiles[974]],
    }


def summarize_latency(path, reference, *, capacity_verified):
    blocks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [block["block"] for block in blocks] == list(range(8))
    samples, pairs = defaultdict(list), defaultdict(list)
    for block in blocks:
        rows = {(r.get("build", "baseline"), r["cache_slots"], r["max_threads"]): r for r in block["rows"]}
        assert len(rows) == (3 if capacity_verified else 6)
        base_times = {sample["document"]: sample["ns"] for sample in rows[BASELINE]["samples"]}
        for variant, row in rows.items():
            if not capacity_verified and variant[1] != 65536:
                continue
            assert {s["document"] for s in row["samples"]} == base_times.keys()
            deltas = []
            for sample in row["samples"]:
                document = sample["document"]
                identity = (sample["bytes"], sample["tokens"], sample["ids"])
                assert reference.setdefault(document, identity) == identity
                samples[variant].append(sample["ns"] / 1e6)
                deltas.append((sample["ns"] / base_times[document] - 1) * 100)
            pairs[variant].append(deltas)
    return {
        "-".join(map(str, variant)): {
            "samples": len(times),
            "p50_ms": median(times),
            "p95_ms": quantiles(times, n=100, method="inclusive")[94],
            **paired_summary(pairs[variant]),
        }
        for variant, times in sorted(samples.items())
    }


def summarize_tokbench(path):
    measurements = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            with archive.extractfile(member) as stream:
                data = json.load(stream)
            rows = {}
            for run in data["runs"]:
                key = tuple(run["dataset_metadata"][name] for name in ("model", "corpus"))
                rows[key] = next(r for r in run["results"] if r["tokenizer_name"] == "pipeline")
            measurements[Path(member.name).stem] = rows
    assert len(measurements) == 16
    report = {}
    for key in measurements["0-baseline"]:
        baseline = [measurements[f"{block}-baseline"][key] for block in range(8)]
        candidate = [measurements[f"{block}-candidate"][key] for block in range(8)]
        assert len({r["ids_hash"] for r in baseline + candidate}) == 1
        assert all(row["verified"] for row in baseline + candidate)
        deltas = [[(b["mbps"] / a["mbps"] - 1) * 100] for a, b in zip(baseline, candidate, strict=True)]
        report["/".join(key)] = {
            "baseline_mbps": median(row["mbps"] for row in baseline),
            "candidate_mbps": median(row["mbps"] for row in candidate),
            "baseline_load_ms": median(row["load_ms"] for row in baseline),
            "candidate_load_ms": median(row["load_ms"] for row in candidate),
            **paired_summary(deltas),
        }
    return report


def summarize_native_batch(path, reference):
    measurements = {}
    memory = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            with archive.extractfile(member) as stream:
                data = json.load(stream)
            row = next(r for r in data["results"] if r["tokenizer_name"] == "pipeline")
            case, capacity = Path(member.name).stem.split("-")
            capacity = int(capacity)
            if case == "memory":
                assert row["memory_threads"] == 16
                assert row["memory_parallelism"] == "native-threads"
                memory[capacity] = row["heap_encode_mb"]
                continue
            block = int(case)
            assert row["verified"]
            assert reference.setdefault("ids_hash", row["ids_hash"]) == row["ids_hash"]
            points = [point for point in row["scaling"] if point["parallelism"] == "native-threads"]
            measurements[block, capacity] = {point["threads"]: point["mbps"] for point in points}
    assert len(measurements) == 9
    report = {}
    for capacity in (1024, 8192, 65536):
        for threads in (1, 8, 16):
            throughput = [measurements[block, capacity][threads] for block in range(3)]
            baseline = [measurements[block, 65536][threads] for block in range(3)]
            report[f"{capacity}-{threads}"] = {
                "rounds": 3,
                "median_mbps": median(throughput),
                "paired_pct": median(
                    (value / base - 1) * 100 for value, base in zip(throughput, baseline, strict=True)
                ),
            }
    assert set(memory) == {1024, 8192, 65536}
    return {"scaling": report, "encode_heap_mib": memory}


if __name__ == "__main__":
    reference = {}
    latency = {
        host: summarize_latency(ROOT / f"{host}-long-matrix.jsonl", reference, capacity_verified=False)
        for host in ("x86", "arm")
    }
    capacity = {
        host: summarize_latency(ROOT / f"{host}-capacity-applied.jsonl", reference, capacity_verified=True)
        for host in ("x86", "arm")
    }
    batch_reference = {}
    batch = {
        host: summarize_native_batch(ROOT / f"{host}-batch-applied.tar.gz", batch_reference)
        for host in ("x86", "arm")
    }
    print(json.dumps({
        "single_document_latency": latency,
        "single_document_cache_capacity_verified": capacity,
        "document_tokens": {key: value[1] for key, value in sorted(reference.items())},
        "x86_tokbench_encode": summarize_tokbench(ROOT / "x86-tokbench-encode.tar.gz"),
        "tokbench_native_batch_1m": batch,
    }, indent=2))
