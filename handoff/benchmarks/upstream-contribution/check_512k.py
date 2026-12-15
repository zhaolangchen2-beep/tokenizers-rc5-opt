"""Offline check for the archived 512K comparison or a fresh four-case run."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles


ROOT = Path(__file__).resolve().parent


def check(host, path, rounds, baseline, reference, archive):
    raw = path.read_bytes()
    if archive and hashlib.sha256(raw).hexdigest() != baseline["raw_sha256"]:
        raise ValueError(f"{path}: archive checksum mismatch")
    blocks = [json.loads(line) for line in raw.splitlines()]
    if len(blocks) != rounds:
        raise ValueError(f"{path}: expected {rounds} complete rounds")
    cases = baseline["results"]
    samples = {case: [] for case in cases}
    for i, block in enumerate(blocks):
        rows = block["rows"]
        if block["block"] != i or rows.keys() != cases.keys():
            raise ValueError(f"{path}: incomplete or out-of-order block {i}")
        for case, row in rows.items():
            where = f"{host} block {i} {case}"
            if row["elf_sha256"] != cases[case]["elf_sha256"]:
                raise ValueError(f"{where}: unexpected binary")
            if row["samples"].keys() != reference.keys():
                raise ValueError(f"{where}: unexpected input set")
            for key, sample in row["samples"].items():
                if (sample["ids_match"] is not True or sample["tokens"] != 524288
                        or sample["ids_sha256"] != reference[key]
                        or sample["ns"] <= 0 or sample["cpu_ns"] <= 0):
                    raise ValueError(f"{where}: invalid sample {key}")
                samples[case].append(sample)
    for case, values in samples.items():
        times = [s["ns"] / 1e6 for s in values]
        p50 = median(times)
        p95 = quantiles(times, n=100, method="inclusive")[94]
        cpu = median(s["cpu_ns"] / s["ns"] for s in values)
        if archive:
            expected = cases[case]
            if (len(times) != expected["n"] or abs(p50 - expected["p50_ms"]) > 1e-8
                    or abs(p95 - expected["p95_ms"]) > 1e-8
                    or abs(cpu - expected["median_process_cpu_over_wall"]) > 1e-8):
                raise ValueError(f"{host} {case}: summary mismatch")
        print(f"{host} {case:14} n={len(times)} P50={p50:.3f} ms "
              f"P95={p95:.3f} ms CPU/wall={cpu:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=["arm", "x86"])
    parser.add_argument("--raw", type=Path, help="fresh run with the original binaries")
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if bool(args.host) != bool(args.raw) or args.rounds < 1:
        parser.error("provide --host and --raw together and use a positive round count")
    summary = json.loads((ROOT / "main-512k-summary.json").read_bytes())
    original = (ROOT / "x86-512k-main.jsonl").read_bytes()
    if hashlib.sha256(original).hexdigest() != summary["hosts"]["x86"]["raw_sha256"]:
        raise ValueError("reference archive checksum mismatch")
    stock = json.loads(original.splitlines()[0])["rows"]["rc5-stock"]["samples"]
    reference = {key: value["ids_sha256"] for key, value in stock.items()}
    if len(reference) != 5:
        raise ValueError("expected five reference inputs")
    if args.raw:
        check(args.host, args.raw, args.rounds, summary["hosts"][args.host], reference, False)
    else:
        for host, baseline in summary["hosts"].items():
            check(host, ROOT / f"{host}-512k-main.jsonl", summary["rounds"],
                  baseline, reference, True)


if __name__ == "__main__":
    main()
