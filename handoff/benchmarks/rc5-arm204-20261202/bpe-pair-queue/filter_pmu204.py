"""Compare retired work for the RC5 cold-pair filter candidates on 204."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys

from bench_pair_queue import BASELINE, DEPLOY, ROOT


PROFILE = DEPLOY / "profile-rc5-204-20261202"
sys.path.insert(0, str(PROFILE))
sys.path.insert(0, str(DEPLOY))
from capture204 import control_pair, params
import verify204 as guard


EVENTS = (
    "{cycles:u,instructions:u,branch-misses:u,"
    "armv8_pmuv3_0/l1d_cache_refill/u,armv8_pmuv3_0/l2d_cache_refill/u}"
)


def counters(file, tokens):
    with file.open() as stream:
        data = list(csv.reader((line for line in stream if not line.startswith("#")), delimiter=";"))
    rows = {row[2]: int(row[0]) for row in data if len(row) >= 5 and row[0].isdigit() and row[4] == "100.00"}
    if len(rows) != 5:
        raise ValueError(f"Missing or multiplexed PMU counters in {file}")
    return {name: value / tokens for name, value in rows.items()}


def main():
    parser = ArgumentParser()
    parser.add_argument("--prefix", default="cold-filter-pmu")
    parser.add_argument("cases", nargs="*", default=("baseline", "filter-block", "filter-bit"))
    args = parser.parse_args()
    before = guard.protected()
    guard.ensure_window()
    output = {}
    cases = args.cases
    for round_no in range(2):
        for case in cases if round_no == 0 else reversed(cases):
            stem = f"{args.prefix}-{round_no}-{case}"
            csv_file = ROOT / f"{stem}.csv"
            meta_file = ROOT / f"{stem}.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text())
                output.setdefault(case, []).append(counters(csv_file, meta["tokens"]))
                continue
            overlay = BASELINE if case == "baseline" else ROOT / "overlay" / case
            env = dict(params("candidate", 1), PYTHONPATH=str(overlay))
            with control_pair(ROOT, stem) as (control, ack):
                command = [
                    "perf", "stat", "--delay=-1", f"--control=fifo:{control},{ack}", "--no-big-num",
                    "-x", ";", "-e", EVENTS, "-o", str(csv_file), "--", sys.executable,
                    str(PROFILE / "capture204.py"), "worker", "encode", "--repeats", "5",
                    "--control", str(control), "--ack", str(ack),
                ]
                stdout, _ = guard.guarded(command, guard.CPUS[:1], env, before)
            meta = json.loads(stdout)
            values = counters(csv_file, meta["tokens"])
            meta_file.write_text(json.dumps(meta, indent=2))
            output.setdefault(case, []).append(values)
    if guard.protected() != before:
        raise RuntimeError("Protected container state changed")
    (ROOT / f"{args.prefix}-summary.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
