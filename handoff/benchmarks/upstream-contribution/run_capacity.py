"""Collect an interleaved BPE cache-capacity sweep with the long-request example."""
import argparse
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def collect(args):
    guard = None
    if args.guard:
        sys.path.insert(0, str(args.guard))
        guard = importlib.import_module("verify204")
        protected = guard.protected()
        cpus = sorted(guard.WATCH_CPUS)
        print(f"Protected containers: {len(protected)}", flush=True)

    expected_slots = (1024, 8192, 65536)
    with args.output.open("x", encoding="utf-8") as output:
        for block in range(args.rounds):
            order = list(expected_slots)
            random.Random(61083 + block).shuffle(order)
            rows = []
            for slots in order:
                command = [
                    str(args.binary.resolve()), str(args.model), str(args.corpus),
                    "1048576", str(slots), "16", str(block),
                ]
                if guard:
                    for attempt in range(24):
                        try:
                            guard.ensure_window()
                            stdout, _ = guard.guarded(
                                ["chrt", "--other", "0", *command], cpus, os.environ.copy(), protected
                            )
                            break
                        except RuntimeError as error:
                            if attempt == 23 or not str(error).startswith((
                                "Foreign work", "Candidate cores or memory are busy",
                                "Host memory pressure rose", "Host memory headroom fell",
                            )):
                                raise
                            print(f"Skipped round {block + 1}, {slots} slots: {error}", flush=True)
                            time.sleep(4)
                else:
                    stdout = subprocess.run(command, capture_output=True, text=True, check=True, timeout=24).stdout
                row = json.loads(stdout)
                assert (row["block"], row["cache_slots"], row["max_threads"]) == (block, slots, 16)
                rows.append(row)
            identities = [
                [(s["document"], s["bytes"], s["tokens"], s["ids"]) for s in row["samples"]]
                for row in rows
            ]
            assert identities[0] == identities[1] == identities[2]
            print(json.dumps({"block": block, "rows": rows}), file=output, flush=True)
            print(f"Completed {block + 1}/{args.rounds}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--guard", type=Path)
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("--rounds must be at least 2")
    collect(args)
