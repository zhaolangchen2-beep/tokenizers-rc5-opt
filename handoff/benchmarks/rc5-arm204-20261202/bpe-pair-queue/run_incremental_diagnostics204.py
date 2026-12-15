"""Run untimed cache and heap counters under the existing 204 guard."""
import json
import os
import sys

import bench_pair_queue as bench

sys.path.insert(0, str(bench.DEPLOY))
import verify204 as guard


def main():
    before = guard.protected()
    guard.ensure_window()
    for cores in (1, 8):
        stem = f"incremental-counts-{cores}c"
        path = bench.ROOT / f"{stem}.json"
        if path.exists():
            continue
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(bench.ROOT / "overlay" / "diagnostics-incremental"),
                   HF_FUSED_SIMD="1", HF_NFC_SIMD="1", HF_PAR_BPE=str(int(cores > 1)))
        command = [sys.executable, str(bench.ROOT / "bench_pair_queue.py"),
                   "worker", "diagnostics-incremental", str(cores), "0"]
        stdout, stderr = guard.guarded(command, guard.CPUS[:cores], env, before)
        counts = {}
        for key in ("KINDS", "HEAP"):
            prefix = f"BPE_INCREMENTAL_{key} "
            rows = [json.loads(line.removeprefix(prefix)) for line in stderr.splitlines() if line.startswith(prefix)]
            if len(rows) != 5:
                raise ValueError(f"Missing counts for {key}")
            counts[key] = rows
        if counts["KINDS"][-1][2] <= 0:
            raise ValueError("No merge counters")
        path.write_text(json.dumps({"proof": json.loads(stdout), **counts}, indent=2))
        print(stem, counts["KINDS"][-1], counts["HEAP"][-1], flush=True)
    if guard.protected() != before:
        raise RuntimeError("Protected container state changed")


if __name__ == "__main__":
    main()
