"""Recompute historical latency reductions from the published measurement subset."""
import json
from pathlib import Path
import statistics

data = json.loads(Path(__file__).with_name("timings.json").read_text())
for case, configs in data.items():
    print(case)
    first = None
    for label, rows in configs.items():
        if case.startswith("queue8-"):
            p50, p95 = rows
        else:
            if any(len(row) != 5 or min(row) <= 0 for row in rows):
                raise ValueError(case)
            ns = [value for row in rows for value in row]
            p50 = statistics.median(ns) / 1e6
            p95 = statistics.quantiles(ns, n=100, method="inclusive")[94] / 1e6
        first = first or p50
        print(f"  {label:30} P50 {p50:.6f} ms  P95 {p95:.6f} ms  vs first {1-p50/first:+.2%}")
