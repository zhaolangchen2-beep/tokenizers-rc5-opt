"""Make an isolated copy of the worker that releases the old output before the next encode."""
from pathlib import Path
import sys

source, directory = map(Path, sys.argv[1:])
anchor = '            measurements[mode].append({"request": row["id"], "wall_ns": elapsed})'
data = source.read_text()
assert data.count(anchor) == 1
change = ('            release_start = perf_counter_ns()\n'
          '            del output\n'
          '            release_ns = perf_counter_ns() - release_start\n'
          '            measurements[mode].append({"request":row["id"], "wall_ns":elapsed, "release_ns":release_ns})')
(directory / "bench_release_control.py").write_text(data.replace(anchor, change))
for name in ("bench_incremental9654.py", "bench_rc5.py"):
    (directory / name).write_bytes((source.parent / name).read_bytes())
