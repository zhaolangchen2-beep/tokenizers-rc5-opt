"""Prepare one cumulative source snapshot from previously reviewed experiments."""
from pathlib import Path
import shutil
import sys

from prepare_arm_affinity import crc_filter, finer_shards
from prepare_bpe_experiment import Source
from prepare_incremental_bpe import ascii_carry, small_heap

stage, dest = map(Path, sys.argv[1:3])
step = sys.argv[3]
base = {
    "stock": Path("/tmp/tok-rc5-arm.lILtYRr1/stock"),
    "branch": stage / "combined-branch",
    "fine": stage / "combined-branch",
    "filter": stage / "filter-block",
    "no-splitmix": stage / "filter-block",
}
shutil.copytree(base.get(step, stage / "splitmix-filter"), dest)
if step not in ("stock", "branch"):
    finer_shards(Source(dest))
if step in ("crc", "hot", "carry", "no-hot", "no-crc", "no-splitmix"):
    candidate = Source(dest)
    if step not in ("no-crc", "no-splitmix"):
        crc_filter(candidate)
    if step in ("hot", "carry", "no-crc", "no-splitmix"):
        small_heap(candidate)
    if step in ("carry", "no-hot", "no-crc", "no-splitmix"):
        ascii_carry(candidate)
