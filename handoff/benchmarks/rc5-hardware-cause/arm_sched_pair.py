"""Compare scheduler policies inside the existing 204 safety boundary."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

root = Path("/tmp/tok-rc5-sve2.Uci20nvR")
bench = root / "bpe-pair-queue-20261202"
sys.path.insert(0, str(root))
import verify204 as guard

if __name__ == "__main__":
    if hashlib.sha256((root / "verify204.py").read_bytes()).hexdigest() != "ee433419f75fce16a51baf31f846a578aebdb846ce1bd202de954bcf70ec898f":
        raise RuntimeError("Unexpected guard")
    cpus = sorted(guard.WATCH_CPUS)
    base = guard.protected()
    env = dict(os.environ, PYTHONPATH=str(bench / "overlay/arm-crc-finer"),
               PYTHONNOUSERSITE="1", MALLOC_ARENA_MAX="2", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", RC5_BENCH_NUMPY_SITE="/usr/local/lib64/python3.11/site-packages",
               HF_FUSED_SIMD="1", HF_NFC_SIMD="1", HF_PAR_BPE="1")
    policy_check = """import os,sys,runpy
policy=int(sys.argv.pop(1))
assert os.sched_getscheduler(0)==policy
sys.argv=sys.argv[1:]
sys.path.insert(0,os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0],run_name='__main__')"""
    result = Path("arm-sched-pairs.jsonl")
    start = len(result.read_text().splitlines()) if result.exists() else 0
    for block in range(start, 12):
        while True:
            try:
                guard.ensure_window()
                rows = {}
                for mode in (("idle", "normal") if block % 2 == 0 else ("normal", "idle")):
                    policy = os.SCHED_IDLE if mode == "idle" else os.SCHED_OTHER
                    cmd = ["chrt", "--idle" if mode == "idle" else "--other", "0",
                           sys.executable, "-c", policy_check, str(policy), str(bench / "bench_combined.py"),
                           "worker", "--work", str(root / "inputs"), "--case", "arm-crc-finer",
                           "--block", str(block)]
                    stdout, _ = guard.guarded(cmd, cpus, env, base)
                    rows[mode] = json.loads(stdout)
                    assert rows[mode]["affinity"] == cpus
                assert rows["idle"]["digests"] == rows["normal"]["digests"]
                assert rows["idle"]["elf_sha256"] == rows["normal"]["elf_sha256"]
                assert guard.protected() == base
                break
            except RuntimeError as exc:
                if not str(exc).startswith(("Foreign work", "Candidate cores or memory are busy")):
                    raise
                print("Discarded", block, str(exc), flush=True)
                time.sleep(5)
        with result.open("a") as out:
            print(json.dumps(dict(block=block, rows=rows, protected=len(base))), file=out)
        print("Completed", block + 1, flush=True)
