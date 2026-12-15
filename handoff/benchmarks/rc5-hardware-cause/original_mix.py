"""Run the original three-output worker verbatim and correlate phase logs with its RNG."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from phase_worker import parse_events


def decode_worker(script, python, inputs, env, block):
    command = [python, str(script), "worker", "--case", "combined-bpe", "--work", str(inputs),
               "--block", str(block)]
    if args.host == "arm":
        if args.arm_normal:
            check = ("import os,sys,runpy; assert os.sched_getscheduler(0)==os.SCHED_OTHER;"
                     "sys.argv=sys.argv[1:];sys.path.insert(0,os.path.dirname(sys.argv[0]));"
                     "runpy.run_path(sys.argv[0],run_name='__main__')")
            command = ["chrt", "--other", "0", python, "-c", check, *command[1:]]
        stdout, stderr = guard.guarded(command, sorted(guard.WATCH_CPUS), env, protected)
    else:
        cpu = "80-87,272-279"
        if args.x86_launch == "original":
            launch = ["taskset", "-c", cpu]
        else:
            launch = ["numactl", f"--physcpubind={cpu}", "--membind=3"]
            if args.x86_launch == "idle":
                launch = ["chrt", "--idle", "0", *launch]
        process = subprocess.run([*launch, *command], env=env, text=True, check=True,
                                 capture_output=True)
        stdout, stderr = process.stdout, process.stderr
    proof = json.loads(stdout)
    if args.plain:
        if stderr.strip() or len(proof["affinity"]) != 16:
            raise ValueError("Unexpected trace output or affinity")
        return dict(round=block, original=proof)
    groups = []
    for line in stderr.splitlines():
        if line.startswith("PHASE norm "):
            groups.append([])
        if line.startswith("PHASE "):
            groups[-1].append(line)
    if len(groups) != 18 or len(proof["affinity"]) != 16:
        raise ValueError("Unexpected plan or affinity")
    rng = random.Random(60071 + block)
    positions = list(range(5))
    rng.shuffle(positions)  # consume the same shuffle as the worker
    stages = []
    index = 3  # original worker warmed one request in each output mode
    previous = "none"
    for i in range(5):
        order = ["encode", "list", "numpy"]
        rng.shuffle(order)
        for mode in order:
            measurement = proof["measurements"][mode][i]
            if mode == "encode":
                stages.append(dict(request=measurement["request"], previous=previous, wall_ns=measurement["wall_ns"],
                                   phases=parse_events(groups[index])))
            previous = mode
            index += 1
    return dict(round=block, affinity=proof["affinity"], rows=stages, original=proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("host", choices=("arm", "x86"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--arm-normal", action="store_true")
    p.add_argument("--release-control", action="store_true")
    p.add_argument("--x86-launch", choices=("idle", "normal", "original"), default="idle")
    p.add_argument("--rounds", type=int, default=12)
    args = p.parse_args()
    base = Path(__file__).resolve().parent
    if args.host == "arm":
        deploy = base.parent
        sys.path.insert(0, str(deploy))
        import verify204 as guard
        protected = guard.protected()
        guard.ensure_window()
        inputs = deploy / "inputs"
        overlay = base / "fastest-overlay"
        if args.plain:
            overlay = deploy / "bpe-pair-queue-20261202/overlay/arm-crc-finer"
        script = deploy / "bpe-pair-queue-20261202/bench_combined.py"
        python = "/usr/bin/python3.11"
    else:
        inputs = Path("/home/tokenizer-opt-512k.MeGiVuXZ")
        overlay = base / "overlay"
        if args.plain:
            overlay = base.parent / "incremental-overlays/combined-bpe"
        script = base.parent / "bench_combined.py"
        python = str(inputs / "venv/bin/python")
    if args.release_control:
        script = base / "release-control" / "bench_release_control.py"
    env = dict(os.environ, PYTHONPATH=str(overlay), PYTHONNOUSERSITE="1", MALLOC_ARENA_MAX="2",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", HF_FUSED_SIMD="1", HF_NFC_SIMD="1",
               HF_PAR_BPE="1")
    if args.host == "arm":
        env["RC5_BENCH_NUMPY_SITE"] = "/usr/local/lib64/python3.11/site-packages"
    done = len(args.output.read_text().splitlines()) if args.output.exists() else 0
    with args.output.open("a") as f:
        for block in range(done, args.rounds):
            result = decode_worker(script, python, inputs, env, block)
            print(json.dumps(result), file=f, flush=True)
    if args.host == "arm" and guard.protected() != protected:
        raise RuntimeError("Protected container status changed")
