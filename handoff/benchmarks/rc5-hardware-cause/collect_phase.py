"""Run one verified five-request block at a time within the existing CPU reservations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("host", choices=("arm", "x86"))
p.add_argument("--output", type=Path, required=True)
p.add_argument("--rounds", type=int, default=6)
p.add_argument("--warm-roi", action="store_true")
p.add_argument("--frontend", choices=("both", "nfc", "qwen", "neither"), default="both")
p.add_argument("--lanes", type=int, choices=(1, 8, 16))
p.add_argument("--sve-bytes", type=int, choices=(16, 32, 64))
args = p.parse_args()
base = Path(__file__).resolve().parent
existing = [json.loads(line) for line in args.output.read_text().splitlines()] if args.output.exists() else []
completed = {(row["round"], len(row["affinity"])) for row in existing}
planned = {(block, count) for block in range(args.rounds) for count in ([args.lanes] if args.lanes else (1, 8, 16))}
if planned <= completed:
    sys.exit(0)
if args.host == "arm":
    deploy = Path("/tmp/tok-rc5-sve2.Uci20nvR")
    sys.path.insert(0, str(deploy))
    import verify204 as guard
    protected = guard.protected()
    guard.ensure_window()
    inputs_dir = deploy / "inputs"
    scripts = inputs_dir
    overlay = base / "phase-overlay"
    python = "/usr/bin/python3.11"
    cpus = {1: guard.CPUS[:1], 8: guard.CPUS, 16: sorted(guard.WATCH_CPUS)}
else:
    inputs_dir = Path("/home/tokenizer-opt-512k.MeGiVuXZ")
    scripts = base.parent
    overlay = base / "overlay"
    python = str(inputs_dir / "venv/bin/python")
    cpus = {1: [80], 8: range(80, 88), 16: [*range(80, 88), *range(272, 280)]}
with args.output.open("a") as output:
    for block in range(args.rounds):
        order = [1, 8, 16] if block % 2 == 0 else [16, 8, 1]
        if args.lanes:
            order = [args.lanes]
        for count in order:
            if (block, count) in completed:
                continue
            env = dict(os.environ, MALLOC_ARENA_MAX="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       PYTHONNOUSERSITE="1", HF_PAR_BPE=str(int(count > 1)),
                       HF_FUSED_SIMD=str(int(args.frontend in ("qwen", "both"))),
                       HF_NFC_SIMD=str(int(args.frontend in ("nfc", "both"))), PYTHONPATH=str(overlay))
            cmd = [python, str(base / "phase_worker.py"), "--work", str(inputs_dir),
                   "--inputs-script-dir", str(scripts), "--round", str(block)]
            if args.warm_roi:
                cmd.append("--warm-roi")
            if args.sve_bytes:
                cmd.extend(["--sve-bytes", str(args.sve_bytes)])
            if args.host == "arm":
                stdout, _ = guard.guarded(cmd, cpus[count], env, protected)
            else:
                cpu_set = ",".join(str(i) for i in cpus[count])
                stdout = subprocess.check_output(["chrt", "--idle", "0", "numactl",
                           f"--physcpubind={cpu_set}", "--membind=3", *cmd], env=env, text=True)
            row = json.loads(stdout)
            if row["affinity"] != list(cpus[count]) or len(row["rows"]) != (30 if args.warm_roi else 5):
                raise ValueError("Incomplete block or incorrect CPU placement")
            output.write(stdout.strip() + "\n")
            output.flush()
            print(count, block + 1, flush=True)
if args.host == "arm" and guard.protected() != protected:
    raise RuntimeError("Protected containers changed")
