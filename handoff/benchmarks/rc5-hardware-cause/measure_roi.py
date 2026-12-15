"""Measure the encode-only window with child-inherited, FIFO-gated perf counters."""

import argparse
from array import array
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def worker(args):
    sys.path.insert(0, str(args.support.resolve()))
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer, tokenizers

    library = Path(tokenizers.__file__).resolve()
    if not library.is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
        raise ValueError(f"Unexpected extension location {library}")
    model, rows, reference = load_inputs(args.work)
    tok = Tokenizer.from_file(str(model)).compile()
    for row in rows:
        output = tok.encode(row["prompt"], add_special_tokens=False)
        if array("I", output.ids).tobytes() != reference[row["id"]]:
            raise ValueError("Warmup ID mismatch")
        del output
    gc.collect()
    gc.disable()
    affinity = sorted(os.sched_getaffinity(0))
    names = [p.read_text().strip() for p in Path("/proc/self/task").glob("*/comm")]
    wall = []
    cpu = []
    ctl = os.open(args.control, os.O_WRONLY)
    ack = os.open(args.ack, os.O_RDONLY)

    def gate(command):
        os.write(ctl, command)
        if not os.read(ack, 64).startswith(b"ack"):
            raise RuntimeError("Missing perf acknowledgement")

    cppc = Path(f"/sys/devices/system/cpu/cpu{affinity[0]}/acpi_cppc")
    cppc_static = {p: (cppc / p).read_text().strip() for p in
                   ("nominal_freq", "nominal_perf", "reference_perf") if (cppc / p).exists()}
    feedback = cppc / "feedback_ctrs"
    before = feedback.read_text().strip() if feedback.exists() else None
    gate(b"enable\n")
    usage0 = resource.getrusage(resource.RUSAGE_SELF)
    start_cpu = time.process_time_ns()
    start_wall = time.perf_counter_ns()
    for _ in range(args.repeats):
        for row in rows:
            t = time.perf_counter_ns()
            c = time.process_time_ns()
            output = tok.encode(row["prompt"], add_special_tokens=False)
            del output
            cpu.append(time.process_time_ns() - c)
            wall.append(time.perf_counter_ns() - t)
    elapsed = time.perf_counter_ns() - start_wall
    cpu_elapsed = time.process_time_ns() - start_cpu
    usage1 = resource.getrusage(resource.RUSAGE_SELF)
    gate(b"disable\n")
    after = feedback.read_text().strip() if feedback.exists() else None
    os.close(ctl)
    os.close(ack)
    with library.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(json.dumps(dict(
        affinity=affinity, worker_names=names, scheduler=os.sched_getscheduler(0),
        cppc_static=cppc_static, cppc_before=before, cppc_after=after,
        library_sha256=digest, requests=[r["id"] for r in rows], verified_ids=len(rows)*524288,
        repeats=args.repeats, tokens=args.repeats*len(rows)*524288, wall_ns=elapsed,
        cpu_ns=cpu_elapsed, user_ns=round(1e9*(usage1.ru_utime-usage0.ru_utime)),
        sys_ns=round(1e9*(usage1.ru_stime-usage0.ru_stime)),
        involuntary_switches=usage1.ru_nivcsw-usage0.ru_nivcsw,
        voluntary_switches=usage1.ru_nvcsw-usage0.ru_nvcsw,
        request_wall_ns=wall, request_cpu_ns=cpu,
    )))


def collect(args):
    if args.output.exists():
        raise ValueError(f"Already exists: {args.output}")
    if args.samples and args.samples.exists():
        raise ValueError(f"Already exists: {args.samples}")
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp)
        ctl, ack = root / "control", root / "ack"
        for path in (ctl, ack):
            os.mkfifo(path, 0o600)
        fds = [os.open(path, os.O_RDWR | os.O_NONBLOCK) for path in (ctl, ack)]
        raw = root / "perf.csv"
        try:
            gate = ["--delay=-1", f"--control=fifo:{ctl},{ack}"]
            worker_command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--control", str(ctl),
                              "--ack", str(ack), "--work", str(args.work), "--support", str(args.support),
                              "--repeats", str(args.repeats)]
            sample_path = root / "perf.data"
            if args.samples:
                command = ["perf", "record", *gate, "-e", "cycles:u", "-F", "997", "-o", str(sample_path)]
            else:
                command = ["perf", "stat", *gate, "--no-big-num", "-x", ";", "-o", str(raw), "-e", args.events]
            command += ["--", *worker_command]
            row = json.loads(subprocess.check_output(command, text=True))
        finally:
            for fd in fds:
                os.close(fd)
        if args.samples:
            sample_path.rename(args.samples)
        else:
            row["perf_raw"] = raw.read_text()
            row["perf"] = {}
            for cols in csv.reader(row["perf_raw"].splitlines(), delimiter=";"):
                if len(cols) < 5:
                    continue
                if float(cols[4]) < 99.9:
                    raise RuntimeError(f"Multiplexed event: {cols}")
                row["perf"][cols[2]] = int(cols[0])
            if len(row["perf"]) != len(args.events.strip("{}").split(",")):
                raise ValueError(f"Missing counters: {row['perf_raw']}")
        draft = root / "result.json"
        draft.write_text(json.dumps(row, indent=2) + "\n")
        draft.rename(args.output)
    print(args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--support", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--events", default="{cycles:u,instructions:u,branches:u,branch-misses:u}")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--control")
    parser.add_argument("--ack")
    args = parser.parse_args()
    (worker if args.worker else collect)(args)
