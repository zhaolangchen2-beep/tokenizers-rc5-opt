"""Collect gated, per-process perf data on the 204 RC5 workload."""

import argparse
from array import array
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns


DEPLOY = Path("/tmp/tok-rc5-sve2.Uci20nvR")
GROUPS = {
    "tlb": "{cycles:u,instructions:u,armv8_pmuv3_0/l1d_tlb/u,armv8_pmuv3_0/l1d_tlb_refill/u,armv8_pmuv3_0/l2d_tlb_refill/u,armv8_pmuv3_0/dtlb_walk/u}",
    "cache": "{cycles:u,instructions:u,armv8_pmuv3_0/l1d_cache_refill/u,armv8_pmuv3_0/l2d_cache_refill/u,armv8_pmuv3_0/stall_backend_mem/u,branch-misses:u}",
}


def params(variant, cores, instrumented=False):
    overlay = DEPLOY / ("overlay-symbols" if instrumented else f"overlay/{variant}")
    return dict(
        os.environ,
        PYTHONPATH=str(overlay),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_PAR_BPE=str(int(variant == "candidate" and cores > 1)),
        HF_NFC_SIMD=str(int(variant == "candidate")),
        HF_FUSED_SIMD=str(int(variant == "candidate")),
        HF_PAR_BPE_TRACE="0",
        HF_NFC_TRACE="0",
        HF_FUSED_TRACE="0",
    )


def worker(args):
    sys.path.insert(0, str(DEPLOY / "inputs"))
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer, tokenizers

    model, rows, expected = load_inputs(DEPLOY / "inputs")
    tok = Tokenizer.from_file(str(model)).compile()
    encodings = [
        (row, tok.encode(row["prompt"], add_special_tokens=False)) for row in rows
    ]
    for row, encoding in encodings:
        if array("I", encoding.ids).tobytes() != expected[row["id"]]:
            raise ValueError(f"Reference mismatch before profiling: {row['id']}")
    gc.collect()
    gc.disable()
    timings = []
    if args.control:
        ctl = os.open(args.control, os.O_WRONLY)
        ack = os.open(args.ack, os.O_RDONLY)
        os.write(ctl, b"enable\n")
        if not os.read(ack, 64).startswith(b"ack"):
            raise RuntimeError("perf did not acknowledge enable")
    try:
        for _ in range(args.repeats):
            start = perf_counter_ns()
            if args.phase == "ids":
                for _, encoding in encodings:
                    ids = encoding.ids
                    if len(ids) != 524288:
                        raise ValueError("Unexpected ID count")
                    del ids
            else:
                for row in rows:
                    encoding = tok.encode(row["prompt"], add_special_tokens=False)
                    if args.phase == "full":
                        ids = encoding.ids
                        if len(ids) != 524288:
                            raise ValueError("Unexpected ID count")
                        del ids
                    del encoding
            timings.append(perf_counter_ns() - start)
    finally:
        if args.control:
            os.write(ctl, b"disable\n")
            if not os.read(ack, 64).startswith(b"ack"):
                raise RuntimeError("perf did not acknowledge disable")
            os.close(ctl)
            os.close(ack)
    print(json.dumps({
        "phase": args.phase, "repeats": args.repeats, "cases": len(rows),
        "tokens": args.repeats * len(rows) * 524288, "full_ids_checked_before_roi": len(rows),
        "affinity": sorted(os.sched_getaffinity(0)), "library": tokenizers.__file__,
        "block_durations_ns": timings,
    }))


@contextmanager
def control_pair(root, stem):
    control, ack = (root / f"{stem}.{name}.fifo" for name in ("control", "ack"))
    os.mkfifo(control, 0o600)
    os.mkfifo(ack, 0o600)
    fds = [os.open(path, os.O_RDWR | os.O_NONBLOCK) for path in (control, ack)]
    try:
        yield control, ack
    finally:
        for fd in fds:
            os.close(fd)
        control.unlink()
        ack.unlink()


def collect(args):
    sys.path.insert(0, str(DEPLOY))
    import verify204 as guard

    root = args.output.resolve()
    root.mkdir(exist_ok=True)
    baseline = guard.protected()
    busy = guard.ensure_window()
    (root / f"{args.mode}-cinderx-before.txt").write_text("\n".join(baseline) + "\n")
    (root / f"{args.mode}-preflight.json").write_text(json.dumps(busy) + "\n")
    if args.mode == "stat":
        cases = [
            (variant, cores, phase, group)
            for variant, cores, phase in (
                ("stock", 1, "encode"), ("candidate", 1, "encode"),
                ("candidate", 8, "encode"), ("candidate", 8, "ids"),
            )
            for group in GROUPS
        ]
    else:
        cases = [
            ("candidate", 1, "encode", "cycles"), ("candidate", 8, "encode", "cycles"),
            ("candidate", 8, "ids", "cycles"), ("candidate", 8, "full", "cycles"),
        ]
    try:
        for variant, cores, phase, group in cases:
            stem = f"{args.mode}-{variant}-{cores}c-{phase}-{group}"
            with control_pair(root, stem) as (ctl, ack):
                control = f"--control=fifo:{ctl},{ack}"
                if args.mode == "stat":
                    perf = [
                        "perf", "stat", "--delay=-1", control, "--no-big-num", "-x", ";",
                        "-o", str(root / f"{stem}.csv"), "-e", GROUPS[group],
                    ]
                    repeats = 8 if phase != "ids" else 32
                else:
                    perf = [
                        "perf", "record", "--delay=-1", control, "-e", "cycles:u", "-c", "4000000",
                        "--call-graph", "dwarf,8192", "-m", "64", "-o", str(root / f"{stem}.data"),
                    ]
                    repeats = 18 if phase != "ids" else 64
                call = [
                    *perf, "--", sys.executable, str(Path(__file__).resolve()), "worker", phase,
                    "--repeats", repeats, "--control", str(ctl), "--ack", str(ack),
                ]
                stdout, stderr = guard.guarded(
                    call, guard.CPUS[:cores], params(variant, cores, args.mode == "record"), baseline,
                )
                data = json.loads(stdout)
                (root / f"{stem}.json").write_text(json.dumps(data, indent=2) + "\n")
                (root / f"{stem}.log").write_text(stderr)
                print(f"{stem} {data['tokens']} tokens", flush=True)
    finally:
        after = guard.protected()
        (root / f"{args.mode}-cinderx-after.txt").write_text("\n".join(after) + "\n")
        if after != baseline:
            raise RuntimeError("CinderX container state changed")


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    driver = subs.add_parser("collect")
    driver.add_argument("mode", choices=("record", "stat"))
    driver.add_argument("output", type=Path)
    job = subs.add_parser("worker")
    job.add_argument("phase", choices=("encode", "ids", "full"))
    job.add_argument("--repeats", type=int, required=True)
    job.add_argument("--control", type=Path)
    job.add_argument("--ack", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        collect(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
