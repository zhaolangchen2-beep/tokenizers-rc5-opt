"""Capture matched end-to-end and long-segment stage timings of the instrumented wheel."""
import argparse
import ast
import ctypes
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from array import array
from pathlib import Path


def capture(tok, row, ref):
    saved = os.dup(2)
    with tempfile.TemporaryFile() as trace:
        try:
            os.dup2(trace.fileno(), 2)
            start = time.monotonic_ns()
            encoding = tok.encode(row["prompt"], add_special_tokens=False)
            wall_ns = time.monotonic_ns() - start
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        trace.seek(0)
        events = trace.read().decode().splitlines()
    if array("I", encoding.ids).tobytes() != ref:
        raise ValueError(f"ID mismatch: {row['id']}")
    return {"request": row["id"], "wall_ns": wall_ns, "phases": parse_events(events)}


def parse_events(events):
    phases = []
    for line in events:
        if not line.startswith("PHASE "):
            continue
        _, kind, size, rest = line.split(" ", 3)
        rec = {"stage": kind, "bytes": int(size)}
        if kind == "pool":
            pool, concat, timeline = rest.split(" ", 2)
            rec.update(ns=int(pool), concat_ns=int(concat), shards=ast.literal_eval(timeline))
        else:
            rec["ns"] = int(rest)
        phases.append(rec)
    if not any(e["stage"] in ("serial", "pool") for e in phases):
        raise ValueError("Missing BPE phase trace")
    return phases


def warmed_window(tok, rows, reference):
    for row in rows:
        capture(tok, row, reference[row["id"]])
    results = []
    saved = os.dup(2)
    with tempfile.TemporaryFile() as trace:
        try:
            os.dup2(trace.fileno(), 2)
            for repeat in range(6):
                for row in rows:
                    os.write(2, b"BEGIN\n")
                    start = time.monotonic_ns()
                    output = tok.encode(row["prompt"], add_special_tokens=False)
                    del output
                    results.append({"request": row["id"], "repeat": repeat,
                                    "wall_ns": time.monotonic_ns() - start})
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        trace.seek(0)
        segments = trace.read().decode().split("BEGIN\n")[1:]
    for row, segment in zip(results, segments, strict=True):
        row["phases"] = parse_events(segment.splitlines())
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--inputs-script-dir", type=Path, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--warm-roi", action="store_true")
    p.add_argument("--sve-bytes", type=int, choices=(16, 32, 64))
    args = p.parse_args()
    sve_length = None
    if sys.platform == "linux" and os.uname().machine == "aarch64":
        libc = ctypes.CDLL(None, use_errno=True)
        # Linux UAPI PR_SVE_SET_VL and PR_SVE_GET_VL. Set before Rayon spawns workers.
        if args.sve_bytes and libc.prctl(50, args.sve_bytes, 0, 0, 0) < 0:
            raise OSError(ctypes.get_errno(), "PR_SVE_SET_VL")
        value = libc.prctl(51, 0, 0, 0, 0)
        if value < 0:
            raise OSError(ctypes.get_errno(), "PR_SVE_GET_VL")
        sve_length = value & 0xffff
    sys.path.insert(0, str(args.inputs_script_dir.resolve()))
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer, tokenizers
    elf = Path(tokenizers.__file__).resolve()
    if not elf.is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
        raise RuntimeError("Unexpected wheel")
    model, rows, reference = load_inputs(args.work)
    tok = Tokenizer.from_file(str(model)).compile()
    if args.warm_roi:
        results = warmed_window(tok, rows, reference)
    else:
        random.Random(51083 + args.round).shuffle(rows)
        capture(tok, rows[0], reference[rows[0]["id"]])
        results = [capture(tok, row, reference[row["id"]]) for row in rows]
    print(json.dumps({"round": args.round, "affinity": sorted(os.sched_getaffinity(0)),
                      "sve_bytes": sve_length,
                      "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(), "rows": results}))


if __name__ == "__main__":
    main()
