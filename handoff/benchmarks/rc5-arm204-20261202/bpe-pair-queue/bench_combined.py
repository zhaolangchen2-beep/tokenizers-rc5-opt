"""Benchmark the combined RC5 candidate on x86-64 or with the existing 204 guard."""

import argparse
from array import array
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns

from bench_incremental9654 import load_inputs, short_rows


def worker(args):
    if numpy_site := os.environ.get("RC5_BENCH_NUMPY_SITE"):
        sys.path.append(numpy_site)
    import numpy as np
    from tokenizers import Tokenizer, tokenizers

    if not Path(tokenizers.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
        raise ValueError("Unexpected tokenizer library")
    model, rows, reference = load_inputs(args.work)
    if args.short:
        rows, reference = short_rows(args.block), {}
    rng = random.Random(60071 + args.block)
    rng.shuffle(rows)
    tok = Tokenizer.from_file(str(model)).compile()
    modes = ["encode"] if args.short else ["encode", "list", "numpy"]
    explicit = args.case != "stock"

    def encode(prompt, mode):
        if mode == "encode":
            return tok.encode(prompt, add_special_tokens=False)
        if explicit:
            return tok.encode(prompt, add_special_tokens=False, output=mode)
        enc = tok.encode(prompt, add_special_tokens=False)
        return enc.ids if mode == "list" else np.from_dlpack(enc.ids_dlpack)

    for mode in modes:
        encode(rows[0]["prompt"], mode)
    digests = {mode: sha256() for mode in modes}
    measurements = {mode: [] for mode in modes}
    for row in rows:
        order = modes.copy()
        rng.shuffle(order)
        for mode in order:
            start = perf_counter_ns()
            output = encode(row["prompt"], mode)
            elapsed = perf_counter_ns() - start
            if mode == "numpy":
                if output.dtype != np.int64:
                    raise ValueError("Expected int64 NumPy output")
                ids = output.astype("<u4").tobytes()
            else:
                ids = array("I", output.ids if mode == "encode" else output).tobytes()
            if row["id"] in reference and ids != reference[row["id"]]:
                raise ValueError(f"ID mismatch on {mode}: {row['id']}")
            digests[mode].update(len(ids).to_bytes(8, "little"))
            digests[mode].update(ids)
            measurements[mode].append({"request": row["id"], "wall_ns": elapsed})
    proof = {mode: digest.hexdigest() for mode, digest in digests.items()}
    if len(set(proof.values())) != 1:
        raise ValueError("Output IDs differ between modes")
    with open(tokenizers.__file__, "rb") as handle:
        elf = file_digest(handle, "sha256").hexdigest()
    print(json.dumps({"case": args.case, "measurements": measurements, "digests": proof,
                      "affinity": sorted(os.sched_getaffinity(0)), "elf_sha256": elf,
                      "numpy": np.__version__}))


def collect(args):
    guarded = None
    if args.guarded:
        sys.path.insert(0, str(args.work.parent))
        import verify204 as guard

        before = guard.protected()
        print("204 idle check", guard.ensure_window(), flush=True)
        cpus = guard.CPUS[:args.cores]
        def guarded(command, env, case):
            affinity = tuple(sorted(guard.WATCH_CPUS)) if case in args.smt_case else cpus
            return guard.guarded(command, affinity, env, before)[0]

    overlays = dict(item.split("=", 1) for item in args.overlay)
    completed = len(args.output.read_text().splitlines()) if args.output.exists() else 0
    with args.output.open("a", encoding="utf-8") as handle:
        for block in range(completed, args.blocks):
            arms = list(overlays)
            random.Random(15344 + block).shuffle(arms)
            rows = []
            for case in arms:
                env = dict(os.environ, PYTHONPATH=overlays[case], PYTHONNOUSERSITE="1",
                           PYTHONDONTWRITEBYTECODE="1", HF_FUSED_SIMD="1", HF_NFC_SIMD="1",
                           HF_PAR_BPE=str(int(args.cores > 1 and case != "stock")))
                command = [sys.executable, __file__, "worker", "--work", str(args.work),
                           "--case", case, "--block", str(block)]
                if args.short:
                    command.append("--short")
                out = guarded(command, env, case) if guarded else subprocess.check_output(
                    command, env=env, text=True, timeout=35)
                rows.append(json.loads(out))
            if any(row["digests"] != rows[0]["digests"] for row in rows):
                raise ValueError("ID digests differ between builds")
            handle.write(json.dumps(rows) + "\n")
            handle.flush()
            print(f"{args.output.stem} {block + 1}/{args.blocks}", flush=True)
    if guarded and before != guard.protected():
        raise RuntimeError("Protected containers changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("worker", "collect"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--overlay", action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--smt-case", action="append", default=[],
                        help="Use both siblings of the eight guarded Arm cores for this arm")
    args = parser.parse_args()
    if args.smt_case and (args.mode != "collect" or not args.guarded or args.cores != 8):
        parser.error("--smt-case requires guarded collection with eight physical cores")
    if set(args.smt_case) - {item.split("=", 1)[0] for item in args.overlay}:
        parser.error("--smt-case must refer to an overlay")
    (worker if args.mode == "worker" else collect)(args)
