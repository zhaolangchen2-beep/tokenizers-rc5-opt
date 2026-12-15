"""Compare native Encoding latency on the original five 512K requests."""
import argparse
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns, process_time_ns, sleep


def worker(case, block, inputs):
    sys.path.insert(0, str(inputs))
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer, tokenizers

    library = Path(tokenizers.__file__).resolve()
    assert library.is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
    if case.startswith("main-"):
        from tokenizers import get_max_threads, set_max_threads

        threads = int(case.split("-")[1])
        set_max_threads(threads)
        assert get_max_threads() == threads

    model, rows, expected = load_inputs(inputs)
    tokenizer = Tokenizer.from_file(str(model)).compile()
    random.Random(59183 + block).shuffle(rows)
    for row in rows[:2]:
        tokenizer.encode(row["prompt"], add_special_tokens=False)

    results = {}
    for row in rows:
        cpu_started = process_time_ns()
        started = perf_counter_ns()
        output = tokenizer.encode(row["prompt"], add_special_tokens=False)
        elapsed = perf_counter_ns() - started
        cpu_elapsed = process_time_ns() - cpu_started
        ids = array("I", output.ids).tobytes()
        results[row["id"]] = {
            "ns": elapsed,
            "cpu_ns": cpu_elapsed,
            "tokens": len(ids) // 4,
            "ids_match": ids == expected[row["id"]],
            "ids_sha256": sha256(ids).hexdigest(),
        }
        del output
    print(json.dumps({"elf_sha256": sha256(library.read_bytes()).hexdigest(), "samples": results}))


def collect(args):
    arm = args.host == "arm"
    if arm:
        sys.path.insert(0, str(args.guard))
        import verify204 as guard

        protected = guard.protected()
        print(f"Protected containers: {len(protected)}", flush=True)
        cpus = sorted(guard.WATCH_CPUS)
    else:
        cpus = list(range(80, 88)) + list(range(272, 280))

    cases = {
        "main-1": args.upstream,
        "main-16": args.upstream,
        "rc5-stock": args.stock,
        "rc5-optimized": args.optimized,
    }
    if any(not (path / "tokenizers/tokenizers.abi3.so").is_file() for path in cases.values()):
        raise ValueError("an expected overlay is missing")
    with args.output.open("x", encoding="utf-8") as output:
        for block in range(args.rounds):
            ordered = list(cases)
            random.Random(26021 + block).shuffle(ordered)
            matrix = {}
            for case in ordered:
                optimized = case == "rc5-optimized"
                enabled = "1" if optimized else "0"
                env = dict(os.environ, PYTHONPATH=str(cases[case].resolve()), PYTHONNOUSERSITE="1",
                           PYTHONDONTWRITEBYTECODE="1", MALLOC_ARENA_MAX="2", OMP_NUM_THREADS="1",
                           HF_PAR_BPE=enabled, HF_PAR_QWEN=enabled, HF_FUSED_SIMD=enabled,
                           HF_NFC_SIMD=enabled, HF_PAR_BPE_TRACE="0")
                if optimized:
                    env.update(HF_BENCH_BPE_CACHE_CAPACITY="1024", HF_BENCH_WORKERS="16",
                               HF_BENCH_QWEN_KIB="32", HF_BENCH_QWEN_COUNT="48", HF_BENCH_QWEN_COPY="0")
                    if arm:
                        ordered_cpus = list(guard.CPUS) + sorted(set(cpus) - set(guard.CPUS))
                        env["HF_BENCH_WORKER_CPUS"] = ",".join(map(str, ordered_cpus))
                command = ["/usr/bin/python3.11", str(Path(__file__).resolve()), "worker",
                           case, str(block), str(args.inputs)]
                if arm:
                    for attempt in range(32):
                        try:
                            if not matrix or attempt:
                                guard.ensure_window()
                            payload, _ = guard.guarded(["chrt", "--other", "0", *command], cpus, env, protected)
                            break
                        except RuntimeError as error:
                            if attempt == 31 or not str(error).startswith((
                                "Foreign work", "Candidate cores or memory are busy",
                                "Host memory pressure rose", "Host memory headroom fell",
                            )):
                                raise
                            print(f"Skipped round {block + 1}, {case}: {error}", flush=True)
                            sleep(4)
                else:
                    payload = subprocess.run(
                        ["numactl", "--physcpubind=80-87,272-279", "--membind=3", *command],
                        env=env, check=True, capture_output=True, text=True, timeout=24,
                    ).stdout
                matrix[case] = json.loads(payload)
            mismatches = {case: sum(not sample["ids_match"] for sample in result["samples"].values())
                          for case, result in matrix.items()}
            print(json.dumps({"block": block, "rows": matrix}), file=output, flush=True)
            print(f"Completed {block + 1}/{args.rounds}, ID mismatches {mismatches}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("host", choices=("x86", "arm"))
        for path in ("inputs", "upstream", "stock", "optimized", "output"):
            parser.add_argument(path, type=Path)
        parser.add_argument("--guard", type=Path)
        parser.add_argument("--rounds", type=int, default=12)
        args = parser.parse_args()
        if args.host == "arm" and not args.guard:
            parser.error("--guard is required on 204")
        collect(args)
