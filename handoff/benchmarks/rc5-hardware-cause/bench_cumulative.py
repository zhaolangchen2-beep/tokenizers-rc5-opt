"""Benchmark cumulative RC5 variants with the same prompts and environment."""
import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


# (name, build, threads, shard enabled, SIMD enabled), in reporting order.
CONFIGS = [
    ("00-stock", "stock", 8, False, False),
    ("01-shard", "branch", 8, True, False),
    ("02-fine-smt", "fine", 16, True, False),
    ("03-simd", "fine", 16, True, True),
    ("04-filter", "filter", 16, True, True),
    ("05-splitmix", "splitmix", 16, True, True),
    ("06-crc", "crc", 16, True, True),
    ("07-hot", "hot", 16, True, True),
    ("08-carry", "carry", 16, True, True),
    ("02-control-fine-8", "fine", 8, True, False),
]


def worker(args):
    sys.path.insert(0, str(args.support))
    from bench_incremental9654 import short_rows
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer, tokenizers

    library = Path(tokenizers.__file__).resolve()
    assert library.is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
    assert os.sched_getscheduler(0) == os.SCHED_OTHER
    model, long_rows, reference = load_inputs(args.work)
    tok = Tokenizer.from_file(str(model)).compile()
    result = {}
    workloads = [("512k", long_rows), ("ascii", short_rows(args.block))]
    random.Random(730 + args.block).shuffle(workloads)
    for name, rows in workloads:
        rows = rows.copy()
        random.Random(59183 + args.block).shuffle(rows)
        for row in rows[:2]:
            tok.encode(row["prompt"], add_special_tokens=False)
        digest = hashlib.sha256()
        samples = {}
        for row in rows:
            start = time.perf_counter_ns()
            output = tok.encode(row["prompt"], add_special_tokens=False)
            samples[row["id"]] = time.perf_counter_ns() - start
            ids = array("I", output.ids).tobytes()
            if name == "512k" and ids != reference[row["id"]]:
                raise ValueError(f"ID mismatch: {row['id']}")
            digest.update(len(ids).to_bytes(8, "little"))
            digest.update(ids)
            del output
        result[name] = {"ns": samples, "ids": digest.hexdigest()}
    placement = {}
    if cpus := os.environ.get("HF_BENCH_WORKER_CPUS"):
        worker_cpus = cpus.split(",")[:int(os.environ["HF_BENCH_WORKERS"])]
        expected = {f"tk-encode-{i}": [int(cpu)] for i, cpu in enumerate(worker_cpus)}
        for task in Path("/proc/self/task").iterdir():
            name = (task / "comm").read_text().strip()
            if name.startswith("tk-encode-"):
                placement[name] = sorted(os.sched_getaffinity(int(task.name)))
        assert placement == expected
    print(json.dumps({"affinity": sorted(os.sched_getaffinity(0)), "samples": result,
                      "worker_placement": placement,
                      "elf_sha256": hashlib.sha256(library.read_bytes()).hexdigest()}))


def collect(args):
    arm = args.host == "arm"
    if arm:
        deploy = Path("/tmp/tok-rc5-sve2.Uci20nvR")
        sys.path.insert(0, str(deploy))
        import verify204 as guard
        assert hashlib.sha256((deploy / "verify204.py").read_bytes()).hexdigest() == (
            "ee433419f75fce16a51baf31f846a578aebdb846ce1bd202de954bcf70ec898f")
        assert "crc32" in Path("/proc/cpuinfo").read_text().split("Features", 1)[1].splitlines()[0].split()
        protected = guard.protected()
        work = deploy / "inputs"
        support = deploy / "bpe-pair-queue-20261202"
        python = "/usr/bin/python3.11"
    else:
        support = Path("/tmp/tok-rc5-bpe-exp.1nIJs2A3")
        work = Path("/home/tokenizer-opt-512k.MeGiVuXZ")
        python = str(work / "venv/bin/python")
    configs = [] if args.qwen_ab else (
        [c for c in CONFIGS if c[0] == "08-carry"] if args.ablation else CONFIGS.copy()
    )
    if args.qwen_ab:
        configs = [("00-current", "hot", 16, True, True)]
        configs.append(("01-qwen", "hot", 16, True, True))
    topology = {}
    waves = {}
    capacities = {}
    schedules = {}
    if args.topology:
        topology = {"00-unbound-16x48-qwen": (16, 48, False)}
        for choice in args.topology:
            fields = choice.split(":")
            workers, kib = map(int, fields[:2])
            pin = len(fields) == 2 or fields[2] != "unbound"
            placement = "pin" if pin else "unbound"
            topology[f"01-{placement}-{workers:02d}x{kib}-qwen"] = (workers, kib, pin)
        configs = [(name, "topology", 16, True, True) for name in topology]
        if args.neon_queue:
            name = "02-neon-16x32-qwen"
            topology[name] = (16, 32, True)
            configs.append((name, "neon", 16, True, True))
    if args.waves:
        configs = []
        for choice in args.waves:
            count, mode = choice.split(":")
            name = f"wave-{int(count):03d}-{mode}-qwen"
            waves[name] = (int(count), mode == "copy")
            topology[name] = (16, 32, arm)
            build_modes = ("han16", "align32", "lse", "compact", "prefetch4", "prefetch12",
                           "slotload", "neonmask", "neonalign", "dual", "dualp", "bitcheck",
                           "quotient", "qsimd", "qsve", "qfilter", "qmix", "qcrc",
                           "affine", "affinevec", "affinesve", "affinecrc", "affinecsve", "affinefour",
                           "reserved", "sortfour", "initmerge", "foldpack16", "foldpack8", "no512", "noavx")
            overlay = mode if mode in build_modes else "topology"
            if mode in ("cache1", "cache2", "cache4", "cache8", "cache16", "cache32", "cache64"):
                overlay = args.cache_build
                capacities[name] = int(mode.removeprefix("cache")) * 1024
            configs.append((name, overlay, 16, True, mode != "front512off"))
    if args.schedule:
        configs = []
        for choice in args.schedule:
            workers_text, mode = choice.split(":")
            workers = int(workers_text)
            if workers not in (8, 12, 16) or mode not in ("current", "rayon", "contiguous", "roundrobin", "paired", "atomic"):
                raise ValueError(f"Unsupported shard schedule {choice}")
            name = f"schedule-{workers:02d}-{mode}-qwen"
            waves[name] = (48, False)
            topology[name] = (workers, 32, mode != "current" or arm)
            schedules[name] = mode
            configs.append((name, "topology" if mode == "current" else "schedule", 16, True, True))
    for item in args.extra:
        name, build = item.split(":")
        configs.append((name, build, 16, True, name != "drop-simd"))
    for _, build, *_ in configs:
        if not (args.overlays / build / "overlay" / "tokenizers/tokenizers.abi3.so").is_file():
            raise ValueError(f"Missing overlay: {build}")
    completed = args.output.read_text().splitlines() if args.output.exists() else []
    for block in range(len(completed), args.blocks):
        ordered = configs.copy()
        random.Random(654932 + block).shuffle(ordered)
        results = {}
        attempts = 0
        for name, build, threads, shard, simd in ordered:
            while True:
                try:
                    if arm and (not results or attempts):
                        guard.ensure_window()
                    env = dict(os.environ, PYTHONPATH=str((args.overlays / build / "overlay").resolve()),
                               PYTHONNOUSERSITE="1", MALLOC_ARENA_MAX="2", OPENBLAS_NUM_THREADS="1",
                               OMP_NUM_THREADS="1", HF_PAR_BPE=str(int(shard)),
                               HF_PAR_QWEN=str(int(name.endswith("-qwen"))),
                               HF_PAR_BPE_TRACE=str(int(args.qwen_ab)),
                               HF_NFC_SIMD=str(int(simd)), HF_FUSED_SIMD=str(int(simd)))
                    if name in capacities:
                        env["HF_BENCH_BPE_CACHE_CAPACITY"] = str(capacities[name])
                    if build == "noavx":
                        env["GLIBC_TUNABLES"] = "glibc.cpu.hwcaps=-AVX,-AVX2,-AVX512F,-AVX512VL,-AVX512BW,-AVX512VBMI"
                    if name in schedules:
                        mode = schedules[name]
                        env["HF_BENCH_QWEN_SCHEDULE"] = "roundrobin" if mode == "paired" else mode
                    if name in topology:
                        workers, kib, pin = topology[name]
                        env["HF_BENCH_WORKERS"] = str(workers)
                        env["HF_BENCH_QWEN_KIB"] = str(kib)
                        if name in waves:
                            count, parallel_copy = waves[name]
                            env["HF_BENCH_QWEN_COUNT"] = str(count)
                            env["HF_BENCH_QWEN_COPY"] = str(int(parallel_copy))
                        if pin:
                            primary = list(guard.CPUS) if arm else list(range(80, 88))
                            siblings = (sorted(set(guard.WATCH_CPUS) - set(primary)) if arm
                                        else list(range(272, 280)))
                            order = primary + siblings
                            if schedules.get(name) == "paired":
                                pairs = list(zip(primary, siblings, strict=True))
                                for a, b in pairs:
                                    topology_dir = Path("/sys/devices/system/cpu")
                                    a_threads = topology_dir / f"cpu{a}/topology/thread_siblings_list"
                                    b_threads = topology_dir / f"cpu{b}/topology/thread_siblings_list"
                                    assert a_threads.read_text() == b_threads.read_text()
                                order = [cpu for pair in pairs for cpu in pair]
                            env["HF_BENCH_WORKER_CPUS"] = ",".join(map(str, order))
                    command = ["chrt", "--other", "0", python, str(Path(__file__).resolve()), "worker",
                               "--work", str(work), "--support", str(support), "--block", str(block)]
                    if arm:
                        cpus = sorted(guard.WATCH_CPUS) if threads == 16 else list(guard.CPUS)
                        stdout, stderr = guard.guarded(command, cpus, env, protected)
                    else:
                        cpus = [*range(80, 88), *(range(272, 280) if threads == 16 else ())]
                        process = subprocess.run(
                            ["numactl", "--physcpubind=" + ",".join(map(str, cpus)), "--membind=3", *command],
                            env=env, text=True, timeout=24, capture_output=True, check=True)
                        stdout, stderr = process.stdout, process.stderr
                    row = json.loads(stdout)
                    if args.qwen_ab:
                        row["bpe_shard_traces"] = stderr.count("PAR_BPE ")
                    assert row["affinity"] == cpus
                    results[name] = row
                    attempts = 0
                    break
                except RuntimeError as exc:
                    attempts += 1
                    if attempts >= 48 or not str(exc).startswith(("Foreign work", "Candidate cores or memory are busy",
                            "Host memory pressure rose", "Host memory headroom fell")):
                        raise
                    print("Discarded attempt", block, name, str(exc), flush=True)
                    time.sleep(4)
        for workload in ("512k", "ascii"):
            assert len({r["samples"][workload]["ids"] for r in results.values()}) == 1
        if arm:
            assert guard.protected() == protected
        with args.output.open("a") as stream:
            print(json.dumps({"block": block, "rows": results, "protected": len(protected) if arm else 0}), file=stream)
        print("Completed", block + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host", choices=("worker", "arm", "x86"))
    parser.add_argument("--block", type=int)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--support", type=Path)
    parser.add_argument("--overlays", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extra", action="append", default=[])
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--cache-build", default="cache")
    parser.add_argument("--schedule", action="append", default=[])
    parser.add_argument("--qwen-ab", action="store_true")
    parser.add_argument("--topology", action="append", default=[])
    parser.add_argument("--neon-queue", action="store_true")
    parser.add_argument("--waves", action="append", default=[])
    args = parser.parse_args()
    (worker if args.host == "worker" else collect)(args)
