"""Run under numactl with one logical CPU per physical core and bound memory."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from array import array
from time import perf_counter_ns

HASHES = (
    "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "093e667ac1c62ae4a2074b77338f80154aafdd89bebb276690fd6b515ce8f940",
    "46813975dcbe2cc361f902e9da927e30952cfc20892a6faa57053d128b3a25ca",
)


def cpu_order():
    groups = {}
    cores = set()
    for cpu in sorted(os.sched_getaffinity(0)):
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        cores.add((root / "topology/thread_siblings_list").read_text())
        group = (root / "cache/index3/shared_cpu_list").read_text()
        groups.setdefault(group, []).append(cpu)
    if len(cores) != 48 or sorted(map(len, groups.values())) != [8] * 6:
        raise ValueError("Bind exactly 48 physical cores, one CPU per core, 8 per L3")
    return [cpu for row in zip(*groups.values()) for cpu in row]


def worker(pkg, data, block):
    sys.path.insert(0, str(pkg))
    from tokenizers import Tokenizer, tokenizers
    if not Path(tokenizers.__file__).resolve().is_relative_to(pkg):
        raise RuntimeError("Unexpected Python extension")
    case = data / "four_classics/inference_prompts"
    model = data / "model/tokenizer.json"
    prompts, refs = case / "prompts-512k.jsonl", case / "refs-512k.ids.gz"
    for path, sha in zip((model, prompts, refs), HASHES):
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Input hash mismatch: {path.name}")
    rows = [json.loads(line) for line in prompts.read_text("utf8").splitlines()]
    payload = gzip.decompress(refs.read_bytes())
    size = 524288 * 4
    if len(rows) != 5 or len(payload) != 5 * size or sys.byteorder != "little":
        raise ValueError("Expected five little-endian 512K ID arrays")
    expected = {r["id"]: payload[i*size:(i+1)*size] for i, r in enumerate(rows)}
    tokenizer = Tokenizer.from_file(str(model)).compile()
    random.Random(59183 + block).shuffle(rows)
    for row in rows[:2]:
        tokenizer.encode(row["prompt"], add_special_tokens=False)
    os.sched_setaffinity(0, {int(os.environ["MAIN_CPU"])})
    times = []
    for row in rows:
        start = perf_counter_ns()
        result = tokenizer.encode(row["prompt"], add_special_tokens=False)
        times.append(perf_counter_ns() - start)
        if array("I", result.ids).tobytes() != expected[row["id"]]:
            raise RuntimeError("ID mismatch")
        del result
    actual = {}
    for task in Path("/proc/self/task").iterdir():
        name = (task / "comm").read_text().strip()
        if name.startswith("tk-encode-"):
            actual[int(name.split("-")[-1])] = os.sched_getaffinity(int(task.name))
    cpus = map(int, os.environ["HF_BENCH_WORKER_CPUS"].split(","))
    if actual != {i: {cpu} for i, cpu in enumerate(cpus)}:
        raise RuntimeError("Worker affinity mismatch")
    print(json.dumps(times))


def run(pkg, data, rounds, first):
    order = cpu_order()
    env = dict(os.environ, PYTHONNOUSERSITE="1", MALLOC_ARENA_MAX="48",
               OMP_NUM_THREADS="1", HF_PAR_BPE="1", HF_PAR_EARLY_SPLIT="1",
               HF_FUSED_SIMD="1", HF_NFC_SIMD="1", HF_PAR_BPE_TRACE="0",
               HF_BENCH_BPE_CACHE_CAPACITY="1024", HF_BENCH_WORKERS="47",
               HF_BENCH_QWEN_KIB="32", HF_BENCH_QWEN_COUNT="336",
               HF_BENCH_QWEN_COPY="0", HAN_GATE="16", WORD_LIMIT="6",
               HF_BENCH_WORKER_CPUS=",".join(map(str, order[:-1])), MAIN_CPU=str(order[-1]))
    times = []
    for block in range(first, first + rounds):
        cmd = [sys.executable, "-B", __file__, "--worker", pkg, data, str(block)]
        values = json.loads(subprocess.check_output(cmd, env=env))
        times.extend(values)
        print(json.dumps({"block": block, "ns": values}), flush=True)
    p95 = statistics.quantiles(times, n=100, method="inclusive")[94]
    print(json.dumps({"p50_ms": statistics.median(times)/1e6, "p95_ms": p95/1e6}))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]).resolve(), Path(sys.argv[3]), int(sys.argv[4]))
    elif len(sys.argv) == 5:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        raise SystemExit("bench.py PACKAGE INPUT_ROOT ROUNDS FIRST_BLOCK")
