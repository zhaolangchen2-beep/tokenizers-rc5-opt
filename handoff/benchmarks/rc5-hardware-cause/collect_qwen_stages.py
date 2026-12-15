"""Encode verified reference prompts and parse Rust per-shard timestamps."""
from array import array
from pathlib import Path
import argparse
import hashlib
import json
import os
import resource
import sys
import time


def worker(args):
    sys.path.insert(0, str(args.support))
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer, tokenizers

    extension = Path(tokenizers.__file__).resolve()
    assert extension.is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
    assert os.sched_getscheduler(0) == os.SCHED_OTHER
    model, rows, refs = load_inputs(args.work)
    tokenizer = Tokenizer.from_file(str(model)).compile()
    latencies = []
    for repeat in range(args.repeats + 1):
        for row in rows:
            start = time.perf_counter_ns()
            result = tokenizer.encode(row["prompt"], add_special_tokens=False)
            elapsed = time.perf_counter_ns() - start
            if repeat in (0, args.repeats):
                assert array("I", result.ids).tobytes() == refs[row["id"]]
            del result
            latencies.append(dict(request=row["id"], repeat=repeat, elapsed_ns=elapsed))
    memory = {line.split(":", 1)[0]: int(line.split()[1])
              for line in Path("/proc/self/status").read_text().splitlines()
              if line.startswith(("VmPeak:", "VmHWM:"))}
    print(json.dumps(dict(latencies=latencies, elf_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
                          scheduler=os.sched_getscheduler(0), affinity=sorted(os.sched_getaffinity(0)),
                          limit_as_bytes=resource.getrlimit(resource.RLIMIT_AS)[0], memory_kib=memory)))


def summarize(raw, trace):
    phases = []
    for line in trace.read_text().splitlines():
        if line.startswith("QWEN_STAGES "):
            _, setup, pool, join, tasks = line.split(maxsplit=4)
            phases.append(dict(setup=int(setup), pool=int(pool), join=int(join), tasks=json.loads(tasks)))
    entries = json.loads(raw.read_text())["latencies"]
    for entry, phase in zip(entries, phases, strict=True):
        assert len(phase["tasks"]) >= 24
        assert all(0 <= a <= b <= c <= d <= e <= phase["pool"] for a, b, c, d, e in phase["tasks"])
        if entry["repeat"]:
            tasks = phase["tasks"]
            fields = ("scratch", "nfc", "pretok", "bpe")
            sums = {name: sum(t[i+1] - t[i] for t in tasks) for i, name in enumerate(fields)}
            last = max(tasks, key=lambda t: t[-1])
            on_last = {name: last[i+1] - last[i] for i, name in enumerate(fields)}
            print(json.dumps(dict(**entry, setup=phase["setup"], pool=phase["pool"], join=phase["join"],
                                  task_count=len(tasks), shard_sums=sums, last_shard=on_last,
                                  last_start=last[0], last_finish=last[-1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path)
    parser.add_argument("--support", type=Path)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--summarize", type=Path, nargs=2, metavar=("WORKER_JSON", "TRACE"))
    args = parser.parse_args()
    if args.summarize:
        summarize(*args.summarize)
    else:
        worker(args)
