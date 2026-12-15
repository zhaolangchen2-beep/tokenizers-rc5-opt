"""Paired, native Encoding benchmark for individual RC5 optimizations."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def collect(args):
    arm = args.host == "arm"
    if arm:
        deploy = Path("/tmp/tok-rc5-sve2.Uci20nvR")
        stage = deploy / "bpe-pair-queue-20261202"
        sys.path.insert(0, str(deploy))
        import verify204 as guard
        protected = guard.protected()
        work = deploy / "inputs"
        python = "/usr/bin/python3.11"
        common = stage / "overlay"
        branch = deploy / "encode-output-s8FX8NjH/overlay"
    else:
        stage = Path("/tmp/tok-rc5-bpe-exp.1nIJs2A3")
        work = Path("/home/tokenizer-opt-512k.MeGiVuXZ")
        python = str(work / "venv/bin/python")
        common = stage / "incremental-overlays"
        branch = common / "combined-branch"

    def variant(name):
        if not arm and name in ("filter-block", "arm-finer-shards", "arm-crc"):
            return stage / "progress-ab" / name / "overlay"
        return common / name

    # Each arm is (overlay, physical core count, SMT, sharding, front end).
    def spec(path, cores=1, smt=False, shard=None, simd=True):
        return path, cores, smt, cores > 1 if shard is None else shard, simd

    pairs = {
        "shard": (spec(branch, 8, shard=False), spec(branch, 8)),
        "finer-smt": (spec(variant("combined-bpe"), 8), spec(variant("arm-finer-shards"), 8, smt=True)),
        "simd": (spec(branch, simd=False), spec(branch)),
        "filter": (spec(branch), spec(variant("filter-block"))),
        "splitmix": (spec(variant("filter-block"), 8), spec(variant("splitmix-filter"), 8)),
        "crc": (spec(variant("arm-tsv110" if arm else "combined-bpe")), spec(variant("arm-crc"))),
        "hot-single": (spec(variant("splitmix-filter"), 8), spec(variant("hot-single"), 8)),
        "ascii-carry": (spec(variant("splitmix-filter")), spec(variant("carry-ascii"))),
    }
    cases = list(pairs)
    output = args.output
    history = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    done = {(row["case"], row["block"]) for row in history}
    for block in range(args.blocks):
        random.Random(24931 + block).shuffle(cases)
        for case in cases:
            if (case, block) in done:
                continue
            attempts = 0
            while True:
                try:
                    if arm:
                        guard.ensure_window()
                    results = {}
                    order = (0, 1) if block % 2 == 0 else (1, 0)
                    for index in order:
                        path, cores, smt, shard, simd = pairs[case][index]
                        env = dict(os.environ, PYTHONPATH=str(path), PYTHONNOUSERSITE="1",
                                   MALLOC_ARENA_MAX="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                   HF_PAR_BPE=str(int(shard)), HF_FUSED_SIMD=str(int(simd)),
                                   HF_NFC_SIMD=str(int(simd)))
                        command = ["chrt", "--other", "0", python, str(stage / "bench_incremental9654.py"),
                                   "worker", "--work", str(work), "--cases", str(index), "--block", str(block),
                                   "--workload", "short" if case == "ascii-carry" else "long"]
                        if arm:
                            cpus = sorted(guard.WATCH_CPUS) if smt else list(guard.CPUS[:cores])
                            stdout, _ = guard.guarded(command, cpus, env, protected)
                        else:
                            cpus = [*range(80, 80 + cores), *(range(272, 280) if smt else ())]
                            stdout = subprocess.check_output(
                                ["numactl", "--physcpubind=" + ",".join(map(str, cpus)), "--membind=3", *command],
                                env=env, text=True, timeout=24)
                        results[index] = json.loads(stdout)
                        assert results[index]["affinity"] == cpus
                    assert results[0]["digest"] == results[1]["digest"]
                    break
                except RuntimeError as exc:
                    attempts += 1
                    if attempts >= 48 or not str(exc).startswith(("Foreign work",
                            "Candidate cores or memory are busy", "Host memory pressure rose",
                            "Host memory headroom fell")):
                        raise
                    print("Discarded", case, block, str(exc), flush=True)
                    time.sleep(3)
            with output.open("a") as f:
                print(json.dumps(dict(case=case, block=block, before=results[0], after=results[1])), file=f)
            print("Completed", case, block, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host", choices=("arm", "x86"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=8)
    collect(parser.parse_args())
