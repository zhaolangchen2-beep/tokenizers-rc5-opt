"""Run bounded RC5 validation on otherwise idle physical cores."""

import csv
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
CPUS = tuple(range(256, 272, 2))
WATCH_CPUS = set(range(256, 272))
WORK = ROOT / "inputs"
NUMA = 2
PYTHON = "/usr/bin/python3.11"
MEM_LIMIT = 1536 * 1024 * 1024


def protected():
    ids = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
    template = "{{.Name}}|{{.Id}}|{{.State.Running}}|{{.State.OOMKilled}}|{{.RestartCount}}|{{.State.StartedAt}}|{{.HostConfig.CpusetCpus}}"
    rows = subprocess.check_output(["docker", "inspect", "--format", template, *ids], text=True)
    for name, _, running, oom, restarts, since, cpuset in csv.reader(rows.splitlines(), delimiter="|"):
        if name.startswith("/cinderx_autotest_TMS_SOAK") and (running != "true" or oom != "false"):
            raise RuntimeError(f"{name} is not running normally")
        for piece in filter(None, cpuset.split(",")):
            start, _, end = piece.partition("-")
            if WATCH_CPUS.intersection(range(int(start), int(end or start) + 1)):
                raise RuntimeError(f"Candidate physical cores overlap {name}: {cpuset}")
    protected_rows = sorted(line for line in rows.splitlines() if re.search(r"cinderx|^/tms_|^/wkf-", line, re.I))
    if not any("TMS_SOAK" in line for line in protected_rows):
        raise RuntimeError("CinderX SOAK status could not be verified")
    return protected_rows


def soak_usage(rows):
    usage = {}
    for line in rows:
        name, container, *_ = line.split("|")
        if name.startswith("/cinderx_autotest_TMS_SOAK"):
            counter = Path("/sys/fs/cgroup/cpu,cpuacct/docker") / container / "cpuacct.usage"
            usage[name] = int(counter.read_text())
    return usage


def counters():
    stats = {}
    for line in Path("/proc/stat").read_text().splitlines():
        prefix, *values = line.split()
        if prefix.startswith("cpu") and prefix[3:].isdigit() and int(prefix[3:]) in WATCH_CPUS:
            stats[int(prefix[3:])] = tuple(map(int, values[:8]))
    return stats


def cpu_busy(before, after):
    for cpu in WATCH_CPUS:
        deltas = [b - a for a, b in zip(before[cpu], after[cpu])]
        yield cpu, 1.0 - deltas[3] / max(1, sum(deltas))


def swap_io():
    counters = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return int(counters["pswpin"]) + int(counters["pswpout"])


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is unavailable")


def competing_threads(group):
    tasks = subprocess.check_output(["ps", "-eLo", "pid=,pgid=,psr=,stat=,comm="], text=True)
    return [
        (int(pid), int(cpu), command)
        for row in tasks.splitlines()
        if (fields := row.split(maxsplit=4))
        if len(fields) == 5
        for pid, pgid, cpu, state, command in [fields]
        if int(cpu) in WATCH_CPUS and int(pgid) != group and state.startswith("R")
    ]


def ensure_window():
    before, pages = counters(), swap_io()
    time.sleep(3)
    busy = [(cpu, round(use * 100, 2)) for cpu, use in cpu_busy(before, counters())]
    if any(use > 2 for _, use in busy) or swap_io() - pages > 64 or available_memory() < 100 * 1024**3:
        raise RuntimeError(f"Candidate cores or memory are busy: {busy}")
    foreign = competing_threads(-1)
    if foreign:
        raise RuntimeError(f"Foreign work on candidate cores: {foreign}")
    return busy


def guarded(command, cpus, env, base):
    if protected() != base:
        raise RuntimeError("CinderX container state changed before launch")
    foreign = competing_threads(-1)
    if foreign:
        raise RuntimeError(f"Foreign work on candidate cores: {foreign}")
    pages = swap_io()
    if available_memory() < 100 * 1024**3:
        raise RuntimeError("Host memory headroom fell below the test floor")
    affinity = ",".join(map(str, cpus))
    launch = [
        "chrt", "--idle", "0", "numactl", "--all", f"--physcpubind={affinity}", f"--membind={NUMA}",
        "prlimit", f"--as={MEM_LIMIT}", "--", *map(str, command),
    ]
    # The extra process group lets the watchdog stop only this case and its descendants.
    with subprocess.Popen(
        launch, env=env, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as child:
        try:
            deadline = time.monotonic() + 24
            while True:
                try:
                    stdout, stderr = child.communicate(timeout=0.7)
                    break
                except subprocess.TimeoutExpired:
                    foreign = competing_threads(child.pid)
                    if foreign:
                        raise RuntimeError(f"Foreign work appeared on candidate cores: {foreign}")
                    if swap_io() - pages > 64 or available_memory() < 100 * 1024**3:
                        raise RuntimeError("Host memory pressure rose during the test")
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Tokenizer case exceeded its time limit")
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
    if protected() != base:
        raise RuntimeError("CinderX container state changed during the case")
    if child.returncode:
        raise RuntimeError(f"Case exited {child.returncode}\n{stdout}\n{stderr}")
    return stdout, stderr


def rust_suite(base, output):
    for width in (16, 32):
        for executable, name in (
            ("bitcannon", "fused_planes_and_qwen_boundaries_match_rc5"),
            ("tk-encode", "simd_nfc"),
        ):
            script = (
                "import ctypes,os,sys;"
                "libc=ctypes.CDLL(None);"
                "vl=libc.prctl(50,int(sys.argv[1])|(1<<17),0,0,0);"
                "assert vl>=0 and vl&0xffff==int(sys.argv[1]),vl;"
                "os.execv(sys.argv[2],sys.argv[2:])"
            )
            command = [PYTHON, "-c", script, width, ROOT / "tests" / executable, name, "--test-threads=1"]
            stdout, _ = guarded(command, CPUS[:1], os.environ.copy(), base)
            if not re.search(r"test result: ok\. [1-9]\d* passed", stdout):
                raise RuntimeError(f"No tests ran for {executable} at VL={width}")
            print(f"VL={width * 8} {executable}\n{stdout}", file=output, flush=True)
    for executable, filter_name in (("parity-release", None), ("tk-encode", "shard")):
        command = [ROOT / "tests" / executable, "--test-threads=1"]
        if filter_name:
            command.insert(1, filter_name)
        stdout, _ = guarded(command, CPUS[:1], os.environ.copy(), base)
        if not re.search(r"test result: ok\. [1-9]\d* passed", stdout):
            raise RuntimeError(f"No tests ran for {executable}")
        print(f"{executable}\n{stdout}", file=output, flush=True)


def worker(base, variant, count, fused, nfc, shard, block=0, trace=True):
    env = dict(
        os.environ,
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(ROOT / "overlay" / variant),
        HF_FUSED_SIMD=str(int(fused)),
        HF_NFC_SIMD=str(int(nfc)),
        HF_PAR_BPE=str(int(shard)),
        HF_FUSED_TRACE=str(int(trace)),
        HF_NFC_TRACE=str(int(trace)),
        HF_PAR_BPE_TRACE=str(int(trace)),
    )
    cpus = CPUS[:count]
    command = [
        PYTHON, WORK / "bench_shards.py", "worker", "--work", WORK,
        "--cpus", ",".join(map(str, cpus)), "--block", block,
    ]
    stdout, stderr = guarded(command, cpus, env, base)
    row = json.loads(stdout)
    if len(row["results"]) != 5 or any(item["tokens"] != 524288 for item in row["results"]):
        raise RuntimeError("Expected five verified 512K requests")
    if trace:
        route = {}
        for line in stderr.splitlines():
            kind, _, args = line.partition(" ")
            if kind == "REQUEST":
                route[args] = current = {}
            elif kind in ("FUSED_QWEN", "NFC_SVE2", "PAR_BPE"):
                current.setdefault(kind, []).append(args)
        for record in row["results"]:
            seen = route[record["request"]]
            for label, enabled in (("FUSED_QWEN", fused), ("NFC_SVE2", nfc), ("PAR_BPE", shard)):
                if bool(seen.get(label)) != enabled:
                    raise RuntimeError(f"{record['request']} did not take the expected {label} route")
            if fused and not any(int(event.split()[1]) > 0 for event in seen["FUSED_QWEN"]):
                raise RuntimeError("No SVE2 Qwen blocks")
            if nfc and not any(int(event.split()[2]) > 0 for event in seen["NFC_SVE2"]):
                raise RuntimeError("No SVE2 NFC prefix")
            if shard and not all(int(event.split()[2]) == count and int(event.split()[3]) >= 2 for event in seen["PAR_BPE"]):
                raise RuntimeError("Unexpected BPE worker or shard count")
        row["routes"] = route
    row.update(variant=variant, count=count, fused=fused, nfc=nfc, shard=shard, block=block)
    return row


def main():
    mode, = sys.argv[1:]
    start_state = protected()
    busy = ensure_window()
    soak_before = soak_usage(start_state)
    print(f"Candidate core busy percentages: {busy}", flush=True)
    (ROOT / f"cinderx-{mode}-before.txt").write_text("\n".join(start_state) + "\n")
    try:
        if mode == "rust":
            with (ROOT / "rust-tests.log").open("x") as output:
                rust_suite(start_state, output)
            print("Rust tests passed", flush=True)
        elif mode == "proof":
            cases = [
                ("stock", 1, False, False, False),
                ("candidate", 1, False, False, False),
                ("candidate", 1, True, False, False),
                ("candidate", 1, False, True, False),
                ("candidate", 1, True, True, False),
                ("candidate", 4, True, True, True),
                ("candidate", 8, True, True, True),
            ]
            with (ROOT / "proof.jsonl").open("x") as output:
                for case in cases:
                    row = worker(start_state, *case)
                    print(json.dumps(row), file=output, flush=True)
                    print(f"5 full-ID checks: {case}", flush=True)
        elif mode == "timing":
            with (ROOT / "timing.jsonl").open("x") as output:
                for block in range(3):
                    for count in (1, 4, 8):
                        cases = [
                            ("stock", count, False, False, False),
                            ("candidate", count, True, True, count > 1),
                        ]
                        for case in (cases if block % 2 == 0 else reversed(cases)):
                            row = worker(start_state, *case, block=block, trace=False)
                            print(json.dumps(row), file=output, flush=True)
                    print(f"Completed timing block {block + 1}", flush=True)
        else:
            raise ValueError(mode)
    finally:
        end_state = protected()
        (ROOT / f"cinderx-{mode}-after.txt").write_text("\n".join(end_state) + "\n")
        if end_state != start_state:
            raise RuntimeError("Protected CinderX containers changed during validation")
        soak_after = soak_usage(end_state)
        delta = {name: round((soak_after[name] - start) / 1e9, 3) for name, start in soak_before.items()}
        print(f"CinderX SOAK CPU seconds while validating: {delta}", flush=True)


if __name__ == "__main__":
    main()
