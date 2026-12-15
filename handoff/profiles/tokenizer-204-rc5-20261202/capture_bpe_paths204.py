"""Capture independent cycle and branch sampling passes on the splitmix RC5 build."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from capture204 import DEPLOY, control_pair, params


EVENTS = {
    "cycles": ("cycles:u", 2_000_000),
    "branches": ("branches:u", 400_000),
    "branch-misses": ("branch-misses:u", 20_000),
}
HEADER = re.compile(r"^(?:.*?\s)?\s*(\d+)\s+(?:cycles|branches|branch-misses):u:\s*$")
FRAME = re.compile(r"^\s+([0-9a-f]+)\s+(\S+)")


def collect(root, cores, overlay, names):
    sys.path.insert(0, str(DEPLOY))
    import verify204 as guard

    before = guard.protected()
    root.mkdir(exist_ok=True)
    guard.ensure_window()
    env = dict(params("candidate", cores), PYTHONPATH=str(overlay))
    for name in names:
        event, period = EVENTS[name]
        stem = f"paths-{cores}c-{name}"
        meta = root / f"{stem}.json"
        data = root / f"{stem}.data"
        if meta.exists() and data.stat().st_size > 0:
            continue
        with control_pair(root, stem) as (ctl, ack):
            call = [
                "perf", "record", "--delay=-1", f"--control=fifo:{ctl},{ack}", "-e", event,
                "-c", str(period), "--call-graph", "dwarf,4096", "-m", "128", "-o", str(data),
                "--", sys.executable, str(Path(__file__).with_name("capture204.py")), "worker", "encode",
                "--repeats", "14", "--control", str(ctl), "--ack", str(ack),
            ]
            stdout, stderr = guard.guarded(call, guard.CPUS[:cores], env, before)
        proof = json.loads(stdout)
        if not Path(proof["library"]).resolve().is_relative_to(overlay.resolve()):
            raise ValueError("Worker imported the wrong library")
        (root / f"{stem}.log").write_text(stderr)
        meta.write_text(json.dumps(proof, indent=2))
        print(stem, proof["tokens"], flush=True)
    if guard.protected() != before:
        raise RuntimeError("Protected container state changed")


def bucket(frames):
    joined = " ".join(frames)
    leaf = frames[0] if frames else ""
    lookup = any(term in leaf for term in ("MphfMap", "get_value", "splitmix64", "hash_pilot"))
    lookup |= any(term in joined for term in ("MphfMap3get", "BpeTables9get_value", "/bpe/pair_map.rs"))
    if "rewrite_neighbours" in joined:
        return "queue-neighbour-lookup" if lookup else "queue-neighbour-other"
    if any(term in joined for term in ("merge_multipass", "MergeState4step", "MergeState5write")):
        return "multipass-lookup" if lookup else "multipass-other"
    if "convert_queue" in joined or "QueueSink" in joined:
        return "queue-convert-lookup" if lookup else "queue-convert-other"
    if "convert_multipass" in joined or "MultipassSink" in joined:
        return "multipass-convert-lookup" if lookup else "multipass-convert-other"
    if "merge_hot_cold_queue" in joined or "merge_with_queue" in joined:
        return "queue-engine"
    if "merge_word" in joined or lookup:
        return "BPE-unclassified"
    if "pre_tokenizer" in joined or "bitcannon" in joined:
        return "pretokenizer"
    if "normalizers" in joined:
        return "normalizer"
    if not leaf or leaf == "[unknown]":
        return "unresolved"
    return "other"


def debug_frames(elf, records):
    table = {}
    for line in subprocess.check_output(["readelf", "-sW", elf], text=True).splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[3] == "FUNC":
            table[fields[7]] = int(fields[1], 16)
    offsets = {}
    for stack in records:
        if not stack:
            continue
        leaf = stack[0]
        symbol, separator, offset = leaf.rpartition("+0x")
        if separator and symbol in table:
            offsets[leaf] = table[symbol] + int(offset, 16)
    addresses = sorted(set(offsets.values()))
    query = "".join(f"0x{addr:x}\n" for addr in addresses)
    lines = subprocess.check_output(["addr2line", "-e", elf, "-a", "-f", "-i"], input=query, text=True)
    decoded = {}
    for line in lines.splitlines():
        if line.startswith("0x"):
            current = decoded.setdefault(int(line, 16), [])
        elif line != "??" and not line.startswith("??:"):
            current.append(line)
    return {leaf: decoded[address] for leaf, address in offsets.items()}


def summarize(path, elf=None):
    totals = Counter()
    samples = Counter()
    period = None
    frames = []

    records = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = HEADER.match(line)
            if match:
                if period is not None:
                    records.append((period, frames))
                period = int(match[1])
                frames = []
            elif period is not None and (match := FRAME.match(line)):
                frames.append(match[2])
    if period is not None:
        records.append((period, frames))
    debug = debug_frames(elf, (stack for _, stack in records)) if elf else {}
    for period, stack in records:
        expanded = stack + debug.get(stack[0], []) if stack else stack
        name = bucket(expanded)
        totals[name] += period
        samples[name] += 1
    weight = totals.total()
    if not weight:
        raise ValueError(f"No events in {path}")
    return {"samples": samples.total(), "weight": weight,
            "groups": {name: {"samples": samples[name], "weight": n, "share_pct": 100 * n / weight}
                       for name, n in totals.most_common()}}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    record = sub.add_parser("record")
    record.add_argument("root", type=Path)
    record.add_argument("cores", type=int, choices=(1, 8))
    record.add_argument("overlay", type=Path)
    record.add_argument("events", nargs="+", choices=EVENTS)
    summary = sub.add_parser("summary")
    summary.add_argument("files", nargs="+", type=Path)
    summary.add_argument("--elf", type=Path, help="Expand symbol offsets in archived leaf exports with DWARF")
    args = parser.parse_args()
    if args.mode == "record":
        collect(args.root, args.cores, args.overlay, args.events)
    else:
        print(json.dumps({path.stem: summarize(path, args.elf) for path in args.files}, indent=2))


if __name__ == "__main__":
    main()
