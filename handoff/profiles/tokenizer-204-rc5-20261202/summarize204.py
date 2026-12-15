"""Summarize supported counters and map sampled ELF offsets back to RC5 source."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


HEADER = re.compile(r"^\S+.*?\s+(\d+)\s+cycles:u:")
FRAME = re.compile(r"^\s+([0-9a-f]+)\s+(\S+) \((.*)\)\s*$")
OFFSET = re.compile(r"^(.*)\+0x([0-9a-f]+)$")


def samples(path):
    period = None
    for line in path.read_text().splitlines():
        match = HEADER.match(line)
        if match:
            period = int(match[1])
            continue
        match = FRAME.match(line)
        if period is not None and match:
            _, symbol, library = match.groups()
            offset = OFFSET.match(symbol)
            yield symbol if offset is None else offset[1], int(offset[2], 16) if offset else None, library, period
            period = None


def symbols(elf):
    output = subprocess.check_output(["readelf", "-sW", elf], text=True)
    for line in output.splitlines():
        parts = line.split(maxsplit=7)
        if len(parts) == 8 and parts[3] == "FUNC" and parts[0].endswith(":"):
            yield parts[7], int(parts[1], 16)


def source_lines(elf, addresses):
    command = ["addr2line", "-e", elf, "-a", "-f", "-i"]
    query = "".join(f"0x{address:x}\n" for address in sorted(addresses))
    output = subprocess.check_output(command, input=query, text=True)
    by_address = defaultdict(list)
    for line in output.splitlines():
        if line.startswith("0x"):
            address = int(line, 16)
        elif "/src/" in line and ":" in line and not line.startswith("_"):
            short = re.sub(r"^.*?(?=(tk-encode|bitcannon)/src/)", "", line)
            if short.startswith(("tk-encode/src/", "bitcannon/src/")):
                by_address[address].append(short.split(" (discriminator ", 1)[0])
    return by_address


def cycle_summary(root, elf):
    profiles = {path.name.split(".leaf.")[0]: list(samples(path)) for path in sorted(root.glob("record-*.leaf.txt"))}
    address_of = dict(symbols(elf))

    def address(symbol, offset, library):
        if library.endswith("/tokenizers.abi3.so") and offset is not None and symbol in address_of:
            return address_of[symbol] + offset
        return None

    addresses = {
        ip for records in profiles.values() for symbol, offset, library, _ in records
        if (ip := address(symbol, offset, library)) is not None
    }
    lines = source_lines(elf, addresses)
    report = {}
    for name, records in profiles.items():
        if not records:
            raise ValueError(f"No samples in {name}")
        by_symbol, by_merge_file, by_merge_line, by_driver_line = Counter(), Counter(), Counter(), Counter()
        merged = 0
        for symbol, offset, library, period in records:
            by_symbol[symbol] += period
            path = lines.get(address(symbol, offset, library), ["unmapped"])[0]
            if "BPE10merge_word" in symbol:
                merged += period
                by_merge_file[path.split(":")[0]] += period
                by_merge_line[(path, f"+0x{offset:x}")] += period
            if "Tokenizer20encode_sequence_with" in symbol:
                by_driver_line[path] += period
        total = sum(by_symbol.values())
        report[name] = {
            "samples": len(records),
            "merge_word_pct": round(100 * merged / total, 2),
            "top_symbols": [(symbol, round(100 * part / total, 2)) for symbol, part in by_symbol.most_common(18)],
            "merge_file_share_of_encoding_pct": [
                (path, round(100 * part / total, 2)) for path, part in by_merge_file.most_common()
            ],
            "merge_line_and_offset_share_of_encoding_pct": [
                (path, offset, round(100 * part / total, 2)) for (path, offset), part in by_merge_line.most_common(20)
            ],
            "encode_sequence_with_source_share_pct": [
                (path, round(100 * part / total, 2)) for path, part in by_driver_line.most_common(15)
            ],
        }
    return report


def counter_summary(root):
    result = {}
    for path in sorted(root.glob("stat-*.csv")):
        metrics = {}
        with path.open() as stream:
            for row in csv.reader((line for line in stream if not line.startswith("#")), delimiter=";"):
                if len(row) >= 5 and row[0].isdigit() and row[4] == "100.00":
                    metrics[row[2]] = int(row[0])
        if len(metrics) != 6:
            raise ValueError(f"Incomplete or multiplexed counters in {path}")
        meta = json.loads(path.with_suffix(".json").read_text())
        instructions, cycles = metrics["instructions:u"], metrics["cycles:u"]
        result[path.stem] = {
            "tokens": meta["tokens"], "ipc": round(instructions / cycles, 4),
            "cycles_per_token": round(cycles / meta["tokens"], 4),
            "instructions_per_token": round(instructions / meta["tokens"], 4),
            "events_per_1000_instructions": {
                event: round(value * 1000 / instructions, 5)
                for event, value in metrics.items() if event not in ("cycles:u", "instructions:u")
            },
        }
    return result


def output_summary(root):
    data = json.loads((root / "output-ab.json").read_text())
    rows = data.pop("measurements")
    data["measurements"] = {
        mode: {
            "requests": len(subset),
            **{key.replace("_ns", "_ms"): round(median(row[key] for row in subset) / 1e6, 4)
               for key in ("encode_ns", "output_ns", "total_ns")},
        }
        for mode in sorted({row["mode"] for row in rows})
        if (subset := [row for row in rows if row["mode"] == mode])
    }
    return data


root, elf = map(Path, sys.argv[1:3])
print(json.dumps({
    "cycle_profiles": cycle_summary(root, elf),
    "counters": counter_summary(root),
    "output_ab": output_summary(root),
}, indent=2))
