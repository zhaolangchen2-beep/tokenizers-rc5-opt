"""Resolve sampled ELF-relative instruction addresses using the same build's line tables."""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()

    symbols = subprocess.check_output(["nm", "-n", str(args.library)], text=True)
    starts = {name: int(address, 16) for address, name in re.findall(r"^([0-9a-f]+) [tT] (\S+)$", symbols, re.M)}
    text = args.samples.read_text()
    periods = Counter()
    for line in text.splitlines():
        period, _, frame = line.split(maxsplit=2)
        symbol, _, offset = frame.rpartition("+0x")
        if symbol in starts and offset:
            periods[starts[symbol] + int(offset, 16)] += int(period)
    total = sum(int(line.split(maxsplit=1)[0]) for line in text.splitlines())

    addresses = "\n".join(hex(address) for address in periods)
    resolved = subprocess.check_output(["addr2line", "-a", "-i", "-e", str(args.library)],
                                       input=addresses, text=True)
    stacks = Counter()
    for address, lines in re.findall(r"^(0x[0-9a-f]+)\n((?:(?!0x).+\n)+)", resolved, re.M):
        stack = [frame.split("/src/")[-1].split(" (discriminator")[0] for frame in lines.splitlines()]
        stacks[" <- ".join(stack)] += periods[int(address, 16)]
    assert sum(stacks.values()) == sum(periods.values())
    print(f"Resolved in tokenizer ELF: {sum(periods.values()) / total:.2%} of weighted samples")
    for source, count in stacks.most_common(50):
        print(f"{count / total:7.2%}  {source}")


if __name__ == "__main__":
    main()
