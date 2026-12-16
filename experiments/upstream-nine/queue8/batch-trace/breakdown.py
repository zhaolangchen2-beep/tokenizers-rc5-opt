"""Check the English timing partition and summarize paired block medians."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

BATCHES = {512: 250, 16384: 62, 262144: 3}


def read(path, candidate="tv2"):
    builds = ("tbase", candidate)
    groups = defaultdict(list)
    counts = {}
    for line in Path(path).read_text().splitlines():
        fields = line.translate(str.maketrans("", "", "[],")).split()
        build = fields.pop(1)
        block, mode, size, n, tokens, total, pre, work, tail, call, wait, avg = map(int, fields)
        if (build not in builds or n != BATCHES[size] or tokens <= 0
                or tokens != counts.setdefault(size, tokens) or total <= 0
                or min(pre, work, tail, call, wait, avg) < 0
                or pre + work + tail != total or call + wait != total):
            raise ValueError(line)
        if size == 512 and (pre or avg or work != call):
            raise ValueError("Expected a blocking short batch")
        if size != 512 and not (avg and pre):
            raise ValueError("Expected worker timings")
        groups[size, mode, block, build].append(
            tuple(x / n / 1000 for x in (total, pre, work, tail, call, wait, avg)))
    expected = {(s, m, b, v) for s in BATCHES for m in (0, 1)
                for b in range(8) for v in builds}
    if groups.keys() != expected or any(len(v) != 2 for v in groups.values()):
        raise ValueError("Incomplete trace")
    return {k: tuple(map(median, zip(*v))) for k, v in groups.items()}


def summarize(path, candidate="tv2"):
    data = read(path, candidate)
    for size in BATCHES:
        for mode in (0, 1):
            pairs = [[data[size, mode, b, v] for v in ("tbase", candidate)] for b in range(8)]
            summaries = [tuple(map(median, zip(*(r[j] for r in pairs)))) for j in (0, 1)]
            gain = median(100 * (a[0] / b[0] - 1) for a, b in pairs)
            yield size, mode, *summaries, gain


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, "bytes mode [total pre work tail call wait avg] x2 in us, throughput change")
        candidate = "tiso8" if Path(path).name == "trace-iso.out" else "tv2"
        for size, mode, a, b, gain in summarize(path, candidate):
            print(size, mode, *(list(map(lambda x: round(x, 3), row)) for row in (a, b)),
                  f"{gain:+.2f}%")
