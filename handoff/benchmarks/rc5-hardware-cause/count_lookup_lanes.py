"""Count bytes reaching the SVE2 table loop for accepted 64-byte windows."""
import collections
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from bench_rc5 import load_inputs

_, rows, _ = load_inputs(Path(sys.argv[2]))
for row in rows:
    text = row["prompt"].encode()
    hist = collections.Counter()
    batch_lanes = 0
    for start in range(0, len(text)-65, 64):
        lookup = 0
        batch = 0
        for off, first in enumerate(text[start:start+64]):
            second = text[start+off+1]
            if first < 128 or (first, second & 254) in ((0xe2,128),(0xe3,128),(0xef,188)):
                lookup += 1
                if first == 0xe3 and second == 0x80 and 0x80 <= text[start+off+2] <= 0x8f:
                    batch += 1
            elif 128 <= first < 192 or (0xe4 <= first <= 0xe9 and (first,second) != (0xe4,0xb7)):
                continue
            else:
                break
        else:
            hist[lookup] += 1
            batch_lanes += batch
    print(json.dumps({"request": row["id"], "accepted": sum(hist.values()),
                      "lookup_lanes": sum(n*f for n,f in hist.items()), "batch_lanes": batch_lanes,
                      "histogram": hist}))
