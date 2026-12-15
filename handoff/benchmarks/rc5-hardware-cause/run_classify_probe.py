from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0, sys.argv[1])
from bench_rc5 import load_inputs

_, rows, _ = load_inputs(Path(sys.argv[2]))
payload = bytearray()
for row in rows:
    raw = row["prompt"].encode()
    payload.extend(struct.pack("<I", len(raw)))
    payload.extend(raw)
subprocess.run([sys.argv[3]], input=payload, check=True)
