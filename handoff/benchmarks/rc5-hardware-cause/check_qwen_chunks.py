"""Compare raw token IDs across a switch in separate tokenizer processes."""
from array import array
from hashlib import sha256
import json
import os
import subprocess
import sys

if len(sys.argv) == 3:
    from tokenizers import Tokenizer

    model = Tokenizer.from_file(sys.argv[2]).compile()
    cases = [
        ("楚。e\u0301가甲、\r\n丙，10。" * 15000),
        ("乙。<|endoftext|>a\u0301\r\n丙，甲。" * 15000),
        ("甲、乙\u0301。乙，\u0300" * 20000),
        ("甲" * 100000),
        ("🙂 123\r\n甲。乙" * 16000),
    ]
    rows = []
    for text in cases:
        for specials in (False, True):
            ids = model.encode(text, add_special_tokens=specials).ids
            rows.append((len(ids), sha256(array("I", ids).tobytes()).hexdigest()))
    print(json.dumps(rows))
else:
    results = []
    for enabled in ("0", "1"):
        env = dict(os.environ, HF_PAR_BPE="1", HF_PAR_QWEN=enabled, HF_PAR_BPE_TRACE="1",
                   HF_FUSED_SIMD="1", HF_NFC_SIMD="1")
        proc = subprocess.run([sys.executable, __file__, "worker", sys.argv[1]], env=env,
                              check=True, capture_output=True, text=True)
        results.append(json.loads(proc.stdout))
        print(f"HF_PAR_QWEN={enabled} fallback traces={proc.stderr.count('PAR_BPE ')}")
    assert results[0] == results[1]
    print("10 paired encoding checks passed")
