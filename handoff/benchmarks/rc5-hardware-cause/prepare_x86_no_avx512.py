"""Disable the tokenizer's x86 AVX-512 dispatches in an isolated checkout."""
from pathlib import Path
import re
import sys


root = Path(sys.argv[1]) / "tokenizers"
conditions = {
    "bitcannon/src/models/qwen_avx512.rs": (
        r'    is_x86_feature_detected!\("avx512f"\)\n'
        r'        && is_x86_feature_detected!\("avx512bw"\)\n'
        r'        && is_x86_feature_detected!\("avx512vbmi"\)', "    false",
    ),
    "bitcannon/src/classify/avx.rs": (
        r'    if std::is_x86_feature_detected!\("avx512vbmi"\)\n'
        r'        && std::is_x86_feature_detected!\("avx512bw"\)\n'
        r'        && std::is_x86_feature_detected!\("avx512vl"\)\n    \{', "    if false {",
    ),
    "tk-encode/src/normalizers/nfc_avx512.rs": (
        r'    is_x86_feature_detected!\("avx512f"\) && is_x86_feature_detected!\("avx512bw"\)', "    false",
    ),
    "tk-encode/src/models/bpe/merge_hot_cold_queue.rs": (
        r'    if std::arch::is_x86_feature_detected!\("avx512vl"\) \{', "    if false {",
    ),
}
for name, (pattern, replacement) in conditions.items():
    path = root / name
    text, count = re.subn(pattern, replacement, path.read_text())
    if count != 1:
        raise ValueError(f"Expected one AVX-512 dispatch in {path}, found {count}")
    path.write_text(text)
