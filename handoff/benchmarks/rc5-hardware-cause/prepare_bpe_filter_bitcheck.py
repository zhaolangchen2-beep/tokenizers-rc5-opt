"""Probe the two filter bits directly instead of constructing their mask."""
from pathlib import Path
import sys


path = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe/pair_map.rs"
source = path.read_text()
before = """        let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        if self.reject[filter_slot] & bits != bits {"""
after = """        let filter_word = self.reject[filter_slot];
        if ((filter_word >> (hash & 63)) & (filter_word >> ((hash >> 6) & 63))) & 1 == 0 {"""
if source.count(before) != 1:
    raise ValueError("Expected the existing rejection probe")
path.write_text(source.replace(before, after))
