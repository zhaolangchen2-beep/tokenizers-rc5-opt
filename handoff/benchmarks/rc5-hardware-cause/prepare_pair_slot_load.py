"""Test one load of the key and value in each exact BPE table slot."""
from pathlib import Path
import sys


path = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe/pair_map.rs"
source = path.read_text()
old = """        let e = &self.entries[slot];
        if e.key == key { e.val } else { u64::MAX }"""
new = """        let e = &self.entries[slot];
        #[cfg(target_arch = "aarch64")]
        {
            let value: u64;
            // SAFETY: Slot has two initialized u64 fields at offsets 0 and 8.
            unsafe {
                std::arch::asm!(
                    "ldp {stored}, {value}, [{entry}]",
                    "cmp {stored}, {key}",
                    "csinv {value}, {value}, xzr, eq",
                    entry = in(reg) std::ptr::from_ref(e), key = in(reg) key,
                    stored = out(reg) _, value = out(reg) value,
                    options(nostack, readonly),
                );
            }
            value
        }
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            let lanes: __m128i;
            // SAFETY: Slot is aligned to 16 bytes and holds two initialized u64 fields.
            unsafe {
                std::arch::asm!(
                    "movdqa {lanes}, [{entry}]",
                    entry = in(reg) std::ptr::from_ref(e), lanes = out(xmm_reg) lanes,
                    options(nostack, readonly, preserves_flags),
                );
                let stored = _mm_cvtsi128_si64(lanes) as u64;
                let value = _mm_cvtsi128_si64(_mm_srli_si128::<8>(lanes)) as u64;
                if stored == key { value } else { u64::MAX }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        if e.key == key { e.val } else { u64::MAX }"""
if source.count(old) != 1:
    raise ValueError("Expected the existing cold table slot lookup")
path.write_text(source.replace(old, new))
