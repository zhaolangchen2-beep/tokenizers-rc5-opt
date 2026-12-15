"""Reuse Kunpeng's pair-filter CRC for the exact table in an isolated build."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()

def replace(before, after):
    global source
    if source.count(before) != 1:
        raise ValueError(before)
    source = source.replace(before, after)

replace("        // The filter can collide. Exact membership still uses splitmix64 and compares the key.",
        "        // Keep the same CRC32C bits for rejection and for the perfect hash.")
replace("#[derive(Clone)]", """#[inline]
fn index_hash(key: u64, hash: u64) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        // The CRC of a variable low word is invertible for a fixed high word:
        // the CRC32C polynomial has degree 32 and a nonzero constant term.
        // XORing the high word with the CRC spreads the highest bits without
        // losing information: the original high word is recovered by XOR.
        let high = (key >> 32) ^ hash;
        (high << 32) | hash
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
    {
        let _ = key;
        hash
    }
}

#[derive(Clone)]""")
replace("        // The packed pair key is unique and splitmix64 is bijective.",
        "        // The packed pair key and the index hash are both one-to-one.")
replace("            .map(|(a, b)| splitmix64((*a as u64) << 32 | *b as u64))",
        """            .map(|&(a, b)| {
                let key = (u64::from(a) << 32) | u64::from(b);
                index_hash(key, filter_hash(key))
            })""")
replace("        let slot = self.mphf.index(&splitmix64(key));",
        "        let slot = self.mphf.index(&index_hash(key, hash));")
path.write_text(source)
