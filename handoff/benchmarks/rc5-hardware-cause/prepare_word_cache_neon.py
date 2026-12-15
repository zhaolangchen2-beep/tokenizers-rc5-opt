"""Use AArch64's one-instruction byte-mask narrowing for word-cache tags."""
from pathlib import Path
import sys


path = Path(sys.argv[1]) / "tokenizers/tk-encode/src/utils/word_cache.rs"
source = path.read_text()


def replace(before, after):
    global source
    if source.count(before) != 1:
        raise ValueError(f"Expected a single anchor: {before}")
    source = source.replace(before, after)


replace("use wide::i8x16;", """#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
use wide::i8x16;""")
replace("    fn find_matches_and_first_empty(&self, needle: u8) -> (SlotSet, Option<usize>) {", """    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    fn find_matches_and_first_empty(&self, needle: u8) -> (SlotSet, Option<usize>) {""")
replace("""        (candidates, first_empty)
    }
}

#[derive(Clone, Copy)]
struct SlotSet {
    mask: u16,""", """        (candidates, first_empty)
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[inline]
    fn find_matches_and_first_empty(&self, needle: u8) -> (SlotSet, Option<usize>) {
        use std::arch::aarch64::*;

        // SAFETY: AArch64 has NEON, and `window` holds exactly 16 initialized bytes.
        let (matches, empty) = unsafe {
            let tags = vld1q_u8(self.window.as_ptr());
            let narrow = |lanes: uint8x16_t| {
                let nibbles = vshrn_n_u16::<4>(vreinterpretq_u16_u8(lanes));
                vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles))
            };
            (narrow(vceqq_u8(tags, vdupq_n_u8(needle))), narrow(vceqzq_u8(tags)))
        };
        // SHRN maps each byte to its own nibble. Keep one bit so iteration visits it once.
        let candidates = SlotSet {
            mask: matches & !empty & empty.wrapping_sub(1) & 0x1111_1111_1111_1111,
            offset: self.offset,
        };
        let first_empty = (empty != 0).then(|| self.offset + (empty.trailing_zeros() / 4) as usize);
        (candidates, first_empty)
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
type TagMask = u64;
#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
type TagMask = u16;

#[derive(Clone, Copy)]
struct SlotSet {
    mask: TagMask,""")
replace("        let slot = self.mask.trailing_zeros() as usize;", """        let slot = self.mask.trailing_zeros() as usize;
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let slot = slot / 4;""")
path.write_text(source)
