"""Try a four-key sorted NEON buffer before spilling to the existing binary heap."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()


def replace(before, after):
    global source
    if source.count(before) != 1:
        raise ValueError(before)
    source = source.replace(before, after)


replace("#[derive(Default)]\npub(crate) struct MergeQueue", "pub(crate) struct MergeQueue")
replace("    /// Stores the only hot key when the heap is empty.\n    hot_single: Option<u64>,",
        """    /// Sorted keys followed by empty sentinels while the heap is empty.
    hot_inline: [u64; 4],""")
replace("impl MergeQueue {", """impl Default for MergeQueue {
    fn default() -> Self {
        Self {
            cold: Vec::new(),
            hot: Vec::new(),
            hot_inline: [EMPTY_KEY; 4],
            cold_cursor: 0,
        }
    }
}

impl MergeQueue {""")
replace("        self.hot_single = None;", "        self.hot_inline = [EMPTY_KEY; 4];")
start = source.index("        } else if let Some(previous)")
stop = source.index("\n    }", start)
source = source[:start] + """        } else if self.hot_inline[3] != EMPTY_KEY {
            self.hot.extend(self.hot_inline);
            self.hot_inline = [EMPTY_KEY; 4];
            heappush(&mut self.hot, key);
        } else {
            insert_neon(&mut self.hot_inline, key);
        }""" + source[stop:]
start = source.index("        let hot_key = self")
stop = source.index("        if cold_key <= hot_key", start)
source = source[:start] + """        let hot_key = self.hot.first().copied().unwrap_or(self.hot_inline[0]);
""" + source[stop:]
replace("""            if let Some(single) = self.hot_single.take() {
                return Some(single);
            }
            let head = heappop(&mut self.hot);
            if self.hot.len() == 1 {
                self.hot_single = self.hot.pop();
            }
            Some(head)""", """            if self.hot.is_empty() {
                self.hot_inline = [self.hot_inline[1], self.hot_inline[2],
                                   self.hot_inline[3], EMPTY_KEY];
                return Some(hot_key);
            }
            let head = heappop(&mut self.hot);
            if self.hot.len() == 4 {
                self.hot.sort_unstable();
                self.hot_inline.copy_from_slice(&self.hot);
                self.hot.clear();
            }
            Some(head)""")
replace("// Binary heap vendored", """/// Inserting into a sorted list clamps the new key to the interval between
/// the old predecessor and the old value at each lane.
#[inline(always)]
fn insert_neon(keys: &mut [u64; 4], key: u64) {
    use std::arch::aarch64::*;

    // AArch64 has NEON and both accesses cover two lanes inside the array.
    unsafe {
        let lower = vld1q_u64(keys.as_ptr());
        let upper = vld1q_u64(keys.as_ptr().add(2));
        let value = vdupq_n_u64(key);
        let preceding_lower = vextq_u64::<1>(vdupq_n_u64(0), lower);
        let preceding_upper = vextq_u64::<1>(lower, upper);
        let lo = vbslq_u64(vcgtq_u64(value, preceding_lower), value, preceding_lower);
        let hi = vbslq_u64(vcgtq_u64(value, preceding_upper), value, preceding_upper);
        vst1q_u64(keys.as_mut_ptr(), vbslq_u64(vcgtq_u64(lo, lower), lower, lo));
        vst1q_u64(keys.as_mut_ptr().add(2), vbslq_u64(vcgtq_u64(hi, upper), upper, hi));
    }
}

// Binary heap vendored""")
path.write_text(source)
