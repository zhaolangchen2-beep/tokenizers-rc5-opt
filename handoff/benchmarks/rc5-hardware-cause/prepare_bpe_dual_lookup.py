"""Stage two independent BPE neighbor lookups before publishing their queue updates."""
from pathlib import Path
import sys


root = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe"
variant = sys.argv[2]
if variant not in ("dual", "dualp"):
    raise ValueError(variant)


def replace(name, before, after):
    path = root / name
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError(f"Expected a single anchor in {name}: {before}")
    path.write_text(source.replace(before, after))


prefetch = """        if left_slot != usize::MAX {
            let entry = &self.entries[left_slot];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: entry points inside the exact table.
            unsafe {
                std::arch::asm!("prfm pldl1keep, [{entry}]", entry = in(reg) std::ptr::from_ref(entry),
                               options(nostack, readonly, preserves_flags));
            }
            #[cfg(target_arch = "x86_64")]
            // SAFETY: SSE is available and entry points inside the exact table.
            unsafe {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(entry).cast());
            }
        }
""" if variant == "dualp" else ""

pair_lookup = """
    #[inline(always)]
    pub(super) fn get_two(&self, left: u64, right: u64) -> (u64, u64) {
        let left_hash = filter_hash(left);
        let right_hash = filter_hash(right);
        let mask = self.reject.len() - 1;
        let left_filter = self.reject[(left_hash >> 12) as usize & mask];
        let right_filter = self.reject[(right_hash >> 12) as usize & mask];
        let bits = |hash: u64| (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        let left_bits = bits(left_hash);
        let right_bits = bits(right_hash);

        let left_slot = if left_filter & left_bits == left_bits {
            self.mphf.index(&splitmix64(left))
        } else {
            usize::MAX
        };
""" + prefetch + """        let right_slot = if right_filter & right_bits == right_bits {
            self.mphf.index(&splitmix64(right))
        } else {
            usize::MAX
        };
        let matches = |slot, key| match self.entries.get(slot) {
            Some(Slot { key: stored, val }) if *stored == key => *val,
            _ => u64::MAX,
        };
        (matches(left_slot, left), matches(right_slot, right))
    }
"""

replace("pair_map.rs", "\n}\n\n#[cfg(test)]\nmod test {", pair_lookup + "}\n\n#[cfg(test)]\nmod test {")
replace("tables.rs", "    #[inline(always)]\n    pub fn get_value(", """    #[inline(always)]
    pub(super) fn get_neighbour_values(&self, left: u32, mid: u32, right: u32) -> (u64, u64) {
        if (left | mid) >= 512 && (mid | right) >= 512 {
            self.pair_table.get_two((u64::from(left) << 32) | u64::from(mid),
                                    (u64::from(mid) << 32) | u64::from(right))
        } else {
            (self.get_value(&left, &mid), self.get_value(&mid, &right))
        }
    }

    #[inline(always)]
    pub fn get_value(""")
queue = "merge_hot_cold_queue.rs"
compact = "Entry<I>" in (root / queue).read_text()
entry_type = "Entry<I>" if compact else "Entry"
no_link = "I::NONE" if compact else "NONE"
into_index = ".index()" if compact else " as usize"
signature = f"    fn rewrite_neighbours(self, tables: &BpeTables, entries: &mut [{entry_type}], queue: &mut MergeQueue) {{"
left_guard = f"        if self.left_pair_index != {no_link} {{"
replace(queue, signature + "\n" + left_guard, signature + f"""
        let left = self.left_pair_index{into_index};
        let right = self.right_pair_index{into_index};
        let mid = self.merged_symbol;
        let (left_merge, right_merge) = match (self.left_pair_index != {no_link}, self.right_pair_index != {no_link}) {{
            (true, true) => tables.get_neighbour_values(entries[left].left_symbol, mid, entries[right].right_symbol),
            (true, false) => (tables.get_value(&entries[left].left_symbol, &mid), NO_MERGE),
            (false, true) => (NO_MERGE, tables.get_value(&mid, &entries[right].right_symbol)),
            (false, false) => (NO_MERGE, NO_MERGE),
        }};
""" + left_guard)
replace("merge_hot_cold_queue.rs", "let merge = tables.get_value(&left_pair.left_symbol, &self.merged_symbol);",
        "let merge = left_merge;")
replace("merge_hot_cold_queue.rs", "let merge = tables.get_value(&self.merged_symbol, &right_pair.right_symbol);",
        "let merge = right_merge;")

replace("pair_map.rs", "    #[test]\n    fn test_mphf()", """    #[test]
    fn paired_lookup_matches_individual_lookup() {
        let keys: Vec<_> = (0..2048).map(|i| (1024 + i / 16, 512 + i * 3)).collect();
        let values: Vec<_> = (0..keys.len() as u64).map(|i| (i << 32) | i).collect();
        let table = MphfMap::build(keys.clone(), values);
        for (i, &(a, b)) in keys.iter().enumerate() {
            let left_hit = (u64::from(a) << 32) | u64::from(b);
            let (c, d) = keys[(i * 31 + 7) % keys.len()];
            let right_hit = (u64::from(c) << 32) | u64::from(d);
            for left in [left_hit, left_hit + 1] {
                for right in [right_hit, right_hit + 1] {
                    assert_eq!(table.get_two(left, right), (table.get(left), table.get(right)));
                }
            }
        }
    }

    #[test]
    fn test_mphf()""")
