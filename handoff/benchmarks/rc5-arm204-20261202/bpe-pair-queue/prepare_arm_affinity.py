"""Apply isolated pair lookup experiments to the combined RC5 source."""

from argparse import ArgumentParser
from pathlib import Path

from prepare_bpe_experiment import Source


def crc_filter(source):
    replace = source.replace
    replace("pair_map.rs", "#[derive(Clone)]", """#[inline]
fn filter_hash(key: u64) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        // The filter can collide. Exact membership still uses splitmix64 and compares the key.
        unsafe { std::arch::aarch64::__crc32cd(0, key) as u64 }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
    {
        splitmix64(key)
    }
}

#[derive(Clone)]""")
    replace("pair_map.rs", "        for &hash in &h_keys {", """        for &(left, right) in &keys {
            let hash = filter_hash((u64::from(left) << 32) | u64::from(right));""")
    replace("pair_map.rs", "        let hash = splitmix64(key);", "        let hash = filter_hash(key);")
    replace("pair_map.rs", "        let slot = self.mphf.index(&hash);",
            "        let slot = self.mphf.index(&splitmix64(key));")


def interleave_filters(source):
    replace = source.replace
    replace("pair_map.rs", """        let filter_slot = (hash >> 12) as usize & (self.reject.len() - 1);
        let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        if self.reject[filter_slot] & bits != bits {
            return u64::MAX;
        }
        let slot = self.mphf.index(&hash);""", """        if !self.may_contain(hash) {
            return u64::MAX;
        }
        self.lookup(key, hash)
    }

    #[inline(always)]
    fn may_contain(&self, hash: u64) -> bool {
        let filter_slot = (hash >> 12) as usize & (self.reject.len() - 1);
        let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        self.reject[filter_slot] & bits == bits
    }

    #[inline(always)]
    pub(super) fn get_two(&self, left: u64, right: u64) -> (u64, u64) {
        let left_hash = splitmix64(left);
        let right_hash = splitmix64(right);
        let left_may_match = self.may_contain(left_hash);
        let right_may_match = self.may_contain(right_hash);
        let left_value = if left_may_match { self.lookup(left, left_hash) } else { u64::MAX };
        let right_value = if right_may_match { self.lookup(right, right_hash) } else { u64::MAX };
        (left_value, right_value)
    }

    #[inline(always)]
    fn lookup(&self, key: u64, hash: u64) -> u64 {
        let slot = self.mphf.index(&hash);""")
    replace("tables.rs", "    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {",
            """    pub(super) fn get_neighbour_values(&self, left: u32, merged: u32, right: u32) -> (u64, u64) {
        if merged >= 512 || left.min(right) >= 512 {
            let left_key = (u64::from(left) << 32) | u64::from(merged);
            let right_key = (u64::from(merged) << 32) | u64::from(right);
            self.pair_table.get_two(left_key, right_key)
        } else {
            (self.get_value(&left, &merged), self.get_value(&merged, &right))
        }
    }

    #[inline(always)]
    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {""")
    replace("merge_hot_cold_queue.rs", """        if self.left_pair_index != NONE {
            // the pair to the left becomes (its own left symbol, merged_symbol)""",
            """        let both = (self.left_pair_index != NONE && self.right_pair_index != NONE)
            .then(|| tables.get_neighbour_values(
                entries[self.left_pair_index as usize].left_symbol,
                self.merged_symbol,
                entries[self.right_pair_index as usize].right_symbol,
            ));
        if self.left_pair_index != NONE {
            // the pair to the left becomes (its own left symbol, merged_symbol)""")
    replace("merge_hot_cold_queue.rs",
            "let merge = tables.get_value(&left_pair.left_symbol, &self.merged_symbol);",
            """let merge = both.map_or_else(
                || tables.get_value(&left_pair.left_symbol, &self.merged_symbol), |values| values.0);""")
    replace("merge_hot_cold_queue.rs",
            "let merge = tables.get_value(&self.merged_symbol, &right_pair.right_symbol);",
            """let merge = both.map_or_else(
                || tables.get_value(&self.merged_symbol, &right_pair.right_symbol), |values| values.1);""")
    replace("pair_map.rs", "    #[test]\n    fn splitmix_filter_preserves_dense_and_sparse_pair_sets()",
            """    #[test]
    fn two_lookups_match_independent_lookups() {
        let keys: Vec<_> = (0..2048).map(|i| (512 + i, i * 31)).collect();
        let values: Vec<_> = (0..2048).collect();
        let table = MphfMap::build(keys, values);
        for index in 0..2048u64 {
            let key = ((512 + index) << 32) | (index * 31);
            let missing = key ^ (1 << 63);
            for (left, right) in [(key, key), (key, missing), (missing, key), (missing, missing)] {
                assert_eq!(table.get_two(left, right), (table.get(left), table.get(right)));
            }
        }
    }

    #[test]
    fn splitmix_filter_preserves_dense_and_sparse_pair_sets()""")


def finer_shards(source):
    parallel = "tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs"
    source.replace(parallel, "const BPE_SHARD_TARGET_BYTES: usize = 128 * 1024;",
                   "const BPE_SHARD_TARGET_BYTES: usize = 48 * 1024;")
    source.replace(parallel, "(pool.current_num_threads() * 2).min(",
                   "(pool.current_num_threads() * 4).min(")


def crc_finer_shards(source):
    crc_filter(source)
    finer_shards(source)


def shard_capacity(source):
    finer_shards(source)
    parallel = "tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs"
    source.replace(parallel, "let mut tokens = Vec::with_capacity(shard.spans().len());", """let spans = shard.spans();
                let bytes = spans.last().unwrap().end - spans[0].start;
                // Reserve one output token per three bytes for this long-input path.
                let mut tokens = Vec::with_capacity(spans.len().max(bytes as usize / 3));""")


if __name__ == "__main__":
    parser = ArgumentParser()
    variants = {"arm-interleave": interleave_filters, "arm-crc": crc_filter,
                "arm-finer-shards": finer_shards, "arm-crc-finer": crc_finer_shards,
                "arm-shard-capacity": shard_capacity}
    parser.add_argument("variant", choices=variants)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    variants[args.variant](Source(args.root))
