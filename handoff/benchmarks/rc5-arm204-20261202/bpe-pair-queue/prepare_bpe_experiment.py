"""Apply experimental changes to an isolated archive of RC5."""

from argparse import ArgumentParser
from pathlib import Path


class Source:
    def __init__(self, root):
        self.root = root
        self.bpe = root / "tokenizers/tk-encode/src/models/bpe"

    def replace(self, file, old, new):
        file = Path(file)
        path = self.bpe / file.name if file.parent == Path(".") else self.root / file
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise ValueError(f"Expected exactly one anchor in {path}: {old}")
        path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def diagnostics(source):
    def rep(file, old, new):
        source.replace(file, old, new)

    (source.bpe / "pair_queue_diag.rs").write_bytes(Path(__file__).with_name("pair_queue_diag.rs").read_bytes())
    rep("mod.rs", "mod pair_map;", "mod pair_map;\n#[doc(hidden)]\npub mod pair_queue_diag;")
    rep(
        "model.rs", "if sequence.len() > gate as usize {",
        """let use_queue = sequence.len() > gate as usize;
        super::pair_queue_diag::begin(sequence.len(), bytes[content_start(bytes)], use_queue);
        if use_queue {""",
    )
    rep(
        "model.rs", "merge_multipass(&self.tables, symbols, first_merge);\n        }",
        "merge_multipass(&self.tables, symbols, first_merge);\n        }\n        super::pair_queue_diag::end();",
    )
    rep(
        "tables.rs", "        if (a | b) < 512 {\n",
        """        let dense = (a | b) < 512;
        let key = ((*a as u64) << 32) | *b as u64;
        let value = if dense {
""",
    )
    rep(
        "tables.rs", "            self.pair_table.get(((*a as u64) << 32) | *b as u64)\n        }",
        """            self.pair_table.get(key)
        };
        super::pair_queue_diag::pair(dense, key, value);
        value""",
    )
    rep("merge_hot_cold_queue.rs", "if entry.rank as u64 != key >> 32 {", """if entry.rank as u64 != key >> 32 {
            super::pair_queue_diag::queue(true, 0);""")
    rep(
        "merge_hot_cold_queue.rs", "        entries[index].rank = DEAD_RANK;",
        """        super::pair_queue_diag::queue(
            false, u8::from(entry.left_pair_index != NONE) + u8::from(entry.right_pair_index != NONE),
        );
        entries[index].rank = DEAD_RANK;""",
    )
    rep(
        "bindings/python/src/compiled.rs", "        match output {\n            Output::Encoding",
        """        tk::models::bpe::pair_queue_diag::report();
        match output {
            Output::Encoding""",
    )
    rep(
        "bindings/python/src/compiled.rs", "        let encoding = py\n            .detach(|| self.encode_one(input, &options))",
        """        tk::models::bpe::pair_queue_diag::start();
        let encoding = py
            .detach(|| self.encode_one(input, &options))""",
    )


def gate(source, minimum=8):
    source.replace(
        "model.rs", "    b2g\n}", """    if let Some(gate) = std::env::var("RC5_EXPERIMENT_E4_E9_GATE")
        .ok().and_then(|text| text.parse::<u16>().ok()).filter(|gate| (MINIMUM..=96).contains(gate))
    {
        b2g[0xe4..=0xe9].fill(gate);
    }
    b2g
}""".replace("MINIMUM", str(minimum)),
    )


def cache(source):
    source.replace(
        "pair_map.rs", "use std::cmp;", """use std::cmp;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

const CACHE_SIZE: usize = 1024;
const EMPTY: u64 = u64::MAX;
static NEXT_TABLE_ID: AtomicU64 = AtomicU64::new(1);

struct NegativePairs {
    table_id: u64,
    keys: [u64; CACHE_SIZE],
}

thread_local! {
    static NEGATIVE_PAIRS: RefCell<NegativePairs> = const { RefCell::new(NegativePairs {
        table_id: 0, keys: [EMPTY; CACHE_SIZE],
    }) };
}""",
    )
    source.replace("pair_map.rs", "pub struct MphfMap {", "pub struct MphfMap {\n    table_id: u64,")
    source.replace(
        "pair_map.rs", "        let new = Self {",
        """        let table_id = NEXT_TABLE_ID.fetch_add(1, Ordering::Relaxed);
        assert_ne!(table_id, 0, "pair table identifier overflow");
        let new = Self {
            table_id,""",
    )
    source.replace("pair_map.rs", "new.get((k.0", "new.get_uncached((k.0")
    source.replace(
        "pair_map.rs", "    pub fn get(&self, key: u64) -> u64 {", """    pub fn get(&self, key: u64) -> u64 {
        let index = (((key ^ key.rotate_left(23)).wrapping_mul(0x9e3779b97f4a7c15)) >> 52)
            as usize & (CACHE_SIZE - 1);
        NEGATIVE_PAIRS.with_borrow_mut(|cache| {
            if cache.table_id != self.table_id {
                cache.table_id = self.table_id;
                cache.keys.fill(EMPTY);
            }
            if cache.keys[index] == key {
                return EMPTY;
            }
            let value = self.get_uncached(key);
            if value == EMPTY {
                cache.keys[index] = key;
            }
            value
        })
    }

    #[inline]
    fn get_uncached(&self, key: u64) -> u64 {""",
    )


def filter_variant(source, mode):
    source.replace("pair_map.rs", "pub struct MphfMap {", "pub struct MphfMap {\n    reject: Box<[u64]>,")
    if mode == "filter-left":
        build = """        let mut reject = vec![0u64; keys.iter().map(|&(left, _)| left as usize + 1).max().unwrap_or(0)];
        for &(left, right) in &keys {
            reject[left as usize] |= 1u64 << ((right ^ (right >> 7)) & 63);
        }
"""
        query = """        let left = (key >> 32) as usize;
        let right = key as u32;
        let bit = 1u64 << ((right ^ (right >> 7)) & 63);
        if self.reject.get(left).copied().unwrap_or(0) & bit == 0 {
            return u64::MAX;
        }
        let slot = self.mphf.index(&self.hasher.hash_one(key));"""
    elif mode in ("filter-bit", "diagnostics-bit"):
        build = """        let words = keys.len().div_ceil(8).max(1).next_power_of_two();
        let mut reject = vec![0u64; words];
        for &hash in &h_keys {
            let slot = (hash >> 6) as usize & (words - 1);
            reject[slot] |= 1u64 << (hash & 63);
        }
"""
        query = """        let hash = self.hasher.hash_one(key);
        let filter_slot = (hash >> 6) as usize & (self.reject.len() - 1);
        if (self.reject[filter_slot] >> (hash & 63)) & 1 == 0 {
            return u64::MAX;
        }
        let slot = self.mphf.index(&hash);"""
    else:
        build = """        let words = keys.len().div_ceil(8).max(1).next_power_of_two();
        let mut reject = vec![0u64; words];
        for &hash in &h_keys {
            let slot = (hash >> 12) as usize & (words - 1);
            let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
            reject[slot] |= bits;
        }
"""
        query = """        let hash = self.hasher.hash_one(key);
        let filter_slot = (hash >> 12) as usize & (self.reject.len() - 1);
        let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        if self.reject[filter_slot] & bits != bits {
            return u64::MAX;
        }
        let slot = self.mphf.index(&hash);"""
    if mode == "filter-early":
        query = """        let hash = self.hasher.hash_one(key);
        let filter_slot = (hash >> 12) as usize & (self.reject.len() - 1);
        let word = self.reject[filter_slot];
        if (word >> (hash & 63)) & 1 == 0 || (word >> ((hash >> 6) & 63)) & 1 == 0 {
            return u64::MAX;
        }
        let slot = self.mphf.index(&hash);"""
    source.replace(
        "pair_map.rs", "        let new = Self {",
        build + "        let new = Self {\n            reject: reject.into_boxed_slice(),",
    )
    if mode.startswith("diagnostics-"):
        query = query.replace(
            "            return u64::MAX;",
            "            super::pair_queue_diag::filtered();\n            return u64::MAX;",
        )
    source.replace("pair_map.rs", "        let slot = self.mphf.index(&self.hasher.hash_one(key));", query)


def splitmix_filter(source, instrument):
    if instrument:
        diagnostics(source)
    filter_variant(source, "diagnostics-block" if instrument else "filter-block")
    rep = source.replace
    rep("pair_map.rs", "use ahash::RandomState;", "use crate::utils::perfect_hash::splitmix64;")
    path = source.bpe / "pair_map.rs"
    text = path.read_text(encoding="utf-8")
    start = text.index("// Fixed seeds")
    end = text.index("#[derive(Clone)]", start)
    rep("pair_map.rs", text[start:end], "")
    rep("pair_map.rs", "    hasher: RandomState,\n", "")
    rep("pair_map.rs", "        let hasher = RandomState::with_seeds(SEEDS[0], SEEDS[1], SEEDS[2], SEEDS[3]);\n", "")
    rep("pair_map.rs", "            hasher,\n", "")
    rep("pair_map.rs", "hasher.hash_one((*a as u64) << 32 | *b as u64)", "splitmix64((*a as u64) << 32 | *b as u64)")
    rep("pair_map.rs", "self.hasher.hash_one(key)", "splitmix64(key)")
    text = path.read_text(encoding="utf-8")
    start = text.index("        // 2. A perfect hash")
    end = text.index("        // 3. Build", start)
    rep("pair_map.rs", text[start:end], "        // The packed pair key is unique and splitmix64 is bijective.\n\n")
    rep("pair_map.rs", "    #[test]\n    fn test_mphf() {", """    #[test]
    fn splitmix_filter_preserves_dense_and_sparse_pair_sets() {
        let keys: Vec<(u32, u32)> = (0..2048).map(|i| (512, i))
            .chain((0..1024).map(|i| (1024 + i, i * 65537)))
            .collect();
        let values: Vec<u64> = (0..keys.len() as u64).map(|i| (i << 32) | i).collect();
        let table = MphfMap::build(keys.clone(), values.clone());
        for ((left, right), value) in keys.into_iter().zip(values) {
            let key = (u64::from(left) << 32) | u64::from(right);
            assert_eq!(table.get(key), value);
            assert_eq!(table.get(key ^ (1 << 63)), u64::MAX);
        }
        assert_eq!(table.iter().count(), 3072);
    }

    #[test]
    fn test_mphf() {""")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "variant", choices=(
            "diagnostics", "diagnostics-block", "diagnostics-bit", "gate", "gate-low", "cache",
            "filter-left", "filter-block", "filter-bit", "filter-early",
            "splitmix-filter", "diagnostics-splitmix",
        )
    )
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = Source(args.source)
    if args.variant in ("splitmix-filter", "diagnostics-splitmix"):
        splitmix_filter(source, args.variant.startswith("diagnostics"))
    elif args.variant == "gate-low":
        gate(source, minimum=4)
    elif args.variant.startswith("diagnostics-"):
        diagnostics(source)
        filter_variant(source, args.variant)
    elif args.variant.startswith("filter-"):
        filter_variant(source, args.variant)
    else:
        {"diagnostics": diagnostics, "gate": gate, "cache": cache}[args.variant](source)
