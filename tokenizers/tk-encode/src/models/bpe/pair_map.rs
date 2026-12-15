//! Merge lookup for pairs outside the dense grid: a perfect-hash map from a packed
//! `(left, right)` pair of internal ids to the pair's packed merge value. The `tables` module
//! documents the value layout.
use crate::utils::perfect_hash::{Mphf, splitmix64};
use ptr_hash::PtrHashParams;
use std::cmp;

#[inline]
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

#[derive(Clone)]
#[repr(C, align(16))]
struct Slot {
    key: u64, // holds (a << 32 | b), u64::MAX when the slot is empty
    val: u64, // the pair's packed merge value
}

pub struct MphfMap {
    reject: Box<[u64]>,
    mphf: Mphf,
    entries: Box<[Slot]>,
}

impl MphfMap {
    pub fn build(keys: Vec<(u32, u32)>, values: Vec<u64>) -> Self {
        assert!(
            keys.len() == values.len(),
            "Keys and values must be of same lengths"
        );

        // The packed pair key is unique and splitmix64 is bijective.
        let h_keys: Vec<u64> = keys
            .iter()
            .map(|(a, b)| splitmix64((*a as u64) << 32 | *b as u64))
            .collect();

        // Build the non-minimal perfect hash and query it with `.index()`.
        let params = PtrHashParams::default_fast();
        let mphf = Mphf::new(&h_keys, params);
        // At least one slot: a small vocab can have every merge inside the dense grid, and an
        // empty slab would make `get` index out of bounds. u64::MAX is never a real key (that
        // needs both operands to be u32::MAX), so the lone slot always misses.
        let n_slots = cmp::max(mphf.max_index(), 1);
        // Place each pair and its merge value at its MPHF slot.
        let mut entries = vec![
            Slot {
                key: u64::MAX,
                val: u64::MAX
            };
            n_slots
        ];
        for (pos, (a, b)) in keys.iter().enumerate() {
            let hash = h_keys[pos];
            let slot = mphf.index(&hash);
            let val = values[pos];
            entries[slot] = Slot {
                key: (*a as u64) << 32 | *b as u64,
                val,
            };
        }

        // Store both filter bits in the same word so a rejection needs one load.
        let words = keys.len().div_ceil(8).max(1).next_power_of_two();
        let mut reject = vec![0u64; words];
        for &(left, right) in &keys {
            let hash = filter_hash((u64::from(left) << 32) | u64::from(right));
            let slot = (hash >> 12) as usize & (words - 1);
            let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
            reject[slot] |= bits;
        }
        let new = Self {
            reject: reject.into_boxed_slice(),
            mphf,
            entries: entries.into_boxed_slice(),
        };

        for (k, v) in keys.iter().zip(values) {
            // we check that we keys and values were properly sorted
            assert_eq!(
                new.get((k.0 as u64) << 32 | k.1 as u64),
                v,
                "The values stored for one of the keys is wrong. This probably means a wrong index in values"
            );
        }
        new
    }
    /// Every live entry, as `(packed key, packed value)`.
    ///
    /// Slot order, which is arbitrary -- a caller that wants the merge list back sorts by the rank
    /// in the value's high half. Enumerable at all because each slot stores its own key for the
    /// query-time check, so the perfect hash never has to be inverted.
    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        // `u64::MAX` needs both operands to be `u32::MAX`, so it is never a real key -- the same
        // fact `build` relies on to leave unused slots empty.
        self.entries
            .iter()
            .filter(|e| e.key != u64::MAX)
            .map(|e| (e.key, e.val))
    }

    #[inline]
    // from the key pair, returns the rank, the flags and the new id.
    pub fn get(&self, key: u64) -> u64 {
        let hash = filter_hash(key);
        let filter_slot = (hash >> 12) as usize & (self.reject.len() - 1);
        let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        if self.reject[filter_slot] & bits != bits {
            return u64::MAX;
        }
        let slot = self.mphf.index(&splitmix64(key));
        let e = &self.entries[slot];
        if e.key == key { e.val } else { u64::MAX }
    }
}

#[cfg(test)]
mod test {
    use crate::models::bpe::{MergeMap, pair_map::MphfMap};

    #[test]
    fn splitmix_filter_preserves_dense_and_sparse_pair_sets() {
        let keys: Vec<(u32, u32)> = (0..2048)
            .map(|i| (512, i))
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
    fn test_mphf() {
        let mut merges = MergeMap::new();
        merges.insert((1, 2), (1, 5));
        merges.insert((1, 5), (4, 1));

        let (keys, values): (Vec<(u32, u32)>, Vec<u64>) = merges
            .iter()
            .map(|((a, b), (rank, id))| ((*a, *b), (*rank as u64) << 32 | (*id as u64)))
            .unzip();
        let pair_table = MphfMap::build(keys, values);
        let value = 1u64 << 32 | 5_u64;
        assert_eq!(pair_table.get(1u64 << 32 | 2u64), value);
    }
}
