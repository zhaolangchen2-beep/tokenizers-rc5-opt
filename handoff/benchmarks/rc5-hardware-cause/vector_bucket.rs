//! Experimental exact BPE buckets for models with an affine rank-to-product map.

use super::pair_map::{MphfMap, filter_hash};
use super::tables::{ID_MASK, SAFE_MASK};

const OVERFLOW: u32 = 1 << 30;
const SAFE: u32 = 1 << 31;
const RANK: u32 = OVERFLOW - 1;
const NONE: u64 = u64::MAX;

#[derive(Clone, Default)]
#[repr(C, align(64))]
struct Bucket {
    tags: [u32; 8],
    values: [u32; 8],
}

struct Layout {
    id_bits: u32,
    bucket_bits: u32,
    bias: u32,
    filter: Box<[u64]>,
    buckets: Box<[Bucket]>,
}

#[inline(always)]
fn low_mask(bits: u32) -> u64 {
    (1u64 << bits) - 1
}

#[inline(always)]
fn crc(key: u64) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    // SAFETY: the cross build enables the CRC extension.
    unsafe { return u64::from(std::arch::aarch64::__crc32cd(0, key)); }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        let mut value = 0u64;
        // SAFETY: this path requires SSE4.2.
        unsafe {
            std::arch::asm!("crc32 {value}, {key}", value = inout(reg) value, key = in(reg) key,
                           options(nomem, nostack, preserves_flags));
        }
        return value;
    }
    #[allow(unreachable_code)]
    crate::utils::perfect_hash::splitmix64(key)
}

#[inline(always)]
fn filter_bits(hash: u64) -> u64 {
    (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63))
}

impl Layout {
    #[inline(always)]
    fn pack(&self, key: u64) -> Option<u64> {
        let left = key >> 32;
        let right = key & u64::from(u32::MAX);
        if left | right > low_mask(self.id_bits) {
            return None;
        }
        Some((left << self.id_bits) | right)
    }

    #[inline(always)]
    fn hash(&self, packed: u64) -> u64 {
        packed ^ crc(packed >> self.bucket_bits)
    }

    #[inline(always)]
    fn filter_index(&self, hash: u64) -> usize {
        (hash >> 12) as usize & (self.filter.len() - 1)
    }

    #[inline(always)]
    fn decode(&self, value: u32) -> u64 {
        let rank = value & RANK;
        (u64::from(rank) << 32) | u64::from(rank + self.bias) |
            if value & SAFE != 0 { SAFE_MASK } else { 0 }
    }

    fn key(&self, bucket: usize, tag: u32) -> u64 {
        let upper = u64::from(tag - 1);
        let lower = (bucket as u64) ^ (crc(upper) & low_mask(self.bucket_bits));
        let packed = (upper << self.bucket_bits) | lower;
        ((packed >> self.id_bits) << 32) | (packed & low_mask(self.id_bits))
    }
}

pub(super) struct ColdPairs {
    layout: Option<Layout>,
    overflow: MphfMap,
}

impl ColdPairs {
    pub(super) fn build(keys: Vec<(u32, u32)>, values: Vec<u64>) -> Self {
        let Some((first, _)) = values.split_first().filter(|_| keys.len() >= 128) else {
            return Self { layout: None, overflow: MphfMap::build(keys, values) };
        };
        let Some(bias) = (*first as u32 & ID_MASK as u32).checked_sub((first >> 32) as u32) else {
            return Self { layout: None, overflow: MphfMap::build(keys, values) };
        };
        let bucket_count = keys.len().div_ceil(6).next_power_of_two();
        let bucket_bits = bucket_count.trailing_zeros();
        let max_id = keys.iter().map(|&(a, b)| a | b).max().unwrap_or(0);
        let id_bits = (32 - max_id.leading_zeros()).max(1);
        let fits = (2 * id_bits).saturating_sub(bucket_bits) < 32 && values.iter().all(|&value| {
            let rank = (value >> 32) as u32;
            rank <= RANK && rank.checked_add(bias) == Some((value & ID_MASK) as u32)
                && value & (1 << 31) == 0
        });
        if !fits {
            return Self { layout: None, overflow: MphfMap::build(keys, values) };
        }
        let words = keys.len().div_ceil(8).next_power_of_two();
        let mut layout = Layout { id_bits, bucket_bits, bias, filter: vec![0; words].into_boxed_slice(),
                                  buckets: vec![Bucket::default(); bucket_count].into_boxed_slice() };
        let mut overflow_keys = Vec::new();
        let mut overflow_values = Vec::new();
        for ((left, right), value) in keys.into_iter().zip(values) {
            let key = (u64::from(left) << 32) | u64::from(right);
            let packed = layout.pack(key).unwrap();
            let hash = layout.hash(packed);
            let (position, filter_hash) = positions(&layout, key, hash);
            layout.filter[position] |= filter_bits(filter_hash);
            let bucket = &mut layout.buckets[hash as usize & (bucket_count - 1)];
            let tag = ((packed >> bucket_bits) as u32) + 1;
            if let Some(index) = bucket.tags.iter().position(|&slot| slot == 0) {
                bucket.tags[index] = tag;
                bucket.values[index] = (value >> 32) as u32 | if value & SAFE_MASK != 0 { SAFE } else { 0 };
            } else {
                bucket.values[0] |= OVERFLOW;
                overflow_keys.push((left, right));
                overflow_values.push(value);
            }
        }
        Self { layout: Some(layout), overflow: MphfMap::build(overflow_keys, overflow_values) }
    }

    #[inline]
    pub(super) fn get(&self, key: u64) -> u64 {
        let Some(layout) = &self.layout else { return self.overflow.get(key) };
        let (position, filter_hash) = positions(layout, key, 0);
        let bits = filter_bits(filter_hash);
        if layout.filter[position] & bits != bits {
            return NONE;
        }
        let Some(packed) = layout.pack(key) else { return NONE };
        let hash = layout.hash(packed);
        let bucket = &layout.buckets[hash as usize & (layout.buckets.len() - 1)];
        let tag = ((packed >> layout.bucket_bits) as u32) + 1;
        if let Some(value) = match_bucket(bucket, tag) {
            return layout.decode(value);
        }
        if bucket.values[0] & OVERFLOW != 0 { self.overflow.get(key) } else { NONE }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.layout.iter().flat_map(|layout| {
            layout.buckets.iter().enumerate().flat_map(move |(index, bucket)| {
                bucket.tags.iter().zip(&bucket.values).filter_map(move |(&tag, &value)| {
                    (tag != 0).then(|| (layout.key(index, tag), layout.decode(value)))
                })
            })
        }).chain(self.overflow.iter())
    }
}

#[inline(always)]
fn positions(layout: &Layout, key: u64, mixed: u64) -> (usize, u64) {
    let _ = mixed;
    let hash = filter_hash(key);
    (layout.filter_index(hash), hash)
}

#[inline(always)]
fn match_bucket(bucket: &Bucket, tag: u32) -> Option<u32> {
    bucket.tags.iter().position(|&stored| stored == tag).map(|i| bucket.values[i])
}

#[cfg(test)]
mod test {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn bpe_affine_buckets_preserve_values_and_membership() {
        for non_affine in [false, true] {
            let expected: BTreeMap<u64, u64> = (0..4096u64)
                .map(|rank| {
                    let key = ((rank / 32) << 32) | (rank * 3);
                    let product = rank + 256 + u64::from(non_affine && rank == 49);
                    let flags = if rank % 3 == 0 { SAFE_MASK } else { 0 };
                    (key, (rank << 32) | product | flags)
                }).collect();
            let (keys, values) = expected.iter().map(|(&k, &v)| (((k >> 32) as u32, k as u32), v)).unzip();
            let table = ColdPairs::build(keys, values);
            assert_eq!(table.layout.is_some(), !non_affine);
            if let Some(layout) = &table.layout {
                assert!(layout.buckets.iter().any(|bucket| bucket.values[0] & OVERFLOW != 0));
            }
            for (&key, &value) in &expected {
                assert_eq!(table.get(key), value);
                assert_eq!(table.get(key + 1), NONE);
            }
            assert_eq!(table.get(u64::MAX), NONE);
            assert_eq!(table.iter().collect::<BTreeMap<_, _>>(), expected);
        }
    }

    #[test]
    fn bpe_affine_buckets_fall_back_for_wide_tags() {
        let keys: Vec<_> = (0..256u32).map(|i| (i + (1 << 29), i * 3)).collect();
        let values: Vec<_> = (0..keys.len() as u64).map(|i| (i << 32) | (i + 256)).collect();
        let table = ColdPairs::build(keys.clone(), values.clone());
        assert!(table.layout.is_none());
        for ((left, right), value) in keys.into_iter().zip(values) {
            let key = (u64::from(left) << 32) | u64::from(right);
            assert_eq!(table.get(key), value);
            assert_eq!(table.get(key + 1), NONE);
        }
    }
}
