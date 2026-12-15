//! Experimental exact, cache-line-sized cold table with an MPHF overflow.

use super::pair_map::MphfMap;
use super::tables::{ID_MASK, SAFE_MASK};

const MIX: u64 = 0x9E3779B97F4A7C15;
const UNMIX: u64 = 0xF1DE83E19937733D;
const OCCUPIED: u64 = 1 << 62;
const OVERFLOW: u64 = 1 << 63;
const PAYLOAD: u64 = OCCUPIED - 1;

#[repr(align(64))]
#[derive(Clone, Default)]
struct Line([u64; 8]);

struct Layout {
    symbol_bits: u32,
    bucket_bits: u32,
    rank_bits: u32,
}

impl Layout {
    fn position(&self, left: u32, right: u32) -> Option<(usize, u64)> {
        let id_max = mask(self.symbol_bits);
        if u64::from(left | right) > id_max {
            return None;
        }
        let packed = (u64::from(left) << self.symbol_bits) | u64::from(right);
        let mixed = (packed ^ (packed >> self.symbol_bits)).wrapping_mul(MIX) & mask(2 * self.symbol_bits);
        Some(((mixed & mask(self.bucket_bits)) as usize, mixed >> self.bucket_bits))
    }

    fn key(&self, bucket: usize, tag: u64) -> u64 {
        let mixed = (tag << self.bucket_bits) | bucket as u64;
        let folded = mixed.wrapping_mul(UNMIX) & mask(2 * self.symbol_bits);
        let packed = folded ^ (folded >> self.symbol_bits);
        ((packed >> self.symbol_bits) << 32) | (packed & mask(self.symbol_bits))
    }

    fn tag_shift(&self) -> u32 {
        self.symbol_bits + self.rank_bits + 1
    }

    fn entry(&self, tag: u64, value: u64) -> u64 {
        let product = value & ID_MASK;
        let safe = u64::from(value & SAFE_MASK != 0);
        OCCUPIED | (tag << self.tag_shift()) | ((value >> 32) << (self.symbol_bits + 1))
            | (safe << self.symbol_bits) | product
    }

    fn value(&self, entry: u64) -> u64 {
        let rank = (entry >> (self.symbol_bits + 1)) & mask(self.rank_bits);
        let flags = if entry & (1 << self.symbol_bits) != 0 { SAFE_MASK } else { 0 };
        (rank << 32) | flags | (entry & mask(self.symbol_bits))
    }
}

fn mask(bits: u32) -> u64 {
    (1u64 << bits) - 1
}

pub(super) struct ColdPairs {
    compact: Option<(Layout, Box<[Line]>)>,
    overflow: MphfMap,
}

impl ColdPairs {
    pub(super) fn build(keys: Vec<(u32, u32)>, values: Vec<u64>) -> Self {
        let buckets = keys.len().div_ceil(6).max(1).next_power_of_two();
        let max_operand = keys.iter().map(|&(left, right)| left | right).max().unwrap_or(0);
        let max_product = values.iter().map(|value| value & ID_MASK).max().unwrap_or(0) as u32;
        let symbol_bits = (32 - (max_operand | max_product).leading_zeros()).max(1);
        let rank_bits = values.iter().map(|value| 32 - ((value >> 32) as u32).leading_zeros())
            .max().unwrap_or(0);
        let bucket_bits = buckets.trailing_zeros();
        let tag_bits = (2 * symbol_bits).saturating_sub(bucket_bits);
        if keys.len() < 128 || symbol_bits > 30 || tag_bits + rank_bits + symbol_bits + 1 > 62 {
            return Self { compact: None, overflow: MphfMap::build(keys, values) };
        }
        let layout = Layout { symbol_bits, rank_bits, bucket_bits };
        let mut lines = vec![Line::default(); buckets];
        let mut overflow_keys = Vec::new();
        let mut overflow_values = Vec::new();
        for (key, value) in keys.into_iter().zip(values) {
            let (bucket, tag) = layout.position(key.0, key.1).unwrap();
            let line = &mut lines[bucket].0;
            if let Some(slot) = line.iter_mut().find(|slot| **slot & OCCUPIED == 0) {
                *slot = layout.entry(tag, value);
            } else {
                line[0] |= OVERFLOW;
                overflow_keys.push(key);
                overflow_values.push(value);
            }
        }
        Self {
            compact: Some((layout, lines.into_boxed_slice())),
            overflow: MphfMap::build(overflow_keys, overflow_values),
        }
    }

    #[inline]
    pub(super) fn get(&self, key: u64) -> u64 {
        let Some((layout, lines)) = &self.compact else { return self.overflow.get(key) };
        let Some((bucket, tag)) = layout.position((key >> 32) as u32, key as u32) else { return u64::MAX };
        let line = &lines[bucket].0;
        let expected = (OCCUPIED >> layout.tag_shift()) | tag;
        for &slot in line {
            if ((slot & !OVERFLOW) >> layout.tag_shift()) == expected {
                return layout.value(slot & PAYLOAD);
            }
        }
        if line[0] & OVERFLOW != 0 { self.overflow.get(key) } else { u64::MAX }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        let inline = self.compact.iter().flat_map(|(layout, lines)| {
            lines.iter().enumerate().flat_map(move |(bucket, line)| {
                line.0.iter().filter(|&&slot| slot & OCCUPIED != 0).map(move |&slot| {
                    let entry = slot & PAYLOAD;
                    (layout.key(bucket, entry >> layout.tag_shift()), layout.value(entry))
                })
            })
        });
        inline.chain(self.overflow.iter())
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn bpe_quotient_preserves_membership_rank_and_iteration() {
        let expected: BTreeMap<u64, u64> = (0..1024u64)
            .map(|i| ((i << 32) | ((i * 17) % 1237), (i << 32) | SAFE_MASK | (i + 1237)))
            .collect();
        let (keys, values) = expected.iter().map(|(&key, &value)| (((key >> 32) as u32, key as u32), value)).unzip();
        let table = ColdPairs::build(keys, values);
        assert!(table.compact.is_some());
        for left in 0..1032u64 {
            for right in 0..1248u64 {
                let key = (left << 32) | right;
                assert_eq!(table.get(key), expected.get(&key).copied().unwrap_or(u64::MAX));
            }
        }
        assert_eq!(table.iter().collect::<BTreeMap<_, _>>(), expected);
        assert_eq!(table.get(u64::MAX), u64::MAX);
    }
}
