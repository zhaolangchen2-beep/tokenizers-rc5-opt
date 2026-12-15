//! Experiment: answer empty and one-partner cold rows without hashing.

use super::pair_map::MphfMap;
use super::tables::{ID_MASK, SAFE_MASK};

const USE_RIGHT: bool = DIRECT_USE_RIGHT;
const SINGLE: u64 = 1 << 63;
const MANY: u64 = 1;
const SYMBOL_BITS: u32 = 20;
const SYMBOL_MASK: u64 = (1 << SYMBOL_BITS) - 1;
const SAFE_SHIFT: u32 = 2 * SYMBOL_BITS;
const RANK_SHIFT: u32 = SAFE_SHIFT + 1;
const RANK_LIMIT: u64 = 1 << (63 - RANK_SHIFT);

pub(super) struct ColdPairs {
    rows: Option<Box<[u64]>>,
    many: MphfMap,
}

impl ColdPairs {
    pub(super) fn build(keys: Vec<(u32, u32)>, values: Vec<u64>) -> Self {
        let row_count = keys.iter().map(|&(a, b)| split(a, b).0 as usize + 1).max().unwrap_or(0);
        let wide_key = keys.iter().any(|&(a, b)| u64::from(a | b) > SYMBOL_MASK);
        let wide_value = values.iter().any(|v| v >> 32 >= RANK_LIMIT || v & ID_MASK > SYMBOL_MASK);
        if wide_key || wide_value || row_count > keys.len().saturating_mul(3) {
            return Self { rows: None, many: MphfMap::build(keys, values) };
        }

        let mut rows = vec![0; row_count];
        for (&(a, b), &value) in keys.iter().zip(&values) {
            let (row, partner) = split(a, b);
            let slot = &mut rows[row as usize];
            *slot = if *slot == 0 { pack(partner, value) } else { MANY };
        }

        let (keys, values) = keys.into_iter().zip(values)
            .filter(|&((a, b), _)| rows[split(a, b).0 as usize] == MANY)
            .unzip();
        Self { rows: Some(rows.into_boxed_slice()), many: MphfMap::build(keys, values) }
    }

    #[inline]
    pub(super) fn get(&self, key: u64) -> u64 {
        let Some(rows) = &self.rows else { return self.many.get(key) };
        let (row, partner) = split((key >> 32) as u32, key as u32);
        let entry = rows.get(row as usize).copied().unwrap_or(0);
        if entry == MANY {
            self.many.get(key)
        } else if entry & SINGLE != 0 && entry & SYMBOL_MASK == u64::from(partner) {
            value(entry)
        } else {
            u64::MAX
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        let rows = self.rows.as_deref().unwrap_or_default();
        let singles = rows.iter().enumerate().filter(|&(_, &entry)| entry & SINGLE != 0)
            .map(|(row, &entry)| {
                let (a, b) = split(row as u32, (entry & SYMBOL_MASK) as u32);
                ((u64::from(a) << 32) | u64::from(b), value(entry))
            });
        singles.chain(self.many.iter())
    }
}

#[inline(always)]
fn split(a: u32, b: u32) -> (u32, u32) {
    if USE_RIGHT { (b, a) } else { (a, b) }
}

fn pack(partner: u32, value: u64) -> u64 {
    SINGLE | ((value >> 32) << RANK_SHIFT) | (u64::from(value & SAFE_MASK != 0) << SAFE_SHIFT)
        | ((value & ID_MASK) << SYMBOL_BITS) | u64::from(partner)
}

fn value(row: u64) -> u64 {
    let rank = ((row & !SINGLE) >> RANK_SHIFT) << 32;
    let safe = if row & (1 << SAFE_SHIFT) != 0 { SAFE_MASK } else { 0 };
    rank | safe | ((row >> SYMBOL_BITS) & SYMBOL_MASK)
}

#[cfg(test)]
mod test {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn bpe_singletons_match_for_empty_single_and_multiple_rows() {
        let keys = vec![(3, 1), (2, 1), (2, 2), (4, 3), (1, 5)];
        let values = vec![0, (61 << 32) | 8, SAFE_MASK | 2, 5, (12391 << 32) | SAFE_MASK | SYMBOL_MASK];
        let expected: BTreeMap<_, _> = keys.iter().zip(&values)
            .map(|(&(a, b), &value)| ((u64::from(a) << 32) | u64::from(b), value))
            .collect();
        let table = ColdPairs::build(keys, values);
        let rows = table.rows.as_ref().unwrap();
        assert!(rows.contains(&0) && rows.contains(&MANY) && rows.iter().any(|&x| x & SINGLE != 0));
        for a in 0..9u64 {
            for b in 0..9u64 {
                let key = (a << 32) | b;
                assert_eq!(table.get(key), expected.get(&key).copied().unwrap_or(u64::MAX));
            }
        }
        assert_eq!(table.get(u64::MAX), u64::MAX);
        assert_eq!(table.iter().collect::<BTreeMap<_, _>>(), expected);
    }

    #[test]
    fn bpe_singletons_fall_back_for_wide_or_sparse_models() {
        let key = (13 << 32) | 14;
        for value in [1 << 20, RANK_LIMIT << 32, SAFE_MASK | 1] {
            let table = ColdPairs::build(vec![(13, 14)], vec![value]);
            assert!(table.rows.is_none());
            assert_eq!(table.get(key), value);
        }
        let wide = 1 << 20;
        let table = ColdPairs::build(vec![(1, wide)], vec![1]);
        assert!(table.rows.is_none());
        assert_eq!(table.get((1 << 32) | u64::from(wide)), 1);
        let empty = ColdPairs::build(vec![], vec![]);
        assert_eq!(empty.get(0), u64::MAX);
        assert_eq!(empty.iter().count(), 0);
    }
}
