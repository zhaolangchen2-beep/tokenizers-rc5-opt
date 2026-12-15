//! Counters for the single-core diagnostic build.

use std::cell::RefCell;
use std::collections::HashSet;

const LIMITS: [usize; 7] = [8, 16, 24, 48, 96, 192, usize::MAX];
const SIZES: [usize; 3] = [256, 1024, 4096];
const EMPTY: u64 = u64::MAX;

#[derive(Default)]
struct Row {
    spans: u64,
    bytes: u64,
    dense_hits: u64,
    dense_misses: u64,
    cold_hits: u64,
    cold_misses: u64,
    repeated: u64,
    simulated: [u64; 3],
    popped: u64,
    stale: u64,
    rewrites: u64,
}

struct Stats {
    current: Option<usize>,
    rows: Vec<Row>,
    seen: HashSet<u64>,
    simulated_keys: [Vec<u64>; 3],
    filter_rejects: u64,
}

thread_local! {
    static STATS: RefCell<Option<Stats>> = const { RefCell::new(None) };
}

#[inline]
fn cache_hash(key: u64) -> usize {
    (((key ^ key.rotate_left(23)).wrapping_mul(0x9e3779b97f4a7c15)) >> 52) as usize
}

pub fn start() {
    STATS.with_borrow_mut(|state| {
        state.get_or_insert_with(|| Stats {
            current: None,
            rows: (0..3 * 2 * LIMITS.len()).map(|_| Row::default()).collect(),
            seen: HashSet::new(),
            simulated_keys: SIZES.map(|size| vec![EMPTY; size]),
            filter_rejects: 0,
        });
    });
}

pub(super) fn begin(length: usize, lead: u8, queue: bool) {
    STATS.with_borrow_mut(|state| {
        let Some(stats) = state else { return };
        let kind = if lead.is_ascii() { 0 } else if (0xe4..=0xe9).contains(&lead) { 1 } else { 2 };
        let bucket = LIMITS.iter().position(|&limit| length <= limit).unwrap();
        let index = (kind * 2 + usize::from(queue)) * LIMITS.len() + bucket;
        stats.current = Some(index);
        stats.rows[index].spans += 1;
        stats.rows[index].bytes += length as u64;
    });
}

pub(super) fn end() {
    STATS.with_borrow_mut(|state| {
        if let Some(stats) = state { stats.current = None; }
    });
}

pub(super) fn pair(dense: bool, key: u64, value: u64) {
    STATS.with_borrow_mut(|state| {
        let Some(stats) = state else { return };
        let Some(index) = stats.current else { return };
        let row = &mut stats.rows[index];
        match (dense, value == EMPTY) {
            (true, false) => row.dense_hits += 1,
            (true, true) => row.dense_misses += 1,
            (false, false) => row.cold_hits += 1,
            (false, true) => {
                row.cold_misses += 1;
                row.repeated += u64::from(!stats.seen.insert(key));
                let hash = cache_hash(key);
                for (keys, hits) in stats.simulated_keys.iter_mut().zip(&mut row.simulated) {
                    let slot = hash & (keys.len() - 1);
                    let entry = &mut keys[slot];
                    *hits += u64::from(*entry == key);
                    *entry = key;
                }
            }
        }
    });
}

pub(super) fn queue(stale: bool, rewrites: u8) {
    STATS.with_borrow_mut(|state| {
        let Some(stats) = state else { return };
        let Some(index) = stats.current else { return };
        let row = &mut stats.rows[index];
        row.popped += 1;
        row.stale += u64::from(stale);
        row.rewrites += u64::from(rewrites);
    });
}

pub(super) fn filtered() {
    STATS.with_borrow_mut(|state| {
        if let Some(stats) = state.as_mut().filter(|stats| stats.current.is_some()) {
            stats.filter_rejects += 1;
        }
    });
}

pub fn report() {
    STATS.with_borrow(|state| {
        let Some(stats) = state else { return };
        eprintln!("BPE_DIAG_BEGIN {}", stats.seen.len());
        eprintln!("BPE_DIAG_FILTER_REJECTS {}", stats.filter_rejects);
        for (i, row) in stats.rows.iter().enumerate() {
            if row.spans == 0 { continue; }
            let kind = ["ascii", "e4-e9", "other"][i / (2 * LIMITS.len())];
            let engine = ["multipass", "queue"][(i / LIMITS.len()) % 2];
            let limit = LIMITS[i % LIMITS.len()];
            eprintln!(
                "BPE_DIAG_ROW {kind} {engine} {limit} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                row.spans, row.bytes, row.dense_hits, row.dense_misses, row.cold_hits, row.cold_misses,
                row.repeated, row.simulated[0], row.simulated[1], row.simulated[2],
                row.popped, row.stale, row.rewrites
            );
        }
        eprintln!("BPE_DIAG_END");
    });
}
