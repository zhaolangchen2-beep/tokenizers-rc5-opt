use std::cell::RefCell;

const BAND_LIMITS: [u32; 8] = [1024, 2048, 4096, 8192, 16384, 32768, 65536, u32::MAX];
const SITE_NAMES: [&str; 6] = ["multi-init", "multi-step", "multi-write", "queue-init", "queue-left", "queue-right"];

#[derive(Default)]
struct Stats {
    sites: [[u64; 7]; 6],
    bands: [[u64; 3]; 8],
    pending: Vec<Option<u64>>,
    lazy: [u64; 5],
    filtered: bool,
}

thread_local! {
    static STATS: RefCell<Option<Stats>> = const { RefCell::new(None) };
}

fn band(id: u32) -> usize {
    BAND_LIMITS.iter().position(|&upper| id < upper).unwrap_or(BAND_LIMITS.len() - 1)
}

fn record(update: impl FnOnce(&mut Stats)) {
    STATS.with_borrow_mut(|state| {
        if let Some(stats) = state { update(stats); }
    });
}

pub(super) fn band_keys(keys: &[(u32, u32)]) {
    let mut counts = [0u64; 8];
    for &(left, right) in keys {
        counts[band(left | right)] += 1;
    }
    eprintln!("BPE_NEXT_BAND_KEYS {counts:?}");
}

pub(super) fn start() {
    STATS.with_borrow_mut(|state| { state.get_or_insert_with(Stats::default); });
}

pub(super) fn filtered() {
    record(|stats| stats.filtered = true);
}

pub(super) fn lookup(site: usize, operands: u32, value: u64, bound: u32) {
    record(|stats| {
        let filtered = std::mem::take(&mut stats.filtered);
        let hit = value != u64::MAX;
        let row = &mut stats.sites[site];
        if operands < 512 {
            row[usize::from(!hit)] += 1;
            return;
        }
        row[2 + usize::from(!hit)] += 1;
        row[4] += u64::from(filtered);
        let impossible = bound == u32::MAX;
        debug_assert!(!impossible || !hit);
        row[5] += u64::from(impossible);
        row[6] += u64::from(impossible && filtered);
        let band = &mut stats.bands[band(operands)];
        band[usize::from(!hit)] += 1;
        band[2] += u64::from(filtered);
    });
}

pub(super) fn begin_queue(entries: usize) {
    record(|stats| {
        stats.pending.clear();
        stats.pending.resize(entries, None);
    });
}

pub(super) fn merge(index: usize) {
    record(|stats| stats.pending[index] = None);
}

pub(super) fn rewrite(index: u32, current_key: u64, operands: u32, bound: u32, value: u64) {
    record(|stats| {
        let previous = stats.pending[index as usize].take();
        if previous.is_some_and(|pending| current_key < pending) {
            stats.lazy[2] += 1;
        }
        if operands < 512 {
            return;
        }
        stats.lazy[0] += 1;
        if bound == u32::MAX {
            stats.lazy[1] += 1;
            return;
        }
        let provisional = (u64::from(bound) << 32) | u64::from(index);
        stats.pending[index as usize] = Some(provisional);
        stats.lazy[3] += u64::from(value == u64::MAX);
        stats.lazy[4] += u64::from(value != u64::MAX && (value >> 32) > u64::from(bound));
    });
}

pub(super) fn report() {
    STATS.with_borrow(|state| {
        let Some(stats) = state else { return };
        for (name, counts) in SITE_NAMES.iter().zip(stats.sites) {
            eprintln!("BPE_NEXT_SITE {name} {counts:?}");
        }
        eprintln!("BPE_NEXT_BANDS {:?}", stats.bands);
        eprintln!("BPE_NEXT_LAZY {:?}", stats.lazy);
    });
}
