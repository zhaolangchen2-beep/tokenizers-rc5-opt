use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static NEXT_THREAD: AtomicU64 = AtomicU64::new(0);
static KINDS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static HEAP: [[AtomicU64; 8]; 2] = [const { [const { AtomicU64::new(0) }; 8] }; 2];
static SEEN: OnceLock<Mutex<HashMap<Box<str>, u64>>> = OnceLock::new();

thread_local! {
    static MASK: u64 = 1u64.checked_shl(NEXT_THREAD.fetch_add(1, Relaxed) as u32).unwrap_or(0);
}

pub fn start() {
    ACTIVE.store(true, Relaxed);
}

pub(super) fn kind(slot: usize) {
    if ACTIVE.load(Relaxed) {
        KINDS[slot].fetch_add(1, Relaxed);
    }
}

pub(super) fn heap(operation: usize, size: usize) {
    if ACTIVE.load(Relaxed) {
        let bin = match size {
            0..=3 => size,
            4..=7 => 4,
            8..=15 => 5,
            16..=31 => 6,
            _ => 7,
        };
        HEAP[operation][bin].fetch_add(1, Relaxed);
    }
}

pub(super) fn merge(sequence: &str) {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    kind(2);
    MASK.with(|mask| {
        let mut seen = SEEN.get_or_init(Default::default).lock().unwrap();
        if let Some(workers) = seen.get_mut(sequence) {
            kind(3);
            if *workers & *mask == 0 {
                kind(4);
            }
            *workers |= *mask;
        } else {
            seen.insert(sequence.into(), *mask);
        }
    });
}

pub fn report() {
    eprintln!("BPE_INCREMENTAL_KINDS {:?}", KINDS.each_ref().map(|v| v.load(Relaxed)));
    eprintln!("BPE_INCREMENTAL_HEAP {:?}", HEAP.each_ref().map(|row| row.each_ref().map(|v| v.load(Relaxed))));
    if let Some(path) = std::env::var_os("RC5_CALIBRATION_WORDS") {
        use std::io::Write;
        let guard = SEEN.get_or_init(Default::default).lock().unwrap();
        let mut ranked: Vec<_> = guard.iter().filter(|(s, _)| s.len() > 8).collect();
        ranked.sort_unstable_by(|(a, ma), (b, mb)| mb.count_ones().cmp(&ma.count_ones()).then_with(|| a.cmp(b)));
        let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        for (word, _) in ranked.into_iter().take(2048) {
            for byte in word.bytes() {
                write!(file, "{byte:02x}").unwrap();
            }
            writeln!(file).unwrap();
        }
    }
    ACTIVE.store(false, Relaxed);
}
