//! Experiment on the actual BPE slow path, after cache and fold shortcuts.
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

use super::merge_hot_cold_queue::QueueScratch;
use super::model::{BPE, content_start};
use super::tables::{ID_MASK, NO_SYMBOL};

pub(super) type Pairs = HashSet<[u8; 6]>;

static DIAGNOSTICS: OnceLock<bool> = OnceLock::new();
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

fn han(bytes: &[u8]) -> bool {
    bytes.len() == 3 && (b"\xe4\xb8\x80".as_slice()..=b"\xe9\xbf\xbf".as_slice()).contains(&bytes)
        && bytes[1] & 0xc0 == 0x80 && bytes[2] & 0xc0 == 0x80
}

fn required_cuts(content: &[u8], pairs: &Pairs, mut folded: impl FnMut(usize) -> bool, mut emit: impl FnMut(usize)) {
    let mut left = folded(0);
    for offset in (3..content.len()).step_by(3) {
        let right = folded(offset);
        if left && right && !pairs.contains(&content[offset - 3..offset + 3]) {
            emit(offset);
        }
        left = right;
    }
}

fn index(model: &BPE) -> Option<Pairs> {
    if !model.is_byte_level() || model.affixes.is_some() {
        return None;
    }
    let bytes = |id| model.id_to_token_bytes(model.tables.external(id)?);
    let mut pairs = Pairs::new();
    for (_, a, b) in model.tables.merge_list() {
        let product = (model.tables.get_value(&a, &b) & ID_MASK) as u32;
        let (left, right, merged) = (bytes(a)?, bytes(b)?, bytes(product)?);
        if !merged.starts_with(left) || merged.get(left.len()..) != Some(right) {
            return None;
        }
        pairs.extend(merged.windows(6).filter(|w| han(&w[..3]) && han(&w[3..]))
                     .map(|w| <[u8; 6]>::try_from(w).unwrap()));
    }
    Some(pairs)
}

pub(super) fn merge(model: &BPE, sequence: &str, symbols: &mut Vec<u32>, queue: &mut QueueScratch) {
    let diagnose = *DIAGNOSTICS.get_or_init(|| std::env::var_os("HF_HAN_CUT_DIAG").is_some());
    let bytes = sequence.as_bytes();
    let start = content_start(bytes);
    let gate = model.byte_to_gate[bytes[start] as usize] as usize;
    let count = |slot: usize, n: usize| {
        if diagnose { COUNTS[slot].fetch_add(n as u64, Relaxed); }
    };
    count(0, 1);
    if bytes.len() <= gate {
        return model.merge_word(sequence, symbols, queue);
    }
    count(1, 1);
    count(2, bytes.len());
    let content = &bytes[start..];
    if content.len() < 9 || content.len() % 3 != 0 || !content.chunks_exact(3).all(han) {
        return model.merge_word(sequence, symbols, queue);
    }
    count(3, 1);
    count(4, content.len() / 3 - 1);
    let Some(pairs) = model.han_pair_index.get_or_init(|| index(model)) else {
        return model.merge_word(sequence, symbols, queue);
    };
    if diagnose { COUNTS[11].store(pairs.len() as u64, Relaxed); }
    let mut cuts = std::mem::take(&mut queue.han_cuts);
    cuts.clear();
    required_cuts(content, pairs, |pos| {
        let pos = start + pos;
        model.tables.fold.get_bytes(bytes, pos, bytes[pos], 3) != NO_SYMBOL
    }, |pos| cuts.push(start + pos));
    if cuts.is_empty() {
        queue.han_cuts = cuts;
        return model.merge_word(sequence, symbols, queue);
    }
    count(5, 1);
    count(6, cuts.len());
    count(7, cuts.len() + 1);
    count(8, sequence.len());
    let mut reference = std::mem::take(&mut queue.han_reference);
    if diagnose { model.merge_word(sequence, &mut reference, queue); }
    let mut piece = std::mem::take(&mut queue.han_piece);
    symbols.clear();
    let mut begin = 0;
    for end in cuts.iter().copied().chain(std::iter::once(sequence.len())) {
        let span = &sequence[begin..end];
        let piece_gate = model.byte_to_gate[span.as_bytes()[content_start(span.as_bytes())] as usize];
        if span.len() > usize::from(piece_gate) {
            count(9, 1);
            count(10, span.len());
        }
        model.merge_word(span, &mut piece, queue);
        symbols.extend_from_slice(&piece);
        begin = end;
    }
    if diagnose { assert_eq!(*symbols, reference, "Han cut changed BPE symbols"); }
    queue.han_cuts = cuts;
    queue.han_piece = piece;
    queue.han_reference = reference;
}

pub fn report() {
    if DIAGNOSTICS.get() == Some(&true) {
        eprintln!("HAN_CUT {:?}", std::array::from_fn::<_, 12, _>(|idx| COUNTS[idx].load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn han_cut_requires_absence_and_both_folds() {
        let word = "春夏秋冬".as_bytes();
        let pairs = Pairs::from([*b"\xe6\x98\xa5\xe5\xa4\x8f"]);
        let mut cuts = Vec::new();
        required_cuts(word, &pairs, |_| true, |pos| cuts.push(pos));
        assert_eq!(cuts, [6, 9]);
        cuts.clear();
        required_cuts(word, &pairs, |pos| pos != 6, |pos| cuts.push(pos));
        assert!(cuts.is_empty());
        assert!(han("春".as_bytes()));
        assert!(!han("。".as_bytes()));
    }
}
