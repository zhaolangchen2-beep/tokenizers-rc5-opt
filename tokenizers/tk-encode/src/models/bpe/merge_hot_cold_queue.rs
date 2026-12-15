//! The hot/cold queue: the merge engine for longer words.
//!
//! Multipass (see `merge_multipass`) re-sweeps the whole word once per target merge, which gets
//! expensive as words grow. This engine instead applies pairs in rank order straight away, from a
//! priority queue split in two tiers:
//!
//! - **cold**: the pairs the word starts with. They are all known before the first merge, so a
//!   plain vector sorted once and consumed front to back beats a heap.
//! - **hot**: the pairs each merge creates with its new neighbours. Only these need a live
//!   priority queue with eight inline keys and a binary heap for overflow.
//!
//! Each step takes the lower of the next cold key and the top hot key. A key packs
//! `rank << 32 | entry index`, so comparing keys compares ranks first; entries are created in
//! word order and updated in place, so on equal ranks the smaller index is the leftmost pair,
//! which is the order BPE prescribes.
//!
//! The word itself is the `entries` arena: one [`Entry`] per adjacent pair, doubly linked through
//! `left_pair_index`/`right_pair_index`. A merge rewrites its neighbour entries in place and pushes
//! their new keys to hot; the keys already queued for those neighbours go stale, and are recognized
//! and skipped because their rank half no longer matches the entry's current rank. When the queue
//! runs dry, the merged word is read back by walking the links from the leftmost live entry.
use crate::models::bpe::tables::{BpeTables, ID_MASK, RANK_MASK};

/// Rank of an [`Entry`] that will not be merged, either because its pair has no merge at all or
/// because its merge was applied already.
const DEAD_RANK: u32 = u32::MAX;
/// No entry, which is what the links of the pairs at both ends of the word hold.
const NONE: u32 = u32::MAX;
/// What [`BpeTables::get_value`] returns for a pair that does not merge.
const NO_MERGE: u64 = u64::MAX;
/// Stands in for the next key of a drained tier: above every real key, so the other tier wins.
const EMPTY_KEY: u64 = u64::MAX;

/// Merges the word whose pair entries and queue keys `scratch` holds (filled by `convert_queue`),
/// writing the merged word into `symbols` as internal ids.
pub fn merge_with_queue(tables: &BpeTables, symbols: &mut Vec<u32>, scratch: &mut QueueScratch) {
    let QueueScratch { entries, queue } = scratch;
    if entries.is_empty() {
        return;
    }
    queue.sort_cold();

    // Entry 0 is the leftmost pair, and only merging the leftmost pair moves it.
    let mut leftmost = 0u32;
    // The whole word as one symbol, read back only when `leftmost` ends up `NONE`, which takes the
    // leftmost pair to have been merged.
    let mut collapsed_symbol = 0u32;

    while let Some(key) = queue.pop() {
        let index = key as u32 as usize;
        let entry = entries[index];
        // The entry was rewritten after this key was queued, so the key is stale.
        if entry.rank as u64 != key >> 32 {
            continue;
        }
        entries[index].rank = DEAD_RANK;
        if entry.left_pair_index == NONE {
            leftmost = entry.right_pair_index;
            collapsed_symbol = entry.merged_symbol;
        }
        entry.rewrite_neighbours(tables, entries, queue);
    }

    symbols.clear();
    if leftmost == NONE {
        symbols.push(collapsed_symbol);
        return;
    }
    let mut index = leftmost as usize;
    symbols.push(entries[index].left_symbol);
    loop {
        symbols.push(entries[index].right_symbol);
        match entries[index].right_pair_index {
            NONE => break,
            next => index = next as usize,
        }
    }
}

/// The buffers one word's merge needs, reused from word to word so that merging allocates nothing.
#[derive(Default)]
pub struct QueueScratch {
    /// One [`Entry`] per adjacent pair of the word, linked left/right.
    pub(crate) entries: Vec<Entry>,
    pub(crate) queue: MergeQueue,
}

/// The two-tier priority queue over pair keys: a sorted vector for the pairs the word starts with,
/// an inline queue with heap fallback for the pairs merges create. The module docs say why.
#[derive(Default)]
pub(crate) struct MergeQueue {
    /// Keys of the pairs the word starts with, in the order [`MergeQueue::sort_cold`] put them.
    cold: Vec<u64>,
    /// Overflow heap. While nonempty it owns all hot keys.
    hot: Vec<u64>,
    /// Slot zero holds the minimum, other live slots are unordered.
    small: [u64; 8],
    used: usize,
    /// How far into `cold` [`MergeQueue::pop`] has walked.
    cold_cursor: usize,
}

impl MergeQueue {
    /// Empties both tiers for a new word, leaving room for `pairs` cold keys.
    pub(super) fn clear(&mut self, pairs: usize) {
        self.cold.clear();
        self.cold.reserve(pairs);
        self.hot.clear();
        self.used = 0;
        self.cold_cursor = 0;
    }

    /// Queues one of the pairs the word starts with. Every cold key is pushed before the first
    /// [`MergeQueue::pop`], which is what lets one sort replace a heap.
    #[allow(dead_code)]
    #[inline(always)]
    pub(super) fn push_cold(&mut self, key: u64) {
        self.cold.push(key);
    }

    /// Pushes a cold key when `clear` has already reserved room.
    ///
    /// # Safety
    /// The cold vector must have at least one free slot.
    #[inline(always)]
    pub(super) unsafe fn push_cold_reserved(&mut self, key: u64) {
        let len = self.cold.len();
        debug_assert!(len < self.cold.capacity());
        // SAFETY: a free slot is guaranteed by the caller.
        unsafe {
            self.cold.as_mut_ptr().add(len).write(key);
            self.cold.set_len(len + 1);
        }
    }

    /// Queues a pair a merge created.
    #[inline(always)]
    fn push(&mut self, key: u64) {
        if !self.hot.is_empty() {
            heappush(&mut self.hot, key);
        } else if self.used == self.small.len() {
            for x in self.small {
                heappush(&mut self.hot, x);
            }
            self.used = 0;
            heappush(&mut self.hot, key);
        } else {
            let n = self.used;
            self.used += 1;
            if n == 0 {
                self.small[0] = key;
            } else {
                let first = self.small[0];
                self.small[0] = first.min(key);
                self.small[n] = first.max(key);
            }
        }
    }

    /// Sorts the cold tier, so that [`MergeQueue::pop`] can read it front to back. Called once,
    /// after the conversion has pushed every cold key.
    fn sort_cold(&mut self) {
        let keys = self.cold.as_mut_slice();
        if let Ok(four) = <&mut [u64; 4]>::try_from(&mut *keys) {
            sort_four(four);
        } else if let [a, b, c] = keys {
            let mut padded = [*a, *b, *c, u64::MAX];
            sort_four(&mut padded);
            keys.copy_from_slice(&padded[..3]);
        } else {
            keys.sort_unstable();
        }
    }

    /// The lowest key of the two tiers, `None` once both are drained.
    #[inline(always)]
    fn pop(&mut self) -> Option<u64> {
        let cold_key = self
            .cold
            .get(self.cold_cursor)
            .copied()
            .unwrap_or(EMPTY_KEY);
        let hot_key = if self.used != 0 {
            self.small[0]
        } else {
            self.hot.first().copied().unwrap_or(EMPTY_KEY)
        };
        if cold_key <= hot_key {
            if cold_key == EMPTY_KEY {
                return None;
            }
            self.cold_cursor += 1;
            Some(cold_key)
        } else {
            if self.used == 0 {
                return Some(heappop(&mut self.hot));
            }
            self.used -= 1;
            if self.used != 0 {
                self.small[0] = self.small[self.used];
                if self.used > 1 {
                    let mut pos = 0;
                    for i in 1..self.used {
                        if self.small[i] < self.small[pos] {
                            pos = i;
                        }
                    }
                    self.small.swap(0, pos);
                }
            }
            Some(hot_key)
        }
    }
}

#[inline]
fn sort_four(keys: &mut [u64; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: each load and store uses exactly two of the four initialized keys.
        unsafe {
            let pair = |left, right| {
                let gt = vcgtq_u64(left, right);
                (vbslq_u64(gt, right, left), vbslq_u64(gt, left, right))
            };
            let order = |vector| {
                let (lo, hi) = pair(vector, vextq_u64::<1>(vector, vector));
                vzip1q_u64(lo, hi)
            };
            let ptr = keys.as_mut_ptr();
            let left = order(vld1q_u64(ptr));
            let right = order(vld1q_u64(ptr.add(2)));
            let (low, high) = pair(left, right);
            let middle = order(vextq_u64::<1>(low, high));
            vst1q_u64(ptr, vzip1q_u64(low, middle));
            vst1q_u64(ptr.add(2), vzip2q_u64(middle, high));
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: this CPU supports the AVX2 + AVX-512 256-bit forms used by the network.
        unsafe { sort_four_avx512(keys) };
        return;
    }
    #[allow(unreachable_code)]
    keys.sort_unstable();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512vl")]
unsafe fn sort_four_avx512(keys: &mut [u64; 4]) {
    use std::arch::x86_64::*;
    // SAFETY: both unaligned operations stay within the four initialized keys.
    unsafe {
        let ptr = keys.as_mut_ptr().cast();
        let values = _mm256_loadu_si256(ptr);
        let partition = |a, b, mask| {
            _mm256_mask_blend_epi64(mask, _mm256_min_epu64(a, b), _mm256_max_epu64(a, b))
        };
        let values = partition(values, _mm256_permute4x64_epi64::<0xb1>(values), 0b1010);
        let values = partition(values, _mm256_permute4x64_epi64::<0x4e>(values), 0b1100);
        let values = partition(values, _mm256_permute4x64_epi64::<0xd8>(values), 0b0100);
        _mm256_storeu_si256(ptr, values);
    }
}

#[test]
fn bpe_initial_four_key_network_handles_unsigned_rank_and_ties() {
    let data = [0, 7, (1 << 63) | 7, u64::MAX];
    for &a in &data {
        for &b in &data {
            for &c in &data {
                for &d in &data {
                    let mut keys = [a, b, c, d];
                    let mut want = keys;
                    want.sort_unstable();
                    sort_four(&mut keys);
                    assert_eq!(keys, want);
                }
                let mut queue = MergeQueue::default();
                queue.push_cold(a);
                queue.push_cold(b);
                queue.push_cold(c);
                queue.sort_cold();
                let mut want = [a, b, c];
                want.sort_unstable();
                assert_eq!(queue.cold, want);
            }
        }
    }
}

// Binary heap vendored from `std::collections::BinaryHeap`, in min-order over a raw u64 key (rank
// in the high bits, entry index in the low): std is a max-heap, and wrapping in Reverse would cost
// us the packed key. Same algorithm as std -- sift-up on push, sift-down with early exit on pop
// (`sift_up` / `sift_down_range`) -- and the same "hole" form: the parent or child is shifted into
// the hole and the key written once at the end, instead of a swap per level.
#[inline(always)]
fn heappush(heap: &mut Vec<u64>, key: u64) {
    heap.push(key);
    let mut hole = heap.len() - 1;
    while hole > 0 {
        let parent = (hole - 1) / 2;
        if heap[parent] <= key {
            break;
        }
        heap[hole] = heap[parent];
        hole = parent;
    }
    heap[hole] = key;
}

/// Removes and returns the smallest key. The heap must not be empty.
#[inline(always)]
fn heappop(heap: &mut Vec<u64>) -> u64 {
    let top = heap[0];
    let tail = heap.pop().unwrap();
    let len = heap.len();
    if len == 0 {
        return top;
    }
    let mut hole = 0usize;
    loop {
        let left_child = 2 * hole + 1;
        if left_child >= len {
            break;
        }
        let right_child = left_child + 1;
        let child = if right_child < len && heap[right_child] < heap[left_child] {
            right_child
        } else {
            left_child
        };
        if heap[child] >= tail {
            break;
        }
        heap[hole] = heap[child];
        hole = child;
    }
    heap[hole] = tail;
    top
}

/// One adjacent pair of the word: the two symbols, the merge the tables have for them, and the
/// pairs on either side of it.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Entry {
    /// Rank (priority) of the merge, `DEAD_RANK` when the pair does not merge or was consumed.
    pub rank: u32,
    /// The pair's symbols, as internal ids.
    pub left_symbol: u32,
    pub right_symbol: u32,
    /// The symbol (internal id) of the merged pair. Only meaningful while `rank` is not
    /// `DEAD_RANK`: a pair that does not merge has no merged symbol.
    pub merged_symbol: u32,
    /// Arena index of the pair to the left, `NONE` at the word's start.
    pub left_pair_index: u32,
    /// Arena index of the pair to the right, `NONE` at the word's end.
    pub right_pair_index: u32,
}

impl Entry {
    /// Applies this entry's merge to the pairs on either side of it: each takes `merged_symbol` for
    /// the symbol it shared with this pair, links past this entry, and queues the key of the pair
    /// it has become.
    fn rewrite_neighbours(self, tables: &BpeTables, entries: &mut [Entry], queue: &mut MergeQueue) {
        if self.left_pair_index != NONE {
            // the pair to the left becomes (its own left symbol, merged_symbol)
            let left_pair = &mut entries[self.left_pair_index as usize];
            let merge = tables.get_value(&left_pair.left_symbol, &self.merged_symbol);
            left_pair.right_symbol = self.merged_symbol;
            left_pair.rank = (merge >> 32) as u32;
            left_pair.merged_symbol = (merge & ID_MASK) as u32;
            left_pair.right_pair_index = self.right_pair_index;
            if merge != NO_MERGE {
                queue.push((merge & RANK_MASK) | self.left_pair_index as u64)
            }
        }

        if self.right_pair_index != NONE {
            // the pair to the right becomes (merged_symbol, its own right symbol)
            let right_pair = &mut entries[self.right_pair_index as usize];
            let merge = tables.get_value(&self.merged_symbol, &right_pair.right_symbol);
            right_pair.left_symbol = self.merged_symbol;
            right_pair.rank = (merge >> 32) as u32;
            right_pair.merged_symbol = (merge & ID_MASK) as u32;
            right_pair.left_pair_index = self.left_pair_index;
            if merge != NO_MERGE {
                queue.push((merge & RANK_MASK) | self.right_pair_index as u64)
            }
        }
    }
}

#[test]
fn hot_queue_preserves_order_across_pushes() {
    let mut queue = MergeQueue::default();
    queue.push_cold(8);
    queue.push(12);
    queue.push(10);
    assert_eq!(queue.pop(), Some(8));
    assert_eq!(queue.pop(), Some(10));
    queue.push(4);
    queue.push(7);
    assert_eq!(queue.pop(), Some(4));
    assert_eq!(queue.pop(), Some(7));
    assert_eq!(queue.pop(), Some(12));
    assert_eq!(queue.pop(), None);
    queue.push(2);
    queue.clear(0);
    assert_eq!(queue.pop(), None);
}

#[test]
fn small_queue_matches_reference() {
    use std::cmp::Reverse;
    let mut queue = MergeQueue::default();
    let mut seed = 71631u64;
    for limit in 1..=24 {
        queue.clear(8);
        let mut reference = std::collections::BinaryHeap::new();
        for x in [0, 1, 5, 10, 11, 50, 99, u64::MAX - 1] {
            queue.push_cold(x);
            reference.push(Reverse(x));
        }
        queue.sort_cold();
        for _ in 0..200 {
            if reference.len() < limit + 8 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let key = seed % 31;
                queue.push(key);
                reference.push(Reverse(key));
            }
            if seed % 3 == 0 || reference.len() >= limit + 8 {
                assert_eq!(queue.pop(), reference.pop().map(|x| x.0));
            }
        }
        while let Some(Reverse(x)) = reference.pop() {
            assert_eq!(queue.pop(), Some(x));
        }
        assert_eq!(queue.pop(), None);
    }
}
