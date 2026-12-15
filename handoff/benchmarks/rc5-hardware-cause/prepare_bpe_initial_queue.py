"""A/B reserved writes and a four-key hardware sorting network for BPE."""
from pathlib import Path
import sys


root = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe"
mode = sys.argv[2]
assert mode in ("reserved", "sortfour", "initmerge")


def change(name, old, new):
    p = root / name
    source = p.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Expected a single anchor in {name}: {old}")
    p.write_text(source.replace(old, new))


queue = "merge_hot_cold_queue.rs"
if mode in ("reserved", "initmerge"):
    change("convert.rs", "        self.entries.push(Entry {", "        let entry = Entry {")
    change("convert.rs", """        });
        if merge != u64::MAX {
            self.queue.push_cold((merge & RANK_MASK) | index as u64);
        }""", """        };
        // SAFETY: conversion reserves for each input byte before creating QueueSink.
        // Each emission consumes at least one source byte and creates at most one pair
        // and one cold key, including byte fallback and affixes.
        unsafe {
            let len = self.entries.len();
            debug_assert!(len < self.entries.capacity());
            self.entries.as_mut_ptr().add(len).write(entry);
            self.entries.set_len(len + 1);
            if merge != u64::MAX {
                self.queue.push_cold_reserved((merge & RANK_MASK) | index as u64);
            }
        }""")
    change(queue, "    #[inline(always)]\n    pub(super) fn push_cold", "    #[cfg(test)]\n    #[inline(always)]\n    pub(super) fn push_cold")
    change(queue, "    /// Queues a pair a merge created.", """    /// Pushes a cold key when `clear` has already reserved room.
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

    /// Queues a pair a merge created.""")

if mode in ("sortfour", "initmerge"):
    change(queue, "        self.cold.sort_unstable();", """        let keys = self.cold.as_mut_slice();
        if let Ok(four) = <&mut [u64; 4]>::try_from(&mut *keys) {
            sort_four(four);
        } else if let [a, b, c] = keys {
            let mut padded = [*a, *b, *c, u64::MAX];
            sort_four(&mut padded);
            keys.copy_from_slice(&padded[..3]);
        } else {
            keys.sort_unstable();
        }""")
    change(queue, "// Binary heap vendored", """#[inline]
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
    if std::arch::is_x86_feature_detected!("avx512vl") {
        // SAFETY: this CPU supports the AVX-512 256-bit forms used by the network.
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

// Binary heap vendored""")
