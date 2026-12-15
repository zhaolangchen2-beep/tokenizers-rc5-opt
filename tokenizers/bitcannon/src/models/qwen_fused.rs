//! Shared block buffering, UTF-8 fallback, and continuation propagation for fused Qwen.

use std::sync::OnceLock;

use super::family_gpt::LUT;
#[cfg(target_arch = "x86_64")]
use super::qwen_avx512 as backend;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use super::qwen_sve2 as backend;
use crate::classify::tag_at;
use crate::{AUX_NONE, Blk, CONT, build_block};

const BATCH: usize = 32;

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HF_FUSED_SIMD")
            .or_else(|_| std::env::var(backend::FLAG))
            .as_deref()
            == Ok("1")
            && backend::supported()
    })
}

fn dense_tables() -> &'static [[u8; 128]; 4] {
    static TABLES: OnceLock<[[u8; 128]; 4]> = OnceLock::new();
    TABLES.get_or_init(|| {
        [0, 0x2000, 0x3000, 0xff00].map(|start| {
            std::array::from_fn(|index| {
                let mut bytes = [0; 4];
                let c = char::from_u32(start + index as u32).unwrap();
                LUT[tag_at(c.encode_utf8(&mut bytes).as_bytes(), 0) as usize]
            })
        })
    })
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Planes {
    pub(super) cont: u64,
    pub(super) p0: u64,
    pub(super) p1: u64,
    pub(super) p2: u64,
}

impl Planes {
    fn last(self) -> u8 {
        ((self.p0 >> 63) | ((self.p1 >> 63) << 1) | ((self.p2 >> 63) << 2)) as u8
    }
}

pub(super) struct Provider<'a> {
    text: &'a [u8],
    buffer: [Planes; BATCH],
    queued: usize,
    consumed: usize,
    fused: usize,
}

impl<'a> Provider<'a> {
    pub(super) fn new(text: &'a str) -> Option<Self> {
        backend::supported().then_some(Self {
            text: text.as_bytes(),
            buffer: [Planes::default(); BATCH],
            queued: 0,
            consumed: 0,
            fused: 0,
        })
    }

    pub(super) fn fused_blocks(&self) -> usize {
        self.fused
    }

    pub(super) fn block(&mut self, base: usize, len: usize, seed: u8) -> (Blk, u8) {
        if self.consumed == self.queued && len == 64 && self.text.len() - base >= 66 {
            // SAFETY: construction checked the backend's CPU features.
            self.queued =
                unsafe { fused_blocks(&self.text[base..], seed, dense_tables(), &mut self.buffer) };
            self.consumed = 0;
        }
        if self.consumed < self.queued {
            let p = self.buffer[self.consumed];
            self.consumed += 1;
            self.fused += 1;
            return (
                Blk {
                    cont: p.cont,
                    p0: p.p0,
                    p1: p.p1,
                    p2: p.p2,
                    p3: 0,
                    aux: 0,
                },
                p.last(),
            );
        }

        // Classify leads against the original text. A lead at the end of a block
        // can read its continuation bytes in the next block.
        let block = &self.text[base..base + len];
        let mut tags = [0; 64];
        for (i, &byte) in block.iter().enumerate() {
            tags[i] = if byte & 0xc0 == 0x80 {
                CONT
            } else {
                tag_at(self.text, base + i)
            };
        }
        build_block::<AUX_NONE, false>(block, &tags[..len], 0, len, &LUT, seed, false)
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx512f,avx512bw,avx512vbmi"))]
unsafe fn fused_blocks(
    text: &[u8],
    mut seed: u8,
    tables: &[[u8; 128]; 4],
    output: &mut [Planes],
) -> usize {
    let limit = output.len().min(text.len().saturating_sub(2) / 64);
    for (index, output) in output[..limit].iter_mut().enumerate() {
        let base = index * 64;
        // SAFETY: each input window has 64 bytes plus two lookahead bytes.
        let Some(raw) = (unsafe { backend::classify64(&text[base..base + 66], tables) }) else {
            return index;
        };
        let fill = |mut bits: u64, bit: u8| {
            bits |= ((bits << 1) | u64::from(bit & 1)) & raw.cont;
            bits |= (bits << 1) & raw.cont;
            bits | ((bits << 1) & raw.cont)
        };
        let p = Planes {
            cont: raw.cont,
            p0: fill(raw.p0, seed),
            p1: fill(raw.p1, seed >> 1),
            p2: fill(raw.p2, seed >> 2),
        };
        *output = p;
        seed = p.last();
    }
    limit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_planes_and_qwen_boundaries_match_rc5() {
        if !backend::supported() {
            return;
        }
        // Exercise all broad fast ranges against the release atom table, plus
        // combining marks, four-byte characters and mixed 64-byte boundaries.
        let supported_ranges = (0..128)
            .chain(0x2000..0x2080)
            .chain(0x3000..0x3080)
            .chain(0x4000..0xa000)
            .chain(0xff00..0xff80)
            .filter_map(char::from_u32)
            .collect::<String>();
        let mixed = format!(
            "{}{}",
            "中文１２３， 123456 A's!\r\n ".repeat(12),
            "e\u{301}é 𝄞🙂䷀ Ⅻ 🪿。"
        )
        .repeat(8);
        for text in std::iter::once(supported_ranges)
            .chain((0..64).map(|offset| format!("{}{mixed}", "a".repeat(offset))))
        {
            let mut tags = vec![0; text.len()];
            crate::classify::classify(text.as_bytes(), &mut tags);
            let mut starts = vec![0; text.len().div_ceil(64)];
            let mut fused = vec![crate::Span::default(); text.len()];
            let mut expected = fused.clone();
            let n = super::super::cl100k::bitcannon_qwen(
                text.as_bytes(),
                &tags,
                &mut starts,
                &mut [],
                &mut expected,
            );
            let m = super::super::cl100k::bitcannon_qwen_fused(&text, &mut starts, &mut fused);
            assert_eq!(n, m);
            assert!(
                expected[..n]
                    .iter()
                    .zip(&fused[..m])
                    .all(|(a, b)| a.range() == b.range())
            );

            // Verify cl100k_base / Llama-3 / GLM-4.6 (digit_cap = 3) parity as well.
            let n3 = super::super::cl100k::bitcannon_cl100k(
                text.as_bytes(),
                &tags,
                &mut starts,
                &mut [],
                &mut expected,
            );
            let m3 = super::super::cl100k::bitcannon_cl100k_fused(&text, &mut starts, &mut fused);
            assert_eq!(n3, m3);
            assert!(
                expected[..n3]
                    .iter()
                    .zip(&fused[..m3])
                    .all(|(a, b)| a.range() == b.range())
            );

            let mut provider = Provider::new(&text).unwrap();
            let mut seed = crate::CODE_CONT;
            for base in (0..text.len()).step_by(64) {
                let len = (text.len() - base).min(64);
                let (a, next) = provider.block(base, len, seed);
                let (b, expected_seed) = build_block::<AUX_NONE, false>(
                    text.as_bytes(),
                    &tags,
                    base,
                    len,
                    &LUT,
                    seed,
                    false,
                );
                assert_eq!(
                    (a.cont, a.p0, a.p1, a.p2, next),
                    (b.cont, b.p0, b.p1, b.p2, expected_seed),
                    "block {base}"
                );
                seed = next;
            }
            assert!(provider.fused_blocks() > 0);
        }
    }
}
