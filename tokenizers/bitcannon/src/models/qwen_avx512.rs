//! Fused Qwen byte classification and bit planes for 64-byte blocks.

use core::arch::x86_64::*;
use std::sync::OnceLock;

use super::family_gpt::LUT;
use crate::classify::tag_at;
use crate::{AUX_NONE, Blk, CONT, build_block};

const BATCH: usize = 32;

pub(super) fn supported() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vbmi")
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
struct Planes {
    cont: u64,
    p0: u64,
    p1: u64,
    p2: u64,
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
        supported().then_some(Self {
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
            // SAFETY: construction checked the AVX-512 feature flags.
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

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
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
        let Some(raw) = (unsafe { classify64(&text[base..base + 66], tables) }) else {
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

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn classify64(text: &[u8], tables: &[[u8; 128]; 4]) -> Option<Planes> {
    let ptr = text.as_ptr();
    // SAFETY: fused_blocks gives this function a 66-byte window.
    let (first, second) = unsafe {
        (
            _mm512_loadu_si512(ptr.cast()),
            _mm512_loadu_si512(ptr.add(1).cast()),
        )
    };
    let ascii = !_mm512_movepi8_mask(first);
    let cont = equal_byte(
        _mm512_and_si512(first, _mm512_set1_epi8(0xc0u8 as i8)),
        0x80,
    );
    // U+4000..U+9FFF are letters except U+4DC0..U+4DFF (Yijing symbols).
    let han = _mm512_cmp_epu8_mask::<_MM_CMPINT_LE>(
        _mm512_sub_epi8(first, _mm512_set1_epi8(0xe4u8 as i8)),
        _mm512_set1_epi8(5),
    ) & !(equal_byte(first, 0xe4) & equal_byte(second, 0xb7));
    let second_even = _mm512_and_si512(second, _mm512_set1_epi8(0xfeu8 as i8));
    let block20 = equal_byte(first, 0xe2) & equal_byte(second_even, 0x80);
    let block30 = equal_byte(first, 0xe3) & equal_byte(second_even, 0x80);
    let blockff = equal_byte(first, 0xef) & equal_byte(second_even, 0xbc);
    let triplet = block20 | block30 | blockff;
    if ascii | cont | han | triplet != u64::MAX {
        return None;
    }

    let mut code = _mm512_setzero_si512();
    if ascii != 0 {
        code = _mm512_mask_mov_epi8(code, ascii, map128(&tables[0], first));
    }
    if triplet != 0 {
        // SAFETY: the window has 66 bytes.
        let third = unsafe { _mm512_loadu_si512(ptr.add(2).cast()) };
        let index = _mm512_or_si512(
            _mm512_slli_epi16::<6>(_mm512_and_si512(second, _mm512_set1_epi8(1))),
            _mm512_and_si512(third, _mm512_set1_epi8(63)),
        );
        for (mask, table) in [
            (block20, &tables[1]),
            (block30, &tables[2]),
            (blockff, &tables[3]),
        ] {
            if mask != 0 {
                code = _mm512_mask_mov_epi8(code, mask, map128(table, index));
            }
        }
    }
    Some(Planes {
        cont,
        p0: _mm512_test_epi8_mask(code, _mm512_set1_epi8(1)),
        p1: _mm512_test_epi8_mask(code, _mm512_set1_epi8(2)),
        p2: _mm512_test_epi8_mask(code, _mm512_set1_epi8(4)),
    })
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn equal_byte(bytes: __m512i, value: u8) -> u64 {
    _mm512_cmpeq_epi8_mask(bytes, _mm512_set1_epi8(value as i8))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn map128(table: &[u8; 128], index: __m512i) -> __m512i {
    let ptr = table.as_ptr();
    // SAFETY: the two loads consume the two halves of the table.
    unsafe {
        _mm512_permutex2var_epi8(
            _mm512_loadu_si512(ptr.cast()),
            index,
            _mm512_loadu_si512(ptr.add(64).cast()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_planes_and_qwen_boundaries_match_rc5() {
        if !supported() {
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
            "中文１２３， A's!\r\n ".repeat(12),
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
            let m = super::super::cl100k::bitcannon_qwen_avx512(&text, &mut starts, &mut fused);
            assert_eq!(n, m);
            assert!(
                expected[..n]
                    .iter()
                    .zip(&fused[..m])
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
