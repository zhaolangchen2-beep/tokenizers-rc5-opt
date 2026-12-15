//! AVX-512 Qwen byte classification for 64-byte blocks.

use core::arch::x86_64::*;

use super::qwen_fused::Planes;

pub(super) const FLAG: &str = "HF_FUSED_AVX512";

pub(super) fn supported() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vbmi")
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) unsafe fn classify64(text: &[u8], tables: &[[u8; 128]; 4]) -> Option<Planes> {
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
