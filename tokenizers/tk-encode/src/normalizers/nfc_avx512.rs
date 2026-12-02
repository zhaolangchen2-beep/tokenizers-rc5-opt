//! AVX-512 scan for a prefix of NFC_QC=Yes starters.

use core::arch::x86_64::*;

pub(super) const FLAG: &str = "HF_NFC_AVX512";
pub(super) const TRACE_LABEL: &str = "NFC_AVX512";

pub(super) fn supported() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn equal_byte(bytes: __m512i, value: u8) -> u64 {
    _mm512_cmpeq_epi8_mask(bytes, _mm512_set1_epi8(value as i8))
}

/// Return a prefix containing only NFC_QC=Yes starters.
/// The input must begin on a character boundary and be valid UTF-8.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn safe_prefix(text: &[u8]) -> usize {
    let mut offset = 0;
    while text.len() - offset >= 66 {
        // SAFETY: the iteration has 64 bytes plus two lookahead bytes.
        let (first, second, third) = unsafe {
            let ptr = text.as_ptr().add(offset);
            (
                _mm512_loadu_si512(ptr.cast()),
                _mm512_loadu_si512(ptr.add(1).cast()),
                _mm512_loadu_si512(ptr.add(2).cast()),
            )
        };
        let second_even = _mm512_and_si512(second, _mm512_set1_epi8(0xfeu8 as i8));
        let first_half = equal_byte(second, 0x80);
        let block_80 = equal_byte(second_even, 0x80);
        let lead_e3 = equal_byte(first, 0xe3);
        let plain = _mm512_cmp_epu8_mask::<_MM_CMPINT_LT>(first, _mm512_set1_epi8(0xc0u8 as i8));
        let han_range = _mm512_cmp_epu8_mask::<_MM_CMPINT_LE>(
            _mm512_sub_epi8(first, _mm512_set1_epi8(0xe4u8 as i8)),
            _mm512_set1_epi8(5),
        );
        let hole = equal_byte(first, 0xe4) & equal_byte(second, 0xb7);
        let ext_a = lead_e3
            & !_mm512_cmp_epu8_mask::<_MM_CMPINT_LT>(second, _mm512_set1_epi8(0x90u8 as i8));
        // Exclude U+2000/U+2001 and the ideographic combining marks U+302A..302F.
        let block_2000 = equal_byte(first, 0xe2) & block_80;
        let excluded_2000 = first_half
            & _mm512_cmp_epu8_mask::<_MM_CMPINT_LE>(third, _mm512_set1_epi8(0x81u8 as i8));
        let block_3000 = lead_e3 & block_80;
        let excluded_3000 = first_half
            & _mm512_cmp_epu8_mask::<_MM_CMPINT_LE>(
                _mm512_sub_epi8(third, _mm512_set1_epi8(0xaau8 as i8)),
                _mm512_set1_epi8(5),
            );
        let block_ff00 = equal_byte(first, 0xef) & equal_byte(second_even, 0xbc);
        let unknown = !(plain
            | (han_range & !hole)
            | ext_a
            | (block_2000 & !excluded_2000)
            | (block_3000 & !excluded_3000)
            | block_ff00);
        if unknown != 0 {
            return offset + unknown.trailing_zeros() as usize;
        }
        offset += 64;
    }
    // Complete a validated character straddling the last 64-byte window.
    while offset < text.len() && text[offset] & 0xc0 == 0x80 {
        offset += 1;
    }
    offset
}
