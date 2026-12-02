//! A conservative NFC quick check for ASCII and common three-byte UTF-8.

use core::arch::x86_64::*;
use std::sync::OnceLock;
use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::{IsNormalized, is_nfc_quick};

fn supported() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
}

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("HF_NFC_AVX512").as_deref() == Ok("1") && supported())
}

fn safe_starter(c: char) -> bool {
    canonical_combining_class(c) == 0
        && matches!(is_nfc_quick(std::iter::once(c)), IsNormalized::Yes)
}

pub(super) fn quick_yes(input: &str) -> bool {
    if input.len() < 256 || !enabled() {
        return false;
    }
    // SAFETY: enabled checks the CPU features before entering this path.
    unsafe { check(input) }
}

unsafe fn check(input: &str) -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    let trace = *TRACE.get_or_init(|| std::env::var("HF_NFC_TRACE").as_deref() == Ok("1"));
    let mut rest = input;
    let mut covered = 0;
    let yes = loop {
        if rest.len() < 66 {
            break rest.chars().all(safe_starter);
        }
        // SAFETY: the caller checks the feature flags before calling quick_yes.
        let prefix = unsafe { safe_prefix(rest.as_bytes()) };
        covered += prefix;
        rest = &rest[prefix..];
        let Some(first) = rest.chars().next() else {
            break true;
        };
        if !safe_starter(first) {
            break false;
        }
        rest = &rest[first.len_utf8()..];
    };
    if trace {
        let result = if yes { "accept" } else { "decline" };
        eprintln!("NFC_AVX512 {} {result} {covered}", input.len());
    }
    yes
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn equal_byte(bytes: __m512i, value: u8) -> u64 {
    _mm512_cmpeq_epi8_mask(bytes, _mm512_set1_epi8(value as i8))
}

/// Return a prefix containing only NFC_QC=Yes starters.
/// The input must begin on a character boundary and be valid UTF-8.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn safe_prefix(text: &[u8]) -> usize {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx512_nfc_prefix_agrees_with_the_pinned_unicode_tables() {
        if !supported() {
            return;
        }
        for c in (0..=0xffff).filter_map(char::from_u32) {
            let text = format!("{}{c}{}", "a".repeat(63), "b".repeat(65));
            // SAFETY: hardware checked above, text is valid UTF-8.
            let prefix = unsafe { safe_prefix(text.as_bytes()) };
            assert!(text.is_char_boundary(prefix), "U+{:04x}", c as u32);
            assert!(
                text[..prefix].chars().all(safe_starter),
                "U+{:04x}",
                c as u32
            );
        }
    }

    #[test]
    fn avx512_nfc_falls_back_for_composition_and_nonstarters_at_block_edges() {
        if !supported() {
            return;
        }
        for offset in 61..=67 {
            for (part, expected) in [
                ("中日。，１２３文", true),
                ("éᄀ가🪿", true),
                ("e\u{301}", false),
                ("\u{1100}\u{1161}", false),
                ("中\u{302a}", false),
                ("\u{2000}", false),
                ("a\u{315}\u{300}", false),
            ] {
                let text = format!("{}{part}{}", "a".repeat(offset), "中文".repeat(80));
                // SAFETY: hardware checked above.
                assert_eq!(
                    unsafe { check(&text) },
                    expected,
                    "offset {offset}, {part:?}"
                );
                if expected {
                    assert!(matches!(is_nfc_quick(text.chars()), IsNormalized::Yes));
                }
            }
        }
    }
}
