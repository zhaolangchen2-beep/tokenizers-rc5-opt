//! Shared conservative NFC quick check for ASCII and common three-byte UTF-8.

use std::sync::OnceLock;
use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::{IsNormalized, is_nfc_quick};

#[cfg(target_arch = "x86_64")]
#[path = "nfc_avx512.rs"]
mod backend;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[path = "nfc_sve2.rs"]
mod backend;

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HF_NFC_SIMD")
            .or_else(|_| std::env::var(backend::FLAG))
            .as_deref()
            == Ok("1")
            && backend::supported()
    })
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
        let prefix = unsafe { backend::safe_prefix(rest.as_bytes()) };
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
        eprintln!("{} {} {result} {covered}", backend::TRACE_LABEL, input.len());
    }
    yes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_nfc_prefix_agrees_with_the_pinned_unicode_tables() {
        if !backend::supported() {
            return;
        }
        for c in (0..=0xffff).filter_map(char::from_u32) {
            let text = format!("{}{c}{}", "a".repeat(63), "b".repeat(65));
            // SAFETY: hardware checked above, text is valid UTF-8.
            let prefix = unsafe { backend::safe_prefix(text.as_bytes()) };
            assert!(text.is_char_boundary(prefix), "U+{:04x}", c as u32);
            assert!(
                text[..prefix].chars().all(safe_starter),
                "U+{:04x}",
                c as u32
            );
        }
    }

    #[test]
    fn simd_nfc_falls_back_for_composition_and_nonstarters_at_block_edges() {
        if !backend::supported() {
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
