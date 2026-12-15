//! SVE2 scan for a prefix of NFC_QC=Yes starters.

use core::arch::asm;

pub(super) const FLAG: &str = "HF_NFC_SVE2";
pub(super) const TRACE_LABEL: &str = "NFC_SVE2";

pub(super) fn supported() -> bool {
    std::arch::is_aarch64_feature_detected!("sve2")
}

const HAN_LEADS: [u8; 16] = [
    0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9,
    0xe9, 0xe9,
];

/// The input begins on a character boundary and is valid UTF-8. The caller checks SVE2 support.
pub(super) unsafe fn safe_prefix(text: &[u8]) -> usize {
    if text.len() < 3 {
        return 0;
    }
    let mut offset: usize;
    let end = text.len() - 2;
    // SAFETY: SVE2 was checked by the caller. Predication limits the three loads
    // to active lanes with two bytes of lookahead.
    unsafe {
        asm!(
            ".arch_extension sve2",
            "ptrue p0.b",
            "ld1rqb z7.b, p0/z, [{han}]",
            "mov z4.b, #0xc0",
            "mov z5.b, #0xe4",
            "mov z6.b, #0xb7",
            "mov z16.b, #0xe3",
            "mov z17.b, #0x90",
            "mov z18.b, #0x80",
            "mov z19.b, #0xe2",
            "mov z20.b, #0x81",
            "mov z21.b, #0xaa",
            "mov z22.b, #0xef",
            "mov z23.b, #0xbc",
            "mov {offset}, xzr",
            "2:",
            "whilelo p0.b, {offset}, {end}",
            "ld1b z0.b, p0/z, [{first}, {offset}]",
            "ld1b z1.b, p0/z, [{second}, {offset}]",
            "ld1b z2.b, p0/z, [{third}, {offset}]",
            // ASCII, continuations, U+4000..9FFF excluding Yijing symbols,
            // and the U+3400..3FFF part of CJK Extension A.
            "cmplo p1.b, p0/z, z0.b, z4.b",
            "match p2.b, p0/z, z0.b, z7.b",
            "cmpeq p3.b, p0/z, z0.b, z5.b",
            "cmpeq p3.b, p3/z, z1.b, z6.b",
            "bic p2.b, p0/z, p2.b, p3.b",
            "orr p1.b, p0/z, p1.b, p2.b",
            "cmpeq p2.b, p0/z, z0.b, z16.b",
            "cmphs p3.b, p2/z, z1.b, z17.b",
            "orr p1.b, p0/z, p1.b, p3.b",
            // U+2000..207F and U+3000..307F; exclude U+2000/U+2001 and
            // ideographic combining marks U+302A..302F.
            "mov z3.d, z1.d",
            "and z3.b, z3.b, #0xfe",
            "cmpeq p4.b, p0/z, z3.b, z18.b",
            "cmpeq p5.b, p0/z, z1.b, z18.b",
            "cmpeq p3.b, p4/z, z0.b, z19.b",
            "cmpls p6.b, p5/z, z2.b, z20.b",
            "bic p3.b, p0/z, p3.b, p6.b",
            "orr p1.b, p0/z, p1.b, p3.b",
            "and p3.b, p0/z, p4.b, p2.b",
            "sub z2.b, z2.b, z21.b",
            "cmpls p6.b, p5/z, z2.b, #5",
            "bic p3.b, p0/z, p3.b, p6.b",
            "orr p1.b, p0/z, p1.b, p3.b",
            // U+FF00..FF7F and the first lead that needs the scalar check.
            "cmpeq p2.b, p0/z, z0.b, z22.b",
            "cmpeq p2.b, p2/z, z3.b, z23.b",
            "nor p1.b, p0/z, p1.b, p2.b",
            "ptest p0, p1.b",
            "b.ne 3f",
            "incb {offset}",
            "cmp {offset}, {end}",
            "b.lo 2b",
            "mov {offset}, {end}",
            "b 4f",
            "3:",
            "brkb p1.b, p0/z, p1.b",
            "cntp {prefix}, p0, p1.b",
            "add {offset}, {offset}, {prefix}",
            "4:",
            han = in(reg) HAN_LEADS.as_ptr(),
            first = in(reg) text.as_ptr(),
            second = in(reg) text.as_ptr().add(1),
            third = in(reg) text.as_ptr().add(2),
            end = in(reg) end,
            offset = out(reg) offset,
            prefix = out(reg) _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _,
            out("p6") _,
            options(nostack, readonly),
        );
    }
    // Finish a validated character straddling the last predicated vector.
    while offset < text.len() && text[offset] & 0xc0 == 0x80 {
        offset += 1;
    }
    offset
}
