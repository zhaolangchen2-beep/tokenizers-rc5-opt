//! SVE2 classification for fused Qwen blocks.

use core::arch::asm;

use super::qwen_fused::Planes;

pub(super) const FLAG: &str = "HF_FUSED_SVE2";

pub(super) fn supported() -> bool {
    std::arch::is_aarch64_feature_detected!("sve2")
}

// MATCH searches each 128-bit segment. LD1RQB replicates this group in every segment.
const HAN_LEADS: [u8; 16] = [
    0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9, 0xe9,
    0xe9, 0xe9,
];

/// `text` must contain 64 UTF-8 bytes with two bytes of lookahead. The caller checks SVE2 support.
pub(super) unsafe fn classify64(text: &[u8], tables: &[[u8; 128]; 4]) -> Option<Planes> {
    // A predicate store can write up to 32 bytes, even for a partial vector.
    let mut continuations = [0u8; 32];
    let mut lookups = [0u8; 32];
    let accepted: usize;
    // SAFETY: the caller checks SVE2 support. P0 restricts all inputs to their 64-byte
    // windows. Predicate stores begin at offset/8; all active bits fit in the first
    // eight bytes, and the arrays also have room for any inactive bits.
    unsafe {
        asm!(
            ".arch_extension sve2",
            "ptrue p0.b",
            "ld1rqb z7.b, p0/z, [{han}]",
            "mov z3.b, #0x80",
            "mov z4.b, #0xe4",
            "mov z5.b, #0xb7",
            "mov z6.b, #0xe2",
            "mov z16.b, #0xe3",
            "mov z17.b, #0xef",
            "mov z18.b, #0xbc",
            "mov {offset}, xzr",
            "2:",
            "whilelo p0.b, {offset}, {end}",
            "ld1b z0.b, p0/z, [{first}, {offset}]",
            "ld1b z1.b, p0/z, [{second}, {offset}]",
            // Classify continuation, ASCII, and Han. Exclude the Yijing symbols.
            "mov z2.d, z0.d",
            "and z2.b, z2.b, #0xc0",
            "cmpeq p1.b, p0/z, z2.b, z3.b",
            "cmpge p2.b, p0/z, z0.b, #0",
            "match p3.b, p0/z, z0.b, z7.b",
            "cmpeq p4.b, p0/z, z0.b, z4.b",
            "cmpeq p4.b, p4/z, z1.b, z5.b",
            "bic p3.b, p0/z, p3.b, p4.b",
            // The other fast ranges are U+2000..207F, U+3000..307F, U+FF00..FF7F.
            "and z1.b, z1.b, #0xfe",
            "cmpeq p4.b, p0/z, z0.b, z6.b",
            "cmpeq p5.b, p0/z, z0.b, z16.b",
            "orr p4.b, p0/z, p4.b, p5.b",
            "cmpeq p4.b, p4/z, z1.b, z3.b",
            "cmpeq p5.b, p0/z, z0.b, z17.b",
            "cmpeq p5.b, p5/z, z1.b, z18.b",
            "orr p4.b, p0/z, p4.b, p5.b",
            "orr p2.b, p0/z, p2.b, p4.b",
            "orr p3.b, p0/z, p3.b, p1.b",
            "nor p3.b, p0/z, p3.b, p2.b",
            "ptest p0, p3.b",
            "b.ne 3f",
            "lsr {byte}, {offset}, #3",
            "add {addr}, {continuations}, {byte}",
            "str p1, [{addr}]",
            "add {addr}, {lookups}, {byte}",
            "str p2, [{addr}]",
            "incb {offset}",
            "cmp {offset}, {end}",
            "b.lo 2b",
            "mov {accepted}, #1",
            "b 4f",
            "3:",
            "mov {accepted}, xzr",
            "4:",
            han = in(reg) HAN_LEADS.as_ptr(),
            first = in(reg) text.as_ptr(),
            second = in(reg) text.as_ptr().add(1),
            end = in(reg) 64usize,
            continuations = in(reg) continuations.as_mut_ptr(),
            lookups = in(reg) lookups.as_mut_ptr(),
            offset = out(reg) _,
            byte = out(reg) _,
            addr = out(reg) _,
            accepted = lateout(reg) accepted,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
            out("v5") _, out("v6") _, out("v7") _, out("v16") _, out("v17") _, out("v18") _,
            out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _,
            options(nostack),
        );
    }
    if accepted == 0 {
        return None;
    }

    let mut planes = Planes {
        cont: u64::from_le_bytes(continuations[..8].try_into().unwrap()),
        ..Planes::default()
    };
    let mut needs_lookup = u64::from_le_bytes(lookups[..8].try_into().unwrap());
    while needs_lookup != 0 {
        let index = needs_lookup.trailing_zeros() as usize;
        let first = text[index];
        let code = if first < 0x80 {
            tables[0][usize::from(first)]
        } else {
            let table = match first {
                0xe2 => 1,
                0xe3 => 2,
                _ => 3,
            };
            let low = ((text[index + 1] & 1) << 6) | (text[index + 2] & 63);
            tables[table][usize::from(low)]
        };
        // Common Han leads already have class zero. Only ASCII and the three
        // mapped ranges need to contribute bits.
        planes.p0 |= u64::from(code & 1) << index;
        planes.p1 |= u64::from((code >> 1) & 1) << index;
        planes.p2 |= u64::from((code >> 2) & 1) << index;
        needs_lookup &= needs_lookup - 1;
    }
    Some(planes)
}
