"""Generate a single-variable Arm lookup candidate and its differential probe."""
from pathlib import Path
import sys


def batch_punctuation(source):
    substitutions = [
        ("    let accepted: usize;", """    let mut packed = [[0u8; 32]; 3];
    let accepted: usize;"""),
        ('            "mov z18.b, #0xbc",', '''            "mov z18.b, #0xbc",
            "ld1rqb z21.b, p0/z, [{punctuation}]",'''),
        ('            "and z1.b, z1.b, #0xfe",', '''            "mov z20.d, z1.d",
            "and z1.b, z1.b, #0xfe",'''),
        ('            "add {addr}, {lookups}, {byte}",', '''            // Handle U+3000..300F in parallel, retaining the remaining scalar positions.
            "cmpeq p4.b, p2/z, z0.b, z16.b",
            "cmpeq p4.b, p4/z, z20.b, z3.b",
            "ld1b z19.b, p4/z, [{third}, {offset}]",
            "sub z19.b, z19.b, #0x80",
            "cmplo p4.b, p4/z, z19.b, #16",
            "bic p2.b, p0/z, p2.b, p4.b",
            "tbl z19.b, {{ z21.b }}, z19.b",
            "mov z20.d, z19.d",
            "and z20.b, z20.b, #1",
            "cmpne p5.b, p4/z, z20.b, #0",
            "add {addr}, {packed}, {byte}",
            "str p5, [{addr}]",
            "mov z20.d, z19.d",
            "and z20.b, z20.b, #2",
            "cmpne p5.b, p4/z, z20.b, #0",
            "add {addr}, {addr}, #32",
            "str p5, [{addr}]",
            "and z19.b, z19.b, #4",
            "cmpne p5.b, p4/z, z19.b, #0",
            "add {addr}, {addr}, #32",
            "str p5, [{addr}]",
            "add {addr}, {lookups}, {byte}",'''),
        ("            end = in(reg) 64usize,", """            third = in(reg) text.as_ptr().add(2),
            punctuation = in(reg) tables[2].as_ptr(),
            packed = in(reg) packed.as_mut_ptr(),
            end = in(reg) 64usize,"""),
        ('            out("p0") _', '''            out("v19") _, out("v20") _, out("v21") _,
            out("p0") _'''),
        ("        ..Planes::default()", """        p0: u64::from_le_bytes(packed[0][..8].try_into().unwrap()),
        p1: u64::from_le_bytes(packed[1][..8].try_into().unwrap()),
        p2: u64::from_le_bytes(packed[2][..8].try_into().unwrap()),"""),
    ]
    for old, new in substitutions:
        if source.count(old) != 1:
            raise ValueError(old)
        source = source.replace(old, new)
    return source


root = Path(sys.argv[1])
variant = sys.argv[2] if len(sys.argv) > 2 else "lookup"
src = (root / "qwen_sve2.rs").read_text()
start = src.index("        let first = text[index];")
end = src.index("        // Common Han", start)
candidate = """        // Only ASCII, E2, E3 and EF leads can reach this loop.
        let first = usize::from(text[index]);
        let key = if first < 128 {
            first
        } else {
            let row = 1 + (first & 1) + ((first >> 2) & 1);
            let low = (usize::from(text[index + 1] & 1) << 6)
                | usize::from(text[index + 2] & 63);
            (row << 7) | low
        };
        let code = tables.as_flattened()[key];
"""
if variant == "one-hot":
    start = src.index("        planes.p0 |=")
    end = src.index("        needs_lookup &=", start)
    candidate = """        let lane = 1u64 << index;
        planes.p0 |= if code & 1 != 0 { lane } else { 0 };
        planes.p1 |= if code & 2 != 0 { lane } else { 0 };
        planes.p2 |= if code & 4 != 0 { lane } else { 0 };
"""
elif variant == "batch-punctuation":
    start, end = 0, len(src)
    candidate = batch_punctuation(src)
elif variant != "lookup":
    raise ValueError(variant)
(root / "qwen_candidate.rs").write_text(src[:start] + candidate + src[end:])
probe = (root / "classify_probe.rs").read_text()
probe = probe.replace("Clone, Copy, Default", "Clone, Copy, Debug, Default, PartialEq, Eq")
probe = probe.replace('#[path="classify_masks.rs"]\nmod masks;',
                      '#[path="qwen_candidate.rs"]\nmod candidate;')
probe = probe.replace("    for round in 0..12 {", """    let compare = |w: &[u8]| assert_eq!(
        unsafe { backend::classify64(w, &tables) },
        unsafe { candidate::classify64(w, &tables) },
    );
    for text in &prompts {
        for i in (0..text.len().saturating_sub(65)).step_by(64) {
            compare(&text[i..i+66]);
        }
    }
    for scalar in (0..128).chain(0x2000..0x2080).chain(0x3000..0x3080).chain(0xff00..0xff80) {
        let mut encoded = [0; 4];
        let bytes = char::from_u32(scalar).unwrap().encode_utf8(&mut encoded).as_bytes();
        for index in 0..64 {
            let mut window = [b'a'; 66];
            window[index..index+bytes.len()].copy_from_slice(bytes);
            compare(&window);
        }
    }
    for round in 0..16 {""")
probe = probe.replace("masks::classify64", "candidate::classify64")
(root / "lookup_ab.rs").write_text(probe)
