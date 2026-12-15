"""Compare scalar, NEON/AVX-512, and SVE searches over the same exact cold buckets."""
from pathlib import Path
import sys


root = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe"
prototype = Path(sys.argv[2]).read_text()
mode = sys.argv[3]
if mode not in ("quotient", "qsimd", "qsve", "qfilter", "qmix", "qcrc"):
    raise ValueError(mode)


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected a single anchor: {old}")
    return text.replace(old, new)


def change(name, old, new):
    path = root / name
    path.write_text(replace(path.read_text(), old, new))


if mode != "quotient":
    prototype = replace(prototype, """        let expected = (OCCUPIED >> layout.tag_shift()) | tag;
        for &slot in line {
            if ((slot & !OVERFLOW) >> layout.tag_shift()) == expected {
                return layout.value(slot & PAYLOAD);
            }
        }""", """        let expected = OCCUPIED | (tag << layout.tag_shift());
        let tag_mask = !mask(layout.tag_shift()) & !OVERFLOW;
        let slot = match_line(line, expected, tag_mask);
        if slot != 0 {
            return layout.value(slot & PAYLOAD);
        }""")

    vector = """
#[inline(always)]
fn match_line(line: &[u64; 8], expected: u64, tag_mask: u64) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is present, and each load reads an initialized pair inside line.
        unsafe {
            let expected = vdupq_n_u64(expected);
            let tag_mask = vdupq_n_u64(tag_mask);
            let probe = |index| {
                let pair = vld1q_u64(line.as_ptr().add(index));
                vandq_u64(pair, vceqq_u64(vandq_u64(pair, tag_mask), expected))
            };
            // Each exact quotient occurs at most once in this bucket.
            let hits = vorrq_u64(vorrq_u64(probe(0), probe(2)), vorrq_u64(probe(4), probe(6)));
            return vgetq_lane_u64::<0>(hits) | vgetq_lane_u64::<1>(hits);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: the detection above verifies AVX-512F.
        return unsafe { match_avx512(line, expected, tag_mask) };
    }
    #[allow(unreachable_code)]
    line.iter().copied().find(|slot| slot & tag_mask == expected).unwrap_or(0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn match_avx512(line: &[u64; 8], expected: u64, tag_mask: u64) -> u64 {
    use std::arch::x86_64::*;
    // SAFETY: line is an initialized 64-byte array.
    let slots = unsafe { _mm512_loadu_si512(line.as_ptr().cast()) };
    let tags = _mm512_and_si512(slots, _mm512_set1_epi64(tag_mask as i64));
    let hits = _mm512_cmpeq_epi64_mask(tags, _mm512_set1_epi64(expected as i64));
    line.get(hits.trailing_zeros() as usize).copied().unwrap_or(0)
}
"""

    if mode == "qsve":
        arm = """    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("sve") {
        let hit: u64;
        // SAFETY: feature detection guards SVE. Each predicate bounds the load to line.
        unsafe {
            std::arch::asm!(
                ".arch_extension sve",
                "dup z3.d, {expected}",
                "dup z4.d, {mask}",
                "mov {offset}, xzr",
                "2:",
                "whilelo p0.d, {offset}, {end}",
                "ld1d z0.d, p0/z, [{line}, {offset}, lsl #3]",
                "and z2.d, z0.d, z4.d",
                "cmpeq p1.d, p0/z, z2.d, z3.d",
                "ptest p0, p1.b",
                "b.ne 3f",
                "incd {offset}",
                "cmp {offset}, {end}",
                "b.lo 2b",
                "mov {hit}, xzr",
                "b 4f",
                "3:",
                "lastb {hit}, p1, z0.d",
                "4:",
                line = in(reg) line.as_ptr(), end = in(reg) line.len(),
                expected = in(reg) expected, mask = in(reg) tag_mask,
                offset = out(reg) _, hit = out(reg) hit,
                out("v0") _, out("v2") _, out("v3") _, out("v4") _, out("p0") _, out("p1") _,
                options(nostack, readonly),
            );
        }
        return hit;
    }
"""
        vector = replace(vector, '    #[cfg(target_arch = "aarch64")]\n    {',
                         arm + '    #[cfg(target_arch = "aarch64")]\n    {')
    prototype = replace(prototype, "\n#[cfg(test)]\nmod test {", vector + "\n#[cfg(test)]\nmod test {")

change("mod.rs", "mod pair_map;", "mod pair_map;\nmod quotient;")
tables = root / "tables.rs"
tables.write_text(tables.read_text().replace("pair_map::MphfMap", "quotient::ColdPairs").replace("MphfMap", "ColdPairs"))

if mode in ("qfilter", "qmix", "qcrc"):
    change("pair_map.rs", "fn filter_hash(key: u64)", "pub(super) fn filter_hash(key: u64)")
    prototype = replace(prototype, "use super::pair_map::MphfMap;", "use super::pair_map::{MphfMap, filter_hash};")
    prototype = replace(prototype, "    rank_bits: u32,", "    rank_bits: u32,\n    reject: Box<[u64]>,")
    prototype = replace(prototype, "        let layout = Layout { symbol_bits, rank_bits, bucket_bits };", """        let words = keys.len().div_ceil(8).max(1).next_power_of_two();
        let mut reject = vec![0u64; words];
        for &(left, right) in &keys {
            let hash = filter_hash(u64::from(left) << 32 | u64::from(right));
            reject[(hash >> 12) as usize & (words - 1)] |= reject_bits(hash);
        }
        let layout = Layout { symbol_bits, rank_bits, bucket_bits, reject: reject.into_boxed_slice() };""")
    prototype = replace(prototype, "        let Some((bucket, tag))", """        let hash = filter_hash(key);
        let filter = layout.reject[(hash >> 12) as usize & (layout.reject.len() - 1)];
        let bits = reject_bits(hash);
        if filter & bits != bits {
            return u64::MAX;
        }
        let Some((bucket, tag))""")
    prototype = replace(prototype, "fn mask(bits: u32) -> u64 {", """#[inline(always)]
fn reject_bits(hash: u64) -> u64 {
    (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63))
}

fn mask(bits: u32) -> u64 {""")

if mode == "qmix":
    prototype = replace(prototype, "        Some(((mixed & mask(self.bucket_bits)) as usize, mixed >> self.bucket_bits))",
                        """        let mixed = mixed ^ (mixed >> self.symbol_bits);
        Some(((mixed & mask(self.bucket_bits)) as usize, mixed >> self.bucket_bits))""")
    prototype = replace(prototype, "        let folded = mixed.wrapping_mul(UNMIX)",
                        """        let mixed = mixed ^ (mixed >> self.symbol_bits);
        let folded = mixed.wrapping_mul(UNMIX)""")
elif mode == "qcrc":
    prototype = replace(prototype, "const MIX: u64 = 0x9E3779B97F4A7C15;\nconst UNMIX: u64 = 0xF1DE83E19937733D;\n", "")
    prototype = replace(prototype, "        let mixed = (packed ^ (packed >> self.symbol_bits)).wrapping_mul(MIX) & mask(2 * self.symbol_bits);",
                        "        let mixed = self.mix_bucket(packed);")
    prototype = replace(prototype, """        let folded = mixed.wrapping_mul(UNMIX) & mask(2 * self.symbol_bits);
        let packed = folded ^ (folded >> self.symbol_bits);""", "        let packed = self.mix_bucket(mixed);")
    prototype = replace(prototype, "    fn tag_shift(&self) -> u32 {", """    #[inline(always)]
    fn mix_bucket(&self, key: u64) -> u64 {
        // Only the low bits change. Reapplying the same XOR recovers the key.
        key ^ (bucket_hash(key >> self.bucket_bits) & mask(self.bucket_bits))
    }

    fn tag_shift(&self) -> u32 {""")
    prototype = replace(prototype, "#[inline(always)]\nfn reject_bits", """#[inline(always)]
fn bucket_hash(key: u64) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    // SAFETY: this build enables the Arm CRC extension.
    unsafe { return u64::from(std::arch::aarch64::__crc32cd(0, key)); }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        let mut crc = 0u64;
        // SAFETY: SSE4.2 provides CRC32C over a 64-bit register operand.
        unsafe {
            std::arch::asm!("crc32 {crc}, {key}", crc = inout(reg) crc, key = in(reg) key,
                           options(nomem, nostack, preserves_flags));
        }
        return crc;
    }
    #[allow(unreachable_code)]
    crate::utils::perfect_hash::splitmix64(key)
}

#[inline(always)]
fn reject_bits""")
(root / "quotient.rs").write_text(prototype)
