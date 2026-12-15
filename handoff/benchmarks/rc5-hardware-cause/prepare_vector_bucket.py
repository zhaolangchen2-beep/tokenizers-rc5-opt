"""Install the same affine-tag bucket with scalar, NEON/AVX2 or SVE probing."""
from pathlib import Path
import sys


root = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe"
prototype = Path(sys.argv[2]).read_text()
mode = sys.argv[3]
if mode not in ("affine", "affinevec", "affinesve", "affinecrc", "affinecsve", "affinefour"):
    raise ValueError(mode)


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected a single anchor: {before}")
    return source.replace(before, after)


if mode != "affine":
    prototype = replace(prototype, "    bucket.tags.iter().position(|&stored| stored == tag).map(|i| bucket.values[i])", """    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: baseline NEON reads two initialized four-lane tag vectors.
        let position = unsafe {
            let needle = vdupq_n_u32(tag);
            let lanes: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
            let tags = bucket.tags.as_ptr();
            let low = vandq_u32(vceqq_u32(vld1q_u32(tags), needle), vld1q_u32(lanes.as_ptr()));
            let high = vandq_u32(vceqq_u32(vld1q_u32(tags.add(4)), needle), vld1q_u32(lanes.as_ptr().add(4)));
            vmaxvq_u32(vorrq_u32(low, high))
        };
        return bucket.values.get(position.wrapping_sub(1) as usize).copied();
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check enables AVX2.
        return unsafe { match_avx2(bucket, tag) };
    }
    #[allow(unreachable_code)]
    bucket.tags.iter().position(|&stored| stored == tag).map(|i| bucket.values[i])""")
    prototype = replace(prototype, "\n#[cfg(test)]\nmod test {", """
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn match_avx2(bucket: &Bucket, tag: u32) -> Option<u32> {
    use std::arch::x86_64::*;
    // SAFETY: the aligned bucket starts with eight initialized u32 tags.
    let tags = unsafe { _mm256_load_si256(bucket.tags.as_ptr().cast()) };
    let matches = _mm256_cmpeq_epi32(tags, _mm256_set1_epi32(tag as i32));
    let bits = _mm256_movemask_ps(_mm256_castsi256_ps(matches)) as u32;
    bucket.values.get(bits.trailing_zeros() as usize).copied()
}

#[cfg(test)]
mod test {""")

if mode in ("affinesve", "affinecsve"):
    prototype = replace(prototype, "fn match_bucket(bucket: &Bucket, tag: u32) -> Option<u32> {", """fn match_bucket(bucket: &Bucket, tag: u32) -> Option<u32> {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("sve") {
        let value: u64;
        // SAFETY: SVE is available and both loads are bounded by the eight lanes.
        unsafe {
            std::arch::asm!(
                ".arch_extension sve",
                "dup z1.s, {tag:w}",
                "mov {index}, xzr",
                "2:",
                "whilelo p0.s, {index}, {end}",
                "ld1w z0.s, p0/z, [{tags}, {index}, lsl #2]",
                "cmpeq p1.s, p0/z, z0.s, z1.s",
                "ptest p0, p1.b",
                "b.ne 3f",
                "incw {index}",
                "cmp {index}, {end}",
                "b.lo 2b",
                "mov {value}, #-1",
                "b 4f",
                "3:",
                "ld1w z2.s, p1/z, [{values}, {index}, lsl #2]",
                "lastb {value:w}, p1, z2.s",
                "4:",
                tags = in(reg) bucket.tags.as_ptr(), values = in(reg) bucket.values.as_ptr(),
                tag = in(reg) tag, end = in(reg) 8usize, index = out(reg) _, value = out(reg) value,
                out("v0") _, out("v1") _, out("v2") _, out("p0") _, out("p1") _,
                options(nostack, readonly),
            );
        }
        return u32::try_from(value).ok();
    }""")

if mode in ("affinecrc", "affinecsve"):
    prototype = replace(prototype, "use super::pair_map::{MphfMap, filter_hash};", "use super::pair_map::MphfMap;")
    prototype = replace(prototype, "    let _ = mixed;\n    let hash = filter_hash(key);", "    let _ = key;\n    let hash = mixed;")
    prototype = replace(prototype, "        let (position, filter_hash) = positions(layout, key, 0);", """        let Some(packed) = layout.pack(key) else { return NONE };
        let hash = layout.hash(packed);
        let (position, filter_hash) = positions(layout, key, hash);""")
    prototype = replace(prototype, """        let Some(packed) = layout.pack(key) else { return NONE };
        let hash = layout.hash(packed);
        let bucket =""", "        let bucket =")

if mode == "affinefour":
    prototype = prototype.replace("align(64)", "align(32)").replace("[u32; 8]", "[u32; 4]")
    prototype = replace(prototype, "keys.len().div_ceil(6)", "keys.len().div_ceil(3)")
    prototype = replace(prototype, """            let lanes: [u32; 4] = [1, 2, 3, 4, 5, 6, 7, 8];
            let tags = bucket.tags.as_ptr();
            let low = vandq_u32(vceqq_u32(vld1q_u32(tags), needle), vld1q_u32(lanes.as_ptr()));
            let high = vandq_u32(vceqq_u32(vld1q_u32(tags.add(4)), needle), vld1q_u32(lanes.as_ptr().add(4)));
            vmaxvq_u32(vorrq_u32(low, high))""", """            let lanes: [u32; 4] = [1, 2, 3, 4];
            let tags = vld1q_u32(bucket.tags.as_ptr());
            vmaxvq_u32(vandq_u32(vceqq_u32(tags, needle), vld1q_u32(lanes.as_ptr())))""")
    prototype = replace(prototype, "baseline NEON reads two initialized four-lane tag vectors", "baseline NEON reads the four initialized tags")
    prototype = replace(prototype, """    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check enables AVX2.
        return unsafe { match_avx2(bucket, tag) };
    }""", """    {
        use std::arch::x86_64::*;
        // SAFETY: x86_64 provides SSE2 and the bucket starts with four aligned tags.
        let mask = unsafe {
            let tags = _mm_load_si128(bucket.tags.as_ptr().cast());
            let hits = _mm_cmpeq_epi32(tags, _mm_set1_epi32(tag as i32));
            _mm_movemask_ps(_mm_castsi128_ps(hits)) as u32
        };
        return bucket.values.get(mask.trailing_zeros() as usize).copied();
    }""")
    start = prototype.index('#[cfg(target_arch = "x86_64")]\n#[target_feature(enable = "avx2")]')
    end = prototype.index("#[cfg(test)]", start)
    prototype = prototype[:start] + prototype[end:]

mod = root / "mod.rs"
mod.write_text(replace(mod.read_text(), "mod pair_map;", "mod pair_map;\nmod vector_bucket;"))
pair = root / "pair_map.rs"
if mode not in ("affinecrc", "affinecsve"):
    pair.write_text(replace(pair.read_text(), "fn filter_hash(key: u64)", "pub(super) fn filter_hash(key: u64)"))
tables = root / "tables.rs"
tables.write_text(tables.read_text().replace("pair_map::MphfMap", "vector_bucket::ColdPairs").replace("MphfMap", "ColdPairs"))
(root / "vector_bucket.rs").write_text(prototype)
