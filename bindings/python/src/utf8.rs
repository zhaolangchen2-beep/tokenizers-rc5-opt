#[cfg(feature = "abi3")]
mod abi3_fallback {
    use pyo3::prelude::*;

    use crate::input::PyInput;

    pub fn extract(obj: &Bound<'_, PyAny>) -> PyResult<PyInput> {
        obj.extract()
    }

    pub fn source<'s>(_obj: &'s Bound<'_, PyAny>) -> Option<&'s [u16]> {
        None
    }

    pub fn local(_chunk: &[u16]) -> Option<String> {
        None
    }
}

#[cfg(feature = "abi3")]
pub use abi3_fallback::{extract, local, source};

#[cfg(not(feature = "abi3"))]
pub use cpython311::{extract, local, source};

#[cfg(not(feature = "abi3"))]
mod cpython311 {
    use std::sync::OnceLock;

    use pyo3::{ffi, prelude::*};

    use crate::input::PyInput;

    #[inline]
    fn is_cpython_311(py: Python<'_>) -> bool {
        static IS_311: OnceLock<bool> = OnceLock::new();
        *IS_311.get_or_init(|| {
            let v = py.version_info();
            v.major == 3 && v.minor == 11
        })
    }

    pub fn extract(obj: &Bound<'_, PyAny>) -> PyResult<PyInput> {
        if is_cpython_311(obj.py()) {
            // SAFETY: Verified CPython 3.11 non-abi3 build. The bound object and GIL
            // keep the immutable canonical backing store live.
            unsafe {
                let p = obj.as_ptr();
                if ffi::PyUnicode_CheckExact(p) != 0
                    && ffi::PyUnicode_IS_READY(p) != 0
                    && ffi::PyUnicode_KIND(p) == 2
                    && ffi::PyUnicode_GET_LENGTH(p) >= 131072
                    && (*p.cast::<ffi::PyCompactUnicodeObject>()).utf8.is_null()
                {
                    let src = std::slice::from_raw_parts(
                        ffi::PyUnicode_DATA(p).cast::<u16>(),
                        ffi::PyUnicode_GET_LENGTH(p) as usize,
                    );
                    if src.len() <= u32::MAX as usize
                        && let Some(s) = convert(src)
                    {
                        return Ok(PyInput::Single(s));
                    }
                }
            }
        }
        obj.extract()
    }

    fn convert(src: &[u16]) -> Option<String> {
        let pool = tk::parallelism::pool()?;
        static UTF_SEGMENTS: OnceLock<usize> = OnceLock::new();
        let count = *UTF_SEGMENTS.get_or_init(|| {
            std::env::var("UTF_SEGMENTS")
                .ok()
                .and_then(|x| x.parse::<usize>().ok())
                .filter(|&n| (1..=96).contains(&n))
                .unwrap_or(24)
        });
        let width = src.len().div_ceil(count);
        let mut bytes = Vec::<u8>::with_capacity(src.len() * 3);
        let bad = std::sync::atomic::AtomicBool::new(false);
        let mut n = 0usize;
        let mut tail = bytes.spare_capacity_mut();
        pool.scope_fifo(|scope| {
            for chunk in src.chunks(width) {
                let size = size_of_chunk(chunk);
                n += size;
                let (dst, rest) = std::mem::take(&mut tail).split_at_mut(size);
                tail = rest;
                let fail = &bad;
                scope.spawn_fifo(move |_| {
                    if !write_chunk(chunk, dst) {
                        fail.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
        if bad.into_inner() {
            return None;
        }
        // SAFETY: Each disjoint interval was filled by valid scalar UTF-8 or a checked SIMD block.
        unsafe {
            bytes.set_len(n);
            Some(String::from_utf8_unchecked(bytes))
        }
    }

    fn write_chunk(src: &[u16], dst: &mut [std::mem::MaybeUninit<u8>]) -> bool {
        let mut i = 0;
        let mut j = 0;
        let p = dst.as_mut_ptr().cast::<u8>();
        while i < src.len() {
            if j >= dst.len() {
                return false;
            }
            #[cfg(target_arch = "aarch64")]
            if i + 8 <= src.len() && j + 24 <= dst.len() {
                use std::arch::aarch64::*;
                unsafe {
                    let x = vld1q_u16(src.as_ptr().add(i));
                    let invalid = vorrq_u16(
                        vcltq_u16(x, vdupq_n_u16(2048)),
                        vceqq_u16(vshrq_n_u16::<11>(x), vdupq_n_u16(27)),
                    );
                    if vmaxvq_u16(invalid) == 0 {
                        let a = vorr_u8(vshrn_n_u16::<4>(vshrq_n_u16::<8>(x)), vdup_n_u8(224));
                        let b = vorr_u8(
                            vand_u8(vshrn_n_u16::<6>(x), vdup_n_u8(63)),
                            vdup_n_u8(128),
                        );
                        let c = vorr_u8(vand_u8(vmovn_u16(x), vdup_n_u8(63)), vdup_n_u8(128));
                        vst3_u8(p.add(j), uint8x8x3_t(a, b, c));
                        i += 8;
                        j += 24;
                        continue;
                    }
                }
            }
            let Some(c) = char::from_u32(src[i] as u32) else {
                return false;
            };
            let mut buf = [0; 4];
            let s = c.encode_utf8(&mut buf);
            if j + s.len() > dst.len() {
                return false;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(s.as_ptr(), p.add(j), s.len());
            }
            j += s.len();
            i += 1;
        }
        j == dst.len()
    }

    fn size_of_chunk(src: &[u16]) -> usize {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("sve") {
            return unsafe { sve_size(src) };
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
            return unsafe { avx_size(src) };
        }
        scalar_size(src)
    }

    fn scalar_size(src: &[u16]) -> usize {
        src.iter()
            .map(|&v| 1usize + (v >= 128) as usize + (v >= 2048) as usize)
            .sum()
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "sve")]
    unsafe fn sve_size(src: &[u16]) -> usize {
        let saved: usize;
        // For each code point subtract one byte below 2048 and another below 128.
        unsafe {
            std::arch::asm!(
                "mov {i}, xzr",
                "mov {saved}, xzr",
                "dup z1.h, {mid:w}",
                "dup z2.h, {low:w}",
                "2:",
                "whilelo p0.h, {i}, {len}",
                "ld1h {{ z0.h }}, p0/z, [{ptr}, {i}, lsl #1]",
                "cmplo p1.h, p0/z, z0.h, z1.h",
                "cmplo p2.h, p0/z, z0.h, z2.h",
                "incp {saved}, p1.h",
                "incp {saved}, p2.h",
                "inch {i}",
                "cmp {i}, {len}",
                "b.lo 2b",
                ptr = in(reg) src.as_ptr(),
                len = in(reg) src.len(),
                low = in(reg) 128u32,
                mid = in(reg) 2048u32,
                i = out(reg) _,
                saved = out(reg) saved,
                out("p0") _, out("p1") _, out("p2") _,
                out("z0") _, out("z1") _, out("z2") _,
                options(readonly, nostack)
            );
        }
        3 * src.len() - saved
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn avx_size(src: &[u16]) -> usize {
        use std::arch::x86_64::*;
        let mut saved = 0usize;
        let mut chunks = src.chunks_exact(16);
        for row in &mut chunks {
            let x = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
            let a = _mm256_cmpeq_epi16(_mm256_srli_epi16::<11>(x), _mm256_setzero_si256());
            let b = _mm256_cmpeq_epi16(_mm256_srli_epi16::<7>(x), _mm256_setzero_si256());
            saved += _mm256_movemask_epi8(a).count_ones() as usize
                + _mm256_movemask_epi8(b).count_ones() as usize;
        }
        (src.len() - chunks.remainder().len()) * 3 - saved / 2 + scalar_size(chunks.remainder())
    }

    pub fn source<'s>(obj: &'s Bound<'_, PyAny>) -> Option<&'s [u16]> {
        if !is_cpython_311(obj.py()) {
            return None;
        }
        // SAFETY: Exact, ready CPython 3.11 str objects keep immutable canonical storage while borrowed.
        unsafe {
            let p = obj.as_ptr();
            if ffi::PyUnicode_CheckExact(p) != 0
                && ffi::PyUnicode_IS_READY(p) != 0
                && ffi::PyUnicode_KIND(p) == 2
                && ffi::PyUnicode_GET_LENGTH(p) >= 131072
            {
                return Some(std::slice::from_raw_parts(
                    ffi::PyUnicode_DATA(p).cast::<u16>(),
                    ffi::PyUnicode_GET_LENGTH(p) as usize,
                ));
            }
        }
        None
    }

    pub fn local(chunk: &[u16]) -> Option<String> {
        let n = size_of_chunk(chunk);
        let mut bytes = Vec::<u8>::with_capacity(n);
        if !write_chunk(chunk, &mut bytes.spare_capacity_mut()[..n]) {
            return None;
        }
        // SAFETY: write_chunk validates the scalars and exact length.
        unsafe {
            bytes.set_len(n);
            Some(String::from_utf8_unchecked(bytes))
        }
    }
}
