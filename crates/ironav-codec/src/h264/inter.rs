//! Inter prediction sample interpolation (ITU-T H.264 8.4.2.2) and weighted prediction (8.4.2.3).

fn clip1(v: i32, maxv: i32) -> u16 {
    v.clamp(0, maxv) as u16
}

/// Predicts a `w` x `h` luma block whose top-left is at (`x`, `y`) in the reference, displaced by
/// the quarter-sample vector (`mx`, `my`). The reference is `pw` x `ph`; samples outside it repeat
/// the nearest edge sample.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn luma_mc(refp: &[u16], pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], maxv: i32) {
    luma_mc_st(refp, pw, pw, ph, x, y, mx, my, w, h, out, w, maxv)
}

/// Asks the processor to fetch the cache lines of the `w` x `h` samples at (`x`, `y`) of a plane
/// of `pw` x `ph` samples (rows `stride` apart in `p`), clamped to the plane. A macroblock's
/// reference rows are a row apart each, too many streams for the hardware to follow, and they are
/// not in the cache the first time they are read.
pub fn prefetch(p: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, w: usize, h: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let x0 = x.clamp(0, pw as i32 - 1) as usize;
        let x1 = (x + w as i32 - 1).clamp(0, pw as i32 - 1) as usize;
        let same_line = (x0 >> 5) == (x1 >> 5);
        for r in (0..h).step_by(2) {
            let o = (y + r as i32).clamp(0, ph as i32 - 1) as usize * stride;
            if let Some(v) = p.get(o + x0) {
                // SAFETY: the address is that of a sample of `p`, and a prefetch changes nothing
                unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(std::ptr::from_ref(v).cast()) };
            }
            if !same_line {
                if let Some(v) = p.get(o + x1) {
                    // SAFETY: as above
                    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(std::ptr::from_ref(v).cast()) };
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (p, stride, pw, ph, x, y, w, h);
}

/// Prefetch cache lines of an 8-bit reference block (64-byte cache lines -> `x >> 6`).
pub fn prefetch_u8(p: &[u8], stride: usize, pw: usize, ph: usize, x: i32, y: i32, w: usize, h: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let x0 = x.clamp(0, pw as i32 - 1) as usize;
        let x1 = (x + w as i32 - 1).clamp(0, pw as i32 - 1) as usize;
        let same_line = (x0 >> 6) == (x1 >> 6);
        for r in (0..h).step_by(2) {
            let o = (y + r as i32).clamp(0, ph as i32 - 1) as usize * stride;
            if let Some(v) = p.get(o + x0) {
                // SAFETY: the address is that of a sample of `p`, and a prefetch changes nothing
                unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(std::ptr::from_ref(v).cast()) };
            }
            if !same_line {
                if let Some(v) = p.get(o + x1) {
                    // SAFETY: as above
                    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(std::ptr::from_ref(v).cast()) };
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (p, stride, pw, ph, x, y, w, h);
}

/// `luma_mc` from a reference whose rows are `stride` samples apart (a field of a frame: twice
/// the width, from the field's first row).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn luma_mc_st(refp: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], os: usize, maxv: i32) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    luma_mc_st_with(refp, stride, pw, ph, x, y, mx, my, w, h, out, os, maxv, has_avx2);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn luma_mc_st_with(
    refp: &[u16],
    stride: usize,
    pw: usize,
    ph: usize,
    x: i32,
    y: i32,
    mx: i32,
    my: i32,
    w: usize,
    h: usize,
    out: &mut [u16],
    os: usize,
    maxv: i32,
    has_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: the CPU supports AVX2, checked by caller; the function is otherwise safe code
        unsafe { luma_mc_avx2(refp, stride, pw, ph, x, y, mx, my, w, h, out, os, maxv) };
        return;
    }
    let _ = has_avx2;
    luma_mc_impl::<false>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os, maxv)
}

/// `luma_mc_impl` compiled for AVX2, so that its loops are vectorised with it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn luma_mc_avx2(refp: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], os: usize, maxv: i32) {
    luma_mc_impl::<true>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os, maxv)
}

/// One of the sample planes the quarter-sample positions are made from (8.4.2.2.1), as a row of a block.
#[derive(Clone, Copy)]
enum Src {
    /// Full samples, `ro` rows down and `co` columns right of the block.
    G(usize, usize),
    /// Rounded horizontal half samples `b`, `ro` rows down.
    Bh(usize),
    /// Rounded vertical half samples `h`, `co` columns right.
    Hv(usize),
    /// The centre half samples `j`.
    Jj,
}

/// AVX2 interpolation of 8-bit samples (held in `u16`s), 16 columns at a time: the 6-tap sums of
/// 8-bit samples fit 16 bits, which is what makes 16 lanes possible. Blocks narrower than 16
/// compute the lanes past their width too (from samples of the window that exist) and drop them.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Src;
    use std::arch::x86_64::*;

    /// Stores the first `out.len()` (at most 16) lanes of `v` in `out`. The usual block widths
    /// are single stores: a copy of a variable length would be a call to `memcpy` per row.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn put(out: &mut [u16], v: __m256i) {
        let low = _mm256_castsi256_si128(v);
        // SAFETY: each store writes `out.len()` samples of `out`, and unaligned stores need nothing more
        unsafe {
            match out.len() {
                16 => _mm256_storeu_si256(out.as_mut_ptr().cast(), v),
                8 => _mm_storeu_si128(out.as_mut_ptr().cast(), low),
                4 => _mm_storel_epi64(out.as_mut_ptr().cast(), low),
                2 => out.as_mut_ptr().cast::<i32>().write_unaligned(_mm_cvtsi128_si32(low)),
                w => {
                    let mut buf = [0u16; 16];
                    _mm256_storeu_si256(buf.as_mut_ptr().cast(), v);
                    out.copy_from_slice(&buf[..w]);
                }
            }
        }
    }

    /// a - 5 b + 20 c + 20 d - 5 e + f, in 16 bits (shift-add avoids vpmullw latency).
    #[target_feature(enable = "avx2")]
    #[inline]
    fn tap6(a: __m256i, b: __m256i, c: __m256i, d: __m256i, e: __m256i, f: __m256i) -> __m256i {
        let outer = _mm256_add_epi16(a, f);
        let cd = _mm256_add_epi16(c, d);
        let be = _mm256_add_epi16(b, e);
        let mid5 = _mm256_add_epi16(_mm256_slli_epi16::<2>(cd), cd);
        let near = _mm256_add_epi16(_mm256_slli_epi16::<2>(be), be);
        _mm256_sub_epi16(_mm256_add_epi16(outer, _mm256_slli_epi16::<2>(mid5)), near)
    }

    /// The same in 32 bits, for the sums of sums (shift-add replaces 10-cycle vpmulld).
    #[target_feature(enable = "avx2")]
    #[inline]
    fn tap6_32(a: __m256i, b: __m256i, c: __m256i, d: __m256i, e: __m256i, f: __m256i) -> __m256i {
        let outer = _mm256_add_epi32(a, f);
        let cd = _mm256_add_epi32(c, d);
        let be = _mm256_add_epi32(b, e);
        let mid5 = _mm256_add_epi32(_mm256_slli_epi32::<2>(cd), cd);
        let near = _mm256_add_epi32(_mm256_slli_epi32::<2>(be), be);
        _mm256_sub_epi32(_mm256_add_epi32(outer, _mm256_slli_epi32::<2>(mid5)), near)
    }

    /// Clip1((v + 16) >> 5) for 8-bit samples.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn round5(v: __m256i) -> __m256i {
        let s = _mm256_srai_epi16(_mm256_add_epi16(v, _mm256_set1_epi16(16)), 5);
        _mm256_min_epi16(_mm256_max_epi16(s, _mm256_setzero_si256()), _mm256_set1_epi16(255))
    }

    /// 10-bit AVX2 6-tap luma MC (8 columns at a time in 32-bit lanes, 2 passes when `w > 8`).
    ///
    /// SAFETY: AVX2 must be available; `src` must hold `w + 5` samples per row for `h + 5` rows.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma_hi(src: &[u16], stride: usize, base: usize, fx: usize, fy: usize, w: usize, h: usize, out: &mut [u16], os: usize, maxv: i32) {
        let sp = src.as_ptr().add(base);
        let op = out.as_mut_ptr();
        let zero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(maxv);
        let r16 = _mm256_set1_epi32(16);
        let r512 = _mm256_set1_epi32(512);
        let ld8 = |r: usize, c: usize| -> __m256i { _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(r * stride + c).cast())) };
        let pack_clamp = |v: __m256i| -> __m128i {
            let cl = _mm256_min_epi32(_mm256_max_epi32(v, zero), vmax);
            _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(cl, cl)))
        };
        let store_part = |dst: *mut u16, v: __m128i, cols: usize| match cols {
            8 => _mm_storeu_si128(dst.cast(), v),
            4 => _mm_storel_epi64(dst.cast(), v),
            2 => dst.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v)),
            n => {
                let mut tmp = [0u16; 8];
                _mm_storeu_si128(tmp.as_mut_ptr().cast(), v);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, n);
            }
        };

        let jj_case = (fx == 2 && fy != 0) || (fy == 2 && fx != 0);
        let (a_src, b_src) = match (fx, fy) {
            (1, 0) => (Src::G(0, 0), Some(Src::Bh(0))),
            (2, 0) => (Src::Bh(0), None),
            (3, 0) => (Src::G(0, 1), Some(Src::Bh(0))),
            (0, 1) => (Src::G(0, 0), Some(Src::Hv(0))),
            (0, 2) => (Src::Hv(0), None),
            (0, 3) => (Src::G(1, 0), Some(Src::Hv(0))),
            (1, 1) => (Src::Bh(0), Some(Src::Hv(0))),
            (3, 1) => (Src::Bh(0), Some(Src::Hv(1))),
            (1, 3) => (Src::Bh(1), Some(Src::Hv(0))),
            (3, 3) => (Src::Bh(1), Some(Src::Hv(1))),
            (2, 1) => (Src::Bh(0), Some(Src::Jj)),
            (2, 3) => (Src::Bh(1), Some(Src::Jj)),
            (1, 2) => (Src::Hv(0), Some(Src::Jj)),
            (3, 2) => (Src::Hv(1), Some(Src::Jj)),
            _ => (Src::Jj, None),
        };

        let mut col = 0usize;
        while col < w {
            let cols = (w - col).min(8);
            let mut b1 = [zero; 21];
            if fx != 0 {
                let (rb, re) = if jj_case { (0, h + 5) } else { (2, h + 3) };
                for rr in rb..re {
                    b1[rr] = tap6_32(ld8(rr, col), ld8(rr, col + 1), ld8(rr, col + 2), ld8(rr, col + 3), ld8(rr, col + 4), ld8(rr, col + 5));
                }
            }
            let fetch = |s: Src, r: usize| -> __m128i {
                match s {
                    Src::G(ro, co) => _mm_loadu_si128(sp.add((r + 2 + ro) * stride + col + 2 + co).cast()),
                    Src::Bh(ro) => pack_clamp(_mm256_srai_epi32::<5>(_mm256_add_epi32(b1[r + 2 + ro], r16))),
                    Src::Hv(co) => {
                        let o = col + 2 + co;
                        let s = tap6_32(ld8(r, o), ld8(r + 1, o), ld8(r + 2, o), ld8(r + 3, o), ld8(r + 4, o), ld8(r + 5, o));
                        pack_clamp(_mm256_srai_epi32::<5>(_mm256_add_epi32(s, r16)))
                    }
                    Src::Jj => {
                        let s = tap6_32(b1[r], b1[r + 1], b1[r + 2], b1[r + 3], b1[r + 4], b1[r + 5]);
                        pack_clamp(_mm256_srai_epi32::<10>(_mm256_add_epi32(s, r512)))
                    }
                }
            };
            for r in 0..h {
                let va = fetch(a_src, r);
                let res = match b_src {
                    None => va,
                    Some(bs) => _mm_avg_epu16(va, fetch(bs, r)),
                };
                store_part(op.add(r * os + col), res, cols);
            }
            col += 8;
        }
    }

    /// Stores the first `w` (at most 8) lanes of `v` into `dst`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn put8(dst: *mut u16, w: usize, v: __m128i) {
        match w {
            8 => _mm_storeu_si128(dst.cast(), v),
            4 => _mm_storel_epi64(dst.cast(), v),
            2 => dst.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v)),
            n => {
                let mut buf = [0u16; 8];
                _mm_storeu_si128(buf.as_mut_ptr().cast(), v);
                std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, n);
            }
        }
    }

    /// a - 5 b + 20 c + 20 d - 5 e + f, in 16 bits (8 lanes, shift-add).
    #[target_feature(enable = "avx2")]
    #[inline]
    fn tap6_128(a: __m128i, b: __m128i, c: __m128i, d: __m128i, e: __m128i, f: __m128i) -> __m128i {
        let outer = _mm_add_epi16(a, f);
        let cd = _mm_add_epi16(c, d);
        let be = _mm_add_epi16(b, e);
        let mid5 = _mm_add_epi16(_mm_slli_epi16::<2>(cd), cd);
        let near = _mm_add_epi16(_mm_slli_epi16::<2>(be), be);
        _mm_sub_epi16(_mm_add_epi16(outer, _mm_slli_epi16::<2>(mid5)), near)
    }

    /// Clip1((v + 16) >> 5) for 8-bit samples (8 lanes).
    #[target_feature(enable = "avx2")]
    #[inline]
    fn round5_128(v: __m128i) -> __m128i {
        let s = _mm_srai_epi16(_mm_add_epi16(v, _mm_set1_epi16(16)), 5);
        _mm_min_epi16(_mm_max_epi16(s, _mm_setzero_si128()), _mm_set1_epi16(255))
    }

    /// Clip1((j + 512) >> 10) for 8 columns of 16-bit horizontal sums.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn centre8(b0: __m128i, b1: __m128i, b2: __m128i, b3: __m128i, b4: __m128i, b5: __m128i) -> __m128i {
        let s = tap6_32(
            _mm256_cvtepi16_epi32(b0),
            _mm256_cvtepi16_epi32(b1),
            _mm256_cvtepi16_epi32(b2),
            _mm256_cvtepi16_epi32(b3),
            _mm256_cvtepi16_epi32(b4),
            _mm256_cvtepi16_epi32(b5),
        );
        let q = _mm256_srai_epi32::<10>(_mm256_add_epi32(s, _mm256_set1_epi32(512)));
        let p = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q, q)));
        _mm_min_epi16(_mm_max_epi16(p, _mm_setzero_si128()), _mm_set1_epi16(255))
    }

    /// Clip1((j + 512) >> 10) for 16 columns of 16-bit horizontal sums.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn centre16(b0: __m256i, b1: __m256i, b2: __m256i, b3: __m256i, b4: __m256i, b5: __m256i) -> __m256i {
        let lo = |x: __m256i| _mm256_cvtepi16_epi32(_mm256_castsi256_si128(x));
        let hi = |x: __m256i| _mm256_cvtepi16_epi32(_mm256_extracti128_si256(x, 1));
        let r = _mm256_set1_epi32(512);
        let l = _mm256_srai_epi32::<10>(_mm256_add_epi32(tap6_32(lo(b0), lo(b1), lo(b2), lo(b3), lo(b4), lo(b5)), r));
        let h = _mm256_srai_epi32::<10>(_mm256_add_epi32(tap6_32(hi(b0), hi(b1), hi(b2), hi(b3), hi(b4), hi(b5)), r));
        let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(l, h));
        _mm256_min_epi16(_mm256_max_epi16(p, _mm256_setzero_si256()), _mm256_set1_epi16(255))
    }

    /// 8-wide 8-bit 6-tap luma MC for `w <= 8`, using 128-bit sliding windows (zero stack arrays).
    ///
    /// SAFETY: AVX2 must be available; `src` must hold 13 samples from `base + (h + 4) * stride`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma8_w8(src: &[u16], stride: usize, base: usize, fx: usize, fy: usize, w: usize, h: usize, out: &mut [u16], os: usize) {
        let sp = src.as_ptr().add(base);
        let op = out.as_mut_ptr();
        let ld = |r: usize, c: usize| -> __m128i { _mm_loadu_si128(sp.add(r * stride + c).cast()) };
        let htap = |r: usize| -> __m128i { tap6_128(ld(r, 0), ld(r, 1), ld(r, 2), ld(r, 3), ld(r, 4), ld(r, 5)) };

        if fy == 0 {
            for r in 0..h {
                let bh = round5_128(htap(r + 2));
                let v = match fx {
                    1 => _mm_avg_epu16(ld(r + 2, 2), bh),
                    2 => bh,
                    _ => _mm_avg_epu16(ld(r + 2, 3), bh),
                };
                put8(op.add(r * os), w, v);
            }
            return;
        }
        if fx == 0 {
            let (mut r0, mut r1, mut r2, mut r3, mut r4) = (ld(0, 2), ld(1, 2), ld(2, 2), ld(3, 2), ld(4, 2));
            for r in 0..h {
                let r5 = ld(r + 5, 2);
                let hv = round5_128(tap6_128(r0, r1, r2, r3, r4, r5));
                let v = match fy {
                    1 => _mm_avg_epu16(r2, hv),
                    2 => hv,
                    _ => _mm_avg_epu16(r3, hv),
                };
                put8(op.add(r * os), w, v);
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
            }
            return;
        }
        if fx != 2 && fy != 2 {
            // (1,1), (3,1), (1,3), (3,3): Bh(ro) avg Hv(co), both in sliding registers.
            let co = usize::from(fx == 3);
            let ro = usize::from(fy == 3);
            let col = 2 + co;
            let (mut r0, mut r1, mut r2, mut r3, mut r4) = (ld(0, col), ld(1, col), ld(2, col), ld(3, col), ld(4, col));
            for r in 0..h {
                let r5 = ld(r + 5, col);
                let hv = round5_128(tap6_128(r0, r1, r2, r3, r4, r5));
                let bh = round5_128(htap(r + 2 + ro));
                put8(op.add(r * os), w, _mm_avg_epu16(bh, hv));
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
            }
            return;
        }
        // Centre jj cases: (2,2), (2,1), (2,3), (1,2), (3,2).
        let (mut b0, mut b1, mut b2, mut b3, mut b4) = (htap(0), htap(1), htap(2), htap(3), htap(4));
        if fx == 2 {
            for r in 0..h {
                let b5 = htap(r + 5);
                let jj = centre8(b0, b1, b2, b3, b4, b5);
                let v = match fy {
                    1 => _mm_avg_epu16(round5_128(b2), jj),
                    2 => jj,
                    _ => _mm_avg_epu16(round5_128(b3), jj),
                };
                put8(op.add(r * os), w, v);
                b0 = b1;
                b1 = b2;
                b2 = b3;
                b3 = b4;
                b4 = b5;
            }
        } else {
            let col = 2 + usize::from(fx == 3);
            let (mut v0, mut v1, mut v2, mut v3, mut v4) = (ld(0, col), ld(1, col), ld(2, col), ld(3, col), ld(4, col));
            for r in 0..h {
                let b5 = htap(r + 5);
                let v5 = ld(r + 5, col);
                let jj = centre8(b0, b1, b2, b3, b4, b5);
                let hv = round5_128(tap6_128(v0, v1, v2, v3, v4, v5));
                put8(op.add(r * os), w, _mm_avg_epu16(hv, jj));
                b0 = b1;
                b1 = b2;
                b2 = b3;
                b3 = b4;
                b4 = b5;
                v0 = v1;
                v1 = v2;
                v2 = v3;
                v3 = v4;
                v4 = v5;
            }
        }
    }

    /// Interpolates the quarter-sample position (`fx`, `fy`) (not 0, 0) of a `w` x `h` block (at
    /// most 16 x 16) from the window of (w + 5) x (h + 5) samples at `base` of `src`, whose rows are
    /// `stride` apart, into `out`, using 256-bit sliding windows (zero stack arrays).
    ///
    /// SAFETY: the CPU must support AVX2, and `src` must hold 21 samples from the start of the
    /// window's last row.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma8(src: &[u16], stride: usize, base: usize, fx: usize, fy: usize, w: usize, h: usize, out: &mut [u16], os: usize) {
        let sp = src.as_ptr().add(base);
        let ld = |r: usize, c: usize| -> __m256i { _mm256_loadu_si256(sp.add(r * stride + c).cast()) };
        let htap = |r: usize| -> __m256i { tap6(ld(r, 0), ld(r, 1), ld(r, 2), ld(r, 3), ld(r, 4), ld(r, 5)) };

        if fy == 0 {
            for r in 0..h {
                let bh = round5(htap(r + 2));
                let v = match fx {
                    1 => _mm256_avg_epu16(ld(r + 2, 2), bh),
                    2 => bh,
                    _ => _mm256_avg_epu16(ld(r + 2, 3), bh),
                };
                put(&mut out[r * os..r * os + w], v);
            }
            return;
        }
        if fx == 0 {
            let (mut r0, mut r1, mut r2, mut r3, mut r4) = (ld(0, 2), ld(1, 2), ld(2, 2), ld(3, 2), ld(4, 2));
            for r in 0..h {
                let r5 = ld(r + 5, 2);
                let hv = round5(tap6(r0, r1, r2, r3, r4, r5));
                let v = match fy {
                    1 => _mm256_avg_epu16(r2, hv),
                    2 => hv,
                    _ => _mm256_avg_epu16(r3, hv),
                };
                put(&mut out[r * os..r * os + w], v);
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
            }
            return;
        }
        if fx != 2 && fy != 2 {
            let co = usize::from(fx == 3);
            let ro = usize::from(fy == 3);
            let col = 2 + co;
            let (mut r0, mut r1, mut r2, mut r3, mut r4) = (ld(0, col), ld(1, col), ld(2, col), ld(3, col), ld(4, col));
            for r in 0..h {
                let r5 = ld(r + 5, col);
                let hv = round5(tap6(r0, r1, r2, r3, r4, r5));
                let bh = round5(htap(r + 2 + ro));
                put(&mut out[r * os..r * os + w], _mm256_avg_epu16(bh, hv));
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
            }
            return;
        }
        let (mut b0, mut b1, mut b2, mut b3, mut b4) = (htap(0), htap(1), htap(2), htap(3), htap(4));
        if fx == 2 {
            for r in 0..h {
                let b5 = htap(r + 5);
                let jj = centre16(b0, b1, b2, b3, b4, b5);
                let v = match fy {
                    1 => _mm256_avg_epu16(round5(b2), jj),
                    2 => jj,
                    _ => _mm256_avg_epu16(round5(b3), jj),
                };
                put(&mut out[r * os..r * os + w], v);
                b0 = b1;
                b1 = b2;
                b2 = b3;
                b3 = b4;
                b4 = b5;
            }
        } else {
            let col = 2 + usize::from(fx == 3);
            let (mut v0, mut v1, mut v2, mut v3, mut v4) = (ld(0, col), ld(1, col), ld(2, col), ld(3, col), ld(4, col));
            for r in 0..h {
                let b5 = htap(r + 5);
                let v5 = ld(r + 5, col);
                let jj = centre16(b0, b1, b2, b3, b4, b5);
                let hv = round5(tap6(v0, v1, v2, v3, v4, v5));
                put(&mut out[r * os..r * os + w], _mm256_avg_epu16(hv, jj));
                b0 = b1;
                b1 = b2;
                b2 = b3;
                b3 = b4;
                b4 = b5;
                v0 = v1;
                v1 = v2;
                v2 = v3;
                v3 = v4;
                v4 = v5;
            }
        }
    }

    /// Eighth-sample bilinear interpolation of a `w` x `h` block (`w <= 8`), 8 lanes in 128-bit
    /// SSE2/AVX2 with row reuse and 1D fast paths.
    ///
    /// SAFETY: AVX2 must be available; `src` must hold 9 samples from `base + h * stride`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bilinear_w8(out: &mut [u16], os: usize, w: usize, h: usize, fx: i32, fy: i32, src: &[u16], stride: usize, base: usize) {
        let sp = src.as_ptr().add(base);
        let op = out.as_mut_ptr();
        let ld = |r: usize, c: usize| -> __m128i { _mm_loadu_si128(sp.add(r * stride + c).cast()) };
        if fy == 0 {
            let wa = _mm_set1_epi16((8 - fx) as i16);
            let wb = _mm_set1_epi16(fx as i16);
            let rnd = _mm_set1_epi16(4);
            for r in 0..h {
                let v = _mm_srli_epi16::<3>(_mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(ld(r, 0), wa), _mm_mullo_epi16(ld(r, 1), wb)), rnd));
                put8(op.add(r * os), w, v);
            }
            return;
        }
        if fx == 0 {
            let wa = _mm_set1_epi16((8 - fy) as i16);
            let wc = _mm_set1_epi16(fy as i16);
            let rnd = _mm_set1_epi16(4);
            let mut r0 = ld(0, 0);
            for r in 0..h {
                let r1 = ld(r + 1, 0);
                let v = _mm_srli_epi16::<3>(_mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(r0, wa), _mm_mullo_epi16(r1, wc)), rnd));
                put8(op.add(r * os), w, v);
                r0 = r1;
            }
            return;
        }
        let wa = _mm_set1_epi16(((8 - fx) * (8 - fy)) as i16);
        let wb = _mm_set1_epi16((fx * (8 - fy)) as i16);
        let wc = _mm_set1_epi16(((8 - fx) * fy) as i16);
        let wd = _mm_set1_epi16((fx * fy) as i16);
        let round = _mm_set1_epi16(32);
        let mut r0a = ld(0, 0);
        let mut r0b = ld(0, 1);
        for r in 0..h {
            let r1a = ld(r + 1, 0);
            let r1b = ld(r + 1, 1);
            let mut v = _mm_mullo_epi16(r0a, wa);
            v = _mm_add_epi16(v, _mm_mullo_epi16(r0b, wb));
            v = _mm_add_epi16(v, _mm_mullo_epi16(r1a, wc));
            v = _mm_add_epi16(v, _mm_mullo_epi16(r1b, wd));
            v = _mm_srli_epi16::<6>(_mm_add_epi16(v, round));
            put8(op.add(r * os), w, v);
            r0a = r1a;
            r0b = r1b;
        }
    }

    /// Eighth-sample bilinear interpolation of a `w` x `h` block (`w` at most 16) from the window of
    /// (w + 1) x (h + 1) samples at `base` of `src`, for samples of at most 10 bits.
    ///
    /// SAFETY: the CPU must support AVX2, and `src` must hold 17 samples from the start of the
    /// window's last row.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bilinear(out: &mut [u16], os: usize, w: usize, h: usize, fx: i32, fy: i32, src: &[u16], stride: usize, base: usize) {
        let sp = src.as_ptr().add(base);
        let ld = |r: usize, c: usize| -> __m256i { _mm256_loadu_si256(sp.add(r * stride + c).cast()) };
        let k = |v: i32| _mm256_set1_epi16(v as i16);
        let (wa, wb, wc, wd) = (k((8 - fx) * (8 - fy)), k(fx * (8 - fy)), k((8 - fx) * fy), k(fx * fy));
        let round = k(32);
        let mut r0a = ld(0, 0);
        let mut r0b = ld(0, 1);
        for r in 0..h {
            let r1a = ld(r + 1, 0);
            let r1b = ld(r + 1, 1);
            // the weights sum to 64, so with 10-bit samples the sum is below 2^16: no overflow
            let mut v = _mm256_mullo_epi16(r0a, wa);
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(r0b, wb));
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(r1a, wc));
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(r1b, wd));
            v = _mm256_srli_epi16::<6>(_mm256_add_epi16(v, round));
            put(&mut out[r * os..r * os + w], v);
            r0a = r1a;
            r0b = r1b;
        }
    }

    /// Stores (or averages when `AVG`) the first `w` (at most 16) `u8` lanes of `v8` into `dst`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_u8<const AVG: bool>(dst: *mut u8, w: usize, mut v8: __m128i) {
        match w {
            16 => {
                if AVG {
                    v8 = _mm_avg_epu8(_mm_loadu_si128(dst.cast()), v8);
                }
                _mm_storeu_si128(dst.cast(), v8);
            }
            8 => {
                if AVG {
                    v8 = _mm_avg_epu8(_mm_loadl_epi64(dst.cast()), v8);
                }
                _mm_storel_epi64(dst.cast(), v8);
            }
            4 => {
                if AVG {
                    v8 = _mm_avg_epu8(_mm_cvtsi32_si128(dst.cast::<i32>().read_unaligned()), v8);
                }
                dst.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v8));
            }
            2 => {
                if AVG {
                    let cur = _mm_cvtsi32_si128(dst.cast::<u16>().read_unaligned() as i32);
                    v8 = _mm_avg_epu8(cur, v8);
                }
                dst.cast::<u16>().write_unaligned(_mm_cvtsi128_si32(v8) as u16);
            }
            n => {
                let mut buf = [0u8; 16];
                _mm_storeu_si128(buf.as_mut_ptr().cast(), v8);
                if AVG {
                    for i in 0..n {
                        let d = dst.add(i);
                        *d = ((*d as u16 + buf[i] as u16 + 1) >> 1) as u8;
                    }
                } else {
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, n);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn round5_u8(v: __m256i) -> __m128i {
        let s = _mm256_srai_epi16::<5>(_mm256_add_epi16(v, _mm256_set1_epi16(16)));
        _mm_packus_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn round5_128_u8(v: __m128i) -> __m128i {
        let s = _mm_srai_epi16::<5>(_mm_add_epi16(v, _mm_set1_epi16(16)));
        _mm_packus_epi16(s, s)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn centre8_u8(b0: __m128i, b1: __m128i, b2: __m128i, b3: __m128i, b4: __m128i, b5: __m128i) -> __m128i {
        let s = tap6_32(
            _mm256_cvtepi16_epi32(b0),
            _mm256_cvtepi16_epi32(b1),
            _mm256_cvtepi16_epi32(b2),
            _mm256_cvtepi16_epi32(b3),
            _mm256_cvtepi16_epi32(b4),
            _mm256_cvtepi16_epi32(b5),
        );
        let q = _mm256_srai_epi32::<10>(_mm256_add_epi32(s, _mm256_set1_epi32(512)));
        let p = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q, q)));
        _mm_packus_epi16(p, p)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn centre16_u8(b0: __m256i, b1: __m256i, b2: __m256i, b3: __m256i, b4: __m256i, b5: __m256i) -> __m128i {
        let lo = |x: __m256i| _mm256_cvtepi16_epi32(_mm256_castsi256_si128(x));
        let hi = |x: __m256i| _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(x));
        let r = _mm256_set1_epi32(512);
        let l = _mm256_srai_epi32::<10>(_mm256_add_epi32(tap6_32(lo(b0), lo(b1), lo(b2), lo(b3), lo(b4), lo(b5)), r));
        let h = _mm256_srai_epi32::<10>(_mm256_add_epi32(tap6_32(hi(b0), hi(b1), hi(b2), hi(b3), hi(b4), hi(b5)), r));
        let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(l, h));
        _mm_packus_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p))
    }

    /// Native `u8` 8-wide 6-tap luma MC (`w <= 8`), with optional fused `_mm_avg_epu8` onto `out`.
    ///
    /// SAFETY: AVX2 must be available; `src` must hold 13 bytes from `base + (h + 4) * stride`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma8_w8_u8<const AVG: bool>(src: &[u8], stride: usize, base: usize, fx: usize, fy: usize, w: usize, h: usize, out: &mut [u8], os: usize) {
        let sp = src.as_ptr().add(base);
        let op = out.as_mut_ptr();
        let ld8 = |r: usize, c: usize| -> __m128i { _mm_loadl_epi64(sp.add(r * stride + c).cast()) };
        let ld = |r: usize, c: usize| -> __m128i { _mm_cvtepu8_epi16(ld8(r, c)) };
        let htap = |r: usize| -> __m128i { tap6_128(ld(r, 0), ld(r, 1), ld(r, 2), ld(r, 3), ld(r, 4), ld(r, 5)) };

        if fy == 0 {
            for r in 0..h {
                let bh = round5_128_u8(htap(r + 2));
                let v = match fx {
                    1 => _mm_avg_epu8(ld8(r + 2, 2), bh),
                    2 => bh,
                    _ => _mm_avg_epu8(ld8(r + 2, 3), bh),
                };
                store_u8::<AVG>(op.add(r * os), w, v);
            }
            return;
        }
        if fx == 0 {
            let (mut r0, mut r1, mut r2, mut r3, mut r4) = (ld(0, 2), ld(1, 2), ld(2, 2), ld(3, 2), ld(4, 2));
            for r in 0..h {
                let r5 = ld(r + 5, 2);
                let hv = round5_128_u8(tap6_128(r0, r1, r2, r3, r4, r5));
                let v = match fy {
                    1 => _mm_avg_epu8(_mm_packus_epi16(r2, r2), hv),
                    2 => hv,
                    _ => _mm_avg_epu8(_mm_packus_epi16(r3, r3), hv),
                };
                store_u8::<AVG>(op.add(r * os), w, v);
                r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5;
            }
            return;
        }
        if fx != 2 && fy != 2 {
            let co = usize::from(fx == 3);
            let ro = usize::from(fy == 3);
            let col = 2 + co;
            let (mut r0, mut r1, mut r2, mut r3, mut r4) = (ld(0, col), ld(1, col), ld(2, col), ld(3, col), ld(4, col));
            for r in 0..h {
                let r5 = ld(r + 5, col);
                let hv = round5_128_u8(tap6_128(r0, r1, r2, r3, r4, r5));
                let bh = round5_128_u8(htap(r + 2 + ro));
                store_u8::<AVG>(op.add(r * os), w, _mm_avg_epu8(bh, hv));
                r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5;
            }
            return;
        }
        let (mut b0, mut b1, mut b2, mut b3, mut b4) = (htap(0), htap(1), htap(2), htap(3), htap(4));
        if fx == 2 {
            for r in 0..h {
                let b5 = htap(r + 5);
                let jj = centre8_u8(b0, b1, b2, b3, b4, b5);
                let v = match fy {
                    1 => _mm_avg_epu8(round5_128_u8(b2), jj),
                    2 => jj,
                    _ => _mm_avg_epu8(round5_128_u8(b3), jj),
                };
                store_u8::<AVG>(op.add(r * os), w, v);
                b0 = b1; b1 = b2; b2 = b3; b3 = b4; b4 = b5;
            }
        } else {
            let col = 2 + usize::from(fx == 3);
            let (mut v0, mut v1, mut v2, mut v3, mut v4) = (ld(0, col), ld(1, col), ld(2, col), ld(3, col), ld(4, col));
            for r in 0..h {
                let b5 = htap(r + 5);
                let v5 = ld(r + 5, col);
                let jj = centre8_u8(b0, b1, b2, b3, b4, b5);
                let hv = round5_128_u8(tap6_128(v0, v1, v2, v3, v4, v5));
                store_u8::<AVG>(op.add(r * os), w, _mm_avg_epu8(hv, jj));
                b0 = b1; b1 = b2; b2 = b3; b3 = b4; b4 = b5;
                v0 = v1; v1 = v2; v2 = v3; v3 = v4; v4 = v5;
            }
        }
    }

    /// Native `u8` 16-wide 6-tap luma MC (`w <= 16`), with optional fused `_mm_avg_epu8` onto `out`.
    ///
    /// SAFETY: AVX2 must be available; `src` must hold 21 bytes from `base + (h + 4) * stride`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma8_u8<const AVG: bool>(src: &[u8], stride: usize, base: usize, fx: usize, fy: usize, w: usize, h: usize, out: &mut [u8], os: usize) {
        let sp = src.as_ptr().add(base);
        let op = out.as_mut_ptr();
        let ld16 = |r: usize, c: usize| -> __m128i { _mm_loadu_si128(sp.add(r * stride + c).cast()) };
        let ld = |r: usize, c: usize| -> __m256i { _mm256_cvtepu8_epi16(ld16(r, c)) };
        let htap = |r: usize| -> __m256i { tap6(ld(r, 0), ld(r, 1), ld(r, 2), ld(r, 3), ld(r, 4), ld(r, 5)) };

        if fy == 0 {
            for r in 0..h {
                let bh = round5_u8(htap(r + 2));
                let v = match fx {
                    1 => _mm_avg_epu8(ld16(r + 2, 2), bh),
                    2 => bh,
                    _ => _mm_avg_epu8(ld16(r + 2, 3), bh),
                };
                store_u8::<AVG>(op.add(r * os), w, v);
            }
            return;
        }
        if fx == 0 {
            let (mut r0, mut r1, mut r2, mut r3, mut r4) = (ld(0, 2), ld(1, 2), ld(2, 2), ld(3, 2), ld(4, 2));
            for r in 0..h {
                let r5 = ld(r + 5, 2);
                let hv = round5_u8(tap6(r0, r1, r2, r3, r4, r5));
                let v = match fy {
                    1 => _mm_avg_epu8(_mm_packus_epi16(_mm256_castsi256_si128(r2), _mm256_extracti128_si256::<1>(r2)), hv),
                    2 => hv,
                    _ => _mm_avg_epu8(_mm_packus_epi16(_mm256_castsi256_si128(r3), _mm256_extracti128_si256::<1>(r3)), hv),
                };
                store_u8::<AVG>(op.add(r * os), w, v);
                r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5;
            }
            return;
        }
        if fx != 2 && fy != 2 {
            let co = usize::from(fx == 3);
            let ro = usize::from(fy == 3);
            let col = 2 + co;
            let (mut r0, mut r1, mut r2, mut r3, mut r4) = (ld(0, col), ld(1, col), ld(2, col), ld(3, col), ld(4, col));
            for r in 0..h {
                let r5 = ld(r + 5, col);
                let hv = round5_u8(tap6(r0, r1, r2, r3, r4, r5));
                let bh = round5_u8(htap(r + 2 + ro));
                store_u8::<AVG>(op.add(r * os), w, _mm_avg_epu8(bh, hv));
                r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5;
            }
            return;
        }
        let (mut b0, mut b1, mut b2, mut b3, mut b4) = (htap(0), htap(1), htap(2), htap(3), htap(4));
        if fx == 2 {
            for r in 0..h {
                let b5 = htap(r + 5);
                let jj = centre16_u8(b0, b1, b2, b3, b4, b5);
                let v = match fy {
                    1 => _mm_avg_epu8(round5_u8(b2), jj),
                    2 => jj,
                    _ => _mm_avg_epu8(round5_u8(b3), jj),
                };
                store_u8::<AVG>(op.add(r * os), w, v);
                b0 = b1; b1 = b2; b2 = b3; b3 = b4; b4 = b5;
            }
        } else {
            let col = 2 + usize::from(fx == 3);
            let (mut v0, mut v1, mut v2, mut v3, mut v4) = (ld(0, col), ld(1, col), ld(2, col), ld(3, col), ld(4, col));
            for r in 0..h {
                let b5 = htap(r + 5);
                let v5 = ld(r + 5, col);
                let jj = centre16_u8(b0, b1, b2, b3, b4, b5);
                let hv = round5_u8(tap6(v0, v1, v2, v3, v4, v5));
                store_u8::<AVG>(op.add(r * os), w, _mm_avg_epu8(hv, jj));
                b0 = b1; b1 = b2; b2 = b3; b3 = b4; b4 = b5;
                v0 = v1; v1 = v2; v2 = v3; v3 = v4; v4 = v5;
            }
        }
    }

    /// Native `u8` eighth-sample bilinear chroma MC (`w <= 8`) via `vpmaddubsw`, with optional fused `AVG`.
    ///
    /// SAFETY: AVX2 must be available; `src` must hold 9 bytes from `base + h * stride`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bilinear_w8_u8<const AVG: bool>(out: &mut [u8], os: usize, w: usize, h: usize, fx: i32, fy: i32, src: &[u8], stride: usize, base: usize) {
        let sp = src.as_ptr().add(base);
        let op = out.as_mut_ptr();
        let ld8 = |r: usize, c: usize| -> __m128i { _mm_loadl_epi64(sp.add(r * stride + c).cast()) };
        if fy == 0 {
            let kw = _mm_set1_epi16(((8 - fx) as u8 as u16 | ((fx as u8 as u16) << 8)) as i16);
            let rnd = _mm_set1_epi16(4);
            for r in 0..h {
                let pair = _mm_unpacklo_epi8(ld8(r, 0), ld8(r, 1));
                let v = _mm_srli_epi16::<3>(_mm_add_epi16(_mm_maddubs_epi16(pair, kw), rnd));
                store_u8::<AVG>(op.add(r * os), w, _mm_packus_epi16(v, v));
            }
            return;
        }
        if fx == 0 {
            let kw = _mm_set1_epi16(((8 - fy) as u8 as u16 | ((fy as u8 as u16) << 8)) as i16);
            let rnd = _mm_set1_epi16(4);
            let mut r0 = ld8(0, 0);
            for r in 0..h {
                let r1 = ld8(r + 1, 0);
                let pair = _mm_unpacklo_epi8(r0, r1);
                let v = _mm_srli_epi16::<3>(_mm_add_epi16(_mm_maddubs_epi16(pair, kw), rnd));
                store_u8::<AVG>(op.add(r * os), w, _mm_packus_epi16(v, v));
                r0 = r1;
            }
            return;
        }
        let kwh = _mm_set1_epi16(((8 - fx) as u8 as u16 | ((fx as u8 as u16) << 8)) as i16);
        let wy0 = _mm_set1_epi16((8 - fy) as i16);
        let wy1 = _mm_set1_epi16(fy as i16);
        let rnd = _mm_set1_epi16(32);
        let mut h0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(ld8(0, 0), ld8(0, 1)), kwh);
        for r in 0..h {
            let h1 = _mm_maddubs_epi16(_mm_unpacklo_epi8(ld8(r + 1, 0), ld8(r + 1, 1)), kwh);
            let v = _mm_srli_epi16::<6>(_mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(h0, wy0), _mm_mullo_epi16(h1, wy1)), rnd));
            store_u8::<AVG>(op.add(r * os), w, _mm_packus_epi16(v, v));
            h0 = h1;
        }
    }

    /// Native `u8` eighth-sample bilinear chroma MC (`w <= 16`), with optional fused `AVG`.
    ///
    /// SAFETY: AVX2 must be available; `src` must hold 17 bytes from `base + h * stride`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bilinear_u8<const AVG: bool>(out: &mut [u8], os: usize, w: usize, h: usize, fx: i32, fy: i32, src: &[u8], stride: usize, base: usize) {
        let sp = src.as_ptr().add(base);
        let op = out.as_mut_ptr();
        let ld = |r: usize, c: usize| -> __m256i { _mm256_cvtepu8_epi16(_mm_loadu_si128(sp.add(r * stride + c).cast())) };
        let k = |v: i32| _mm256_set1_epi16(v as i16);
        let (wa, wb, wc, wd) = (k((8 - fx) * (8 - fy)), k(fx * (8 - fy)), k((8 - fx) * fy), k(fx * fy));
        let round = k(32);
        let mut r0a = ld(0, 0);
        let mut r0b = ld(0, 1);
        for r in 0..h {
            let r1a = ld(r + 1, 0);
            let r1b = ld(r + 1, 1);
            let mut v = _mm256_mullo_epi16(r0a, wa);
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(r0b, wb));
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(r1a, wc));
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(r1b, wd));
            v = _mm256_srli_epi16::<6>(_mm256_add_epi16(v, round));
            let v8 = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            store_u8::<AVG>(op.add(r * os), w, v8);
            r0a = r1a;
            r0b = r1b;
        }
    }
}

/// `dst.copy_from_slice(src)` for a row of a block: the usual widths are copied inline, where a
/// copy of a variable length would be a call to `memcpy`.
#[inline(always)]
pub(super) fn copy_row(dst: &mut [u16], src: &[u16]) {
    #[inline(always)]
    fn fixed<const N: usize>(dst: &mut [u16], src: &[u16]) {
        let d: &mut [u16; N] = dst.try_into().expect("rows of equal length");
        *d = *<&[u16; N]>::try_from(src).expect("rows of equal length");
    }
    match dst.len() {
        16 => fixed::<16>(dst, src),
        8 => fixed::<8>(dst, src),
        4 => fixed::<4>(dst, src),
        2 => fixed::<2>(dst, src),
        _ => dst.copy_from_slice(src),
    }
}

/// Horizontal 6-tap sums, unrounded, of the outputs of one window row.
#[inline(always)]
fn hsum(row: &[u16], out: &mut [i32]) {
    let w = out.len();
    let (s0, s1, s2, s3, s4, s5) = (&row[..w], &row[1..w + 1], &row[2..w + 2], &row[3..w + 3], &row[4..w + 4], &row[5..w + 5]);
    for c in 0..w {
        out[c] = s0[c] as i32 - 5 * s1[c] as i32 + 20 * (s2[c] as i32 + s3[c] as i32) - 5 * s4[c] as i32 + s5[c] as i32;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn luma_mc_impl<const AVX2: bool>(refp: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], os: usize, maxv: i32) {
    let (fx, fy) = ((mx & 3) as usize, (my & 3) as usize);
    let (x0, y0) = (x + (mx >> 2), y + (my >> 2));
    if fx == 0 && fy == 0 {
        if x0 >= 0 && y0 >= 0 && x0 as usize + w <= pw && y0 as usize + h <= ph {
            for r in 0..h {
                let o = (y0 as usize + r) * stride + x0 as usize;
                copy_row(&mut out[r * os..r * os + w], &refp[o..o + w]);
            }
        } else {
            for r in 0..h {
                let yy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize;
                for c in 0..w {
                    let xx = (x0 + c as i32).clamp(0, pw as i32 - 1) as usize;
                    out[r * os + c] = refp[yy * stride + xx];
                }
            }
        }
        return;
    }
    // window of (w + 5) x (h + 5) samples starting 2 left of and 2 above the block; inside the
    // picture it is read in place from the reference (stride `st`, offset `base`)
    let (ww, wh) = (w + 5, h + 5);
    let inside = x0 >= 2 && y0 >= 2 && (x0 as usize + w + 3) <= pw && (y0 as usize + h + 3) <= ph;
    let mut win = [0u16; 21 * 21];
    let (src, st, base) = if inside {
        (refp, stride, (y0 as usize - 2) * stride + x0 as usize - 2)
    } else {
        for r in 0..wh {
            let yy = (y0 - 2 + r as i32).clamp(0, ph as i32 - 1) as usize;
            for c in 0..ww {
                let xx = (x0 - 2 + c as i32).clamp(0, pw as i32 - 1) as usize;
                win[r * ww + c] = refp[yy * stride + xx];
            }
        }
        (&win[..], ww, 0)
    };
    #[cfg(target_arch = "aarch64")]
    if matches!(w, 4 | 8 | 16) && maxv <= 1023 {
        super::neon::luma::<u16, false>(src, st, base, fx, fy, w, h, out, os, maxv);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if AVX2 && w <= 16 && h <= 16 {
        if maxv == 255 {
            if w <= 8 && base + (wh - 1) * st + 13 <= src.len() {
                // SAFETY: AVX2 is guaranteed by caller; the window's last row has 13 samples.
                unsafe { avx2::luma8_w8(src, st, base, fx, fy, w, h, out, os) };
                return;
            }
            if base + (wh - 1) * st + 21 <= src.len() {
                // SAFETY: AVX2 is guaranteed by caller; the window's last row has 21 samples.
                unsafe { avx2::luma8(src, st, base, fx, fy, w, h, out, os) };
                return;
            }
        }
        let need_cols = if w > 8 { 21 } else { 13 };
        if base + (wh - 1) * st + need_cols <= src.len() {
            // SAFETY: AVX2 is guaranteed by caller; the window has `need_cols` samples on its last row.
            unsafe { avx2::luma_hi(src, st, base, fx, fy, w, h, out, os, maxv) };
            return;
        }
    }
    let wrow = |r: usize| &src[base + r * st..base + r * st + ww];
    // unrounded horizontal sums b1 per window row; only the rows the case reads
    let jj_case = (fx == 2 && fy != 0) || (fy == 2 && fx != 0);
    let mut b1 = [[0i32; 16]; 21];
    if fx != 0 {
        let (rb, re) = if jj_case { (0, wh) } else { (2, h + 3) };
        for rr in rb..re {
            hsum(wrow(rr), &mut b1[rr][..w]);
        }
    }
    let (a, b) = match (fx, fy) {
        (1, 0) => (Src::G(0, 0), Some(Src::Bh(0))),
        (2, 0) => (Src::Bh(0), None),
        (3, 0) => (Src::G(0, 1), Some(Src::Bh(0))),
        (0, 1) => (Src::G(0, 0), Some(Src::Hv(0))),
        (0, 2) => (Src::Hv(0), None),
        (0, 3) => (Src::G(1, 0), Some(Src::Hv(0))),
        (1, 1) => (Src::Bh(0), Some(Src::Hv(0))),
        (3, 1) => (Src::Bh(0), Some(Src::Hv(1))),
        (1, 3) => (Src::Bh(1), Some(Src::Hv(0))),
        (3, 3) => (Src::Bh(1), Some(Src::Hv(1))),
        (2, 1) => (Src::Bh(0), Some(Src::Jj)),
        (2, 3) => (Src::Bh(1), Some(Src::Jj)),
        (1, 2) => (Src::Hv(0), Some(Src::Jj)),
        (3, 2) => (Src::Hv(1), Some(Src::Jj)),
        _ => (Src::Jj, None),
    };
    // block row `r`, as the samples of `s`
    let fetch = |s: Src, r: usize, buf: &mut [u16]| match s {
        Src::G(ro, co) => buf.copy_from_slice(&wrow(r + 2 + ro)[2 + co..2 + co + w]),
        Src::Bh(ro) => {
            let b = &b1[r + 2 + ro][..w];
            for c in 0..w {
                buf[c] = ((b[c] + 16) >> 5).clamp(0, maxv) as u16;
            }
        }
        Src::Hv(co) => {
            let o = 2 + co;
            let (s0, s1, s2, s3, s4, s5) = (&wrow(r)[o..o + w], &wrow(r + 1)[o..o + w], &wrow(r + 2)[o..o + w], &wrow(r + 3)[o..o + w], &wrow(r + 4)[o..o + w], &wrow(r + 5)[o..o + w]);
            for c in 0..w {
                let v = s0[c] as i32 - 5 * s1[c] as i32 + 20 * (s2[c] as i32 + s3[c] as i32) - 5 * s4[c] as i32 + s5[c] as i32;
                buf[c] = ((v + 16) >> 5).clamp(0, maxv) as u16;
            }
        }
        Src::Jj => {
            let (s0, s1, s2, s3, s4, s5) = (&b1[r][..w], &b1[r + 1][..w], &b1[r + 2][..w], &b1[r + 3][..w], &b1[r + 4][..w], &b1[r + 5][..w]);
            for c in 0..w {
                let v = s0[c] - 5 * s1[c] + 20 * (s2[c] + s3[c]) - 5 * s4[c] + s5[c];
                buf[c] = ((v + 512) >> 10).clamp(0, maxv) as u16;
            }
        }
    };
    let mut ba = [0u16; 16];
    let mut bb = [0u16; 16];
    for r in 0..h {
        let o = &mut out[r * os..r * os + w];
        fetch(a, r, &mut ba[..w]);
        match b {
            None => o.copy_from_slice(&ba[..w]),
            Some(b) => {
                fetch(b, r, &mut bb[..w]);
                for c in 0..w {
                    o[c] = (ba[c] + bb[c] + 1) >> 1;
                }
            }
        }
    }
}

/// Predicts a `w` x `h` chroma block; the vector is in eighth-sample units.
#[allow(clippy::too_many_arguments)]
pub fn chroma_mc(refp: &[u16], pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16]) {
    chroma_mc_st(refp, pw, pw, ph, x, y, mx, my, w, h, out, w)
}

/// `chroma_mc` from a reference whose rows are `stride` samples apart.
#[allow(clippy::too_many_arguments)]
pub fn chroma_mc_st(refp: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], os: usize) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    chroma_mc_st_with(refp, stride, pw, ph, x, y, mx, my, w, h, out, os, has_avx2);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn chroma_mc_st_with(
    refp: &[u16],
    stride: usize,
    pw: usize,
    ph: usize,
    x: i32,
    y: i32,
    mx: i32,
    my: i32,
    w: usize,
    h: usize,
    out: &mut [u16],
    os: usize,
    has_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: the CPU supports AVX2, checked by caller; the function is otherwise safe code
        unsafe { chroma_mc_avx2(refp, stride, pw, ph, x, y, mx, my, w, h, out, os) };
        return;
    }
    let _ = has_avx2;
    chroma_mc_impl::<false>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os)
}

/// `chroma_mc_impl` compiled for AVX2, so that its loops are vectorised with it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn chroma_mc_avx2(refp: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], os: usize) {
    chroma_mc_impl::<true>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os)
}

/// Eighth-sample bilinear interpolation of a `w` x `h` block from the window of (w + 1) x (h + 1)
/// samples at `base` of `src`, whose rows are `st` apart.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn bilinear(out: &mut [u16], os: usize, w: usize, h: usize, fx: i32, fy: i32, src: &[u16], st: usize, base: usize) {
    let (wa, wb, wc, wd) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
    for r in 0..h {
        let (s0, s1) = (&src[base + r * st..base + r * st + w + 1], &src[base + (r + 1) * st..base + (r + 1) * st + w + 1]);
        let o = &mut out[r * os..r * os + w];
        for c in 0..w {
            o[c] = ((wa * s0[c] as i32 + wb * s0[c + 1] as i32 + wc * s1[c] as i32 + wd * s1[c + 1] as i32 + 32) >> 6) as u16;
        }
    }
}

/// `bilinear`, 8 or 16 samples at a time where AVX2 allows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn bilinear_fast<const AVX2: bool>(out: &mut [u16], os: usize, w: usize, h: usize, fx: i32, fy: i32, src: &[u16], st: usize, base: usize) {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        if w <= 8 && base + h * st + 9 <= src.len() {
            // SAFETY: AVX2 is guaranteed by caller; the window's last row has 9 samples.
            unsafe { avx2::bilinear_w8(out, os, w, h, fx, fy, src, st, base) };
            return;
        }
        if w <= 16 && base + h * st + 17 <= src.len() {
            // SAFETY: AVX2 is guaranteed by caller; the window's last row has 17 samples.
            unsafe { avx2::bilinear(out, os, w, h, fx, fy, src, st, base) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(w, 2 | 4 | 8 | 16) {
        super::neon::chroma::<u16, false>(src, st, base, (fx, fy), w, h, out, os);
        return;
    }
    bilinear(out, os, w, h, fx, fy, src, st, base)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn chroma_mc_impl<const AVX2: bool>(refp: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], os: usize) {
    let (fx, fy) = (mx & 7, my & 7);
    let (x0, y0) = (x + (mx >> 3), y + (my >> 3));
    if fx == 0 && fy == 0 {
        if x0 >= 0 && y0 >= 0 && (x0 as usize + w) <= pw && (y0 as usize + h) <= ph {
            let base = y0 as usize * stride + x0 as usize;
            for r in 0..h {
                copy_row(&mut out[r * os..r * os + w], &refp[base + r * stride..base + r * stride + w]);
            }
        } else {
            for r in 0..h {
                let yy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize * stride;
                let o = &mut out[r * os..r * os + w];
                for (c, dst) in o.iter_mut().enumerate() {
                    let xx = (x0 + c as i32).clamp(0, pw as i32 - 1) as usize;
                    *dst = refp[yy + xx];
                }
            }
        }
        return;
    }
    // one sample past the block on each axis is read when the vector is fractional
    if x0 >= 0 && y0 >= 0 && (x0 as usize + w) < pw && (y0 as usize + h) < ph {
        bilinear_fast::<AVX2>(out, os, w, h, fx, fy, refp, stride, y0 as usize * stride + x0 as usize);
    } else {
        let mut win = [0u16; 17 * 17];
        for r in 0..=h {
            let yy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize;
            for c in 0..=w {
                let xx = (x0 + c as i32).clamp(0, pw as i32 - 1) as usize;
                win[r * 17 + c] = refp[yy * stride + xx];
            }
        }
        bilinear_fast::<AVX2>(out, os, w, h, fx, fy, &win, 17, 0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weight_bi_avx2(a: &mut [u16], b: &[u16], log_wd: u32, w0: i32, w1: i32, o: i32, maxv: i32) {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_mut_ptr();
    let bp = b.as_ptr();
    let vrnd = _mm256_set1_epi32(1 << log_wd);
    let voff = _mm256_set1_epi32(o);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(maxv);
    let sh = _mm_cvtsi32_si128((log_wd + 1) as i32);
    let mut i = 0usize;
    if (-32768..=32767).contains(&w0) && (-32768..=32767).contains(&w1) && maxv <= 32767 {
        let kw = _mm256_set1_epi32(((w0 as i16 as u16 as u32) | ((w1 as i16 as u16 as u32) << 16)) as i32);
        // 16-wide vpmaddwd + zero-vpermq unpack/packus.
        while i + 16 <= n {
            unsafe {
                let va = _mm256_loadu_si256(ap.add(i).cast());
                let vb = _mm256_loadu_si256(bp.add(i).cast());
                let s_lo = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(va, vb), kw), vrnd);
                let s_hi = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(va, vb), kw), vrnd);
                let v_lo = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(_mm256_sra_epi32(s_lo, sh), voff), zero), vmax);
                let v_hi = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(_mm256_sra_epi32(s_hi, sh), voff), zero), vmax);
                _mm256_storeu_si256(ap.add(i).cast(), _mm256_packus_epi32(v_lo, v_hi));
            }
            i += 16;
        }
    }
    let vw0 = _mm256_set1_epi32(w0);
    let vw1 = _mm256_set1_epi32(w1);
    while i + 8 <= n {
        unsafe {
            let va = _mm256_cvtepu16_epi32(_mm_loadu_si128(ap.add(i).cast()));
            let vb = _mm256_cvtepu16_epi32(_mm_loadu_si128(bp.add(i).cast()));
            let sum = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(va, vw0), _mm256_mullo_epi32(vb, vw1)), vrnd);
            let val = _mm256_add_epi32(_mm256_sra_epi32(sum, sh), voff);
            let cl = _mm256_min_epi32(_mm256_max_epi32(val, zero), vmax);
            let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(cl, cl));
            _mm_storeu_si128(ap.add(i).cast(), _mm256_castsi256_si128(pk));
        }
        i += 8;
    }
    while i < n {
        a[i] = clip1(((a[i] as i32 * w0 + b[i] as i32 * w1 + (1 << log_wd)) >> (log_wd + 1)) + o, maxv);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weight_uni_avx2(p: &mut [u16], log_wd: u32, w: i32, o: i32, maxv: i32) {
    use std::arch::x86_64::*;
    let n = p.len();
    let ptr = p.as_mut_ptr();
    let vw = _mm256_set1_epi32(w);
    let vo = _mm256_set1_epi32(o);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(maxv);
    let vrnd = _mm256_set1_epi32(if log_wd >= 1 { 1 << (log_wd - 1) } else { 0 });
    let sh = _mm_cvtsi32_si128(log_wd as i32);
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let va = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.add(i).cast()));
            let mul = _mm256_mullo_epi32(va, vw);
            let shifted = if log_wd >= 1 { _mm256_sra_epi32(_mm256_add_epi32(mul, vrnd), sh) } else { mul };
            let cl = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(shifted, vo), zero), vmax);
            let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(cl, cl));
            _mm_storeu_si128(ptr.add(i).cast(), _mm256_castsi256_si128(pk));
        }
        i += 8;
    }
    while i < n {
        let s = p[i] as i32;
        p[i] = clip1(if log_wd >= 1 { ((s * w + (1 << (log_wd - 1))) >> log_wd) + o } else { s * w + o }, maxv);
        i += 1;
    }
}

/// Explicit weighting of one prediction.
#[inline]
pub fn weight_uni_with(p: &mut [u16], log_wd: u32, w: i32, o: i32, maxv: i32, has_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if p.len() >= 8 && has_avx2 {
        // SAFETY: AVX2 checked by caller.
        unsafe { weight_uni_avx2(p, log_wd, w, o, maxv) };
        return;
    }
    let _ = has_avx2;
    for v in p.iter_mut() {
        let s = *v as i32;
        *v = clip1(if log_wd >= 1 { ((s * w + (1 << (log_wd - 1))) >> log_wd) + o } else { s * w + o }, maxv);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn average_to_avx2(dst: &mut [u16], ds: usize, a: &[u16], b: &[u16], bw: usize, bh: usize) {
    use std::arch::x86_64::*;
    assert!(dst.len() >= (bh - 1) * ds + bw);
    assert!(a.len() >= bh * bw && b.len() >= bh * bw);
    let dp = dst.as_mut_ptr();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    match bw {
        16 => {
            for r in 0..bh {
                _mm256_storeu_si256(
                    dp.add(r * ds).cast(),
                    _mm256_avg_epu16(_mm256_loadu_si256(ap.add(r * 16).cast()), _mm256_loadu_si256(bp.add(r * 16).cast())),
                );
            }
        }
        8 => {
            for r in 0..bh {
                _mm_storeu_si128(
                    dp.add(r * ds).cast(),
                    _mm_avg_epu16(_mm_loadu_si128(ap.add(r * 8).cast()), _mm_loadu_si128(bp.add(r * 8).cast())),
                );
            }
        }
        4 => {
            for r in 0..bh {
                _mm_storel_epi64(
                    dp.add(r * ds).cast(),
                    _mm_avg_epu16(_mm_loadl_epi64(ap.add(r * 4).cast()), _mm_loadl_epi64(bp.add(r * 4).cast())),
                );
            }
        }
        _ => {
            for r in 0..bh {
                let d = &mut dst[r * ds..r * ds + bw];
                let ar = &a[r * bw..r * bw + bw];
                let br = &b[r * bw..r * bw + bw];
                for ((o, &x), &y) in d.iter_mut().zip(ar).zip(br) {
                    *o = (x + y + 1) >> 1;
                }
            }
        }
    }
}

/// Default bi-prediction written directly to a strided destination block (`dst[r*ds..r*ds+bw]`).
#[inline]
pub fn average_to_with(dst: &mut [u16], ds: usize, a: &[u16], b: &[u16], bw: usize, bh: usize, has_avx2: bool) {
    if bh == 0 || bw == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if (bw == 4 || bw == 8 || bw == 16) && has_avx2 {
        // SAFETY: AVX2 checked by caller; bounds asserted inside.
        unsafe { average_to_avx2(dst, ds, a, b, bw, bh) };
        return;
    }
    let _ = has_avx2;
    for r in 0..bh {
        let d = &mut dst[r * ds..r * ds + bw];
        let ar = &a[r * bw..r * bw + bw];
        let br = &b[r * bw..r * bw + bw];
        for ((o, &x), &y) in d.iter_mut().zip(ar).zip(br) {
            *o = (x + y + 1) >> 1;
        }
    }
}

/// Weighted bi-prediction of two blocks into `a`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn weight_bi_with(a: &mut [u16], b: &[u16], log_wd: u32, w0: i32, w1: i32, o: i32, maxv: i32, has_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= 8 && has_avx2 {
        // SAFETY: AVX2 checked by caller.
        unsafe { weight_bi_avx2(a, b, log_wd, w0, w1, o, maxv) };
        return;
    }
    let _ = has_avx2;
    for (x, &y) in a.iter_mut().zip(b) {
        *x = clip1(((*x as i32 * w0 + y as i32 * w1 + (1 << log_wd)) >> (log_wd + 1)) + o, maxv);
    }
}

/// Inline copy of one `u8` block row.
#[inline(always)]
pub(super) fn copy_row_u8(dst: &mut [u8], src: &[u8]) {
    #[inline(always)]
    fn fixed<const N: usize>(dst: &mut [u8], src: &[u8]) {
        let d: &mut [u8; N] = dst.try_into().expect("rows of equal length");
        *d = *<&[u8; N]>::try_from(src).expect("rows of equal length");
    }
    match dst.len() {
        16 => fixed::<16>(dst, src),
        8 => fixed::<8>(dst, src),
        4 => fixed::<4>(dst, src),
        2 => fixed::<2>(dst, src),
        _ => dst.copy_from_slice(src),
    }
}

/// Inline average of `src` onto `dst` (`(dst + src + 1) >> 1`) for one `u8` block row.
#[inline(always)]
fn avg_row_u8(dst: &mut [u8], src: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let n = dst.len();
        debug_assert_eq!(n, src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        // SAFETY: SSE2 is x86_64 baseline; `dst` and `src` have length `n`.
        unsafe {
            match n {
                16 => _mm_storeu_si128(dp.cast(), _mm_avg_epu8(_mm_loadu_si128(dp.cast()), _mm_loadu_si128(sp.cast()))),
                8 => _mm_storel_epi64(dp.cast(), _mm_avg_epu8(_mm_loadl_epi64(dp.cast()), _mm_loadl_epi64(sp.cast()))),
                4 => {
                    let v = _mm_avg_epu8(_mm_cvtsi32_si128(dp.cast::<i32>().read_unaligned()), _mm_cvtsi32_si128(sp.cast::<i32>().read_unaligned()));
                    dp.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v));
                }
                2 => {
                    *dp = ((*dp as u16 + *sp as u16 + 1) >> 1) as u8;
                    *dp.add(1) = ((*dp.add(1) as u16 + *sp.add(1) as u16 + 1) >> 1) as u8;
                }
                _ => {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = ((*d as u16 + s as u16 + 1) >> 1) as u8;
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    super::neon::average_row(dst, src);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = ((*d as u16 + s as u16 + 1) >> 1) as u8;
    }
}

#[inline(always)]
fn hsum_u8(row: &[u8], out: &mut [i32]) {
    let w = out.len();
    let (s0, s1, s2, s3, s4, s5) = (&row[..w], &row[1..w + 1], &row[2..w + 2], &row[3..w + 3], &row[4..w + 4], &row[5..w + 5]);
    for c in 0..w {
        out[c] = s0[c] as i32 - 5 * s1[c] as i32 + 20 * (s2[c] as i32 + s3[c] as i32) - 5 * s4[c] as i32 + s5[c] as i32;
    }
}

/// Native 8-bit luma MC (`AVG == false` stores directly to `out`, `AVG == true` averages onto `out`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn luma_mc_u8_with<const AVG: bool>(
    refp: &[u8],
    stride: usize,
    pw: usize,
    ph: usize,
    x: i32,
    y: i32,
    mx: i32,
    my: i32,
    w: usize,
    h: usize,
    out: &mut [u8],
    os: usize,
    has_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: AVX2 checked by caller.
        unsafe { luma_mc_u8_avx2::<AVG>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os) };
        return;
    }
    let _ = has_avx2;
    luma_mc_u8_impl::<AVG, false>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn luma_mc_u8_avx2<const AVG: bool>(refp: &[u8], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u8], os: usize) {
    luma_mc_u8_impl::<AVG, true>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn luma_mc_u8_impl<const AVG: bool, const AVX2: bool>(refp: &[u8], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u8], os: usize) {
    let (fx, fy) = ((mx & 3) as usize, (my & 3) as usize);
    let (x0, y0) = (x + (mx >> 2), y + (my >> 2));
    if fx == 0 && fy == 0 {
        if x0 >= 0 && y0 >= 0 && x0 as usize + w <= pw && y0 as usize + h <= ph {
            for r in 0..h {
                let o = (y0 as usize + r) * stride + x0 as usize;
                if AVG {
                    avg_row_u8(&mut out[r * os..r * os + w], &refp[o..o + w]);
                } else {
                    copy_row_u8(&mut out[r * os..r * os + w], &refp[o..o + w]);
                }
            }
        } else {
            for r in 0..h {
                let yy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize;
                for c in 0..w {
                    let xx = (x0 + c as i32).clamp(0, pw as i32 - 1) as usize;
                    let s = refp[yy * stride + xx];
                    let d = &mut out[r * os + c];
                    *d = if AVG { ((*d as u16 + s as u16 + 1) >> 1) as u8 } else { s };
                }
            }
        }
        return;
    }
    let (ww, wh) = (w + 5, h + 5);
    let inside = x0 >= 2 && y0 >= 2 && (x0 as usize + w + 3) <= pw && (y0 as usize + h + 3) <= ph;
    let mut win = [0u8; 21 * 21];
    let (src, st, base) = if inside {
        (refp, stride, (y0 as usize - 2) * stride + x0 as usize - 2)
    } else {
        for r in 0..wh {
            let yy = (y0 - 2 + r as i32).clamp(0, ph as i32 - 1) as usize;
            for c in 0..ww {
                let xx = (x0 - 2 + c as i32).clamp(0, pw as i32 - 1) as usize;
                win[r * ww + c] = refp[yy * stride + xx];
            }
        }
        (&win[..], ww, 0)
    };
    #[cfg(target_arch = "aarch64")]
    if matches!(w, 4 | 8 | 16) {
        super::neon::luma::<u8, AVG>(src, st, base, fx, fy, w, h, out, os, 255);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if AVX2 && w <= 16 && h <= 16 {
        if w <= 8 && base + (wh - 1) * st + 13 <= src.len() {
            // SAFETY: AVX2 guaranteed by caller; last row has 13 readable bytes.
            unsafe { avx2::luma8_w8_u8::<AVG>(src, st, base, fx, fy, w, h, out, os) };
            return;
        }
        if base + (wh - 1) * st + 21 <= src.len() {
            // SAFETY: AVX2 guaranteed by caller; last row has 21 readable bytes.
            unsafe { avx2::luma8_u8::<AVG>(src, st, base, fx, fy, w, h, out, os) };
            return;
        }
    }
    let wrow = |r: usize| &src[base + r * st..base + r * st + ww];
    let jj_case = (fx == 2 && fy != 0) || (fy == 2 && fx != 0);
    let mut b1 = [[0i32; 16]; 21];
    if fx != 0 {
        let (rb, re) = if jj_case { (0, wh) } else { (2, h + 3) };
        for rr in rb..re {
            hsum_u8(wrow(rr), &mut b1[rr][..w]);
        }
    }
    let (a, b) = match (fx, fy) {
        (1, 0) => (Src::G(0, 0), Some(Src::Bh(0))),
        (2, 0) => (Src::Bh(0), None),
        (3, 0) => (Src::G(0, 1), Some(Src::Bh(0))),
        (0, 1) => (Src::G(0, 0), Some(Src::Hv(0))),
        (0, 2) => (Src::Hv(0), None),
        (0, 3) => (Src::G(1, 0), Some(Src::Hv(0))),
        (1, 1) => (Src::Bh(0), Some(Src::Hv(0))),
        (3, 1) => (Src::Bh(0), Some(Src::Hv(1))),
        (1, 3) => (Src::Bh(1), Some(Src::Hv(0))),
        (3, 3) => (Src::Bh(1), Some(Src::Hv(1))),
        (2, 1) => (Src::Bh(0), Some(Src::Jj)),
        (2, 3) => (Src::Bh(1), Some(Src::Jj)),
        (1, 2) => (Src::Hv(0), Some(Src::Jj)),
        (3, 2) => (Src::Hv(1), Some(Src::Jj)),
        _ => (Src::Jj, None),
    };
    let fetch = |s: Src, r: usize, buf: &mut [u8]| match s {
        Src::G(ro, co) => buf.copy_from_slice(&wrow(r + 2 + ro)[2 + co..2 + co + w]),
        Src::Bh(ro) => {
            let b = &b1[r + 2 + ro][..w];
            for c in 0..w {
                buf[c] = ((b[c] + 16) >> 5).clamp(0, 255) as u8;
            }
        }
        Src::Hv(co) => {
            let o = 2 + co;
            let (s0, s1, s2, s3, s4, s5) = (&wrow(r)[o..o + w], &wrow(r + 1)[o..o + w], &wrow(r + 2)[o..o + w], &wrow(r + 3)[o..o + w], &wrow(r + 4)[o..o + w], &wrow(r + 5)[o..o + w]);
            for c in 0..w {
                let v = s0[c] as i32 - 5 * s1[c] as i32 + 20 * (s2[c] as i32 + s3[c] as i32) - 5 * s4[c] as i32 + s5[c] as i32;
                buf[c] = ((v + 16) >> 5).clamp(0, 255) as u8;
            }
        }
        Src::Jj => {
            let (s0, s1, s2, s3, s4, s5) = (&b1[r][..w], &b1[r + 1][..w], &b1[r + 2][..w], &b1[r + 3][..w], &b1[r + 4][..w], &b1[r + 5][..w]);
            for c in 0..w {
                let v = s0[c] - 5 * s1[c] + 20 * (s2[c] + s3[c]) - 5 * s4[c] + s5[c];
                buf[c] = ((v + 512) >> 10).clamp(0, 255) as u8;
            }
        }
    };
    let mut ba = [0u8; 16];
    let mut bb = [0u8; 16];
    for r in 0..h {
        let o = &mut out[r * os..r * os + w];
        fetch(a, r, &mut ba[..w]);
        match b {
            None => {
                if AVG {
                    avg_row_u8(o, &ba[..w]);
                } else {
                    o.copy_from_slice(&ba[..w]);
                }
            }
            Some(b) => {
                fetch(b, r, &mut bb[..w]);
                for c in 0..w {
                    let v = ((ba[c] as u16 + bb[c] as u16 + 1) >> 1) as u8;
                    o[c] = if AVG { ((o[c] as u16 + v as u16 + 1) >> 1) as u8 } else { v };
                }
            }
        }
    }
}

/// Native 8-bit chroma MC (`AVG == false` stores directly to `out`, `AVG == true` averages onto `out`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn chroma_mc_u8_with<const AVG: bool>(
    refp: &[u8],
    stride: usize,
    pw: usize,
    ph: usize,
    x: i32,
    y: i32,
    mx: i32,
    my: i32,
    w: usize,
    h: usize,
    out: &mut [u8],
    os: usize,
    has_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: AVX2 checked by caller.
        unsafe { chroma_mc_u8_avx2::<AVG>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os) };
        return;
    }
    let _ = has_avx2;
    chroma_mc_u8_impl::<AVG, false>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn chroma_mc_u8_avx2<const AVG: bool>(refp: &[u8], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u8], os: usize) {
    chroma_mc_u8_impl::<AVG, true>(refp, stride, pw, ph, x, y, mx, my, w, h, out, os)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn bilinear_u8_fast<const AVG: bool, const AVX2: bool>(out: &mut [u8], os: usize, w: usize, h: usize, fx: i32, fy: i32, src: &[u8], st: usize, base: usize) {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        if w <= 8 && base + h * st + 9 <= src.len() {
            // SAFETY: AVX2 guaranteed by caller; last row has 9 readable bytes.
            unsafe { avx2::bilinear_w8_u8::<AVG>(out, os, w, h, fx, fy, src, st, base) };
            return;
        }
        if w <= 16 && base + h * st + 17 <= src.len() {
            // SAFETY: AVX2 guaranteed by caller; last row has 17 readable bytes.
            unsafe { avx2::bilinear_u8::<AVG>(out, os, w, h, fx, fy, src, st, base) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(w, 2 | 4 | 8 | 16) {
        super::neon::chroma::<u8, AVG>(src, st, base, (fx, fy), w, h, out, os);
        return;
    }
    let (wa, wb, wc, wd) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
    for r in 0..h {
        let (s0, s1) = (&src[base + r * st..base + r * st + w + 1], &src[base + (r + 1) * st..base + (r + 1) * st + w + 1]);
        let o = &mut out[r * os..r * os + w];
        for c in 0..w {
            let v = ((wa * s0[c] as i32 + wb * s0[c + 1] as i32 + wc * s1[c] as i32 + wd * s1[c + 1] as i32 + 32) >> 6) as u8;
            o[c] = if AVG { ((o[c] as u16 + v as u16 + 1) >> 1) as u8 } else { v };
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn chroma_mc_u8_impl<const AVG: bool, const AVX2: bool>(refp: &[u8], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u8], os: usize) {
    let (fx, fy) = (mx & 7, my & 7);
    let (x0, y0) = (x + (mx >> 3), y + (my >> 3));
    if fx == 0 && fy == 0 {
        if x0 >= 0 && y0 >= 0 && (x0 as usize + w) <= pw && (y0 as usize + h) <= ph {
            let base = y0 as usize * stride + x0 as usize;
            for r in 0..h {
                if AVG {
                    avg_row_u8(&mut out[r * os..r * os + w], &refp[base + r * stride..base + r * stride + w]);
                } else {
                    copy_row_u8(&mut out[r * os..r * os + w], &refp[base + r * stride..base + r * stride + w]);
                }
            }
        } else {
            for r in 0..h {
                let yy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize * stride;
                let o = &mut out[r * os..r * os + w];
                for (c, dst) in o.iter_mut().enumerate() {
                    let xx = (x0 + c as i32).clamp(0, pw as i32 - 1) as usize;
                    let s = refp[yy + xx];
                    *dst = if AVG { ((*dst as u16 + s as u16 + 1) >> 1) as u8 } else { s };
                }
            }
        }
        return;
    }
    if x0 >= 0 && y0 >= 0 && (x0 as usize + w) < pw && (y0 as usize + h) < ph {
        bilinear_u8_fast::<AVG, AVX2>(out, os, w, h, fx, fy, refp, stride, y0 as usize * stride + x0 as usize);
    } else {
        let mut win = [0u8; 17 * 17];
        for r in 0..=h {
            let yy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize;
            for c in 0..=w {
                let xx = (x0 + c as i32).clamp(0, pw as i32 - 1) as usize;
                win[r * 17 + c] = refp[yy * stride + xx];
            }
        }
        bilinear_u8_fast::<AVG, AVX2>(out, os, w, h, fx, fy, &win, 17, 0);
    }
}

/// 8-bit reference luma MC widened into a `u16` destination (used for MBAFF frames referencing `planes8`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn luma_mc_u8_to_u16_with(refp: &[u8], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], os: usize, has_avx2: bool) {
    let mut tmp = [0u8; 256];
    luma_mc_u8_with::<false>(refp, stride, pw, ph, x, y, mx, my, w, h, &mut tmp, w, has_avx2);
    for r in 0..h {
        let s = &tmp[r * w..r * w + w];
        let d = &mut out[r * os..r * os + w];
        for (o, &v) in d.iter_mut().zip(s) {
            *o = v as u16;
        }
    }
}

/// 8-bit reference chroma MC widened into a `u16` destination (used for MBAFF frames referencing `planes8`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn chroma_mc_u8_to_u16_with(refp: &[u8], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], os: usize, has_avx2: bool) {
    let mut tmp = [0u8; 256];
    chroma_mc_u8_with::<false>(refp, stride, pw, ph, x, y, mx, my, w, h, &mut tmp, w, has_avx2);
    for r in 0..h {
        let s = &tmp[r * w..r * w + w];
        let d = &mut out[r * os..r * os + w];
        for (o, &v) in d.iter_mut().zip(s) {
            *o = v as u16;
        }
    }
}

/// Explicit weighting of one 8-bit prediction block written directly into a strided `u8` destination.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn weight_uni_u8_to(dst: &mut [u8], ds: usize, src: &[u8], bw: usize, bh: usize, log_wd: u32, w: i32, o: i32) {
    let rnd = if log_wd >= 1 { 1 << (log_wd - 1) } else { 0 };
    for r in 0..bh {
        let d = &mut dst[r * ds..r * ds + bw];
        let s = &src[r * bw..r * bw + bw];
        for (out, &v) in d.iter_mut().zip(s) {
            let x = v as i32;
            let res = if log_wd >= 1 { ((x * w + rnd) >> log_wd) + o } else { x * w + o };
            *out = res.clamp(0, 255) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn weight_bi_u8_to_avx2(dst: &mut [u8], ds: usize, a: &[u8], b: &[u8], bw: usize, bh: usize, log_wd: u32, w0: i32, w1: i32, o: i32) {
    use std::arch::x86_64::*;
    assert!(dst.len() >= (bh - 1) * ds + bw && a.len() >= bh * bw && b.len() >= bh * bw);
    let dp = dst.as_mut_ptr();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let vrnd = _mm256_set1_epi32(1 << log_wd);
    let voff = _mm256_set1_epi32(o);
    let sh = _mm_cvtsi32_si128((log_wd + 1) as i32);
    let kw = _mm256_set1_epi32(((w0 as i16 as u16 as u32) | ((w1 as i16 as u16 as u32) << 16)) as i32);
    match bw {
        16 => {
            for r in 0..bh {
                let va = _mm256_cvtepu8_epi16(_mm_loadu_si128(ap.add(r * 16).cast()));
                let vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(bp.add(r * 16).cast()));
                let s_lo = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(va, vb), kw), vrnd);
                let s_hi = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(va, vb), kw), vrnd);
                let v_lo = _mm256_add_epi32(_mm256_sra_epi32(s_lo, sh), voff);
                let v_hi = _mm256_add_epi32(_mm256_sra_epi32(s_hi, sh), voff);
                let pk16 = _mm256_packs_epi32(v_lo, v_hi);
                let pk8 = _mm_packus_epi16(_mm256_castsi256_si128(pk16), _mm256_extracti128_si256::<1>(pk16));
                _mm_storeu_si128(dp.add(r * ds).cast(), pk8);
            }
        }
        8 => {
            let kw128 = _mm256_castsi256_si128(kw);
            let vrnd128 = _mm256_castsi256_si128(vrnd);
            let voff128 = _mm256_castsi256_si128(voff);
            for r in 0..bh {
                let va = _mm_cvtepu8_epi16(_mm_loadl_epi64(ap.add(r * 8).cast()));
                let vb = _mm_cvtepu8_epi16(_mm_loadl_epi64(bp.add(r * 8).cast()));
                let s_lo = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(va, vb), kw128), vrnd128);
                let s_hi = _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(va, vb), kw128), vrnd128);
                let v_lo = _mm_add_epi32(_mm_sra_epi32(s_lo, sh), voff128);
                let v_hi = _mm_add_epi32(_mm_sra_epi32(s_hi, sh), voff128);
                let pk16 = _mm_packs_epi32(v_lo, v_hi);
                _mm_storel_epi64(dp.add(r * ds).cast(), _mm_packus_epi16(pk16, pk16));
            }
        }
        _ => {
            for r in 0..bh {
                let d = &mut dst[r * ds..r * ds + bw];
                let ar = &a[r * bw..r * bw + bw];
                let br = &b[r * bw..r * bw + bw];
                for ((out, &x), &y) in d.iter_mut().zip(ar).zip(br) {
                    *out = (((x as i32 * w0 + y as i32 * w1 + (1 << log_wd)) >> (log_wd + 1)) + o).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Weighted bi-prediction of two 8-bit blocks written directly into a strided `u8` destination.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn weight_bi_u8_to_with(dst: &mut [u8], ds: usize, a: &[u8], b: &[u8], bw: usize, bh: usize, log_wd: u32, w0: i32, w1: i32, o: i32, has_avx2: bool) {
    if bh == 0 || bw == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2 && (bw == 16 || bw == 8) && (-32768..=32767).contains(&w0) && (-32768..=32767).contains(&w1) {
        // SAFETY: AVX2 checked by caller; bounds asserted inside.
        unsafe { weight_bi_u8_to_avx2(dst, ds, a, b, bw, bh, log_wd, w0, w1, o) };
        return;
    }
    let _ = has_avx2;
    for r in 0..bh {
        let d = &mut dst[r * ds..r * ds + bw];
        let ar = &a[r * bw..r * bw + bw];
        let br = &b[r * bw..r * bw + bw];
        for ((out, &x), &y) in d.iter_mut().zip(ar).zip(br) {
            *out = (((x as i32 * w0 + y as i32 * w1 + (1 << log_wd)) >> (log_wd + 1)) + o).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the straightforward per-sample versions, which the row-wise ones must match
fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

/// Fills the `w` x `h` block `out` with `f(c, r)`.
fn fill(out: &mut [u16], w: usize, h: usize, f: impl Fn(usize, usize) -> i32) {
    for r in 0..h {
        for c in 0..w {
            out[r * w + c] = f(c, r) as u16;
        }
    }
}

/// `luma_mc` from a reference whose rows are `stride` samples apart (a field of a frame: twice
/// the width, from the field's first row).
#[allow(clippy::too_many_arguments)]
pub fn luma_mc_ref(refp: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16], maxv: i32) {
    let (fx, fy) = ((mx & 3) as usize, (my & 3) as usize);
    let (x0, y0) = (x + (mx >> 2), y + (my >> 2));
    if fx == 0 && fy == 0 {
        if x0 >= 0 && y0 >= 0 && x0 as usize + w <= pw && y0 as usize + h <= ph {
            for r in 0..h {
                let o = (y0 as usize + r) * stride + x0 as usize;
                copy_row(&mut out[r * w..r * w + w], &refp[o..o + w]);
            }
        } else {
            for r in 0..h {
                let yy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize;
                for c in 0..w {
                    let xx = (x0 + c as i32).clamp(0, pw as i32 - 1) as usize;
                    out[r * w + c] = refp[yy * stride + xx];
                }
            }
        }
        return;
    }
    // window of (w + 5) x (h + 5) samples starting 2 left of and 2 above the block; inside the
    // picture it is read in place from the reference (stride `st`, offset `base`)
    let (ww, wh) = (w + 5, h + 5);
    let inside = x0 >= 2 && y0 >= 2 && (x0 as usize + w + 3) <= pw && (y0 as usize + h + 3) <= ph;
    let mut win = [0u16; 21 * 21];
    let (src, st, base) = if inside {
        (refp, stride, (y0 as usize - 2) * stride + x0 as usize - 2)
    } else {
        for r in 0..wh {
            let yy = (y0 - 2 + r as i32).clamp(0, ph as i32 - 1) as usize;
            for c in 0..ww {
                let xx = (x0 - 2 + c as i32).clamp(0, pw as i32 - 1) as usize;
                win[r * ww + c] = refp[yy * stride + xx];
            }
        }
        (&win[..], ww, 0)
    };
    // block sample (c, r) is window sample (c + 2, r + 2)
    let g = |c: usize, r: usize| src[base + (r + 2) * st + c + 2] as i32;
    // unrounded horizontal sums b1 at (window column c, window row); only the rows the case reads
    let jj_case = (fx == 2 && fy != 0) || (fy == 2 && fx != 0);
    let mut b1 = [0i32; 21 * 21];
    if fx != 0 {
        let (rb, re) = if jj_case { (0, wh) } else { (2, h + 3) };
        for rr in rb..re {
            for c in 0..w {
                let o = base + rr * st + c;
                let t = &src[o..o + 6];
                b1[rr * ww + c] = tap6(t[0] as i32, t[1] as i32, t[2] as i32, t[3] as i32, t[4] as i32, t[5] as i32);
            }
        }
    }
    let bh = |c: usize, r: usize| clip1((b1[(r + 2) * ww + c] + 16) >> 5, maxv) as i32;
    let hv = |c: usize, r: usize| {
        let o = base + r * st + c + 2;
        let t = |k: usize| src[o + k * st] as i32;
        clip1((tap6(t(0), t(1), t(2), t(3), t(4), t(5)) + 16) >> 5, maxv) as i32
    };
    let jj = |c: usize, r: usize| {
        let o = r * ww + c;
        let t = |k: usize| b1[o + k * ww];
        clip1((tap6(t(0), t(1), t(2), t(3), t(4), t(5)) + 512) >> 10, maxv) as i32
    };
    match (fx, fy) {
        (1, 0) => fill(out, w, h, |c, r| (g(c, r) + bh(c, r) + 1) >> 1),
        (2, 0) => fill(out, w, h, bh),
        (3, 0) => fill(out, w, h, |c, r| (g(c + 1, r) + bh(c, r) + 1) >> 1),
        (0, 1) => fill(out, w, h, |c, r| (g(c, r) + hv(c, r) + 1) >> 1),
        (0, 2) => fill(out, w, h, hv),
        (0, 3) => fill(out, w, h, |c, r| (g(c, r + 1) + hv(c, r) + 1) >> 1),
        (1, 1) => fill(out, w, h, |c, r| (bh(c, r) + hv(c, r) + 1) >> 1),
        (3, 1) => fill(out, w, h, |c, r| (bh(c, r) + hv(c + 1, r) + 1) >> 1),
        (1, 3) => fill(out, w, h, |c, r| (hv(c, r) + bh(c, r + 1) + 1) >> 1),
        (3, 3) => fill(out, w, h, |c, r| (hv(c + 1, r) + bh(c, r + 1) + 1) >> 1),
        (2, 1) => fill(out, w, h, |c, r| (bh(c, r) + jj(c, r) + 1) >> 1),
        (2, 3) => fill(out, w, h, |c, r| (jj(c, r) + bh(c, r + 1) + 1) >> 1),
        (1, 2) => fill(out, w, h, |c, r| (hv(c, r) + jj(c, r) + 1) >> 1),
        (3, 2) => fill(out, w, h, |c, r| (jj(c, r) + hv(c + 1, r) + 1) >> 1),
        _ => fill(out, w, h, jj),
    }
}

/// Eighth-sample bilinear interpolation of a `w` x `h` block; `at` fetches a reference sample.
fn bilinear_ref(out: &mut [u16], w: usize, h: usize, fx: i32, fy: i32, at: impl Fn(i32, i32) -> i32) {
    let (wa, wb, wc, wd) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
    fill(out, w, h, |c, r| {
        let (c, r) = (c as i32, r as i32);
        (wa * at(c, r) + wb * at(c + 1, r) + wc * at(c, r + 1) + wd * at(c + 1, r + 1) + 32) >> 6
    });
}

/// `chroma_mc` from a reference whose rows are `stride` samples apart.
#[allow(clippy::too_many_arguments)]
pub fn chroma_mc_ref(refp: &[u16], stride: usize, pw: usize, ph: usize, x: i32, y: i32, mx: i32, my: i32, w: usize, h: usize, out: &mut [u16]) {
    let (fx, fy) = (mx & 7, my & 7);
    let (x0, y0) = (x + (mx >> 3), y + (my >> 3));
    // one sample past the block on each axis is read when the vector is fractional
    if x0 >= 0 && y0 >= 0 && (x0 as usize + w) < pw && (y0 as usize + h) < ph {
        bilinear_ref(out, w, h, fx, fy, |c, r| refp[(y0 + r) as usize * stride + (x0 + c) as usize] as i32);
    } else {
        let at = |c: i32, r: i32| refp[(r.clamp(0, ph as i32 - 1) as usize) * stride + c.clamp(0, pw as i32 - 1) as usize] as i32;
        bilinear_ref(out, w, h, fx, fy, |c, r| at(x0 + c, y0 + r));
    }
}


    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12345);
            self.0 >> 8
        }
    }

    #[test]
    fn luma_matches_reference() {
        let (pw, ph) = (48usize, 40usize);
        let mut rng = Rng(5);
        for (maxv, extreme) in [(255, false), (255, true), (1023, false), (1023, true)] {
            // random samples, or only the largest and smallest ones, which make the sums largest
            let refp: Vec<u16> = (0..pw * ph).map(|_| if extreme { (rng.next() & 1) as u16 * maxv as u16 } else { (rng.next() % (maxv as u32 + 1)) as u16 }).collect();
            for &(w, h) in &[(4, 4), (8, 8), (16, 16), (8, 4), (4, 8), (16, 8), (8, 16)] {
                for _ in 0..600 {
                    let (x, y) = (rng.next() as i32 % (pw as i32 + 8) - 4, rng.next() as i32 % (ph as i32 + 8) - 4);
                    let (mx, my) = (rng.next() as i32 % 80 - 40, rng.next() as i32 % 80 - 40);
                    let (mut a, mut b) = (vec![0u16; w * h], vec![0u16; w * h]);
                    luma_mc_ref(&refp, pw, pw, ph, x, y, mx, my, w, h, &mut a, maxv);
                    luma_mc_st(&refp, pw, pw, ph, x, y, mx, my, w, h, &mut b, w, maxv);
                    assert_eq!(a, b, "{w}x{h} at ({x},{y}) mv ({mx},{my})");
                    if maxv == 255 {
                        let ref8: Vec<u8> = refp.iter().map(|&v| v as u8).collect();
                        let mut b8 = vec![0u8; w * h];
                        #[cfg(target_arch = "x86_64")]
                        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
                        #[cfg(not(target_arch = "x86_64"))]
                        let has_avx2 = false;
                        luma_mc_u8_with::<false>(&ref8, pw, pw, ph, x, y, mx, my, w, h, &mut b8, w, has_avx2);
                        assert_eq!(b8.iter().map(|&v| v as u16).collect::<Vec<_>>(), a, "u8 put {w}x{h} at ({x},{y}) mv ({mx},{my})");
                        let init: Vec<u8> = (0..w * h).map(|k| ((k * 37 + 13) & 255) as u8).collect();
                        let mut b8_avg = init.clone();
                        luma_mc_u8_with::<true>(&ref8, pw, pw, ph, x, y, mx, my, w, h, &mut b8_avg, w, has_avx2);
                        let exp_avg: Vec<u8> = init.iter().zip(&b8).map(|(&p, &q)| ((p as u16 + q as u16 + 1) >> 1) as u8).collect();
                        assert_eq!(b8_avg, exp_avg, "u8 avg {w}x{h} at ({x},{y}) mv ({mx},{my})");
                    }
                }
            }
        }
    }

    #[test]
    fn chroma_matches_reference() {
        let (pw, ph) = (24usize, 20usize);
        let mut rng = Rng(9);
        let refp: Vec<u16> = (0..pw * ph).map(|i| if i % 3 == 0 { 1023 } else { (rng.next() % 1024) as u16 }).collect();
        let ref8: Vec<u8> = (0..pw * ph).map(|i| if i % 3 == 0 { 255 } else { (rng.next() & 255) as u8 }).collect();
        let ref8_u16: Vec<u16> = ref8.iter().map(|&v| v as u16).collect();
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;
        for &(w, h) in &[(2, 2), (4, 4), (8, 8), (4, 2), (2, 4), (8, 16), (4, 8), (16, 16)] {
            for _ in 0..600 {
                let (x, y) = (rng.next() as i32 % (pw as i32 + 6) - 3, rng.next() as i32 % (ph as i32 + 6) - 3);
                let (mx, my) = (rng.next() as i32 % 80 - 40, rng.next() as i32 % 80 - 40);
                let (mut a, mut b) = (vec![0u16; w * h], vec![0u16; w * h]);
                chroma_mc_ref(&refp, pw, pw, ph, x, y, mx, my, w, h, &mut a);
                chroma_mc_st(&refp, pw, pw, ph, x, y, mx, my, w, h, &mut b, w);
                assert_eq!(a, b, "{w}x{h} at ({x},{y}) mv ({mx},{my})");
                chroma_mc_ref(&ref8_u16, pw, pw, ph, x, y, mx, my, w, h, &mut a);
                let mut b8 = vec![0u8; w * h];
                chroma_mc_u8_with::<false>(&ref8, pw, pw, ph, x, y, mx, my, w, h, &mut b8, w, has_avx2);
                assert_eq!(b8.iter().map(|&v| v as u16).collect::<Vec<_>>(), a, "chroma u8 put {w}x{h} at ({x},{y}) mv ({mx},{my})");
                let init: Vec<u8> = (0..w * h).map(|k| ((k * 53 + 7) & 255) as u8).collect();
                let mut b8_avg = init.clone();
                chroma_mc_u8_with::<true>(&ref8, pw, pw, ph, x, y, mx, my, w, h, &mut b8_avg, w, has_avx2);
                let exp_avg: Vec<u8> = init.iter().zip(&b8).map(|(&p, &q)| ((p as u16 + q as u16 + 1) >> 1) as u8).collect();
                assert_eq!(b8_avg, exp_avg, "chroma u8 avg {w}x{h} at ({x},{y}) mv ({mx},{my})");
            }
        }
    }

    /// `cargo test --release -p ironav-codec --lib h264::inter -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn mc_speed() {
        let (pw, ph) = (256usize, 64usize);
        let mut rng = Rng(3);
        let refp: Vec<u16> = (0..pw * ph).map(|_| (rng.next() % 256) as u16).collect();
        let mut out = vec![0u16; 256];
        let n = 200_000;
        for (fx, fy) in [(0, 0), (1, 0), (2, 0), (0, 2), (1, 1), (2, 1), (2, 2), (3, 3)] {
            for (name, new) in [("ref", false), ("new", true)] {
                let t = std::time::Instant::now();
                for i in 0..n {
                    let x = 16 + i % 100;
                    if new {
                        luma_mc_st(std::hint::black_box(&refp), pw, pw, ph, x, 16, fx, fy, 16, 16, &mut out, 16, 255);
                    } else {
                        luma_mc_ref(std::hint::black_box(&refp), pw, pw, ph, x, 16, fx, fy, 16, 16, &mut out, 255);
                    }
                    std::hint::black_box(&out);
                }
                eprintln!("luma ({fx},{fy}) {name}: {:.0} ns per 16x16", t.elapsed().as_nanos() as f64 / n as f64);
            }
        }
        for (name, new) in [("ref", false), ("new", true)] {
            let t = std::time::Instant::now();
            for i in 0..n {
                let x = 8 + i % 100;
                if new {
                    chroma_mc_st(std::hint::black_box(&refp), pw, pw, ph, x, 8, 3, 5, 8, 8, &mut out, 8);
                } else {
                    chroma_mc_ref(std::hint::black_box(&refp), pw, pw, ph, x, 8, 3, 5, 8, 8, &mut out);
                }
                std::hint::black_box(&out);
            }
            eprintln!("chroma {name}: {:.0} ns per 8x8", t.elapsed().as_nanos() as f64 / n as f64);
        }
    }
}
