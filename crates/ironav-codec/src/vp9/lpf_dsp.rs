//! VP9 loop-filter edge kernels, translated from FFmpeg's vp9dsp_template.c.

/// Clamp to the signed range `[-(1 << bits), (1 << bits) - 1]` (av_clip_intp2).
#[inline]
fn clip_intp2(x: i32, bits: u32) -> i32 {
    x.clamp(-(1i32 << bits), (1i32 << bits) - 1)
}

/// Where the filters read and write samples: a slice, or a plane shared by the loop-filter threads.
pub trait Samples {
    fn get(&self, i: usize) -> u16;
    fn set(&mut self, i: usize, v: u16);
    fn as_mut_ptr_len(&mut self) -> (*mut u16, usize);
}

impl Samples for [u16] {
    #[inline]
    fn get(&self, i: usize) -> u16 {
        self[i]
    }

    #[inline]
    fn set(&mut self, i: usize, v: u16) {
        self[i] = v;
    }

    #[inline]
    fn as_mut_ptr_len(&mut self) -> (*mut u16, usize) {
        (self.as_mut_ptr(), self.len())
    }
}

/// Where the 8-bit filters read and write samples natively in `u8`.
pub trait Samples8 {
    fn get(&self, i: usize) -> u8;
    fn set(&mut self, i: usize, v: u8);
    fn as_mut_ptr_len(&mut self) -> (*mut u8, usize);
}

impl Samples8 for [u8] {
    #[inline]
    fn get(&self, i: usize) -> u8 {
        self[i]
    }

    #[inline]
    fn set(&mut self, i: usize, v: u8) {
        self[i] = v;
    }

    #[inline]
    fn as_mut_ptr_len(&mut self) -> (*mut u8, usize) {
        (self.as_mut_ptr(), self.len())
    }
}

/// Read the sample at offset `j` (in units of `across`) from q0 at index `q0`.
#[inline]
fn rd8<B: Samples8 + ?Sized>(buf: &B, q0: usize, across: usize, j: isize) -> i32 {
    buf.get((q0 as isize + j * across as isize) as usize) as i32
}

/// Read the sample at offset `j` (in units of `across`) from q0 at index `q0`.
#[inline]
fn rd<B: Samples + ?Sized>(buf: &B, q0: usize, across: usize, j: isize) -> i32 {
    buf.get((q0 as isize + j * across as isize) as usize) as i32
}

/// Flat-region smoothing over `s` (8 or 16 taps). Writes the smoothed value for
/// each interior index `1..n-1` into `out[c]`, with `c = n/2` being q0.
fn wide_smooth(s: &[i32], out: &mut [i32; 16]) {
    let n = s.len();
    let r = (n / 2 - 1) as isize;
    let shift = if n == 8 { 3 } else { 4 };
    let get = |t: isize| s[t.clamp(0, n as isize - 1) as usize];
    // Window sum over taps c-r..=c+r with edge samples replicated.
    let mut win: i32 = (1 - r..=1 + r).map(&get).sum();
    for c in 1..n - 1 {
        out[c] = (win + s[c] + (1 << (shift - 1))) >> shift;
        let ci = c as isize;
        win += get(ci + 1 + r) - get(ci - r);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn transpose8x8_u16(r: [std::arch::x86_64::__m128i; 8]) -> [std::arch::x86_64::__m128i; 8] {
    use std::arch::x86_64::*;
    let t0 = _mm_unpacklo_epi16(r[0], r[1]);
    let t1 = _mm_unpackhi_epi16(r[0], r[1]);
    let t2 = _mm_unpacklo_epi16(r[2], r[3]);
    let t3 = _mm_unpackhi_epi16(r[2], r[3]);
    let t4 = _mm_unpacklo_epi16(r[4], r[5]);
    let t5 = _mm_unpackhi_epi16(r[4], r[5]);
    let t6 = _mm_unpacklo_epi16(r[6], r[7]);
    let t7 = _mm_unpackhi_epi16(r[6], r[7]);

    let s0 = _mm_unpacklo_epi32(t0, t2);
    let s1 = _mm_unpackhi_epi32(t0, t2);
    let s2 = _mm_unpacklo_epi32(t1, t3);
    let s3 = _mm_unpackhi_epi32(t1, t3);
    let s4 = _mm_unpacklo_epi32(t4, t6);
    let s5 = _mm_unpackhi_epi32(t4, t6);
    let s6 = _mm_unpacklo_epi32(t5, t7);
    let s7 = _mm_unpackhi_epi32(t5, t7);

    [
        _mm_unpacklo_epi64(s0, s4),
        _mm_unpackhi_epi64(s0, s4),
        _mm_unpacklo_epi64(s1, s5),
        _mm_unpackhi_epi64(s1, s5),
        _mm_unpacklo_epi64(s2, s6),
        _mm_unpackhi_epi64(s2, s6),
        _mm_unpacklo_epi64(s3, s7),
        _mm_unpackhi_epi64(s3, s7),
    ]
}

/// Filters 8 edge lines in parallel using signed 16-bit SSE4.1 (exact for `bd <= 10`).
/// Returns `true` if any sample was modified, and `Some([o0..o7])` if 16-tap outer samples were modified.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter8_sse41(
    inner: &mut [std::arch::x86_64::__m128i; 8],
    load_outer: impl FnOnce() -> [std::arch::x86_64::__m128i; 8],
    wd: usize,
    elim: i16,
    ilim: i16,
    hlim: i16,
    flat_thr: i16,
    pmax: i16,
    slim: i16,
    smin: i16,
) -> (bool, Option<[std::arch::x86_64::__m128i; 8]>) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn ad(a: __m128i, b: __m128i) -> __m128i {
        _mm_abs_epi16(_mm_sub_epi16(a, b))
    }
    #[inline(always)]
    unsafe fn le(a: __m128i, b: __m128i) -> __m128i {
        _mm_cmpeq_epi16(_mm_max_epi16(a, b), b)
    }

    let [p3, p2, p1, p0, q0, q1, q2, q3] = *inner;
    let vilim = _mm_set1_epi16(ilim);
    let velim = _mm_set1_epi16(elim);

    let m0 = _mm_and_si128(le(ad(p3, p2), vilim), le(ad(p2, p1), vilim));
    let m1 = _mm_and_si128(le(ad(p1, p0), vilim), le(ad(q1, q0), vilim));
    let m2 = _mm_and_si128(le(ad(q2, q1), vilim), le(ad(q3, q2), vilim));
    let e_lhs = _mm_add_epi16(_mm_slli_epi16(ad(p0, q0), 1), _mm_srai_epi16(ad(p1, q1), 1));
    let fm = _mm_and_si128(_mm_and_si128(m0, m1), _mm_and_si128(m2, le(e_lhs, velim)));
    if _mm_movemask_epi8(fm) == 0 {
        return (false, None);
    }

    let vflat = _mm_set1_epi16(flat_thr);
    let fi_active = if wd >= 8 {
        let f0 = _mm_and_si128(le(ad(p3, p0), vflat), le(ad(p2, p0), vflat));
        let f1 = _mm_and_si128(le(ad(p1, p0), vflat), le(ad(q1, q0), vflat));
        let f2 = _mm_and_si128(le(ad(q2, q0), vflat), le(ad(q3, q0), vflat));
        _mm_and_si128(fm, _mm_and_si128(_mm_and_si128(f0, f1), f2))
    } else {
        _mm_setzero_si128()
    };

    let mut out_inner = *inner;
    let mut out_outer: Option<[__m128i; 8]> = None;
    let mut fo_active = _mm_setzero_si128();

    // 16-tap wide smooth (wd >= 16 && flat_in && flat_out).
    if wd >= 16 && _mm_movemask_epi8(fi_active) != 0 {
        let outer = load_outer();
        let g0 = _mm_and_si128(le(ad(outer[0], p0), vflat), le(ad(outer[1], p0), vflat));
        let g1 = _mm_and_si128(le(ad(outer[2], p0), vflat), le(ad(outer[3], p0), vflat));
        let g2 = _mm_and_si128(le(ad(outer[4], q0), vflat), le(ad(outer[5], q0), vflat));
        let g3 = _mm_and_si128(le(ad(outer[6], q0), vflat), le(ad(outer[7], q0), vflat));
        fo_active = _mm_and_si128(fi_active, _mm_and_si128(_mm_and_si128(g0, g1), _mm_and_si128(g2, g3)));
        if _mm_movemask_epi8(fo_active) != 0 {
            let s = [
                outer[0], outer[1], outer[2], outer[3], p3, p2, p1, p0, q0, q1, q2, q3, outer[4], outer[5], outer[6],
                outer[7],
            ];
            let v8 = _mm_set1_epi16(8);
            // win = 7 * s[0] + s[1] + ... + s[8]
            let mut win = _mm_sub_epi16(_mm_slli_epi16(s[0], 3), s[0]);
            for &sv in &s[1..=8] {
                win = _mm_add_epi16(win, sv);
            }
            let mut res_outer = outer;
            for c in 1..15 {
                let sm = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(win, s[c]), v8), 4);
                if c < 4 {
                    res_outer[c] = _mm_blendv_epi8(res_outer[c], sm, fo_active);
                } else if c < 12 {
                    out_inner[c - 4] = _mm_blendv_epi8(out_inner[c - 4], sm, fo_active);
                } else {
                    res_outer[c - 8] = _mm_blendv_epi8(res_outer[c - 8], sm, fo_active);
                }
                win = _mm_sub_epi16(_mm_add_epi16(win, s[(c + 8).min(15)]), s[c.saturating_sub(7)]);
            }
            out_outer = Some(res_outer);
        }
    }

    // 8-tap wide smooth (flat_in && !flat_out).
    let f8_mask = _mm_andnot_si128(fo_active, fi_active);
    if _mm_movemask_epi8(f8_mask) != 0 {
        let v4 = _mm_set1_epi16(4);
        let mut win = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(p3, 1), p3), _mm_add_epi16(p2, p1));
        win = _mm_add_epi16(win, _mm_add_epi16(p0, q0));
        let s = [p3, p2, p1, p0, q0, q1, q2, q3];
        for c in 1..7 {
            let sm = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(win, s[c]), v4), 3);
            out_inner[c] = _mm_blendv_epi8(out_inner[c], sm, f8_mask);
            win = _mm_sub_epi16(_mm_add_epi16(win, s[(c + 4).min(7)]), s[c.saturating_sub(3)]);
        }
    }

    // Narrow filter (fm && !flat_in).
    let narrow_mask = _mm_andnot_si128(fi_active, fm);
    if _mm_movemask_epi8(narrow_mask) != 0 {
        let vhlim = _mm_set1_epi16(hlim);
        let vslim = _mm_set1_epi16(slim);
        let vsmin = _mm_set1_epi16(smin);
        let vpmax = _mm_set1_epi16(pmax);
        let zero = _mm_setzero_si128();
        let v1 = _mm_set1_epi16(1);
        let v3 = _mm_set1_epi16(3);
        let v4 = _mm_set1_epi16(4);

        let hev = _mm_or_si128(_mm_cmpgt_epi16(ad(p1, p0), vhlim), _mm_cmpgt_epi16(ad(q1, q0), vhlim));
        let d0 = _mm_sub_epi16(q0, p0);
        let d0_3 = _mm_add_epi16(_mm_slli_epi16(d0, 1), d0);
        let d1_clip = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(p1, q1), vsmin), vslim);
        let f_in = _mm_add_epi16(d0_3, _mm_and_si128(hev, d1_clip));
        let f = _mm_min_epi16(_mm_max_epi16(f_in, vsmin), vslim);
        let f1 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(f, v4), vslim), 3);
        let f2 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(f, v3), vslim), 3);

        let np0 = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(p0, f2), zero), vpmax);
        let nq0 = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(q0, f1), zero), vpmax);
        out_inner[3] = _mm_blendv_epi8(out_inner[3], np0, narrow_mask);
        out_inner[4] = _mm_blendv_epi8(out_inner[4], nq0, narrow_mask);

        let p1q1_mask = _mm_andnot_si128(hev, narrow_mask);
        if _mm_movemask_epi8(p1q1_mask) != 0 {
            let fp1 = _mm_srai_epi16(_mm_add_epi16(f1, v1), 1);
            let np1 = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(p1, fp1), zero), vpmax);
            let nq1 = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(q1, fp1), zero), vpmax);
            out_inner[2] = _mm_blendv_epi8(out_inner[2], np1, p1q1_mask);
            out_inner[5] = _mm_blendv_epi8(out_inner[5], nq1, p1q1_mask);
        }
    }

    *inner = out_inner;
    (true, out_outer)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter_edge_sse41(
    ptr: *mut u16,
    pos: usize,
    across: usize,
    along: usize,
    count: usize,
    wd: usize,
    e: i32,
    i: i32,
    h: i32,
    bd: u32,
) {
    use std::arch::x86_64::*;
    let sh = bd - 8;
    let flat_thr = (1i32 << sh) as i16;
    let elim = (e << sh) as i16;
    let ilim = (i << sh) as i16;
    let hlim = (h << sh) as i16;
    let pmax = ((1i32 << bd) - 1) as i16;
    let sclip = bd - 1;
    let slim = ((1i32 << sclip) - 1) as i16;
    let smin = -(1i32 << sclip) as i16;

    if along == 1 {
        // Horizontal edge: 8 edge positions are contiguous per row -> zero transpose!
        let mut k = 0usize;
        while k + 8 <= count {
            let q0 = ptr.add(pos + k);
            let mut inner = [
                _mm_loadu_si128(q0.sub(4 * across).cast()),
                _mm_loadu_si128(q0.sub(3 * across).cast()),
                _mm_loadu_si128(q0.sub(2 * across).cast()),
                _mm_loadu_si128(q0.sub(across).cast()),
                _mm_loadu_si128(q0.cast()),
                _mm_loadu_si128(q0.add(across).cast()),
                _mm_loadu_si128(q0.add(2 * across).cast()),
                _mm_loadu_si128(q0.add(3 * across).cast()),
            ];
            let (changed, outer) = filter8_sse41(
                &mut inner,
                || {
                    [
                        _mm_loadu_si128(q0.sub(8 * across).cast()),
                        _mm_loadu_si128(q0.sub(7 * across).cast()),
                        _mm_loadu_si128(q0.sub(6 * across).cast()),
                        _mm_loadu_si128(q0.sub(5 * across).cast()),
                        _mm_loadu_si128(q0.add(4 * across).cast()),
                        _mm_loadu_si128(q0.add(5 * across).cast()),
                        _mm_loadu_si128(q0.add(6 * across).cast()),
                        _mm_loadu_si128(q0.add(7 * across).cast()),
                    ]
                },
                wd,
                elim,
                ilim,
                hlim,
                flat_thr,
                pmax,
                slim,
                smin,
            );
            if changed {
                if let Some(o) = outer {
                    _mm_storeu_si128(q0.sub(7 * across).cast(), o[1]);
                    _mm_storeu_si128(q0.sub(6 * across).cast(), o[2]);
                    _mm_storeu_si128(q0.sub(5 * across).cast(), o[3]);
                    _mm_storeu_si128(q0.sub(4 * across).cast(), inner[0]);
                    _mm_storeu_si128(q0.add(3 * across).cast(), inner[7]);
                    _mm_storeu_si128(q0.add(4 * across).cast(), o[4]);
                    _mm_storeu_si128(q0.add(5 * across).cast(), o[5]);
                    _mm_storeu_si128(q0.add(6 * across).cast(), o[6]);
                }
                _mm_storeu_si128(q0.sub(3 * across).cast(), inner[1]);
                _mm_storeu_si128(q0.sub(2 * across).cast(), inner[2]);
                _mm_storeu_si128(q0.sub(across).cast(), inner[3]);
                _mm_storeu_si128(q0.cast(), inner[4]);
                _mm_storeu_si128(q0.add(across).cast(), inner[5]);
                _mm_storeu_si128(q0.add(2 * across).cast(), inner[6]);
            }
            k += 8;
        }
    } else if across == 1 {
        // Vertical edge: load 8 rows of [p3..q3], transpose 8x8, filter 8 lanes, transpose back if changed.
        let mut k = 0usize;
        while k + 8 <= count {
            let base = ptr.add(pos + k * along);
            let rows = [
                _mm_loadu_si128(base.sub(4).cast()),
                _mm_loadu_si128(base.add(along).sub(4).cast()),
                _mm_loadu_si128(base.add(2 * along).sub(4).cast()),
                _mm_loadu_si128(base.add(3 * along).sub(4).cast()),
                _mm_loadu_si128(base.add(4 * along).sub(4).cast()),
                _mm_loadu_si128(base.add(5 * along).sub(4).cast()),
                _mm_loadu_si128(base.add(6 * along).sub(4).cast()),
                _mm_loadu_si128(base.add(7 * along).sub(4).cast()),
            ];
            let mut inner = transpose8x8_u16(rows);
            let (changed, outer) = filter8_sse41(
                &mut inner,
                || {
                    let mut orows = [_mm_setzero_si128(); 8];
                    for r in 0..8 {
                        let rp = base.add(r * along);
                        let lo = _mm_loadl_epi64(rp.sub(8).cast());
                        let hi = _mm_loadl_epi64(rp.add(4).cast());
                        orows[r] = _mm_unpacklo_epi64(lo, hi);
                    }
                    transpose8x8_u16(orows)
                },
                wd,
                elim,
                ilim,
                hlim,
                flat_thr,
                pmax,
                slim,
                smin,
            );
            if changed {
                let back = transpose8x8_u16(inner);
                for (r, &v) in back.iter().enumerate() {
                    _mm_storeu_si128(base.add(r * along).sub(4).cast(), v);
                }
                if let Some(o) = outer {
                    let oback = transpose8x8_u16(o);
                    for (r, &v) in oback.iter().enumerate() {
                        let rp = base.add(r * along);
                        _mm_storel_epi64(rp.sub(8).cast(), v);
                        _mm_storel_epi64(rp.add(4).cast(), _mm_srli_si128(v, 8));
                    }
                }
            }
            k += 8;
        }
    }
}

/// Transposes 8 rows of 8 `u8` samples (in the low 64 bits of each `__m128i`) into 4 `__m128i`s
/// holding pairs of transposed 8-byte columns (`[col 2k | col 2k+1]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn transpose8x8_u8_to_4(r: [std::arch::x86_64::__m128i; 8]) -> [std::arch::x86_64::__m128i; 4] {
    use std::arch::x86_64::*;
    let a0 = _mm_unpacklo_epi8(r[0], r[1]);
    let a1 = _mm_unpacklo_epi8(r[2], r[3]);
    let a2 = _mm_unpacklo_epi8(r[4], r[5]);
    let a3 = _mm_unpacklo_epi8(r[6], r[7]);
    let b0 = _mm_unpacklo_epi16(a0, a1);
    let b1 = _mm_unpackhi_epi16(a0, a1);
    let b2 = _mm_unpacklo_epi16(a2, a3);
    let b3 = _mm_unpackhi_epi16(a2, a3);
    [
        _mm_unpacklo_epi32(b0, b2),
        _mm_unpackhi_epi32(b0, b2),
        _mm_unpacklo_epi32(b1, b3),
        _mm_unpackhi_epi32(b1, b3),
    ]
}

/// Filters 16 8-bit edge lines in parallel using signed 16-bit AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter16_avx2(
    inner: &mut [std::arch::x86_64::__m256i; 8],
    load_outer: impl FnOnce() -> [std::arch::x86_64::__m256i; 8],
    wd: usize,
    elim: i16,
    ilim: i16,
    hlim: i16,
) -> (bool, Option<[std::arch::x86_64::__m256i; 8]>) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn ad(a: __m256i, b: __m256i) -> __m256i {
        _mm256_abs_epi16(_mm256_sub_epi16(a, b))
    }
    #[inline(always)]
    unsafe fn le(a: __m256i, b: __m256i) -> __m256i {
        _mm256_cmpeq_epi16(_mm256_max_epi16(a, b), b)
    }

    let [p3, p2, p1, p0, q0, q1, q2, q3] = *inner;
    let vilim = _mm256_set1_epi16(ilim);
    let velim = _mm256_set1_epi16(elim);

    let m0 = _mm256_and_si256(le(ad(p3, p2), vilim), le(ad(p2, p1), vilim));
    let m1 = _mm256_and_si256(le(ad(p1, p0), vilim), le(ad(q1, q0), vilim));
    let m2 = _mm256_and_si256(le(ad(q2, q1), vilim), le(ad(q3, q2), vilim));
    let e_lhs = _mm256_add_epi16(_mm256_slli_epi16::<1>(ad(p0, q0)), _mm256_srai_epi16::<1>(ad(p1, q1)));
    let fm = _mm256_and_si256(_mm256_and_si256(m0, m1), _mm256_and_si256(m2, le(e_lhs, velim)));
    if _mm256_testz_si256(fm, fm) != 0 {
        return (false, None);
    }

    let vflat = _mm256_set1_epi16(1);
    let fi_active = if wd >= 8 {
        let f0 = _mm256_and_si256(le(ad(p3, p0), vflat), le(ad(p2, p0), vflat));
        let f1 = _mm256_and_si256(le(ad(p1, p0), vflat), le(ad(q1, q0), vflat));
        let f2 = _mm256_and_si256(le(ad(q2, q0), vflat), le(ad(q3, q0), vflat));
        _mm256_and_si256(fm, _mm256_and_si256(_mm256_and_si256(f0, f1), f2))
    } else {
        _mm256_setzero_si256()
    };

    let mut out_inner = *inner;
    let mut out_outer: Option<[__m256i; 8]> = None;
    let mut fo_active = _mm256_setzero_si256();

    if wd >= 16 && _mm256_testz_si256(fi_active, fi_active) == 0 {
        let outer = load_outer();
        let g0 = _mm256_and_si256(le(ad(outer[0], p0), vflat), le(ad(outer[1], p0), vflat));
        let g1 = _mm256_and_si256(le(ad(outer[2], p0), vflat), le(ad(outer[3], p0), vflat));
        let g2 = _mm256_and_si256(le(ad(outer[4], q0), vflat), le(ad(outer[5], q0), vflat));
        let g3 = _mm256_and_si256(le(ad(outer[6], q0), vflat), le(ad(outer[7], q0), vflat));
        fo_active = _mm256_and_si256(fi_active, _mm256_and_si256(_mm256_and_si256(g0, g1), _mm256_and_si256(g2, g3)));
        if _mm256_testz_si256(fo_active, fo_active) == 0 {
            let s = [
                outer[0], outer[1], outer[2], outer[3], p3, p2, p1, p0, q0, q1, q2, q3, outer[4], outer[5], outer[6],
                outer[7],
            ];
            let v8 = _mm256_set1_epi16(8);
            let mut win = _mm256_sub_epi16(_mm256_slli_epi16::<3>(s[0]), s[0]);
            for &sv in &s[1..=8] {
                win = _mm256_add_epi16(win, sv);
            }
            let mut res_outer = outer;
            for c in 1..15 {
                let sm = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(win, s[c]), v8));
                if c < 4 {
                    res_outer[c] = _mm256_blendv_epi8(res_outer[c], sm, fo_active);
                } else if c < 12 {
                    out_inner[c - 4] = _mm256_blendv_epi8(out_inner[c - 4], sm, fo_active);
                } else {
                    res_outer[c - 8] = _mm256_blendv_epi8(res_outer[c - 8], sm, fo_active);
                }
                win = _mm256_sub_epi16(_mm256_add_epi16(win, s[(c + 8).min(15)]), s[c.saturating_sub(7)]);
            }
            out_outer = Some(res_outer);
        }
    }

    let f8_mask = _mm256_andnot_si256(fo_active, fi_active);
    if _mm256_testz_si256(f8_mask, f8_mask) == 0 {
        let v4 = _mm256_set1_epi16(4);
        let mut win = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16::<1>(p3), p3), _mm256_add_epi16(p2, p1));
        win = _mm256_add_epi16(win, _mm256_add_epi16(p0, q0));
        let s = [p3, p2, p1, p0, q0, q1, q2, q3];
        for c in 1..7 {
            let sm = _mm256_srai_epi16::<3>(_mm256_add_epi16(_mm256_add_epi16(win, s[c]), v4));
            out_inner[c] = _mm256_blendv_epi8(out_inner[c], sm, f8_mask);
            win = _mm256_sub_epi16(_mm256_add_epi16(win, s[(c + 4).min(7)]), s[c.saturating_sub(3)]);
        }
    }

    let narrow_mask = _mm256_andnot_si256(fi_active, fm);
    if _mm256_testz_si256(narrow_mask, narrow_mask) == 0 {
        let vhlim = _mm256_set1_epi16(hlim);
        let vslim = _mm256_set1_epi16(127);
        let vsmin = _mm256_set1_epi16(-128);
        let vpmax = _mm256_set1_epi16(255);
        let zero = _mm256_setzero_si256();
        let v1 = _mm256_set1_epi16(1);
        let v3 = _mm256_set1_epi16(3);
        let v4 = _mm256_set1_epi16(4);

        let hev = _mm256_or_si256(_mm256_cmpgt_epi16(ad(p1, p0), vhlim), _mm256_cmpgt_epi16(ad(q1, q0), vhlim));
        let d0 = _mm256_sub_epi16(q0, p0);
        let d0_3 = _mm256_add_epi16(_mm256_slli_epi16::<1>(d0), d0);
        let d1_clip = _mm256_min_epi16(_mm256_max_epi16(_mm256_sub_epi16(p1, q1), vsmin), vslim);
        let f_in = _mm256_add_epi16(d0_3, _mm256_and_si256(hev, d1_clip));
        let f = _mm256_min_epi16(_mm256_max_epi16(f_in, vsmin), vslim);
        let f1 = _mm256_srai_epi16::<3>(_mm256_min_epi16(_mm256_add_epi16(f, v4), vslim));
        let f2 = _mm256_srai_epi16::<3>(_mm256_min_epi16(_mm256_add_epi16(f, v3), vslim));

        let np0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(p0, f2), zero), vpmax);
        let nq0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_sub_epi16(q0, f1), zero), vpmax);
        out_inner[3] = _mm256_blendv_epi8(out_inner[3], np0, narrow_mask);
        out_inner[4] = _mm256_blendv_epi8(out_inner[4], nq0, narrow_mask);

        let p1q1_mask = _mm256_andnot_si256(hev, narrow_mask);
        if _mm256_testz_si256(p1q1_mask, p1q1_mask) == 0 {
            let fp1 = _mm256_srai_epi16::<1>(_mm256_add_epi16(f1, v1));
            let np1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(p1, fp1), zero), vpmax);
            let nq1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_sub_epi16(q1, fp1), zero), vpmax);
            out_inner[2] = _mm256_blendv_epi8(out_inner[2], np1, p1q1_mask);
            out_inner[5] = _mm256_blendv_epi8(out_inner[5], nq1, p1q1_mask);
        }
    }

    *inner = out_inner;
    (true, out_outer)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_i16x16_to_u8x16(v: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter_edge_u8_avx2(
    ptr: *mut u8,
    pos: usize,
    across: usize,
    along: usize,
    count: usize,
    wd: usize,
    e: i32,
    i: i32,
    h: i32,
) {
    use std::arch::x86_64::*;
    let elim = e as i16;
    let ilim = i as i16;
    let hlim = h as i16;

    if along == 1 {
        let mut k = 0usize;
        while k + 16 <= count {
            let q0 = ptr.add(pos + k);
            let mut inner = [
                _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.sub(4 * across).cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.sub(3 * across).cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.sub(2 * across).cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.sub(across).cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.add(across).cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.add(2 * across).cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.add(3 * across).cast())),
            ];
            let (changed, outer) = filter16_avx2(
                &mut inner,
                || {
                    [
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.sub(8 * across).cast())),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.sub(7 * across).cast())),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.sub(6 * across).cast())),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.sub(5 * across).cast())),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.add(4 * across).cast())),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.add(5 * across).cast())),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.add(6 * across).cast())),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(q0.add(7 * across).cast())),
                    ]
                },
                wd,
                elim,
                ilim,
                hlim,
            );
            if changed {
                if let Some(o) = outer {
                    _mm_storeu_si128(q0.sub(7 * across).cast(), pack_i16x16_to_u8x16(o[1]));
                    _mm_storeu_si128(q0.sub(6 * across).cast(), pack_i16x16_to_u8x16(o[2]));
                    _mm_storeu_si128(q0.sub(5 * across).cast(), pack_i16x16_to_u8x16(o[3]));
                    _mm_storeu_si128(q0.sub(4 * across).cast(), pack_i16x16_to_u8x16(inner[0]));
                    _mm_storeu_si128(q0.add(3 * across).cast(), pack_i16x16_to_u8x16(inner[7]));
                    _mm_storeu_si128(q0.add(4 * across).cast(), pack_i16x16_to_u8x16(o[4]));
                    _mm_storeu_si128(q0.add(5 * across).cast(), pack_i16x16_to_u8x16(o[5]));
                    _mm_storeu_si128(q0.add(6 * across).cast(), pack_i16x16_to_u8x16(o[6]));
                }
                _mm_storeu_si128(q0.sub(3 * across).cast(), pack_i16x16_to_u8x16(inner[1]));
                _mm_storeu_si128(q0.sub(2 * across).cast(), pack_i16x16_to_u8x16(inner[2]));
                _mm_storeu_si128(q0.sub(across).cast(), pack_i16x16_to_u8x16(inner[3]));
                _mm_storeu_si128(q0.cast(), pack_i16x16_to_u8x16(inner[4]));
                _mm_storeu_si128(q0.add(across).cast(), pack_i16x16_to_u8x16(inner[5]));
                _mm_storeu_si128(q0.add(2 * across).cast(), pack_i16x16_to_u8x16(inner[6]));
            }
            k += 16;
        }
        if k < count {
            filter_edge_u8_sse41(ptr, pos + k, across, along, count - k, wd, e, i, h);
        }
    } else if across == 1 {
        let mut k = 0usize;
        while k + 16 <= count {
            let base = ptr.add(pos + k * along);
            let mut top_r = [_mm_setzero_si128(); 8];
            let mut bot_r = [_mm_setzero_si128(); 8];
            for r in 0..8 {
                top_r[r] = _mm_loadl_epi64(base.add(r * along).sub(4).cast());
                bot_r[r] = _mm_loadl_epi64(base.add((r + 8) * along).sub(4).cast());
            }
            let tc = transpose8x8_u8_to_4(top_r);
            let bc = transpose8x8_u8_to_4(bot_r);
            let mut inner = [
                _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(tc[0], bc[0])),
                _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(tc[0], bc[0])),
                _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(tc[1], bc[1])),
                _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(tc[1], bc[1])),
                _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(tc[2], bc[2])),
                _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(tc[2], bc[2])),
                _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(tc[3], bc[3])),
                _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(tc[3], bc[3])),
            ];
            let (changed, outer) = filter16_avx2(
                &mut inner,
                || {
                    let mut ot = [_mm_setzero_si128(); 8];
                    let mut ob = [_mm_setzero_si128(); 8];
                    for r in 0..8 {
                        let rp0 = base.add(r * along);
                        let lo0 = _mm_cvtsi32_si128((rp0.sub(8) as *const i32).read_unaligned());
                        let hi0 = _mm_cvtsi32_si128((rp0.add(4) as *const i32).read_unaligned());
                        ot[r] = _mm_unpacklo_epi32(lo0, hi0);
                        let rp1 = base.add((r + 8) * along);
                        let lo1 = _mm_cvtsi32_si128((rp1.sub(8) as *const i32).read_unaligned());
                        let hi1 = _mm_cvtsi32_si128((rp1.add(4) as *const i32).read_unaligned());
                        ob[r] = _mm_unpacklo_epi32(lo1, hi1);
                    }
                    let otc = transpose8x8_u8_to_4(ot);
                    let obc = transpose8x8_u8_to_4(ob);
                    [
                        _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(otc[0], obc[0])),
                        _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(otc[0], obc[0])),
                        _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(otc[1], obc[1])),
                        _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(otc[1], obc[1])),
                        _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(otc[2], obc[2])),
                        _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(otc[2], obc[2])),
                        _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(otc[3], obc[3])),
                        _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(otc[3], obc[3])),
                    ]
                },
                wd,
                elim,
                ilim,
                hlim,
            );
            if changed {
                let mut col_top = [_mm_setzero_si128(); 8];
                let mut col_bot = [_mm_setzero_si128(); 8];
                for c in 0..8 {
                    let packed = pack_i16x16_to_u8x16(inner[c]);
                    col_top[c] = packed;
                    col_bot[c] = _mm_srli_si128::<8>(packed);
                }
                let rt = transpose8x8_u8_to_4(col_top);
                let rb = transpose8x8_u8_to_4(col_bot);
                for r in 0..4 {
                    _mm_storel_epi64(base.add((2 * r) * along).sub(4).cast(), rt[r]);
                    _mm_storel_epi64(base.add((2 * r + 1) * along).sub(4).cast(), _mm_srli_si128::<8>(rt[r]));
                    _mm_storel_epi64(base.add((8 + 2 * r) * along).sub(4).cast(), rb[r]);
                    _mm_storel_epi64(base.add((8 + 2 * r + 1) * along).sub(4).cast(), _mm_srli_si128::<8>(rb[r]));
                }
                if let Some(o) = outer {
                    let mut ocol_top = [_mm_setzero_si128(); 8];
                    let mut ocol_bot = [_mm_setzero_si128(); 8];
                    for c in 0..8 {
                        let packed = pack_i16x16_to_u8x16(o[c]);
                        ocol_top[c] = packed;
                        ocol_bot[c] = _mm_srli_si128::<8>(packed);
                    }
                    let ort = transpose8x8_u8_to_4(ocol_top);
                    let orb = transpose8x8_u8_to_4(ocol_bot);
                    for r in 0..4 {
                        let rp0 = base.add((2 * r) * along);
                        (rp0.sub(8) as *mut i32).write_unaligned(_mm_cvtsi128_si32(ort[r]));
                        (rp0.add(4) as *mut i32).write_unaligned(_mm_extract_epi32::<1>(ort[r]));
                        let rp1 = base.add((2 * r + 1) * along);
                        (rp1.sub(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(ort[r]));
                        (rp1.add(4) as *mut i32).write_unaligned(_mm_extract_epi32::<3>(ort[r]));
                        let rp2 = base.add((8 + 2 * r) * along);
                        (rp2.sub(8) as *mut i32).write_unaligned(_mm_cvtsi128_si32(orb[r]));
                        (rp2.add(4) as *mut i32).write_unaligned(_mm_extract_epi32::<1>(orb[r]));
                        let rp3 = base.add((8 + 2 * r + 1) * along);
                        (rp3.sub(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(orb[r]));
                        (rp3.add(4) as *mut i32).write_unaligned(_mm_extract_epi32::<3>(orb[r]));
                    }
                }
            }
            k += 16;
        }
        if k < count {
            filter_edge_u8_sse41(ptr, pos + k * along, across, along, count - k, wd, e, i, h);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter_edge_u8_sse41(
    ptr: *mut u8,
    pos: usize,
    across: usize,
    along: usize,
    count: usize,
    wd: usize,
    e: i32,
    i: i32,
    h: i32,
) {
    use std::arch::x86_64::*;
    let elim = e as i16;
    let ilim = i as i16;
    let hlim = h as i16;

    if along == 1 {
        let mut k = 0usize;
        while k + 8 <= count {
            let q0 = ptr.add(pos + k);
            let mut inner = [
                _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.sub(4 * across).cast())),
                _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.sub(3 * across).cast())),
                _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.sub(2 * across).cast())),
                _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.sub(across).cast())),
                _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.cast())),
                _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.add(across).cast())),
                _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.add(2 * across).cast())),
                _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.add(3 * across).cast())),
            ];
            let (changed, outer) = filter8_sse41(
                &mut inner,
                || {
                    [
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.sub(8 * across).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.sub(7 * across).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.sub(6 * across).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.sub(5 * across).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.add(4 * across).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.add(5 * across).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.add(6 * across).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(q0.add(7 * across).cast())),
                    ]
                },
                wd,
                elim,
                ilim,
                hlim,
                1,
                255,
                127,
                -128,
            );
            if changed {
                if let Some(o) = outer {
                    _mm_storel_epi64(q0.sub(7 * across).cast(), _mm_packus_epi16(o[1], o[1]));
                    _mm_storel_epi64(q0.sub(6 * across).cast(), _mm_packus_epi16(o[2], o[2]));
                    _mm_storel_epi64(q0.sub(5 * across).cast(), _mm_packus_epi16(o[3], o[3]));
                    _mm_storel_epi64(q0.sub(4 * across).cast(), _mm_packus_epi16(inner[0], inner[0]));
                    _mm_storel_epi64(q0.add(3 * across).cast(), _mm_packus_epi16(inner[7], inner[7]));
                    _mm_storel_epi64(q0.add(4 * across).cast(), _mm_packus_epi16(o[4], o[4]));
                    _mm_storel_epi64(q0.add(5 * across).cast(), _mm_packus_epi16(o[5], o[5]));
                    _mm_storel_epi64(q0.add(6 * across).cast(), _mm_packus_epi16(o[6], o[6]));
                }
                _mm_storel_epi64(q0.sub(3 * across).cast(), _mm_packus_epi16(inner[1], inner[1]));
                _mm_storel_epi64(q0.sub(2 * across).cast(), _mm_packus_epi16(inner[2], inner[2]));
                _mm_storel_epi64(q0.sub(across).cast(), _mm_packus_epi16(inner[3], inner[3]));
                _mm_storel_epi64(q0.cast(), _mm_packus_epi16(inner[4], inner[4]));
                _mm_storel_epi64(q0.add(across).cast(), _mm_packus_epi16(inner[5], inner[5]));
                _mm_storel_epi64(q0.add(2 * across).cast(), _mm_packus_epi16(inner[6], inner[6]));
            }
            k += 8;
        }
    } else if across == 1 {
        let mut k = 0usize;
        while k + 8 <= count {
            let base = ptr.add(pos + k * along);
            let mut rows = [_mm_setzero_si128(); 8];
            for r in 0..8 {
                rows[r] = _mm_loadl_epi64(base.add(r * along).sub(4).cast());
            }
            let c = transpose8x8_u8_to_4(rows);
            let mut inner = [
                _mm_cvtepu8_epi16(c[0]),
                _mm_cvtepu8_epi16(_mm_srli_si128::<8>(c[0])),
                _mm_cvtepu8_epi16(c[1]),
                _mm_cvtepu8_epi16(_mm_srli_si128::<8>(c[1])),
                _mm_cvtepu8_epi16(c[2]),
                _mm_cvtepu8_epi16(_mm_srli_si128::<8>(c[2])),
                _mm_cvtepu8_epi16(c[3]),
                _mm_cvtepu8_epi16(_mm_srli_si128::<8>(c[3])),
            ];
            let (changed, outer) = filter8_sse41(
                &mut inner,
                || {
                    let mut orows = [_mm_setzero_si128(); 8];
                    for r in 0..8 {
                        let rp = base.add(r * along);
                        let lo = _mm_cvtsi32_si128((rp.sub(8) as *const i32).read_unaligned());
                        let hi = _mm_cvtsi32_si128((rp.add(4) as *const i32).read_unaligned());
                        orows[r] = _mm_unpacklo_epi32(lo, hi);
                    }
                    let oc = transpose8x8_u8_to_4(orows);
                    [
                        _mm_cvtepu8_epi16(oc[0]),
                        _mm_cvtepu8_epi16(_mm_srli_si128::<8>(oc[0])),
                        _mm_cvtepu8_epi16(oc[1]),
                        _mm_cvtepu8_epi16(_mm_srli_si128::<8>(oc[1])),
                        _mm_cvtepu8_epi16(oc[2]),
                        _mm_cvtepu8_epi16(_mm_srli_si128::<8>(oc[2])),
                        _mm_cvtepu8_epi16(oc[3]),
                        _mm_cvtepu8_epi16(_mm_srli_si128::<8>(oc[3])),
                    ]
                },
                wd,
                elim,
                ilim,
                hlim,
                1,
                255,
                127,
                -128,
            );
            if changed {
                let mut col_b = [_mm_setzero_si128(); 8];
                for j in 0..8 {
                    col_b[j] = _mm_packus_epi16(inner[j], inner[j]);
                }
                let back = transpose8x8_u8_to_4(col_b);
                for r in 0..4 {
                    _mm_storel_epi64(base.add((2 * r) * along).sub(4).cast(), back[r]);
                    _mm_storel_epi64(base.add((2 * r + 1) * along).sub(4).cast(), _mm_srli_si128::<8>(back[r]));
                }
                if let Some(o) = outer {
                    let mut ocol_b = [_mm_setzero_si128(); 8];
                    for j in 0..8 {
                        ocol_b[j] = _mm_packus_epi16(o[j], o[j]);
                    }
                    let oback = transpose8x8_u8_to_4(ocol_b);
                    for r in 0..4 {
                        let rp0 = base.add((2 * r) * along);
                        (rp0.sub(8) as *mut i32).write_unaligned(_mm_cvtsi128_si32(oback[r]));
                        (rp0.add(4) as *mut i32).write_unaligned(_mm_extract_epi32::<1>(oback[r]));
                        let rp1 = base.add((2 * r + 1) * along);
                        (rp1.sub(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(oback[r]));
                        (rp1.add(4) as *mut i32).write_unaligned(_mm_extract_epi32::<3>(oback[r]));
                    }
                }
            }
            k += 8;
        }
    }
}

/// The edge of one 32-sample run, four units of eight samples with thresholds and widths of their own.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Default)]
pub struct Edge32 {
    /// Units to filter 16, 8 and 4 samples wide, a bit each; a unit is in one of them at most.
    pub wide: u8,
    pub mid: u8,
    pub narrow: u8,
    /// Each unit's thresholds: the edge limit, the limit and the high-variance threshold.
    pub e: [u8; 4],
    pub i: [u8; 4],
    pub h: [u8; 4],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn absdiff32(a: std::arch::x86_64::__m256i, b: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a))
}

/// Replaces the samples between the ends of `s` by rounded averages of `N`, in the lines of `mask`: the
/// `N - 1` samples around each, its ends repeating, and the sample again. `N` is `1 << SH`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn smooth32<const N: usize, const SH: i32>(s: &[std::arch::x86_64::__m256i; N], out: &mut [std::arch::x86_64::__m256i; N], mask: std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let half = N / 2;
    let zero = _mm256_setzero_si256();
    // loops here and below: closures given to the array functions are not compiled for AVX2
    let (mut lo, mut hi) = ([zero; N], [zero; N]);
    for k in 0..N {
        lo[k] = _mm256_unpacklo_epi8(s[k], zero);
        hi[k] = _mm256_unpackhi_epi8(s[k], zero);
    }
    // the window of `s[1]` without the sample itself, and the rounding
    let start = |w: &[__m256i; N]| {
        let mut sum = _mm256_sub_epi16(_mm256_sll_epi16(w[0], _mm_cvtsi32_si128(SH - 1)), w[0]);
        sum = _mm256_add_epi16(sum, _mm256_set1_epi16(1 << (SH - 1)));
        for v in &w[1..=half] {
            sum = _mm256_add_epi16(sum, *v);
        }
        sum
    };
    let (mut wl, mut wh) = (start(&lo), start(&hi));
    for c in 1..N - 1 {
        let l = _mm256_srli_epi16::<SH>(_mm256_add_epi16(wl, lo[c]));
        let h = _mm256_srli_epi16::<SH>(_mm256_add_epi16(wh, hi[c]));
        out[c] = _mm256_blendv_epi8(out[c], _mm256_packus_epi16(l, h), mask);
        let (add, sub) = ((c + half).min(N - 1), c.saturating_sub(half - 1));
        wl = _mm256_sub_epi16(_mm256_add_epi16(wl, lo[add]), lo[sub]);
        wh = _mm256_sub_epi16(_mm256_add_epi16(wh, hi[add]), hi[sub]);
    }
}

/// Filters 32 lines across an edge. `inner` holds p3 to q3; p7 to p4 and q4 to q7 are loaded when a
/// line needs them. Returns whether anything changed, and the outer samples if those did.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn filter32_avx2(inner: &mut [std::arch::x86_64::__m256i; 8], load_outer: impl FnOnce() -> [std::arch::x86_64::__m256i; 8], edge: &Edge32) -> (bool, Option<[std::arch::x86_64::__m256i; 8]>) {
    use std::arch::x86_64::*;
    // each unit's byte over its eight samples
    let splat = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8);
    let expand = |v: [u8; 4]| _mm256_shuffle_epi8(_mm256_cvtepu8_epi64(_mm_cvtsi32_si128(i32::from_le_bytes(v))), splat);
    let bits = _mm256_setr_epi64x(1, 2, 4, 8);
    let units = |m: u8| _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x(m as i64), bits), bits);
    let zero = _mm256_setzero_si256();
    let le = |a: __m256i, b: __m256i| _mm256_cmpeq_epi8(_mm256_subs_epu8(a, b), zero);

    let [p3, p2, p1, p0, q0, q1, q2, q3] = *inner;
    let (dp1, dq1) = (absdiff32(p1, p0), absdiff32(q1, q0));
    let near = _mm256_max_epu8(dp1, dq1);
    let far = _mm256_max_epu8(_mm256_max_epu8(absdiff32(p3, p2), absdiff32(p2, p1)), _mm256_max_epu8(absdiff32(q2, q1), absdiff32(q3, q2)));
    let d0 = absdiff32(p0, q0);
    let d1 = _mm256_and_si256(_mm256_srli_epi16::<1>(absdiff32(p1, q1)), _mm256_set1_epi8(0x7f));
    let step = _mm256_adds_epu8(_mm256_adds_epu8(d0, d0), d1);
    let fm = _mm256_and_si256(_mm256_and_si256(le(_mm256_max_epu8(near, far), expand(edge.i)), le(step, expand(edge.e))), units(edge.wide | edge.mid | edge.narrow));
    if _mm256_testz_si256(fm, fm) != 0 {
        return (false, None);
    }

    let one = _mm256_set1_epi8(1);
    let mut flat = zero;
    if edge.wide | edge.mid != 0 {
        let d = _mm256_max_epu8(_mm256_max_epu8(absdiff32(p3, p0), absdiff32(p2, p0)), _mm256_max_epu8(absdiff32(q2, q0), absdiff32(q3, q0)));
        flat = _mm256_and_si256(_mm256_and_si256(fm, units(edge.wide | edge.mid)), le(_mm256_max_epu8(d, near), one));
    }

    let mut out = *inner;
    if _mm256_testc_si256(flat, fm) == 0 {
        // lines that are not flat: at most two samples a side change
        let sign = _mm256_set1_epi8(-128);
        let narrow = _mm256_andnot_si256(flat, fm);
        let calm = le(near, expand(edge.h));
        let (sp1, sp0) = (_mm256_xor_si256(p1, sign), _mm256_xor_si256(p0, sign));
        let (sq0, sq1) = (_mm256_xor_si256(q0, sign), _mm256_xor_si256(q1, sign));
        let d = _mm256_subs_epi8(sq0, sp0);
        let f = _mm256_andnot_si256(calm, _mm256_subs_epi8(sp1, sq1));
        let f = _mm256_and_si256(_mm256_adds_epi8(_mm256_adds_epi8(_mm256_adds_epi8(f, d), d), d), narrow);
        // a signed shift right by three
        let sra3 = |v: __m256i| {
            let u = _mm256_and_si256(_mm256_srli_epi16::<3>(_mm256_xor_si256(v, sign)), _mm256_set1_epi8(0x1f));
            _mm256_sub_epi8(u, _mm256_set1_epi8(0x10))
        };
        let f1 = sra3(_mm256_adds_epi8(f, _mm256_set1_epi8(4)));
        let f2 = sra3(_mm256_adds_epi8(f, _mm256_set1_epi8(3)));
        // (f1 + 1) >> 1, for lines without high variance
        let f3 = _mm256_xor_si256(_mm256_avg_epu8(_mm256_xor_si256(f1, sign), sign), sign);
        let f3 = _mm256_and_si256(f3, _mm256_and_si256(calm, narrow));
        out[2] = _mm256_xor_si256(_mm256_adds_epi8(sp1, f3), sign);
        out[3] = _mm256_xor_si256(_mm256_adds_epi8(sp0, f2), sign);
        out[4] = _mm256_xor_si256(_mm256_subs_epi8(sq0, f1), sign);
        out[5] = _mm256_xor_si256(_mm256_subs_epi8(sq1, f3), sign);
    }

    let mut out_outer = None;
    if _mm256_testz_si256(flat, flat) == 0 {
        let mut flat2 = zero;
        if edge.wide != 0 {
            let wide = _mm256_and_si256(flat, units(edge.wide));
            if _mm256_testz_si256(wide, wide) == 0 {
                let o = load_outer();
                let dp = _mm256_max_epu8(_mm256_max_epu8(absdiff32(o[0], p0), absdiff32(o[1], p0)), _mm256_max_epu8(absdiff32(o[2], p0), absdiff32(o[3], p0)));
                let dq = _mm256_max_epu8(_mm256_max_epu8(absdiff32(o[4], q0), absdiff32(o[5], q0)), _mm256_max_epu8(absdiff32(o[6], q0), absdiff32(o[7], q0)));
                flat2 = _mm256_and_si256(wide, le(_mm256_max_epu8(dp, dq), one));
                if _mm256_testz_si256(flat2, flat2) == 0 {
                    let s = [o[0], o[1], o[2], o[3], p3, p2, p1, p0, q0, q1, q2, q3, o[4], o[5], o[6], o[7]];
                    let mut r = [o[0], o[1], o[2], o[3], out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], o[4], o[5], o[6], o[7]];
                    smooth32::<16, 4>(&s, &mut r, flat2);
                    out.copy_from_slice(&r[4..12]);
                    out_outer = Some([r[0], r[1], r[2], r[3], r[12], r[13], r[14], r[15]]);
                }
            }
        }
        let flat8 = _mm256_andnot_si256(flat2, flat);
        if _mm256_testz_si256(flat8, flat8) == 0 {
            smooth32::<8, 3>(&[p3, p2, p1, p0, q0, q1, q2, q3], &mut out, flat8);
        }
    }
    *inner = out;
    (true, out_outer)
}

/// Transposes four 8x8 blocks, whose row `k` is in the four quarters of `r[k]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose8x8x4_avx2(r: &[std::arch::x86_64::__m256i; 8]) -> [std::arch::x86_64::__m256i; 8] {
    use std::arch::x86_64::*;
    // the interleaved row pairs of two blocks to registers of two columns each
    let columns = |a: __m256i, b: __m256i, c: __m256i, d: __m256i| {
        let (a, b, c, d) = (_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b), _mm256_unpacklo_epi16(c, d), _mm256_unpackhi_epi16(c, d));
        [_mm256_unpacklo_epi32(a, c), _mm256_unpackhi_epi32(a, c), _mm256_unpacklo_epi32(b, d), _mm256_unpackhi_epi32(b, d)]
    };
    let lo = columns(_mm256_unpacklo_epi8(r[0], r[1]), _mm256_unpacklo_epi8(r[2], r[3]), _mm256_unpacklo_epi8(r[4], r[5]), _mm256_unpacklo_epi8(r[6], r[7]));
    let hi = columns(_mm256_unpackhi_epi8(r[0], r[1]), _mm256_unpackhi_epi8(r[2], r[3]), _mm256_unpackhi_epi8(r[4], r[5]), _mm256_unpackhi_epi8(r[6], r[7]));
    let mut out = [_mm256_setzero_si256(); 8];
    for c in 0..4 {
        out[2 * c] = _mm256_unpacklo_epi64(lo[c], hi[c]);
        out[2 * c + 1] = _mm256_unpackhi_epi64(lo[c], hi[c]);
    }
    out
}

/// Filters the edge above the 32 samples at `q0`, whose rows are `ls` apart.
///
/// # Safety
/// AVX2 must be there, and the 32 samples of four rows above and below the edge (eight if a unit is
/// `wide`) be readable and writable.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn filter_row_edge32_avx2(q0: *mut u8, ls: usize, edge: &Edge32) {
    use std::arch::x86_64::*;
    let row = |k: isize| q0.offset(k * ls as isize).cast::<__m256i>();
    let outer_row = |k: usize| if k < 4 { k as isize - 8 } else { k as isize };
    let mut inner = [_mm256_setzero_si256(); 8];
    for (k, v) in inner.iter_mut().enumerate() {
        *v = _mm256_loadu_si256(row(k as isize - 4));
    }
    let load_outer = || {
        let mut o = [_mm256_setzero_si256(); 8];
        for (k, v) in o.iter_mut().enumerate() {
            *v = _mm256_loadu_si256(row(outer_row(k)));
        }
        o
    };
    let (changed, outer) = filter32_avx2(&mut inner, load_outer, edge);
    if !changed {
        return;
    }
    if let Some(o) = outer {
        for (k, v) in o.iter().enumerate().skip(1).take(6) {
            _mm256_storeu_si256(row(outer_row(k)), *v);
        }
        _mm256_storeu_si256(row(-4), inner[0]);
        _mm256_storeu_si256(row(3), inner[7]);
    }
    for (k, v) in inner.iter().enumerate().skip(1).take(6) {
        _mm256_storeu_si256(row(k as isize - 4), *v);
    }
}

/// Filters the edge left of the 32 rows at `q0`, which are `ls` apart.
///
/// # Safety
/// AVX2 must be there, and four samples each side of the edge (eight if a unit is `wide`) of the 32
/// rows be readable and writable.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn filter_col_edge32_avx2(q0: *mut u8, ls: usize, edge: &Edge32) {
    use std::arch::x86_64::*;
    let row = |r: usize| q0.add(r * ls);
    let load = |wide: bool| {
        let mut rows = [_mm256_setzero_si256(); 8];
        for (k, v) in rows.iter_mut().enumerate() {
            let mut quarter = [_mm_setzero_si128(); 4];
            for (g, q) in quarter.iter_mut().enumerate() {
                let p = row(k + 8 * g);
                *q = if wide {
                    _mm_unpacklo_epi32(_mm_loadu_si32(p.sub(8).cast()), _mm_loadu_si32(p.add(4).cast()))
                } else {
                    _mm_loadl_epi64(p.sub(4).cast())
                };
            }
            let (a, b) = (_mm_unpacklo_epi64(quarter[0], quarter[1]), _mm_unpacklo_epi64(quarter[2], quarter[3]));
            *v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b);
        }
        transpose8x8x4_avx2(&rows)
    };
    let mut inner = load(false);
    let (changed, outer) = filter32_avx2(&mut inner, || load(true), edge);
    if !changed {
        return;
    }
    let near = transpose8x8x4_avx2(&inner);
    for k in 0..8 {
        for (g, v) in [_mm256_castsi256_si128(near[k]), _mm256_extracti128_si256::<1>(near[k])].into_iter().enumerate() {
            _mm_storel_epi64(row(k + 16 * g).sub(4).cast(), v);
            _mm_storeh_pd(row(k + 16 * g + 8).sub(4).cast(), _mm_castsi128_pd(v));
        }
    }
    if let Some(o) = &outer {
        let far = transpose8x8x4_avx2(o);
        for k in 0..8 {
            for (g, v) in [_mm256_castsi256_si128(far[k]), _mm256_extracti128_si256::<1>(far[k])].into_iter().enumerate() {
                let (a, b) = (row(k + 16 * g), row(k + 16 * g + 8));
                a.sub(8).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v));
                a.add(4).cast::<i32>().write_unaligned(_mm_extract_epi32::<1>(v));
                b.sub(8).cast::<i32>().write_unaligned(_mm_extract_epi32::<2>(v));
                b.add(4).cast::<i32>().write_unaligned(_mm_extract_epi32::<3>(v));
            }
        }
    }
}

/// Native 8-bit loop-filter edge pass using 16-wide AVX2 / 8-wide SSE4.1.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn filter_edge_u8_with<B: Samples8 + ?Sized>(
    buf: &mut B,
    pos: usize,
    across: usize,
    along: usize,
    count: usize,
    wd: usize,
    e: i32,
    i: i32,
    h: i32,
    has_avx2: bool,
    has_sse41: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if (has_avx2 || has_sse41)
        && count >= 8
        && count.is_multiple_of(8)
        && (along == 1 || across == 1)
    {
        let (ptr, len) = buf.as_mut_ptr_len();
        let span = if wd >= 16 { 8 } else { 4 };
        let first = pos.checked_sub(span * across);
        let last = pos.checked_add((count - 1) * along + (span - 1) * across);
        if first.is_some() && last.is_some_and(|l| l < len) {
            if has_avx2 && count >= 16 {
                // SAFETY: AVX2 checked above; all reads/writes stay within `[0, len)`.
                unsafe { filter_edge_u8_avx2(ptr, pos, across, along, count, wd, e, i, h) };
                return;
            }
            if has_sse41 {
                // SAFETY: SSE4.1 checked above; all reads/writes stay within `[0, len)`.
                unsafe { filter_edge_u8_sse41(ptr, pos, across, along, count, wd, e, i, h) };
                return;
            }
        }
    }
    let _ = (has_avx2, has_sse41);
    filter_edge_u8_scalar(buf, pos, across, along, count, wd, e, i, h);
}

#[allow(clippy::too_many_arguments)]
fn filter_edge_u8_scalar<B: Samples8 + ?Sized>(
    buf: &mut B,
    pos: usize,
    across: usize,
    along: usize,
    count: usize,
    wd: usize,
    e: i32,
    i: i32,
    h: i32,
) {
    for k in 0..count {
        let q0 = pos + k * along;
        let p3 = rd8(buf, q0, across, -4);
        let p2 = rd8(buf, q0, across, -3);
        let p1 = rd8(buf, q0, across, -2);
        let p0 = rd8(buf, q0, across, -1);
        let q0v = rd8(buf, q0, across, 0);
        let q1 = rd8(buf, q0, across, 1);
        let q2 = rd8(buf, q0, across, 2);
        let q3 = rd8(buf, q0, across, 3);

        let fm = (p3 - p2).abs() <= i
            && (p2 - p1).abs() <= i
            && (p1 - p0).abs() <= i
            && (q1 - q0v).abs() <= i
            && (q2 - q1).abs() <= i
            && (q3 - q2).abs() <= i
            && (p0 - q0v).abs() * 2 + ((p1 - q1).abs() >> 1) <= e;
        if !fm {
            continue;
        }

        let flat_in = wd >= 8
            && (p3 - p0).abs() <= 1
            && (p2 - p0).abs() <= 1
            && (p1 - p0).abs() <= 1
            && (q1 - q0v).abs() <= 1
            && (q2 - q0v).abs() <= 1
            && (q3 - q0v).abs() <= 1;

        if wd >= 16 && flat_in {
            let outer = [
                rd8(buf, q0, across, -8),
                rd8(buf, q0, across, -7),
                rd8(buf, q0, across, -6),
                rd8(buf, q0, across, -5),
                rd8(buf, q0, across, 4),
                rd8(buf, q0, across, 5),
                rd8(buf, q0, across, 6),
                rd8(buf, q0, across, 7),
            ];
            let flat_out = (0..4).all(|n| (outer[n] - p0).abs() <= 1) && (4..8).all(|n| (outer[n] - q0v).abs() <= 1);
            if flat_out {
                let s = [
                    outer[0], outer[1], outer[2], outer[3], p3, p2, p1, p0, q0v, q1, q2, q3,
                    outer[4], outer[5], outer[6], outer[7],
                ];
                let mut o = [0i32; 16];
                wide_smooth(&s, &mut o);
                for c in 1..15 {
                    buf.set((q0 as isize + (c as isize - 8) * across as isize) as usize, o[c] as u8);
                }
                continue;
            }
        }

        if flat_in {
            let s = [p3, p2, p1, p0, q0v, q1, q2, q3];
            let mut o = [0i32; 16];
            wide_smooth(&s, &mut o);
            for c in 1..7 {
                buf.set((q0 as isize + (c as isize - 4) * across as isize) as usize, o[c] as u8);
            }
            continue;
        }

        let hev = (p1 - p0).abs() > h || (q1 - q0v).abs() > h;
        let mut f = clip_intp2(3 * (q0v - p0), 7);
        if hev {
            f = clip_intp2(3 * (q0v - p0) + clip_intp2(p1 - q1, 7), 7);
        }
        let f1 = (f + 4).min(127) >> 3;
        let f2 = (f + 3).min(127) >> 3;
        let at = |j: isize| (q0 as isize + j * across as isize) as usize;
        buf.set(at(-1), (p0 + f2).clamp(0, 255) as u8);
        buf.set(at(0), (q0v - f1).clamp(0, 255) as u8);
        if !hev {
            let f = (f1 + 1) >> 1;
            buf.set(at(-2), (p1 + f).clamp(0, 255) as u8);
            buf.set(at(1), (q1 - f).clamp(0, 255) as u8);
        }
    }
}

/// Filters `count` consecutive positions along an edge.
///
/// `pos` is the index of q0 for the first position. `across` is the step
/// perpendicular to the edge, `along` the step between positions. `e`, `i`
/// and `h` are the 8-bit-scale mb limit, interior limit and hev threshold;
/// they are shifted left by `bd - 8` here, as the FFmpeg template does.
#[allow(clippy::too_many_arguments)]
pub fn filter_edge<B: Samples + ?Sized>(
    buf: &mut B,
    pos: usize,
    across: usize,
    along: usize,
    count: usize,
    wd: usize,
    e: i32,
    i: i32,
    h: i32,
    bd: u32,
) {
    #[cfg(target_arch = "x86_64")]
    let has_sse41 = std::arch::is_x86_feature_detected!("sse4.1");
    #[cfg(not(target_arch = "x86_64"))]
    let has_sse41 = false;
    filter_edge_with(buf, pos, across, along, count, wd, e, i, h, bd, has_sse41);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn filter_edge_with<B: Samples + ?Sized>(
    buf: &mut B,
    pos: usize,
    across: usize,
    along: usize,
    count: usize,
    wd: usize,
    e: i32,
    i: i32,
    h: i32,
    bd: u32,
    has_sse41: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_sse41
        && bd <= 10
        && count >= 8
        && count.is_multiple_of(8)
        && (along == 1 || across == 1)
    {
        let (ptr, len) = buf.as_mut_ptr_len();
        let span = if wd >= 16 { 8 } else { 4 };
        let first = pos.checked_sub(span * across);
        let last = pos.checked_add((count - 1) * along + (span - 1) * across);
        if first.is_some() && last.is_some_and(|l| l < len) {
            // SAFETY: SSE4.1 verified above; all reads/writes stay within `[0, len)`.
            unsafe { filter_edge_sse41(ptr, pos, across, along, count, wd, e, i, h, bd) };
            return;
        }
    }
    let _ = has_sse41;
    filter_edge_scalar(buf, pos, across, along, count, wd, e, i, h, bd);
}

#[allow(clippy::too_many_arguments)]
fn filter_edge_scalar<B: Samples + ?Sized>(
    buf: &mut B,
    pos: usize,
    across: usize,
    along: usize,
    count: usize,
    wd: usize,
    e: i32,
    i: i32,
    h: i32,
    bd: u32,
) {
    let sh = bd - 8;
    let flat_thr = 1i32 << sh;
    let elim = e << sh;
    let ilim = i << sh;
    let hlim = h << sh;
    let pmax = (1i32 << bd) - 1;
    let sclip = bd - 1;
    let slim = (1i32 << sclip) - 1;

    for k in 0..count {
        let q0 = pos + k * along;
        let p3 = rd(buf, q0, across, -4);
        let p2 = rd(buf, q0, across, -3);
        let p1 = rd(buf, q0, across, -2);
        let p0 = rd(buf, q0, across, -1);
        let q0v = rd(buf, q0, across, 0);
        let q1 = rd(buf, q0, across, 1);
        let q2 = rd(buf, q0, across, 2);
        let q3 = rd(buf, q0, across, 3);

        let fm = (p3 - p2).abs() <= ilim
            && (p2 - p1).abs() <= ilim
            && (p1 - p0).abs() <= ilim
            && (q1 - q0v).abs() <= ilim
            && (q2 - q1).abs() <= ilim
            && (q3 - q2).abs() <= ilim
            && (p0 - q0v).abs() * 2 + ((p1 - q1).abs() >> 1) <= elim;
        if !fm {
            continue;
        }

        let flat_in = wd >= 8
            && (p3 - p0).abs() <= flat_thr
            && (p2 - p0).abs() <= flat_thr
            && (p1 - p0).abs() <= flat_thr
            && (q1 - q0v).abs() <= flat_thr
            && (q2 - q0v).abs() <= flat_thr
            && (q3 - q0v).abs() <= flat_thr;

        if wd >= 16 && flat_in {
            let outer = [
                rd(buf, q0, across, -8),
                rd(buf, q0, across, -7),
                rd(buf, q0, across, -6),
                rd(buf, q0, across, -5),
                rd(buf, q0, across, 4),
                rd(buf, q0, across, 5),
                rd(buf, q0, across, 6),
                rd(buf, q0, across, 7),
            ];
            let flat_out = (0..4).all(|n| (outer[n] - p0).abs() <= flat_thr)
                && (4..8).all(|n| (outer[n] - q0v).abs() <= flat_thr);
            if flat_out {
                let s = [
                    outer[0], outer[1], outer[2], outer[3], p3, p2, p1, p0, q0v, q1, q2, q3,
                    outer[4], outer[5], outer[6], outer[7],
                ];
                let mut o = [0i32; 16];
                wide_smooth(&s, &mut o);
                for c in 1..15 {
                    buf.set((q0 as isize + (c as isize - 8) * across as isize) as usize, o[c] as u16);
                }
                continue;
            }
        }

        if flat_in {
            let s = [p3, p2, p1, p0, q0v, q1, q2, q3];
            let mut o = [0i32; 16];
            wide_smooth(&s, &mut o);
            for c in 1..7 {
                buf.set((q0 as isize + (c as isize - 4) * across as isize) as usize, o[c] as u16);
            }
            continue;
        }

        // Narrow filter (filter4).
        let hev = (p1 - p0).abs() > hlim || (q1 - q0v).abs() > hlim;
        let mut f = clip_intp2(3 * (q0v - p0), sclip);
        if hev {
            f = clip_intp2(3 * (q0v - p0) + clip_intp2(p1 - q1, sclip), sclip);
        }
        let f1 = (f + 4).min(slim) >> 3;
        let f2 = (f + 3).min(slim) >> 3;

        let at = |j: isize| (q0 as isize + j * across as isize) as usize;
        buf.set(at(-1), (p0 + f2).clamp(0, pmax) as u16);
        buf.set(at(0), (q0v - f1).clamp(0, pmax) as u16);

        if !hev {
            let f = (f1 + 1) >> 1;
            buf.set(at(-2), (p1 + f).clamp(0, pmax) as u16);
            buf.set(at(1), (q1 - f).clamp(0, pmax) as u16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 16x16 buffer with a vertical edge between column 7 and 8.
    fn vertical_step(lo: u16, hi: u16) -> Vec<u16> {
        let mut v = vec![0u16; 256];
        for y in 0..16 {
            for x in 0..16 {
                v[y * 16 + x] = if x < 8 { lo } else { hi };
            }
        }
        v
    }

    #[test]
    fn flat_region_unchanged() {
        for &wd in &[4usize, 8, 16] {
            let mut buf = vec![100u16; 256];
            filter_edge(&mut buf[..], 8, 1, 16, 16, wd, 20, 10, 2, 8);
            assert!(buf.iter().all(|&v| v == 100), "wd={wd}");
        }
    }

    #[test]
    fn small_step_is_smoothed() {
        let mut buf = vertical_step(100, 104);
        filter_edge(&mut buf[..], 8, 1, 16, 16, 4, 20, 10, 2, 8);
        for y in 0..16 {
            let row = &buf[y * 16..y * 16 + 16];
            assert_eq!(&row[0..6], &[100; 6]);
            assert_eq!(&row[10..16], &[104; 6]);
            assert!(row[7] > 100 && row[7] <= 104);
            assert!(row[8] >= 100 && row[8] < 104);
        }
    }

    #[test]
    fn horizontal_matches_transposed_vertical() {
        let mut v = vertical_step(100, 104);
        filter_edge(&mut v[..], 8, 1, 16, 16, 8, 20, 10, 2, 8);

        // Horizontal edge between row 7 and row 8.
        let mut h = vec![0u16; 256];
        for y in 0..16 {
            for x in 0..16 {
                h[y * 16 + x] = if y < 8 { 100 } else { 104 };
            }
        }
        filter_edge(&mut h[..], 8 * 16, 16, 1, 16, 8, 20, 10, 2, 8);

        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(h[y * 16 + x], v[x * 16 + y], "y={y} x={x}");
            }
        }
    }

    #[test]
    fn high_bitdepth_flat_region_unchanged() {
        let mut buf = vec![600u16; 256];
        filter_edge(&mut buf[..], 8, 1, 16, 16, 16, 20, 10, 2, 10);
        assert!(buf.iter().all(|&v| v == 600));
    }

    #[test]
    fn simd_matches_scalar_all_modes() {
        let mut state = 0x5EED_CAFEu32;
        let mut next = |mask: u32| -> u16 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) & mask) as u16
        };
        for &bd in &[8u32, 10] {
            let mask = (1u32 << bd) - 1;
            for &wd in &[4usize, 8, 16] {
                for &count in &[8usize, 16] {
                    for &horiz in &[false, true] {
                        for &(e, i, h) in &[(60, 20, 2), (25, 10, 1), (10, 4, 0), (120, 50, 3)] {
                            for trial in 0..8 {
                                let stride = 32usize;
                                let mut a = vec![0u16; stride * 32];
                                // Mix flat, near-flat, and noisy blocks so every branch executes.
                                let base = next(mask) & !7;
                                for v in &mut a {
                                    *v = match trial % 4 {
                                        0 => (base as i32 + (next(3) as i32 - 1)).clamp(0, mask as i32) as u16,
                                        1 => (base as i32 + (next(15) as i32 - 7)).clamp(0, mask as i32) as u16,
                                        2 => (base as i32 + (next(63) as i32 - 31)).clamp(0, mask as i32) as u16,
                                        _ => next(mask),
                                    };
                                }
                                let mut b = a.clone();
                                let (pos, across, along) = if horiz {
                                    (16 * stride + 8, stride, 1)
                                } else {
                                    (8 * stride + 16, 1, stride)
                                };
                                filter_edge(&mut a[..], pos, across, along, count, wd, e, i, h, bd);
                                filter_edge_scalar(&mut b[..], pos, across, along, count, wd, e, i, h, bd);
                                assert_eq!(a, b, "bd={bd} wd={wd} count={count} horiz={horiz} e={e} i={i} h={h} trial={trial}");
                                if bd == 8 {
                                    let mut a8: Vec<u8> = b.iter().map(|_| 0).collect();
                                    // Rebuild original input bytes before filtering.
                                    let orig8: Vec<u8> = {
                                        // Use filtered `a`? No, test directly on fresh u8 buffer:
                                        let mut s = 0x1357_9BDFu32 ^ ((wd as u32) << 8) ^ (trial as u32);
                                        let mut nxt = |m: u32| -> u8 {
                                            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                            ((s >> 16) & m) as u8
                                        };
                                        let base8 = nxt(255) & !7;
                                        (0..stride * 32)
                                            .map(|_| match trial % 4 {
                                                0 => (base8 as i32 + (nxt(3) as i32 - 1)).clamp(0, 255) as u8,
                                                1 => (base8 as i32 + (nxt(15) as i32 - 7)).clamp(0, 255) as u8,
                                                2 => (base8 as i32 + (nxt(63) as i32 - 31)).clamp(0, 255) as u8,
                                                _ => nxt(255),
                                            })
                                            .collect()
                                    };
                                    a8.copy_from_slice(&orig8);
                                    let mut b8 = orig8;
                                    #[cfg(target_arch = "x86_64")]
                                    let (has_avx2, has_sse41) = (
                                        std::arch::is_x86_feature_detected!("avx2"),
                                        std::arch::is_x86_feature_detected!("sse4.1"),
                                    );
                                    #[cfg(not(target_arch = "x86_64"))]
                                    let (has_avx2, has_sse41) = (false, false);
                                    filter_edge_u8_with(&mut a8[..], pos, across, along, count, wd, e, i, h, has_avx2, has_sse41);
                                    filter_edge_u8_scalar(&mut b8[..], pos, across, along, count, wd, e, i, h);
                                    assert_eq!(a8, b8, "u8 wd={wd} count={count} horiz={horiz} e={e} i={i} h={h} trial={trial}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
