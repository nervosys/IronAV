//! Cheap measures of how a picture differs from the one before it, on luma averaged over 4x4
//! blocks. The H.264 encoder uses them to start an IDR picture at a scene cut, and the analyzers
//! to report cuts, motion and frozen pictures, so both see the same thing.

/// A picture predicted from the last one this much as badly as from its own block means starts a scene.
pub const SCENE_CUT: f64 = 0.8;

/// Luma averaged over 4x4 blocks, `w` x `h` of them.
#[derive(Debug, Clone)]
pub struct LowRes {
    pub w: usize,
    pub h: usize,
    pub data: Vec<i32>,
}

impl LowRes {
    /// `sample(x, y)` gives the luma at (x, y) for every x below `w * 4` and y below `h * 4`.
    pub fn new(w: usize, h: usize, sample: impl Fn(usize, usize) -> i32) -> Self {
        let mut data = vec![0; w * h];
        for (i, o) in data.iter_mut().enumerate() {
            let (x0, y0) = (i % w * 4, i / w * 4);
            *o = (0..16).map(|k| sample(x0 + k % 4, y0 + k / 4)).sum::<i32>() >> 4;
        }
        LowRes { w, h, data }
    }

    /// The low-resolution luma of an 8-bit or 16-bit (little-endian) plane, `stride` samples wide,
    /// scaled to 8 bits when `shift` is the bits to drop.
    pub fn of_plane(plane: &[u8], stride: usize, bytes: usize, shift: u32, width: usize, height: usize) -> Self {
        let (lw, lh) = (width / 4, height / 4);
        if lw == 0 || lh == 0 {
            return LowRes { w: lw, h: lh, data: Vec::new() };
        }
        let mut data = vec![0i32; lw * lh];
        if bytes == 2 {
            let row_bytes = stride * 2;
            for by in 0..lh {
                let y0 = by * 4;
                let r0 = &plane[y0 * row_bytes..];
                let r1 = &plane[(y0 + 1) * row_bytes..];
                let r2 = &plane[(y0 + 2) * row_bytes..];
                let r3 = &plane[(y0 + 3) * row_bytes..];
                let out = &mut data[by * lw..(by + 1) * lw];
                for (bx, o) in out.iter_mut().enumerate() {
                    let x0 = bx * 8;
                    let mut sum = 0i32;
                    for r in [r0, r1, r2, r3] {
                        let s = &r[x0..x0 + 8];
                        sum += (u16::from_le_bytes([s[0], s[1]]) >> shift) as i32
                            + (u16::from_le_bytes([s[2], s[3]]) >> shift) as i32
                            + (u16::from_le_bytes([s[4], s[5]]) >> shift) as i32
                            + (u16::from_le_bytes([s[6], s[7]]) >> shift) as i32;
                    }
                    *o = sum >> 4;
                }
            }
        } else {
            let span = lw * 4;
            for by in 0..lh {
                let y0 = by * 4;
                let r0 = &plane[y0 * stride..y0 * stride + span];
                let r1 = &plane[(y0 + 1) * stride..(y0 + 1) * stride + span];
                let r2 = &plane[(y0 + 2) * stride..(y0 + 2) * stride + span];
                let r3 = &plane[(y0 + 3) * stride..(y0 + 3) * stride + span];
                let out = &mut data[by * lw..(by + 1) * lw];
                box4x4_row_u8(r0, r1, r2, r3, out);
            }
        }
        LowRes { w: lw, h: lh, data }
    }

    /// The low-resolution luma of a `u16` plane, `stride` samples wide.
    pub fn of_u16_plane(plane: &[u16], stride: usize, width: usize, height: usize) -> Self {
        let (lw, lh) = (width / 4, height / 4);
        if lw == 0 || lh == 0 {
            return LowRes { w: lw, h: lh, data: Vec::new() };
        }
        let mut data = vec![0i32; lw * lh];
        for by in 0..lh {
            let y0 = by * 4;
            let r0 = &plane[y0 * stride..];
            let r1 = &plane[(y0 + 1) * stride..];
            let r2 = &plane[(y0 + 2) * stride..];
            let r3 = &plane[(y0 + 3) * stride..];
            let out = &mut data[by * lw..(by + 1) * lw];
            for (bx, o) in out.iter_mut().enumerate() {
                let x = bx * 4;
                let sum = r0[x] as i32 + r0[x + 1] as i32 + r0[x + 2] as i32 + r0[x + 3] as i32
                    + r1[x] as i32 + r1[x + 1] as i32 + r1[x + 2] as i32 + r1[x + 3] as i32
                    + r2[x] as i32 + r2[x + 1] as i32 + r2[x + 2] as i32 + r2[x + 3] as i32
                    + r3[x] as i32 + r3[x + 1] as i32 + r3[x + 2] as i32 + r3[x + 3] as i32;
                *o = sum >> 4;
            }
        }
        LowRes { w: lw, h: lh, data }
    }

    /// Mean absolute difference from `prev`, in 8-bit levels (0 when the sizes differ).
    pub fn mean_abs_diff(&self, prev: &LowRes) -> f64 {
        if prev.data.len() != self.data.len() || self.data.is_empty() {
            return 0.0;
        }
        self.data.iter().zip(&prev.data).map(|(a, b)| (a - b).abs() as i64).sum::<i64>() as f64 / self.data.len() as f64
    }
}

fn box4x4_row_u8(r0: &[u8], r1: &[u8], r2: &[u8], r3: &[u8], out: &mut [i32]) {
    let mut bx = 0;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64; each chunk reads 16 bytes from r0..r3 and writes 4 i32s to out.
        unsafe {
            use std::arch::x86_64::*;
            let zero = _mm_setzero_si128();
            let ones = _mm_set1_epi16(1);
            let blocks4 = out.len() & !3;
            while bx < blocks4 {
                let x = bx * 4;
                let v0 = _mm_loadu_si128(r0.as_ptr().add(x) as *const __m128i);
                let v1 = _mm_loadu_si128(r1.as_ptr().add(x) as *const __m128i);
                let v2 = _mm_loadu_si128(r2.as_ptr().add(x) as *const __m128i);
                let v3 = _mm_loadu_si128(r3.as_ptr().add(x) as *const __m128i);
                let lo01 = _mm_add_epi16(_mm_unpacklo_epi8(v0, zero), _mm_unpacklo_epi8(v1, zero));
                let lo23 = _mm_add_epi16(_mm_unpacklo_epi8(v2, zero), _mm_unpacklo_epi8(v3, zero));
                let hi01 = _mm_add_epi16(_mm_unpackhi_epi8(v0, zero), _mm_unpackhi_epi8(v1, zero));
                let hi23 = _mm_add_epi16(_mm_unpackhi_epi8(v2, zero), _mm_unpackhi_epi8(v3, zero));
                let p_lo = _mm_madd_epi16(_mm_add_epi16(lo01, lo23), ones);
                let p_hi = _mm_madd_epi16(_mm_add_epi16(hi01, hi23), ones);
                let even = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(p_lo), _mm_castsi128_ps(p_hi), 0b10_00_10_00));
                let odd = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(p_lo), _mm_castsi128_ps(p_hi), 0b11_01_11_01));
                let avg = _mm_srli_epi32(_mm_add_epi32(even, odd), 4);
                _mm_storeu_si128(out.as_mut_ptr().add(bx) as *mut __m128i, avg);
                bx += 4;
            }
        }
    }
    while bx < out.len() {
        let x = bx * 4;
        let sum = r0[x] as i32 + r0[x + 1] as i32 + r0[x + 2] as i32 + r0[x + 3] as i32
            + r1[x] as i32 + r1[x + 1] as i32 + r1[x + 2] as i32 + r1[x + 3] as i32
            + r2[x] as i32 + r2[x + 1] as i32 + r2[x + 2] as i32 + r2[x + 3] as i32
            + r3[x] as i32 + r3[x + 1] as i32 + r3[x + 2] as i32 + r3[x + 3] as i32;
        out[bx] = sum >> 4;
        bx += 1;
    }
}

/// How well `cur` is predicted from `prev` against from itself: the summed absolute error of its
/// 8x8 blocks, each moved up to 4 samples, from `prev` (inter), and from their own means (intra).
/// `inter` well above a fraction of `intra` means the picture starts a new scene.
pub fn change(prev: &LowRes, cur: &LowRes) -> (i64, i64) {
    change_threads(prev, cur, 1)
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sad8x8_sse2(c01: std::arch::x86_64::__m128i, c23: std::arch::x86_64::__m128i, c45: std::arch::x86_64::__m128i, c67: std::arch::x86_64::__m128i, prev_ptr: *const u8, lw: usize, best: i64) -> i64 {
    use std::arch::x86_64::*;
    let p0 = _mm_loadl_epi64(prev_ptr as *const __m128i);
    let p1 = _mm_loadl_epi64(prev_ptr.add(lw) as *const __m128i);
    let p2 = _mm_loadl_epi64(prev_ptr.add(lw * 2) as *const __m128i);
    let p3 = _mm_loadl_epi64(prev_ptr.add(lw * 3) as *const __m128i);
    let s03 = _mm_add_epi64(_mm_sad_epu8(c01, _mm_unpacklo_epi64(p0, p1)), _mm_sad_epu8(c23, _mm_unpacklo_epi64(p2, p3)));
    let part = _mm_cvtsi128_si64(_mm_add_epi64(s03, _mm_srli_si128::<8>(s03)));
    if part >= best {
        return part;
    }
    let p4 = _mm_loadl_epi64(prev_ptr.add(lw * 4) as *const __m128i);
    let p5 = _mm_loadl_epi64(prev_ptr.add(lw * 5) as *const __m128i);
    let p6 = _mm_loadl_epi64(prev_ptr.add(lw * 6) as *const __m128i);
    let p7 = _mm_loadl_epi64(prev_ptr.add(lw * 7) as *const __m128i);
    let s47 = _mm_add_epi64(_mm_sad_epu8(c45, _mm_unpacklo_epi64(p4, p5)), _mm_sad_epu8(c67, _mm_unpacklo_epi64(p6, p7)));
    part + _mm_cvtsi128_si64(_mm_add_epi64(s47, _mm_srli_si128::<8>(s47)))
}

fn block_row_u8(prev: &[u8], cur: &[u8], lw: usize, lh: usize, by: usize) -> (i64, i64) {
    let (mut inter, mut intra) = (0i64, 0i64);
    let oy_lo = by.saturating_sub(4);
    let oy_hi = (by + 4).min(lh - 8);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline on x86_64; every (ox, oy) has ox + 8 <= lw and oy + 8 <= lh.
    unsafe {
        use std::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let cur_base = cur.as_ptr();
        let prev_base = prev.as_ptr();
        for bx in (0..lw.saturating_sub(7)).step_by(8) {
            let cp = cur_base.add(by * lw + bx);
            let c01 = _mm_unpacklo_epi64(_mm_loadl_epi64(cp as *const __m128i), _mm_loadl_epi64(cp.add(lw) as *const __m128i));
            let c23 = _mm_unpacklo_epi64(_mm_loadl_epi64(cp.add(lw * 2) as *const __m128i), _mm_loadl_epi64(cp.add(lw * 3) as *const __m128i));
            let c45 = _mm_unpacklo_epi64(_mm_loadl_epi64(cp.add(lw * 4) as *const __m128i), _mm_loadl_epi64(cp.add(lw * 5) as *const __m128i));
            let c67 = _mm_unpacklo_epi64(_mm_loadl_epi64(cp.add(lw * 6) as *const __m128i), _mm_loadl_epi64(cp.add(lw * 7) as *const __m128i));
            let sum_v = _mm_add_epi64(
                _mm_add_epi64(_mm_sad_epu8(c01, zero), _mm_sad_epu8(c23, zero)),
                _mm_add_epi64(_mm_sad_epu8(c45, zero), _mm_sad_epu8(c67, zero)),
            );
            let mean = (_mm_cvtsi128_si64(_mm_add_epi64(sum_v, _mm_srli_si128::<8>(sum_v))) >> 6) as u8;
            let vmean = _mm_set1_epi8(mean as i8);
            let intra_v = _mm_add_epi64(
                _mm_add_epi64(_mm_sad_epu8(c01, vmean), _mm_sad_epu8(c23, vmean)),
                _mm_add_epi64(_mm_sad_epu8(c45, vmean), _mm_sad_epu8(c67, vmean)),
            );
            intra += _mm_cvtsi128_si64(_mm_add_epi64(intra_v, _mm_srli_si128::<8>(intra_v)));

            let mut best = sad8x8_sse2(c01, c23, c45, c67, prev_base.add(by * lw + bx), lw, i64::MAX);
            if best > 0 {
                let ox_lo = bx.saturating_sub(4);
                let ox_hi = (bx + 4).min(lw - 8);
                'search: for oy in oy_lo..=oy_hi {
                    let row_ptr = prev_base.add(oy * lw);
                    for ox in ox_lo..=ox_hi {
                        if ox == bx && oy == by {
                            continue;
                        }
                        let sad = sad8x8_sse2(c01, c23, c45, c67, row_ptr.add(ox), lw, best);
                        if sad < best {
                            best = sad;
                            if best == 0 {
                                break 'search;
                            }
                        }
                    }
                }
            }
            inter += best;
        }
        (inter, intra)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for bx in (0..lw.saturating_sub(7)).step_by(8) {
            let mut blk = [[0u8; 8]; 8];
            let mut sum = 0u32;
            for (r, dst) in blk.iter_mut().enumerate() {
                let src = &cur[(by + r) * lw + bx..(by + r) * lw + bx + 8];
                dst.copy_from_slice(src);
                for &v in dst.iter() {
                    sum += v as u32;
                }
            }
            let mean = (sum >> 6) as u8;
            for row in &blk {
                for &v in row {
                    intra += v.abs_diff(mean) as i64;
                }
            }
            let sad_at = |ox: usize, oy: usize, ceiling: i64| -> i64 {
                let mut sad = 0i64;
                for (r, brow) in blk.iter().enumerate() {
                    let prow = &prev[(oy + r) * lw + ox..(oy + r) * lw + ox + 8];
                    for c in 0..8 {
                        sad += brow[c].abs_diff(prow[c]) as i64;
                    }
                    if sad >= ceiling {
                        break;
                    }
                }
                sad
            };
            let mut best = sad_at(bx, by, i64::MAX);
            if best > 0 {
                let ox_lo = bx.saturating_sub(4);
                let ox_hi = (bx + 4).min(lw - 8);
                'search: for oy in oy_lo..=oy_hi {
                    for ox in ox_lo..=ox_hi {
                        if ox == bx && oy == by {
                            continue;
                        }
                        let sad = sad_at(ox, oy, best);
                        if sad < best {
                            best = sad;
                            if best == 0 {
                                break 'search;
                            }
                        }
                    }
                }
            }
            inter += best;
        }
        (inter, intra)
    }
}

fn block_row_i32(prev: &[i32], cur: &[i32], lw: usize, lh: usize, by: usize) -> (i64, i64) {
    let (mut inter, mut intra) = (0i64, 0i64);
    let oy_lo = by.saturating_sub(4);
    let oy_hi = (by + 4).min(lh - 8);
    for bx in (0..lw.saturating_sub(7)).step_by(8) {
        let mut blk = [[0i32; 8]; 8];
        let mut sum = 0i32;
        for (r, dst) in blk.iter_mut().enumerate() {
            let src = &cur[(by + r) * lw + bx..(by + r) * lw + bx + 8];
            dst.copy_from_slice(src);
            for &v in dst.iter() {
                sum += v;
            }
        }
        let mean = sum / 64;
        for row in &blk {
            for &v in row {
                intra += (v - mean).abs() as i64;
            }
        }
        let sad_at = |ox: usize, oy: usize, ceiling: i64| -> i64 {
            let mut sad = 0i64;
            for (r, brow) in blk.iter().enumerate() {
                let prow = &prev[(oy + r) * lw + ox..(oy + r) * lw + ox + 8];
                for c in 0..8 {
                    sad += (brow[c] - prow[c]).abs() as i64;
                }
                if sad >= ceiling {
                    break;
                }
            }
            sad
        };
        let mut best = sad_at(bx, by, i64::MAX);
        if best > 0 {
            let ox_lo = bx.saturating_sub(4);
            let ox_hi = (bx + 4).min(lw - 8);
            'search: for oy in oy_lo..=oy_hi {
                for ox in ox_lo..=ox_hi {
                    if ox == bx && oy == by {
                        continue;
                    }
                    let sad = sad_at(ox, oy, best);
                    if sad < best {
                        best = sad;
                        if best == 0 {
                            break 'search;
                        }
                    }
                }
            }
        }
        inter += best;
    }
    (inter, intra)
}

/// [`change`] with the rows of blocks shared among up to `threads` threads: the same numbers.
pub fn change_threads(prev: &LowRes, cur: &LowRes, threads: usize) -> (i64, i64) {
    let (lw, lh) = (cur.w, cur.h);
    let (cur, prev) = (&cur.data, &prev.data);
    if prev.len() != cur.len() {
        return (1, 0);
    }
    if lw < 8 || lh < 8 {
        return (0, 0);
    }
    let rows: Vec<usize> = (0..lh.saturating_sub(7)).step_by(8).collect();
    let t = threads.clamp(1, rows.len().max(1));
    let fits_u8 = ((prev.iter().fold(0i32, |a, &v| a | v) | cur.iter().fold(0i32, |a, &v| a | v)) & !0xff) == 0;
    if fits_u8 {
        let prev_u8: Vec<u8> = prev.iter().map(|&v| v as u8).collect();
        let cur_u8: Vec<u8> = cur.iter().map(|&v| v as u8).collect();
        let sum = |rows: &[usize]| rows.iter().map(|&by| block_row_u8(&prev_u8, &cur_u8, lw, lh, by)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if t == 1 {
            return sum(&rows);
        }
        let per = rows.len().div_ceil(t);
        return crate::pool::map(rows.chunks(per).count(), |k| sum(&rows[k * per..((k + 1) * per).min(rows.len())]))
            .into_iter()
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    }
    let sum = |rows: &[usize]| rows.iter().map(|&by| block_row_i32(prev, cur, lw, lh, by)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if t == 1 {
        return sum(&rows);
    }
    let per = rows.len().div_ceil(t);
    crate::pool::map(rows.chunks(per).count(), |k| sum(&rows[k * per..((k + 1) * per).min(rows.len())]))
        .into_iter()
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// [`change`] as one number: inter over intra, so 0 is a still picture and above [`SCENE_CUT`] a cut.
pub fn change_score(prev: &LowRes, cur: &LowRes) -> f64 {
    let threads = if cur.w.saturating_mul(cur.h) >= 64 * 64 { crate::pool::threads().min(8) } else { 1 };
    let (inter, intra) = change_threads(prev, cur, threads);
    inter as f64 / intra.max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_change(prev: &LowRes, cur: &LowRes) -> (i64, i64) {
        let (lw, lh) = (cur.w, cur.h);
        let (mut inter, mut intra) = (0i64, 0i64);
        for by in (0..lh.saturating_sub(7)).step_by(8) {
            for bx in (0..lw.saturating_sub(7)).step_by(8) {
                let at = |x: usize, y: usize| cur.data[(by + y) * lw + bx + x];
                let mean = (0..64).map(|k| at(k % 8, k / 8)).sum::<i32>() / 64;
                intra += (0..64).map(|k| (at(k % 8, k / 8) - mean).abs() as i64).sum::<i64>();
                let mut best = i64::MAX;
                for dy in -4i32..=4 {
                    for dx in -4i32..=4 {
                        let (ox, oy) = (bx as i32 + dx, by as i32 + dy);
                        if ox < 0 || oy < 0 || ox as usize + 8 > lw || oy as usize + 8 > lh {
                            continue;
                        }
                        let sad = (0..64).map(|k| (at(k % 8, k / 8) - prev.data[(oy as usize + k / 8) * lw + ox as usize + k % 8]).abs() as i64).sum::<i64>();
                        best = best.min(sad);
                    }
                }
                inter += best;
            }
        }
        (inter, intra)
    }

    #[test]
    fn of_plane_matches_scalar_box_average() {
        for (w, h, stride) in [(36, 20, 40), (76, 48, 76), (3, 12, 8)] {
            let plane: Vec<u8> = (0..h * stride).map(|i| ((i * 73 + 19) % 256) as u8).collect();
            let got = LowRes::of_plane(&plane, stride, 1, 0, w, h);
            let want = LowRes::new(w / 4, h / 4, |x, y| plane[y * stride + x] as i32);
            assert_eq!((got.w, got.h, got.data), (want.w, want.h, want.data));

            let plane16: Vec<u8> = (0..h * stride).flat_map(|i| (((i * 251 + 7) % 1024) as u16).to_le_bytes()).collect();
            let got16 = LowRes::of_plane(&plane16, stride, 2, 2, w, h);
            let want16 = LowRes::new(w / 4, h / 4, |x, y| {
                let o = (y * stride + x) * 2;
                (u16::from_le_bytes([plane16[o], plane16[o + 1]]) >> 2) as i32
            });
            assert_eq!((got16.w, got16.h, got16.data), (want16.w, want16.h, want16.data));
        }
    }

    #[test]
    fn change_fast_paths_are_bit_exact() {
        let (w, h) = (75, 51);
        let mk = |seed: usize, bias: i32| LowRes {
            w,
            h,
            data: (0..w * h).map(|i| ((i.wrapping_mul(seed) >> 5) % 256) as i32 + bias).collect(),
        };
        for bias in [0, -50, 300] {
            let a = mk(1103515245, bias);
            let b = mk(1664525, bias);
            let want = reference_change(&a, &b);
            assert_eq!(change_threads(&a, &b, 1), want, "bias={bias} threads=1");
            assert_eq!(change_threads(&a, &b, 4), want, "bias={bias} threads=4");
        }
    }
}
