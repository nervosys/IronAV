//! VP9 intra predictors, a bit-exact port of FFmpeg's vp9dsp_template.c.

pub const VERT_PRED: u8 = 0;
pub const HOR_PRED: u8 = 1;
pub const DC_PRED: u8 = 2;
pub const DIAG_DOWN_LEFT_PRED: u8 = 3;
pub const DIAG_DOWN_RIGHT_PRED: u8 = 4;
pub const VERT_RIGHT_PRED: u8 = 5;
pub const HOR_DOWN_PRED: u8 = 6;
pub const VERT_LEFT_PRED: u8 = 7;
pub const HOR_UP_PRED: u8 = 8;
pub const TM_VP8_PRED: u8 = 9;
pub const LEFT_DC_PRED: u8 = 10;
pub const TOP_DC_PRED: u8 = 11;
pub const DC_128_PRED: u8 = 12;
pub const DC_127_PRED: u8 = 13;
pub const DC_129_PRED: u8 = 14;

const MAX_N: usize = 32;

#[inline]
fn avg2(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

#[inline]
fn avg3(a: i32, b: i32, c: i32) -> i32 {
    (a + 2 * b + c + 2) >> 2
}

/// Predicts an n*n block (n = 4 << log2m4, log2m4 in 0..=3) into `dst` (row stride `stride`,
/// starting at dst[0]). `top` holds 2*n+1 samples: top[0] is the top-left sample, top[1..=n] the
/// samples above, top[n+1..=2n] the above-right samples. `left` holds n samples, top to bottom.
pub fn predict(
    mode: u8,
    log2m4: usize,
    dst: &mut [u16],
    stride: usize,
    top: &[u16],
    left: &[u16],
    bd: u32,
) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    predict_with(mode, log2m4, dst, stride, top, left, bd, has_avx2);
}

#[allow(clippy::too_many_arguments)]
pub fn predict_with(
    mode: u8,
    log2m4: usize,
    dst: &mut [u16],
    stride: usize,
    top: &[u16],
    left: &[u16],
    bd: u32,
    has_avx2: bool,
) {
    assert!(log2m4 <= 3 && (8..=12).contains(&bd));
    let n = 4usize << log2m4;
    assert!(top.len() > 2 * n && left.len() >= n);

    let max = (1i32 << bd) - 1;
    let base = 128i32 << (bd - 8);
    let ni = n as i32;
    let shift = log2m4 as i32 + 3;

    // Fast paths for the dominant modes: avoid copying top/left into i32 scratch arrays.
    match mode {
        VERT_PRED => {
            let src = &top[1..=n];
            for y in 0..n {
                dst[y * stride..y * stride + n].copy_from_slice(src);
            }
            return;
        }
        HOR_PRED => {
            for y in 0..n {
                dst[y * stride..y * stride + n].fill(left[y]);
            }
            return;
        }
        DC_PRED => {
            let mut sum = 0i32;
            for i in 0..n {
                sum += left[i] as i32 + top[1 + i] as i32;
            }
            fill(dst, stride, n, (sum + ni) >> shift);
            return;
        }
        LEFT_DC_PRED => {
            let sum: i32 = left[..n].iter().map(|&v| v as i32).sum();
            fill(dst, stride, n, (sum + ni / 2) >> (shift - 1));
            return;
        }
        TOP_DC_PRED => {
            let sum: i32 = top[1..=n].iter().map(|&v| v as i32).sum();
            fill(dst, stride, n, (sum + ni / 2) >> (shift - 1));
            return;
        }
        DC_128_PRED => {
            fill(dst, stride, n, base);
            return;
        }
        DC_127_PRED => {
            fill(dst, stride, n, base - 1);
            return;
        }
        DC_129_PRED => {
            fill(dst, stride, n, base + 1);
            return;
        }
        TM_VP8_PRED => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && n >= 8 && dst.len() >= (n - 1) * stride + n {
                // SAFETY: AVX2 checked above; bounds of dst, top[..=n], left[..n] checked above.
                unsafe { tm_avx2(dst, stride, n, top, left, max as i16) };
                return;
            }
            let _ = has_avx2;
            let tl = top[0] as i32;
            let trow = &top[1..=n];
            for y in 0..n {
                let l = left[y] as i32 - tl;
                let drow = &mut dst[y * stride..y * stride + n];
                for x in 0..n {
                    drow[x] = (trow[x] as i32 + l).clamp(0, max) as u16;
                }
            }
            return;
        }
        _ => {}
    }

    // tb[0] = top-left, tb[1 + i] = above sample i.
    let mut tb = [0i32; 2 * MAX_N + 1];
    for (d, &s) in tb.iter_mut().zip(&top[..2 * n + 1]) {
        *d = s as i32;
    }
    // lf uses FFmpeg's edge order: lf[i] is row n-1-i. HOR_UP reads the edge in row order.
    let mut lf = [0i32; MAX_N];
    for i in 0..n {
        let s = if mode == HOR_UP_PRED { left[i] } else { left[n - 1 - i] };
        lf[i] = s as i32;
    }

    match mode {
        DIAG_DOWN_LEFT_PRED => {
            if n == 4 {
                diag_dl4(dst, stride, &tb)
            } else {
                diag_dl(dst, stride, n, &tb)
            }
        }
        DIAG_DOWN_RIGHT_PRED => {
            if n == 4 {
                diag_dr4(dst, stride, &tb, &lf)
            } else {
                diag_dr(dst, stride, n, &tb, &lf)
            }
        }
        VERT_RIGHT_PRED => {
            if n == 4 {
                vert_right4(dst, stride, &tb, &lf)
            } else {
                vert_right(dst, stride, n, &tb, &lf)
            }
        }
        HOR_DOWN_PRED => {
            if n == 4 {
                hor_down4(dst, stride, &tb, &lf)
            } else {
                hor_down(dst, stride, n, &tb, &lf)
            }
        }
        VERT_LEFT_PRED => {
            if n == 4 {
                vert_left4(dst, stride, &tb)
            } else {
                vert_left(dst, stride, n, &tb)
            }
        }
        HOR_UP_PRED => hor_up(dst, stride, n, &lf),
        _ => panic!("invalid VP9 intra mode {mode}"),
    }
}

fn fill(dst: &mut [u16], s: usize, n: usize, v: i32) {
    for y in 0..n {
        dst[y * s..y * s + n].fill(v as u16);
    }
}

#[inline]
fn fill_u8(dst: &mut [u8], s: usize, n: usize, v: u8) {
    for y in 0..n {
        dst[y * s..y * s + n].fill(v);
    }
}

/// Native 8-bit intra prediction directly into a `u8` plane.
#[allow(clippy::too_many_arguments)]
pub fn predict_u8_with(
    mode: u8,
    log2m4: usize,
    dst: &mut [u8],
    stride: usize,
    top: &[u8],
    left: &[u8],
    has_avx2: bool,
) {
    debug_assert!(log2m4 <= 3);
    let n = 4usize << log2m4;
    debug_assert!(top.len() > 2 * n && left.len() >= n);
    let ni = n as i32;
    let shift = log2m4 as i32 + 3;

    match mode {
        VERT_PRED => {
            let src = &top[1..=n];
            for y in 0..n {
                dst[y * stride..y * stride + n].copy_from_slice(src);
            }
            return;
        }
        HOR_PRED => {
            for y in 0..n {
                dst[y * stride..y * stride + n].fill(left[y]);
            }
            return;
        }
        DC_PRED => {
            let mut sum = 0i32;
            for i in 0..n {
                sum += left[i] as i32 + top[1 + i] as i32;
            }
            fill_u8(dst, stride, n, ((sum + ni) >> shift) as u8);
            return;
        }
        LEFT_DC_PRED => {
            let sum: i32 = left[..n].iter().map(|&v| v as i32).sum();
            fill_u8(dst, stride, n, ((sum + ni / 2) >> (shift - 1)) as u8);
            return;
        }
        TOP_DC_PRED => {
            let sum: i32 = top[1..=n].iter().map(|&v| v as i32).sum();
            fill_u8(dst, stride, n, ((sum + ni / 2) >> (shift - 1)) as u8);
            return;
        }
        DC_128_PRED => {
            fill_u8(dst, stride, n, 128);
            return;
        }
        DC_127_PRED => {
            fill_u8(dst, stride, n, 127);
            return;
        }
        DC_129_PRED => {
            fill_u8(dst, stride, n, 129);
            return;
        }
        TM_VP8_PRED => {
            #[cfg(target_arch = "x86_64")]
            if n >= 8 && dst.len() >= (n - 1) * stride + n {
                if has_avx2 && n >= 16 {
                    // SAFETY: AVX2 checked above; bounds checked above.
                    unsafe { tm_u8_avx2(dst, stride, n, top, left) };
                    return;
                }
                if n == 8 {
                    // SAFETY: SSE2 is baseline on x86_64; bounds checked above.
                    unsafe { tm_u8_sse2_8(dst, stride, top, left) };
                    return;
                }
            }
            let _ = has_avx2;
            let tl = top[0] as i32;
            let trow = &top[1..=n];
            for y in 0..n {
                let l = left[y] as i32 - tl;
                let drow = &mut dst[y * stride..y * stride + n];
                for x in 0..n {
                    drow[x] = (trow[x] as i32 + l).clamp(0, 255) as u8;
                }
            }
            return;
        }
        _ => {}
    }

    let mut top16 = [0u16; 2 * MAX_N + 1];
    for (d, &s) in top16[..2 * n + 1].iter_mut().zip(&top[..2 * n + 1]) {
        *d = s as u16;
    }
    let mut left16 = [0u16; MAX_N];
    for (d, &s) in left16[..n].iter_mut().zip(&left[..n]) {
        *d = s as u16;
    }
    let mut tmp = [0u16; MAX_N * MAX_N];
    predict_with(mode, log2m4, &mut tmp[..n * n], n, &top16, &left16, 8, false);
    for y in 0..n {
        let drow = &mut dst[y * stride..y * stride + n];
        let srow = &tmp[y * n..y * n + n];
        for x in 0..n {
            drow[x] = srow[x] as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn tm_u8_sse2_8(dst: &mut [u8], stride: usize, top: &[u8], left: &[u8]) {
    use std::arch::x86_64::*;
    let tl = top[0] as i16;
    let zero = _mm_setzero_si128();
    let vt = _mm_unpacklo_epi8(_mm_loadl_epi64(top.as_ptr().add(1).cast()), zero);
    let dp = dst.as_mut_ptr();
    for y in 0..8 {
        let vl = _mm_set1_epi16((left[y] as i16).wrapping_sub(tl));
        let sum = _mm_add_epi16(vt, vl);
        _mm_storel_epi64(dp.add(y * stride).cast(), _mm_packus_epi16(sum, sum));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tm_u8_avx2(dst: &mut [u8], stride: usize, n: usize, top: &[u8], left: &[u8]) {
    use std::arch::x86_64::*;
    let tl = top[0] as i16;
    let tp = top.as_ptr().add(1);
    let dp = dst.as_mut_ptr();
    if n == 16 {
        let vt = _mm256_cvtepu8_epi16(_mm_loadu_si128(tp.cast()));
        for y in 0..16 {
            let vl = _mm256_set1_epi16((left[y] as i16).wrapping_sub(tl));
            let s = _mm256_add_epi16(vt, vl);
            let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s, s));
            _mm_storeu_si128(dp.add(y * stride).cast(), _mm256_castsi256_si128(p));
        }
    } else {
        // n == 32
        let vt0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(tp.cast()));
        let vt1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(tp.add(16).cast()));
        for y in 0..32 {
            let vl = _mm256_set1_epi16((left[y] as i16).wrapping_sub(tl));
            let s0 = _mm256_add_epi16(vt0, vl);
            let s1 = _mm256_add_epi16(vt1, vl);
            let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s0, s1));
            _mm256_storeu_si256(dp.add(y * stride).cast(), p);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tm_avx2(dst: &mut [u16], stride: usize, n: usize, top: &[u16], left: &[u16], maxv: i16) {
    use std::arch::x86_64::*;
    let tl = top[0] as i16;
    let tp = top.as_ptr().add(1);
    let dp = dst.as_mut_ptr();
    if n == 8 {
        let vt = _mm_loadu_si128(tp.cast());
        let zero = _mm_setzero_si128();
        let vmax = _mm_set1_epi16(maxv);
        for y in 0..8 {
            let vl = _mm_set1_epi16((left[y] as i16).wrapping_sub(tl));
            let res = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(vt, vl), zero), vmax);
            _mm_storeu_si128(dp.add(y * stride).cast(), res);
        }
        return;
    }
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi16(maxv);
    if n == 16 {
        let vt = _mm256_loadu_si256(tp.cast());
        for y in 0..16 {
            let vl = _mm256_set1_epi16((left[y] as i16).wrapping_sub(tl));
            let res = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(vt, vl), zero), vmax);
            _mm256_storeu_si256(dp.add(y * stride).cast(), res);
        }
    } else {
        // n == 32
        let vt0 = _mm256_loadu_si256(tp.cast());
        let vt1 = _mm256_loadu_si256(tp.add(16).cast());
        for y in 0..32 {
            let vl = _mm256_set1_epi16((left[y] as i16).wrapping_sub(tl));
            let r0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(vt0, vl), zero), vmax);
            let r1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(vt1, vl), zero), vmax);
            let rp = dp.add(y * stride);
            _mm256_storeu_si256(rp.cast(), r0);
            _mm256_storeu_si256(rp.add(16).cast(), r1);
        }
    }
}

fn vert(dst: &mut [u16], s: usize, n: usize, tb: &[i32; 65]) {
    for y in 0..n {
        for x in 0..n {
            dst[y * s + x] = tb[x + 1] as u16;
        }
    }
}

fn hor(dst: &mut [u16], s: usize, n: usize, lf: &[i32; MAX_N]) {
    for y in 0..n {
        let v = lf[n - 1 - y] as u16;
        dst[y * s..y * s + n].fill(v);
    }
}

fn tm(dst: &mut [u16], s: usize, n: usize, tb: &[i32; 65], lf: &[i32; MAX_N], tl: i32, max: i32) {
    for y in 0..n {
        let l = lf[n - 1 - y] - tl;
        for x in 0..n {
            dst[y * s + x] = (tb[x + 1] + l).clamp(0, max) as u16;
        }
    }
}

fn diag_dl4(dst: &mut [u16], s: usize, tb: &[i32; 65]) {
    let a = |i: usize| tb[i + 1];
    let mut p = |xy: &[(usize, usize)], v: i32| {
        for &(x, y) in xy {
            dst[y * s + x] = v as u16;
        }
    };
    p(&[(0, 0)], avg3(a(0), a(1), a(2)));
    p(&[(1, 0), (0, 1)], avg3(a(1), a(2), a(3)));
    p(&[(2, 0), (1, 1), (0, 2)], avg3(a(2), a(3), a(4)));
    p(&[(3, 0), (2, 1), (1, 2), (0, 3)], avg3(a(3), a(4), a(5)));
    p(&[(3, 1), (2, 2), (1, 3)], avg3(a(4), a(5), a(6)));
    p(&[(3, 2), (2, 3)], avg3(a(5), a(6), a(7)));
    p(&[(3, 3)], a(7)); // not avg3: differs from VP8
}

fn diag_dl(dst: &mut [u16], s: usize, n: usize, tb: &[i32; 65]) {
    let mut v = [0i32; MAX_N];
    for i in 0..n - 2 {
        v[i] = avg3(tb[i + 1], tb[i + 2], tb[i + 3]);
    }
    v[n - 2] = (tb[n - 1] + 3 * tb[n] + 2) >> 2;
    for j in 0..n {
        for x in 0..n {
            let val = if x < n - 1 - j { v[j + x] } else { tb[n] };
            dst[j * s + x] = val as u16;
        }
    }
}

fn diag_dr4(dst: &mut [u16], s: usize, tb: &[i32; 65], lf: &[i32; MAX_N]) {
    let (l0, l1, l2, l3) = (lf[3], lf[2], lf[1], lf[0]);
    let (tl, a0, a1, a2, a3) = (tb[0], tb[1], tb[2], tb[3], tb[4]);
    let mut p = |xy: &[(usize, usize)], v: i32| {
        for &(x, y) in xy {
            dst[y * s + x] = v as u16;
        }
    };
    p(&[(0, 3)], avg3(l1, l2, l3));
    p(&[(0, 2), (1, 3)], avg3(l0, l1, l2));
    p(&[(0, 1), (1, 2), (2, 3)], avg3(tl, l0, l1));
    p(&[(0, 0), (1, 1), (2, 2), (3, 3)], avg3(l0, tl, a0));
    p(&[(1, 0), (2, 1), (3, 2)], avg3(tl, a0, a1));
    p(&[(2, 0), (3, 1)], avg3(a0, a1, a2));
    p(&[(3, 0)], avg3(a1, a2, a3));
}

fn diag_dr(dst: &mut [u16], s: usize, n: usize, tb: &[i32; 65], lf: &[i32; MAX_N]) {
    let tl = tb[0];
    let mut v = [0i32; 2 * MAX_N];
    for i in 0..n - 2 {
        v[i] = avg3(lf[i], lf[i + 1], lf[i + 2]);
        v[n + 1 + i] = avg3(tb[i + 1], tb[i + 2], tb[i + 3]);
    }
    v[n - 2] = avg3(lf[n - 2], lf[n - 1], tl);
    v[n - 1] = avg3(lf[n - 1], tl, tb[1]);
    v[n] = avg3(tl, tb[1], tb[2]);
    for j in 0..n {
        for x in 0..n {
            dst[j * s + x] = v[n - 1 - j + x] as u16;
        }
    }
}

fn vert_right4(dst: &mut [u16], s: usize, tb: &[i32; 65], lf: &[i32; MAX_N]) {
    let (l0, l1, l2) = (lf[3], lf[2], lf[1]);
    let (tl, a0, a1, a2, a3) = (tb[0], tb[1], tb[2], tb[3], tb[4]);
    let mut p = |xy: &[(usize, usize)], v: i32| {
        for &(x, y) in xy {
            dst[y * s + x] = v as u16;
        }
    };
    p(&[(0, 3)], avg3(l0, l1, l2));
    p(&[(0, 2)], avg3(tl, l0, l1));
    p(&[(0, 0), (1, 2)], avg2(tl, a0));
    p(&[(0, 1), (1, 3)], avg3(l0, tl, a0));
    p(&[(1, 0), (2, 2)], avg2(a0, a1));
    p(&[(1, 1), (2, 3)], avg3(tl, a0, a1));
    p(&[(2, 0), (3, 2)], avg2(a1, a2));
    p(&[(2, 1), (3, 3)], avg3(a0, a1, a2));
    p(&[(3, 0)], avg2(a2, a3));
    p(&[(3, 1)], avg3(a1, a2, a3));
}

fn vert_right(dst: &mut [u16], s: usize, n: usize, tb: &[i32; 65], lf: &[i32; MAX_N]) {
    let half = n / 2;
    let tl = tb[0];
    let mut ve = [0i32; 48];
    let mut vo = [0i32; 48];
    for i in 0..half - 2 {
        vo[i] = avg3(lf[2 * i + 1], lf[2 * i + 2], lf[2 * i + 3]);
        ve[i] = avg3(lf[2 * i + 2], lf[2 * i + 3], lf[2 * i + 4]);
    }
    vo[half - 2] = avg3(lf[n - 3], lf[n - 2], lf[n - 1]);
    ve[half - 2] = avg3(lf[n - 2], lf[n - 1], tl);
    ve[half - 1] = avg2(tl, tb[1]);
    vo[half - 1] = avg3(lf[n - 1], tl, tb[1]);
    for i in 0..n - 1 {
        ve[half + i] = avg2(tb[i + 1], tb[i + 2]);
        vo[half + i] = avg3(tb[i], tb[i + 1], tb[i + 2]);
    }
    for j in 0..half {
        for x in 0..n {
            dst[2 * j * s + x] = ve[half - 1 - j + x] as u16;
            dst[(2 * j + 1) * s + x] = vo[half - 1 - j + x] as u16;
        }
    }
}

fn hor_down4(dst: &mut [u16], s: usize, tb: &[i32; 65], lf: &[i32; MAX_N]) {
    let (l0, l1, l2, l3) = (lf[3], lf[2], lf[1], lf[0]);
    let (tl, a0, a1, a2) = (tb[0], tb[1], tb[2], tb[3]);
    let mut p = |xy: &[(usize, usize)], v: i32| {
        for &(x, y) in xy {
            dst[y * s + x] = v as u16;
        }
    };
    p(&[(2, 0)], avg3(tl, a0, a1));
    p(&[(3, 0)], avg3(a0, a1, a2));
    p(&[(0, 0), (2, 1)], avg2(tl, l0));
    p(&[(1, 0), (3, 1)], avg3(a0, tl, l0));
    p(&[(0, 1), (2, 2)], avg2(l0, l1));
    p(&[(1, 1), (3, 2)], avg3(tl, l0, l1));
    p(&[(0, 2), (2, 3)], avg2(l1, l2));
    p(&[(1, 2), (3, 3)], avg3(l0, l1, l2));
    p(&[(0, 3)], avg2(l2, l3));
    p(&[(1, 3)], avg3(l1, l2, l3));
}

fn hor_down(dst: &mut [u16], s: usize, n: usize, tb: &[i32; 65], lf: &[i32; MAX_N]) {
    let tl = tb[0];
    let mut v = [0i32; 3 * MAX_N];
    for i in 0..n - 2 {
        v[2 * i] = avg2(lf[i + 1], lf[i]);
        v[2 * i + 1] = avg3(lf[i], lf[i + 1], lf[i + 2]);
        v[2 * n + i] = avg3(tb[i], tb[i + 1], tb[i + 2]);
    }
    v[2 * n - 2] = avg2(tl, lf[n - 1]);
    v[2 * n - 4] = avg2(lf[n - 1], lf[n - 2]);
    v[2 * n - 1] = avg3(tb[1], tl, lf[n - 1]);
    v[2 * n - 3] = avg3(tl, lf[n - 1], lf[n - 2]);
    for j in 0..n {
        for x in 0..n {
            dst[j * s + x] = v[2 * n - 2 - 2 * j + x] as u16;
        }
    }
}

fn vert_left4(dst: &mut [u16], s: usize, tb: &[i32; 65]) {
    let a = |i: usize| tb[i + 1];
    let mut p = |xy: &[(usize, usize)], v: i32| {
        for &(x, y) in xy {
            dst[y * s + x] = v as u16;
        }
    };
    p(&[(0, 0)], avg2(a(0), a(1)));
    p(&[(0, 1)], avg3(a(0), a(1), a(2)));
    p(&[(1, 0), (0, 2)], avg2(a(1), a(2)));
    p(&[(1, 1), (0, 3)], avg3(a(1), a(2), a(3)));
    p(&[(2, 0), (1, 2)], avg2(a(2), a(3)));
    p(&[(2, 1), (1, 3)], avg3(a(2), a(3), a(4)));
    p(&[(3, 0), (2, 2)], avg2(a(3), a(4)));
    p(&[(3, 1), (2, 3)], avg3(a(3), a(4), a(5)));
    p(&[(3, 2)], avg2(a(4), a(5)));
    p(&[(3, 3)], avg3(a(4), a(5), a(6)));
}

fn vert_left(dst: &mut [u16], s: usize, n: usize, tb: &[i32; 65]) {
    let mut ve = [0i32; MAX_N];
    let mut vo = [0i32; MAX_N];
    for i in 0..n - 2 {
        ve[i] = avg2(tb[i + 1], tb[i + 2]);
        vo[i] = avg3(tb[i + 1], tb[i + 2], tb[i + 3]);
    }
    ve[n - 2] = avg2(tb[n - 1], tb[n]);
    vo[n - 2] = (tb[n - 1] + 3 * tb[n] + 2) >> 2;
    let last = tb[n];
    for j in 0..n / 2 {
        for x in 0..n {
            let (e, o) = if x < n - 1 - j { (ve[j + x], vo[j + x]) } else { (last, last) };
            dst[2 * j * s + x] = e as u16;
            dst[(2 * j + 1) * s + x] = o as u16;
        }
    }
}

fn hor_up(dst: &mut [u16], s: usize, n: usize, lf: &[i32; MAX_N]) {
    let mut v = [0i32; 2 * MAX_N];
    for i in 0..n - 2 {
        v[2 * i] = avg2(lf[i], lf[i + 1]);
        v[2 * i + 1] = avg3(lf[i], lf[i + 1], lf[i + 2]);
    }
    v[2 * n - 4] = avg2(lf[n - 2], lf[n - 1]);
    v[2 * n - 3] = avg3(lf[n - 2], lf[n - 1], lf[n - 1]);
    let last = lf[n - 1];
    for j in 0..n {
        let cnt = if j < n / 2 { n } else { 2 * n - 2 - 2 * j };
        for x in 0..cnt {
            dst[j * s + x] = v[2 * j + x] as u16;
        }
        for x in cnt..n {
            dst[j * s + x] = last as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(mode: u8, log2m4: usize, top: &[u16], left: &[u16], bd: u32) -> Vec<u16> {
        let n = 4 << log2m4;
        let mut dst = vec![0u16; n * n];
        predict(mode, log2m4, &mut dst, n, top, left, bd);
        dst
    }

    #[test]
    fn dc_of_constant_edges_is_constant() {
        for log2 in 0..4 {
            let n = 4 << log2;
            let top = vec![100u16; 2 * n + 1];
            let left = vec![100u16; n];
            assert!(run(DC_PRED, log2, &top, &left, 8).iter().all(|&v| v == 100));
            assert!(run(LEFT_DC_PRED, log2, &top, &left, 8).iter().all(|&v| v == 100));
            assert!(run(TOP_DC_PRED, log2, &top, &left, 8).iter().all(|&v| v == 100));
        }
    }

    #[test]
    fn vertical_copies_top() {
        for log2 in 0..4 {
            let n = 4 << log2;
            let mut top = vec![0u16; 2 * n + 1];
            for i in 0..n {
                top[i + 1] = 10 + i as u16;
            }
            let left = vec![0u16; n];
            let d = run(VERT_PRED, log2, &top, &left, 8);
            for y in 0..n {
                assert_eq!(&d[y * n..y * n + n], &top[1..=n]);
            }
        }
    }

    #[test]
    fn horizontal_uses_left_top_to_bottom() {
        let n = 4;
        let top = vec![0u16; 2 * n + 1];
        let left = [10u16, 20, 30, 40];
        let d = run(HOR_PRED, 0, &top, &left, 8);
        for y in 0..n {
            assert!(d[y * n..y * n + n].iter().all(|&v| v == left[y]));
        }
    }

    #[test]
    fn tm_constant_edges() {
        for log2 in 0..4 {
            let n = 4 << log2;
            let mut top = vec![50u16; 2 * n + 1];
            top[0] = 40; // top-left
            let left = vec![60u16; n];
            assert!(run(TM_VP8_PRED, log2, &top, &left, 8).iter().all(|&v| v == 70));
        }
        // Clipping to the bit depth maximum.
        let mut top = vec![200u16; 9];
        top[0] = 0;
        let left = vec![200u16; 4];
        assert!(run(TM_VP8_PRED, 0, &top, &left, 8).iter().all(|&v| v == 255));
    }

    #[test]
    fn dc_127_129_scale_with_bit_depth() {
        let top = vec![0u16; 9];
        let left = vec![0u16; 4];
        assert!(run(DC_127_PRED, 0, &top, &left, 8).iter().all(|&v| v == 127));
        assert!(run(DC_129_PRED, 0, &top, &left, 8).iter().all(|&v| v == 129));
        assert!(run(DC_128_PRED, 0, &top, &left, 10).iter().all(|&v| v == 512));
        assert!(run(DC_127_PRED, 0, &top, &left, 10).iter().all(|&v| v == 511));
        assert!(run(DC_129_PRED, 0, &top, &left, 10).iter().all(|&v| v == 513));
    }

    #[test]
    fn u8_matches_u16_all_modes_and_sizes() {
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;
        let mut state = 0x1234_9876u32;
        let mut next = || -> u8 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        for log2 in 0..4 {
            let n = 4 << log2;
            let top8: Vec<u8> = (0..2 * n + 1).map(|_| next()).collect();
            let left8: Vec<u8> = (0..n).map(|_| next()).collect();
            let top16: Vec<u16> = top8.iter().map(|&v| v as u16).collect();
            let left16: Vec<u16> = left8.iter().map(|&v| v as u16).collect();
            for mode in 0..=14u8 {
                let mut d8 = vec![0u8; n * n];
                let mut d16 = vec![0u16; n * n];
                predict_u8_with(mode, log2, &mut d8, n, &top8, &left8, has_avx2);
                predict_with(mode, log2, &mut d16, n, &top16, &left16, 8, false);
                let exp: Vec<u8> = d16.iter().map(|&v| v as u8).collect();
                assert_eq!(d8, exp, "mode={mode} log2={log2}");
            }
        }
    }
}
