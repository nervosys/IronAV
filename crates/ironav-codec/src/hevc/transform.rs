//! Scaling (dequantisation) and the inverse transforms of HEVC (ITU-T H.265 8.6).

use super::ps::ScalingList;
use super::tables::{DIAG_SCAN4X4_X, DIAG_SCAN4X4_Y, DIAG_SCAN8X8_X, DIAG_SCAN8X8_Y, TRANSFORM};

pub const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

pub(super) const DST4: [[i32; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

/// Expanded scaling factors: `factor[size_id][matrix_id]` is a row-major `n * n` array.
pub struct ScalingFactors {
    factor: [[Vec<u8>; 6]; 4],
}

impl ScalingFactors {
    pub fn new(list: &ScalingList) -> Self {
        let mk = |size_id: usize, m: usize| -> Vec<u8> {
            let n = 4usize << size_id;
            let mut f = vec![0u8; n * n];
            let l = &list.lists[size_id][m];
            if size_id == 0 {
                for i in 0..16 {
                    f[DIAG_SCAN4X4_Y[i] as usize * 4 + DIAG_SCAN4X4_X[i] as usize] = l[i];
                }
            } else {
                let rep = n / 8;
                for i in 0..64 {
                    let (sx, sy) = (DIAG_SCAN8X8_X[i] as usize, DIAG_SCAN8X8_Y[i] as usize);
                    for dy in 0..rep {
                        for dx in 0..rep {
                            f[(sy * rep + dy) * n + sx * rep + dx] = l[i];
                        }
                    }
                }
                if size_id >= 2 {
                    f[0] = list.dc[size_id - 2][m];
                }
            }
            f
        };
        let factor = std::array::from_fn(|s| std::array::from_fn(|m| mk(s, m)));
        ScalingFactors { factor }
    }

    /// The factors for a transform block of `1 << log2` samples; `matrix_id` is 3 * inter + colour component.
    pub fn get(&self, log2: u32, matrix_id: usize) -> &[u8] {
        &self.factor[log2 as usize - 2][matrix_id]
    }
}

/// Scales the coefficient levels in `c` (row-major, `n * n`) in place (8.6.4.2). `m` holds the
/// scaling factors, or `None` for the flat 16.
/// Encoder and decoder levels are signed 16-bit values. `qp` includes the bit-depth offset.
pub fn dequantise(c: &mut [i32], log2: u32, qp: i32, bd: u32, m: Option<&[u8]>, max_x: usize, max_y: usize) {
    let n = 1usize << log2;
    let shift = bd + log2 + 10 - 15;
    let scale = LEVEL_SCALE[(qp % 6) as usize];
    let up = (qp / 6) as u32;
    if max_x >= 7 && m.is_none() {
        return dequantise_flat(&mut c[..(max_y + 1) * n], n, max_x + 1, scale, shift as i32 - up as i32 - 4);
    }
    let rnd = 1i64 << (shift - 1);
    let scale = (scale as i64) << up;
    for y in 0..=max_y {
        for x in 0..=max_x {
            let v = c[y * n + x];
            if v != 0 {
                let f = m.map_or(16, |m| m[y * n + x] as i64);
                let s = ((v as i64 * f * scale) + rnd) >> shift;
                c[y * n + x] = s.clamp(-32768, 32767) as i32;
            }
        }
    }
}

/// Wide rows amortize the setup and let the compiler vectorize the arithmetic.
#[inline(never)]
fn dequantise_flat(c: &mut [i32], stride: usize, width: usize, scale: i32, exponent: i32) {
    // Cancel the flat factor (16) and QP's power of two before rounding. The
    // resulting multiplier is at most 72 * 128 for supported depths and QPs.
    let multiplier = scale << (-exponent).max(0);
    let shift = exponent.max(0) as u32;
    let rnd = (1 << shift) >> 1;
    for row in c.chunks_exact_mut(stride) {
        for v in &mut row[..width] {
            *v = ((*v * multiplier + rnd) >> shift).clamp(-32768, 32767);
        }
    }
}

/// Fused inverse transform + residual add directly into `dst` (stride `stride`), reading
/// dequantised `i16` coefficients bounded by `(0..=max_y, 0..=max_x)` and clamping output pixels
/// to `0..=(1 << bd) - 1`. Uses 16-wide `vpmaddwd` AVX2 for 8x8, 16x16, and 32x32, and fused
/// 4x4 DCT/DST without writing an intermediate residual block.
#[allow(clippy::too_many_arguments)]
pub fn inverse_add_i16(c: &[i16], log2: u32, dst_tx: bool, bd: u32, max_x: usize, max_y: usize, dst: &mut [u16], stride: usize) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    inverse_add_i16_with(c, log2, dst_tx, bd, max_x, max_y, dst, stride, has_avx2);
}

#[allow(clippy::too_many_arguments)]
pub fn inverse_add_i16_with(c: &[i16], log2: u32, dst_tx: bool, bd: u32, max_x: usize, max_y: usize, dst: &mut [u16], stride: usize, has_avx2: bool) {
    let shift = 20 - bd;
    let maxv = (1i32 << bd) - 1;
    let n = 1usize << log2;
    #[cfg(target_arch = "x86_64")]
    if bd <= 12 && has_avx2 {
        // SAFETY: caller verified AVX2 and `bd <= 12` guarantees `maxv <= 4095`.
        unsafe {
            match log2 {
                2 => {
                    if dst_tx {
                        x86::inverse4_add_avx2::<true, u16>(c, shift, max_x, max_y, dst, stride, maxv);
                    } else {
                        x86::inverse4_add_avx2::<false, u16>(c, shift, max_x, max_y, dst, stride, maxv);
                    }
                    return;
                }
                3 => {
                    x86::inverse8_add_avx2::<u16>(c, shift, max_x, max_y, dst, stride, maxv);
                    return;
                }
                4 => {
                    x86::inverse_madd_add_avx2::<16, 256, u16>(c, shift, max_x, max_y, dst, stride, maxv);
                    return;
                }
                _ => {
                    x86::inverse_madd_add_avx2::<32, 1024, u16>(c, shift, max_x, max_y, dst, stride, maxv);
                    return;
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    #[cfg(target_arch = "aarch64")]
    if bd <= 12 {
        use super::neon;
        return match (log2, dst_tx) {
            (2, true) => neon::inverse4_add::<true, u16>(c, shift, max_x, max_y, dst, stride, maxv),
            (2, false) => neon::inverse4_add::<false, u16>(c, shift, max_x, max_y, dst, stride, maxv),
            (3, _) => neon::inverse_add::<8, u16>(c, shift, max_x, max_y, dst, stride, maxv),
            (4, _) => neon::inverse_add::<16, u16>(c, shift, max_x, max_y, dst, stride, maxv),
            _ => neon::inverse_add::<32, u16>(c, shift, max_x, max_y, dst, stride, maxv),
        };
    }
    let mut tmp = [0i32; 32 * 32];
    for y in 0..=max_y {
        for x in 0..=max_x {
            tmp[y * n + x] = c[y * n + x] as i32;
        }
    }
    inverse(&mut tmp[..n * n], log2, dst_tx, bd, max_x, max_y);
    for yy in 0..n {
        let row = &mut dst[yy * stride..yy * stride + n];
        for (d, &r) in row.iter_mut().zip(&tmp[yy * n..yy * n + n]) {
            *d = (*d as i32 + r).clamp(0, maxv) as u16;
        }
    }
}

/// Fused 8-bit inverse transform + residual add directly into a `u8` plane (`stride`).
#[allow(clippy::too_many_arguments)]
pub fn inverse_add_i16_u8(c: &[i16], log2: u32, dst_tx: bool, max_x: usize, max_y: usize, dst: &mut [u8], stride: usize, has_avx2: bool) {
    let shift = 12u32; // 20 - 8
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2.
        unsafe {
            match log2 {
                2 => {
                    if dst_tx {
                        x86::inverse4_add_avx2::<true, u8>(c, shift, max_x, max_y, dst, stride, 255);
                    } else {
                        x86::inverse4_add_avx2::<false, u8>(c, shift, max_x, max_y, dst, stride, 255);
                    }
                    return;
                }
                3 => {
                    x86::inverse8_add_avx2::<u8>(c, shift, max_x, max_y, dst, stride, 255);
                    return;
                }
                4 => {
                    x86::inverse_madd_add_avx2::<16, 256, u8>(c, shift, max_x, max_y, dst, stride, 255);
                    return;
                }
                _ => {
                    x86::inverse_madd_add_avx2::<32, 1024, u8>(c, shift, max_x, max_y, dst, stride, 255);
                    return;
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    #[cfg(target_arch = "aarch64")]
    {
        use super::neon;
        return match (log2, dst_tx) {
            (2, true) => neon::inverse4_add::<true, u8>(c, shift, max_x, max_y, dst, stride, 255),
            (2, false) => neon::inverse4_add::<false, u8>(c, shift, max_x, max_y, dst, stride, 255),
            (3, _) => neon::inverse_add::<8, u8>(c, shift, max_x, max_y, dst, stride, 255),
            (4, _) => neon::inverse_add::<16, u8>(c, shift, max_x, max_y, dst, stride, 255),
            _ => neon::inverse_add::<32, u8>(c, shift, max_x, max_y, dst, stride, 255),
        };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let n = 1usize << log2;
        let mut tmp = [0i32; 32 * 32];
        for y in 0..=max_y {
            for x in 0..=max_x {
                tmp[y * n + x] = c[y * n + x] as i32;
            }
        }
        inverse(&mut tmp[..n * n], log2, dst_tx, 8, max_x, max_y);
        for yy in 0..n {
            let row = &mut dst[yy * stride..yy * stride + n];
            for (d, &r) in row.iter_mut().zip(&tmp[yy * n..yy * n + n]) {
                *d = (*d as i32 + r).clamp(0, 255) as u8;
            }
        }
    }
}

/// The inverse transform of an `n` x `n` block in place (8.6.4.2): a column pass, a row pass and the
/// final rounding. `max_x` and `max_y` bound the non-zero coefficients.
pub fn inverse(c: &mut [i32], log2: u32, dst: bool, bd: u32, max_x: usize, max_y: usize) {
    let shift = 20 - bd;
    if dst {
        debug_assert_eq!(log2, 2);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 (and SSE4.1) detected above.
            return unsafe { x86::inverse4_avx2::<true>(c, shift, max_x, max_y) };
        }
        return inverse_block(c, shift, max_x, max_y, transform4::<true>);
    }
    let n = 1usize << log2;
    let rnd = 1i32 << (shift - 1);
    if max_x == 0 && max_y == 0 {
        // only the DC coefficient: every sample gets the same value
        let t = ((64 * c[0] + 64) >> 7).clamp(-32768, 32767);
        c[..n * n].fill((64 * t + rnd) >> shift);
        return;
    }
    match log2 {
        2 => {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 (and SSE4.1) detected above.
                return unsafe { x86::inverse4_avx2::<false>(c, shift, max_x, max_y) };
            }
            inverse_block(c, shift, max_x, max_y, transform4::<false>)
        }
        3 => {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was detected just above.
                return unsafe { x86::inverse8_avx2(c, shift, max_x, max_y) };
            }
            inverse_block(c, shift, max_x, max_y, transform8)
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was detected just above.
                return unsafe { x86::inverse_fast_avx2::<16, 256>(c, shift, max_x, max_y) };
            }
            inverse_fast::<16, 256>(c, shift, max_x, max_y)
        }
        _ => {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was detected just above.
                return unsafe { x86::inverse_fast_avx2::<32, 1024>(c, shift, max_x, max_y) };
            }
            inverse_fast::<32, 1024>(c, shift, max_x, max_y)
        }
    }
}

/// The two 4-point transforms, factored from the DST4 and DCT matrices.
#[inline(always)]
fn transform4<const DST: bool>([a, b, c, d]: [i32; 4]) -> [i32; 4] {
    if DST {
        let ac = a + c;
        let cd = c + d;
        let ad = a - d;
        let b = 74 * b;
        [29 * ac + 55 * cd + b, 55 * ad - 29 * cd + b, 74 * (a - c + d), 55 * ac + 29 * ad - b]
    } else {
        let e0 = 64 * (a + c);
        let e1 = 64 * (a - c);
        let o0 = 83 * b + 36 * d;
        let o1 = 36 * b - 83 * d;
        [e0 + o0, e1 + o1, e1 - o1, e0 - o0]
    }
}

/// The 8-point inverse DCT combines an even 4-point DCT with four odd matrix terms.
#[inline(always)]
fn transform8([a, b, c, d, e, f, g, h]: [i32; 8]) -> [i32; 8] {
    let [e0, e1, e2, e3] = transform4::<false>([a, c, e, g]);
    let [o0, o1, o2, o3] = std::array::from_fn(|i| {
        b * i32::from(TRANSFORM[4][i]) + d * i32::from(TRANSFORM[12][i])
            + f * i32::from(TRANSFORM[20][i]) + h * i32::from(TRANSFORM[28][i])
    });
    [e0 + o0, e1 + o1, e2 + o2, e3 + o3, e3 - o3, e2 - o2, e1 - o1, e0 - o0]
}

fn inverse_block<const N: usize>(
    c: &mut [i32], shift: u32, max_x: usize, max_y: usize,
    transform: impl Fn([i32; N]) -> [i32; N],
) {
    let (block, _) = c[..N * N].as_chunks_mut::<N>();
    let mut tmp = [[0i32; N]; N];
    let mut column = [0i32; N];
    for x in 0..=max_x {
        for (sample, row) in column[..=max_y].iter_mut().zip(block.iter()) {
            *sample = row[x];
        }
        for (row, value) in tmp.iter_mut().zip(transform(column)) {
            row[x] = ((value + 64) >> 7).clamp(-32768, 32767);
        }
    }
    let rnd = 1 << (shift - 1);
    for (row, values) in block.iter_mut().zip(tmp) {
        *row = transform(values).map(|v| (v + rnd) >> shift);
    }
}

/// One dimension of the inverse DCT of `N` points: `out` is the transform of `s`, whose entries from `k` on
/// are zero. It splits into even and odd parts, as the matrix is symmetric: the even part is the transform
/// of half the size on the even inputs.
#[inline(always)]
fn idct_1d<const N: usize>(s: &[i32; 32], k: usize, out: &mut [i32; 32]) {
    // the 2-point transform of s[0] and s[N / 2]
    let (a, b) = (s[0], if N / 2 < k { s[N / 2] } else { 0 });
    out[0] = 64 * (a + b);
    out[1] = 64 * (a - b);
    let mut len = 2;
    while len < N {
        let l = len * 2;
        let (stride, rowmul, h) = (N / l, 32 / l, len);
        if stride >= k {
            for i in 0..h {
                out[l - 1 - i] = out[i];
            }
            len = l;
            continue;
        }
        let mut o = [0i32; 16];
        // odd inputs of this level are s[(2m + 1) * stride]
        let mut j = stride;
        while j < k {
            let row = &TRANSFORM[(j / stride) * rowmul];
            let v = s[j];
            if v != 0 {
                for i in 0..h {
                    o[i] += row[i] as i32 * v;
                }
            }
            j += 2 * stride;
        }
        for i in 0..h {
            let e = out[i];
            out[i] = e + o[i];
            out[l - 1 - i] = e - o[i];
        }
        len = l;
    }
}

fn inverse_fast<const N: usize, const NN: usize>(c: &mut [i32], shift: u32, max_x: usize, max_y: usize) {
    use std::mem::MaybeUninit;

    let rnd = 1i32 << (shift - 1);
    let mut tmp = [MaybeUninit::<i32>::uninit(); NN];
    let mut s = [0i32; 32];
    let mut o = [0i32; 32];
    for x in 0..=max_x {
        for j in 0..=max_y {
            s[j] = c[j * N + x];
        }
        idct_1d::<N>(&s, max_y + 1, &mut o);
        for i in 0..N {
            tmp[i * N + x].write(((o[i] + 64) >> 7).clamp(-32768, 32767));
        }
    }
    for y in 0..N {
        for x in 0..=max_x {
            // SAFETY: every `(y, x)` for `y in 0..N, x in 0..=max_x` was initialized above.
            s[x] = unsafe { tmp[y * N + x].assume_init() };
        }
        idct_1d::<N>(&s, max_x + 1, &mut o);
        for i in 0..N {
            c[y * N + i] = (o[i] + rnd) >> shift;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::TRANSFORM;
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    #[inline(always)]
    fn pack_pair(a: i8, b: i8) -> i32 {
        ((a as i16 as u16 as u32) | ((b as i16 as u16 as u32) << 16)) as i32
    }

    #[inline(always)]
    unsafe fn transpose8x8_i16(r: &mut [__m128i; 8]) {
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

        r[0] = _mm_unpacklo_epi64(s0, s4);
        r[1] = _mm_unpackhi_epi64(s0, s4);
        r[2] = _mm_unpacklo_epi64(s1, s5);
        r[3] = _mm_unpackhi_epi64(s1, s5);
        r[4] = _mm_unpacklo_epi64(s2, s6);
        r[5] = _mm_unpackhi_epi64(s2, s6);
        r[6] = _mm_unpacklo_epi64(s3, s7);
        r[7] = _mm_unpackhi_epi64(s3, s7);
    }

    /// Transposes two independent 8x8 `i16` tiles in parallel (one in each 128-bit lane).
    #[inline(always)]
    unsafe fn transpose8x8_i16_x2(r: &mut [__m256i; 8]) {
        let t0 = _mm256_unpacklo_epi16(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi16(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi16(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi16(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi16(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi16(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi16(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi16(r[6], r[7]);

        let s0 = _mm256_unpacklo_epi32(t0, t2);
        let s1 = _mm256_unpackhi_epi32(t0, t2);
        let s2 = _mm256_unpacklo_epi32(t1, t3);
        let s3 = _mm256_unpackhi_epi32(t1, t3);
        let s4 = _mm256_unpacklo_epi32(t4, t6);
        let s5 = _mm256_unpackhi_epi32(t4, t6);
        let s6 = _mm256_unpacklo_epi32(t5, t7);
        let s7 = _mm256_unpackhi_epi32(t5, t7);

        r[0] = _mm256_unpacklo_epi64(s0, s4);
        r[1] = _mm256_unpackhi_epi64(s0, s4);
        r[2] = _mm256_unpacklo_epi64(s1, s5);
        r[3] = _mm256_unpackhi_epi64(s1, s5);
        r[4] = _mm256_unpacklo_epi64(s2, s6);
        r[5] = _mm256_unpackhi_epi64(s2, s6);
        r[6] = _mm256_unpacklo_epi64(s3, s7);
        r[7] = _mm256_unpackhi_epi64(s3, s7);
    }

    /// 16-wide `i16` -> `i32` `vpmaddwd` 1D IDCT (`N = 16` or `32`), reading only `s[0..k]`.
    /// Outputs `out_lo` (lanes `[0..4 | 8..12]`) and `out_hi` (lanes `[4..8 | 12..16]`) so
    /// `_mm256_packs_epi32(sl, sh)` recovers linear `[0..16]` `i16` order with zero permutes!
    #[inline(always)]
    unsafe fn idct_16cols_madd<const N: usize>(s: &[__m256i; N], k: usize, out_lo: &mut [__m256i; N], out_hi: &mut [__m256i; N]) {
        let zero = _mm256_setzero_si256();
        let a = s[0];
        let b = if N / 2 < k { s[N / 2] } else { zero };
        let ab_lo = _mm256_unpacklo_epi16(a, b);
        let ab_hi = _mm256_unpackhi_epi16(a, b);
        let w64p = _mm256_set1_epi32(pack_pair(64, 64));
        let w64m = _mm256_set1_epi32(pack_pair(64, -64));
        out_lo[0] = _mm256_madd_epi16(ab_lo, w64p);
        out_hi[0] = _mm256_madd_epi16(ab_hi, w64p);
        out_lo[1] = _mm256_madd_epi16(ab_lo, w64m);
        out_hi[1] = _mm256_madd_epi16(ab_hi, w64m);

        let mut len = 2usize;
        while len < N {
            let l = len * 2;
            let (stride, rowmul, h) = (N / l, 32 / l, len);
            if stride >= k {
                for i in 0..h {
                    out_lo[l - 1 - i] = out_lo[i];
                    out_hi[l - 1 - i] = out_hi[i];
                }
                len = l;
                continue;
            }
            let mut o_lo = [zero; 16];
            let mut o_hi = [zero; 16];
            let mut j = stride;
            while j < k {
                let row1 = &TRANSFORM[(j / stride) * rowmul];
                let j2 = j + 2 * stride;
                if j2 < k {
                    let row2 = &TRANSFORM[(j2 / stride) * rowmul];
                    let p_lo = _mm256_unpacklo_epi16(s[j], s[j2]);
                    let p_hi = _mm256_unpackhi_epi16(s[j], s[j2]);
                    for i in 0..h {
                        let w = _mm256_set1_epi32(pack_pair(row1[i], row2[i]));
                        o_lo[i] = _mm256_add_epi32(o_lo[i], _mm256_madd_epi16(p_lo, w));
                        o_hi[i] = _mm256_add_epi32(o_hi[i], _mm256_madd_epi16(p_hi, w));
                    }
                    j += 4 * stride;
                } else {
                    let p_lo = _mm256_unpacklo_epi16(s[j], zero);
                    let p_hi = _mm256_unpackhi_epi16(s[j], zero);
                    for i in 0..h {
                        let w = _mm256_set1_epi32(pack_pair(row1[i], 0));
                        o_lo[i] = _mm256_add_epi32(o_lo[i], _mm256_madd_epi16(p_lo, w));
                        o_hi[i] = _mm256_add_epi32(o_hi[i], _mm256_madd_epi16(p_hi, w));
                    }
                    break;
                }
            }
            for i in 0..h {
                let el = out_lo[i];
                let eh = out_hi[i];
                out_lo[i] = _mm256_add_epi32(el, o_lo[i]);
                out_hi[i] = _mm256_add_epi32(eh, o_hi[i]);
                out_lo[l - 1 - i] = _mm256_sub_epi32(el, o_lo[i]);
                out_hi[l - 1 - i] = _mm256_sub_epi32(eh, o_hi[i]);
            }
            len = l;
        }
    }

    /// Zero-branch sample store trait for fused AVX2 inverse transform + add into `u8` or `u16`.
    pub trait DstSample: Copy {
        unsafe fn add4(p: *mut Self, res: __m128i, zero: __m128i, vmax: __m128i);
        unsafe fn add8(p: *mut Self, res: __m128i, zero: __m128i, vmax: __m128i);
        unsafe fn add8x2(p0: *mut Self, p1: *mut Self, res: __m256i, zero: __m256i, vmax: __m256i);
    }

    impl DstSample for u16 {
        #[inline(always)]
        unsafe fn add4(p: *mut Self, res: __m128i, zero: __m128i, vmax: __m128i) {
            let px = _mm_loadl_epi64(p.cast());
            let sum = _mm_min_epi16(_mm_max_epi16(_mm_adds_epi16(px, res), zero), vmax);
            _mm_storel_epi64(p.cast(), sum);
        }
        #[inline(always)]
        unsafe fn add8(p: *mut Self, res: __m128i, zero: __m128i, vmax: __m128i) {
            let px = _mm_loadu_si128(p.cast());
            let sum = _mm_min_epi16(_mm_max_epi16(_mm_adds_epi16(px, res), zero), vmax);
            _mm_storeu_si128(p.cast(), sum);
        }
        #[inline(always)]
        unsafe fn add8x2(p0: *mut Self, p1: *mut Self, res: __m256i, zero: __m256i, vmax: __m256i) {
            let d = _mm256_set_m128i(_mm_loadu_si128(p1.cast()), _mm_loadu_si128(p0.cast()));
            let sum = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(d, res), zero), vmax);
            _mm_storeu_si128(p0.cast(), _mm256_castsi256_si128(sum));
            _mm_storeu_si128(p1.cast(), _mm256_extracti128_si256::<1>(sum));
        }
    }

    impl DstSample for u8 {
        #[inline(always)]
        unsafe fn add4(p: *mut Self, res: __m128i, _zero: __m128i, _vmax: __m128i) {
            let px = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(p.cast::<i32>().read_unaligned()));
            let sum = _mm_adds_epi16(px, res);
            p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(sum, sum)));
        }
        #[inline(always)]
        unsafe fn add8(p: *mut Self, res: __m128i, _zero: __m128i, _vmax: __m128i) {
            let px = _mm_cvtepu8_epi16(_mm_loadl_epi64(p.cast()));
            let sum = _mm_adds_epi16(px, res);
            _mm_storel_epi64(p.cast(), _mm_packus_epi16(sum, sum));
        }
        #[inline(always)]
        unsafe fn add8x2(p0: *mut Self, p1: *mut Self, res: __m256i, _zero: __m256i, _vmax: __m256i) {
            let d0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(p0.cast()));
            let d1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(p1.cast()));
            let sum = _mm256_adds_epi16(_mm256_set_m128i(d1, d0), res);
            let packed = _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
            _mm_storel_epi64(p0.cast(), packed);
            _mm_storel_epi64(p1.cast(), _mm_srli_si128::<8>(packed));
        }
    }

    /// Fused 4x4 DCT/DST inverse transform from `i16` coefficients + residual add directly to `dst`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn inverse4_add_avx2<const DST: bool, S: DstSample>(c: &[i16], shift: u32, max_x: usize, max_y: usize, dst: &mut [S], stride: usize, maxv: i32) {
        assert!(c.len() >= 16);
        assert!(dst.len() >= 3 * stride + 4);
        let ptr = c.as_ptr();
        let zero = _mm_setzero_si128();
        let mut r = [zero; 4];
        for (y, slot) in r.iter_mut().enumerate().take(max_y + 1) {
            *slot = _mm_cvtepi16_epi32(_mm_loadl_epi64(ptr.add(y * 4).cast()));
        }
        r = transform4_4cols::<DST>(r);
        let v64 = _mm_set1_epi32(64);
        let lo = _mm_set1_epi32(-32768);
        let hi = _mm_set1_epi32(32767);
        for v in &mut r {
            let shifted = _mm_srai_epi32::<7>(_mm_add_epi32(*v, v64));
            *v = _mm_max_epi32(_mm_min_epi32(shifted, hi), lo);
        }
        transpose4x4(&mut r);
        for slot in r.iter_mut().skip(max_x + 1) {
            *slot = zero;
        }
        r = transform4_4cols::<DST>(r);
        transpose4x4(&mut r);
        let rnd = _mm_set1_epi32(1i32 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift as i32);
        let vmax = _mm_set1_epi16(maxv as i16);
        let dp = dst.as_mut_ptr();
        for (y, &v) in r.iter().enumerate() {
            let res = _mm_packs_epi32(_mm_sra_epi32(_mm_add_epi32(v, rnd), sh), zero);
            S::add4(dp.add(y * stride), res, zero, vmax);
        }
    }

    /// 8-point 1D IDCT across 8 `i16` columns in XMM registers using `vpmaddwd` (zero `vpmulld`!).
    #[inline(always)]
    unsafe fn idct8_8cols_i16(r: [__m128i; 8]) -> ([__m128i; 8], [__m128i; 8]) {
        let [a, b, c, d, e, f, g, h] = r;
        let ae_lo = _mm_unpacklo_epi16(a, e);
        let ae_hi = _mm_unpackhi_epi16(a, e);
        let cg_lo = _mm_unpacklo_epi16(c, g);
        let cg_hi = _mm_unpackhi_epi16(c, g);
        let w64p = _mm_set1_epi32(pack_pair(64, 64));
        let w64m = _mm_set1_epi32(pack_pair(64, -64));
        let w83_36 = _mm_set1_epi32(pack_pair(83, 36));
        let w36_m83 = _mm_set1_epi32(pack_pair(36, -83));

        let e0_4_lo = _mm_madd_epi16(ae_lo, w64p);
        let e0_4_hi = _mm_madd_epi16(ae_hi, w64p);
        let e1_4_lo = _mm_madd_epi16(ae_lo, w64m);
        let e1_4_hi = _mm_madd_epi16(ae_hi, w64m);
        let o0_4_lo = _mm_madd_epi16(cg_lo, w83_36);
        let o0_4_hi = _mm_madd_epi16(cg_hi, w83_36);
        let o1_4_lo = _mm_madd_epi16(cg_lo, w36_m83);
        let o1_4_hi = _mm_madd_epi16(cg_hi, w36_m83);

        let e0_lo = _mm_add_epi32(e0_4_lo, o0_4_lo);
        let e0_hi = _mm_add_epi32(e0_4_hi, o0_4_hi);
        let e1_lo = _mm_add_epi32(e1_4_lo, o1_4_lo);
        let e1_hi = _mm_add_epi32(e1_4_hi, o1_4_hi);
        let e2_lo = _mm_sub_epi32(e1_4_lo, o1_4_lo);
        let e2_hi = _mm_sub_epi32(e1_4_hi, o1_4_hi);
        let e3_lo = _mm_sub_epi32(e0_4_lo, o0_4_lo);
        let e3_hi = _mm_sub_epi32(e0_4_hi, o0_4_hi);

        let bd_lo = _mm_unpacklo_epi16(b, d);
        let bd_hi = _mm_unpackhi_epi16(b, d);
        let fh_lo = _mm_unpacklo_epi16(f, h);
        let fh_hi = _mm_unpackhi_epi16(f, h);
        let odd = |i: usize| -> (__m128i, __m128i) {
            let w0 = _mm_set1_epi32(pack_pair(TRANSFORM[4][i], TRANSFORM[12][i]));
            let w1 = _mm_set1_epi32(pack_pair(TRANSFORM[20][i], TRANSFORM[28][i]));
            (
                _mm_add_epi32(_mm_madd_epi16(bd_lo, w0), _mm_madd_epi16(fh_lo, w1)),
                _mm_add_epi32(_mm_madd_epi16(bd_hi, w0), _mm_madd_epi16(fh_hi, w1)),
            )
        };
        let (o0_lo, o0_hi) = odd(0);
        let (o1_lo, o1_hi) = odd(1);
        let (o2_lo, o2_hi) = odd(2);
        let (o3_lo, o3_hi) = odd(3);
        (
            [
                _mm_add_epi32(e0_lo, o0_lo),
                _mm_add_epi32(e1_lo, o1_lo),
                _mm_add_epi32(e2_lo, o2_lo),
                _mm_add_epi32(e3_lo, o3_lo),
                _mm_sub_epi32(e3_lo, o3_lo),
                _mm_sub_epi32(e2_lo, o2_lo),
                _mm_sub_epi32(e1_lo, o1_lo),
                _mm_sub_epi32(e0_lo, o0_lo),
            ],
            [
                _mm_add_epi32(e0_hi, o0_hi),
                _mm_add_epi32(e1_hi, o1_hi),
                _mm_add_epi32(e2_hi, o2_hi),
                _mm_add_epi32(e3_hi, o3_hi),
                _mm_sub_epi32(e3_hi, o3_hi),
                _mm_sub_epi32(e2_hi, o2_hi),
                _mm_sub_epi32(e1_hi, o1_hi),
                _mm_sub_epi32(e0_hi, o0_hi),
            ],
        )
    }

    /// Fused 8x8 `vpmaddwd` inverse DCT from `i16` coefficients + residual add directly to `dst`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn inverse8_add_avx2<S: DstSample>(c: &[i16], shift: u32, max_x: usize, max_y: usize, dst: &mut [S], stride: usize, maxv: i32) {
        assert!(c.len() >= 64);
        assert!(dst.len() >= 7 * stride + 8);
        let ptr = c.as_ptr();
        let zero = _mm_setzero_si128();
        let mut r = [zero; 8];
        for (y, slot) in r.iter_mut().enumerate().take(max_y + 1) {
            *slot = _mm_loadu_si128(ptr.add(y * 8).cast());
        }
        let (o_lo, o_hi) = idct8_8cols_i16(r);
        let v64 = _mm_set1_epi32(64);
        for i in 0..8 {
            let sl = _mm_srai_epi32::<7>(_mm_add_epi32(o_lo[i], v64));
            let sh = _mm_srai_epi32::<7>(_mm_add_epi32(o_hi[i], v64));
            r[i] = _mm_packs_epi32(sl, sh);
        }
        transpose8x8_i16(&mut r);
        for slot in r.iter_mut().skip(max_x + 1) {
            *slot = zero;
        }
        let (o_lo, o_hi) = idct8_8cols_i16(r);
        let rnd = _mm_set1_epi32(1i32 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift as i32);
        for i in 0..8 {
            let sl = _mm_sra_epi32(_mm_add_epi32(o_lo[i], rnd), sh);
            let sh_v = _mm_sra_epi32(_mm_add_epi32(o_hi[i], rnd), sh);
            r[i] = _mm_packs_epi32(sl, sh_v);
        }
        transpose8x8_i16(&mut r);
        let vmax = _mm_set1_epi16(maxv as i16);
        let dp = dst.as_mut_ptr();
        for (y, &res) in r.iter().enumerate() {
            S::add8(dp.add(y * stride), res, zero, vmax);
        }
    }

    /// Fused 16x16 or 32x32 16-wide `vpmaddwd` inverse DCT from `i16` coefficients + residual add
    /// directly into `dst` (ZERO `vpmulld`, ZERO `vpermq`, ZERO intermediate residual write!).
    #[target_feature(enable = "avx2")]
    pub unsafe fn inverse_madd_add_avx2<const N: usize, const NN: usize, S: DstSample>(
        c: &[i16],
        shift: u32,
        max_x: usize,
        max_y: usize,
        dst: &mut [S],
        stride: usize,
        maxv: i32,
    ) {
        assert!(c.len() >= NN);
        assert!(dst.len() >= (N - 1) * stride + N);
        let ptr = c.as_ptr();
        let zero = _mm256_setzero_si256();
        let v64 = _mm256_set1_epi32(64);
        let mut tmp = [MaybeUninit::<i16>::uninit(); NN];
        let tmp_ptr = tmp.as_mut_ptr().cast::<i16>();
        let chunks = (max_x + 1).div_ceil(16);

        let mut s = [zero; N];
        let mut o_lo = [zero; N];
        let mut o_hi = [zero; N];
        for cx in 0..chunks {
            let bx = cx * 16;
            for (j, slot) in s.iter_mut().enumerate().take(max_y + 1) {
                *slot = _mm256_loadu_si256(ptr.add(j * N + bx).cast());
            }
            idct_16cols_madd::<N>(&s, max_y + 1, &mut o_lo, &mut o_hi);
            for i in 0..N {
                let sl = _mm256_srai_epi32::<7>(_mm256_add_epi32(o_lo[i], v64));
                let sh = _mm256_srai_epi32::<7>(_mm256_add_epi32(o_hi[i], v64));
                _mm256_storeu_si256(tmp_ptr.add(i * N + bx).cast(), _mm256_packs_epi32(sl, sh));
            }
        }

        let rnd = _mm256_set1_epi32(1i32 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift as i32);
        let vmax = _mm256_set1_epi16(maxv as i16);
        let dp = dst.as_mut_ptr();
        let x8_blocks = (max_x + 1).div_ceil(8);
        for by in (0..N).step_by(16) {
            for bx_idx in 0..x8_blocks {
                let bx = bx_idx * 8;
                let mut tile = [zero; 8];
                for r in 0..8 {
                    let lo = _mm_loadu_si128(tmp_ptr.add((by + r) * N + bx).cast());
                    let hi = _mm_loadu_si128(tmp_ptr.add((by + 8 + r) * N + bx).cast());
                    tile[r] = _mm256_set_m128i(hi, lo);
                }
                transpose8x8_i16_x2(&mut tile);
                s[bx..bx + 8].copy_from_slice(&tile);
            }
            idct_16cols_madd::<N>(&s, max_x + 1, &mut o_lo, &mut o_hi);
            for ox in (0..N).step_by(8) {
                let mut tile = [zero; 8];
                for i in 0..8 {
                    let sl = _mm256_sra_epi32(_mm256_add_epi32(o_lo[ox + i], rnd), sh);
                    let sh_v = _mm256_sra_epi32(_mm256_add_epi32(o_hi[ox + i], rnd), sh);
                    tile[i] = _mm256_packs_epi32(sl, sh_v);
                }
                transpose8x8_i16_x2(&mut tile);
                for r in 0..8 {
                    S::add8x2(dp.add((by + r) * stride + ox), dp.add((by + 8 + r) * stride + ox), tile[r], zero, vmax);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn transpose4x4(r: &mut [__m128i; 4]) {
        let t0 = _mm_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm_unpackhi_epi32(r[2], r[3]);
        r[0] = _mm_unpacklo_epi64(t0, t2);
        r[1] = _mm_unpackhi_epi64(t0, t2);
        r[2] = _mm_unpacklo_epi64(t1, t3);
        r[3] = _mm_unpackhi_epi64(t1, t3);
    }

    #[inline(always)]
    unsafe fn transform4_4cols<const DST: bool>([a, b, c, d]: [__m128i; 4]) -> [__m128i; 4] {
        if DST {
            let ac = _mm_add_epi32(a, c);
            let cd = _mm_add_epi32(c, d);
            let ad = _mm_sub_epi32(a, d);
            let v29 = _mm_set1_epi32(29);
            let v55 = _mm_set1_epi32(55);
            let v74 = _mm_set1_epi32(74);
            let vb = _mm_mullo_epi32(v74, b);
            [
                _mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(v29, ac), _mm_mullo_epi32(v55, cd)), vb),
                _mm_add_epi32(_mm_sub_epi32(_mm_mullo_epi32(v55, ad), _mm_mullo_epi32(v29, cd)), vb),
                _mm_mullo_epi32(v74, _mm_add_epi32(_mm_sub_epi32(a, c), d)),
                _mm_sub_epi32(_mm_add_epi32(_mm_mullo_epi32(v55, ac), _mm_mullo_epi32(v29, ad)), vb),
            ]
        } else {
            let e0 = _mm_slli_epi32::<6>(_mm_add_epi32(a, c));
            let e1 = _mm_slli_epi32::<6>(_mm_sub_epi32(a, c));
            let v83 = _mm_set1_epi32(83);
            let v36 = _mm_set1_epi32(36);
            let o0 = _mm_add_epi32(_mm_mullo_epi32(v83, b), _mm_mullo_epi32(v36, d));
            let o1 = _mm_sub_epi32(_mm_mullo_epi32(v36, b), _mm_mullo_epi32(v83, d));
            [
                _mm_add_epi32(e0, o0),
                _mm_add_epi32(e1, o1),
                _mm_sub_epi32(e1, o1),
                _mm_sub_epi32(e0, o0),
            ]
        }
    }

    /// 4x4 inverse DCT or DST in four XMM registers. Never depends on samples outside `(0..=max_y, 0..=max_x)`.
    ///
    /// SAFETY: AVX2 (and SSE4.1) must be available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn inverse4_avx2<const DST: bool>(c: &mut [i32], shift: u32, max_x: usize, max_y: usize) {
        assert!(c.len() >= 16);
        let ptr = c.as_mut_ptr();
        let zero = _mm_setzero_si128();
        let mut r = [zero; 4];
        for (y, slot) in r.iter_mut().enumerate().take(max_y + 1) {
            *slot = _mm_loadu_si128(ptr.add(y * 4).cast());
        }
        r = transform4_4cols::<DST>(r);
        let v64 = _mm_set1_epi32(64);
        let lo = _mm_set1_epi32(-32768);
        let hi = _mm_set1_epi32(32767);
        for v in &mut r {
            let shifted = _mm_srai_epi32::<7>(_mm_add_epi32(*v, v64));
            *v = _mm_max_epi32(_mm_min_epi32(shifted, hi), lo);
        }
        transpose4x4(&mut r);
        for slot in r.iter_mut().skip(max_x + 1) {
            *slot = zero;
        }
        r = transform4_4cols::<DST>(r);
        transpose4x4(&mut r);
        let rnd = _mm_set1_epi32(1i32 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift as i32);
        for (y, &v) in r.iter().enumerate() {
            let out = _mm_sra_epi32(_mm_add_epi32(v, rnd), sh);
            _mm_storeu_si128(ptr.add(y * 4).cast(), out);
        }
    }

    #[inline(always)]
    unsafe fn transpose8x8(r: &mut [__m256i; 8]) {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

        let s0 = _mm256_unpacklo_epi64(t0, t2);
        let s1 = _mm256_unpackhi_epi64(t0, t2);
        let s2 = _mm256_unpacklo_epi64(t1, t3);
        let s3 = _mm256_unpackhi_epi64(t1, t3);
        let s4 = _mm256_unpacklo_epi64(t4, t6);
        let s5 = _mm256_unpackhi_epi64(t4, t6);
        let s6 = _mm256_unpacklo_epi64(t5, t7);
        let s7 = _mm256_unpackhi_epi64(t5, t7);

        r[0] = _mm256_permute2x128_si256::<0x20>(s0, s4);
        r[1] = _mm256_permute2x128_si256::<0x20>(s1, s5);
        r[2] = _mm256_permute2x128_si256::<0x20>(s2, s6);
        r[3] = _mm256_permute2x128_si256::<0x20>(s3, s7);
        r[4] = _mm256_permute2x128_si256::<0x31>(s0, s4);
        r[5] = _mm256_permute2x128_si256::<0x31>(s1, s5);
        r[6] = _mm256_permute2x128_si256::<0x31>(s2, s6);
        r[7] = _mm256_permute2x128_si256::<0x31>(s3, s7);
    }

    /// 8-point inverse DCT across 8 lanes in parallel.
    #[inline(always)]
    unsafe fn idct8_8cols(r: [__m256i; 8]) -> [__m256i; 8] {
        let [a, b, c, d, e, f, g, h] = r;
        let e0_4 = _mm256_slli_epi32(_mm256_add_epi32(a, e), 6);
        let e1_4 = _mm256_slli_epi32(_mm256_sub_epi32(a, e), 6);
        let v83 = _mm256_set1_epi32(83);
        let v36 = _mm256_set1_epi32(36);
        let o0_4 = _mm256_add_epi32(_mm256_mullo_epi32(c, v83), _mm256_mullo_epi32(g, v36));
        let o1_4 = _mm256_sub_epi32(_mm256_mullo_epi32(c, v36), _mm256_mullo_epi32(g, v83));
        let e0 = _mm256_add_epi32(e0_4, o0_4);
        let e1 = _mm256_add_epi32(e1_4, o1_4);
        let e2 = _mm256_sub_epi32(e1_4, o1_4);
        let e3 = _mm256_sub_epi32(e0_4, o0_4);

        let odd = |i: usize| {
            let t0 = _mm256_mullo_epi32(b, _mm256_set1_epi32(i32::from(TRANSFORM[4][i])));
            let t1 = _mm256_mullo_epi32(d, _mm256_set1_epi32(i32::from(TRANSFORM[12][i])));
            let t2 = _mm256_mullo_epi32(f, _mm256_set1_epi32(i32::from(TRANSFORM[20][i])));
            let t3 = _mm256_mullo_epi32(h, _mm256_set1_epi32(i32::from(TRANSFORM[28][i])));
            _mm256_add_epi32(_mm256_add_epi32(t0, t1), _mm256_add_epi32(t2, t3))
        };
        let (o0, o1, o2, o3) = (odd(0), odd(1), odd(2), odd(3));
        [
            _mm256_add_epi32(e0, o0),
            _mm256_add_epi32(e1, o1),
            _mm256_add_epi32(e2, o2),
            _mm256_add_epi32(e3, o3),
            _mm256_sub_epi32(e3, o3),
            _mm256_sub_epi32(e2, o2),
            _mm256_sub_epi32(e1, o1),
            _mm256_sub_epi32(e0, o0),
        ]
    }

    /// 8x8 inverse DCT in registers with AVX2. Never depends on samples outside `(0..=max_y, 0..=max_x)`.
    ///
    /// SAFETY: AVX2 must be available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn inverse8_avx2(c: &mut [i32], shift: u32, max_x: usize, max_y: usize) {
        assert!(c.len() >= 64);
        let ptr = c.as_mut_ptr();
        let zero = _mm256_setzero_si256();
        let mut r = [zero; 8];
        for (y, slot) in r.iter_mut().enumerate().take(max_y + 1) {
            *slot = _mm256_loadu_si256(ptr.add(y * 8).cast());
        }
        r = idct8_8cols(r);
        let v64 = _mm256_set1_epi32(64);
        let lo = _mm256_set1_epi32(-32768);
        let hi = _mm256_set1_epi32(32767);
        for v in &mut r {
            let shifted = _mm256_srai_epi32::<7>(_mm256_add_epi32(*v, v64));
            *v = _mm256_max_epi32(_mm256_min_epi32(shifted, hi), lo);
        }
        transpose8x8(&mut r);
        for slot in r.iter_mut().skip(max_x + 1) {
            *slot = zero;
        }
        r = idct8_8cols(r);
        transpose8x8(&mut r);
        let rnd = _mm256_set1_epi32(1i32 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift as i32);
        for (y, &v) in r.iter().enumerate() {
            let out = _mm256_sra_epi32(_mm256_add_epi32(v, rnd), sh);
            _mm256_storeu_si256(ptr.add(y * 8).cast(), out);
        }
    }

    /// 1D `N`-point inverse DCT across 8 lanes in parallel (`N` is 16 or 32), reading only `s[0..k]`.
    #[inline(always)]
    unsafe fn idct_8cols<const N: usize>(s: &[__m256i; N], k: usize, out: &mut [__m256i; N]) {
        let zero = _mm256_setzero_si256();
        let a = s[0];
        let b = if N / 2 < k { s[N / 2] } else { zero };
        out[0] = _mm256_slli_epi32(_mm256_add_epi32(a, b), 6);
        out[1] = _mm256_slli_epi32(_mm256_sub_epi32(a, b), 6);
        let mut len = 2usize;
        while len < N {
            let l = len * 2;
            let (stride, rowmul, h) = (N / l, 32 / l, len);
            if stride >= k {
                for i in 0..h {
                    out[l - 1 - i] = out[i];
                }
                len = l;
                continue;
            }
            let mut o = [zero; 16];
            let mut j = stride;
            while j < k {
                let row = &TRANSFORM[(j / stride) * rowmul];
                let v = s[j];
                for i in 0..h {
                    o[i] = _mm256_add_epi32(o[i], _mm256_mullo_epi32(v, _mm256_set1_epi32(i32::from(row[i]))));
                }
                j += 2 * stride;
            }
            for i in 0..h {
                let e = out[i];
                out[i] = _mm256_add_epi32(e, o[i]);
                out[l - 1 - i] = _mm256_sub_epi32(e, o[i]);
            }
            len = l;
        }
    }

    /// 16x16 or 32x32 inverse DCT using 8-wide AVX2 column and row passes with 8x8 tile transposes.
    /// Never depends on samples outside `(0..=max_y, 0..=max_x)` and avoids zeroing the intermediate buffer.
    ///
    /// SAFETY: AVX2 must be available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn inverse_fast_avx2<const N: usize, const NN: usize>(c: &mut [i32], shift: u32, max_x: usize, max_y: usize) {
        assert!(c.len() >= NN);
        let ptr = c.as_mut_ptr();
        let zero = _mm256_setzero_si256();
        let v64 = _mm256_set1_epi32(64);
        let lo = _mm256_set1_epi32(-32768);
        let hi = _mm256_set1_epi32(32767);
        let mut tmp = [MaybeUninit::<i32>::uninit(); NN];
        let tmp_ptr = tmp.as_mut_ptr().cast::<i32>();
        let chunks = (max_x + 1).div_ceil(8);

        // Column pass: 8 columns at a time across active chunks `0..chunks`.
        let mut s = [zero; N];
        let mut o = [zero; N];
        for cx in 0..chunks {
            let bx = cx * 8;
            for (j, slot) in s.iter_mut().enumerate().take(max_y + 1) {
                *slot = _mm256_loadu_si256(ptr.add(j * N + bx).cast());
            }
            idct_8cols::<N>(&s, max_y + 1, &mut o);
            for (i, &v) in o.iter().enumerate() {
                let shifted = _mm256_srai_epi32::<7>(_mm256_add_epi32(v, v64));
                let clamped = _mm256_max_epi32(_mm256_min_epi32(shifted, hi), lo);
                _mm256_storeu_si256(tmp_ptr.add(i * N + bx).cast(), clamped);
            }
        }

        // Row pass: 8 rows at a time via 8x8 tile transposes of the active `chunks` column blocks.
        let rnd = _mm256_set1_epi32(1i32 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift as i32);
        for by in (0..N).step_by(8) {
            for cx in 0..chunks {
                let bx = cx * 8;
                let mut tile = [zero; 8];
                for (r, slot) in tile.iter_mut().enumerate() {
                    *slot = _mm256_loadu_si256(tmp_ptr.add((by + r) * N + bx).cast());
                }
                transpose8x8(&mut tile);
                s[bx..bx + 8].copy_from_slice(&tile);
            }
            idct_8cols::<N>(&s, max_x + 1, &mut o);
            for ox in (0..N).step_by(8) {
                let mut tile = [zero; 8];
                for (i, slot) in tile.iter_mut().enumerate() {
                    *slot = _mm256_sra_epi32(_mm256_add_epi32(o[ox + i], rnd), sh);
                }
                transpose8x8(&mut tile);
                for (r, &v) in tile.iter().enumerate() {
                    _mm256_storeu_si256(ptr.add((by + r) * N + ox).cast(), v);
                }
            }
        }
    }
}

/// The inverse transform as plain matrix products (also the reference the fast one is tested against).
#[cfg(test)]
fn inverse_matrix(c: &mut [i32], log2: u32, dst: bool, bd: u32, max_x: usize, max_y: usize) {
    let n = 1usize << log2;
    let step = 32 >> log2;
    let m = |j: usize, i: usize| -> i32 {
        if dst {
            DST4[j][i]
        } else {
            TRANSFORM[j * step][i] as i32
        }
    };
    let mut tmp = [0i32; 32 * 32];
    for x in 0..=max_x {
        for i in 0..n {
            let mut s = 0i32;
            for j in 0..=max_y {
                s += m(j, i) * c[j * n + x];
            }
            tmp[i * n + x] = ((s + 64) >> 7).clamp(-32768, 32767);
        }
    }
    let shift = 20 - bd;
    let rnd = 1i32 << (shift - 1);
    for y in 0..n {
        for i in 0..n {
            let mut s = 0i32;
            for x in 0..=max_x {
                s += m(x, i) * tmp[y * n + x];
            }
            c[y * n + i] = (s + rnd) >> shift;
        }
    }
}

/// Transform skip (8.6.4.2): the coefficients are the residual, scaled up and rounded.
pub fn skip(c: &mut [i32], log2: u32, bd: u32) {
    let n = 1usize << log2;
    let shift = 20 - bd;
    let ts = 5 + log2;
    let rnd = 1i32 << (shift - 1);
    for v in c[..n * n].iter_mut() {
        *v = ((*v << ts) + rnd) >> shift;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_block_is_flat() {
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            let mut c = vec![0i32; n * n];
            c[0] = 64;
            inverse(&mut c, log2, false, 8, 0, 0);
            assert!(c.iter().all(|&v| v == c[0]), "size {n}");
        }
    }

    #[test]
    fn transform_matrix_rows_match_the_spec() {
        assert_eq!(&TRANSFORM[8][..4], &[83, 36, -36, -83]);
        assert_eq!(&TRANSFORM[1][..4], &[90, 90, 88, 85]);
        assert_eq!(&TRANSFORM[16][..4], &[64, -64, -64, 64]);
    }

    #[test]
    fn flat_scaling_with_qp4_leaves_levels_scaled_by_one() {
        // qp 4: levelScale 64 << 0, factor 16: level * 1024 >> (8 + 2 + 10 - 15) = level * 32
        let mut c = vec![0i32; 16];
        c[0] = 3;
        dequantise(&mut c, 2, 4, 8, None, 0, 0);
        assert_eq!(c[0], 3 * 1024 / 32);
    }

    #[test]
    fn flat_scaling_matches_an_explicit_matrix() {
        let factors = [16; 32 * 32];
        let values = [-32768, -2049, -257, -33, -9, -3, -2, -1, 0, 1, 2, 3, 9, 32, 256, 2048, 32767];
        for log2 in 2..=5 {
            let n = 1 << log2;
            let input: Vec<_> = values.into_iter().cycle().take(n * n).collect();
            for bd in 8..=12 {
                for qp in 0..=51 + 6 * (bd as i32 - 8) {
                    for (max_x, max_y) in [(0, 0), (n / 2, n - 2), (n - 1, n - 1)] {
                        let mut flat = input.clone();
                        let mut explicit = input.clone();
                        dequantise(&mut flat, log2, qp, bd, None, max_x, max_y);
                        dequantise(&mut explicit, log2, qp, bd, Some(&factors), max_x, max_y);
                        assert_eq!(flat, explicit, "size {n}, depth {bd}, QP {qp}, end ({max_x}, {max_y})");
                    }
                }
            }
        }
    }

    #[test]
    fn fast_inverse_matches_the_matrix_products() {
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            for bd in [8u32, 10, 12] {
                for case in 0..200 {
                    let (max_x, max_y) = if case % 4 == 0 { (n - 1, n - 1) } else { (rnd() as usize % n, rnd() as usize % n) };
                    let mut a = vec![0i32; n * n];
                    for y in 0..=max_y {
                        for x in 0..=max_x {
                            let big = case % 3 == 0;
                            a[y * n + x] = if rnd() % 3 == 0 { 0 } else { (rnd() % if big { 65536 } else { 2000 }) as i32 - if big { 32768 } else { 1000 } };
                        }
                    }
                    a[0] = (rnd() % 4000) as i32 - 2000;
                    if log2 == 2 {
                        let mut sine = a.clone();
                        let mut reference = a.clone();
                        inverse(&mut sine, 2, true, bd, max_x, max_y);
                        inverse_matrix(&mut reference, 2, true, bd, max_x, max_y);
                        assert_eq!(sine, reference, "DST4, {bd} bits, case {case}");
                    }
                    let mut b = a.clone();
                    inverse(&mut a, log2, false, bd, max_x, max_y);
                    inverse_matrix(&mut b, log2, false, bd, max_x, max_y);
                    assert_eq!(a, b, "size {n}, {bd} bits, case {case}");
                    // Also verify that stale values outside `(0..=max_y, 0..=max_x)` are ignored
                    // by both the AVX2 and portable inverse transforms.
                    let mut dirty = vec![0x12345i32; n * n];
                    for y in 0..=max_y {
                        for x in 0..=max_x {
                            dirty[y * n + x] = if case == 0 && x == 0 && y == 0 { 123 } else { x as i32 * 37 - y as i32 * 53 };
                        }
                    }
                    let mut ref_dirty = dirty.clone();
                    let mut port_dirty = dirty.clone();
                    inverse(&mut dirty, log2, false, bd, max_x, max_y);
                    inverse_matrix(&mut ref_dirty, log2, false, bd, max_x, max_y);
                    assert_eq!(dirty, ref_dirty, "dirty size {n}, {bd} bits, max ({max_x},{max_y})");
                    if log2 == 4 {
                        inverse_fast::<16, 256>(&mut port_dirty, 20 - bd, max_x, max_y);
                        assert_eq!(port_dirty, ref_dirty, "portable dirty 16, {bd} bits");
                    } else if log2 == 5 {
                        inverse_fast::<32, 1024>(&mut port_dirty, 20 - bd, max_x, max_y);
                        assert_eq!(port_dirty, ref_dirty, "portable dirty 32, {bd} bits");
                    }
                    // Verify fused `inverse_add_i16` matches `inverse_matrix` + clamp-add bit-exactly.
                    let maxv = (1i32 << bd) - 1;
                    let stride = n + 7;
                    let mut c16 = vec![0x5555i16; n * n];
                    for y in 0..=max_y {
                        for x in 0..=max_x {
                            c16[y * n + x] = ref_dirty[y * n + x].clamp(-32768, 32767) as i16;
                        }
                    }
                    // Re-seed clean i16 coefficients for exact comparison
                    for y in 0..=max_y {
                        for x in 0..=max_x {
                            c16[y * n + x] = ((x as i32 * 37 - y as i32 * 53) * if case % 3 == 0 { 17 } else { 1 }) as i16;
                        }
                    }
                    let mut c32_ref = vec![0i32; n * n];
                    for y in 0..=max_y {
                        for x in 0..=max_x {
                            c32_ref[y * n + x] = c16[y * n + x] as i32;
                        }
                    }
                    let base: Vec<u16> = (0..stride * n).map(|_| (rnd() as i32 & maxv) as u16).collect();
                    let mut fused = base.clone();
                    let mut expected = base.clone();
                    inverse_add_i16(&c16, log2, false, bd, max_x, max_y, &mut fused, stride);
                    inverse_matrix(&mut c32_ref, log2, false, bd, max_x, max_y);
                    for y in 0..n {
                        for x in 0..n {
                            expected[y * stride + x] = (expected[y * stride + x] as i32 + c32_ref[y * n + x]).clamp(0, maxv) as u16;
                        }
                    }
                    assert_eq!(fused, expected, "inverse_add_i16 DCT size {n}, {bd} bits, case {case}");
                    if bd == 8 {
                        #[cfg(target_arch = "x86_64")]
                        let avx2 = is_x86_feature_detected!("avx2");
                        #[cfg(not(target_arch = "x86_64"))]
                        let avx2 = false;
                        let mut fused8: Vec<u8> = base.iter().map(|&v| v as u8).collect();
                        inverse_add_i16_u8(&c16, log2, false, max_x, max_y, &mut fused8, stride, avx2);
                        let expected8: Vec<u8> = expected.iter().map(|&v| v as u8).collect();
                        assert_eq!(fused8, expected8, "inverse_add_i16_u8 DCT size {n}, case {case}");
                    }
                    if log2 == 2 {
                        let mut fused_dst = base.clone();
                        let mut expected_dst = base.clone();
                        let mut c32_dst = vec![0i32; 16];
                        for y in 0..=max_y {
                            for x in 0..=max_x {
                                c32_dst[y * 4 + x] = c16[y * 4 + x] as i32;
                            }
                        }
                        inverse_add_i16(&c16, 2, true, bd, max_x, max_y, &mut fused_dst, stride);
                        inverse_matrix(&mut c32_dst, 2, true, bd, max_x, max_y);
                        for y in 0..4 {
                            for x in 0..4 {
                                expected_dst[y * stride + x] = (expected_dst[y * stride + x] as i32 + c32_dst[y * 4 + x]).clamp(0, maxv) as u16;
                            }
                        }
                        assert_eq!(fused_dst, expected_dst, "inverse_add_i16 DST4, {bd} bits, case {case}");
                        if bd == 8 {
                            #[cfg(target_arch = "x86_64")]
                            let avx2 = is_x86_feature_detected!("avx2");
                            #[cfg(not(target_arch = "x86_64"))]
                            let avx2 = false;
                            let mut fused8: Vec<u8> = base.iter().map(|&v| v as u8).collect();
                            inverse_add_i16_u8(&c16, 2, true, max_x, max_y, &mut fused8, stride, avx2);
                            let expected8: Vec<u8> = expected_dst.iter().map(|&v| v as u8).collect();
                            assert_eq!(fused8, expected8, "inverse_add_i16_u8 DST4, case {case}");
                        }
                    }
                }
            }
        }
    }
}
