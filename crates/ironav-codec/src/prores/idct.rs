//! The ProRes inverse transform: FFmpeg's simple IDCT with the 10-bit and 12-bit constants, as
//! `prores_idct_10` and `prores_idct_12` in `proresdsp.c` apply it. The integer arithmetic is the
//! same, wrapping where the 16-bit coefficients wrap, including the shortcut for rows whose only
//! nonzero coefficient is the DC, which rounds differently from the full transform.

const W10: [i32; 8] = [0, 22725, 21407, 19265, 16384, 12873, 8867, 4520];
const W12: [i32; 8] = [0, 45451, 42813, 38531, 32767, 25746, 17734, 9041];

/// `c * x` modulo 2^32, as the C code's unsigned products.
#[inline]
fn mul(c: i32, x: i32) -> u32 {
    (c as u32).wrapping_mul(x as u32)
}

/// One row of 8 coefficients, in place. `row_shift` is ROW_SHIFT, `extra` the extra shift the 10-bit
/// transform takes, and `dc` its DC_SHIFT.
fn row(r: &mut [i16], w: &[i32; 8], row_shift: i32, extra: i32, dc: i32) {
    let s = row_shift + extra;
    if r[1..].iter().all(|&x| x == 0) {
        let r0 = r[0] as i32;
        let t = if dc - extra >= 0 { r0 * (1 << (dc - extra)) } else { (r0 + (1 << (extra - dc - 1))) >> (extra - dc) };
        r.fill(t as i16);
        return;
    }
    let x = |i: usize| r[i] as i32;
    let rnd = 1u32 << (s - 1);
    let mut a0 = mul(w[4], x(0)).wrapping_add(rnd);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 = a0.wrapping_add(mul(w[2], x(2)));
    a1 = a1.wrapping_add(mul(w[6], x(2)));
    a2 = a2.wrapping_sub(mul(w[6], x(2)));
    a3 = a3.wrapping_sub(mul(w[2], x(2)));
    let mut b0 = mul(w[1], x(1)).wrapping_add(mul(w[3], x(3)));
    let mut b1 = mul(w[3], x(1)).wrapping_add(mul(-w[7], x(3)));
    let mut b2 = mul(w[5], x(1)).wrapping_add(mul(-w[1], x(3)));
    let mut b3 = mul(w[7], x(1)).wrapping_add(mul(-w[5], x(3)));
    a0 = a0.wrapping_add(mul(w[4], x(4))).wrapping_add(mul(w[6], x(6)));
    a1 = a1.wrapping_add(mul(-w[4], x(4))).wrapping_add(mul(-w[2], x(6)));
    a2 = a2.wrapping_add(mul(-w[4], x(4))).wrapping_add(mul(w[2], x(6)));
    a3 = a3.wrapping_add(mul(w[4], x(4))).wrapping_add(mul(-w[6], x(6)));
    b0 = b0.wrapping_add(mul(w[5], x(5))).wrapping_add(mul(w[7], x(7)));
    b1 = b1.wrapping_add(mul(-w[1], x(5))).wrapping_add(mul(-w[5], x(7)));
    b2 = b2.wrapping_add(mul(w[7], x(5))).wrapping_add(mul(w[3], x(7)));
    b3 = b3.wrapping_add(mul(w[3], x(5))).wrapping_add(mul(-w[1], x(7)));
    let out = |v: u32| (v as i32 >> s) as i16;
    r[0] = out(a0.wrapping_add(b0));
    r[7] = out(a0.wrapping_sub(b0));
    r[1] = out(a1.wrapping_add(b1));
    r[6] = out(a1.wrapping_sub(b1));
    r[2] = out(a2.wrapping_add(b2));
    r[5] = out(a2.wrapping_sub(b2));
    r[3] = out(a3.wrapping_add(b3));
    r[4] = out(a3.wrapping_sub(b3));
}

/// Column `i` of the block (entries `i`, `i + 8`, ..., `i + 56`), in place.
fn col(b: &mut [i16; 64], i: usize, w: &[i32; 8], col_shift: i32) {
    let c = |k: usize| b[i + 8 * k] as i32;
    let rnd = (1 << (col_shift - 1)) / w[4];
    let mut a0 = mul(w[4], c(0) + rnd);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 = a0.wrapping_add(mul(w[2], c(2)));
    a1 = a1.wrapping_add(mul(w[6], c(2)));
    a2 = a2.wrapping_add(mul(-w[6], c(2)));
    a3 = a3.wrapping_add(mul(-w[2], c(2)));
    let mut b0 = mul(w[1], c(1)).wrapping_add(mul(w[3], c(3)));
    let mut b1 = mul(w[3], c(1)).wrapping_add(mul(-w[7], c(3)));
    let mut b2 = mul(w[5], c(1)).wrapping_add(mul(-w[1], c(3)));
    let mut b3 = mul(w[7], c(1)).wrapping_add(mul(-w[5], c(3)));
    a0 = a0.wrapping_add(mul(w[4], c(4)));
    a1 = a1.wrapping_add(mul(-w[4], c(4)));
    a2 = a2.wrapping_add(mul(-w[4], c(4)));
    a3 = a3.wrapping_add(mul(w[4], c(4)));
    b0 = b0.wrapping_add(mul(w[5], c(5)));
    b1 = b1.wrapping_add(mul(-w[1], c(5)));
    b2 = b2.wrapping_add(mul(w[7], c(5)));
    b3 = b3.wrapping_add(mul(w[3], c(5)));
    a0 = a0.wrapping_add(mul(w[6], c(6)));
    a1 = a1.wrapping_add(mul(-w[2], c(6)));
    a2 = a2.wrapping_add(mul(w[2], c(6)));
    a3 = a3.wrapping_add(mul(-w[6], c(6)));
    b0 = b0.wrapping_add(mul(w[7], c(7)));
    b1 = b1.wrapping_add(mul(-w[5], c(7)));
    b2 = b2.wrapping_add(mul(w[3], c(7)));
    b3 = b3.wrapping_add(mul(-w[1], c(7)));
    let out = |v: u32| ((v as i32) >> col_shift) as i16;
    b[i] = out(a0.wrapping_add(b0));
    b[i + 8] = out(a1.wrapping_add(b1));
    b[i + 16] = out(a2.wrapping_add(b2));
    b[i + 24] = out(a3.wrapping_add(b3));
    b[i + 32] = out(a3.wrapping_sub(b3));
    b[i + 40] = out(a2.wrapping_sub(b2));
    b[i + 48] = out(a1.wrapping_sub(b1));
    b[i + 56] = out(a0.wrapping_sub(b0));
}

fn put_scalar(block: &mut [i16; 64], qmat: &[i16; 64], twelve: bool, out: &mut [u16], stride: usize) {
    for (b, q) in block.iter_mut().zip(qmat) {
        *b = (*b as i32 * *q as i32) as i16;
    }
    let (w, row_shift, extra, dc, col_shift) = if twelve { (&W12, 16, 0, -1, 17) } else { (&W10, 13, 2, 1, 18) };
    for i in 0..8 {
        row(&mut block[i * 8..i * 8 + 8], w, row_shift, extra, dc);
    }
    for i in 0..8 {
        block[i] = block[i].wrapping_add(8192);
        col(block, i, w, col_shift);
    }
    let (lo, hi) = (4, if twelve { 4091 } else { 1019 });
    for y in 0..8 {
        for x in 0..8 {
            out[y * stride + x] = (block[y * 8 + x] as i32).clamp(lo, hi) as u16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{W10, W12};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_8x8_i16(r: [__m128i; 8]) -> [__m128i; 8] {
        let a0 = _mm_unpacklo_epi16(r[0], r[1]);
        let a1 = _mm_unpackhi_epi16(r[0], r[1]);
        let a2 = _mm_unpacklo_epi16(r[2], r[3]);
        let a3 = _mm_unpackhi_epi16(r[2], r[3]);
        let a4 = _mm_unpacklo_epi16(r[4], r[5]);
        let a5 = _mm_unpackhi_epi16(r[4], r[5]);
        let a6 = _mm_unpacklo_epi16(r[6], r[7]);
        let a7 = _mm_unpackhi_epi16(r[6], r[7]);

        let b0 = _mm_unpacklo_epi32(a0, a2);
        let b1 = _mm_unpackhi_epi32(a0, a2);
        let b2 = _mm_unpacklo_epi32(a1, a3);
        let b3 = _mm_unpackhi_epi32(a1, a3);
        let b4 = _mm_unpacklo_epi32(a4, a6);
        let b5 = _mm_unpackhi_epi32(a4, a6);
        let b6 = _mm_unpacklo_epi32(a5, a7);
        let b7 = _mm_unpackhi_epi32(a5, a7);

        [
            _mm_unpacklo_epi64(b0, b4),
            _mm_unpackhi_epi64(b0, b4),
            _mm_unpacklo_epi64(b1, b5),
            _mm_unpackhi_epi64(b1, b5),
            _mm_unpacklo_epi64(b2, b6),
            _mm_unpackhi_epi64(b2, b6),
            _mm_unpacklo_epi64(b3, b7),
            _mm_unpackhi_epi64(b3, b7),
        ]
    }

    /// Truncate 8 `i32` lanes in `v` to 8 `i16` lanes in `__m128i` (exact wrapping `as i16`).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn trunc_i32_to_i16(v: __m256i, shuf: __m256i) -> __m128i {
        let packed = _mm256_shuffle_epi8(v, shuf);
        _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0x08>(packed))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn butterfly_8(x: [__m256i; 8], w: &[i32; 8], a0_init: __m256i) -> [__m256i; 8] {
        let w1 = _mm256_set1_epi32(w[1]);
        let w2 = _mm256_set1_epi32(w[2]);
        let w3 = _mm256_set1_epi32(w[3]);
        let w4 = _mm256_set1_epi32(w[4]);
        let w5 = _mm256_set1_epi32(w[5]);
        let w6 = _mm256_set1_epi32(w[6]);
        let w7 = _mm256_set1_epi32(w[7]);

        let w2x2 = _mm256_mullo_epi32(w2, x[2]);
        let w6x2 = _mm256_mullo_epi32(w6, x[2]);
        let w4x4 = _mm256_mullo_epi32(w4, x[4]);
        let w2x6 = _mm256_mullo_epi32(w2, x[6]);
        let w6x6 = _mm256_mullo_epi32(w6, x[6]);

        let a0 = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(a0_init, w2x2), w4x4), w6x6);
        let a1 = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_add_epi32(a0_init, w6x2), w4x4), w2x6);
        let a2 = _mm256_add_epi32(_mm256_sub_epi32(_mm256_sub_epi32(a0_init, w6x2), w4x4), w2x6);
        let a3 = _mm256_sub_epi32(_mm256_add_epi32(_mm256_sub_epi32(a0_init, w2x2), w4x4), w6x6);

        let b0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(w1, x[1]), _mm256_mullo_epi32(w3, x[3])),
            _mm256_add_epi32(_mm256_mullo_epi32(w5, x[5]), _mm256_mullo_epi32(w7, x[7])),
        );
        let b1 = _mm256_sub_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(w3, x[1]), _mm256_mullo_epi32(w7, x[3])),
            _mm256_add_epi32(_mm256_mullo_epi32(w1, x[5]), _mm256_mullo_epi32(w5, x[7])),
        );
        let b2 = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(w5, x[1]), _mm256_mullo_epi32(w1, x[3])),
            _mm256_add_epi32(_mm256_mullo_epi32(w7, x[5]), _mm256_mullo_epi32(w3, x[7])),
        );
        let b3 = _mm256_sub_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(w7, x[1]), _mm256_mullo_epi32(w5, x[3])),
            _mm256_sub_epi32(_mm256_mullo_epi32(w1, x[7]), _mm256_mullo_epi32(w3, x[5])),
        );

        [
            _mm256_add_epi32(a0, b0),
            _mm256_add_epi32(a1, b1),
            _mm256_add_epi32(a2, b2),
            _mm256_add_epi32(a3, b3),
            _mm256_sub_epi32(a3, b3),
            _mm256_sub_epi32(a2, b2),
            _mm256_sub_epi32(a1, b1),
            _mm256_sub_epi32(a0, b0),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn idct_core<const TWELVE: bool>(block: &[i16; 64], qmat: &[i16; 64]) -> [__m128i; 8] {
        let bp = block.as_ptr();
        let qp = qmat.as_ptr();
        // Dequantize all 64 coefficients in 4 AVX2 instructions (exact wrapping i16).
        let q01 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.cast()), _mm256_loadu_si256(qp.cast()));
        let q23 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(16).cast()), _mm256_loadu_si256(qp.add(16).cast()));
        let q45 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(32).cast()), _mm256_loadu_si256(qp.add(32).cast()));
        let q67 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(48).cast()), _mm256_loadu_si256(qp.add(48).cast()));

        let r = [
            _mm256_castsi256_si128(q01),
            _mm256_extracti128_si256::<1>(q01),
            _mm256_castsi256_si128(q23),
            _mm256_extracti128_si256::<1>(q23),
            _mm256_castsi256_si128(q45),
            _mm256_extracti128_si256::<1>(q45),
            _mm256_castsi256_si128(q67),
            _mm256_extracti128_si256::<1>(q67),
        ];

        // Transpose so `c[j]` holds coefficient `j` across all 8 rows.
        let c = unsafe { transpose_8x8_i16(r) };

        let ac_or = _mm_or_si128(
            _mm_or_si128(_mm_or_si128(c[1], c[2]), _mm_or_si128(c[3], c[4])),
            _mm_or_si128(_mm_or_si128(c[5], c[6]), c[7]),
        );
        let dc_mask = _mm_cmpeq_epi16(ac_or, _mm_setzero_si128());
        let dc_bits = _mm_movemask_epi8(dc_mask);

        let shuf = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        );

        let x0 = _mm256_cvtepi16_epi32(c[0]);
        // Both 10-bit (dc=1, extra=2) and 12-bit (dc=-1, extra=0) have extra - dc == 1 -> (r0 + 1) >> 1.
        let dc_val16 = unsafe { trunc_i32_to_i16(_mm256_srai_epi32::<1>(_mm256_add_epi32(x0, _mm256_set1_epi32(1))), shuf) };

        let w = if TWELVE { &W12 } else { &W10 };

        let row_out = if dc_bits == 0xFFFF {
            [dc_val16; 8]
        } else {
            let x = [
                x0,
                _mm256_cvtepi16_epi32(c[1]),
                _mm256_cvtepi16_epi32(c[2]),
                _mm256_cvtepi16_epi32(c[3]),
                _mm256_cvtepi16_epi32(c[4]),
                _mm256_cvtepi16_epi32(c[5]),
                _mm256_cvtepi16_epi32(c[6]),
                _mm256_cvtepi16_epi32(c[7]),
            ];
            let rnd = _mm256_set1_epi32(if TWELVE { 1 << 15 } else { 1 << 14 });
            let a0_init = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_set1_epi32(w[4]), x[0]), rnd);
            let y = unsafe { butterfly_8(x, w, a0_init) };
            let mut out = [_mm_setzero_si128(); 8];
            for k in 0..8 {
                let shifted = if TWELVE { _mm256_srai_epi32::<16>(y[k]) } else { _mm256_srai_epi32::<15>(y[k]) };
                let v16 = unsafe { trunc_i32_to_i16(shifted, shuf) };
                out[k] = if dc_bits != 0 { _mm_blendv_epi8(v16, dc_val16, dc_mask) } else { v16 };
            }
            out
        };

        // Transpose back: `rows[k]` holds all 8 columns of row `k`.
        let mut rows = unsafe { transpose_8x8_i16(row_out) };
        rows[0] = _mm_add_epi16(rows[0], _mm_set1_epi16(8192));

        let cx = [
            _mm256_cvtepi16_epi32(rows[0]),
            _mm256_cvtepi16_epi32(rows[1]),
            _mm256_cvtepi16_epi32(rows[2]),
            _mm256_cvtepi16_epi32(rows[3]),
            _mm256_cvtepi16_epi32(rows[4]),
            _mm256_cvtepi16_epi32(rows[5]),
            _mm256_cvtepi16_epi32(rows[6]),
            _mm256_cvtepi16_epi32(rows[7]),
        ];
        // col_shift = 17 (12-bit: rnd = 65536 / 32767 = 2) or 18 (10-bit: rnd = 131072 / 16384 = 8).
        let col_rnd = _mm256_set1_epi32(if TWELVE { 2 } else { 8 });
        let a0_init = _mm256_mullo_epi32(_mm256_set1_epi32(w[4]), _mm256_add_epi32(cx[0], col_rnd));
        let cy = unsafe { butterfly_8(cx, w, a0_init) };

        let vlo = _mm256_set1_epi32(4);
        let vhi = _mm256_set1_epi32(if TWELVE { 4091 } else { 1019 });
        let mut clamped = [_mm_setzero_si128(); 8];
        for k in 0..8 {
            let shifted = if TWELVE { _mm256_srai_epi32::<17>(cy[k]) } else { _mm256_srai_epi32::<18>(cy[k]) };
            let c32 = _mm256_min_epi32(_mm256_max_epi32(shifted, vlo), vhi);
            clamped[k] = unsafe { trunc_i32_to_i16(c32, shuf) };
        }
        clamped
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_u16(block: &[i16; 64], qmat: &[i16; 64], twelve: bool, out: &mut [u16], stride: usize) {
        let rows = if twelve { unsafe { idct_core::<true>(block, qmat) } } else { unsafe { idct_core::<false>(block, qmat) } };
        let dp = out.as_mut_ptr();
        for (y, &row) in rows.iter().enumerate() {
            // SAFETY: caller guarantees `out.len() >= 7 * stride + 8`.
            unsafe { _mm_storeu_si128(dp.add(y * stride).cast(), row) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_le_bytes(block: &[i16; 64], qmat: &[i16; 64], twelve: bool, out: *mut u8, stride_bytes: usize) {
        let rows = if twelve { unsafe { idct_core::<true>(block, qmat) } } else { unsafe { idct_core::<false>(block, qmat) } };
        for (y, &row) in rows.iter().enumerate() {
            // SAFETY: caller guarantees 8 rows of 16 bytes at `out + y * stride_bytes` on little-endian x86_64.
            unsafe { _mm_storeu_si128(out.add(y * stride_bytes).cast(), row) };
        }
    }
}

/// Dequantises one 8x8 block (raster order) with `qmat`, inverse transforms it and writes the
/// clipped samples to `out`, `stride` samples apart. `twelve` selects the 12-bit transform
/// (4:4:4 ProRes), otherwise 10-bit.
pub fn put(block: &mut [i16; 64], qmat: &[i16; 64], twelve: bool, out: &mut [u16], stride: usize) {
    assert!(out.len() >= 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above and `out.len() >= 7 * stride + 8`.
        unsafe { avx2::put_u16(block, qmat, twelve, out, stride) };
        return;
    }
    put_scalar(block, qmat, twelve, out, stride);
}

/// Dequantises and inverse-transforms one 8x8 block directly into little-endian `u16` plane bytes.
///
/// SAFETY: `out` must be valid for 8 rows of 16 bytes spaced by `stride_bytes`.
#[inline]
pub unsafe fn put_le_bytes(block: &mut [i16; 64], qmat: &[i16; 64], twelve: bool, out: *mut u8, stride_bytes: usize, use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller checked AVX2 and guarantees output bounds.
        unsafe { avx2::put_le_bytes(block, qmat, twelve, out, stride_bytes) };
        return;
    }
    let _ = use_avx2;
    let mut tmp = [0u16; 64];
    put_scalar(block, qmat, twelve, &mut tmp, 8);
    for y in 0..8 {
        for x in 0..8 {
            let b = tmp[y * 8 + x].to_le_bytes();
            // SAFETY: caller guarantees 8 rows of 16 bytes spaced by `stride_bytes`.
            unsafe {
                *out.add(y * stride_bytes + x * 2) = b[0];
                *out.add(y * stride_bytes + x * 2 + 1) = b[1];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dc_only_row_takes_the_shortcut_rounding() {
        // 12-bit: the shortcut gives (v + 1) >> 1, where the full transform gives (32767 v + 32768) >> 16
        let mut r = [0i16; 8];
        r[0] = 1;
        row(&mut r, &W12, 16, 0, -1);
        assert_eq!(r, [1; 8]);
        let mut r = [0i16; 8];
        r[0] = 1;
        row(&mut r, &W10, 13, 2, 1);
        assert_eq!(r, [1; 8]);
    }

    #[test]
    fn a_zero_block_is_mid_grey() {
        let mut b = [0i16; 64];
        let mut out = [0u16; 64];
        put(&mut b, &[4; 64], false, &mut out, 8);
        assert!(out.iter().all(|&v| v == 512));
        let mut b = [0i16; 64];
        put(&mut b, &[4; 64], true, &mut out, 8);
        assert!(out.iter().all(|&v| v == 2048));
    }

    #[test]
    fn avx2_matches_scalar_bit_exactly() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as i32
        };
        for twelve in [false, true] {
            for case in 0..1000 {
                let mut blk = [0i16; 64];
                let mut qmat = [0i16; 64];
                for i in 0..64 {
                    qmat[i] = ((next().unsigned_abs() % 200) + 1) as i16;
                    if case % 5 == 0 {
                        // Sparse / DC-only rows
                        blk[i] = if i % 8 == 0 { (next() % 2000) as i16 } else { 0 };
                    } else if case % 5 == 1 {
                        // Mixed DC-only and non-DC rows
                        blk[i] = if (i / 8) % 2 == 0 && i % 8 != 0 { 0 } else { (next() % 500) as i16 };
                    } else if case % 5 == 2 {
                        // Extreme wrapping values
                        blk[i] = next() as i16;
                    } else {
                        blk[i] = (next() % 1024) as i16;
                    }
                }
                let mut b_scalar = blk;
                let mut b_simd = blk;
                let mut out_scalar = [0u16; 64];
                let mut out_simd = [0u16; 64];
                put_scalar(&mut b_scalar, &qmat, twelve, &mut out_scalar, 8);
                put(&mut b_simd, &qmat, twelve, &mut out_simd, 8);
                assert_eq!(out_simd, out_scalar, "twelve={twelve} case={case}");
            }
        }
    }
}
