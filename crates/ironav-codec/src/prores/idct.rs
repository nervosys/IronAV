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
    #[inline]
    unsafe fn pair_rows(a: __m128i, b: __m128i) -> __m256i {
        _mm256_set_m128i(_mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(a, b))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn pack_clamped_row(v: __m256i, vlo: __m256i, vhi: __m256i) -> __m128i {
        let c = _mm256_min_epi32(_mm256_max_epi32(v, vlo), vhi);
        _mm_packs_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256::<1>(c))
    }

    /// Zero-transpose 10-bit AVX2 IDCT using `vpmaddwd` (bit-exact to `put_scalar` for all `i16` inputs).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn idct_10_madd(block: &[i16; 64], qmat: &[i16; 64]) -> [__m128i; 8] {
        let bp = block.as_ptr();
        let qp = qmat.as_ptr();
        let q01 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.cast()), _mm256_loadu_si256(qp.cast()));
        let q23 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(16).cast()), _mm256_loadu_si256(qp.add(16).cast()));
        let q45 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(32).cast()), _mm256_loadu_si256(qp.add(32).cast()));
        let q67 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(48).cast()), _mm256_loadu_si256(qp.add(48).cast()));

        // DC-only 8x8 block fast path: only coefficient 0 is nonzero.
        let blk_ac_mask = _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let all_ac = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(q01, blk_ac_mask), q23), _mm256_or_si256(q45, q67));
        if _mm256_testz_si256(all_ac, all_ac) != 0 {
            let dc0 = (_mm256_extract_epi16::<0>(q01) as i16) as i32;
            let t = ((dc0 + 1) >> 1) as i16;
            let c0 = t.wrapping_add(8192) as i32;
            let v = ((16384u32.wrapping_mul(c0.wrapping_add(8) as u32) as i32) >> 18).clamp(4, 1019) as i16;
            return [_mm_set1_epi16(v); 8];
        }

        const W1: i16 = 22725;
        const W2: i16 = 21407;
        const W3: i16 = 19265;
        const W4: i16 = 16384;
        const W5: i16 = 12873;
        const W6: i16 = 8867;
        const W7: i16 = 4520;

        let row_ac_mask = _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1);
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi16(1);
        let row_rnd = _mm256_set1_epi32(1 << 14);

        let shuf_e04 = _mm256_setr_epi8(
            0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9,
            0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9,
        );
        let shuf_e26 = _mm256_setr_epi8(
            4, 5, 12, 13, 4, 5, 12, 13, 4, 5, 12, 13, 4, 5, 12, 13,
            4, 5, 12, 13, 4, 5, 12, 13, 4, 5, 12, 13, 4, 5, 12, 13,
        );
        let shuf_o13 = _mm256_setr_epi8(
            2, 3, 6, 7, 2, 3, 6, 7, 2, 3, 6, 7, 2, 3, 6, 7,
            2, 3, 6, 7, 2, 3, 6, 7, 2, 3, 6, 7, 2, 3, 6, 7,
        );
        let shuf_o57 = _mm256_setr_epi8(
            10, 11, 14, 15, 10, 11, 14, 15, 10, 11, 14, 15, 10, 11, 14, 15,
            10, 11, 14, 15, 10, 11, 14, 15, 10, 11, 14, 15, 10, 11, 14, 15,
        );
        let m_e04 = _mm256_setr_epi16(W4, W4, W4, -W4, W4, -W4, W4, W4, W4, W4, W4, -W4, W4, -W4, W4, W4);
        let m_e26 = _mm256_setr_epi16(W2, W6, W6, -W2, -W6, W2, -W2, -W6, W2, W6, W6, -W2, -W6, W2, -W2, -W6);
        let m_o13 = _mm256_setr_epi16(W1, W3, W3, -W7, W5, -W1, W7, -W5, W1, W3, W3, -W7, W5, -W1, W7, -W5);
        let m_o57 = _mm256_setr_epi16(W5, W7, -W1, -W5, W7, W3, W3, -W1, W5, W7, -W1, -W5, W7, W3, W3, -W1);
        let shuf_lo = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let shuf_hi = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 8, 9, 4, 5, 0, 1,
            -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 8, 9, 4, 5, 0, 1,
        );

        let dc_bcast = |q: __m256i| -> __m256i {
            // Exact `(x + 1) >> 1` for all i16 without overflow: `(x >> 1) + (x & 1)`.
            let d = _mm256_add_epi16(_mm256_srai_epi16::<1>(q), _mm256_and_si256(q, one));
            let lo = _mm256_shufflelo_epi16::<0>(d);
            _mm256_unpacklo_epi64(lo, lo)
        };

        let row_pair = |q: __m256i| -> __m256i {
            let ac = _mm256_and_si256(q, row_ac_mask);
            let eq64 = _mm256_cmpeq_epi64(ac, zero);
            let lane_dc = _mm256_and_si256(eq64, _mm256_shuffle_epi32::<0x4E>(eq64));
            let mask_bits = _mm256_movemask_epi8(lane_dc);
            if mask_bits == -1 {
                return dc_bcast(q);
            }
            let a = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_shuffle_epi8(q, shuf_e04), m_e04),
                    _mm256_madd_epi16(_mm256_shuffle_epi8(q, shuf_e26), m_e26),
                ),
                row_rnd,
            );
            let b = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(q, shuf_o13), m_o13),
                _mm256_madd_epi16(_mm256_shuffle_epi8(q, shuf_o57), m_o57),
            );
            let lo4 = _mm256_srai_epi32::<15>(_mm256_add_epi32(a, b));
            let hi4 = _mm256_srai_epi32::<15>(_mm256_sub_epi32(a, b));
            let full = _mm256_or_si256(_mm256_shuffle_epi8(lo4, shuf_lo), _mm256_shuffle_epi8(hi4, shuf_hi));
            if mask_bits != 0 {
                _mm256_blendv_epi8(full, dc_bcast(q), lane_dc)
            } else {
                full
            }
        };

        let p01 = row_pair(q01);
        let p23 = row_pair(q23);
        let p45 = row_pair(q45);
        let p67 = row_pair(q67);

        let r0 = _mm_add_epi16(_mm256_castsi256_si128(p01), _mm_set1_epi16(8192));
        let r1 = _mm256_extracti128_si256::<1>(p01);
        let r2 = _mm256_castsi256_si128(p23);
        let r3 = _mm256_extracti128_si256::<1>(p23);
        let r4 = _mm256_castsi256_si128(p45);
        let r5 = _mm256_extracti128_si256::<1>(p45);
        let r6 = _mm256_castsi256_si128(p67);
        let r7 = _mm256_extracti128_si256::<1>(p67);

        // Zero-transpose column pass over all 8 columns simultaneously via `vpmaddwd`.
        let u04 = unsafe { pair_rows(r0, r4) };
        let u26 = unsafe { pair_rows(r2, r6) };
        let u13 = unsafe { pair_rows(r1, r3) };
        let u57 = unsafe { pair_rows(r5, r7) };

        let pair = |a: i16, b: i16| _mm256_set1_epi32(((a as u16 as u32) | ((b as u16 as u32) << 16)) as i32);
        let c_rnd = _mm256_set1_epi32(16384 * 8);
        let t04_p = _mm256_add_epi32(_mm256_madd_epi16(u04, pair(W4, W4)), c_rnd);
        let t04_m = _mm256_add_epi32(_mm256_madd_epi16(u04, pair(W4, -W4)), c_rnd);
        let t26_0 = _mm256_madd_epi16(u26, pair(W2, W6));
        let t26_1 = _mm256_madd_epi16(u26, pair(W6, -W2));

        let a0 = _mm256_add_epi32(t04_p, t26_0);
        let a3 = _mm256_sub_epi32(t04_p, t26_0);
        let a1 = _mm256_add_epi32(t04_m, t26_1);
        let a2 = _mm256_sub_epi32(t04_m, t26_1);

        let b0 = _mm256_add_epi32(_mm256_madd_epi16(u13, pair(W1, W3)), _mm256_madd_epi16(u57, pair(W5, W7)));
        let b1 = _mm256_add_epi32(_mm256_madd_epi16(u13, pair(W3, -W7)), _mm256_madd_epi16(u57, pair(-W1, -W5)));
        let b2 = _mm256_add_epi32(_mm256_madd_epi16(u13, pair(W5, -W1)), _mm256_madd_epi16(u57, pair(W7, W3)));
        let b3 = _mm256_add_epi32(_mm256_madd_epi16(u13, pair(W7, -W5)), _mm256_madd_epi16(u57, pair(W3, -W1)));

        let vlo = _mm256_set1_epi32(4);
        let vhi = _mm256_set1_epi32(1019);
        [
            unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_add_epi32(a0, b0)), vlo, vhi) },
            unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_add_epi32(a1, b1)), vlo, vhi) },
            unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_add_epi32(a2, b2)), vlo, vhi) },
            unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_add_epi32(a3, b3)), vlo, vhi) },
            unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_sub_epi32(a3, b3)), vlo, vhi) },
            unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_sub_epi32(a2, b2)), vlo, vhi) },
            unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_sub_epi32(a1, b1)), vlo, vhi) },
            unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_sub_epi32(a0, b0)), vlo, vhi) },
        ]
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_u16(block: &[i16; 64], qmat: &[i16; 64], twelve: bool, out: &mut [u16], stride: usize) {
        let rows = if twelve { unsafe { idct_core::<true>(block, qmat) } } else { unsafe { idct_10_madd(block, qmat) } };
        let dp = out.as_mut_ptr();
        for (y, &row) in rows.iter().enumerate() {
            // SAFETY: caller guarantees `out.len() >= 7 * stride + 8`.
            unsafe { _mm_storeu_si128(dp.add(y * stride).cast(), row) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_dc_le_bytes(v: u16, out: *mut u8, stride_bytes: usize) {
        let row = _mm_set1_epi16(v as i16);
        for y in 0..8 {
            // SAFETY: caller guarantees 8 rows of 16 bytes at `out + y * stride_bytes` on LE x86_64.
            unsafe { _mm_storeu_si128(out.add(y * stride_bytes).cast(), row) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn clear_block(block: &mut [i16; 64]) {
        let z = _mm256_setzero_si256();
        let bp = block.as_mut_ptr();
        unsafe {
            _mm256_storeu_si256(bp.cast(), z);
            _mm256_storeu_si256(bp.add(16).cast(), z);
            _mm256_storeu_si256(bp.add(32).cast(), z);
            _mm256_storeu_si256(bp.add(48).cast(), z);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_le_bytes(block: &[i16; 64], qmat: &[i16; 64], twelve: bool, out: *mut u8, stride_bytes: usize) {
        let rows = if twelve { unsafe { idct_core::<true>(block, qmat) } } else { unsafe { idct_10_madd(block, qmat) } };
        for (y, &row) in rows.iter().enumerate() {
            // SAFETY: caller guarantees 8 rows of 16 bytes at `out + y * stride_bytes` on little-endian x86_64.
            unsafe { _mm_storeu_si128(out.add(y * stride_bytes).cast(), row) };
        }
    }

    /// Fused interior-slice 10-bit AVX2 IDCT + store + L1-hot block clear.
    /// Hoists `qmat` and all 14 shuffle/weight constants once per slice (16-32 blocks) instead of per block.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_slice_interior_10(
        blocks: &mut [i16],
        has_ac: u32,
        n_mbs: usize,
        is_luma: bool,
        qmat: &[i16; 64],
        dst_base: *mut u8,
        stride_bytes: usize,
    ) {
        const W1: i16 = 22725;
        const W2: i16 = 21407;
        const W3: i16 = 19265;
        const W4: i16 = 16384;
        const W5: i16 = 12873;
        const W6: i16 = 8867;
        const W7: i16 = 4520;

        let qp = qmat.as_ptr();
        let qm01 = _mm256_loadu_si256(qp.cast());
        let qm23 = _mm256_loadu_si256(qp.add(16).cast());
        let qm45 = _mm256_loadu_si256(qp.add(32).cast());
        let qm67 = _mm256_loadu_si256(qp.add(48).cast());
        let q0 = qmat[0] as i32;

        let row_ac_mask = _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1);
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi16(1);
        let row_rnd = _mm256_set1_epi32(1 << 14);
        let bias8192 = _mm_set1_epi16(8192);
        let c_rnd = _mm256_set1_epi32(16384 * 8);
        let vlo = _mm256_set1_epi32(4);
        let vhi = _mm256_set1_epi32(1019);

        let shuf_e04 = _mm256_setr_epi8(
            0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9,
            0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9, 0, 1, 8, 9,
        );
        let shuf_e26 = _mm256_setr_epi8(
            4, 5, 12, 13, 4, 5, 12, 13, 4, 5, 12, 13, 4, 5, 12, 13,
            4, 5, 12, 13, 4, 5, 12, 13, 4, 5, 12, 13, 4, 5, 12, 13,
        );
        let shuf_o13 = _mm256_setr_epi8(
            2, 3, 6, 7, 2, 3, 6, 7, 2, 3, 6, 7, 2, 3, 6, 7,
            2, 3, 6, 7, 2, 3, 6, 7, 2, 3, 6, 7, 2, 3, 6, 7,
        );
        let shuf_o57 = _mm256_setr_epi8(
            10, 11, 14, 15, 10, 11, 14, 15, 10, 11, 14, 15, 10, 11, 14, 15,
            10, 11, 14, 15, 10, 11, 14, 15, 10, 11, 14, 15, 10, 11, 14, 15,
        );
        let m_e04 = _mm256_setr_epi16(W4, W4, W4, -W4, W4, -W4, W4, W4, W4, W4, W4, -W4, W4, -W4, W4, W4);
        let m_e26 = _mm256_setr_epi16(W2, W6, W6, -W2, -W6, W2, -W2, -W6, W2, W6, W6, -W2, -W6, W2, -W2, -W6);
        let m_o13 = _mm256_setr_epi16(W1, W3, W3, -W7, W5, -W1, W7, -W5, W1, W3, W3, -W7, W5, -W1, W7, -W5);
        let m_o57 = _mm256_setr_epi16(W5, W7, -W1, -W5, W7, W3, W3, -W1, W5, W7, -W1, -W5, W7, W3, W3, -W1);
        let shuf_lo = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let shuf_hi = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 8, 9, 4, 5, 0, 1,
            -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 8, 9, 4, 5, 0, 1,
        );

        let pair = |a: i16, b: i16| _mm256_set1_epi32(((a as u16 as u32) | ((b as u16 as u32) << 16)) as i32);
        let pw4_p = pair(W4, W4);
        let pw4_m = pair(W4, -W4);
        let pw26_0 = pair(W2, W6);
        let pw26_1 = pair(W6, -W2);
        let pw13_0 = pair(W1, W3);
        let pw57_0 = pair(W5, W7);
        let pw37_1 = pair(W3, -W7);
        let pw15_1 = pair(-W1, -W5);
        let pw51_2 = pair(W5, -W1);
        let pw73_2 = pair(W7, W3);
        let pw75_3 = pair(W7, -W5);
        let pw31_3 = pair(W3, -W1);

        let dc_bcast = |q: __m256i| -> __m256i {
            let d = _mm256_add_epi16(_mm256_srai_epi16::<1>(q), _mm256_and_si256(q, one));
            let lo = _mm256_shufflelo_epi16::<0>(d);
            _mm256_unpacklo_epi64(lo, lo)
        };

        let row_pair = |q: __m256i| -> __m256i {
            let ac = _mm256_and_si256(q, row_ac_mask);
            let eq64 = _mm256_cmpeq_epi64(ac, zero);
            let lane_dc = _mm256_and_si256(eq64, _mm256_shuffle_epi32::<0x4E>(eq64));
            let mask_bits = _mm256_movemask_epi8(lane_dc);
            if mask_bits == -1 {
                return dc_bcast(q);
            }
            let a = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_shuffle_epi8(q, shuf_e04), m_e04),
                    _mm256_madd_epi16(_mm256_shuffle_epi8(q, shuf_e26), m_e26),
                ),
                row_rnd,
            );
            let b = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(q, shuf_o13), m_o13),
                _mm256_madd_epi16(_mm256_shuffle_epi8(q, shuf_o57), m_o57),
            );
            let lo4 = _mm256_srai_epi32::<15>(_mm256_add_epi32(a, b));
            let hi4 = _mm256_srai_epi32::<15>(_mm256_sub_epi32(a, b));
            let full = _mm256_or_si256(_mm256_shuffle_epi8(lo4, shuf_lo), _mm256_shuffle_epi8(hi4, shuf_hi));
            if mask_bits != 0 {
                _mm256_blendv_epi8(full, dc_bcast(q), lane_dc)
            } else {
                full
            }
        };

        let per = if is_luma { 4usize } else { 2usize };
        let total = n_mbs * per;
        let base_bp = blocks.as_mut_ptr();
        for blk_i in 0..total {
            let bp = base_bp.add(blk_i * 64);
            let (k, t) = if is_luma { (blk_i >> 2, blk_i & 3) } else { (blk_i >> 1, blk_i & 1) };
            let dst = if is_luma {
                let dx_bytes = (k * 16 + ((t & 1) << 3)) * 2;
                let dy_bytes = ((t & 2) << 2) * stride_bytes;
                dst_base.add(dy_bytes + dx_bytes)
            } else {
                let dx_bytes = (k * 8) * 2;
                let dy_bytes = (t << 3) * stride_bytes;
                dst_base.add(dy_bytes + dx_bytes)
            };

            if (has_ac & (1u32 << blk_i)) == 0 {
                let dc0 = (*bp as i32 * q0) as i16 as i32;
                let t0 = ((dc0 + 1) >> 1) as i16;
                let c0 = t0.wrapping_add(8192) as i32;
                let v = ((16384u32.wrapping_mul(c0.wrapping_add(8) as u32) as i32) >> 18).clamp(4, 1019) as i16;
                let row = _mm_set1_epi16(v);
                for y in 0..8 {
                    _mm_storeu_si128(dst.add(y * stride_bytes).cast(), row);
                }
                continue;
            }

            let q01 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.cast()), qm01);
            let q23 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(16).cast()), qm23);
            let q45 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(32).cast()), qm45);
            let q67 = _mm256_mullo_epi16(_mm256_loadu_si256(bp.add(48).cast()), qm67);
            // Clear block immediately while L1-hot.
            _mm256_storeu_si256(bp.cast(), zero);
            _mm256_storeu_si256(bp.add(16).cast(), zero);
            _mm256_storeu_si256(bp.add(32).cast(), zero);
            _mm256_storeu_si256(bp.add(48).cast(), zero);

            let p01 = row_pair(q01);
            let p23 = row_pair(q23);
            let p45 = row_pair(q45);
            let p67 = row_pair(q67);

            let r0 = _mm_add_epi16(_mm256_castsi256_si128(p01), bias8192);
            let r1 = _mm256_extracti128_si256::<1>(p01);
            let r2 = _mm256_castsi256_si128(p23);
            let r3 = _mm256_extracti128_si256::<1>(p23);
            let r4 = _mm256_castsi256_si128(p45);
            let r5 = _mm256_extracti128_si256::<1>(p45);
            let r6 = _mm256_castsi256_si128(p67);
            let r7 = _mm256_extracti128_si256::<1>(p67);

            let u04 = unsafe { pair_rows(r0, r4) };
            let u26 = unsafe { pair_rows(r2, r6) };
            let u13 = unsafe { pair_rows(r1, r3) };
            let u57 = unsafe { pair_rows(r5, r7) };

            let t04_p = _mm256_add_epi32(_mm256_madd_epi16(u04, pw4_p), c_rnd);
            let t04_m = _mm256_add_epi32(_mm256_madd_epi16(u04, pw4_m), c_rnd);
            let t26_0 = _mm256_madd_epi16(u26, pw26_0);
            let t26_1 = _mm256_madd_epi16(u26, pw26_1);

            let a0 = _mm256_add_epi32(t04_p, t26_0);
            let a3 = _mm256_sub_epi32(t04_p, t26_0);
            let a1 = _mm256_add_epi32(t04_m, t26_1);
            let a2 = _mm256_sub_epi32(t04_m, t26_1);

            let b0 = _mm256_add_epi32(_mm256_madd_epi16(u13, pw13_0), _mm256_madd_epi16(u57, pw57_0));
            let b1 = _mm256_add_epi32(_mm256_madd_epi16(u13, pw37_1), _mm256_madd_epi16(u57, pw15_1));
            let b2 = _mm256_add_epi32(_mm256_madd_epi16(u13, pw51_2), _mm256_madd_epi16(u57, pw73_2));
            let b3 = _mm256_add_epi32(_mm256_madd_epi16(u13, pw75_3), _mm256_madd_epi16(u57, pw31_3));

            _mm_storeu_si128(dst.cast(), unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_add_epi32(a0, b0)), vlo, vhi) });
            _mm_storeu_si128(dst.add(stride_bytes).cast(), unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_add_epi32(a1, b1)), vlo, vhi) });
            _mm_storeu_si128(dst.add(2 * stride_bytes).cast(), unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_add_epi32(a2, b2)), vlo, vhi) });
            _mm_storeu_si128(dst.add(3 * stride_bytes).cast(), unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_add_epi32(a3, b3)), vlo, vhi) });
            _mm_storeu_si128(dst.add(4 * stride_bytes).cast(), unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_sub_epi32(a3, b3)), vlo, vhi) });
            _mm_storeu_si128(dst.add(5 * stride_bytes).cast(), unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_sub_epi32(a2, b2)), vlo, vhi) });
            _mm_storeu_si128(dst.add(6 * stride_bytes).cast(), unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_sub_epi32(a1, b1)), vlo, vhi) });
            _mm_storeu_si128(dst.add(7 * stride_bytes).cast(), unsafe { pack_clamped_row(_mm256_srai_epi32::<18>(_mm256_sub_epi32(a0, b0)), vlo, vhi) });
        }
    }
}

/// Fused interior-slice 10-bit AVX2 IDCT + store + L1-hot block clear.
///
/// SAFETY: caller guarantees AVX2 support, `blocks.len() >= n_mbs * (if is_luma { 4 } else { 2 }) * 64`,
/// and `dst_base` covers 16 rows of `(n_mbs * mbw_px * 2)` bytes spaced by `stride_bytes`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn put_slice_interior_10_avx2(
    blocks: &mut [i16],
    has_ac: u32,
    n_mbs: usize,
    is_luma: bool,
    qmat: &[i16; 64],
    dst_base: *mut u8,
    stride_bytes: usize,
) {
    unsafe { avx2::put_slice_interior_10(blocks, has_ac, n_mbs, is_luma, qmat, dst_base, stride_bytes) };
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

/// Computes the constant sample value of a DC-only ProRes 8x8 block (exact match to `put_scalar`).
#[inline]
pub fn dc_sample(dc: i16, q0: i16, twelve: bool) -> u16 {
    let dc0 = (dc as i32 * q0 as i32) as i16 as i32;
    let t = ((dc0 + 1) >> 1) as i16;
    let c0 = t.wrapping_add(8192) as i32;
    if twelve {
        let v = ((32767u32.wrapping_mul(c0.wrapping_add(2) as u32) as i32) >> 17).clamp(4, 4091);
        v as u16
    } else {
        let v = ((16384u32.wrapping_mul(c0.wrapping_add(8) as u32) as i32) >> 18).clamp(4, 1019);
        v as u16
    }
}

/// Writes an 8x8 constant DC-only block directly into little-endian `u16` plane bytes.
///
/// SAFETY: `out` must be valid for 8 rows of 16 bytes spaced by `stride_bytes`.
#[inline]
pub unsafe fn put_dc_le_bytes(dc: i16, q0: i16, twelve: bool, out: *mut u8, stride_bytes: usize, use_avx2: bool) {
    let v = dc_sample(dc, q0, twelve);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 and output bounds.
        unsafe { avx2::put_dc_le_bytes(v, out, stride_bytes) };
        return;
    }
    let _ = use_avx2;
    let le = v.to_le_bytes();
    for y in 0..8 {
        let row = unsafe { out.add(y * stride_bytes) };
        for x in 0..8 {
            unsafe {
                *row.add(x * 2) = le[0];
                *row.add(x * 2 + 1) = le[1];
            }
        }
    }
}

/// Zeroes a 64-coefficient block (uses 4 AVX2 stores when `use_avx2` is true).
#[inline]
pub fn clear_block(block: &mut [i16; 64], use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2.
        unsafe { avx2::clear_block(block) };
        return;
    }
    let _ = use_avx2;
    block.fill(0);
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
