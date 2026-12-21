//! The inverse transform of FFmpeg's DNxHD decoder: its simple IDCT (`simple_idct_template.c`,
//! Michael Niedermayer, LGPL-2.1-or-later) with the 8-bit, 10-bit and 12-bit constants, 16-bit
//! coefficients and a clipped put. The integer arithmetic wraps where the C code's does, and the
//! shortcut for rows whose only nonzero coefficient is the DC is kept, as it rounds differently
//! from the full transform. `idct_put` is what FFmpeg selects with `-idct simple` (the C
//! functions; the SIMD ones it uses on x86 give the same samples).

/// Constants of one bit depth.
struct Params {
    w: [i32; 8],
    row_shift: i32,
    col_shift: i32,
    dc_shift: i32,
    max: i32,
}

const P8: Params = Params { w: [0, 22725, 21407, 19266, 16383, 12873, 8867, 4520], row_shift: 11, col_shift: 20, dc_shift: 3, max: 255 };
const P10: Params = Params { w: [0, 22725, 21407, 19265, 16384, 12873, 8867, 4520], row_shift: 12, col_shift: 19, dc_shift: 2, max: 1023 };
const P12: Params = Params { w: [0, 45451, 42813, 38531, 32767, 25746, 17734, 9041], row_shift: 16, col_shift: 17, dc_shift: -1, max: 4095 };

#[inline]
fn mul(c: i32, x: i32) -> i32 {
    c.wrapping_mul(x)
}

/// One row of 8 coefficients, in place.
fn row(r: &mut [i16], p: &Params) {
    if r[1..].iter().all(|&x| x == 0) {
        let r0 = r[0] as i32;
        let t = if p.dc_shift >= 0 { r0.wrapping_mul(1 << p.dc_shift) } else { (r0 + (1 << (-p.dc_shift - 1))) >> -p.dc_shift };
        r.fill(t as i16);
        return;
    }
    let (w, x) = (&p.w, |i: usize| r[i] as i32);
    let mut a0 = mul(w[4], x(0)).wrapping_add(1 << (p.row_shift - 1));
    let (mut a1, mut a2, mut a3) = (a0, a0, a0);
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
    let s = p.row_shift;
    r[0] = (a0.wrapping_add(b0) >> s) as i16;
    r[7] = (a0.wrapping_sub(b0) >> s) as i16;
    r[1] = (a1.wrapping_add(b1) >> s) as i16;
    r[6] = (a1.wrapping_sub(b1) >> s) as i16;
    r[2] = (a2.wrapping_add(b2) >> s) as i16;
    r[5] = (a2.wrapping_sub(b2) >> s) as i16;
    r[3] = (a3.wrapping_add(b3) >> s) as i16;
    r[4] = (a3.wrapping_sub(b3) >> s) as i16;
}

/// Column `i` of the block, transformed and clipped into `out` (`stride` apart).
fn col_put(b: &[i16; 64], i: usize, p: &Params, out: &mut [u16], stride: usize) {
    let (w, c) = (&p.w, |k: usize| b[i + 8 * k] as i32);
    let mut a0 = mul(w[4], c(0).wrapping_add((1 << (p.col_shift - 1)) / w[4]));
    let (mut a1, mut a2, mut a3) = (a0, a0, a0);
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
    let s = p.col_shift;
    let o = [a0.wrapping_add(b0), a1.wrapping_add(b1), a2.wrapping_add(b2), a3.wrapping_add(b3), a3.wrapping_sub(b3), a2.wrapping_sub(b2), a1.wrapping_sub(b1), a0.wrapping_sub(b0)];
    for (k, v) in o.iter().enumerate() {
        out[k * stride] = (v >> s).clamp(0, p.max) as u16;
    }
}

fn put_scalar(block: &mut [i16; 64], bit_depth: u32, out: &mut [u16], stride: usize) {
    let p = match bit_depth {
        8 => &P8,
        10 => &P10,
        _ => &P12,
    };
    for i in 0..8 {
        row(&mut block[i * 8..i * 8 + 8], p);
    }
    for i in 0..8 {
        col_put(block, i, p, &mut out[i..], stride);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{P10, P12, P8};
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
    unsafe fn idct_core<const BD: u32>(block: &[i16; 64]) -> [__m128i; 8] {
        let bp = block.as_ptr();
        let r = [
            _mm_loadu_si128(bp.cast()),
            _mm_loadu_si128(bp.add(8).cast()),
            _mm_loadu_si128(bp.add(16).cast()),
            _mm_loadu_si128(bp.add(24).cast()),
            _mm_loadu_si128(bp.add(32).cast()),
            _mm_loadu_si128(bp.add(40).cast()),
            _mm_loadu_si128(bp.add(48).cast()),
            _mm_loadu_si128(bp.add(56).cast()),
        ];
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
        let dc_val16 = match BD {
            8 => _mm_slli_epi16::<3>(c[0]),
            10 => _mm_slli_epi16::<2>(c[0]),
            _ => unsafe { trunc_i32_to_i16(_mm256_srai_epi32::<1>(_mm256_add_epi32(x0, _mm256_set1_epi32(1))), shuf) },
        };

        let w = match BD {
            8 => &P8.w,
            10 => &P10.w,
            _ => &P12.w,
        };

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
            let rnd = _mm256_set1_epi32(match BD {
                8 => 1 << 10,
                10 => 1 << 11,
                _ => 1 << 15,
            });
            let a0_init = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_set1_epi32(w[4]), x[0]), rnd);
            let y = unsafe { butterfly_8(x, w, a0_init) };
            let mut out = [_mm_setzero_si128(); 8];
            for k in 0..8 {
                let shifted = match BD {
                    8 => _mm256_srai_epi32::<11>(y[k]),
                    10 => _mm256_srai_epi32::<12>(y[k]),
                    _ => _mm256_srai_epi32::<16>(y[k]),
                };
                let v16 = unsafe { trunc_i32_to_i16(shifted, shuf) };
                out[k] = if dc_bits != 0 { _mm_blendv_epi8(v16, dc_val16, dc_mask) } else { v16 };
            }
            out
        };

        let rows = unsafe { transpose_8x8_i16(row_out) };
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
        let col_rnd = _mm256_set1_epi32(match BD {
            8 => (1 << 19) / P8.w[4],
            10 => (1 << 18) / P10.w[4],
            _ => (1 << 16) / P12.w[4],
        });
        let a0_init = _mm256_mullo_epi32(_mm256_set1_epi32(w[4]), _mm256_add_epi32(cx[0], col_rnd));
        let cy = unsafe { butterfly_8(cx, w, a0_init) };

        let zero = _mm256_setzero_si256();
        let vhi = _mm256_set1_epi32(match BD {
            8 => 255,
            10 => 1023,
            _ => 4095,
        });
        let mut clamped = [_mm_setzero_si128(); 8];
        for k in 0..8 {
            let shifted = match BD {
                8 => _mm256_srai_epi32::<20>(cy[k]),
                10 => _mm256_srai_epi32::<19>(cy[k]),
                _ => _mm256_srai_epi32::<17>(cy[k]),
            };
            let c32 = _mm256_min_epi32(_mm256_max_epi32(shifted, zero), vhi);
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
    unsafe fn pack_clamped_row(v: __m256i, zero: __m256i, vhi: __m256i) -> __m128i {
        let c = _mm256_min_epi32(_mm256_max_epi32(v, zero), vhi);
        _mm_packs_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256::<1>(c))
    }

    /// Zero-transpose 8-bit and 10-bit AVX2 IDCT using `vpmaddwd` (bit-exact to `put_scalar` for all `i16` inputs).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn idct_madd<const BD: u32>(block: &[i16; 64]) -> [__m128i; 8] {
        let bp = block.as_ptr();
        let q01 = _mm256_loadu_si256(bp.cast());
        let q23 = _mm256_loadu_si256(bp.add(16).cast());
        let q45 = _mm256_loadu_si256(bp.add(32).cast());
        let q67 = _mm256_loadu_si256(bp.add(48).cast());

        let w1: i16 = 22725;
        let w2: i16 = 21407;
        let w3: i16 = if BD == 8 { 19266 } else { 19265 };
        let w4: i16 = if BD == 8 { 16383 } else { 16384 };
        let w5: i16 = 12873;
        let w6: i16 = 8867;
        let w7: i16 = 4520;
        let col_rnd: i32 = if BD == 8 { (1 << 19) / 16383 } else { (1 << 18) / 16384 };
        let max_val: i32 = if BD == 8 { 255 } else { 1023 };

        // DC-only 8x8 block fast path.
        let blk_ac_mask = _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let all_ac = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(q01, blk_ac_mask), q23), _mm256_or_si256(q45, q67));
        if _mm256_testz_si256(all_ac, all_ac) != 0 {
            let dc0 = (_mm256_extract_epi16::<0>(q01) as i16) as i32;
            let t = dc0.wrapping_mul(if BD == 8 { 8 } else { 4 }) as i16;
            let v = ((w4 as i32).wrapping_mul((t as i32).wrapping_add(col_rnd)) >> if BD == 8 { 20 } else { 19 }).clamp(0, max_val) as i16;
            return [_mm_set1_epi16(v); 8];
        }

        let row_ac_mask = _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1);
        let zero = _mm256_setzero_si256();
        let row_rnd = _mm256_set1_epi32(if BD == 8 { 1 << 10 } else { 1 << 11 });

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
        let m_e04 = _mm256_setr_epi16(w4, w4, w4, -w4, w4, -w4, w4, w4, w4, w4, w4, -w4, w4, -w4, w4, w4);
        let m_e26 = _mm256_setr_epi16(w2, w6, w6, -w2, -w6, w2, -w2, -w6, w2, w6, w6, -w2, -w6, w2, -w2, -w6);
        let m_o13 = _mm256_setr_epi16(w1, w3, w3, -w7, w5, -w1, w7, -w5, w1, w3, w3, -w7, w5, -w1, w7, -w5);
        let m_o57 = _mm256_setr_epi16(w5, w7, -w1, -w5, w7, w3, w3, -w1, w5, w7, -w1, -w5, w7, w3, w3, -w1);
        let shuf_lo = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let shuf_hi = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 8, 9, 4, 5, 0, 1,
            -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 8, 9, 4, 5, 0, 1,
        );

        let dc_bcast = |q: __m256i| -> __m256i {
            let d = if BD == 8 { _mm256_slli_epi16::<3>(q) } else { _mm256_slli_epi16::<2>(q) };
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
            let sum = _mm256_add_epi32(a, b);
            let dif = _mm256_sub_epi32(a, b);
            let (lo4, hi4) = if BD == 8 {
                (_mm256_srai_epi32::<11>(sum), _mm256_srai_epi32::<11>(dif))
            } else {
                (_mm256_srai_epi32::<12>(sum), _mm256_srai_epi32::<12>(dif))
            };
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

        let r0 = _mm256_castsi256_si128(p01);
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

        let pair = |a: i16, b: i16| _mm256_set1_epi32(((a as u16 as u32) | ((b as u16 as u32) << 16)) as i32);
        let c_rnd = _mm256_set1_epi32((w4 as i32).wrapping_mul(col_rnd));
        let t04_p = _mm256_add_epi32(_mm256_madd_epi16(u04, pair(w4, w4)), c_rnd);
        let t04_m = _mm256_add_epi32(_mm256_madd_epi16(u04, pair(w4, -w4)), c_rnd);
        let t26_0 = _mm256_madd_epi16(u26, pair(w2, w6));
        let t26_1 = _mm256_madd_epi16(u26, pair(w6, -w2));

        let a0 = _mm256_add_epi32(t04_p, t26_0);
        let a3 = _mm256_sub_epi32(t04_p, t26_0);
        let a1 = _mm256_add_epi32(t04_m, t26_1);
        let a2 = _mm256_sub_epi32(t04_m, t26_1);

        let b0 = _mm256_add_epi32(_mm256_madd_epi16(u13, pair(w1, w3)), _mm256_madd_epi16(u57, pair(w5, w7)));
        let b1 = _mm256_add_epi32(_mm256_madd_epi16(u13, pair(w3, -w7)), _mm256_madd_epi16(u57, pair(-w1, -w5)));
        let b2 = _mm256_add_epi32(_mm256_madd_epi16(u13, pair(w5, -w1)), _mm256_madd_epi16(u57, pair(w7, w3)));
        let b3 = _mm256_add_epi32(_mm256_madd_epi16(u13, pair(w7, -w5)), _mm256_madd_epi16(u57, pair(w3, -w1)));

        let vhi = _mm256_set1_epi32(max_val);
        let shift = |v: __m256i| if BD == 8 { _mm256_srai_epi32::<20>(v) } else { _mm256_srai_epi32::<19>(v) };
        [
            unsafe { pack_clamped_row(shift(_mm256_add_epi32(a0, b0)), zero, vhi) },
            unsafe { pack_clamped_row(shift(_mm256_add_epi32(a1, b1)), zero, vhi) },
            unsafe { pack_clamped_row(shift(_mm256_add_epi32(a2, b2)), zero, vhi) },
            unsafe { pack_clamped_row(shift(_mm256_add_epi32(a3, b3)), zero, vhi) },
            unsafe { pack_clamped_row(shift(_mm256_sub_epi32(a3, b3)), zero, vhi) },
            unsafe { pack_clamped_row(shift(_mm256_sub_epi32(a2, b2)), zero, vhi) },
            unsafe { pack_clamped_row(shift(_mm256_sub_epi32(a1, b1)), zero, vhi) },
            unsafe { pack_clamped_row(shift(_mm256_sub_epi32(a0, b0)), zero, vhi) },
        ]
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_u16(block: &[i16; 64], bit_depth: u32, out: &mut [u16], stride: usize) {
        let rows = match bit_depth {
            8 => unsafe { idct_madd::<8>(block) },
            10 => unsafe { idct_madd::<10>(block) },
            _ => unsafe { idct_core::<12>(block) },
        };
        let dp = out.as_mut_ptr();
        for (y, &row) in rows.iter().enumerate() {
            unsafe { _mm_storeu_si128(dp.add(y * stride).cast(), row) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_dc_bytes(v: u16, bit_depth: u32, out: *mut u8, stride_bytes: usize) {
        if bit_depth == 8 {
            let row = _mm_set1_epi8(v as i8);
            for y in 0..8 {
                unsafe { _mm_storel_epi64(out.add(y * stride_bytes).cast(), row) };
            }
        } else {
            let row = _mm_set1_epi16(v as i16);
            for y in 0..8 {
                unsafe { _mm_storeu_si128(out.add(y * stride_bytes).cast(), row) };
            }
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
    pub(super) unsafe fn put_bytes(block: &[i16; 64], bit_depth: u32, out: *mut u8, stride_bytes: usize) {
        if bit_depth == 8 {
            let rows = unsafe { idct_madd::<8>(block) };
            for (y, &row) in rows.iter().enumerate() {
                let u8s = _mm_packus_epi16(row, row);
                // SAFETY: caller guarantees 8 rows of 8 bytes at `out + y * stride_bytes`.
                unsafe { _mm_storel_epi64(out.add(y * stride_bytes).cast(), u8s) };
            }
        } else {
            let rows = if bit_depth == 10 { unsafe { idct_madd::<10>(block) } } else { unsafe { idct_core::<12>(block) } };
            for (y, &row) in rows.iter().enumerate() {
                // SAFETY: caller guarantees 8 rows of 16 bytes at `out + y * stride_bytes` on LE x86_64.
                unsafe { _mm_storeu_si128(out.add(y * stride_bytes).cast(), row) };
            }
        }
    }

    /// Fused interior progressive macroblock AVX2 IDCT + store + L1-hot block clear for 8-bit and 10-bit.
    /// Hoists all shuffle/weight constants once across all 8 or 12 blocks of the macroblock.
    #[target_feature(enable = "avx2")]
    unsafe fn put_mb_madd<const BD: u32>(
        blocks: &mut [[i16; 64]; 12],
        has_ac: &[bool; 12],
        is_444: bool,
        l_top: *mut u8,
        l_stride: usize,
        c1_top: *mut u8,
        c2_top: *mut u8,
        c_stride: usize,
    ) {
        let w1: i16 = 22725;
        let w2: i16 = 21407;
        let w3: i16 = if BD == 8 { 19266 } else { 19265 };
        let w4: i16 = if BD == 8 { 16383 } else { 16384 };
        let w5: i16 = 12873;
        let w6: i16 = 8867;
        let w7: i16 = 4520;
        let col_rnd: i32 = if BD == 8 { (1 << 19) / 16383 } else { (1 << 18) / 16384 };
        let max_val: i32 = if BD == 8 { 255 } else { 1023 };

        let row_ac_mask = _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1);
        let zero = _mm256_setzero_si256();
        let row_rnd = _mm256_set1_epi32(if BD == 8 { 1 << 10 } else { 1 << 11 });
        let c_rnd = _mm256_set1_epi32((w4 as i32).wrapping_mul(col_rnd));
        let vhi = _mm256_set1_epi32(max_val);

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
        let m_e04 = _mm256_setr_epi16(w4, w4, w4, -w4, w4, -w4, w4, w4, w4, w4, w4, -w4, w4, -w4, w4, w4);
        let m_e26 = _mm256_setr_epi16(w2, w6, w6, -w2, -w6, w2, -w2, -w6, w2, w6, w6, -w2, -w6, w2, -w2, -w6);
        let m_o13 = _mm256_setr_epi16(w1, w3, w3, -w7, w5, -w1, w7, -w5, w1, w3, w3, -w7, w5, -w1, w7, -w5);
        let m_o57 = _mm256_setr_epi16(w5, w7, -w1, -w5, w7, w3, w3, -w1, w5, w7, -w1, -w5, w7, w3, w3, -w1);
        let shuf_lo = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let shuf_hi = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 8, 9, 4, 5, 0, 1,
            -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 8, 9, 4, 5, 0, 1,
        );

        let pair = |a: i16, b: i16| _mm256_set1_epi32(((a as u16 as u32) | ((b as u16 as u32) << 16)) as i32);
        let pw4_p = pair(w4, w4);
        let pw4_m = pair(w4, -w4);
        let pw26_0 = pair(w2, w6);
        let pw26_1 = pair(w6, -w2);
        let pw13_0 = pair(w1, w3);
        let pw57_0 = pair(w5, w7);
        let pw37_1 = pair(w3, -w7);
        let pw15_1 = pair(-w1, -w5);
        let pw51_2 = pair(w5, -w1);
        let pw73_2 = pair(w7, w3);
        let pw75_3 = pair(w7, -w5);
        let pw31_3 = pair(w3, -w1);

        let dc_bcast = |q: __m256i| -> __m256i {
            let d = if BD == 8 { _mm256_slli_epi16::<3>(q) } else { _mm256_slli_epi16::<2>(q) };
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
            let sum = _mm256_add_epi32(a, b);
            let dif = _mm256_sub_epi32(a, b);
            let (lo4, hi4) = if BD == 8 {
                (_mm256_srai_epi32::<11>(sum), _mm256_srai_epi32::<11>(dif))
            } else {
                (_mm256_srai_epi32::<12>(sum), _mm256_srai_epi32::<12>(dif))
            };
            let full = _mm256_or_si256(_mm256_shuffle_epi8(lo4, shuf_lo), _mm256_shuffle_epi8(hi4, shuf_hi));
            if mask_bits != 0 {
                _mm256_blendv_epi8(full, dc_bcast(q), lane_dc)
            } else {
                full
            }
        };

        let shift_col = |v: __m256i| if BD == 8 { _mm256_srai_epi32::<20>(v) } else { _mm256_srai_epi32::<19>(v) };

        let do_block = |blk: &mut [i16; 64], ac: bool, dst: *mut u8, stride: usize| {
            let bp = blk.as_mut_ptr();
            if !ac {
                let dc0 = *bp as i32;
                let t = dc0.wrapping_mul(if BD == 8 { 8 } else { 4 }) as i16;
                let v = ((w4 as i32).wrapping_mul((t as i32).wrapping_add(col_rnd)) >> if BD == 8 { 20 } else { 19 }).clamp(0, max_val);
                if BD == 8 {
                    let row = _mm_set1_epi8(v as i8);
                    for y in 0..8 {
                        _mm_storel_epi64(dst.add(y * stride).cast(), row);
                    }
                } else {
                    let row = _mm_set1_epi16(v as i16);
                    for y in 0..8 {
                        _mm_storeu_si128(dst.add(y * stride).cast(), row);
                    }
                }
                return;
            }

            let q01 = _mm256_loadu_si256(bp.cast());
            let q23 = _mm256_loadu_si256(bp.add(16).cast());
            let q45 = _mm256_loadu_si256(bp.add(32).cast());
            let q67 = _mm256_loadu_si256(bp.add(48).cast());
            _mm256_storeu_si256(bp.cast(), zero);
            _mm256_storeu_si256(bp.add(16).cast(), zero);
            _mm256_storeu_si256(bp.add(32).cast(), zero);
            _mm256_storeu_si256(bp.add(48).cast(), zero);

            let p01 = row_pair(q01);
            let p23 = row_pair(q23);
            let p45 = row_pair(q45);
            let p67 = row_pair(q67);

            let u04 = unsafe { pair_rows(_mm256_castsi256_si128(p01), _mm256_castsi256_si128(p45)) };
            let u26 = unsafe { pair_rows(_mm256_castsi256_si128(p23), _mm256_castsi256_si128(p67)) };
            let u13 = unsafe { pair_rows(_mm256_extracti128_si256::<1>(p01), _mm256_extracti128_si256::<1>(p23)) };
            let u57 = unsafe { pair_rows(_mm256_extracti128_si256::<1>(p45), _mm256_extracti128_si256::<1>(p67)) };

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

            let rows = [
                unsafe { pack_clamped_row(shift_col(_mm256_add_epi32(a0, b0)), zero, vhi) },
                unsafe { pack_clamped_row(shift_col(_mm256_add_epi32(a1, b1)), zero, vhi) },
                unsafe { pack_clamped_row(shift_col(_mm256_add_epi32(a2, b2)), zero, vhi) },
                unsafe { pack_clamped_row(shift_col(_mm256_add_epi32(a3, b3)), zero, vhi) },
                unsafe { pack_clamped_row(shift_col(_mm256_sub_epi32(a3, b3)), zero, vhi) },
                unsafe { pack_clamped_row(shift_col(_mm256_sub_epi32(a2, b2)), zero, vhi) },
                unsafe { pack_clamped_row(shift_col(_mm256_sub_epi32(a1, b1)), zero, vhi) },
                unsafe { pack_clamped_row(shift_col(_mm256_sub_epi32(a0, b0)), zero, vhi) },
            ];
            if BD == 8 {
                for (y, &r) in rows.iter().enumerate() {
                    _mm_storel_epi64(dst.add(y * stride).cast(), _mm_packus_epi16(r, r));
                }
            } else {
                for (y, &r) in rows.iter().enumerate() {
                    _mm_storeu_si128(dst.add(y * stride).cast(), r);
                }
            }
        };

        let bps = if BD == 8 { 1usize } else { 2usize };
        let l_bot = l_top.add(8 * l_stride);
        let c1_bot = c1_top.add(8 * c_stride);
        let c2_bot = c2_top.add(8 * c_stride);
        if !is_444 {
            do_block(&mut blocks[0], has_ac[0], l_top, l_stride);
            do_block(&mut blocks[1], has_ac[1], l_top.add(8 * bps), l_stride);
            do_block(&mut blocks[4], has_ac[4], l_bot, l_stride);
            do_block(&mut blocks[5], has_ac[5], l_bot.add(8 * bps), l_stride);
            do_block(&mut blocks[2], has_ac[2], c1_top, c_stride);
            do_block(&mut blocks[3], has_ac[3], c2_top, c_stride);
            do_block(&mut blocks[6], has_ac[6], c1_bot, c_stride);
            do_block(&mut blocks[7], has_ac[7], c2_bot, c_stride);
        } else {
            do_block(&mut blocks[0], has_ac[0], l_top, l_stride);
            do_block(&mut blocks[1], has_ac[1], l_top.add(8 * bps), l_stride);
            do_block(&mut blocks[6], has_ac[6], l_bot, l_stride);
            do_block(&mut blocks[7], has_ac[7], l_bot.add(8 * bps), l_stride);
            do_block(&mut blocks[2], has_ac[2], c1_top, c_stride);
            do_block(&mut blocks[3], has_ac[3], c1_top.add(8 * bps), c_stride);
            do_block(&mut blocks[8], has_ac[8], c1_bot, c_stride);
            do_block(&mut blocks[9], has_ac[9], c1_bot.add(8 * bps), c_stride);
            do_block(&mut blocks[4], has_ac[4], c2_top, c_stride);
            do_block(&mut blocks[5], has_ac[5], c2_top.add(8 * bps), c_stride);
            do_block(&mut blocks[10], has_ac[10], c2_bot, c_stride);
            do_block(&mut blocks[11], has_ac[11], c2_bot.add(8 * bps), c_stride);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_mb_interior(
        blocks: &mut [[i16; 64]; 12],
        has_ac: &[bool; 12],
        bd: u32,
        is_444: bool,
        l_top: *mut u8,
        l_stride: usize,
        c1_top: *mut u8,
        c2_top: *mut u8,
        c_stride: usize,
    ) {
        if bd == 8 {
            unsafe { put_mb_madd::<8>(blocks, has_ac, is_444, l_top, l_stride, c1_top, c2_top, c_stride) };
        } else if bd == 10 {
            unsafe { put_mb_madd::<10>(blocks, has_ac, is_444, l_top, l_stride, c1_top, c2_top, c_stride) };
        } else {
            let bps = 2usize;
            let l_bot = l_top.add(8 * l_stride);
            let c1_bot = c1_top.add(8 * c_stride);
            let c2_bot = c2_top.add(8 * c_stride);
            let do12 = |blk: &mut [i16; 64], ac: bool, dst: *mut u8, stride: usize| {
                if ac {
                    unsafe { put_bytes(blk, 12, dst, stride) };
                    unsafe { clear_block(blk) };
                } else {
                    let v = super::dc_sample(blk[0], 12);
                    unsafe { put_dc_bytes(v, 12, dst, stride) };
                }
            };
            if !is_444 {
                do12(&mut blocks[0], has_ac[0], l_top, l_stride);
                do12(&mut blocks[1], has_ac[1], l_top.add(8 * bps), l_stride);
                do12(&mut blocks[4], has_ac[4], l_bot, l_stride);
                do12(&mut blocks[5], has_ac[5], l_bot.add(8 * bps), l_stride);
                do12(&mut blocks[2], has_ac[2], c1_top, c_stride);
                do12(&mut blocks[3], has_ac[3], c2_top, c_stride);
                do12(&mut blocks[6], has_ac[6], c1_bot, c_stride);
                do12(&mut blocks[7], has_ac[7], c2_bot, c_stride);
            } else {
                do12(&mut blocks[0], has_ac[0], l_top, l_stride);
                do12(&mut blocks[1], has_ac[1], l_top.add(8 * bps), l_stride);
                do12(&mut blocks[6], has_ac[6], l_bot, l_stride);
                do12(&mut blocks[7], has_ac[7], l_bot.add(8 * bps), l_stride);
                do12(&mut blocks[2], has_ac[2], c1_top, c_stride);
                do12(&mut blocks[3], has_ac[3], c1_top.add(8 * bps), c_stride);
                do12(&mut blocks[8], has_ac[8], c1_bot, c_stride);
                do12(&mut blocks[9], has_ac[9], c1_bot.add(8 * bps), c_stride);
                do12(&mut blocks[4], has_ac[4], c2_top, c_stride);
                do12(&mut blocks[5], has_ac[5], c2_top.add(8 * bps), c_stride);
                do12(&mut blocks[10], has_ac[10], c2_bot, c_stride);
                do12(&mut blocks[11], has_ac[11], c2_bot.add(8 * bps), c_stride);
            }
        }
    }
}

/// Fused interior progressive macroblock AVX2 IDCT + store + L1-hot block clear.
///
/// SAFETY: caller verified AVX2 support and that the full 16x16 luma and chroma macroblock fits
/// within the destination planes.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn put_mb_interior_avx2(
    blocks: &mut [[i16; 64]; 12],
    has_ac: &[bool; 12],
    bd: u32,
    is_444: bool,
    l_top: *mut u8,
    l_stride: usize,
    c1_top: *mut u8,
    c2_top: *mut u8,
    c_stride: usize,
) {
    unsafe { avx2::put_mb_interior(blocks, has_ac, bd, is_444, l_top, l_stride, c1_top, c2_top, c_stride) };
}

/// Inverse transforms `block` (raster order, dequantised) and writes the 8 by 8 samples of
/// `bit_depth` (8, 10 or 12) bits to `out`, `stride` samples apart; `out` must reach the last one.
pub fn put(block: &mut [i16; 64], bit_depth: u32, out: &mut [u16], stride: usize) {
    assert!(out.len() >= 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above and `out.len() >= 7 * stride + 8`.
        unsafe { avx2::put_u16(block, bit_depth, out, stride) };
        return;
    }
    put_scalar(block, bit_depth, out, stride);
}

/// Computes the constant sample value of a DC-only DNxHD/DNxHR 8x8 block (exact match to `put_scalar`).
#[inline]
pub fn dc_sample(dc: i16, bit_depth: u32) -> u16 {
    let dc0 = dc as i32;
    match bit_depth {
        8 => {
            let t = dc0.wrapping_mul(8) as i16 as i32;
            let col_rnd = (1 << 19) / P8.w[4];
            (P8.w[4].wrapping_mul(t.wrapping_add(col_rnd)) >> 20).clamp(0, 255) as u16
        }
        10 => {
            let t = dc0.wrapping_mul(4) as i16 as i32;
            let col_rnd = (1 << 18) / P10.w[4];
            (P10.w[4].wrapping_mul(t.wrapping_add(col_rnd)) >> 19).clamp(0, 1023) as u16
        }
        _ => {
            let t = ((dc0 + 1) >> 1) as i16 as i32;
            let col_rnd = (1 << 16) / P12.w[4];
            (P12.w[4].wrapping_mul(t.wrapping_add(col_rnd)) >> 17).clamp(0, 4095) as u16
        }
    }
}

/// Writes an 8x8 constant DC-only block directly into output plane bytes.
///
/// SAFETY: `out` must be valid for 8 rows of `8 * bps` bytes spaced by `stride_bytes`.
#[inline]
pub unsafe fn put_dc_bytes(dc: i16, bit_depth: u32, out: *mut u8, stride_bytes: usize, use_avx2: bool) {
    let v = dc_sample(dc, bit_depth);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 and output bounds.
        unsafe { avx2::put_dc_bytes(v, bit_depth, out, stride_bytes) };
        return;
    }
    let _ = use_avx2;
    if bit_depth == 8 {
        let b = v as u8;
        for y in 0..8 {
            let row = unsafe { out.add(y * stride_bytes) };
            for x in 0..8 {
                unsafe { *row.add(x) = b };
            }
        }
    } else {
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

/// Inverse transforms `block` directly into output plane bytes (`u8` when `bit_depth == 8`,
/// little-endian `u16` otherwise).
///
/// SAFETY: `out` must be valid for 8 rows of `8 * bps` bytes spaced by `stride_bytes`.
#[inline]
pub unsafe fn put_bytes(block: &mut [i16; 64], bit_depth: u32, out: *mut u8, stride_bytes: usize, use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 and output bounds.
        unsafe { avx2::put_bytes(block, bit_depth, out, stride_bytes) };
        return;
    }
    let _ = use_avx2;
    let mut tmp = [0u16; 64];
    put_scalar(block, bit_depth, &mut tmp, 8);
    if bit_depth == 8 {
        for y in 0..8 {
            for x in 0..8 {
                unsafe { *out.add(y * stride_bytes + x) = tmp[y * 8 + x] as u8 };
            }
        }
    } else {
        for y in 0..8 {
            for x in 0..8 {
                let le = tmp[y * 8 + x].to_le_bytes();
                unsafe {
                    *out.add(y * stride_bytes + x * 2) = le[0];
                    *out.add(y * stride_bytes + x * 2 + 1) = le[1];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dc_only_block_is_flat() {
        for (bd, dc, want) in [(8, 64, 8u16), (10, 400, 50), (12, 1600, 200)] {
            let mut b = [0i16; 64];
            b[0] = dc;
            let mut out = [0u16; 64];
            put(&mut b, bd, &mut out, 8);
            assert!(out.iter().all(|&v| v == want), "{bd}: {out:?}");
        }
    }

    #[test]
    fn samples_clip_to_the_depth() {
        let mut b = [0i16; 64];
        b[0] = 8000;
        b[8] = 8000;
        let mut out = [0u16; 64];
        put(&mut b, 10, &mut out, 8);
        assert_eq!(out.iter().max(), Some(&1023));
        let mut b = [0i16; 64];
        b[0] = -8000;
        put(&mut b, 12, &mut out, 8);
        assert!(out[..8].iter().all(|&v| v == 0));
    }

    #[test]
    fn avx2_matches_scalar_bit_exactly() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as i32
        };
        for bd in [8u32, 10, 12] {
            for case in 0..1000 {
                let mut blk = [0i16; 64];
                for i in 0..64 {
                    if case % 5 == 0 {
                        blk[i] = if i % 8 == 0 { (next() % 4096) as i16 } else { 0 };
                    } else if case % 5 == 1 {
                        blk[i] = if (i / 8) % 2 == 0 && i % 8 != 0 { 0 } else { (next() % 1024) as i16 };
                    } else if case % 5 == 2 {
                        blk[i] = next() as i16;
                    } else {
                        blk[i] = (next() % 2048) as i16;
                    }
                }
                let mut b_scalar = blk;
                let mut b_simd = blk;
                let mut out_scalar = [0u16; 64];
                let mut out_simd = [0u16; 64];
                put_scalar(&mut b_scalar, bd, &mut out_scalar, 8);
                put(&mut b_simd, bd, &mut out_simd, 8);
                assert_eq!(out_simd, out_scalar, "bd={bd} case={case}");
            }
        }
    }
}
