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
    pub(super) unsafe fn put_u16(block: &[i16; 64], bit_depth: u32, out: &mut [u16], stride: usize) {
        let rows = match bit_depth {
            8 => unsafe { idct_core::<8>(block) },
            10 => unsafe { idct_core::<10>(block) },
            _ => unsafe { idct_core::<12>(block) },
        };
        let dp = out.as_mut_ptr();
        for (y, &row) in rows.iter().enumerate() {
            unsafe { _mm_storeu_si128(dp.add(y * stride).cast(), row) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn put_bytes(block: &[i16; 64], bit_depth: u32, out: *mut u8, stride_bytes: usize) {
        if bit_depth == 8 {
            let rows = unsafe { idct_core::<8>(block) };
            for (y, &row) in rows.iter().enumerate() {
                let u8s = _mm_packus_epi16(row, row);
                // SAFETY: caller guarantees 8 rows of 8 bytes at `out + y * stride_bytes`.
                unsafe { _mm_storel_epi64(out.add(y * stride_bytes).cast(), u8s) };
            }
        } else {
            let rows = if bit_depth == 10 { unsafe { idct_core::<10>(block) } } else { unsafe { idct_core::<12>(block) } };
            for (y, &row) in rows.iter().enumerate() {
                // SAFETY: caller guarantees 8 rows of 16 bytes at `out + y * stride_bytes` on LE x86_64.
                unsafe { _mm_storeu_si128(out.add(y * stride_bytes).cast(), row) };
            }
        }
    }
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
