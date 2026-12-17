//! The 2D inverse transform (spec 7.13.3) over the one-dimensional transforms of `itx1d.rs`.

use super::itx1d::*;
use super::tables::*;

#[inline]
pub(super) fn clamp_value(value: i32, bit: usize) -> i32 {
    let max = ((1i64 << (bit - 1)) - 1) as i32;
    let min = (-(1i64 << (bit - 1))) as i32;
    value.clamp(min, max)
}

#[inline]
pub(super) fn half_btf(w0: i32, in0: i32, w1: i32, in1: i32, bit: usize) -> i32 {
    let result = (w0 as i64 * in0 as i64 + w1 as i64 * in1 as i64) as i32;
    round_shift(result, bit)
}

#[inline]
pub(super) fn round_shift(x: i32, bit: usize) -> i32 {
    if bit == 0 {
        x
    } else {
        (x + (1 << (bit - 1))) >> bit
    }
}

fn tx1d(kind: u8, n: u32, input: &[i32], output: &mut [i32], range: usize) {
    match (kind, n) {
        (0, 2) => av1_idct4(input, output, range),
        (0, 3) => av1_idct8(input, output, range),
        (0, 4) => av1_idct16(input, output, range),
        (0, 5) => av1_idct32(input, output, range),
        (0, 6) => av1_idct64(input, output, range),
        (1, 2) => av1_iadst4(input, output, range),
        (1, 3) => av1_iadst8(input, output, range),
        (1, 4) => av1_iadst16(input, output, range),
        (2, 2) => av1_iflipadst4(input, output, range),
        (2, 3) => av1_iflipadst8(input, output, range),
        (2, 4) => av1_iflipadst16(input, output, range),
        (3, 2) => av1_iidentity4(input, output, range),
        (3, 3) => av1_iidentity8(input, output, range),
        (3, 4) => av1_iidentity16(input, output, range),
        _ => av1_iidentity32(input, output, range),
    }
}

fn inverse_transform_buf(dq: &[i32], tx: usize, tx_type: u8, bd: u32, lossless: bool, res: &mut [i32], buf: &mut [i32]) {
    let log2w = TX_W_LOG2[tx] as u32;
    let log2h = TX_H_LOG2[tx] as u32;
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let (tw, th) = (w.min(32), h.min(32));
    let row_clamp = bd as usize + 8;
    let col_clamp = (bd as usize + 6).max(16);
    let (col_kind, row_kind) = TX_1D_KINDS[tx_type as usize];
    let rect = (log2w as i32 - log2h as i32).abs() == 1;
    let shift = TRANSFORM_ROW_SHIFT[tx] as usize;
    let mut t = [0i32; 64];
    let mut out = [0i32; 64];
    for i in 0..th {
        let row_dq = &dq[i * tw..i * tw + tw];
        if row_dq.iter().all(|&v| v == 0) {
            buf[i * w..i * w + w].fill(0);
            continue;
        }
        t[..tw].copy_from_slice(row_dq);
        if tw < w {
            t[tw..w].fill(0);
        }
        if rect {
            for v in t[..w].iter_mut() {
                *v = ((*v as i64 * 2896 + 2048) >> 12) as i32;
            }
        }
        if lossless {
            for v in t[..4].iter_mut() {
                *v >>= 2;
            }
            av1_iwht4(&t, &mut out, 0);
            for j in 0..w {
                buf[i * w + j] = round_shift(out[j], shift);
            }
        } else {
            for v in t[..w].iter_mut() {
                *v = clamp_value(*v, row_clamp);
            }
            tx1d(row_kind, log2w, &t, &mut out, row_clamp);
            for j in 0..w {
                buf[i * w + j] = clamp_value(round_shift(out[j], shift), col_clamp);
            }
        }
    }
    if th < h {
        buf[th * w..h * w].fill(0);
    }
    let mut tc = [0i32; 64];
    for j in 0..w {
        let mut nz = 0i32;
        for i in 0..h {
            let v = buf[i * w + j];
            tc[i] = v;
            nz |= v;
        }
        if nz == 0 {
            for i in 0..h {
                res[i * w + j] = 0;
            }
            continue;
        }
        if lossless {
            av1_iwht4(&tc, &mut out, 0);
            for i in 0..h {
                res[i * w + j] = out[i];
            }
        } else {
            tx1d(col_kind, log2h, &tc, &mut out, col_clamp);
            for i in 0..h {
                res[i * w + j] = round_shift(out[i], 4);
            }
        }
    }
}

/// Exact DC-only inverse DCT_DCT + add directly into `dst` (row stride `stride`).
pub fn dc_only_add(dc: i32, tx: usize, bd: u32, dst: &mut [u16], stride: usize) {
    if dc == 0 {
        return;
    }
    let log2w = TX_W_LOG2[tx] as u32;
    let log2h = TX_H_LOG2[tx] as u32;
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let row_clamp = bd as usize + 8;
    let col_clamp = (bd as usize + 6).max(16);
    let rect = (log2w as i32 - log2h as i32).abs() == 1;
    let shift = TRANSFORM_ROW_SHIFT[tx] as usize;
    let mut c = dc;
    if rect {
        c = ((c as i64 * 2896 + 2048) >> 12) as i32;
    }
    c = clamp_value(c, row_clamp);
    let r1 = clamp_value(half_btf(2896, c, 0, 0, 12), row_clamp);
    let r2 = clamp_value(round_shift(r1, shift), col_clamp);
    let c1 = clamp_value(half_btf(2896, r2, 0, 0, 12), col_clamp);
    let val = round_shift(c1, 4);
    if val == 0 {
        return;
    }
    let max = (1i32 << bd) - 1;
    let vc = val.clamp(-max, max) as i16;
    let max16 = max as i16;
    #[cfg(target_arch = "x86_64")]
    {
        if w >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above; `dst` has at least `(h-1)*stride + w` samples.
            unsafe { add_dc_avx2(dst, stride, w, h, vc, max16) };
            return;
        }
        // SAFETY: SSE2 is baseline on x86_64; `w` is a power of 2 >= 4.
        unsafe { add_dc_sse2(dst, stride, w, h, vc, max16) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..h {
        let row = &mut dst[i * stride..i * stride + w];
        for v in row {
            *v = (*v as i32 + vc as i32).clamp(0, max) as u16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn add_dc_sse2(dst: &mut [u16], stride: usize, w: usize, h: usize, vc: i16, max16: i16) {
    use std::arch::x86_64::*;
    let vd = _mm_set1_epi16(vc);
    let zero = _mm_setzero_si128();
    let vmax = _mm_set1_epi16(max16);
    let base = dst.as_mut_ptr();
    if w == 4 {
        for i in 0..h {
            let p = base.add(i * stride);
            let s = _mm_loadl_epi64(p.cast());
            let r = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(s, vd), zero), vmax);
            _mm_storel_epi64(p.cast(), r);
        }
    } else {
        for i in 0..h {
            let row = base.add(i * stride);
            let mut j = 0usize;
            while j < w {
                let p = row.add(j);
                let s = _mm_loadu_si128(p.cast());
                let r = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(s, vd), zero), vmax);
                _mm_storeu_si128(p.cast(), r);
                j += 8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_dc_avx2(dst: &mut [u16], stride: usize, w: usize, h: usize, vc: i16, max16: i16) {
    use std::arch::x86_64::*;
    let vd = _mm256_set1_epi16(vc);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi16(max16);
    let base = dst.as_mut_ptr();
    for i in 0..h {
        let row = base.add(i * stride);
        let mut j = 0usize;
        while j < w {
            let p = row.add(j);
            let s = _mm256_loadu_si256(p.cast());
            let r = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(s, vd), zero), vmax);
            _mm256_storeu_si256(p.cast(), r);
            j += 16;
        }
    }
}

/// Adds `res` (`w x h`, row-major `i32`) into `dst` (stride `stride`), clamping to `[0, max]`.
pub fn add_residual_block(dst: &mut [u16], stride: usize, res: &[i32], w: usize, h: usize, max: i32) {
    #[cfg(target_arch = "x86_64")]
    if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; `w` is a multiple of 8.
        unsafe { add_residual_avx2(dst, stride, res, w, h, max) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if w == 4 && std::arch::is_x86_feature_detected!("sse4.1") {
        // SAFETY: SSE4.1 checked above; `w == 4`.
        unsafe { add_residual_w4_sse41(dst, stride, res, h, max) };
        return;
    }
    for i in 0..h {
        let drow = &mut dst[i * stride..i * stride + w];
        let rrow = &res[i * w..i * w + w];
        for j in 0..w {
            drow[j] = (drow[j] as i32 + rrow[j]).clamp(0, max) as u16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn add_residual_w4_sse41(dst: &mut [u16], stride: usize, res: &[i32], h: usize, max: i32) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let vmax = _mm_set1_epi32(max);
    let dp = dst.as_mut_ptr();
    let rp = res.as_ptr();
    for i in 0..h {
        let p = dp.add(i * stride);
        let cur = _mm_cvtepu16_epi32(_mm_loadl_epi64(p.cast()));
        let rv = _mm_loadu_si128(rp.add(i * 4).cast());
        let sum = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(cur, rv), zero), vmax);
        _mm_storel_epi64(p.cast(), _mm_packus_epi32(sum, sum));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_residual_avx2(dst: &mut [u16], stride: usize, res: &[i32], w: usize, h: usize, max: i32) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(max);
    let dp = dst.as_mut_ptr();
    let rp = res.as_ptr();
    for i in 0..h {
        let dr = dp.add(i * stride);
        let rr = rp.add(i * w);
        let mut j = 0usize;
        while j < w {
            let p = dr.add(j);
            let cur = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
            let rv = _mm256_loadu_si256(rr.add(j).cast());
            let sum = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(cur, rv), zero), vmax);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(sum, sum), 0xD8);
            _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(packed));
            j += 8;
        }
    }
}

/// Inverse-transforms the dequantised coefficients `dq` (row-major, `min(w, 32)` wide) of a
/// transform of size `tx` and type `tx_type` into the residual `res` (row-major, `w` wide).
pub fn inverse_transform(dq: &[i32], tx: usize, tx_type: u8, bd: u32, lossless: bool, res: &mut [i32]) {
    let n = (1usize << TX_W_LOG2[tx]) * (1usize << TX_H_LOG2[tx]);
    if n <= 64 {
        let mut buf = [0i32; 64];
        inverse_transform_buf(dq, tx, tx_type, bd, lossless, res, &mut buf[..n]);
    } else if n <= 256 {
        let mut buf = [0i32; 256];
        inverse_transform_buf(dq, tx, tx_type, bd, lossless, res, &mut buf[..n]);
    } else if n <= 1024 {
        let mut buf = [0i32; 1024];
        inverse_transform_buf(dq, tx, tx_type, bd, lossless, res, &mut buf[..n]);
    } else {
        std::thread_local! {
            static LARGE: std::cell::RefCell<[i32; 64 * 64]> = const { std::cell::RefCell::new([0i32; 64 * 64]) };
        }
        LARGE.with(|cell| {
            let mut buf = cell.borrow_mut();
            inverse_transform_buf(dq, tx, tx_type, bd, lossless, res, &mut buf[..n]);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_matches_full_inverse_transform() {
        for &bd in &[8u32, 10, 12] {
            let max = (1i32 << bd) - 1;
            for tx in 0..TX_W_LOG2.len() {
                let (w, h) = (1usize << TX_W_LOG2[tx], 1usize << TX_H_LOG2[tx]);
                let (tw, th) = (w.min(32), h.min(32));
                for &dc in &[-16384i32, -513, -17, -1, 0, 1, 33, 512, 16384] {
                    let mut dq = vec![0i32; tw * th];
                    dq[0] = dc;
                    let mut res = vec![0i32; w * h];
                    inverse_transform(&dq, tx, 0, bd, false, &mut res);
                    let mut a = vec![(max / 2) as u16; w * h];
                    let mut b = a.clone();
                    dc_only_add(dc, tx, bd, &mut a, w);
                    add_residual_block(&mut b, w, &res, w, h, max);
                    assert_eq!(a, b, "bd={bd} tx={tx} dc={dc}");
                }
            }
        }
    }
}
