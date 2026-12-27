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

/// Exact DC-only inverse DCT_DCT + add directly into `u8` `dst` (row stride `stride`).
pub fn dc_only_add_u8(dc: i32, tx: usize, dst: &mut [u8], stride: usize) {
    if dc == 0 {
        return;
    }
    let log2w = TX_W_LOG2[tx] as u32;
    let log2h = TX_H_LOG2[tx] as u32;
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let row_clamp = 16usize;
    let col_clamp = 16usize;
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
    let mag = val.unsigned_abs().min(255) as u8;
    let pos = val > 0;
    #[cfg(target_arch = "x86_64")]
    {
        if w >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above; `w` is a multiple of 32.
            unsafe { add_dc_u8_avx2(dst, stride, w, h, mag, pos) };
            return;
        }
        // SAFETY: SSE2 is baseline on x86_64; `w` is a power of 2 >= 4.
        unsafe { add_dc_u8_sse2(dst, stride, w, h, mag, pos) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..h {
        let row = &mut dst[i * stride..i * stride + w];
        if pos {
            for v in row {
                *v = v.saturating_add(mag);
            }
        } else {
            for v in row {
                *v = v.saturating_sub(mag);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn add_dc_u8_sse2(dst: &mut [u8], stride: usize, w: usize, h: usize, mag: u8, pos: bool) {
    use std::arch::x86_64::*;
    let vm = _mm_set1_epi8(mag as i8);
    let base = dst.as_mut_ptr();
    if w == 4 {
        for i in 0..h {
            let p = base.add(i * stride);
            let s = _mm_cvtsi32_si128((p as *const i32).read_unaligned());
            let r = if pos { _mm_adds_epu8(s, vm) } else { _mm_subs_epu8(s, vm) };
            (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(r));
        }
    } else if w == 8 {
        for i in 0..h {
            let p = base.add(i * stride);
            let s = _mm_loadl_epi64(p.cast());
            let r = if pos { _mm_adds_epu8(s, vm) } else { _mm_subs_epu8(s, vm) };
            _mm_storel_epi64(p.cast(), r);
        }
    } else {
        for i in 0..h {
            let row = base.add(i * stride);
            let mut j = 0usize;
            while j < w {
                let p = row.add(j);
                let s = _mm_loadu_si128(p.cast());
                let r = if pos { _mm_adds_epu8(s, vm) } else { _mm_subs_epu8(s, vm) };
                _mm_storeu_si128(p.cast(), r);
                j += 16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_dc_u8_avx2(dst: &mut [u8], stride: usize, w: usize, h: usize, mag: u8, pos: bool) {
    use std::arch::x86_64::*;
    let vm = _mm256_set1_epi8(mag as i8);
    let base = dst.as_mut_ptr();
    for i in 0..h {
        let row = base.add(i * stride);
        let mut j = 0usize;
        while j < w {
            let p = row.add(j);
            let s = _mm256_loadu_si256(p.cast());
            let r = if pos { _mm256_adds_epu8(s, vm) } else { _mm256_subs_epu8(s, vm) };
            _mm256_storeu_si256(p.cast(), r);
            j += 32;
        }
    }
}

/// Adds `res` (`w x h`, row-major `i32`) into `u8` `dst` (stride `stride`), clamping to `[0, 255]`.
pub fn add_residual_block_u8(dst: &mut [u8], stride: usize, res: &[i32], w: usize, h: usize) {
    #[cfg(target_arch = "x86_64")]
    if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; `w` is a multiple of 8.
        unsafe { add_residual_u8_avx2(dst, stride, res, w, h) };
        return;
    }
    for i in 0..h {
        let drow = &mut dst[i * stride..i * stride + w];
        let rrow = &res[i * w..i * w + w];
        for j in 0..w {
            drow[j] = (drow[j] as i32 + rrow[j]).clamp(0, 255) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_residual_u8_avx2(dst: &mut [u8], stride: usize, res: &[i32], w: usize, h: usize) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let rp = res.as_ptr();
    for i in 0..h {
        let dr = dp.add(i * stride);
        let rr = rp.add(i * w);
        let mut j = 0usize;
        while j < w {
            let p = dr.add(j);
            let cur = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()));
            let rv = _mm256_loadu_si256(rr.add(j).cast());
            let sum = _mm256_add_epi32(cur, rv);
            let p16 = _mm_packs_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
            _mm_storel_epi64(p.cast(), _mm_packus_epi16(p16, p16));
            j += 8;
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

/// Whether the processor can run the transforms in `avx2_itx`.
#[cfg(target_arch = "x86_64")]
fn vector_itx() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "aarch64")]
fn vector_itx() -> bool {
    true
}

/// Inverse-transforms `dq` and adds the residual directly into `dst` (stride `stride`), clamping
/// to `[0, (1 << bd) - 1]`. Uses fused AVX2 2D transforms on all sizes up to `64x64`, `bd <= 10`,
/// `!lossless` across all 16 transform types, falling back to scalar + `add_residual_block`.
#[allow(clippy::too_many_arguments)]
pub fn inverse_transform_add(dq: &[i32], tx: usize, tx_type: u8, bd: u32, lossless: bool, dst: &mut [u16], stride: usize, res: &mut [i32]) {
    let log2w = TX_W_LOG2[tx] as u32;
    let log2h = TX_H_LOG2[tx] as u32;
    let (w, h) = (1usize << log2w, 1usize << log2h);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if !lossless && bd <= 10 && w <= 64 && h <= 64 && vector_itx() {
        let (col_kind, row_kind) = TX_1D_KINDS[tx_type as usize];
        let supported = |k: u8, l: u32| k == 0 || (k == 3 && l <= 5) || ((k == 1 || k == 2) && l <= 4);
        if supported(row_kind, log2w) && supported(col_kind, log2h) {
            // SAFETY: the processor can run them (checked above); `w, h <= 64`, `bd <= 10`, `dst` covers `h` rows of `w` samples.
            unsafe { avx2_itx::inverse_transform_add_avx2(dq, tx, row_kind, col_kind, log2w, log2h, bd, dst, stride) };
            return;
        }
    }
    inverse_transform(dq, tx, tx_type, bd, lossless, res);
    let max = (1i32 << bd) - 1;
    add_residual_block(dst, stride, res, w, h, max);
}

/// Native 8-bit fused inverse transform + residual add directly into `u8` `dst` (stride `stride`).
#[allow(clippy::too_many_arguments)]
pub fn inverse_transform_add_u8(dq: &[i32], tx: usize, tx_type: u8, lossless: bool, dst: &mut [u8], stride: usize, res: &mut [i32]) {
    let log2w = TX_W_LOG2[tx] as u32;
    let log2h = TX_H_LOG2[tx] as u32;
    let (w, h) = (1usize << log2w, 1usize << log2h);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if !lossless && w <= 64 && h <= 64 && vector_itx() {
        let (col_kind, row_kind) = TX_1D_KINDS[tx_type as usize];
        let supported = |k: u8, l: u32| k == 0 || (k == 3 && l <= 5) || ((k == 1 || k == 2) && l <= 4);
        if supported(row_kind, log2w) && supported(col_kind, log2h) {
            // SAFETY: the processor can run them (checked above); `w, h <= 64`, `dst` covers `h` rows of `w` samples.
            unsafe { avx2_itx::inverse_transform_add_u8_avx2(dq, tx, row_kind, col_kind, log2w, log2h, dst, stride) };
            return;
        }
    }
    inverse_transform(dq, tx, tx_type, 8, lossless, res);
    add_residual_block_u8(dst, stride, res, w, h);
}

/// The vector transforms, eight rows or columns at a time: AVX2, or on AArch64 the same operations
/// on pairs of NEON registers.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod avx2_itx {
    use super::super::itx1d::{COSPI_INV, SINPI_INV};
    use super::super::tables::TRANSFORM_ROW_SHIFT;
    #[cfg(target_arch = "aarch64")]
    use super::super::neon256::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[cfg(target_arch = "aarch64")]
    use super::super::neon256::butterfly as btf;

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn btf(w0: i32, in0: __m256i, w1: i32, in1: __m256i) -> __m256i {
        let p0 = _mm256_mullo_epi32(in0, _mm256_set1_epi32(w0));
        let p1 = _mm256_mullo_epi32(in1, _mm256_set1_epi32(w1));
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_set1_epi32(2048)), 12)
    }

    #[inline(always)]
    unsafe fn cl(v: __m256i, vmin: __m256i, vmax: __m256i) -> __m256i {
        _mm256_min_epi32(_mm256_max_epi32(v, vmin), vmax)
    }

    #[inline(always)]
    unsafe fn neg(v: __m256i) -> __m256i {
        _mm256_sub_epi32(_mm256_setzero_si256(), v)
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
        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);
        let u4 = _mm256_unpacklo_epi64(t4, t6);
        let u5 = _mm256_unpackhi_epi64(t4, t6);
        let u6 = _mm256_unpacklo_epi64(t5, t7);
        let u7 = _mm256_unpackhi_epi64(t5, t7);
        r[0] = _mm256_permute2x128_si256::<0x20>(u0, u4);
        r[1] = _mm256_permute2x128_si256::<0x20>(u1, u5);
        r[2] = _mm256_permute2x128_si256::<0x20>(u2, u6);
        r[3] = _mm256_permute2x128_si256::<0x20>(u3, u7);
        r[4] = _mm256_permute2x128_si256::<0x31>(u0, u4);
        r[5] = _mm256_permute2x128_si256::<0x31>(u1, u5);
        r[6] = _mm256_permute2x128_si256::<0x31>(u2, u6);
        r[7] = _mm256_permute2x128_si256::<0x31>(u3, u7);
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn idct4(x: [__m256i; 4], vmin: __m256i, vmax: __m256i) -> [__m256i; 4] {
        let s0 = btf(COSPI_INV[32], x[0], COSPI_INV[32], x[2]);
        let s1 = btf(COSPI_INV[32], x[0], -COSPI_INV[32], x[2]);
        let s2 = btf(COSPI_INV[48], x[1], -COSPI_INV[16], x[3]);
        let s3 = btf(COSPI_INV[16], x[1], COSPI_INV[48], x[3]);
        [
            cl(_mm256_add_epi32(s0, s3), vmin, vmax),
            cl(_mm256_add_epi32(s1, s2), vmin, vmax),
            cl(_mm256_sub_epi32(s1, s2), vmin, vmax),
            cl(_mm256_sub_epi32(s0, s3), vmin, vmax),
        ]
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn iadst4(x: [__m256i; 4]) -> [__m256i; 4] {
        let v2048 = _mm256_set1_epi32(2048);
        let s0 = _mm256_mullo_epi32(x[0], _mm256_set1_epi32(SINPI_INV[1]));
        let s1 = _mm256_mullo_epi32(x[0], _mm256_set1_epi32(SINPI_INV[2]));
        let s2 = _mm256_mullo_epi32(x[1], _mm256_set1_epi32(SINPI_INV[3]));
        let s3 = _mm256_mullo_epi32(x[2], _mm256_set1_epi32(SINPI_INV[4]));
        let s4 = _mm256_mullo_epi32(x[2], _mm256_set1_epi32(SINPI_INV[1]));
        let s5 = _mm256_mullo_epi32(x[3], _mm256_set1_epi32(SINPI_INV[2]));
        let s6 = _mm256_mullo_epi32(x[3], _mm256_set1_epi32(SINPI_INV[4]));
        let s7 = _mm256_add_epi32(_mm256_sub_epi32(x[0], x[2]), x[3]);
        let s0 = _mm256_add_epi32(_mm256_add_epi32(s0, s3), s5);
        let s1 = _mm256_sub_epi32(_mm256_sub_epi32(s1, s4), s6);
        let r2 = _mm256_mullo_epi32(s7, _mm256_set1_epi32(SINPI_INV[3]));
        let r0 = _mm256_add_epi32(s0, s2);
        let r1 = _mm256_add_epi32(s1, s2);
        let r3 = _mm256_sub_epi32(_mm256_add_epi32(s0, s1), s2);
        [
            _mm256_srai_epi32(_mm256_add_epi32(r0, v2048), 12),
            _mm256_srai_epi32(_mm256_add_epi32(r1, v2048), 12),
            _mm256_srai_epi32(_mm256_add_epi32(r2, v2048), 12),
            _mm256_srai_epi32(_mm256_add_epi32(r3, v2048), 12),
        ]
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn idct8(x: [__m256i; 8], vmin: __m256i, vmax: __m256i) -> [__m256i; 8] {
        let e = idct4([x[0], x[2], x[4], x[6]], vmin, vmax);
        let s2_0 = btf(COSPI_INV[56], x[1], -COSPI_INV[8], x[7]);
        let s2_1 = btf(COSPI_INV[24], x[5], -COSPI_INV[40], x[3]);
        let s2_2 = btf(COSPI_INV[40], x[5], COSPI_INV[24], x[3]);
        let s2_3 = btf(COSPI_INV[8], x[1], COSPI_INV[56], x[7]);
        let s3_0 = cl(_mm256_add_epi32(s2_0, s2_1), vmin, vmax);
        let s3_1 = cl(_mm256_sub_epi32(s2_0, s2_1), vmin, vmax);
        let s3_2 = cl(_mm256_sub_epi32(s2_3, s2_2), vmin, vmax);
        let s3_3 = cl(_mm256_add_epi32(s2_2, s2_3), vmin, vmax);
        let s4_1 = btf(-COSPI_INV[32], s3_1, COSPI_INV[32], s3_2);
        let s4_2 = btf(COSPI_INV[32], s3_1, COSPI_INV[32], s3_2);
        [
            cl(_mm256_add_epi32(e[0], s3_3), vmin, vmax),
            cl(_mm256_add_epi32(e[1], s4_2), vmin, vmax),
            cl(_mm256_add_epi32(e[2], s4_1), vmin, vmax),
            cl(_mm256_add_epi32(e[3], s3_0), vmin, vmax),
            cl(_mm256_sub_epi32(e[3], s3_0), vmin, vmax),
            cl(_mm256_sub_epi32(e[2], s4_1), vmin, vmax),
            cl(_mm256_sub_epi32(e[1], s4_2), vmin, vmax),
            cl(_mm256_sub_epi32(e[0], s3_3), vmin, vmax),
        ]
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn iadst8(x: [__m256i; 8], vmin: __m256i, vmax: __m256i) -> [__m256i; 8] {
        let s1 = [x[7], x[0], x[5], x[2], x[3], x[4], x[1], x[6]];
        let s2 = [
            btf(COSPI_INV[4], s1[0], COSPI_INV[60], s1[1]),
            btf(COSPI_INV[60], s1[0], -COSPI_INV[4], s1[1]),
            btf(COSPI_INV[20], s1[2], COSPI_INV[44], s1[3]),
            btf(COSPI_INV[44], s1[2], -COSPI_INV[20], s1[3]),
            btf(COSPI_INV[36], s1[4], COSPI_INV[28], s1[5]),
            btf(COSPI_INV[28], s1[4], -COSPI_INV[36], s1[5]),
            btf(COSPI_INV[52], s1[6], COSPI_INV[12], s1[7]),
            btf(COSPI_INV[12], s1[6], -COSPI_INV[52], s1[7]),
        ];
        let s3 = [
            cl(_mm256_add_epi32(s2[0], s2[4]), vmin, vmax),
            cl(_mm256_add_epi32(s2[1], s2[5]), vmin, vmax),
            cl(_mm256_add_epi32(s2[2], s2[6]), vmin, vmax),
            cl(_mm256_add_epi32(s2[3], s2[7]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[0], s2[4]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[1], s2[5]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[2], s2[6]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[3], s2[7]), vmin, vmax),
        ];
        let s4 = [
            s3[0],
            s3[1],
            s3[2],
            s3[3],
            btf(COSPI_INV[16], s3[4], COSPI_INV[48], s3[5]),
            btf(COSPI_INV[48], s3[4], -COSPI_INV[16], s3[5]),
            btf(-COSPI_INV[48], s3[6], COSPI_INV[16], s3[7]),
            btf(COSPI_INV[16], s3[6], COSPI_INV[48], s3[7]),
        ];
        let s5 = [
            cl(_mm256_add_epi32(s4[0], s4[2]), vmin, vmax),
            cl(_mm256_add_epi32(s4[1], s4[3]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[0], s4[2]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[1], s4[3]), vmin, vmax),
            cl(_mm256_add_epi32(s4[4], s4[6]), vmin, vmax),
            cl(_mm256_add_epi32(s4[5], s4[7]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[4], s4[6]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[5], s4[7]), vmin, vmax),
        ];
        let s6 = [
            s5[0],
            s5[1],
            btf(COSPI_INV[32], s5[2], COSPI_INV[32], s5[3]),
            btf(COSPI_INV[32], s5[2], -COSPI_INV[32], s5[3]),
            s5[4],
            s5[5],
            btf(COSPI_INV[32], s5[6], COSPI_INV[32], s5[7]),
            btf(COSPI_INV[32], s5[6], -COSPI_INV[32], s5[7]),
        ];
        [s6[0], neg(s6[4]), s6[6], neg(s6[2]), s6[3], neg(s6[7]), s6[5], neg(s6[1])]
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn idct16(x: &mut [__m256i], vmin: __m256i, vmax: __m256i) {
        let e = idct8([x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]], vmin, vmax);
        let s1 = [x[1], x[9], x[5], x[13], x[3], x[11], x[7], x[15]];
        let s2 = [
            btf(COSPI_INV[60], s1[0], -COSPI_INV[4], s1[7]),
            btf(COSPI_INV[28], s1[1], -COSPI_INV[36], s1[6]),
            btf(COSPI_INV[44], s1[2], -COSPI_INV[20], s1[5]),
            btf(COSPI_INV[12], s1[3], -COSPI_INV[52], s1[4]),
            btf(COSPI_INV[52], s1[3], COSPI_INV[12], s1[4]),
            btf(COSPI_INV[20], s1[2], COSPI_INV[44], s1[5]),
            btf(COSPI_INV[36], s1[1], COSPI_INV[28], s1[6]),
            btf(COSPI_INV[4], s1[0], COSPI_INV[60], s1[7]),
        ];
        let s3 = [
            cl(_mm256_add_epi32(s2[0], s2[1]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[0], s2[1]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[3], s2[2]), vmin, vmax),
            cl(_mm256_add_epi32(s2[2], s2[3]), vmin, vmax),
            cl(_mm256_add_epi32(s2[4], s2[5]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[4], s2[5]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[7], s2[6]), vmin, vmax),
            cl(_mm256_add_epi32(s2[6], s2[7]), vmin, vmax),
        ];
        let s4 = [
            s3[0],
            btf(-COSPI_INV[16], s3[1], COSPI_INV[48], s3[6]),
            btf(-COSPI_INV[48], s3[2], -COSPI_INV[16], s3[5]),
            s3[3],
            s3[4],
            btf(-COSPI_INV[16], s3[2], COSPI_INV[48], s3[5]),
            btf(COSPI_INV[48], s3[1], COSPI_INV[16], s3[6]),
            s3[7],
        ];
        let s5 = [
            cl(_mm256_add_epi32(s4[0], s4[3]), vmin, vmax),
            cl(_mm256_add_epi32(s4[1], s4[2]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[1], s4[2]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[0], s4[3]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[7], s4[4]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[6], s4[5]), vmin, vmax),
            cl(_mm256_add_epi32(s4[5], s4[6]), vmin, vmax),
            cl(_mm256_add_epi32(s4[4], s4[7]), vmin, vmax),
        ];
        let s6 = [
            s5[0],
            s5[1],
            btf(-COSPI_INV[32], s5[2], COSPI_INV[32], s5[5]),
            btf(-COSPI_INV[32], s5[3], COSPI_INV[32], s5[4]),
            btf(COSPI_INV[32], s5[3], COSPI_INV[32], s5[4]),
            btf(COSPI_INV[32], s5[2], COSPI_INV[32], s5[5]),
            s5[6],
            s5[7],
        ];
        for i in 0..8 {
            x[i] = cl(_mm256_add_epi32(e[i], s6[7 - i]), vmin, vmax);
            x[15 - i] = cl(_mm256_sub_epi32(e[i], s6[7 - i]), vmin, vmax);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn idct32(x: &mut [__m256i], vmin: __m256i, vmax: __m256i) {
        let mut e = [
            x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14], x[16], x[18], x[20], x[22], x[24], x[26], x[28], x[30],
        ];
        idct16(&mut e, vmin, vmax);
        let s1 = [
            x[1], x[17], x[9], x[25], x[5], x[21], x[13], x[29], x[3], x[19], x[11], x[27], x[7], x[23], x[15], x[31],
        ];
        let s2 = [
            btf(COSPI_INV[62], s1[0], -COSPI_INV[2], s1[15]),
            btf(COSPI_INV[30], s1[1], -COSPI_INV[34], s1[14]),
            btf(COSPI_INV[46], s1[2], -COSPI_INV[18], s1[13]),
            btf(COSPI_INV[14], s1[3], -COSPI_INV[50], s1[12]),
            btf(COSPI_INV[54], s1[4], -COSPI_INV[10], s1[11]),
            btf(COSPI_INV[22], s1[5], -COSPI_INV[42], s1[10]),
            btf(COSPI_INV[38], s1[6], -COSPI_INV[26], s1[9]),
            btf(COSPI_INV[6], s1[7], -COSPI_INV[58], s1[8]),
            btf(COSPI_INV[58], s1[7], COSPI_INV[6], s1[8]),
            btf(COSPI_INV[26], s1[6], COSPI_INV[38], s1[9]),
            btf(COSPI_INV[42], s1[5], COSPI_INV[22], s1[10]),
            btf(COSPI_INV[10], s1[4], COSPI_INV[54], s1[11]),
            btf(COSPI_INV[50], s1[3], COSPI_INV[14], s1[12]),
            btf(COSPI_INV[18], s1[2], COSPI_INV[46], s1[13]),
            btf(COSPI_INV[34], s1[1], COSPI_INV[30], s1[14]),
            btf(COSPI_INV[2], s1[0], COSPI_INV[62], s1[15]),
        ];
        let s3 = [
            cl(_mm256_add_epi32(s2[0], s2[1]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[0], s2[1]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[3], s2[2]), vmin, vmax),
            cl(_mm256_add_epi32(s2[2], s2[3]), vmin, vmax),
            cl(_mm256_add_epi32(s2[4], s2[5]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[4], s2[5]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[7], s2[6]), vmin, vmax),
            cl(_mm256_add_epi32(s2[6], s2[7]), vmin, vmax),
            cl(_mm256_add_epi32(s2[8], s2[9]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[8], s2[9]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[11], s2[10]), vmin, vmax),
            cl(_mm256_add_epi32(s2[10], s2[11]), vmin, vmax),
            cl(_mm256_add_epi32(s2[12], s2[13]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[12], s2[13]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[15], s2[14]), vmin, vmax),
            cl(_mm256_add_epi32(s2[14], s2[15]), vmin, vmax),
        ];
        let s4 = [
            s3[0],
            btf(-COSPI_INV[8], s3[1], COSPI_INV[56], s3[14]),
            btf(-COSPI_INV[56], s3[2], -COSPI_INV[8], s3[13]),
            s3[3],
            s3[4],
            btf(-COSPI_INV[40], s3[5], COSPI_INV[24], s3[10]),
            btf(-COSPI_INV[24], s3[6], -COSPI_INV[40], s3[9]),
            s3[7],
            s3[8],
            btf(-COSPI_INV[40], s3[6], COSPI_INV[24], s3[9]),
            btf(COSPI_INV[24], s3[5], COSPI_INV[40], s3[10]),
            s3[11],
            s3[12],
            btf(-COSPI_INV[8], s3[2], COSPI_INV[56], s3[13]),
            btf(COSPI_INV[56], s3[1], COSPI_INV[8], s3[14]),
            s3[15],
        ];
        let s5 = [
            cl(_mm256_add_epi32(s4[0], s4[3]), vmin, vmax),
            cl(_mm256_add_epi32(s4[1], s4[2]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[1], s4[2]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[0], s4[3]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[7], s4[4]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[6], s4[5]), vmin, vmax),
            cl(_mm256_add_epi32(s4[5], s4[6]), vmin, vmax),
            cl(_mm256_add_epi32(s4[4], s4[7]), vmin, vmax),
            cl(_mm256_add_epi32(s4[8], s4[11]), vmin, vmax),
            cl(_mm256_add_epi32(s4[9], s4[10]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[9], s4[10]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[8], s4[11]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[15], s4[12]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[14], s4[13]), vmin, vmax),
            cl(_mm256_add_epi32(s4[13], s4[14]), vmin, vmax),
            cl(_mm256_add_epi32(s4[12], s4[15]), vmin, vmax),
        ];
        let s6 = [
            s5[0],
            s5[1],
            btf(-COSPI_INV[16], s5[2], COSPI_INV[48], s5[13]),
            btf(-COSPI_INV[16], s5[3], COSPI_INV[48], s5[12]),
            btf(-COSPI_INV[48], s5[4], -COSPI_INV[16], s5[11]),
            btf(-COSPI_INV[48], s5[5], -COSPI_INV[16], s5[10]),
            s5[6],
            s5[7],
            s5[8],
            s5[9],
            btf(-COSPI_INV[16], s5[5], COSPI_INV[48], s5[10]),
            btf(-COSPI_INV[16], s5[4], COSPI_INV[48], s5[11]),
            btf(COSPI_INV[48], s5[3], COSPI_INV[16], s5[12]),
            btf(COSPI_INV[48], s5[2], COSPI_INV[16], s5[13]),
            s5[14],
            s5[15],
        ];
        let s7 = [
            cl(_mm256_add_epi32(s6[0], s6[7]), vmin, vmax),
            cl(_mm256_add_epi32(s6[1], s6[6]), vmin, vmax),
            cl(_mm256_add_epi32(s6[2], s6[5]), vmin, vmax),
            cl(_mm256_add_epi32(s6[3], s6[4]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[3], s6[4]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[2], s6[5]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[1], s6[6]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[0], s6[7]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[15], s6[8]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[14], s6[9]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[13], s6[10]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[12], s6[11]), vmin, vmax),
            cl(_mm256_add_epi32(s6[11], s6[12]), vmin, vmax),
            cl(_mm256_add_epi32(s6[10], s6[13]), vmin, vmax),
            cl(_mm256_add_epi32(s6[9], s6[14]), vmin, vmax),
            cl(_mm256_add_epi32(s6[8], s6[15]), vmin, vmax),
        ];
        let s8 = [
            s7[0],
            s7[1],
            s7[2],
            s7[3],
            btf(-COSPI_INV[32], s7[4], COSPI_INV[32], s7[11]),
            btf(-COSPI_INV[32], s7[5], COSPI_INV[32], s7[10]),
            btf(-COSPI_INV[32], s7[6], COSPI_INV[32], s7[9]),
            btf(-COSPI_INV[32], s7[7], COSPI_INV[32], s7[8]),
            btf(COSPI_INV[32], s7[7], COSPI_INV[32], s7[8]),
            btf(COSPI_INV[32], s7[6], COSPI_INV[32], s7[9]),
            btf(COSPI_INV[32], s7[5], COSPI_INV[32], s7[10]),
            btf(COSPI_INV[32], s7[4], COSPI_INV[32], s7[11]),
            s7[12],
            s7[13],
            s7[14],
            s7[15],
        ];
        for i in 0..16 {
            x[i] = cl(_mm256_add_epi32(e[i], s8[15 - i]), vmin, vmax);
            x[31 - i] = cl(_mm256_sub_epi32(e[i], s8[15 - i]), vmin, vmax);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn iadst16(x: &mut [__m256i], vmin: __m256i, vmax: __m256i) {
        let s1 = [x[15], x[0], x[13], x[2], x[11], x[4], x[9], x[6], x[7], x[8], x[5], x[10], x[3], x[12], x[1], x[14]];
        let s2 = [
            btf(COSPI_INV[2], s1[0], COSPI_INV[62], s1[1]),
            btf(COSPI_INV[62], s1[0], -COSPI_INV[2], s1[1]),
            btf(COSPI_INV[10], s1[2], COSPI_INV[54], s1[3]),
            btf(COSPI_INV[54], s1[2], -COSPI_INV[10], s1[3]),
            btf(COSPI_INV[18], s1[4], COSPI_INV[46], s1[5]),
            btf(COSPI_INV[46], s1[4], -COSPI_INV[18], s1[5]),
            btf(COSPI_INV[26], s1[6], COSPI_INV[38], s1[7]),
            btf(COSPI_INV[38], s1[6], -COSPI_INV[26], s1[7]),
            btf(COSPI_INV[34], s1[8], COSPI_INV[30], s1[9]),
            btf(COSPI_INV[30], s1[8], -COSPI_INV[34], s1[9]),
            btf(COSPI_INV[42], s1[10], COSPI_INV[22], s1[11]),
            btf(COSPI_INV[22], s1[10], -COSPI_INV[42], s1[11]),
            btf(COSPI_INV[50], s1[12], COSPI_INV[14], s1[13]),
            btf(COSPI_INV[14], s1[12], -COSPI_INV[50], s1[13]),
            btf(COSPI_INV[58], s1[14], COSPI_INV[6], s1[15]),
            btf(COSPI_INV[6], s1[14], -COSPI_INV[58], s1[15]),
        ];
        let s3 = [
            cl(_mm256_add_epi32(s2[0], s2[8]), vmin, vmax),
            cl(_mm256_add_epi32(s2[1], s2[9]), vmin, vmax),
            cl(_mm256_add_epi32(s2[2], s2[10]), vmin, vmax),
            cl(_mm256_add_epi32(s2[3], s2[11]), vmin, vmax),
            cl(_mm256_add_epi32(s2[4], s2[12]), vmin, vmax),
            cl(_mm256_add_epi32(s2[5], s2[13]), vmin, vmax),
            cl(_mm256_add_epi32(s2[6], s2[14]), vmin, vmax),
            cl(_mm256_add_epi32(s2[7], s2[15]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[0], s2[8]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[1], s2[9]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[2], s2[10]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[3], s2[11]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[4], s2[12]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[5], s2[13]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[6], s2[14]), vmin, vmax),
            cl(_mm256_sub_epi32(s2[7], s2[15]), vmin, vmax),
        ];
        let s4 = [
            s3[0], s3[1], s3[2], s3[3], s3[4], s3[5], s3[6], s3[7],
            btf(COSPI_INV[8], s3[8], COSPI_INV[56], s3[9]),
            btf(COSPI_INV[56], s3[8], -COSPI_INV[8], s3[9]),
            btf(COSPI_INV[40], s3[10], COSPI_INV[24], s3[11]),
            btf(COSPI_INV[24], s3[10], -COSPI_INV[40], s3[11]),
            btf(-COSPI_INV[56], s3[12], COSPI_INV[8], s3[13]),
            btf(COSPI_INV[8], s3[12], COSPI_INV[56], s3[13]),
            btf(-COSPI_INV[24], s3[14], COSPI_INV[40], s3[15]),
            btf(COSPI_INV[40], s3[14], COSPI_INV[24], s3[15]),
        ];
        let s5 = [
            cl(_mm256_add_epi32(s4[0], s4[4]), vmin, vmax),
            cl(_mm256_add_epi32(s4[1], s4[5]), vmin, vmax),
            cl(_mm256_add_epi32(s4[2], s4[6]), vmin, vmax),
            cl(_mm256_add_epi32(s4[3], s4[7]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[0], s4[4]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[1], s4[5]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[2], s4[6]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[3], s4[7]), vmin, vmax),
            cl(_mm256_add_epi32(s4[8], s4[12]), vmin, vmax),
            cl(_mm256_add_epi32(s4[9], s4[13]), vmin, vmax),
            cl(_mm256_add_epi32(s4[10], s4[14]), vmin, vmax),
            cl(_mm256_add_epi32(s4[11], s4[15]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[8], s4[12]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[9], s4[13]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[10], s4[14]), vmin, vmax),
            cl(_mm256_sub_epi32(s4[11], s4[15]), vmin, vmax),
        ];
        let s6 = [
            s5[0], s5[1], s5[2], s5[3],
            btf(COSPI_INV[16], s5[4], COSPI_INV[48], s5[5]),
            btf(COSPI_INV[48], s5[4], -COSPI_INV[16], s5[5]),
            btf(-COSPI_INV[48], s5[6], COSPI_INV[16], s5[7]),
            btf(COSPI_INV[16], s5[6], COSPI_INV[48], s5[7]),
            s5[8], s5[9], s5[10], s5[11],
            btf(COSPI_INV[16], s5[12], COSPI_INV[48], s5[13]),
            btf(COSPI_INV[48], s5[12], -COSPI_INV[16], s5[13]),
            btf(-COSPI_INV[48], s5[14], COSPI_INV[16], s5[15]),
            btf(COSPI_INV[16], s5[14], COSPI_INV[48], s5[15]),
        ];
        let s7 = [
            cl(_mm256_add_epi32(s6[0], s6[2]), vmin, vmax),
            cl(_mm256_add_epi32(s6[1], s6[3]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[0], s6[2]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[1], s6[3]), vmin, vmax),
            cl(_mm256_add_epi32(s6[4], s6[6]), vmin, vmax),
            cl(_mm256_add_epi32(s6[5], s6[7]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[4], s6[6]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[5], s6[7]), vmin, vmax),
            cl(_mm256_add_epi32(s6[8], s6[10]), vmin, vmax),
            cl(_mm256_add_epi32(s6[9], s6[11]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[8], s6[10]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[9], s6[11]), vmin, vmax),
            cl(_mm256_add_epi32(s6[12], s6[14]), vmin, vmax),
            cl(_mm256_add_epi32(s6[13], s6[15]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[12], s6[14]), vmin, vmax),
            cl(_mm256_sub_epi32(s6[13], s6[15]), vmin, vmax),
        ];
        let s8 = [
            s7[0], s7[1],
            btf(COSPI_INV[32], s7[2], COSPI_INV[32], s7[3]),
            btf(COSPI_INV[32], s7[2], -COSPI_INV[32], s7[3]),
            s7[4], s7[5],
            btf(COSPI_INV[32], s7[6], COSPI_INV[32], s7[7]),
            btf(COSPI_INV[32], s7[6], -COSPI_INV[32], s7[7]),
            s7[8], s7[9],
            btf(COSPI_INV[32], s7[10], COSPI_INV[32], s7[11]),
            btf(COSPI_INV[32], s7[10], -COSPI_INV[32], s7[11]),
            s7[12], s7[13],
            btf(COSPI_INV[32], s7[14], COSPI_INV[32], s7[15]),
            btf(COSPI_INV[32], s7[14], -COSPI_INV[32], s7[15]),
        ];
        x[0] = s8[0];
        x[1] = neg(s8[8]);
        x[2] = s8[12];
        x[3] = neg(s8[4]);
        x[4] = s8[6];
        x[5] = neg(s8[14]);
        x[6] = s8[10];
        x[7] = neg(s8[2]);
        x[8] = s8[3];
        x[9] = neg(s8[11]);
        x[10] = s8[15];
        x[11] = neg(s8[7]);
        x[12] = s8[5];
        x[13] = neg(s8[13]);
        x[14] = s8[9];
        x[15] = neg(s8[1]);
    }

    /// AVX2 64-pt IDCT matching `av1_idct64` bit-for-bit (noting that AV1 inputs `x[32..64]` are 0,
    /// yet keeping the general butterfly so it matches any 64-element input).
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn idct64(x: &mut [__m256i], vmin: __m256i, vmax: __m256i) {
        let mut e: [__m256i; 32] = std::array::from_fn(|i| x[2 * i]);
        idct32(&mut e, vmin, vmax);
        let s1 = [
            x[1], x[33], x[17], x[49], x[9], x[41], x[25], x[57],
            x[5], x[37], x[21], x[53], x[13], x[45], x[29], x[61],
            x[3], x[35], x[19], x[51], x[11], x[43], x[27], x[59],
            x[7], x[39], x[23], x[55], x[15], x[47], x[31], x[63],
        ];
        let s2 = [
            btf(COSPI_INV[63], s1[0], -COSPI_INV[1], s1[31]),
            btf(COSPI_INV[31], s1[1], -COSPI_INV[33], s1[30]),
            btf(COSPI_INV[47], s1[2], -COSPI_INV[17], s1[29]),
            btf(COSPI_INV[15], s1[3], -COSPI_INV[49], s1[28]),
            btf(COSPI_INV[55], s1[4], -COSPI_INV[9], s1[27]),
            btf(COSPI_INV[23], s1[5], -COSPI_INV[41], s1[26]),
            btf(COSPI_INV[39], s1[6], -COSPI_INV[25], s1[25]),
            btf(COSPI_INV[7], s1[7], -COSPI_INV[57], s1[24]),
            btf(COSPI_INV[59], s1[8], -COSPI_INV[5], s1[23]),
            btf(COSPI_INV[27], s1[9], -COSPI_INV[37], s1[22]),
            btf(COSPI_INV[43], s1[10], -COSPI_INV[21], s1[21]),
            btf(COSPI_INV[11], s1[11], -COSPI_INV[53], s1[20]),
            btf(COSPI_INV[51], s1[12], -COSPI_INV[13], s1[19]),
            btf(COSPI_INV[19], s1[13], -COSPI_INV[45], s1[18]),
            btf(COSPI_INV[35], s1[14], -COSPI_INV[29], s1[17]),
            btf(COSPI_INV[3], s1[15], -COSPI_INV[61], s1[16]),
            btf(COSPI_INV[61], s1[15], COSPI_INV[3], s1[16]),
            btf(COSPI_INV[29], s1[14], COSPI_INV[35], s1[17]),
            btf(COSPI_INV[45], s1[13], COSPI_INV[19], s1[18]),
            btf(COSPI_INV[13], s1[12], COSPI_INV[51], s1[19]),
            btf(COSPI_INV[53], s1[11], COSPI_INV[11], s1[20]),
            btf(COSPI_INV[21], s1[10], COSPI_INV[43], s1[21]),
            btf(COSPI_INV[37], s1[9], COSPI_INV[27], s1[22]),
            btf(COSPI_INV[5], s1[8], COSPI_INV[59], s1[23]),
            btf(COSPI_INV[57], s1[7], COSPI_INV[7], s1[24]),
            btf(COSPI_INV[25], s1[6], COSPI_INV[39], s1[25]),
            btf(COSPI_INV[41], s1[5], COSPI_INV[23], s1[26]),
            btf(COSPI_INV[9], s1[4], COSPI_INV[55], s1[27]),
            btf(COSPI_INV[49], s1[3], COSPI_INV[15], s1[28]),
            btf(COSPI_INV[17], s1[2], COSPI_INV[47], s1[29]),
            btf(COSPI_INV[33], s1[1], COSPI_INV[31], s1[30]),
            btf(COSPI_INV[1], s1[0], COSPI_INV[63], s1[31]),
        ];
        let mut s3 = [_mm256_setzero_si256(); 32];
        for k in 0..8 {
            let i = 4 * k;
            s3[i] = cl(_mm256_add_epi32(s2[i], s2[i + 1]), vmin, vmax);
            s3[i + 1] = cl(_mm256_sub_epi32(s2[i], s2[i + 1]), vmin, vmax);
            s3[i + 2] = cl(_mm256_sub_epi32(s2[i + 3], s2[i + 2]), vmin, vmax);
            s3[i + 3] = cl(_mm256_add_epi32(s2[i + 2], s2[i + 3]), vmin, vmax);
        }
        let s4 = [
            s3[0],
            btf(-COSPI_INV[4], s3[1], COSPI_INV[60], s3[30]),
            btf(-COSPI_INV[60], s3[2], -COSPI_INV[4], s3[29]),
            s3[3],
            s3[4],
            btf(-COSPI_INV[36], s3[5], COSPI_INV[28], s3[26]),
            btf(-COSPI_INV[28], s3[6], -COSPI_INV[36], s3[25]),
            s3[7],
            s3[8],
            btf(-COSPI_INV[20], s3[9], COSPI_INV[44], s3[22]),
            btf(-COSPI_INV[44], s3[10], -COSPI_INV[20], s3[21]),
            s3[11],
            s3[12],
            btf(-COSPI_INV[52], s3[13], COSPI_INV[12], s3[18]),
            btf(-COSPI_INV[12], s3[14], -COSPI_INV[52], s3[17]),
            s3[15],
            s3[16],
            btf(-COSPI_INV[52], s3[14], COSPI_INV[12], s3[17]),
            btf(COSPI_INV[12], s3[13], COSPI_INV[52], s3[18]),
            s3[19],
            s3[20],
            btf(-COSPI_INV[20], s3[10], COSPI_INV[44], s3[21]),
            btf(COSPI_INV[44], s3[9], COSPI_INV[20], s3[22]),
            s3[23],
            s3[24],
            btf(-COSPI_INV[36], s3[6], COSPI_INV[28], s3[25]),
            btf(COSPI_INV[28], s3[5], COSPI_INV[36], s3[26]),
            s3[27],
            s3[28],
            btf(-COSPI_INV[4], s3[2], COSPI_INV[60], s3[29]),
            btf(COSPI_INV[60], s3[1], COSPI_INV[4], s3[30]),
            s3[31],
        ];
        let mut s5 = [_mm256_setzero_si256(); 32];
        for k in 0..4 {
            let i = 8 * k;
            s5[i] = cl(_mm256_add_epi32(s4[i], s4[i + 3]), vmin, vmax);
            s5[i + 1] = cl(_mm256_add_epi32(s4[i + 1], s4[i + 2]), vmin, vmax);
            s5[i + 2] = cl(_mm256_sub_epi32(s4[i + 1], s4[i + 2]), vmin, vmax);
            s5[i + 3] = cl(_mm256_sub_epi32(s4[i], s4[i + 3]), vmin, vmax);
            s5[i + 4] = cl(_mm256_sub_epi32(s4[i + 7], s4[i + 4]), vmin, vmax);
            s5[i + 5] = cl(_mm256_sub_epi32(s4[i + 6], s4[i + 5]), vmin, vmax);
            s5[i + 6] = cl(_mm256_add_epi32(s4[i + 5], s4[i + 6]), vmin, vmax);
            s5[i + 7] = cl(_mm256_add_epi32(s4[i + 4], s4[i + 7]), vmin, vmax);
        }
        let s6 = [
            s5[0], s5[1],
            btf(-COSPI_INV[8], s5[2], COSPI_INV[56], s5[29]),
            btf(-COSPI_INV[8], s5[3], COSPI_INV[56], s5[28]),
            btf(-COSPI_INV[56], s5[4], -COSPI_INV[8], s5[27]),
            btf(-COSPI_INV[56], s5[5], -COSPI_INV[8], s5[26]),
            s5[6], s5[7], s5[8], s5[9],
            btf(-COSPI_INV[40], s5[10], COSPI_INV[24], s5[21]),
            btf(-COSPI_INV[40], s5[11], COSPI_INV[24], s5[20]),
            btf(-COSPI_INV[24], s5[12], -COSPI_INV[40], s5[19]),
            btf(-COSPI_INV[24], s5[13], -COSPI_INV[40], s5[18]),
            s5[14], s5[15], s5[16], s5[17],
            btf(-COSPI_INV[40], s5[13], COSPI_INV[24], s5[18]),
            btf(-COSPI_INV[40], s5[12], COSPI_INV[24], s5[19]),
            btf(COSPI_INV[24], s5[11], COSPI_INV[40], s5[20]),
            btf(COSPI_INV[24], s5[10], COSPI_INV[40], s5[21]),
            s5[22], s5[23], s5[24], s5[25],
            btf(-COSPI_INV[8], s5[5], COSPI_INV[56], s5[26]),
            btf(-COSPI_INV[8], s5[4], COSPI_INV[56], s5[27]),
            btf(COSPI_INV[56], s5[3], COSPI_INV[8], s5[28]),
            btf(COSPI_INV[56], s5[2], COSPI_INV[8], s5[29]),
            s5[30], s5[31],
        ];
        let mut s7 = [_mm256_setzero_si256(); 32];
        for k in 0..2 {
            let i = 16 * k;
            for j in 0..4 {
                s7[i + j] = cl(_mm256_add_epi32(s6[i + j], s6[i + 7 - j]), vmin, vmax);
                s7[i + 7 - j] = cl(_mm256_sub_epi32(s6[i + j], s6[i + 7 - j]), vmin, vmax);
                s7[i + 8 + j] = cl(_mm256_sub_epi32(s6[i + 15 - j], s6[i + 8 + j]), vmin, vmax);
                s7[i + 15 - j] = cl(_mm256_add_epi32(s6[i + 8 + j], s6[i + 15 - j]), vmin, vmax);
            }
        }
        let s8 = [
            s7[0], s7[1], s7[2], s7[3],
            btf(-COSPI_INV[16], s7[4], COSPI_INV[48], s7[27]),
            btf(-COSPI_INV[16], s7[5], COSPI_INV[48], s7[26]),
            btf(-COSPI_INV[16], s7[6], COSPI_INV[48], s7[25]),
            btf(-COSPI_INV[16], s7[7], COSPI_INV[48], s7[24]),
            btf(-COSPI_INV[48], s7[8], -COSPI_INV[16], s7[23]),
            btf(-COSPI_INV[48], s7[9], -COSPI_INV[16], s7[22]),
            btf(-COSPI_INV[48], s7[10], -COSPI_INV[16], s7[21]),
            btf(-COSPI_INV[48], s7[11], -COSPI_INV[16], s7[20]),
            s7[12], s7[13], s7[14], s7[15], s7[16], s7[17], s7[18], s7[19],
            btf(-COSPI_INV[16], s7[11], COSPI_INV[48], s7[20]),
            btf(-COSPI_INV[16], s7[10], COSPI_INV[48], s7[21]),
            btf(-COSPI_INV[16], s7[9], COSPI_INV[48], s7[22]),
            btf(-COSPI_INV[16], s7[8], COSPI_INV[48], s7[23]),
            btf(COSPI_INV[48], s7[7], COSPI_INV[16], s7[24]),
            btf(COSPI_INV[48], s7[6], COSPI_INV[16], s7[25]),
            btf(COSPI_INV[48], s7[5], COSPI_INV[16], s7[26]),
            btf(COSPI_INV[48], s7[4], COSPI_INV[16], s7[27]),
            s7[28], s7[29], s7[30], s7[31],
        ];
        let mut s9 = [_mm256_setzero_si256(); 32];
        for j in 0..8 {
            s9[j] = cl(_mm256_add_epi32(s8[j], s8[15 - j]), vmin, vmax);
            s9[15 - j] = cl(_mm256_sub_epi32(s8[j], s8[15 - j]), vmin, vmax);
            s9[16 + j] = cl(_mm256_sub_epi32(s8[31 - j], s8[16 + j]), vmin, vmax);
            s9[31 - j] = cl(_mm256_add_epi32(s8[16 + j], s8[31 - j]), vmin, vmax);
        }
        let mut s10 = s9;
        for j in 0..8 {
            s10[8 + j] = btf(-COSPI_INV[32], s9[8 + j], COSPI_INV[32], s9[23 - j]);
            s10[23 - j] = btf(COSPI_INV[32], s9[8 + j], COSPI_INV[32], s9[23 - j]);
        }
        for i in 0..32 {
            x[i] = cl(_mm256_add_epi32(e[i], s10[31 - i]), vmin, vmax);
            x[63 - i] = cl(_mm256_sub_epi32(e[i], s10[31 - i]), vmin, vmax);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn tx1d_x8(kind: u8, log2n: u32, v: &mut [__m256i], vmin: __m256i, vmax: __m256i) {
        match (kind, log2n) {
            (0, 2) => {
                let o = idct4([v[0], v[1], v[2], v[3]], vmin, vmax);
                v[..4].copy_from_slice(&o);
            }
            (0, 3) => {
                let o = idct8([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]], vmin, vmax);
                v[..8].copy_from_slice(&o);
            }
            (0, 4) => idct16(v, vmin, vmax),
            (0, 5) => idct32(v, vmin, vmax),
            (0, 6) => idct64(v, vmin, vmax),
            (1, 2) => {
                let o = iadst4([v[0], v[1], v[2], v[3]]);
                v[..4].copy_from_slice(&o);
            }
            (2, 2) => {
                let o = iadst4([v[0], v[1], v[2], v[3]]);
                v[0] = o[3];
                v[1] = o[2];
                v[2] = o[1];
                v[3] = o[0];
            }
            (1, 3) => {
                let o = iadst8([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]], vmin, vmax);
                v[..8].copy_from_slice(&o);
            }
            (2, 3) => {
                let o = iadst8([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]], vmin, vmax);
                for i in 0..8 {
                    v[i] = o[7 - i];
                }
            }
            (1, 4) => iadst16(v, vmin, vmax),
            (2, 4) => {
                iadst16(v, vmin, vmax);
                v[..16].reverse();
            }
            (3, 2) => {
                let m = _mm256_set1_epi32(5793);
                let rnd = _mm256_set1_epi32(2048);
                for vi in v[..4].iter_mut() {
                    *vi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(*vi, m), rnd), 12);
                }
            }
            (3, 3) => {
                for vi in v[..8].iter_mut() {
                    *vi = _mm256_slli_epi32(*vi, 1);
                }
            }
            (3, 4) => {
                let m = _mm256_set1_epi32(5793 * 2);
                let rnd = _mm256_set1_epi32(2048);
                for vi in v[..16].iter_mut() {
                    *vi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(*vi, m), rnd), 12);
                }
            }
            _ => {
                for vi in v[..32].iter_mut() {
                    *vi = _mm256_slli_epi32(*vi, 2);
                }
            }
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    #[allow(clippy::too_many_arguments)]
    unsafe fn row_pass_avx2(
        dq: &[i32],
        tx: usize,
        row_kind: u8,
        log2w: u32,
        log2h: u32,
        bd: u32,
        bp: *mut i32,
    ) {
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let (tw, th) = (w.min(32), h.min(32));
        let row_clamp = bd as usize + 8;
        let col_clamp = (bd as usize + 6).max(16);
        let rmax = _mm256_set1_epi32(((1i64 << (row_clamp - 1)) - 1) as i32);
        let rmin = _mm256_set1_epi32((-(1i64 << (row_clamp - 1))) as i32);
        let cmax = _mm256_set1_epi32(((1i64 << (col_clamp - 1)) - 1) as i32);
        let cmin = _mm256_set1_epi32((-(1i64 << (col_clamp - 1))) as i32);
        let rect = (log2w as i32 - log2h as i32).abs() == 1;
        let shift = TRANSFORM_ROW_SHIFT[tx];
        let vrect = _mm256_set1_epi32(2896);
        let v2048 = _mm256_set1_epi32(2048);
        let zero = _mm256_setzero_si256();

        std::ptr::write_bytes(bp, 0, th * w);
        let dqp = dq.as_ptr();
        let mut v = [zero; 64];

        let rstep = th.min(8);
        let mut r0 = 0usize;
        while r0 < th {
            let mut any = zero;
            if w == 4 {
                let mut t = [zero; 8];
                for k in 0..rstep {
                    let row = _mm256_castsi128_si256(_mm_loadu_si128(dqp.add((r0 + k) * 4).cast()));
                    any = _mm256_or_si256(any, row);
                    t[k] = row;
                }
                if _mm256_testz_si256(any, any) != 0 {
                    r0 += rstep;
                    continue;
                }
                transpose8x8(&mut t);
                for c in 0..4 {
                    let mut x = t[c];
                    if rect {
                        x = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(x, vrect), v2048), 12);
                    }
                    v[c] = cl(x, rmin, rmax);
                }
                tx1d_x8(row_kind, log2w, &mut v[..4], rmin, rmax);
                let mut o = [zero; 8];
                for c in 0..4 {
                    let mut x = v[c];
                    if shift == 1 {
                        x = _mm256_srai_epi32(_mm256_add_epi32(x, _mm256_set1_epi32(1)), 1);
                    } else if shift == 2 {
                        x = _mm256_srai_epi32(_mm256_add_epi32(x, _mm256_set1_epi32(2)), 2);
                    }
                    o[c] = cl(x, cmin, cmax);
                }
                transpose8x8(&mut o);
                for k in 0..rstep {
                    _mm_storeu_si128(bp.add((r0 + k) * 4).cast(), _mm256_castsi256_si128(o[k]));
                }
            } else {
                let mut c0 = 0usize;
                while c0 < tw {
                    let mut t = [zero; 8];
                    for k in 0..rstep {
                        let row = _mm256_loadu_si256(dqp.add((r0 + k) * tw + c0).cast());
                        any = _mm256_or_si256(any, row);
                        t[k] = row;
                    }
                    transpose8x8(&mut t);
                    v[c0..c0 + 8].copy_from_slice(&t);
                    c0 += 8;
                }
                if _mm256_testz_si256(any, any) != 0 {
                    r0 += rstep;
                    continue;
                }
                if rect {
                    for vc in v[..tw].iter_mut() {
                        let x = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(*vc, vrect), v2048), 12);
                        *vc = cl(x, rmin, rmax);
                    }
                } else {
                    for vc in v[..tw].iter_mut() {
                        *vc = cl(*vc, rmin, rmax);
                    }
                }
                if tw < w {
                    v[tw..w].fill(zero);
                }
                tx1d_x8(row_kind, log2w, &mut v[..w], rmin, rmax);
                let mut c0 = 0usize;
                while c0 < w {
                    let mut o = [zero; 8];
                    for k in 0..8 {
                        let mut x = v[c0 + k];
                        if shift == 1 {
                            x = _mm256_srai_epi32(_mm256_add_epi32(x, _mm256_set1_epi32(1)), 1);
                        } else if shift == 2 {
                            x = _mm256_srai_epi32(_mm256_add_epi32(x, _mm256_set1_epi32(2)), 2);
                        }
                        o[k] = cl(x, cmin, cmax);
                    }
                    transpose8x8(&mut o);
                    for k in 0..rstep {
                        _mm256_storeu_si256(bp.add((r0 + k) * w + c0).cast(), o[k]);
                    }
                    c0 += 8;
                }
            }
            r0 += rstep;
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn inverse_transform_add_avx2(
        dq: &[i32],
        tx: usize,
        row_kind: u8,
        col_kind: u8,
        log2w: u32,
        log2h: u32,
        bd: u32,
        dst: &mut [u16],
        stride: usize,
    ) {
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let th = h.min(32);
        let col_clamp = (bd as usize + 6).max(16);
        let cmax = _mm256_set1_epi32(((1i64 << (col_clamp - 1)) - 1) as i32);
        let cmin = _mm256_set1_epi32((-(1i64 << (col_clamp - 1))) as i32);
        let zero = _mm256_setzero_si256();

        let mut buf = [std::mem::MaybeUninit::<i32>::uninit(); 32 * 64];
        let bp = buf.as_mut_ptr().cast::<i32>();
        row_pass_avx2(dq, tx, row_kind, log2w, log2h, bd, bp);

        let mut v = [zero; 64];
        let max_px = (1i32 << bd) - 1;
        #[cfg(target_arch = "x86_64")]
        let vmax_px = _mm256_set1_epi32(max_px);
        let v8 = _mm256_set1_epi32(8);
        let dp = dst.as_mut_ptr();

        if w == 4 {
            let mut any = zero;
            for r in 0..th {
                let x = _mm256_castsi128_si256(_mm_loadu_si128(bp.add(r * 4).cast()));
                any = _mm256_or_si256(any, x);
                v[r] = x;
            }
            if _mm256_testz_si256(any, any) != 0 {
                return;
            }
            tx1d_x8(col_kind, log2h, &mut v[..h], cmin, cmax);
            #[cfg(target_arch = "x86_64")]
            let (zero128, vmax128) = (_mm_setzero_si128(), _mm_set1_epi32(max_px));
            for r in 0..h {
                let res = _mm256_srai_epi32(_mm256_add_epi32(v[r], v8), 4);
                let p = dp.add(r * stride);
                #[cfg(target_arch = "aarch64")]
                add_to_u16::<false>(p, res, max_px);
                #[cfg(target_arch = "x86_64")]
                {
                    let cur = _mm_cvtepu16_epi32(_mm_loadl_epi64(p.cast()));
                    let sum = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(cur, _mm256_castsi256_si128(res)), zero128), vmax128);
                    _mm_storel_epi64(p.cast(), _mm_packus_epi32(sum, sum));
                }
            }
        } else {
            let mut c0 = 0usize;
            while c0 < w {
                let mut any = zero;
                for r in 0..th {
                    let x = _mm256_loadu_si256(bp.add(r * w + c0).cast());
                    any = _mm256_or_si256(any, x);
                    v[r] = x;
                }
                if _mm256_testz_si256(any, any) != 0 {
                    c0 += 8;
                    continue;
                }
                if th < h {
                    v[th..h].fill(zero);
                }
                tx1d_x8(col_kind, log2h, &mut v[..h], cmin, cmax);
                for r in 0..h {
                    let res = _mm256_srai_epi32(_mm256_add_epi32(v[r], v8), 4);
                    let p = dp.add(r * stride + c0);
                    #[cfg(target_arch = "aarch64")]
                    add_to_u16::<true>(p, res, max_px);
                    #[cfg(target_arch = "x86_64")]
                    {
                        let cur = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
                        let sum = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(cur, res), zero), vmax_px);
                        let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(sum, sum), 0xD8);
                        _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(packed));
                    }
                }
                c0 += 8;
            }
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn inverse_transform_add_u8_avx2(
        dq: &[i32],
        tx: usize,
        row_kind: u8,
        col_kind: u8,
        log2w: u32,
        log2h: u32,
        dst: &mut [u8],
        stride: usize,
    ) {
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let th = h.min(32);
        let cmax = _mm256_set1_epi32(32767);
        let cmin = _mm256_set1_epi32(-32768);
        let zero = _mm256_setzero_si256();

        let mut buf = [std::mem::MaybeUninit::<i32>::uninit(); 32 * 64];
        let bp = buf.as_mut_ptr().cast::<i32>();
        row_pass_avx2(dq, tx, row_kind, log2w, log2h, 8, bp);

        let mut v = [zero; 64];
        let v8 = _mm256_set1_epi32(8);
        let dp = dst.as_mut_ptr();

        if w == 4 {
            let mut any = zero;
            for r in 0..th {
                let x = _mm256_castsi128_si256(_mm_loadu_si128(bp.add(r * 4).cast()));
                any = _mm256_or_si256(any, x);
                v[r] = x;
            }
            if _mm256_testz_si256(any, any) != 0 {
                return;
            }
            tx1d_x8(col_kind, log2h, &mut v[..h], cmin, cmax);
            for r in 0..h {
                let res = _mm256_srai_epi32(_mm256_add_epi32(v[r], v8), 4);
                let p = dp.add(r * stride);
                #[cfg(target_arch = "aarch64")]
                add_to_u8::<false>(p, res);
                #[cfg(target_arch = "x86_64")]
                {
                    let cur = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((p as *const i32).read_unaligned()));
                    let sum = _mm_add_epi32(cur, _mm256_castsi256_si128(res));
                    let p16 = _mm_packs_epi32(sum, sum);
                    (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)));
                }
            }
        } else {
            let mut c0 = 0usize;
            while c0 < w {
                let mut any = zero;
                for r in 0..th {
                    let x = _mm256_loadu_si256(bp.add(r * w + c0).cast());
                    any = _mm256_or_si256(any, x);
                    v[r] = x;
                }
                if _mm256_testz_si256(any, any) != 0 {
                    c0 += 8;
                    continue;
                }
                if th < h {
                    v[th..h].fill(zero);
                }
                tx1d_x8(col_kind, log2h, &mut v[..h], cmin, cmax);
                for r in 0..h {
                    let res = _mm256_srai_epi32(_mm256_add_epi32(v[r], v8), 4);
                    let p = dp.add(r * stride + c0);
                    #[cfg(target_arch = "aarch64")]
                    add_to_u8::<true>(p, res);
                    #[cfg(target_arch = "x86_64")]
                    {
                        let cur = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()));
                        let sum = _mm256_add_epi32(cur, res);
                        let p16 = _mm_packs_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
                        _mm_storel_epi64(p.cast(), _mm_packus_epi16(p16, p16));
                    }
                }
                c0 += 8;
            }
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

    #[test]
    fn avx2_itx_add_matches_scalar_all_sizes_and_types() {
        let mut state = 0x9E37_79B9u32;
        let mut next = || -> i32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state as i32) >> 18
        };
        for &bd in &[8u32, 10] {
            let max = (1i32 << bd) - 1;
            for tx in 0..TX_W_LOG2.len() {
                let (w, h) = (1usize << TX_W_LOG2[tx], 1usize << TX_H_LOG2[tx]);
                let (tw, th) = (w.min(32), h.min(32));
                for tx_type in 0..TX_1D_KINDS.len() as u8 {
                    let (col_kind, row_kind) = TX_1D_KINDS[tx_type as usize];
                    // Skip invalid combinations (spec only uses DCT for 64, and ADST up to 16).
                    if (w == 64 && row_kind != 0) || (h == 64 && col_kind != 0) {
                        continue;
                    }
                    if (w == 32 && (row_kind == 1 || row_kind == 2)) || (h == 32 && (col_kind == 1 || col_kind == 2)) {
                        continue;
                    }
                    let mut dq = vec![0i32; tw * th];
                    // Fill both dense and sparse rows.
                    for i in 0..th {
                        if i % 3 == 2 && th > 4 {
                            continue;
                        }
                        for j in 0..tw {
                            dq[i * tw + j] = next();
                        }
                    }
                    let stride = w + 5;
                    let mut a: Vec<u16> = (0..stride * h).map(|k| ((k * 37) as i32 & max) as u16).collect();
                    let mut b = a.clone();
                    let mut res = vec![0i32; w * h];
                    inverse_transform_add(&dq, tx, tx_type, bd, false, &mut a, stride, &mut res);
                    inverse_transform(&dq, tx, tx_type, bd, false, &mut res);
                    add_residual_block(&mut b, stride, &res, w, h, max);
                    assert_eq!(a, b, "bd={bd} tx={tx} ({w}x{h}) tx_type={tx_type}");
                    if bd == 8 {
                        let mut a8: Vec<u8> = (0..stride * h).map(|k| ((k * 37) as i32 & 255) as u8).collect();
                        let mut b8 = a8.clone();
                        inverse_transform_add_u8(&dq, tx, tx_type, false, &mut a8, stride, &mut res);
                        add_residual_block_u8(&mut b8, stride, &res, w, h);
                        assert_eq!(a8, b8, "u8 tx={tx} ({w}x{h}) tx_type={tx_type}");
                    }
                }
            }
        }
        // Verify dc_only_add_u8 across all tx sizes and signed DC values.
        for tx in 0..TX_W_LOG2.len() {
            let (w, h) = (1usize << TX_W_LOG2[tx], 1usize << TX_H_LOG2[tx]);
            let (tw, th) = (w.min(32), h.min(32));
            for &dc in &[-16384i32, -513, -17, -1, 0, 1, 33, 512, 16384] {
                let mut dq = vec![0i32; tw * th];
                dq[0] = dc;
                let mut res = vec![0i32; w * h];
                inverse_transform(&dq, tx, 0, 8, false, &mut res);
                let mut a = vec![128u8; w * h];
                let mut b = a.clone();
                dc_only_add_u8(dc, tx, &mut a, w);
                add_residual_block_u8(&mut b, w, &res, w, h);
                assert_eq!(a, b, "dc_u8 tx={tx} dc={dc}");
            }
        }
    }
}
