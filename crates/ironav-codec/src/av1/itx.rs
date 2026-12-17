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
        t[..tw].copy_from_slice(&dq[i * tw..i * tw + tw]);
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
        for i in 0..h {
            tc[i] = buf[i * w + j];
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
