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

/// Inverse transforms `block` (raster order, dequantised) and writes the 8 by 8 samples of
/// `bit_depth` (8, 10 or 12) bits to `out`, `stride` samples apart; `out` must reach the last one.
pub fn put(block: &mut [i16; 64], bit_depth: u32, out: &mut [u16], stride: usize) {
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
}
