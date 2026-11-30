//! FFmpeg's simple IDCT as DV uses it: the 8x8 transform of `simple_idct_template.c` at 8 bits (with
//! its DC-only shortcut, which changes the result, so it is kept), the in-place variant the DVCPRO HD
//! field layout uses, and `ff_simple_idct248_put` of `simple_idct.c`, the 2-4-8 transform. Blocks are
//! in natural (raster) order, as FFmpeg's `-idct simple` has them on every platform.
//!
//! Copyright (c) 2001 Michael Niedermayer, Fabrice Bellard; LGPL-2.1-or-later.

/// `cos(i * pi / 16) * sqrt(2) * 2^14`: the constants of the 8x8 transform.
const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
/// `C_FIX(0.6532814824)` and `C_FIX(0.2705980501)` at 12 bits, as `simple_idct.c` computes them.
const C1: i32 = 2676;
const C2: i32 = 1108;

/// `a + k * x` in wrapping 32-bit arithmetic, as FFmpeg's `MAC` does with unsigned sums.
#[inline]
fn mac(a: u32, k: i32, x: i32) -> u32 {
    a.wrapping_add((k as u32).wrapping_mul(x as u32))
}

/// `k * x` in wrapping 32-bit arithmetic.
#[inline]
fn mul(k: i32, x: i32) -> u32 {
    (k as u32).wrapping_mul(x as u32)
}

#[inline]
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// The row pass on one row of eight coefficients, in place (`idctRowCondDC`, shift 11).
fn row_pass(row: &mut [i16]) {
    if row[1..8].iter().all(|&v| v == 0) {
        // FFmpeg's DC-only shortcut: the first value times 8 (not what the full transform gives)
        let t = ((row[0] as i32).wrapping_mul(8) & 0xffff) as u16 as i16;
        row[..8].fill(t);
        return;
    }
    let r = |k: usize| row[k] as i32;
    let (r0, r1, r2, r3, r4, r5, r6, r7) = (r(0), r(1), r(2), r(3), r(4), r(5), r(6), r(7));
    let mut a0 = mul(W4, r0).wrapping_add(1 << 10);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 = mac(a0, W2, r2);
    a1 = mac(a1, W6, r2);
    a2 = mac(a2, -W6, r2);
    a3 = mac(a3, -W2, r2);
    let mut b0 = mul(W1, r1);
    let mut b1 = mul(W3, r1);
    let mut b2 = mul(W5, r1);
    let mut b3 = mul(W7, r1);
    b0 = mac(b0, W3, r3);
    b1 = mac(b1, -W7, r3);
    b2 = mac(b2, -W1, r3);
    b3 = mac(b3, -W5, r3);
    a0 = mac(mac(a0, W4, r4), W6, r6);
    a1 = mac(mac(a1, -W4, r4), -W2, r6);
    a2 = mac(mac(a2, -W4, r4), W2, r6);
    a3 = mac(mac(a3, W4, r4), -W6, r6);
    b0 = mac(mac(b0, W5, r5), W7, r7);
    b1 = mac(mac(b1, -W1, r5), -W5, r7);
    b2 = mac(mac(b2, W7, r5), W3, r7);
    b3 = mac(mac(b3, W3, r5), -W1, r7);
    let out = [a0.wrapping_add(b0), a1.wrapping_add(b1), a2.wrapping_add(b2), a3.wrapping_add(b3), a3.wrapping_sub(b3), a2.wrapping_sub(b2), a1.wrapping_sub(b1), a0.wrapping_sub(b0)];
    // the outputs in the order of the row: 0, 1, 2, 3, 4, 5, 6, 7
    for (k, v) in [0usize, 1, 2, 3, 4, 5, 6, 7].into_iter().zip(out) {
        row[k] = ((v as i32) >> 11) as i16;
    }
}

/// The eight outputs of the column pass for a column of coefficients (`IDCT_COLS` with shift 20).
fn col_pass(c: [i32; 8]) -> [i32; 8] {
    let (c0, c1, c2, c3, c4, c5, c6, c7) = (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    // (1 << 19) / W4 is 32 in integer arithmetic
    let mut a0 = mul(W4, c0.wrapping_add((1 << 19) / W4));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 = mac(a0, W2, c2);
    a1 = mac(a1, W6, c2);
    a2 = mac(a2, -W6, c2);
    a3 = mac(a3, -W2, c2);
    let mut b0 = mul(W1, c1);
    let mut b1 = mul(W3, c1);
    let mut b2 = mul(W5, c1);
    let mut b3 = mul(W7, c1);
    b0 = mac(b0, W3, c3);
    b1 = mac(b1, -W7, c3);
    b2 = mac(b2, -W1, c3);
    b3 = mac(b3, -W5, c3);
    a0 = mac(a0, W4, c4);
    a1 = mac(a1, -W4, c4);
    a2 = mac(a2, -W4, c4);
    a3 = mac(a3, W4, c4);
    b0 = mac(b0, W5, c5);
    b1 = mac(b1, -W1, c5);
    b2 = mac(b2, W7, c5);
    b3 = mac(b3, W3, c5);
    a0 = mac(a0, W6, c6);
    a1 = mac(a1, -W2, c6);
    a2 = mac(a2, W2, c6);
    a3 = mac(a3, -W6, c6);
    b0 = mac(b0, W7, c7);
    b1 = mac(b1, -W5, c7);
    b2 = mac(b2, W3, c7);
    b3 = mac(b3, -W1, c7);
    [
        (a0.wrapping_add(b0) as i32) >> 20,
        (a1.wrapping_add(b1) as i32) >> 20,
        (a2.wrapping_add(b2) as i32) >> 20,
        (a3.wrapping_add(b3) as i32) >> 20,
        (a3.wrapping_sub(b3) as i32) >> 20,
        (a2.wrapping_sub(b2) as i32) >> 20,
        (a1.wrapping_sub(b1) as i32) >> 20,
        (a0.wrapping_sub(b0) as i32) >> 20,
    ]
}

/// The column of `blk` at `i`, as signed values.
fn column(blk: &[i16; 64], i: usize) -> [i32; 8] {
    std::array::from_fn(|k| blk[i + 8 * k] as i32)
}

/// The 8x8 simple IDCT of `blk` (natural order), written to `dst` at `off` with `stride`, clipped to
/// 8 bits (`ff_simple_idct_put_int16_8bit`).
pub fn put8(dst: &mut [u8], off: usize, stride: usize, blk: &mut [i16; 64]) {
    for i in 0..8 {
        row_pass(&mut blk[i * 8..i * 8 + 8]);
    }
    for i in 0..8 {
        let o = col_pass(column(blk, i));
        for (r, v) in o.into_iter().enumerate() {
            dst[off + r * stride + i] = clip(v);
        }
    }
}

/// The 8x8 simple IDCT of `blk`, in place, with the results stored as 16-bit values
/// (`ff_simple_idct_int16_8bit`, which the DVCPRO HD field layout clips afterwards).
pub fn idct_in_place(blk: &mut [i16; 64]) {
    for i in 0..8 {
        row_pass(&mut blk[i * 8..i * 8 + 8]);
    }
    for i in 0..8 {
        let o = col_pass(column(blk, i));
        for (r, v) in o.into_iter().enumerate() {
            blk[i + 8 * r] = v as i16;
        }
    }
}

/// One column of the 4-point transform of the 2-4-8 DCT, written to every other row of `dst`
/// (`idct4col_put`): rows 0, 2, 4 and 6 of the block at `off` with `stride`.
fn idct4col_put(dst: &mut [u8], off: usize, stride: usize, a: [i32; 4]) {
    let [a0, a1, a2, a3] = a;
    let c0 = ((a0 + a2) << 11).wrapping_add(1 << 16);
    let c2 = ((a0 - a2) << 11).wrapping_add(1 << 16);
    let c1 = a1.wrapping_mul(C1).wrapping_add(a3.wrapping_mul(C2));
    let c3 = a1.wrapping_mul(C2).wrapping_sub(a3.wrapping_mul(C1));
    dst[off] = clip(c0.wrapping_add(c1) >> 17);
    dst[off + stride] = clip(c2.wrapping_add(c3) >> 17);
    dst[off + 2 * stride] = clip(c2.wrapping_sub(c3) >> 17);
    dst[off + 3 * stride] = clip(c0.wrapping_sub(c1) >> 17);
}

/// The 2-4-8 simple IDCT of `blk` (`ff_simple_idct248_put`): the butterflies of the field pairs, the
/// 8-point transform of each row, then the 4-point transform of each column into the 8x8 output.
pub fn put248(dst: &mut [u8], off: usize, stride: usize, blk: &mut [i16; 64]) {
    for i in 0..4 {
        for k in 0..8 {
            let a0 = blk[16 * i + k] as i32;
            let a1 = blk[16 * i + 8 + k] as i32;
            blk[16 * i + k] = a0.wrapping_add(a1) as i16;
            blk[16 * i + 8 + k] = a0.wrapping_sub(a1) as i16;
        }
    }
    for i in 0..8 {
        row_pass(&mut blk[i * 8..i * 8 + 8]);
    }
    for i in 0..8 {
        let even = [blk[i] as i32, blk[i + 16] as i32, blk[i + 32] as i32, blk[i + 48] as i32];
        idct4col_put(dst, off + i, 2 * stride, even);
        let odd = [blk[8 + i] as i32, blk[24 + i] as i32, blk[40 + i] as i32, blk[56 + i] as i32];
        idct4col_put(dst, off + stride + i, 2 * stride, odd);
    }
}

/// Four rows of eight 16-bit values of `blk` from index `s`, clipped to 8 bits, written with `stride`
/// (`put_block_8x4`).
pub fn put_block_8x4(blk: &[i16; 64], s: usize, dst: &mut [u8], off: usize, stride: usize) {
    for i in 0..4 {
        for j in 0..8 {
            dst[off + i * stride + j] = clip(blk[s + i * 8 + j] as i32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_block_is_flat() {
        // DV's DC is 1024 + 4 * level, so 1044 is level 5: 1044 * 8 through the shortcut, then the
        // column pass gives 16383 * (8352 + 32) >> 20 = 130 for every pixel
        let mut blk = [0i16; 64];
        blk[0] = 1044;
        let mut out = [0u8; 64];
        put8(&mut out, 0, 8, &mut blk);
        assert!(out.iter().all(|&v| v == 130));
    }

    #[test]
    fn zero_block_is_black_when_it_has_no_offset() {
        let mut blk = [0i16; 64];
        let mut out = [0u8; 64];
        put8(&mut out, 0, 8, &mut blk);
        assert!(out.iter().all(|&v| v == 0));
    }
}
