//! What WMV2 adds to the MS-MPEG4 reconstruction: its own 8x8 IDCT, the 8x4 and 4x8 transforms of
//! adaptive block transforms, the "mspel" half-sample filters, and the deblocking filter. Translated
//! from FFmpeg's `wmv2dsp.c`, `wmv2dec.c`, `simple_idct.c` and `h263dsp.c` (Michael Niedermayer and the
//! FFmpeg developers, LGPL-2.1-or-later).

use crate::mpeg4::idct;
use crate::mpeg4::mc::Plane;

const W0: i32 = 2048;
const W1: i32 = 2841;
const W2: i32 = 2676;
const W3: i32 = 2408;
const W5: i32 = 1609;
const W6: i32 = 1108;
const W7: i32 = 565;

fn s_mul(x: i32) -> i32 {
    x.wrapping_mul(181).wrapping_add(128) >> 8
}

fn idct_row(b: &mut [i16]) {
    let v = |i: usize| b[i] as i32;
    let a1 = W1 * v(1) + W7 * v(7);
    let a7 = W7 * v(1) - W1 * v(7);
    let a5 = W5 * v(5) + W3 * v(3);
    let a3 = W3 * v(5) - W5 * v(3);
    let a2 = W2 * v(2) + W6 * v(6);
    let a6 = W6 * v(2) - W2 * v(6);
    let a0 = W0 * v(0) + W0 * v(4);
    let a4 = W0 * v(0) - W0 * v(4);
    let s1 = s_mul(a1 - a5 + a7 - a3);
    let s2 = s_mul(a1 - a5 - a7 + a3);
    let r = 1 << 7;
    b[0] = ((a0 + a2 + a1 + a5 + r) >> 8) as i16;
    b[1] = ((a4 + a6 + s1 + r) >> 8) as i16;
    b[2] = ((a4 - a6 + s2 + r) >> 8) as i16;
    b[3] = ((a0 - a2 + a7 + a3 + r) >> 8) as i16;
    b[4] = ((a0 - a2 - a7 - a3 + r) >> 8) as i16;
    b[5] = ((a4 - a6 - s2 + r) >> 8) as i16;
    b[6] = ((a4 + a6 - s1 + r) >> 8) as i16;
    b[7] = ((a0 + a2 - a1 - a5 + r) >> 8) as i16;
}

fn idct_col(b: &mut [i16; 64], c: usize) {
    let v = |i: usize| b[8 * i + c] as i32;
    let a1 = (W1 * v(1) + W7 * v(7) + 4) >> 3;
    let a7 = (W7 * v(1) - W1 * v(7) + 4) >> 3;
    let a5 = (W5 * v(5) + W3 * v(3) + 4) >> 3;
    let a3 = (W3 * v(5) - W5 * v(3) + 4) >> 3;
    let a2 = (W2 * v(2) + W6 * v(6) + 4) >> 3;
    let a6 = (W6 * v(2) - W2 * v(6) + 4) >> 3;
    let a0 = (W0 * v(0) + W0 * v(4)) >> 3;
    let a4 = (W0 * v(0) - W0 * v(4)) >> 3;
    let s1 = s_mul(a1 - a5 + a7 - a3);
    let s2 = s_mul(a1 - a5 - a7 + a3);
    let r = 1 << 13;
    let out = [
        (a0 + a2 + a1 + a5 + r) >> 14,
        (a4 + a6 + s1 + r) >> 14,
        (a4 - a6 + s2 + r) >> 14,
        (a0 - a2 + a7 + a3 + r) >> 14,
        (a0 - a2 - a7 - a3 + r) >> 14,
        (a4 - a6 - s2 + r) >> 14,
        (a4 + a6 - s1 + r) >> 14,
        (a0 + a2 - a1 - a5 + r) >> 14,
    ];
    for (i, o) in out.iter().enumerate() {
        b[8 * i + c] = *o as i16;
    }
}

fn transform(block: &mut [i16; 64]) {
    for i in 0..8 {
        idct_row(&mut block[i * 8..i * 8 + 8]);
    }
    for c in 0..8 {
        idct_col(block, c);
    }
}

/// WMV2's IDCT of `block` into the 8x8 block at `dst` (intra).
pub(super) fn put(block: &mut [i16; 64], dst: &mut [u8], stride: usize) {
    transform(block);
    for r in 0..8 {
        for c in 0..8 {
            dst[r * stride + c] = block[r * 8 + c].clamp(0, 255) as u8;
        }
    }
}

/// WMV2's IDCT of `block` added to the 8x8 block at `dst` (inter).
pub(super) fn add(block: &mut [i16; 64], dst: &mut [u8], stride: usize) {
    transform(block);
    for r in 0..8 {
        for c in 0..8 {
            let p = dst[r * stride + c] as i32;
            dst[r * stride + c] = (p + block[r * 8 + c] as i32).clamp(0, 255) as u8;
        }
    }
}

const C1: i32 = 3784;
const C2: i32 = 1567;
const C3: i32 = 2896;
const C_SHIFT: u32 = 17;
const R1: i32 = 30274;
const R2: i32 = 12540;
const R3: i32 = 23170;
const R_SHIFT: u32 = 11;

/// The 4-point column transform of column `c` (rows 0 to 3) added to `dst` at column `c`.
fn idct4col_add(dst: &mut [u8], stride: usize, c: usize, block: &[i16; 64]) {
    let (a0, a1, a2, a3) = (block[c] as i32, block[8 + c] as i32, block[16 + c] as i32, block[24 + c] as i32);
    let rnd = 1 << (C_SHIFT - 1);
    let c0 = (a0 + a2) * C3 + rnd;
    let c2 = (a0 - a2) * C3 + rnd;
    let c1 = a1 * C1 + a3 * C2;
    let c3 = a1 * C2 - a3 * C1;
    for (r, v) in [(c0 + c1) >> C_SHIFT, (c2 + c3) >> C_SHIFT, (c2 - c3) >> C_SHIFT, (c0 - c1) >> C_SHIFT].into_iter().enumerate() {
        let p = &mut dst[r * stride + c];
        *p = (*p as i32 + v).clamp(0, 255) as u8;
    }
}

/// The 4-point row transform of the first four coefficients of a row, in place.
fn idct4row(row: &mut [i16]) {
    let (a0, a1, a2, a3) = (row[0] as i32, row[1] as i32, row[2] as i32, row[3] as i32);
    let rnd = 1 << (R_SHIFT - 1);
    let c0 = (a0 + a2).wrapping_mul(R3).wrapping_add(rnd);
    let c2 = (a0 - a2).wrapping_mul(R3).wrapping_add(rnd);
    let c1 = a1.wrapping_mul(R1).wrapping_add(a3.wrapping_mul(R2));
    let c3 = a1.wrapping_mul(R2).wrapping_sub(a3.wrapping_mul(R1));
    row[0] = (c0.wrapping_add(c1) >> R_SHIFT) as i16;
    row[1] = (c2.wrapping_add(c3) >> R_SHIFT) as i16;
    row[2] = (c2.wrapping_sub(c3) >> R_SHIFT) as i16;
    row[3] = (c0.wrapping_sub(c1) >> R_SHIFT) as i16;
}

/// `ff_simple_idct84_add`: an 8 wide, 4 high block (the transform of an 8x4 coded half) added to `dst`.
pub(super) fn idct84_add(block: &mut [i16; 64], dst: &mut [u8], stride: usize) {
    for i in 0..4 {
        idct::row(&mut block[i * 8..i * 8 + 8]);
    }
    for c in 0..8 {
        idct4col_add(dst, stride, c, block);
    }
}

/// `ff_simple_idct48_add`: a 4 wide, 8 high block added to `dst`.
pub(super) fn idct48_add(block: &mut [i16; 64], dst: &mut [u8], stride: usize) {
    for i in 0..8 {
        idct4row(&mut block[i * 8..i * 8 + 8]);
    }
    for c in 0..4 {
        let v = idct::col(block, c);
        for (r, o) in v.iter().enumerate() {
            let p = &mut dst[r * stride + c];
            *p = (*p as i32 + (o >> 20)).clamp(0, 255) as u8;
        }
    }
}

fn px(p: &Plane, x: i32, y: i32) -> i32 {
    p.d[y.clamp(0, p.h - 1) as usize * p.stride + x.clamp(0, p.w - 1) as usize] as i32
}

fn clip(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// One 8x8 luma block of mspel motion compensation: `(x, y)` is the block's top left in the
/// reference and `dxy` FFmpeg's index into `put_mspel_pixels_tab` (bit 0 the extra horizontal
/// shift, bit 1 a horizontal half sample, bit 2 a vertical one).
pub(super) fn mspel8(dst: &mut [u8], ds: usize, p: &Plane, x: i32, y: i32, dxy: usize) {
    let g = |j: i32, i: i32| px(p, x + j, y + i);
    let lp = |a: i32, b: i32, c: i32, d: i32| clip((9 * (b + c) - (a + d) + 8) >> 4);
    let h = |i: i32, j: i32| lp(g(j - 1, i), g(j, i), g(j + 1, i), g(j + 2, i));
    // rows -1 to 9 of the horizontal half samples, for the vertical pass of the diagonal cases
    let mut hh = [[0i32; 8]; 11];
    if dxy >= 5 {
        for (k, row) in hh.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = h(k as i32 - 1, j as i32);
            }
        }
    }
    for i in 0..8i32 {
        for j in 0..8i32 {
            let v = match dxy {
                0 => g(j, i),
                1 => (g(j, i) + h(i, j) + 1) >> 1,
                2 => h(i, j),
                3 => (g(j + 1, i) + h(i, j) + 1) >> 1,
                4 => lp(g(j, i - 1), g(j, i), g(j, i + 1), g(j, i + 2)),
                _ => {
                    let (iu, ju) = (i as usize + 1, j as usize);
                    let hv = lp(hh[iu - 1][ju], hh[iu][ju], hh[iu + 1][ju], hh[iu + 2][ju]);
                    match dxy {
                        6 => hv,
                        _ => {
                            let sj = if dxy == 7 { j + 1 } else { j };
                            let hvv = lp(g(sj, i - 1), g(sj, i), g(sj, i + 1), g(sj, i + 2));
                            (hvv + hv + 1) >> 1
                        }
                    }
                }
            };
            dst[i as usize * ds + j as usize] = v as u8;
        }
    }
}

/// The weights of the deblocking filter by quantiser (FFmpeg's `ff_h263_loop_strength`).
pub(super) const LOOP_STRENGTH: [u8; 32] = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12];

/// Filters one 8 sample edge: the horizontal edge before row `row` (eight columns from `col`) when
/// `horizontal` is set, and the vertical edge before column `col` (eight rows from `row`) if not.
pub(super) fn edge(plane: &mut [u8], stride: usize, row: usize, col: usize, horizontal: bool, q: i32) {
    let strength = LOOP_STRENGTH[q as usize] as i32;
    for i in 0..8 {
        let (at, step) = if horizontal { (row * stride + col + i, stride) } else { ((row + i) * stride + col, 1) };
        let (p0, mut p1, mut p2, p3) = (plane[at - 2 * step] as i32, plane[at - step] as i32, plane[at] as i32, plane[at + step] as i32);
        let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
        let d1 = if d < -2 * strength {
            0
        } else if d < -strength {
            -2 * strength - d
        } else if d < strength {
            d
        } else if d < 2 * strength {
            2 * strength - d
        } else {
            0
        };
        p1 += d1;
        p2 -= d1;
        if p1 & 256 != 0 {
            p1 = !(p1 >> 31);
        }
        if p2 & 256 != 0 {
            p2 = !(p2 >> 31);
        }
        plane[at - step] = p1 as u8;
        plane[at] = p2 as u8;
        let ad1 = d1.abs() >> 1;
        let d2 = ((p0 - p3) / 4).clamp(-ad1, ad1);
        plane[at - 2 * step] = (p0 - d2) as u8;
        plane[at + step] = (p3 + d2) as u8;
    }
}
