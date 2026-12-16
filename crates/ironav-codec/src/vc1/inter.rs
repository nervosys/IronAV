//! The inter prediction of the progressive P and B pictures: the motion vector prediction
//! (`ff_vc1_pred_mv` of FFmpeg's `vc1_pred.c`, progressive branch; `ff_vc1_pred_b_mv` for the B
//! pictures) and the motion compensation from the reference pictures (`ff_vc1_mc_1mv`,
//! `ff_vc1_mc_4mv_luma`, `ff_vc1_mc_4mv_chroma` and `ff_vc1_interp_mc` of `vc1_mc.c`). The
//! reference is read with its edges replicated (FFmpeg's `emulated_edge_mc`), range reduced and
//! intensity compensated for the whole block that the kernels read.

use super::dsp::*;
use super::header::PROFILE_ADVANCED;
use super::{Ctx, Mbs, Picture, Vc1};
use ironav_core::{Error, Result};

/// The B macroblock vector types (`BMV_TYPE_*`): the vector of the backward reference, the forward
/// reference, or both (interpolated).
pub(super) const BMV_BACKWARD: u8 = 0;
pub(super) const BMV_FORWARD: u8 = 1;
pub(super) const BMV_INTERPOLATED: u8 = 2;

/// The median of three values (`mid_pred`).
pub(super) fn median3(a: i32, b: i32, c: i32) -> i32 {
    a + b + c - a.max(b).max(c) - a.min(b).min(c)
}

/// The median of four values as FFmpeg's `median4` computes it (its integer halves truncate).
pub(super) fn median4(a: i32, b: i32, c: i32, d: i32) -> i32 {
    if a < b {
        if c < d {
            (b.min(d) + a.max(c)) / 2
        } else {
            (b.min(c) + a.max(d)) / 2
        }
    } else if c < d {
        (a.min(d) + b.max(c)) / 2
    } else {
        (a.min(c) + b.max(d)) / 2
    }
}

/// The block index of `i` moved by `d` in the flat block grid (the grid indices never go below 0).
fn at(i: usize, d: isize) -> usize {
    (i as isize + d) as usize
}

/// The scaled co-located vector of a B macroblock (`scale_mv`): the forward (`inv` false) or the
/// backward part of the B fraction `bfrac` (in 256ths), for quarter-sample or half-sample vectors.
pub(super) fn scale_mv(value: i32, bfrac: i32, inv: bool, qs: bool) -> i32 {
    let n = if inv { bfrac - 256 } else { bfrac };
    if !qs {
        return 2 * ((value * n + 255) >> 9);
    }
    (value * n + 128) >> 8
}

/// Predicts the motion vector of block `n` of the macroblock from its neighbours and adds the
/// differential (`ff_vc1_pred_mv`, progressive). `mv1` is the one-vector macroblock (the vector
/// then covers the four blocks). The hybrid prediction reads its selection bit from the stream
/// when both A and C are inter. The vector is stored in the picture's grid and returned.
pub(super) fn pred_mv(ctx: &mut Ctx, n: usize, dmv: [i32; 2], mv1: bool, idx: &[usize; 6]) -> Result<[i16; 2]> {
    let (mut dmv_x, mut dmv_y) = (dmv[0], dmv[1]);
    if !ctx.v.quarter_sample {
        dmv_x *= 2;
        dmv_y *= 2;
    }
    let wrap = ctx.m.b8 as isize;
    let (mb_w, mb_h) = (ctx.m.mb_w as isize, ctx.m.mb_h as isize);
    let (mb_x, mb_y) = (ctx.mb_x as isize, ctx.mb_y as isize);
    let xy = idx[n];
    let a_all = !ctx.first_slice_line || n == 2 || n == 3;
    let a_valid = a_all;
    let mut b_valid = a_all;
    let c_valid = mb_x > 0 || n == 1 || n == 3;
    let off: isize = if mv1 {
        b_valid = b_valid && mb_w > 1;
        if mb_x == mb_w - 1 {
            -1
        } else {
            2
        }
    } else {
        match n {
            0 => {
                if mb_x > 0 {
                    -1
                } else if ctx.v.res_rtm_flag {
                    1
                } else {
                    2 * mb_w - wrap - 1
                }
            }
            1 => {
                if mb_x == mb_w - 1 {
                    -1
                } else {
                    1
                }
            }
            2 => 1,
            _ => -1,
        }
    };
    let a_idx = at(xy, -wrap);
    let b_idx = at(xy, -wrap + off);
    let c_idx = at(xy, -1);
    let mv = &ctx.cur.mv[0];
    let pa = if a_valid { mv[a_idx] } else { [0, 0] };
    let pb = if b_valid { mv[b_idx] } else { [0, 0] };
    let pc = if c_valid { mv[c_idx] } else { [0, 0] };
    let valid = a_valid as i32 + b_valid as i32 + c_valid as i32;
    let (mut px, mut py) = if a_valid {
        (pa[0] as i32, pa[1] as i32)
    } else if c_valid {
        (pc[0] as i32, pc[1] as i32)
    } else if b_valid {
        (pb[0] as i32, pb[1] as i32)
    } else {
        (0, 0)
    };
    if valid > 1 {
        px = median3(pa[0] as i32, pb[0] as i32, pc[0] as i32);
        py = median3(pa[1] as i32, pb[1] as i32, pc[1] as i32);
    }
    // the pull-back of the predictor into the picture (8.3.5.3.4)
    let lim = if mv1 { -60 } else { -28 };
    let qx = mb_x as i32 * 64 + if n == 1 || n == 3 { 32 } else { 0 };
    let qy = mb_y as i32 * 64 + if n == 2 || n == 3 { 32 } else { 0 };
    let x_max = mb_w as i32 * 64 - 4;
    let y_max = mb_h as i32 * 64 - 4;
    if qx + px < lim {
        px = lim - qx;
    }
    if qy + py < lim {
        py = lim - qy;
    }
    if qx + px > x_max {
        px = x_max - qx;
    }
    if qy + py > y_max {
        py = y_max - qy;
    }
    // the hybrid prediction (8.3.5.3.5): A or C, chosen by a bit when the predictors disagree
    if a_valid && c_valid {
        let ty = &ctx.m.mb_type;
        let sum = if ty[a_idx] != 0 {
            px.abs() + py.abs()
        } else {
            (px - pa[0] as i32).abs() + (py - pa[1] as i32).abs()
        };
        if sum > 32 {
            if ctx.br.bit() {
                px = pa[0] as i32;
                py = pa[1] as i32;
            } else {
                px = pc[0] as i32;
                py = pc[1] as i32;
            }
        } else {
            let sum = if ty[c_idx] != 0 {
                px.abs() + py.abs()
            } else {
                (px - pc[0] as i32).abs() + (py - pc[1] as i32).abs()
            };
            if sum > 32 {
                if ctx.br.bit() {
                    px = pa[0] as i32;
                    py = pa[1] as i32;
                } else {
                    px = pc[0] as i32;
                    py = pc[1] as i32;
                }
            }
        }
    }
    // the stored vector is the signed modulus of the range (4.11)
    let (r_x, r_y) = (ctx.v.range_x, ctx.v.range_y);
    let mx = ((px + dmv_x + r_x) & ((r_x << 1) - 1)) - r_x;
    let my = ((py + dmv_y + r_y) & ((r_y << 1) - 1)) - r_y;
    let out = [mx as i16, my as i16];
    let grid = &mut ctx.cur.mv[0];
    grid[xy] = out;
    if mv1 {
        grid[xy + 1] = out;
        grid[at(xy, wrap)] = out;
        grid[at(xy, wrap + 1)] = out;
    }
    Ok(out)
}

/// The motion vectors of a B macroblock, in the picture's grids (`ff_vc1_pred_b_mv`, progressive):
/// returns the forward and the backward vector of the macroblock's first block, and stores them.
/// The defaults are the co-located vector of the next anchor scaled by the B fraction, clipped; a
/// direct macroblock keeps the defaults, and a predicted direction is predicted from its neighbours
/// (the left and upper blocks at the macroblock's first block, which are the B picture's grid
/// positions of FFmpeg). An intra macroblock stores zero vectors.
pub(super) fn pred_b_mv(ctx: &mut Ctx, colo: &Picture, dmv: [[i32; 2]; 2], direct: bool, mvtype: u8, intra: bool, idx: &[usize; 6]) -> [[i16; 2]; 2] {
    let xy = idx[0];
    if intra {
        ctx.cur.mv[0][xy] = [0, 0];
        ctx.cur.mv[1][xy] = [0, 0];
        return [[0, 0], [0, 0]];
    }
    let qs = ctx.v.quarter_sample;
    let bfrac = ctx.v.bfraction;
    let (r_x, r_y) = (ctx.v.range_x, ctx.v.range_y);
    let mut dmv = dmv;
    if !qs {
        for d in dmv.iter_mut() {
            d[0] *= 2;
            d[1] *= 2;
        }
    }
    let (mb_x, mb_y) = (ctx.mb_x as i32, ctx.mb_y as i32);
    let (mb_w, mb_h) = (ctx.m.mb_w as i32, ctx.m.mb_h as i32);
    // the defaults: the co-located vector, scaled to the forward and the backward reference and
    // clipped to the picture (8.4.5.4)
    let co = colo.mv[1][xy];
    let mut mv = [[0i32; 2]; 2];
    for (d, m) in mv.iter_mut().enumerate() {
        let inv = d == 1;
        let x = scale_mv(co[0] as i32, bfrac, inv, qs);
        let y = scale_mv(co[1] as i32, bfrac, inv, qs);
        m[0] = x.clamp(-60 - (mb_x << 6), (mb_w << 6) - 4 - (mb_x << 6));
        m[1] = y.clamp(-60 - (mb_y << 6), (mb_h << 6) - 4 - (mb_y << 6));
    }
    if !direct {
        let wrap = ctx.m.b8;
        let off: isize = if mb_x == mb_w - 1 { -2 } else { 2 };
        for d in 0..2usize {
            let wanted = if d == 0 { mvtype == BMV_FORWARD || mvtype == BMV_INTERPOLATED } else { mvtype == BMV_BACKWARD || mvtype == BMV_INTERPOLATED };
            if !wanted {
                continue;
            }
            let grid = &mut ctx.cur.mv[d];
            let c_i = xy - 2;
            let a_i = at(xy, -2 * wrap as isize);
            let b_i = at(a_i, off);
            // the left neighbour is zero at the left edge of the picture
            if mb_x == 0 {
                grid[c_i] = [0, 0];
            }
            let (a, b, c) = (grid[a_i], grid[b_i], grid[c_i]);
            let (mut px, mut py) = if !ctx.first_slice_line {
                if mb_w == 1 {
                    (a[0] as i32, a[1] as i32)
                } else {
                    (median3(a[0] as i32, b[0] as i32, c[0] as i32), median3(a[1] as i32, b[1] as i32, c[1] as i32))
                }
            } else if mb_x > 0 {
                (c[0] as i32, c[1] as i32)
            } else {
                (0, 0)
            };
            // the pull-back of the predictor (8.3.5.3.4): a macroblock is 32 units in the Simple and
            // Main profiles and 64 in the Advanced profile (ff_vc1_pred_b_mv's `sh`)
            let sh = if ctx.v.profile == PROFILE_ADVANCED { 6 } else { 5 };
            let lim = 4 - (1 << sh);
            let (qx, qy) = (mb_x << sh, mb_y << sh);
            let (x_lim, y_lim) = ((mb_w << sh) - 4, (mb_h << sh) - 4);
            if qx + px < lim {
                px = lim - qx;
            }
            if qy + py < lim {
                py = lim - qy;
            }
            if qx + px > x_lim {
                px = x_lim - qx;
            }
            if qy + py > y_lim {
                py = y_lim - qy;
            }
            let dm = dmv[d];
            mv[d] = [((px + dm[0] + r_x) & ((r_x << 1) - 1)) - r_x, ((py + dm[1] + r_y) & ((r_y << 1) - 1)) - r_y];
        }
    }
    let out = [[mv[0][0] as i16, mv[0][1] as i16], [mv[1][0] as i16, mv[1][1] as i16]];
    ctx.cur.mv[0][xy] = out[0];
    ctx.cur.mv[1][xy] = out[1];
    out
}

/// The chroma vector of a four-vector macroblock (`get_chroma_mv`): the median of the inter
/// blocks' vectors, or None when fewer than two blocks are inter (no chroma motion compensation).
pub(super) fn chroma_mv_4mv(m: &Mbs, mv: &[[i16; 2]], idx: &[usize; 6]) -> Option<[i32; 2]> {
    // the inter blocks as a bit mask, bit k for block k
    let mut vidx = 0usize;
    for k in 0..4 {
        if m.mb_type[idx[k]] == 0 {
            vidx |= 1 << k;
        }
    }
    let p = |k: usize| [mv[idx[k]][0] as i32, mv[idx[k]][1] as i32];
    match vidx.count_ones() {
        4 => {
            let (a, b, c, d) = (p(0), p(1), p(2), p(3));
            Some([median4(a[0], b[0], c[0], d[0]), median4(a[1], b[1], c[1], d[1])])
        }
        3 => {
            let first = (vidx > 0xd) as usize;
            let second = 1 + (vidx > 0xb) as usize;
            let third = 2 + (vidx > 0x7) as usize;
            let (a, b, c) = (p(first), p(second), p(third));
            Some([median3(a[0], b[0], c[0]), median3(a[1], b[1], c[1])])
        }
        2 => {
            // the two inter blocks, as FFmpeg's index2 table gives them
            const INDEX2: [(usize, usize); 16] = [
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 1),
                (0, 0),
                (0, 2),
                (1, 2),
                (0, 0),
                (0, 0),
                (0, 3),
                (1, 3),
                (0, 0),
                (2, 3),
                (0, 0),
                (0, 0),
                (0, 0),
            ];
            let (i, j) = INDEX2[vidx];
            let (a, b) = (p(i), p(j));
            Some([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
        }
        _ => None,
    }
}

/// The size of the luma plane a reference is read from (FFmpeg's `h_edge_pos` and `v_edge_pos`): the
/// coded size for the Advanced profile, the macroblock-aligned size for the others.
fn luma_edges(v: &Vc1, mb_w: usize, mb_h: usize) -> (usize, usize) {
    if v.profile == PROFILE_ADVANCED {
        (v.coded_width as usize, v.coded_height as usize)
    } else {
        (mb_w * 16, mb_h * 16)
    }
}

/// The size of the chroma planes a reference is read from: half the luma size, rounded down.
fn chroma_edges(v: &Vc1, mb_w: usize, mb_h: usize) -> (usize, usize) {
    if v.profile == PROFILE_ADVANCED {
        (v.coded_width as usize >> 1, v.coded_height as usize >> 1)
    } else {
        (mb_w * 8, mb_h * 8)
    }
}

/// The source position of a luma block at (`bx`, `by`) displaced by the vector (`mx`, `my`), clamped
/// as FFmpeg's `ff_vc1_mc_*` clamp it: the Advanced profile may read up to the coded size.
pub(super) fn luma_origin(v: &Vc1, mb_w: usize, mb_h: usize, bx: i32, by: i32, mx: i32, my: i32) -> (isize, isize) {
    let (x, y) = (bx + (mx >> 2), by + (my >> 2));
    let (x, y) = if v.profile == PROFILE_ADVANCED {
        (x.clamp(-17, v.coded_width as i32), y.clamp(-18, v.coded_height as i32 + 1))
    } else {
        (x.clamp(-16, mb_w as i32 * 16), y.clamp(-16, mb_h as i32 * 16))
    };
    (x as isize, y as isize)
}

/// The source position of a chroma block at (`bx`, `by`) displaced by the chroma vector (`mx`, `my`),
/// clamped as FFmpeg's `ff_vc1_mc_*` clamp it.
pub(super) fn chroma_origin(v: &Vc1, mb_w: usize, mb_h: usize, bx: i32, by: i32, mx: i32, my: i32) -> (isize, isize) {
    let (x, y) = (bx + (mx >> 2), by + (my >> 2));
    let (x, y) = if v.profile == PROFILE_ADVANCED {
        let (cw, ch) = chroma_edges(v, mb_w, mb_h);
        (x.clamp(-8, cw as i32), y.clamp(-8, ch as i32))
    } else {
        (x.clamp(-8, mb_w as i32 * 8), y.clamp(-8, mb_h as i32 * 8))
    };
    (x as isize, y as isize)
}

/// The block of `k` by `k` reference samples whose top-left is (`x0`, `y0`) of the plane `src`
/// (stride `stride`, `w` by `h` samples): the edge samples are replicated beyond the `w` by `h`
/// plane, the samples are range reduced when `rr`, and the rows are intensity compensated by the LUT
/// of their parity.
#[allow(clippy::too_many_arguments)]
fn fetch(src: &[u8], stride: usize, w: usize, h: usize, x0: isize, y0: isize, k: usize, rr: bool, lut: Option<&[[u8; 256]; 2]>) -> Vec<u8> {
    let mut buf = vec![0u8; k * k];
    for j in 0..k {
        let yy = y0 + j as isize;
        let row = yy.clamp(0, h as isize - 1) as usize * stride;
        let parity = (yy & 1) as usize;
        for i in 0..k {
            let xx = (x0 + i as isize).clamp(0, w as isize - 1) as usize;
            let mut v = src[row + xx] as i32;
            if rr {
                v = ((v - 128) >> 1) + 128;
            }
            if let Some(l) = lut {
                v = l[parity][v as usize] as i32;
            }
            buf[j * k + i] = v as u8;
        }
    }
    buf
}

/// The intensity compensation tables of reference slot `slot` (0 the last reference, 1 the next
/// one): the luma and the chroma tables, when the slot is compensated.
fn ref_luts(v: &Vc1, slot: usize) -> (Option<&[[u8; 256]; 2]>, Option<&[[u8; 256]; 2]>) {
    if v.lut.use_ic[slot] {
        (Some(&v.lut.luty[slot]), Some(&v.lut.lutuv[slot]))
    } else {
        (None, None)
    }
}

/// The chroma of a macroblock from its chroma vector (`uvmx`, `uvmy` in quarter chroma samples,
/// already rounded and FASTUVMC-adjusted): the 8x8 blocks of U and V at the macroblock. `avg`
/// averages into the existing chroma (the backward half of an interpolated macroblock).
#[allow(clippy::too_many_arguments)]
fn chroma_block(v: &Vc1, cur: &mut Picture, rf: &Picture, mb_w: usize, mb_h: usize, mb_x: usize, mb_y: usize, uvmx: i32, uvmy: i32, slot: usize, avg: bool) {
    let cs = mb_w * 8;
    let (cw, ch) = chroma_edges(v, mb_w, mb_h);
    let (uvsx, uvsy) = chroma_origin(v, mb_w, mb_h, mb_x as i32 * 8, mb_y as i32 * 8, uvmx, uvmy);
    let (_, lut_uv) = ref_luts(v, slot);
    let bu = fetch(&rf.u, cs, cw, ch, uvsx, uvsy, 9, v.rangeredfrm, lut_uv);
    let bv = fetch(&rf.v, cs, cw, ch, uvsx, uvsy, 9, v.rangeredfrm, lut_uv);
    let cx = ((uvmx & 3) << 1) as u32;
    let cy = ((uvmy & 3) << 1) as u32;
    let dpos = mb_y * 8 * cs + mb_x * 8;
    let rnd = v.rnd == 0;
    chroma_mc(&mut cur.u, dpos, cs, &bu, 0, 9, 8, 8, cx, cy, rnd, avg);
    chroma_mc(&mut cur.v, dpos, cs, &bv, 0, 9, 8, 8, cx, cy, rnd, avg);
}

/// The chroma vector rounding of a luma vector component (`(t + ((t & 3) == 3)) >> 1`), and the
/// FASTUVMC adjustment of the rounded value. The adjustment is the one of `ff_vc1_mc_1mv`, or with
/// `interp` the opposite one of `ff_vc1_interp_mc` (FFmpeg's two functions differ in its sign).
fn chroma_round(t: i32, fastuvmc: bool, interp: bool) -> (i32, i32) {
    let rounded = (t + ((t & 3) == 3) as i32) >> 1;
    if fastuvmc {
        let bit = rounded & 1;
        let adj = if (rounded < 0) != interp { bit } else { -bit };
        (rounded, rounded + adj)
    } else {
        (rounded, rounded)
    }
}

/// The motion compensation of one block of a macroblock from the reference `rf` with the vector
/// `mv`: the luma and the chroma of the macroblock, from the intensity table of slot `slot`. With
/// `avg` the prediction is averaged into the picture (the second half of an interpolated
/// macroblock, `ff_vc1_interp_mc`); `interp` selects that function's chroma FASTUVMC rounding.
/// Returns the macroblock's chroma vector before the FASTUVMC adjustment.
#[allow(clippy::too_many_arguments)]
pub(super) fn mc_block(v: &Vc1, cur: &mut Picture, rf: &Picture, mb_w: usize, mb_h: usize, mb_x: usize, mb_y: usize, mv: [i16; 2], slot: usize, avg: bool, interp: bool) -> [i16; 2] {
    let (mx, my) = (mv[0] as i32, mv[1] as i32);
    let ys = mb_w * 16;
    let (uvmx, uvmx_fast) = chroma_round(mx, v.fastuvmc, interp);
    let (uvmy, uvmy_fast) = chroma_round(my, v.fastuvmc, interp);
    let mspel = v.mspel as usize;
    let (ew, eh) = luma_edges(v, mb_w, mb_h);
    let (src_x, src_y) = luma_origin(v, mb_w, mb_h, mb_x as i32 * 16, mb_y as i32 * 16, mx, my);
    let (lut_y, _) = ref_luts(v, slot);
    let k = 17 + 2 * mspel;
    let buf = fetch(&rf.y, ys, ew, eh, src_x - mspel as isize, src_y - mspel as isize, k, v.rangeredfrm, lut_y);
    let dpos = mb_y * 16 * ys + mb_x * 16;
    let origin = mspel * k + mspel;
    if mspel != 0 {
        mspel_mc(&mut cur.y, dpos, ys, &buf, origin, k, 16, (mx & 3) as u32, (my & 3) as u32, v.rnd, avg);
    } else {
        let dxy = ((my & 2) | ((mx & 2) >> 1)) as u32;
        hpel_mc(&mut cur.y, dpos, ys, &buf, origin, k, 16, 16, dxy, v.rnd == 0, avg);
    }
    chroma_block(v, cur, rf, mb_w, mb_h, mb_x, mb_y, uvmx_fast, uvmy_fast, slot, avg);
    [uvmx as i16, uvmy as i16]
}

/// The motion compensation of a one-vector macroblock from the forward reference (`ff_vc1_mc_1mv`).
/// Returns the macroblock's chroma vector, which the loop filter compares.
#[allow(clippy::too_many_arguments)]
pub(super) fn mc_1mv(v: &Vc1, cur: &mut Picture, rf: &Picture, mb_w: usize, mb_h: usize, mb_x: usize, mb_y: usize, mv: [i16; 2]) -> [i16; 2] {
    mc_block(v, cur, rf, mb_w, mb_h, mb_x, mb_y, mv, 0, false, false)
}

/// The luma motion compensation of block `n` (0 to 3, the 8x8 quadrants) of a four-vector
/// macroblock (`ff_vc1_mc_4mv_luma`).
#[allow(clippy::too_many_arguments)]
pub(super) fn mc_4mv_luma(v: &Vc1, cur: &mut Picture, rf: &Picture, mb_w: usize, mb_h: usize, mb_x: usize, mb_y: usize, n: usize, mv: [i16; 2]) {
    let (mx, my) = (mv[0] as i32, mv[1] as i32);
    let ys = mb_w * 16;
    let (ox, oy) = ((n & 1) * 8, (n >> 1) * 8);
    let (ew, eh) = luma_edges(v, mb_w, mb_h);
    let (src_x, src_y) = luma_origin(v, mb_w, mb_h, mb_x as i32 * 16 + ox as i32, mb_y as i32 * 16 + oy as i32, mx, my);
    let (lut_y, _) = ref_luts(v, 0);
    let mspel = v.mspel as usize;
    let k = 9 + 2 * mspel;
    let buf = fetch(&rf.y, ys, ew, eh, src_x - mspel as isize, src_y - mspel as isize, k, v.rangeredfrm, lut_y);
    let dpos = (mb_y * 16 + oy) * ys + mb_x * 16 + ox;
    let origin = mspel * k + mspel;
    if mspel != 0 {
        mspel_mc(&mut cur.y, dpos, ys, &buf, origin, k, 8, (mx & 3) as u32, (my & 3) as u32, v.rnd, false);
    } else {
        let dxy = ((my & 2) | ((mx & 2) >> 1)) as u32;
        hpel_mc(&mut cur.y, dpos, ys, &buf, origin, k, 8, 8, dxy, v.rnd == 0, false);
    }
}

/// The chroma motion compensation of a four-vector macroblock from its chroma vector `t`
/// (the median of the inter blocks' vectors), returning the macroblock's chroma vector
/// (`ff_vc1_mc_4mv_chroma`).
#[allow(clippy::too_many_arguments)]
pub(super) fn mc_4mv_chroma(v: &Vc1, cur: &mut Picture, rf: &Picture, mb_w: usize, mb_h: usize, mb_x: usize, mb_y: usize, t: [i32; 2]) -> [i16; 2] {
    let (uvmx, uvmx_fast) = chroma_round(t[0], v.fastuvmc, false);
    let (uvmy, uvmy_fast) = chroma_round(t[1], v.fastuvmc, false);
    chroma_block(v, cur, rf, mb_w, mb_h, mb_x, mb_y, uvmx_fast, uvmy_fast, 0, false);
    [uvmx as i16, uvmy as i16]
}

/// The error of a P picture whose reference is missing.
pub(super) fn missing_reference() -> Error {
    Error::invalid_input("VC-1: P picture without a reference picture")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medians_match_the_sorted_middle() {
        assert_eq!(median3(3, -1, 2), 2);
        assert_eq!(median3(5, 5, 1), 5);
        // median4: the average of the two middle values, as FFmpeg's halves
        assert_eq!(median4(1, 2, 3, 4), (2 + 3) / 2);
        assert_eq!(median4(4, 3, 2, 1), (2 + 3) / 2);
        assert_eq!(median4(-3, 0, -2, 1), (-2 + -1) / 2);
    }

    #[test]
    fn chroma_rounding_and_fast_uv_adjustment() {
        // (t + ((t & 3) == 3)) >> 1: 7 rounds up to 4; 6 gives 3, which FASTUVMC makes even (2)
        assert_eq!(chroma_round(7, false, false), (4, 4));
        assert_eq!(chroma_round(6, false, false), (3, 3));
        assert_eq!(chroma_round(6, true, false), (3, 2));
        assert_eq!(chroma_round(-6, true, false), (-3, -2));
        // the interpolated macroblock's FASTUVMC moves the odd values the other way
        assert_eq!(chroma_round(6, true, true), (3, 4));
        assert_eq!(chroma_round(-6, true, true), (-3, -4));
    }

    #[test]
    fn scaled_co_located_vectors() {
        // a B picture a third of the way: the forward part is a third, the backward the rest
        assert_eq!(scale_mv(96, 85, false, true), (96 * 85 + 128) >> 8);
        assert_eq!(scale_mv(96, 85, true, true), (96 * (85 - 256) + 128) >> 8);
        // half-sample vectors are doubled after the scale
        assert_eq!(scale_mv(-10, 128, false, false), 2 * ((-10 * 128 + 255) >> 9));
    }
}
