//! The interlaced frame pictures of the Advanced profile (FCM FRAME): motion vector prediction
//! (`ff_vc1_pred_mv_intfr`), frame and field motion compensation (`ff_vc1_mc_1mv`,
//! `ff_vc1_interp_mc`, `ff_vc1_mc_4mv_luma`, `ff_vc1_mc_4mv_chroma4`), and the P and B interlaced
//! frame macroblock layers (`vc1_decode_p_mb_intfr`, `vc1_decode_b_mb_intfr`). Translated from
//! FFmpeg's `vc1_pred.c`, `vc1_mc.c` and `vc1_block.c`.

use std::ops::Range;
use std::sync::OnceLock;

use super::block::{self, decode_p_block, decode_p_intra_block, get_mquant, sym, BLOCK_MAP};
use super::dsp::*;
use super::field::get_mvdata_interlaced;
use super::header::decode012;
use super::inter::{self, median3, scale_mv, BMV_BACKWARD, BMV_FORWARD, BMV_INTERPOLATED};
use super::loopfilter;
use super::tables::*;
use super::{Ctx, Pict, Picture, Vc1};
use crate::mpeg4::bits::Vlc;
use ironav_core::{Error, FieldOrder, Result};

/// Interlaced frame P/B macroblock motion modes (`MBModesIntfr`).
const MV_PMODE_INTFR_1MV: u8 = 0;
const MV_PMODE_INTFR_2MV_FIELD: u8 = 1;
const MV_PMODE_INTFR_4MV_FIELD: u8 = 3;
const MV_PMODE_INTFR_4MV: u8 = 4;
const MV_PMODE_INTFR_INTRA: u8 = 5;

fn bad(msg: &str) -> Error {
    Error::invalid_input(format!("VC-1: {msg}"))
}

fn missing_reference() -> Error {
    bad("an interlaced frame refers to a picture that is not decoded")
}

/// The VLC tables used by interlaced frame P and B macroblocks.
struct IntfrVlcs {
    mbmode_4mv: Vec<Vlc>,
    mbmode_non4mv: Vec<Vlc>,
    twomv: Vec<Vlc>,
    fourmv: Vec<Vlc>,
    icbp: Vec<Vlc>,
}

fn ivlcs() -> &'static IntfrVlcs {
    static V: OnceLock<IntfrVlcs> = OnceLock::new();
    V.get_or_init(|| {
        let mbmode_4mv = (0..4)
            .map(|t| Vlc::new((0..15).map(|s| (VC1_INTFR_4MV_MBMODE_CODES[t][s] as u32, VC1_INTFR_4MV_MBMODE_BITS[t][s] as u32))))
            .collect();
        let mbmode_non4mv = (0..4)
            .map(|t| Vlc::new((0..9).map(|s| (VC1_INTFR_NON4MV_MBMODE_CODES[t][s] as u32, VC1_INTFR_NON4MV_MBMODE_BITS[t][s] as u32))))
            .collect();
        let twomv = (0..4)
            .map(|t| Vlc::new((0..4).map(|s| (VC1_2MV_BLOCK_PATTERN_CODES[t][s] as u32, VC1_2MV_BLOCK_PATTERN_BITS[t][s] as u32))))
            .collect();
        let fourmv = (0..4)
            .map(|t| Vlc::new((0..16).map(|s| (VC1_4MV_BLOCK_PATTERN_CODES[t][s] as u32, VC1_4MV_BLOCK_PATTERN_BITS[t][s] as u32))))
            .collect();
        let icbp = (0..8)
            .map(|t| Vlc::new((0..63).map(|s| (VC1_ICBPCY_P_CODES[t][s] as u32, VC1_ICBPCY_P_BITS[t][s] as u32))))
            .collect();
        IntfrVlcs { mbmode_4mv, mbmode_non4mv, twomv, fourmv, icbp }
    })
}

/// The FASTUVMC adjustment of `ff_vc1_interp_mc` (its sign rule is the reverse of `ff_vc1_mc_1mv`).
fn fast_uv_interp(t: i32) -> i32 {
    t + if t < 0 { -(t & 1) } else { t & 1 }
}

/// Predicts and stores the motion vector of block `n` of an interlaced frame macroblock in
/// direction `dir` (`ff_vc1_pred_mv_intfr`). `mvn` is 1 for 1-MV, 2 for 2-Field MV (duplicated
/// horizontally to block `n + 1`), or 0 for 4-MV.
fn pred_mv_intfr(ctx: &mut Ctx, n: usize, dmv: [i32; 2], mvn: usize, dir: usize) {
    let (v, m, cur) = (&*ctx.v, &*ctx.m, &mut *ctx.cur);
    let (mb_x, mb_y, mb_w) = (ctx.mb_x, ctx.mb_y, m.mb_w);
    let wrap = m.b8;
    let idx = m.block_index(mb_x, mb_y);
    let xy = idx[n];
    let cur_field = m.blk_mv_type[xy] != 0;
    let off: isize = if n == 0 || n == 1 { 1 } else { -1 };

    // predictor A (left)
    let mut a = [0i32; 2];
    let mut a_valid = false;
    if mb_x > 0 || n == 1 || n == 3 {
        if cur_field || m.blk_mv_type[xy - 1] == 0 {
            a = [cur.mv[dir][xy - 1][0] as i32, cur.mv[dir][xy - 1][1] as i32];
            a_valid = true;
        } else {
            let other = (xy as isize - 1 + off * wrap as isize) as usize;
            a = [
                (cur.mv[dir][xy - 1][0] as i32 + cur.mv[dir][other][0] as i32 + 1) >> 1,
                (cur.mv[dir][xy - 1][1] as i32 + cur.mv[dir][other][1] as i32 + 1) >> 1,
            ];
            a_valid = true;
        }
        if (n & 1) == 0 && m.is_intra[m.mb_pos(mb_x as isize - 1, mb_y as isize)] != 0 {
            a_valid = false;
            a = [0, 0];
        }
    }

    // predictors B (above) and C (above-right, or above-left on last column)
    let mut b = [0i32; 2];
    let mut c = [0i32; 2];
    let mut b_valid = false;
    let mut c_valid = false;
    if n == 0 || n == 1 || cur_field {
        if !ctx.first_slice_line {
            if m.is_intra[m.mb_pos(mb_x as isize, mb_y as isize - 1)] == 0 {
                b_valid = true;
                let mut n_adj = n | 2;
                let pos_b = idx[n_adj] - 2 * wrap;
                if m.blk_mv_type[pos_b] != 0 && cur_field {
                    n_adj = n;
                }
                let bv = cur.mv[dir][idx[n_adj] - 2 * wrap];
                b = [bv[0] as i32, bv[1] as i32];
                if m.blk_mv_type[pos_b] != 0 && !cur_field {
                    let bv2 = cur.mv[dir][idx[n_adj ^ 2] - 2 * wrap];
                    b = [(b[0] + bv2[0] as i32 + 1) >> 1, (b[1] + bv2[1] as i32 + 1) >> 1];
                }
            }
            if mb_w > 1 && m.is_intra[m.mb_pos(mb_x as isize + 1, mb_y as isize - 1)] == 0 {
                c_valid = true;
                let mut n_adj = 2;
                let pos_c = idx[2] - 2 * wrap + 2;
                if m.blk_mv_type[pos_c] != 0 && cur_field {
                    n_adj = n & 2;
                }
                let cv = cur.mv[dir][idx[n_adj] - 2 * wrap + 2];
                c = [cv[0] as i32, cv[1] as i32];
                if m.blk_mv_type[pos_c] != 0 && !cur_field {
                    let cv2 = cur.mv[dir][idx[n_adj ^ 2] - 2 * wrap + 2];
                    c = [(1 + c[0] + cv2[0] as i32) >> 1, (1 + c[1] + cv2[1] as i32) >> 1];
                }
                if mb_x == mb_w - 1 {
                    if m.is_intra[m.mb_pos(mb_x as isize - 1, mb_y as isize - 1)] == 0 {
                        c_valid = true;
                        let mut n_adj = 3;
                        let pos_c = idx[3] - 2 * wrap - 2;
                        if m.blk_mv_type[pos_c] != 0 && cur_field {
                            n_adj = n | 1;
                        }
                        let cv = cur.mv[dir][idx[n_adj] - 2 * wrap - 2];
                        c = [cv[0] as i32, cv[1] as i32];
                        if m.blk_mv_type[pos_c] != 0 && !cur_field {
                            let cv2 = cur.mv[dir][idx[1] - 2 * wrap - 2];
                            c = [(1 + c[0] + cv2[0] as i32) >> 1, (1 + c[1] + cv2[1] as i32) >> 1];
                        }
                    } else {
                        c_valid = false;
                    }
                }
            }
        }
    } else {
        b_valid = true;
        b = [cur.mv[dir][idx[1]][0] as i32, cur.mv[dir][idx[1]][1] as i32];
        c_valid = true;
        c = [cur.mv[dir][idx[0]][0] as i32, cur.mv[dir][idx[0]][1] as i32];
    }

    let total_valid = a_valid as i32 + b_valid as i32 + c_valid as i32;
    if mb_x == 0 && !(n == 1 || n == 3) {
        a = [0, 0];
    }
    if (ctx.first_slice_line && cur_field) || (ctx.first_slice_line && (n & 2) == 0) {
        b = [0, 0];
        c = [0, 0];
    }

    let (mut px, mut py) = (0i32, 0i32);
    if !cur_field {
        if mb_w == 1 {
            px = b[0];
            py = b[1];
        } else if total_valid >= 2 {
            px = median3(a[0], b[0], c[0]);
            py = median3(a[1], b[1], c[1]);
        } else if total_valid == 1 {
            let p = if a_valid {
                a
            } else if b_valid {
                b
            } else {
                c
            };
            px = p[0];
            py = p[1];
        }
    } else {
        let field_a = if a_valid && (a[1] & 4) != 0 { 1 } else { 0 };
        let field_b = if b_valid && (b[1] & 4) != 0 { 1 } else { 0 };
        let field_c = if c_valid && (c[1] & 4) != 0 { 1 } else { 0 };
        let num_opp = field_a + field_b + field_c;
        let num_same = total_valid - num_opp;
        if total_valid == 3 {
            if num_same == 3 || num_opp == 3 {
                px = median3(a[0], b[0], c[0]);
                py = median3(a[1], b[1], c[1]);
            } else if num_same >= num_opp {
                let p = if field_a == 0 { a } else { b };
                px = p[0];
                py = p[1];
            } else {
                let p = if field_a != 0 { a } else { b };
                px = p[0];
                py = p[1];
            }
        } else if total_valid == 2 {
            if num_same >= num_opp {
                let p = if field_a == 0 && a_valid {
                    a
                } else if field_b == 0 && b_valid {
                    b
                } else {
                    c
                };
                px = p[0];
                py = p[1];
            } else {
                let p = if field_a != 0 && a_valid { a } else { b };
                px = p[0];
                py = p[1];
            }
        } else if total_valid == 1 {
            let p = if a_valid {
                a
            } else if b_valid {
                b
            } else {
                c
            };
            px = p[0];
            py = p[1];
        }
    }

    let (r_x, r_y) = (v.range_x, v.range_y);
    let mx = ((px + dmv[0] + r_x) & ((r_x << 1) - 1)) - r_x;
    let my = ((py + dmv[1] + r_y) & ((r_y << 1) - 1)) - r_y;
    let out = [mx as i16, my as i16];
    cur.mv[dir][xy] = out;
    if mvn == 1 {
        cur.mv[dir][xy + 1] = out;
        cur.mv[dir][xy + wrap] = out;
        cur.mv[dir][xy + wrap + 1] = out;
    } else if mvn == 2 {
        cur.mv[dir][xy + 1] = out;
    }
}

/// Fetches a `k` by `k` reference patch at frame coordinates `(x0, y0)` stepping vertically by
/// `y_step` (1 for frame MV, 2 for field MV), replicating edges per field when `ref_interlaced`
/// is true (FFmpeg's `emulated_edge_mc` for interlaced references) and applying intensity
/// compensation by row parity when `lut` is present.
#[allow(clippy::too_many_arguments)]
fn fetch_intfr(
    src: &[u8],
    stride: usize,
    w: usize,
    h: usize,
    x0: isize,
    y0: isize,
    y_step: isize,
    k: usize,
    ref_interlaced: bool,
    lut: Option<&[[u8; 256]; 2]>,
) -> Vec<u8> {
    let mut buf = vec![0u8; k * k];
    let half_h = (h >> 1).max(1) as isize;
    for j in 0..k {
        let yy = y0 + j as isize * y_step;
        let row = if ref_interlaced {
            let p = yy & 1;
            let fy = (yy >> 1).clamp(0, half_h - 1);
            ((fy << 1) + p) as usize * stride
        } else {
            yy.clamp(0, h as isize - 1) as usize * stride
        };
        let parity = (yy & 1) as usize;
        for i in 0..k {
            let xx = (x0 + i as isize).clamp(0, w as isize - 1) as usize;
            let mut val = src[row + xx];
            if let Some(l) = lut {
                val = l[parity][val as usize];
            }
            buf[j * k + i] = val;
        }
    }
    buf
}

fn ref_luts(v: &Vc1, slot: usize) -> (Option<&[[u8; 256]; 2]>, Option<&[[u8; 256]; 2]>) {
    if v.lut.use_ic[slot] {
        (Some(&v.lut.luty[slot]), Some(&v.lut.lutuv[slot]))
    } else {
        (None, None)
    }
}

/// One-vector motion compensation for an interlaced frame macroblock (`ff_vc1_mc_1mv` when `!avg`,
/// `ff_vc1_interp_mc` when `avg`).
fn mc_1mv_intfr(ctx: &mut Ctx, dir: usize, avg: bool) -> Result<()> {
    let rf = if dir == 0 { ctx.last.clone() } else { ctx.next.clone() }.ok_or_else(missing_reference)?;
    let (mb_x, mb_y, mb_w) = (ctx.mb_x, ctx.mb_y, ctx.m.mb_w);
    let idx = ctx.m.block_index(mb_x, mb_y);
    let mv = ctx.cur.mv[dir][idx[0]];
    let (mx, my) = (mv[0] as i32, mv[1] as i32);

    if !avg && ctx.v.pict == Pict::P {
        for &b in idx.iter().take(4) {
            ctx.cur.mv[1][b] = mv;
        }
    }

    let mut uvmx = (mx + ((mx & 3) == 3) as i32) >> 1;
    let mut uvmy = (my + ((my & 3) == 3) as i32) >> 1;
    if !avg {
        let pos = ctx.m.mb_pos(mb_x as isize, mb_y as isize);
        ctx.m.luma_mv[pos] = [uvmx as i16, uvmy as i16];
    } else if ctx.v.fastuvmc {
        uvmx = fast_uv_interp(uvmx);
        uvmy = fast_uv_interp(uvmy);
    }

    let (ys, cs) = (mb_w * 16, mb_w * 8);
    let (ew, eh) = ((ctx.v.coded_width as usize).min(ys).max(1), (ctx.v.coded_height as usize).min(ctx.m.mb_h * 16).max(1));
    let (cw, ch) = ((ctx.v.coded_width as usize >> 1).min(cs).max(1), (ctx.v.coded_height as usize >> 1).min(ctx.m.mb_h * 8).max(1));
    let ref_interlaced = rf.field_order != FieldOrder::Progressive;
    let (lut_y, lut_uv) = ref_luts(ctx.v, dir);

    let src_x = (mb_x as i32 * 16 + (mx >> 2)).clamp(-17, ew as i32) as isize;
    let raw_y = mb_y as i32 * 16 + (my >> 2);
    let src_y = raw_y.clamp(-18 + (raw_y & 1), eh as i32 + (raw_y & 1)) as isize;

    let mspel = ctx.v.mspel as usize;
    let k = 17 + 2 * mspel;
    let by = fetch_intfr(&rf.y, ys, ew, eh, src_x - mspel as isize, src_y - mspel as isize, 1, k, ref_interlaced, lut_y);
    let dpos = mb_y * 16 * ys + mb_x * 16;
    let origin = mspel * k + mspel;
    if mspel != 0 {
        mspel_mc(&mut ctx.cur.y, dpos, ys, &by, origin, k, 16, (mx & 3) as u32, (my & 3) as u32, ctx.v.rnd, avg);
    } else {
        let dxy = ((my & 2) | ((mx & 2) >> 1)) as u32;
        hpel_mc(&mut ctx.cur.y, dpos, ys, &by, origin, k, 16, 16, dxy, ctx.v.rnd == 0, avg);
    }

    let uvsx = (mb_x as i32 * 8 + (uvmx >> 2)).clamp(-8, cw as i32) as isize;
    let raw_uvy = mb_y as i32 * 8 + (uvmy >> 2);
    let uvsy = raw_uvy.clamp(-8 + (raw_uvy & 1), ch as i32 + (raw_uvy & 1)) as isize;
    let bu = fetch_intfr(&rf.u, cs, cw, ch, uvsx, uvsy, 1, 9, ref_interlaced, lut_uv);
    let bv = fetch_intfr(&rf.v, cs, cw, ch, uvsx, uvsy, 1, 9, ref_interlaced, lut_uv);
    let cx = ((uvmx & 3) << 1) as u32;
    let cy = ((uvmy & 3) << 1) as u32;
    let cpos = mb_y * 8 * cs + mb_x * 8;
    chroma_mc(&mut ctx.cur.u, cpos, cs, &bu, 0, 9, 8, 8, cx, cy, ctx.v.rnd == 0, avg);
    chroma_mc(&mut ctx.cur.v, cpos, cs, &bv, 0, 9, 8, 8, cx, cy, ctx.v.rnd == 0, avg);
    Ok(())
}

/// Luma motion compensation for block `n` of a 2-MV or 4-MV interlaced frame macroblock
/// (`ff_vc1_mc_4mv_luma`, `ILACE_FRAME` path).
fn mc_4mv_luma_intfr(ctx: &mut Ctx, n: usize, dir: usize, avg: bool) -> Result<()> {
    let rf = if dir == 0 { ctx.last.clone() } else { ctx.next.clone() }.ok_or_else(missing_reference)?;
    let (mb_x, mb_y, mb_w) = (ctx.mb_x, ctx.mb_y, ctx.m.mb_w);
    let idx = ctx.m.block_index(mb_x, mb_y);
    let fieldmv = ctx.m.blk_mv_type[idx[n]] != 0;
    let mv = ctx.cur.mv[dir][idx[n]];
    let (mut mx, mut my) = (mv[0] as i32, mv[1] as i32);

    if ctx.v.pict == Pict::P {
        ctx.cur.mv[1][idx[n]] = mv;
    }

    // pull-back (vc1_mc.c lines 513-532)
    let width = ctx.v.coded_width as i32;
    let height = (ctx.v.coded_height as i32) >> 1;
    let qx = mb_x as i32 * 16 + (mx >> 2);
    let qy = mb_y as i32 * 8 + (my >> 3);
    if qx < -17 {
        mx -= 4 * (qx + 17);
    } else if qx > width {
        mx -= 4 * (qx - width);
    }
    if qy < -18 {
        my -= 8 * (qy + 18);
    } else if qy > height + 1 {
        my -= 8 * (qy - height - 1);
    }

    let ys = mb_w * 16;
    let dpos = if fieldmv {
        (mb_y * 16 + usize::from(n > 1)) * ys + mb_x * 16 + (n & 1) * 8
    } else {
        (mb_y * 16 + (n & 2) * 4) * ys + mb_x * 16 + (n & 1) * 8
    };
    let dstride = ys << usize::from(fieldmv);

    let (ew, eh) = ((ctx.v.coded_width as usize).min(ys).max(1), (ctx.v.coded_height as usize).min(ctx.m.mb_h * 16).max(1));
    let src_x = (mb_x as i32 * 16 + (n as i32 & 1) * 8 + (mx >> 2)).clamp(-17, ew as i32) as isize;
    let raw_y = if !fieldmv {
        mb_y as i32 * 16 + (n as i32 & 2) * 4 + (my >> 2)
    } else {
        mb_y as i32 * 16 + i32::from(n > 1) + (my >> 2)
    };
    let src_y = raw_y.clamp(-18 + (raw_y & 1), eh as i32 + (raw_y & 1)) as isize;

    let ref_interlaced = rf.field_order != FieldOrder::Progressive;
    let (lut_y, _) = ref_luts(ctx.v, dir);
    let mspel = ctx.v.mspel as usize;
    let k = 9 + 2 * mspel;
    let y_step = 1isize << usize::from(fieldmv);
    let by = fetch_intfr(
        &rf.y,
        ys,
        ew,
        eh,
        src_x - mspel as isize,
        src_y - (mspel as isize * y_step),
        y_step,
        k,
        ref_interlaced,
        lut_y,
    );
    let origin = mspel * k + mspel;
    if mspel != 0 {
        mspel_mc(&mut ctx.cur.y, dpos, dstride, &by, origin, k, 8, (mx & 3) as u32, (my & 3) as u32, ctx.v.rnd, avg);
    } else {
        let dxy = ((my & 2) | ((mx & 2) >> 1)) as u32;
        hpel_mc(&mut ctx.cur.y, dpos, ys, &by, origin, k, 8, 8, dxy, ctx.v.rnd == 0, false);
    }
    Ok(())
}

/// Chroma motion compensation for 2-MV and 4-MV interlaced frame macroblocks (`ff_vc1_mc_4mv_chroma4`).
fn mc_4mv_chroma4(ctx: &mut Ctx, dir: usize, dir2: usize, avg: bool) -> Result<()> {
    const S_RNDTBLFIELD: [i32; 16] = [0, 0, 1, 2, 4, 4, 5, 6, 2, 2, 3, 8, 6, 6, 7, 12];
    let (mb_x, mb_y, mb_w) = (ctx.mb_x, ctx.mb_y, ctx.m.mb_w);
    let idx = ctx.m.block_index(mb_x, mb_y);
    let fieldmv = ctx.m.blk_mv_type[idx[0]] != 0;
    let v_dist: usize = if fieldmv { 1 } else { 4 };
    let cs = mb_w * 8;
    let (cw, ch) = ((ctx.v.coded_width as usize >> 1).min(cs).max(1), (ctx.v.coded_height as usize >> 1).min(ctx.m.mb_h * 8).max(1));
    let y_step = 1isize << usize::from(fieldmv);
    let dstride = cs << usize::from(fieldmv);

    let mut uvmx = [0i32; 4];
    let mut uvmy = [0i32; 4];
    for i in 0..4 {
        let d = if i < 2 { dir } else { dir2 };
        let tx = ctx.cur.mv[d][idx[i]][0] as i32;
        let ty = ctx.cur.mv[d][idx[i]][1] as i32;
        uvmx[i] = (tx + ((tx & 3) == 3) as i32) >> 1;
        uvmy[i] = if fieldmv {
            (ty >> 4) * 8 + S_RNDTBLFIELD[(ty & 0xF) as usize]
        } else {
            (ty + ((ty & 3) == 3) as i32) >> 1
        };
    }

    for i in 0..4 {
        let d = if i < 2 { dir } else { dir2 };
        let rf = if d == 0 { ctx.last.clone() } else { ctx.next.clone() }.ok_or_else(missing_reference)?;
        let ref_interlaced = rf.field_order != FieldOrder::Progressive;
        let (_, lut_uv) = ref_luts(ctx.v, d);

        let uvsx = (mb_x as i32 * 8 + (i as i32 & 1) * 4 + (uvmx[i] >> 2)).clamp(-8, cw as i32) as isize;
        let raw_y = mb_y as i32 * 8 + if i & 2 != 0 { v_dist as i32 } else { 0 } + (uvmy[i] >> 2);
        let uvsy = raw_y.clamp(-8 + (raw_y & 1), ch as i32 + (raw_y & 1)) as isize;

        let bu = fetch_intfr(&rf.u, cs, cw, ch, uvsx, uvsy, y_step, 5, ref_interlaced, lut_uv);
        let bv = fetch_intfr(&rf.v, cs, cw, ch, uvsx, uvsy, y_step, 5, ref_interlaced, lut_uv);
        let cx = ((uvmx[i] & 3) << 1) as u32;
        let cy = ((uvmy[i] & 3) << 1) as u32;
        let off = (i & 1) * 4 + if i & 2 != 0 { v_dist * cs } else { 0 };
        let dpos = mb_y * 8 * cs + mb_x * 8 + off;
        chroma_mc(&mut ctx.cur.u, dpos, dstride, &bu, 0, 5, 4, 4, cx, cy, ctx.v.rnd == 0, avg);
        chroma_mc(&mut ctx.cur.v, dpos, dstride, &bv, 0, 5, 4, 4, cx, cy, ctx.v.rnd == 0, avg);
    }
    Ok(())
}

/// Decodes an intra macroblock inside an interlaced frame P or B picture.
fn decode_intfr_intra_mb(ctx: &mut Ctx, mb_idx: usize, idx: &[usize; 6], pos: usize, is_b: bool) -> Result<u32> {
    for &b in idx.iter().take(4) {
        if is_b {
            ctx.cur.mv[0][b] = [0, 0];
        }
        ctx.cur.mv[1][b] = [0, 0];
    }
    ctx.m.is_intra[pos] = 0x3F;
    ctx.v.fieldtx_plane[mb_idx] = ctx.br.bit() as u8;
    let mb_has_coeffs = ctx.br.bit();
    let cbp = if mb_has_coeffs { 1 + sym(ctx.br, &ivlcs().icbp[ctx.v.icbptab])? as u32 } else { 0 };
    ctx.v.ac_pred = ctx.br.bit();
    ctx.v.acpred_plane[mb_idx] = ctx.v.ac_pred as u8;
    let mut mquant = ctx.v.pq as i32;
    get_mquant(ctx, &mut mquant);
    ctx.m.qscale[pos] = mquant;
    let mut block_cbp = 0u32;
    for i in 0..6 {
        ctx.m.mb_type[idx[i]] = 1;
        ctx.m.dc_val[idx[i]] = 0;
        let coded = (cbp >> (5 - i)) & 1 != 0;
        let wrap = if i < 4 { ctx.m.b8 } else { ctx.m.mb_stride };
        let a_avail = (i == 2 || i == 3 || !ctx.first_slice_line) && ctx.m.mb_type[idx[i] - wrap] != 0;
        let c_avail = (i == 1 || i == 3 || ctx.mb_x > 0) && ctx.m.mb_type[idx[i] - 1] != 0;
        let cset = if i >= 4 { ctx.v.codingset2 } else { ctx.v.codingset };
        let mut block = [0i16; 64];
        decode_p_intra_block(ctx, &mut block, i, idx[i], coded, mquant, cset, a_avail, c_avail)?;
        inv_trans_8x8(&mut block);
        ctx.m.blocks[mb_idx][BLOCK_MAP[i]] = block;
        if !is_b {
            block_cbp |= 0xF << (i * 4);
        }
    }
    Ok(block_cbp)
}

/// Decodes the coded residual blocks of an inter macroblock in an interlaced frame P or B picture,
/// placing luma residuals with field stride when `fieldtx` is set.
fn decode_intfr_residual(ctx: &mut Ctx, idx: &[usize; 6], cbp: u32, mquant: i32, mut ttmb: i32, fieldtx: bool) -> Result<(u32, u32)> {
    let (mb_x, mb_y) = (ctx.mb_x, ctx.mb_y);
    let (ys, cs) = (ctx.m.mb_w * 16, ctx.m.mb_w * 8);
    let mut first_block = true;
    let (mut block_cbp, mut block_tt) = (0u32, 0u32);
    for i in 0..6 {
        ctx.m.dc_val[idx[i]] = 0;
        if (cbp >> (5 - i)) & 1 != 0 {
            let (dpos, stride) = if i < 4 {
                if fieldtx {
                    ((mb_y * 16 + usize::from(i > 1)) * ys + mb_x * 16 + (i & 1) * 8, ys * 2)
                } else {
                    ((mb_y * 16 + (i & 2) * 4) * ys + mb_x * 16 + (i & 1) * 8, ys)
                }
            } else {
                (mb_y * 8 * cs + mb_x * 8, cs)
            };
            let v = &mut *ctx.v;
            let br = &mut *ctx.br;
            let dst: &mut [u8] = match i {
                0..=3 => &mut ctx.cur.y,
                4 => &mut ctx.cur.u,
                _ => &mut ctx.cur.v,
            };
            let (pat, tt) = decode_p_block(v, br, dst, dpos, stride, mquant, ttmb, first_block)?;
            block_cbp |= pat << (i * 4);
            block_tt |= tt << (i * 4);
            if !ctx.v.ttmbf && ttmb < 8 {
                ttmb = -1;
            }
            first_block = false;
        }
    }
    Ok((block_cbp, block_tt))
}

/// Decodes one macroblock of an interlaced frame P picture (`vc1_decode_p_mb_intfr`).
fn decode_p_mb_intfr(ctx: &mut Ctx, mb_idx: usize) -> Result<()> {
    let (mb_x, mb_y) = (ctx.mb_x, ctx.mb_y);
    let pos = ctx.m.mb_pos(mb_x as isize, mb_y as isize);
    let idx = ctx.m.block_index(mb_x, mb_y);
    let mut mquant = ctx.v.pq as i32;
    let mut ttmb = ctx.v.ttfrm as i32;
    let skipped = if ctx.v.skip_is_raw { ctx.br.bit() } else { ctx.v.skip_plane[mb_idx] != 0 };
    let (mut block_cbp, mut block_tt) = (0u32, 0u32);

    if !skipped {
        let vlcs = ivlcs();
        let idx_mbmode = if ctx.v.fourmvswitch {
            sym(ctx.br, &vlcs.mbmode_4mv[ctx.v.mbmodetab])?
        } else {
            sym(ctx.br, &vlcs.mbmode_non4mv[ctx.v.mbmodetab])?
        };
        let entry = VC1_MBMODE_INTFRP[ctx.v.fourmvswitch as usize][idx_mbmode];
        let mode = entry[0];
        let mut fourmv = false;
        let mut twomv = false;
        match mode {
            MV_PMODE_INTFR_4MV => {
                fourmv = true;
                for &b in idx.iter().take(4) {
                    ctx.m.blk_mv_type[b] = 0;
                }
            }
            MV_PMODE_INTFR_4MV_FIELD => {
                fourmv = true;
                for &b in idx.iter().take(4) {
                    ctx.m.blk_mv_type[b] = 1;
                }
            }
            MV_PMODE_INTFR_2MV_FIELD => {
                twomv = true;
                for &b in idx.iter().take(4) {
                    ctx.m.blk_mv_type[b] = 1;
                }
            }
            MV_PMODE_INTFR_1MV => {
                for &b in idx.iter().take(4) {
                    ctx.m.blk_mv_type[b] = 0;
                }
            }
            _ => {}
        }

        if mode == MV_PMODE_INTFR_INTRA {
            block_cbp = decode_intfr_intra_mb(ctx, mb_idx, &idx, pos, false)?;
        } else {
            let mb_has_coeffs = entry[3] != 0;
            let cbp = if mb_has_coeffs { 1 + sym(ctx.br, &vlcs.icbp[ctx.v.icbptab])? as u32 } else { 0 };
            let mut twomvbp = 0usize;
            let mut fourmvbp = 0usize;
            if mode == MV_PMODE_INTFR_2MV_FIELD {
                twomvbp = sym(ctx.br, &vlcs.twomv[ctx.v.twomvbptab])?;
            } else if mode == MV_PMODE_INTFR_4MV || mode == MV_PMODE_INTFR_4MV_FIELD {
                fourmvbp = sym(ctx.br, &vlcs.fourmv[ctx.v.fourmvbptab])?;
            }
            ctx.m.is_intra[pos] = 0;
            for &b in &idx {
                ctx.m.mb_type[b] = 0;
            }
            let fieldtx = entry[1] != 0;
            ctx.v.fieldtx_plane[mb_idx] = entry[1];

            if fourmv {
                for i in 0..4 {
                    let mut dmv = [0i32; 2];
                    if fourmvbp & (8 >> i) != 0 {
                        let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                        dmv = [dx, dy];
                    }
                    pred_mv_intfr(ctx, i, dmv, 0, 0);
                    mc_4mv_luma_intfr(ctx, i, 0, false)?;
                }
                mc_4mv_chroma4(ctx, 0, 0, false)?;
            } else if twomv {
                let mut dmv = [0i32; 2];
                if twomvbp & 2 != 0 {
                    let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                    dmv = [dx, dy];
                }
                pred_mv_intfr(ctx, 0, dmv, 2, 0);
                mc_4mv_luma_intfr(ctx, 0, 0, false)?;
                mc_4mv_luma_intfr(ctx, 1, 0, false)?;

                let mut dmv = [0i32; 2];
                if twomvbp & 1 != 0 {
                    let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                    dmv = [dx, dy];
                }
                pred_mv_intfr(ctx, 2, dmv, 2, 0);
                mc_4mv_luma_intfr(ctx, 2, 0, false)?;
                mc_4mv_luma_intfr(ctx, 3, 0, false)?;
                mc_4mv_chroma4(ctx, 0, 0, false)?;
            } else {
                let mut dmv = [0i32; 2];
                if entry[2] != 0 {
                    let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                    dmv = [dx, dy];
                }
                pred_mv_intfr(ctx, 0, dmv, 1, 0);
                mc_1mv_intfr(ctx, 0, false)?;
            }

            if cbp != 0 {
                get_mquant(ctx, &mut mquant);
            }
            ctx.m.qscale[pos] = mquant;
            if !ctx.v.ttmbf && cbp != 0 {
                ttmb = sym(ctx.br, block::ttmb_vlc(ctx.v.tt_index))? as i32;
            }
            (block_cbp, block_tt) = decode_intfr_residual(ctx, &idx, cbp, mquant, ttmb, fieldtx)?;
        }
    } else {
        ctx.m.is_intra[pos] = 0;
        for &b in &idx {
            ctx.m.mb_type[b] = 0;
            ctx.m.dc_val[b] = 0;
        }
        ctx.m.qscale[pos] = 0;
        for &b in idx.iter().take(4) {
            ctx.m.blk_mv_type[b] = 0;
        }
        pred_mv_intfr(ctx, 0, [0, 0], 1, 0);
        mc_1mv_intfr(ctx, 0, false)?;
        ctx.v.fieldtx_plane[mb_idx] = 0;
    }

    if ctx.v.overlap && ctx.v.pq >= 9 {
        loopfilter::p_overlap_filter(ctx.m, mb_x, mb_y, Some(&ctx.v.fieldtx_plane));
    }
    ctx.m.cbp[pos] = block_cbp;
    ctx.m.ttblk[pos] = block_tt;
    Ok(())
}

/// Decodes the macroblock rows `rows` of an interlaced frame P picture.
pub(super) fn decode_p_blocks_intfr(ctx: &mut Ctx, rows: Range<usize>) -> Result<()> {
    if ctx.last.is_none() {
        return Err(inter::missing_reference());
    }
    block::p_codingsets(ctx.v)?;
    let start = rows.start;
    for mb_y in rows {
        ctx.mb_y = mb_y;
        ctx.first_slice_line = mb_y == start;
        for mb_x in 0..ctx.m.mb_w {
            ctx.mb_x = mb_x;
            let mb_idx = mb_y * ctx.m.mb_w + mb_x;
            decode_p_mb_intfr(ctx, mb_idx)?;
            if ctx.br.overrun() {
                return Err(bad("the interlaced P frame runs past its data"));
            }
        }
    }
    Ok(())
}

/// Decodes one macroblock of an interlaced frame B picture (`vc1_decode_b_mb_intfr`).
fn decode_b_mb_intfr(ctx: &mut Ctx, mb_idx: usize, bwd: &Picture) -> Result<()> {
    let (mb_x, mb_y) = (ctx.mb_x, ctx.mb_y);
    let pos = ctx.m.mb_pos(mb_x as isize, mb_y as isize);
    let idx = ctx.m.block_index(mb_x, mb_y);
    let mut mquant = ctx.v.pq as i32;
    let mut ttmb = ctx.v.ttfrm as i32;
    let skipped = if ctx.v.skip_is_raw { ctx.br.bit() } else { ctx.v.skip_plane[mb_idx] != 0 };
    let vlcs = ivlcs();

    let mut idx_mbmode = 0usize;
    let mut twomv = false;
    if !skipped {
        idx_mbmode = sym(ctx.br, &vlcs.mbmode_non4mv[ctx.v.mbmodetab])?;
        if VC1_MBMODE_INTFRP[0][idx_mbmode][0] == MV_PMODE_INTFR_2MV_FIELD {
            twomv = true;
            for &b in idx.iter().take(4) {
                ctx.m.blk_mv_type[b] = 1;
            }
        } else {
            for &b in idx.iter().take(4) {
                ctx.m.blk_mv_type[b] = 0;
            }
        }
    }

    let (mut block_cbp, mut block_tt) = (0u32, 0u32);
    if VC1_MBMODE_INTFRP[0][idx_mbmode][0] == MV_PMODE_INTFR_INTRA {
        block_cbp = decode_intfr_intra_mb(ctx, mb_idx, &idx, pos, true)?;
    } else {
        ctx.m.is_intra[pos] = 0;
        let direct = if ctx.v.dmb_is_raw { ctx.br.bit() } else { ctx.v.direct_plane[mb_idx] != 0 };

        if direct {
            let (bf, qs) = (ctx.v.bfraction, ctx.v.quarter_sample);
            let co0 = bwd.mv[1][idx[0]];
            let f0 = [scale_mv(co0[0] as i32, bf, false, qs) as i16, scale_mv(co0[1] as i32, bf, false, qs) as i16];
            let b0 = [scale_mv(co0[0] as i32, bf, true, qs) as i16, scale_mv(co0[1] as i32, bf, true, qs) as i16];
            ctx.cur.mv[0][idx[0]] = f0;
            ctx.cur.mv[1][idx[0]] = b0;
            if twomv {
                let co2 = bwd.mv[1][idx[2]];
                let f2 = [scale_mv(co2[0] as i32, bf, false, qs) as i16, scale_mv(co2[1] as i32, bf, false, qs) as i16];
                let b2 = [scale_mv(co2[0] as i32, bf, true, qs) as i16, scale_mv(co2[1] as i32, bf, true, qs) as i16];
                ctx.cur.mv[0][idx[2]] = f2;
                ctx.cur.mv[1][idx[2]] = b2;
                ctx.cur.mv[0][idx[1]] = f0;
                ctx.cur.mv[1][idx[1]] = b0;
                ctx.cur.mv[0][idx[3]] = f2;
                ctx.cur.mv[1][idx[3]] = b2;
            } else {
                for &b in &idx[1..4] {
                    ctx.cur.mv[0][b] = f0;
                    ctx.cur.mv[1][b] = b0;
                }
            }
        }

        let mut bmvtype = BMV_BACKWARD;
        let mut mvsw = false;
        if !direct {
            bmvtype = match decode012(ctx.br) {
                0 => {
                    if ctx.v.bfraction >= 128 {
                        BMV_BACKWARD
                    } else {
                        BMV_FORWARD
                    }
                }
                1 => {
                    if ctx.v.bfraction >= 128 {
                        BMV_FORWARD
                    } else {
                        BMV_BACKWARD
                    }
                }
                _ => BMV_INTERPOLATED,
            };
            if twomv && bmvtype != BMV_INTERPOLATED {
                mvsw = ctx.br.bit();
            }
        }

        if !skipped {
            let entry = VC1_MBMODE_INTFRP[0][idx_mbmode];
            let mb_has_coeffs = entry[3] != 0;
            let cbp = if mb_has_coeffs { 1 + sym(ctx.br, &vlcs.icbp[ctx.v.icbptab])? as u32 } else { 0 };
            let mut fourmvbp = 0usize;
            let mut twomvbp = 0usize;
            if !direct {
                if bmvtype == BMV_INTERPOLATED && twomv {
                    fourmvbp = sym(ctx.br, &vlcs.fourmv[ctx.v.fourmvbptab])?;
                } else if bmvtype == BMV_INTERPOLATED || twomv {
                    twomvbp = sym(ctx.br, &vlcs.twomv[ctx.v.twomvbptab])?;
                }
            }
            for &b in &idx {
                ctx.m.mb_type[b] = 0;
            }
            let fieldtx = entry[1] != 0;
            ctx.v.fieldtx_plane[mb_idx] = entry[1];

            if direct {
                if twomv {
                    for i in 0..4 {
                        mc_4mv_luma_intfr(ctx, i, 0, false)?;
                        mc_4mv_luma_intfr(ctx, i, 1, true)?;
                    }
                    mc_4mv_chroma4(ctx, 0, 0, false)?;
                    mc_4mv_chroma4(ctx, 1, 1, true)?;
                } else {
                    mc_1mv_intfr(ctx, 0, false)?;
                    mc_1mv_intfr(ctx, 1, true)?;
                }
            } else if twomv && bmvtype == BMV_INTERPOLATED {
                for i in 0..4 {
                    let dir = usize::from(i == 1 || i == 3);
                    let mut dmv = [0i32; 2];
                    if (fourmvbp >> (3 - i)) & 1 != 0 {
                        let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                        dmv = [dx, dy];
                    }
                    let j = if i > 1 { 2 } else { 0 };
                    pred_mv_intfr(ctx, j, dmv, 2, dir);
                    mc_4mv_luma_intfr(ctx, j, dir, dir != 0)?;
                    mc_4mv_luma_intfr(ctx, j + 1, dir, dir != 0)?;
                }
                mc_4mv_chroma4(ctx, 0, 0, false)?;
                mc_4mv_chroma4(ctx, 1, 1, true)?;
            } else if bmvtype == BMV_INTERPOLATED {
                let mut dmv = [0i32; 2];
                if twomvbp & 2 != 0 {
                    let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                    dmv = [dx, dy];
                }
                pred_mv_intfr(ctx, 0, dmv, 1, 0);
                mc_1mv_intfr(ctx, 0, false)?;

                let mut dmv = [0i32; 2];
                if twomvbp & 1 != 0 {
                    let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                    dmv = [dx, dy];
                }
                pred_mv_intfr(ctx, 0, dmv, 1, 1);
                mc_1mv_intfr(ctx, 1, true)?;
            } else if twomv {
                let dir = usize::from(bmvtype == BMV_BACKWARD);
                let dir2 = if mvsw { 1 - dir } else { dir };

                let mut dmv = [0i32; 2];
                if twomvbp & 2 != 0 {
                    let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                    dmv = [dx, dy];
                }
                pred_mv_intfr(ctx, 0, dmv, 2, dir);

                let mut dmv = [0i32; 2];
                if twomvbp & 1 != 0 {
                    let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                    dmv = [dx, dy];
                }
                pred_mv_intfr(ctx, 2, dmv, 2, dir2);

                if mvsw {
                    for i in 0..2 {
                        let m0 = ctx.cur.mv[dir][idx[i]];
                        ctx.cur.mv[dir][idx[i + 2]] = m0;
                        let m2 = ctx.cur.mv[dir2][idx[i + 2]];
                        ctx.cur.mv[dir2][idx[i]] = m2;
                    }
                } else {
                    pred_mv_intfr(ctx, 0, [0, 0], 2, 1 - dir);
                    pred_mv_intfr(ctx, 2, [0, 0], 2, 1 - dir);
                }

                mc_4mv_luma_intfr(ctx, 0, dir, false)?;
                mc_4mv_luma_intfr(ctx, 1, dir, false)?;
                mc_4mv_luma_intfr(ctx, 2, dir2, false)?;
                mc_4mv_luma_intfr(ctx, 3, dir2, false)?;
                mc_4mv_chroma4(ctx, dir, dir2, false)?;
            } else {
                let dir = usize::from(bmvtype == BMV_BACKWARD);
                let mut dmv = [0i32; 2];
                if entry[2] != 0 {
                    let (dx, dy, _) = get_mvdata_interlaced(ctx.v, ctx.br)?;
                    dmv = [dx, dy];
                }
                pred_mv_intfr(ctx, 0, dmv, 1, dir);
                for &b in idx.iter().take(4) {
                    ctx.m.blk_mv_type[b] = 1;
                }
                pred_mv_intfr(ctx, 0, [0, 0], 2, 1 - dir);
                for i in 0..2 {
                    let m0 = ctx.cur.mv[1 - dir][idx[i]];
                    ctx.cur.mv[1 - dir][idx[i + 2]] = m0;
                }
                mc_1mv_intfr(ctx, dir, false)?;
            }

            if cbp != 0 {
                get_mquant(ctx, &mut mquant);
            }
            ctx.m.qscale[pos] = mquant;
            if !ctx.v.ttmbf && cbp != 0 {
                ttmb = sym(ctx.br, block::ttmb_vlc(ctx.v.tt_index))? as i32;
            }
            (block_cbp, block_tt) = decode_intfr_residual(ctx, &idx, cbp, mquant, ttmb, fieldtx)?;
        } else {
            let mut dir = 0usize;
            for &b in &idx {
                ctx.m.mb_type[b] = 0;
                ctx.m.dc_val[b] = 0;
            }
            ctx.m.qscale[pos] = 0;
            for &b in idx.iter().take(4) {
                ctx.m.blk_mv_type[b] = 0;
            }
            if !direct {
                if bmvtype == BMV_INTERPOLATED {
                    pred_mv_intfr(ctx, 0, [0, 0], 1, 0);
                    pred_mv_intfr(ctx, 0, [0, 0], 1, 1);
                } else {
                    dir = usize::from(bmvtype == BMV_BACKWARD);
                    pred_mv_intfr(ctx, 0, [0, 0], 1, dir);
                    for &b in idx.iter().take(4) {
                        ctx.m.blk_mv_type[b] = 1;
                    }
                    pred_mv_intfr(ctx, 0, [0, 0], 2, 1 - dir);
                    for i in 0..2 {
                        let m0 = ctx.cur.mv[1 - dir][idx[i]];
                        ctx.cur.mv[1 - dir][idx[i + 2]] = m0;
                    }
                }
            }
            mc_1mv_intfr(ctx, dir, false)?;
            if direct || bmvtype == BMV_INTERPOLATED {
                mc_1mv_intfr(ctx, 1, true)?;
            }
            ctx.v.fieldtx_plane[mb_idx] = 0;
        }
    }

    ctx.m.cbp[pos] = block_cbp;
    ctx.m.ttblk[pos] = block_tt;
    Ok(())
}

/// Decodes the macroblock rows `rows` of an interlaced frame B picture.
pub(super) fn decode_b_blocks_intfr(ctx: &mut Ctx, rows: Range<usize>) -> Result<()> {
    if ctx.last.is_none() {
        return Err(inter::missing_reference());
    }
    let bwd = ctx.next.clone().ok_or_else(inter::missing_reference)?;
    block::p_codingsets(ctx.v)?;
    let start = rows.start;
    for mb_y in rows {
        ctx.mb_y = mb_y;
        ctx.first_slice_line = mb_y == start;
        for mb_x in 0..ctx.m.mb_w {
            ctx.mb_x = mb_x;
            let mb_idx = mb_y * ctx.m.mb_w + mb_x;
            decode_b_mb_intfr(ctx, mb_idx, &bwd)?;
            if ctx.br.overrun() {
                return Err(bad("the interlaced B frame runs past its data"));
            }
        }
    }
    Ok(())
}
