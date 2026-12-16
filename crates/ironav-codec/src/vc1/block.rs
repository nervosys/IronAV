//! The block and macroblock layers of the progressive Simple and Main profiles: the coefficient
//! VLCs, the intra block decoder with its DC and AC prediction, the picture loops, and the
//! placement of the intra blocks in the picture (`vc1_decode_i_block`, `vc1_decode_ac_coeff`,
//! `vc1_decode_i_blocks`, `vc1_put_blocks_clamped` of FFmpeg's `vc1_block.c`).

use std::ops::Range;
use std::sync::OnceLock;

use super::dsp::*;
use super::header::*;
use super::inter::{self, chroma_mv_4mv, pred_mv};
use super::loopfilter::i_overlap_filter;
use super::tables::*;
use super::{Ctx, Mbs, Picture, Vc1};
use crate::mpeg4::bits::{Bits, Vlc};
use ironav_core::{Error, Result};

/// The storage slot of each of the six blocks (`block_map`): blocks 0..3 are luma, 4 and 5 chroma.
pub(super) const BLOCK_MAP: [usize; 6] = [0, 2, 1, 3, 4, 5];

// the coding sets of AC coefficients (vc1.h)
const CS_HIGH_MOT_INTRA: usize = 0;
const CS_HIGH_MOT_INTER: usize = 1;
const CS_LOW_MOT_INTRA: usize = 2;
const CS_LOW_MOT_INTER: usize = 3;
const CS_MID_RATE_INTRA: usize = 4;
const CS_MID_RATE_INTER: usize = 5;
const CS_HIGH_RATE_INTRA: usize = 6;
const CS_HIGH_RATE_INTER: usize = 7;

/// The VLCs of the block layer, built once.
struct Vlcs {
    ac: Vec<Vlc>,
    /// The DC differential tables, by `dc_table_index` and then by chroma (`n >= 4`).
    dc: [[Vlc; 2]; 2],
    mb_i: Vlc,
    /// The inter tables: the transform type of a macroblock (by `tt_index`), the transform type of
    /// a block, the coded subblock pattern, the coded block pattern (by `cbptab`) and the
    /// motion vector differential (by `mv_table_index`).
    ttmb: Vec<Vlc>,
    ttblk: Vec<Vlc>,
    subblk: Vec<Vlc>,
    cbpcy: Vec<Vlc>,
    mvdiff: Vec<Vlc>,
}

fn vlcs() -> &'static Vlcs {
    static V: OnceLock<Vlcs> = OnceLock::new();
    V.get_or_init(|| {
        let ac = (0..8)
            .map(|cs| {
                let size = VC1_AC_SIZES[cs];
                Vlc::new((0..size).map(|i| (VC1_AC_TABLES_CODES[cs][i], VC1_AC_TABLES_BITS[cs][i] as u32)))
            })
            .collect();
        let dc_vlc = |t: usize, c: usize| {
            Vlc::new((0..120).map(|s| (MSMP4_DC_TABLES[t][c][s][0], MSMP4_DC_TABLES[t][c][s][1])))
        };
        let dc = [[dc_vlc(0, 0), dc_vlc(0, 1)], [dc_vlc(1, 0), dc_vlc(1, 1)]];
        let mb_i = Vlc::new((0..64).map(|s| (MSMP4_MB_I_TABLE[s][0] as u32, MSMP4_MB_I_TABLE[s][1] as u32)));
        let ttmb = (0..3).map(|t| Vlc::new((0..16).map(|s| (VC1_TTMB_CODES[t][s] as u32, VC1_TTMB_BITS[t][s] as u32)))).collect();
        let ttblk = (0..3).map(|t| Vlc::new((0..8).map(|s| (VC1_TTBLK_CODES[t][s] as u32, VC1_TTBLK_BITS[t][s] as u32)))).collect();
        let subblk = (0..3).map(|t| Vlc::new((0..15).map(|s| (VC1_SUBBLKPAT_CODES[t][s] as u32, VC1_SUBBLKPAT_BITS[t][s] as u32)))).collect();
        let cbpcy = (0..4).map(|t| Vlc::new((0..64).map(|s| (VC1_CBPCY_P_CODES[t][s] as u32, VC1_CBPCY_P_BITS[t][s] as u32)))).collect();
        let mvdiff = (0..4).map(|t| Vlc::new((0..73).map(|s| (VC1_MV_DIFF_CODES[t][s] as u32, VC1_MV_DIFF_BITS[t][s] as u32)))).collect();
        Vlcs { ac, dc, mb_i, ttmb, ttblk, subblk, cbpcy, mvdiff }
    })
}

/// The transform type VLC of the inter macroblocks, by `tt_index` (`ff_vc1_ttmb_vlc`).
pub(super) fn ttmb_vlc(tt_index: usize) -> &'static Vlc {
    &vlcs().ttmb[tt_index]
}

/// A VLC symbol read; an invalid code is an error (the stream is damaged).
pub(super) fn sym(br: &mut Bits, vlc: &Vlc) -> Result<usize> {
    vlc.read(br).ok_or_else(|| Error::invalid_input("VC-1: invalid VLC code"))
}

/// Reads one AC coefficient (`vc1_decode_ac_coeff`): returns (last, run skipped, signed level).
fn decode_ac_coeff(v: &mut Vc1, br: &mut Bits, codingset: usize) -> Result<(bool, usize, i32)> {
    let vl = &vlcs().ac[codingset];
    let size = VC1_AC_SIZES[codingset];
    let mut index = sym(br, vl)?;
    let (run, level, lst, sign);
    if index != size - 1 {
        run = VC1_INDEX_DECODE_TABLE[codingset][index][0] as usize;
        level = VC1_INDEX_DECODE_TABLE[codingset][index][1] as i32;
        lst = index >= VC1_LAST_DECODE_TABLE[codingset] || br.left() < 0;
        sign = br.read(1) as i32;
    } else {
        let escape = decode210(br);
        if escape != 2 {
            index = sym(br, vl)?;
            if index >= size - 1 {
                return Err(Error::invalid_input("VC-1: invalid AC index"));
            }
            let mut r = VC1_INDEX_DECODE_TABLE[codingset][index][0] as usize;
            let mut l = VC1_INDEX_DECODE_TABLE[codingset][index][1] as i32;
            lst = index >= VC1_LAST_DECODE_TABLE[codingset];
            if escape == 0 {
                if lst {
                    l += VC1_LAST_DELTA_LEVEL_TABLE[codingset][r] as i32;
                } else {
                    l += VC1_DELTA_LEVEL_TABLE[codingset][r] as i32;
                }
            } else if lst {
                r += VC1_LAST_DELTA_RUN_TABLE[codingset][l as usize] as usize + 1;
            } else {
                r += VC1_DELTA_RUN_TABLE[codingset][l as usize] as usize + 1;
            }
            run = r;
            level = l;
            sign = br.read(1) as i32;
        } else {
            lst = br.read(1) != 0;
            if v.esc3_level_length == 0 {
                if v.pq < 8 || v.dquantfrm {
                    v.esc3_level_length = br.read(3);
                    if v.esc3_level_length == 0 {
                        v.esc3_level_length = br.read(2) + 8;
                    }
                } else {
                    v.esc3_level_length = get_unary(br, true, 6) + 2;
                }
                v.esc3_run_length = 3 + br.read(2);
            }
            run = br.read(v.esc3_run_length) as usize;
            sign = br.read(1) as i32;
            level = br.read(v.esc3_level_length) as i32;
        }
    }
    // (level ^ -sign) + sign: negate when sign is set
    let value = (level ^ -sign) + sign;
    Ok((lst, run, value))
}

/// The DC predicted value and the direction of its prediction (`vc1_i_pred_dc`): the index of
/// the block whose DC is the prediction is returned through `dc_idx`'s neighbour choice.
fn i_pred_dc(ctx: &Ctx, n: usize, idx: usize, wrap: usize) -> (i32, bool) {
    const DCPRED: [u16; 32] = [
        65535, 1024, 512, 341, 256, 205, 171, 146, 128, 114, 102, 93, 85, 79, 73, 68, 64, 60, 57, 54, 51, 49,
        47, 45, 43, 41, 39, 38, 37, 35, 34, 33,
    ];
    let m = &ctx.m;
    let scale = ctx.v.y_dc_scale as usize;
    let mut c = m.dc_val[idx - 1] as i32;
    let mut b = m.dc_val[idx - 1 - wrap] as i32;
    let mut a = m.dc_val[idx - wrap] as i32;
    let first_line = ctx.first_slice_line;
    let mb_x0 = ctx.mb_x == 0;
    if ctx.v.pq < 9 || !ctx.v.overlap {
        if first_line && n != 2 && n != 3 {
            a = DCPRED[scale] as i32;
            b = a;
        }
        if mb_x0 && n != 1 && n != 3 {
            c = DCPRED[scale] as i32;
            b = c;
        }
    } else {
        if first_line && n != 2 && n != 3 {
            a = 0;
            b = 0;
        }
        if mb_x0 && n != 1 && n != 3 {
            c = 0;
            b = 0;
        }
    }
    if (a - b).abs() <= (b - c).abs() {
        (c, true) // left
    } else {
        (a, false) // top
    }
}

/// The coded flag of a luma block predicted from its neighbours (`vc1_coded_block_pred`).
fn coded_block_pred(m: &mut Mbs, idx: usize, diff: u8, wrap: usize) -> u8 {
    let a = m.coded_block[idx - 1];
    let b = m.coded_block[idx - 1 - wrap];
    let c = m.coded_block[idx - wrap];
    let pred = if b == c { a } else { c };
    m.coded_block[idx] = pred ^ diff;
    pred ^ diff
}

/// Decodes one intra block (`vc1_decode_i_block`) into `block`, with its DC and AC prediction.
#[allow(clippy::too_many_arguments)]
fn decode_i_block(ctx: &mut Ctx, block: &mut [i16; 64], n: usize, idx: usize, coded: bool, codingset: usize) -> Result<()> {
    let wrap = if n < 4 { ctx.m.b8 } else { ctx.m.mb_stride };
    let dc_table = ctx.v.dc_table_index;
    let dcdiff_sym = sym(ctx.br, &vlcs().dc[dc_table][(n >= 4) as usize])?;
    let mut dcdiff = dcdiff_sym as i32;
    if dcdiff != 0 {
        let pq = ctx.v.pq as i32;
        let m = if pq == 1 || pq == 2 { 3 - pq } else { 0 };
        if dcdiff == 119 {
            dcdiff = ctx.br.read((8 + m) as u32) as i32;
        } else if m != 0 {
            dcdiff = (dcdiff << m) + ctx.br.read(m as u32) as i32 - ((1 << m) - 1);
        }
        if ctx.br.bit() {
            dcdiff = -dcdiff;
        }
    }
    let (pred, dir_left) = i_pred_dc(ctx, n, idx, wrap);
    dcdiff += pred;
    ctx.m.dc_val[idx] = dcdiff as i16;
    block[0] = (dcdiff * ctx.v.y_dc_scale) as i16;

    // the AC prediction source: the left block (entries 0..8) or the top block (entries 8..16)
    let (src_idx, src_off) = if dir_left { (idx - 1, 0) } else { (idx - wrap, 8) };
    let (left_sh, top_sh) = (ctx.v.left_blk_sh(), ctx.v.top_blk_sh());
    let sh = if dir_left { left_sh } else { top_sh };
    let scale = (ctx.v.pq * 2 + ctx.v.halfpq as u8) as i32;
    let pquantizer = ctx.v.pquantizer;
    let pq = ctx.v.pq as i32;

    if coded {
        let zz = if ctx.v.ac_pred {
            if dir_left { 3 } else { 2 }
        } else {
            1
        };
        let mut last = false;
        let mut i: usize = 1;
        while !last {
            let (lst, skip, value) = decode_ac_coeff(ctx.v, ctx.br, codingset)?;
            last = lst;
            i += skip;
            if i > 63 {
                break;
            }
            block[ctx.v.zz_8x8[zz][i] as usize] = value as i16;
            i += 1;
        }
        if ctx.v.ac_pred {
            for k in 1..8 {
                block[k << sh] += ctx.m.ac_val[src_idx][src_off + k];
            }
        }
        for k in 1..8 {
            ctx.m.ac_val[idx][k] = block[k << left_sh];
            ctx.m.ac_val[idx][k + 8] = block[k << top_sh];
        }
        for k in 1..64 {
            if block[k] != 0 {
                block[k] = (block[k] as i32 * scale) as i16;
                if !pquantizer {
                    block[k] = (block[k] as i32 + if block[k] < 0 { -pq } else { pq }) as i16;
                }
            }
        }
    } else {
        ctx.m.ac_val[idx] = [0; 16];
        if ctx.v.ac_pred {
            let (sh, off_cur) = if dir_left { (left_sh, 0) } else { (top_sh, 8) };
            for k in 0..8 {
                ctx.m.ac_val[idx][off_cur + k] = ctx.m.ac_val[src_idx][src_off + k];
            }
            for k in 1..8 {
                let v = ctx.m.ac_val[src_idx][src_off + k] as i32 * scale;
                block[k << sh] = v as i16;
                if !pquantizer && block[k << sh] != 0 {
                    let w = block[k << sh] as i32;
                    block[k << sh] = (w + if w < 0 { -pq } else { pq }) as i16;
                }
            }
        }
    }
    Ok(())
}

impl Vc1 {
    /// The shift of the left neighbour's AC coefficients (`left_blk_sh`, 0 on this transform path).
    pub(super) fn left_blk_sh(&self) -> usize {
        0
    }

    /// The shift of the top neighbour's AC coefficients (`top_blk_sh`, 3 on this transform path).
    pub(super) fn top_blk_sh(&self) -> usize {
        3
    }
}

/// The codingset of the luma and the chroma AC tables of an I picture (`vc1_decode_i_blocks`).
fn i_codingsets(v: &mut Vc1) -> Result<()> {
    v.codingset = match v.y_ac_table_index {
        0 => {
            if v.pqindex <= 8 {
                CS_HIGH_RATE_INTRA
            } else {
                CS_LOW_MOT_INTRA
            }
        }
        1 => CS_HIGH_MOT_INTRA,
        2 => CS_MID_RATE_INTRA,
        _ => return Err(Error::invalid_input("VC-1: invalid luma AC table")),
    };
    v.codingset2 = match v.c_ac_table_index {
        0 => {
            if v.pqindex <= 8 {
                CS_HIGH_RATE_INTER
            } else {
                CS_LOW_MOT_INTER
            }
        }
        1 => CS_HIGH_MOT_INTER,
        2 => CS_MID_RATE_INTER,
        _ => return Err(Error::invalid_input("VC-1: invalid chroma AC table")),
    };
    Ok(())
}

/// The intra macroblock of an I picture (or an intra macroblock of a BI picture): the cbp,
/// `ac_pred`, the six blocks, and the overlap smoothing of the blocks (`ff_vc1_i_overlap_filter`).
fn decode_i_mb(ctx: &mut Ctx, mb_idx: usize) -> Result<()> {
    let cbp_sym = sym(ctx.br, &vlcs().mb_i)? as u32;
    let mut cbp = cbp_sym;
    ctx.v.ac_pred = ctx.br.bit();
    let idx = ctx.m.block_index(ctx.mb_x, ctx.mb_y);
    let mut blocks = [[0i16; 64]; 6];
    for k in 0..6 {
        let mut val = (cbp >> (5 - k)) & 1;
        if k < 4 {
            let wrap = ctx.m.b8;
            val = coded_block_pred(ctx.m, idx[k], val as u8, wrap) as u32;
            cbp |= val << (5 - k);
        }
        let cs = if k < 4 { ctx.v.codingset } else { ctx.v.codingset2 };
        // the block is decoded into its storage slot
        let slot = BLOCK_MAP[k];
        decode_i_block(ctx, &mut blocks[slot], k, idx[k], val != 0, cs)?;
    }
    for slot in 0..6 {
        inv_trans_8x8(&mut blocks[slot]);
    }
    ctx.m.blocks[mb_idx] = blocks;
    ctx.m.mb_type[idx[0]] = 1;
    Ok(())
}

/// Decodes the I picture of the progressive profiles (`vc1_decode_i_blocks`). Intra blocks are
/// kept per macroblock and put by `put_intra_blocks`.
pub(super) fn decode_i_blocks(ctx: &mut Ctx, rows: Range<usize>) -> Result<()> {
    i_codingsets(ctx.v)?;
    ctx.v.y_dc_scale = WMV3_DC_SCALE_TABLE[ctx.v.pq as usize] as i32;
    let start = rows.start;
    clear_coded_row_above(ctx.m, start);
    for mb_y in rows {
        ctx.mb_y = mb_y;
        ctx.first_slice_line = mb_y == start;
        for mb_x in 0..ctx.m.mb_w {
            ctx.mb_x = mb_x;
            let mb_idx = mb_y * ctx.m.mb_w + mb_x;
            let pos = ctx.m.mb_pos(mb_x as isize, mb_y as isize);
            ctx.m.qscale[pos] = ctx.v.pq as i32;
            ctx.m.is_intra[pos] = 0x3F;
            decode_i_mb(ctx, mb_idx)?;
            // the overlap smoothing and the range reduction of this macroblock (the order of
            // vc1_decode_i_blocks: overlap first, then the scaling of the range reduced blocks)
            if ctx.v.overlap && ctx.v.pq >= 9 {
                i_overlap_filter(ctx.m, ctx.mb_x, ctx.mb_y, mb_idx, true, None, None);
                if ctx.v.rangeredfrm {
                    for slot in 0..6 {
                        for j in 0..64 {
                            ctx.m.blocks[mb_idx][slot][j] = ctx.m.blocks[mb_idx][slot][j].wrapping_mul(2);
                        }
                    }
                }
            } else if ctx.v.rangeredfrm {
                for slot in 0..6 {
                    for j in 0..64 {
                        ctx.m.blocks[mb_idx][slot][j] = (ctx.m.blocks[mb_idx][slot][j] - 64).wrapping_mul(2);
                    }
                }
            }
        }
    }
    Ok(())
}

/// One intra block of an Advanced profile intra picture (`vc1_decode_i_block_adv`): the DC with its
/// prediction, the AC coefficients in the scan of the prediction direction, the AC prediction from
/// the neighbour that the direction names (rescaled when the quantisers differ), and the dequantising.
/// The predictors of the block are stored for the blocks after it.
#[allow(clippy::too_many_arguments)]
fn decode_i_block_adv(ctx: &mut Ctx, block: &mut [i16; 64], n: usize, idx: usize, coded: bool, codingset: usize, mquant: i32, a_avail: bool, c_avail: bool) -> Result<()> {
    let quant = mquant.abs().min(31);
    let halfpq = ctx.v.halfpq as i32;
    let pquantizer = ctx.v.pquantizer;
    let scale_half = if mquant < 0 { 0 } else { halfpq };

    let dc_table = ctx.v.dc_table_index;
    let mut dcdiff = sym(ctx.br, &vlcs().dc[dc_table][(n >= 4) as usize])? as i32;
    if dcdiff != 0 {
        let m = if quant == 1 || quant == 2 { 3 - quant } else { 0 };
        if dcdiff == 119 {
            dcdiff = ctx.br.read((8 + m) as u32) as i32;
        } else if m != 0 {
            dcdiff = (dcdiff << m) + ctx.br.read(m as u32) as i32 - ((1 << m) - 1);
        }
        if ctx.br.bit() {
            dcdiff = -dcdiff;
        }
    }
    let (pred, dir_left) = pred_dc_p(ctx, n, idx, a_avail, c_avail);
    dcdiff += pred;
    ctx.m.dc_val[idx] = dcdiff as i16;
    ctx.v.y_dc_scale = WMV3_DC_SCALE_TABLE[quant as usize] as i32;
    block[0] = (dcdiff * ctx.v.y_dc_scale) as i16;

    // the AC prediction is used when a neighbour exists; the scan follows the prediction direction
    let use_pred = ctx.v.ac_pred && (a_avail || c_avail);
    let zz = &ctx.v.zz_8x8;
    let is_intfr = ctx.v.fcm == super::field::FCM_FRAME;
    let scan = if ctx.v.ac_pred {
        if !use_pred && is_intfr {
            ctx.v.zzi_8x8
        } else if dir_left {
            zz[3]
        } else {
            zz[2]
        }
    } else if is_intfr {
        ctx.v.zzi_8x8
    } else {
        zz[1]
    };
    let wrap = if n < 4 { ctx.m.b8 } else { ctx.m.mb_stride };
    let src_idx = if dir_left { idx - 1 } else { idx - wrap };
    let src_off = if dir_left { 0 } else { 8 };
    let (left_sh, top_sh) = (ctx.v.left_blk_sh(), ctx.v.top_blk_sh());
    let sh = if dir_left { left_sh } else { top_sh };
    let scale = quant * 2 + scale_half;

    // the quantisers of this block and of the neighbour its prediction comes from (`q2`)
    let mb = ctx.m.mb_pos(ctx.mb_x as isize, ctx.mb_y as isize);
    let q1_raw = ctx.m.qscale[mb];
    let q2_raw = if n == 3 || (dir_left && n == 1) || (!dir_left && n == 2) {
        q1_raw
    } else if dir_left {
        if c_avail {
            ctx.m.qscale[ctx.m.mb_pos(ctx.mb_x as isize - 1, ctx.mb_y as isize)]
        } else {
            0
        }
    } else if a_avail && ctx.mb_y > 0 {
        ctx.m.qscale[ctx.m.mb_pos(ctx.mb_x as isize, ctx.mb_y as isize - 1)]
    } else {
        0
    };
    let qs_of = |q: i32| q.abs() * 2 + (if q < 0 { 0 } else { halfpq }) - 1;
    let dq = |q1s: i32| VC1_DQSCALE[(q1s - 1) as usize];
    // the neighbour's predictors, rescaled to this block's quantiser when the two differ
    let predictors = |m: &Mbs, q1: i32, q2: i32| -> [i16; 8] {
        let mut p = [0i16; 8];
        let src = &m.ac_val[src_idx];
        for k in 1..8 {
            let v = src[src_off + k] as i32;
            p[k] = if q2 != 0 && q1 != q2 {
                (((v.wrapping_mul(q2)).wrapping_mul(dq(q1)).wrapping_add(0x20000)) >> 18) as i16
            } else {
                v as i16
            };
        }
        p
    };
    let mut stored = [0i16; 16];
    let (q1s, q2s) = (qs_of(q1_raw), if q2_raw != 0 { qs_of(q2_raw) } else { 0 });
    if q1s < 1 {
        return Err(Error::invalid_input("VC-1: invalid quantiser in AC prediction"));
    }
    if coded {
        let mut last = false;
        let mut i: usize = 1;
        while !last {
            let (lst, skip, value) = decode_ac_coeff(ctx.v, ctx.br, codingset)?;
            last = lst;
            i += skip;
            if i > 63 {
                break;
            }
            block[scan[i] as usize] = value as i16;
            i += 1;
        }
        if use_pred {
            let p = predictors(&*ctx.m, q1s, q2s);
            for k in 1..8 {
                block[k << sh] = (block[k << sh] as i32 + p[k] as i32) as i16;
            }
        }
        for k in 1..8 {
            stored[k] = block[k << left_sh];
            stored[k + 8] = block[k << top_sh];
        }
        for k in 1..64 {
            if block[k] != 0 {
                block[k] = (block[k] as i32 * scale) as i16;
                if !pquantizer {
                    block[k] = (block[k] as i32 + if block[k] < 0 { -quant } else { quant }) as i16;
                }
            }
        }
    } else if use_pred {
        // no coefficients: the predictors are the block's AC values, kept for the blocks after it
        let p = predictors(&*ctx.m, q1s, q2s);
        let off = if dir_left { 0 } else { 8 };
        for k in 1..8 {
            stored[off + k] = p[k];
            block[k << sh] = (p[k] as i32 * scale) as i16;
            if !pquantizer && block[k << sh] != 0 {
                let w = block[k << sh] as i32;
                block[k << sh] = (w + if w < 0 { -quant } else { quant }) as i16;
            }
        }
    }
    ctx.m.ac_val[idx] = stored;
    Ok(())
}

/// The first macroblock row of a slice has no row above it in the coded block flags: they are
/// cleared (`vc1_decode_i_blocks_adv`), as the flags of the previous slice's last row are not used.
fn clear_coded_row_above(m: &mut Mbs, start_row: usize) {
    if start_row == 0 {
        return;
    }
    let first = m.base + m.b8 * (2 * start_row - 1) - 2;
    m.coded_block[first..first + m.b8 + 1].iter_mut().for_each(|x| *x = 0);
}

/// One intra macroblock of an Advanced profile intra picture (`vc1_decode_i_blocks_adv`): the coded
/// block pattern, the AC prediction flag and the overflags of the macroblock, its quantiser, its six
/// blocks with their DC and AC prediction, and the overlap smoothing of the macroblock when its
/// overlap control asks for it (`ff_vc1_i_overlap_filter`).
fn decode_i_mb_adv(ctx: &mut Ctx, mb_idx: usize) -> Result<()> {
    let (x, y) = (ctx.mb_x, ctx.mb_y);
    let pos = ctx.m.mb_pos(x as isize, y as isize);
    if ctx.v.fieldtx_is_raw {
        ctx.v.fieldtx_plane[mb_idx] = ctx.br.bit() as u8;
    }
    let mut cbp = sym(ctx.br, &vlcs().mb_i)? as u32;
    ctx.v.ac_pred = if ctx.v.acpred_is_raw { ctx.br.bit() } else { ctx.v.acpred_plane[mb_idx] != 0 };
    if ctx.v.condover == CONDOVER_SELECT && ctx.v.overflg_is_raw {
        ctx.v.over_flags_plane[mb_idx] = ctx.br.bit() as u8;
    }
    let mut mquant = ctx.v.pq as i32;
    get_mquant(ctx, &mut mquant);
    ctx.m.qscale[pos] = mquant;
    let idx = ctx.m.block_index(x, y);
    let first_row = ctx.first_slice_line;
    let mut blocks = [[0i16; 64]; 6];
    for k in 0..6 {
        let mut val = (cbp >> (5 - k)) & 1;
        if k < 4 {
            val = coded_block_pred(ctx.m, idx[k], val as u8, ctx.m.b8) as u32;
            cbp |= val << (5 - k);
        }
        ctx.m.mb_type[idx[k]] = 1;
        let cs = if k < 4 { ctx.v.codingset } else { ctx.v.codingset2 };
        let a_avail = !first_row || k == 2 || k == 3;
        let c_avail = x > 0 || k == 1 || k == 3;
        let slot = BLOCK_MAP[k];
        decode_i_block_adv(ctx, &mut blocks[slot], k, idx[k], val != 0, cs, mquant, a_avail, c_avail)?;
        inv_trans_8x8(&mut blocks[slot]);
    }
    ctx.m.blocks[mb_idx] = blocks;
    if ctx.v.overlap && (ctx.v.pq >= 9 || ctx.v.condover != CONDOVER_NONE) {
        let pq9 = ctx.v.pq >= 9;
        let all = ctx.v.condover == CONDOVER_ALL;
        let fieldtx = if ctx.v.fcm == super::field::FCM_FRAME { Some(ctx.v.fieldtx_plane.as_slice()) } else { None };
        i_overlap_filter(ctx.m, x, y, mb_idx, pq9, Some((all, &ctx.v.over_flags_plane)), fieldtx);
    }
    Ok(())
}

/// The intra picture of the Advanced profile over the macroblock rows `rows` of a slice
/// (`vc1_decode_i_blocks_adv`). The first row of the slice has no row above it.
pub(super) fn decode_i_blocks_adv(ctx: &mut Ctx, rows: Range<usize>) -> Result<()> {
    i_codingsets(ctx.v)?;
    let start = rows.start;
    clear_coded_row_above(ctx.m, start);
    for mb_y in rows {
        ctx.mb_y = mb_y;
        ctx.first_slice_line = mb_y == start;
        for mb_x in 0..ctx.m.mb_w {
            ctx.mb_x = mb_x;
            let mb_idx = mb_y * ctx.m.mb_w + mb_x;
            let pos = ctx.m.mb_pos(mb_x as isize, mb_y as isize);
            ctx.m.is_intra[pos] = 0x3F;
            decode_i_mb_adv(ctx, mb_idx)?;
            if ctx.br.overrun() {
                return Err(Error::invalid_input("VC-1: the I picture runs past its data"));
            }
        }
    }
    Ok(())
}

/// The motion vector differential (`GET_MVDATA`): (dmv_x, dmv_y, the block has coefficients, intra).
fn get_mvdata(ctx: &mut Ctx) -> Result<(i32, i32, bool, bool)> {
    const OFFSET: [i32; 6] = [0, 1, 3, 7, 15, 31];
    const SIZE: [u32; 6] = [0, 2, 3, 4, 5, 8];
    let index_sym = sym(ctx.br, &vlcs().mvdiff[ctx.v.mv_table_index])?;
    let mut index = index_sym + 1;
    let has_coeffs = index > 36;
    if has_coeffs {
        index -= 37;
    }
    let qs = ctx.v.quarter_sample;
    match index {
        0 => Ok((0, 0, has_coeffs, false)),
        35 => {
            let dx = ctx.br.read(ctx.v.k_x - 1 + qs as u32) as i32;
            let dy = ctx.br.read(ctx.v.k_y - 1 + qs as u32) as i32;
            Ok((dx, dy, has_coeffs, false))
        }
        36 => Ok((0, 0, has_coeffs, true)),
        _ => {
            // one component: the offset of its size class, plus the bits that follow
            let component = |br: &mut Bits, i1: usize| {
                let mut base = OFFSET[i1];
                let val = SIZE[i1] - (!qs && i1 == 5) as u32;
                if val > 0 {
                    let bits = br.read(val) as i32;
                    let sign = -(bits & 1);
                    base = (sign ^ ((bits >> 1) + base)) - sign;
                }
                base
            };
            let dx = component(ctx.br, (index % 6) as usize);
            let dy = component(ctx.br, (index / 6) as usize);
            Ok((dx, dy, has_coeffs, false))
        }
    }
}

/// The macroblock quantiser of a macroblock whose DQUANT applies (`GET_MQUANT`): updates `mquant`
/// from the stream and the edges of the picture.
pub(super) fn get_mquant(ctx: &mut Ctx, mquant: &mut i32) {
    if !ctx.v.dquantfrm {
        return;
    }
    let (pq, altpq) = (ctx.v.pq as i32, ctx.v.altpq as i32);
    if ctx.v.dqprofile == DQPROFILE_ALL_MBS {
        if ctx.v.dqbilevel {
            *mquant = if ctx.br.bit() { -altpq } else { pq };
        } else {
            let mqdiff = ctx.br.read(3) as i32;
            *mquant = if mqdiff != 7 { -pq - mqdiff } else { -(ctx.br.read(5) as i32) };
        }
    }
    let sb = ctx.v.dqsbedge as u32;
    let edges = match ctx.v.dqprofile {
        DQPROFILE_SINGLE_EDGE => 1 << sb,
        DQPROFILE_DOUBLE_EDGES => (3 << sb) % 15,
        DQPROFILE_FOUR_EDGES => 15,
        _ => 0,
    };
    if edges & 1 != 0 && ctx.mb_x == 0 {
        *mquant = -altpq;
    }
    if edges & 2 != 0 && ctx.mb_y == 0 {
        *mquant = -altpq;
    }
    if edges & 4 != 0 && ctx.mb_x == ctx.m.mb_w - 1 {
        *mquant = -altpq;
    }
    if edges & 8 != 0 && ctx.mb_y == ctx.m.mb_h - 1 {
        *mquant = -altpq;
    }
    if *mquant == 0 || *mquant > 31 || *mquant < -31 {
        *mquant = 1;
    }
}

/// The codingsets of the intra and inter blocks of a P picture (`vc1_decode_p_blocks`), from the
/// chroma AC table index.
pub(super) fn p_codingsets(v: &mut Vc1) -> Result<()> {
    v.codingset = match v.c_ac_table_index {
        0 => {
            if v.pqindex <= 8 {
                CS_HIGH_RATE_INTRA
            } else {
                CS_LOW_MOT_INTRA
            }
        }
        1 => CS_HIGH_MOT_INTRA,
        2 => CS_MID_RATE_INTRA,
        _ => return Err(Error::invalid_input("VC-1: invalid AC table")),
    };
    v.codingset2 = match v.c_ac_table_index {
        0 => {
            if v.pqindex <= 8 {
                CS_HIGH_RATE_INTER
            } else {
                CS_LOW_MOT_INTER
            }
        }
        1 => CS_HIGH_MOT_INTER,
        _ => CS_MID_RATE_INTER,
    };
    Ok(())
}

/// The DC prediction of an inter-picture intra block (`ff_vc1_pred_dc`): the predicted value and
/// whether the prediction is from the left block (else from the top one). The neighbours' DCs are
/// scaled when their quantiser differs.
fn pred_dc_p(ctx: &Ctx, n: usize, idx: usize, a_avail: bool, c_avail: bool) -> (i32, bool) {
    let m = &*ctx.m;
    let mb = m.mb_pos(ctx.mb_x as isize, ctx.mb_y as isize);
    let q1 = m.qscale[mb].abs();
    let dq_index = WMV3_DC_SCALE_TABLE[q1 as usize] as i32 - 1;
    if dq_index < 0 {
        return (0, false);
    }
    let dqscale = VC1_DQSCALE[dq_index as usize] as u32;
    let wrap = if n < 4 { m.b8 } else { m.mb_stride };
    let mut c = m.dc_val[idx - 1] as i32;
    let mut b = m.dc_val[idx - 1 - wrap] as i32;
    let mut a = m.dc_val[idx - wrap] as i32;
    // the scale of a neighbour's DC, relative to this block's quantiser
    let scaled = |dc: i32, q2: i32| -> i32 {
        if q2 != 0 && q2 != q1 {
            let s = (dc as u32).wrapping_mul(WMV3_DC_SCALE_TABLE[q2 as usize] as u32).wrapping_mul(dqscale);
            (s.wrapping_add(0x20000) as i32) >> 18
        } else {
            dc
        }
    };
    let q_of = |x: isize, y: isize| m.qscale[m.mb_pos(x, y)].abs();
    let (x, y) = (ctx.mb_x as isize, ctx.mb_y as isize);
    if c_avail && n != 1 && n != 3 {
        c = scaled(c, q_of(x - 1, y));
    }
    if a_avail && n != 2 && n != 3 {
        a = scaled(a, q_of(x, y - 1));
    }
    if a_avail && c_avail && n != 3 {
        let (dx, dy) = (if n != 1 { -1 } else { 0 }, if n != 2 { -1 } else { 0 });
        b = scaled(b, q_of(x + dx, y + dy));
    }
    if c_avail && (!a_avail || (a - b).abs() <= (b - c).abs()) {
        (c, true)
    } else if a_avail {
        (a, false)
    } else {
        (0, true)
    }
}

/// One intra block of an inter picture (`vc1_decode_intra_block`): its DC and AC prediction with
/// the quantiser of the macroblock, into `block` (the transform is applied by the caller).
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_p_intra_block(ctx: &mut Ctx, block: &mut [i16; 64], n: usize, idx: usize, coded: bool, mquant: i32, codingset: usize, a_avail: bool, c_avail: bool) -> Result<()> {
    let quant = mquant.abs().min(31);
    let pquantizer = ctx.v.pquantizer;
    let halfpq = ctx.v.halfpq as i32;
    ctx.v.y_dc_scale = WMV3_DC_SCALE_TABLE[quant as usize] as i32;
    let scale_half = if mquant < 0 { 0 } else { halfpq };

    let dc_table = ctx.v.dc_table_index;
    let mut dcdiff = sym(ctx.br, &vlcs().dc[dc_table][(n >= 4) as usize])? as i32;
    if dcdiff != 0 {
        let m = if quant == 1 || quant == 2 { 3 - quant } else { 0 };
        if dcdiff == 119 {
            dcdiff = ctx.br.read((8 + m) as u32) as i32;
        } else if m != 0 {
            dcdiff = (dcdiff << m) + ctx.br.read(m as u32) as i32 - ((1 << m) - 1);
        }
        if ctx.br.bit() {
            dcdiff = -dcdiff;
        }
    }
    let (pred, mut dir_left) = pred_dc_p(ctx, n, idx, a_avail, c_avail);
    dcdiff += pred;
    ctx.m.dc_val[idx] = dcdiff as i16;
    block[0] = (dcdiff * ctx.v.y_dc_scale) as i16;

    let mut use_pred = ctx.v.ac_pred;
    if !a_avail {
        dir_left = true;
    }
    if !c_avail {
        dir_left = false;
    }
    if !a_avail && !c_avail {
        use_pred = false;
    }
    let wrap = if n < 4 { ctx.m.b8 } else { ctx.m.mb_stride };
    let src_idx = if dir_left { idx - 1 } else { idx - wrap };
    let src_off = if dir_left { 0 } else { 8 };
    let (left_sh, top_sh) = (ctx.v.left_blk_sh(), ctx.v.top_blk_sh());
    let scale = quant * 2 + scale_half;
    let mb = ctx.m.mb_pos(ctx.mb_x as isize, ctx.mb_y as isize);
    let q1_raw = ctx.m.qscale[mb];
    let mut q2_raw = 0i32;
    if dir_left && c_avail && (ctx.mb_x > 0 || ctx.mb_y > 0) {
        q2_raw = ctx.m.qscale[ctx.m.mb_pos(ctx.mb_x as isize - 1, ctx.mb_y as isize)];
    }
    if !dir_left && a_avail && ctx.mb_y > 0 {
        q2_raw = ctx.m.qscale[ctx.m.mb_pos(ctx.mb_x as isize, ctx.mb_y as isize - 1)];
    }
    if dir_left && n == 1 {
        q2_raw = q1_raw;
    }
    if !dir_left && n == 2 {
        q2_raw = q1_raw;
    }
    if n == 3 {
        q2_raw = q1_raw;
    }
    // the predictors' quantiser scale (the value the AC predictors are multiplied by)
    let qs_of = |q: i32| q.abs() * 2 + (if q < 0 { 0 } else { halfpq }) - 1;
    let dq = |q1s: i32| VC1_DQSCALE[(q1s - 1) as usize] as u32;
    // the scaled predictor of coefficient k: scaled by q2/q1 when the quantisers differ
    let rescale = |val: i16, q1s: i32, q2s: i32| -> i32 {
        ((((val as i32 * q2s) as u32).wrapping_mul(dq(q1s)).wrapping_add(0x20000)) as i32) >> 18
    };

    if coded {
        // the scan: progressive, or the interlaced one of field and frame pictures (an interlaced
        // frame's predicted block keeps the scan of its prediction direction)
        let zz: [u8; 64] = if ctx.v.fcm == 0 {
            ctx.v.zz_8x8[0]
        } else if use_pred && ctx.v.fcm == super::field::FCM_FRAME {
            ctx.v.zz_8x8[if dir_left { 3 } else { 2 }]
        } else {
            ctx.v.zzi_8x8
        };
        let mut last = false;
        let mut i: usize = 1;
        while !last {
            let (lst, skip, value) = decode_ac_coeff(ctx.v, ctx.br, codingset)?;
            last = lst;
            i += skip;
            if i > 63 {
                break;
            }
            block[zz[i] as usize] = value as i16;
            i += 1;
        }
        if use_pred {
            let q1 = qs_of(q1_raw);
            if q1 < 1 {
                return Err(Error::invalid_input("VC-1: invalid quantiser in AC prediction"));
            }
            let q2 = if q2_raw != 0 { qs_of(q2_raw) } else { 0 };
            let scaled = q2 != 0 && q1 != q2;
            for k in 1..8 {
                if dir_left {
                    let p = ctx.m.ac_val[src_idx][k];
                    let add = if scaled { rescale(p, q1, q2) } else { p as i32 };
                    block[k << left_sh] = (block[k << left_sh] as i32 + add) as i16;
                } else {
                    let p = ctx.m.ac_val[src_idx][src_off + k];
                    let add = if scaled { rescale(p, q1, q2) } else { p as i32 };
                    block[k << top_sh] = (block[k << top_sh] as i32 + add) as i16;
                }
            }
        }
        for k in 1..8 {
            ctx.m.ac_val[idx][k] = block[k << left_sh];
            ctx.m.ac_val[idx][k + 8] = block[k << top_sh];
        }
        for k in 1..64 {
            if block[k] != 0 {
                block[k] = (block[k] as i32 * scale) as i16;
                if !pquantizer {
                    block[k] = (block[k] as i32 + if block[k] < 0 { -quant } else { quant }) as i16;
                }
            }
        }
    } else {
        let mut acv = [0i16; 16];
        if use_pred {
            let q1s = qs_of(q1_raw);
            if q1s < 1 {
                return Err(Error::invalid_input("VC-1: invalid quantiser in AC prediction"));
            }
            let q2s = if q2_raw != 0 { qs_of(q2_raw) } else { 0 };
            let scaled = q2s != 0 && q1s != q2s;
            if dir_left {
                acv[..8].copy_from_slice(&ctx.m.ac_val[src_idx][..8]);
                if scaled {
                    for k in 1..8 {
                        acv[k] = rescale(acv[k], q1s, q2s) as i16;
                    }
                }
            } else {
                acv[8..].copy_from_slice(&ctx.m.ac_val[src_idx][8..]);
                if scaled {
                    for k in 1..8 {
                        acv[k + 8] = rescale(acv[k + 8], q1s, q2s) as i16;
                    }
                }
            }
        }
        ctx.m.ac_val[idx] = acv;
        if use_pred {
            let (sh, off) = if dir_left { (left_sh, 0) } else { (top_sh, 8) };
            for k in 1..8 {
                let v = acv[off + k] as i32 * scale;
                block[k << sh] = v as i16;
                if !pquantizer && block[k << sh] != 0 {
                    let w = block[k << sh] as i32;
                    block[k << sh] = (w + if w < 0 { -quant } else { quant }) as i16;
                }
            }
        }
    }
    Ok(())
}

/// One coded inter block (`vc1_decode_p_block`): its coefficients are added to the prediction at
/// `dst`. Returns the coded subblock pattern and the transform type of the block.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_p_block(v: &mut Vc1, br: &mut Bits, dst: &mut [u8], pos: usize, stride: usize, mquant: i32, ttmb: i32, first_block: bool) -> Result<(u32, u32)> {
    const TT_8X8: i32 = 0;
    const TT_8X4_BOTTOM: i32 = 1;
    const TT_8X4_TOP: i32 = 2;
    const TT_8X4: i32 = 3;
    const TT_4X8_RIGHT: i32 = 4;
    const TT_4X8_LEFT: i32 = 5;
    const TT_4X8: i32 = 6;
    const TT_4X4: i32 = 7;
    let mut block = [0i16; 64];
    let quant = mquant.abs();
    let scale = quant * 2 + if mquant < 0 { 0 } else { v.halfpq as i32 };
    let pquantizer = v.pquantizer;
    let mut ttblk = ttmb & 7;
    if ttmb == -1 {
        let s = sym(br, &vlcs().ttblk[v.tt_index])?;
        ttblk = VC1_TTBLK_TO_TT[v.tt_index][s] as i32;
    }
    let mut subblkpat: i32 = 0;
    if ttblk == TT_4X4 {
        subblkpat = !(sym(br, &vlcs().subblk[v.tt_index])? as i32 + 1);
    }
    if ttblk != TT_8X8
        && ttblk != TT_4X4
        && (v.ttmbf || (ttmb != -1 && (ttmb & 8) != 0 && !first_block) || (!v.res_rtm_flag && !first_block))
    {
        subblkpat = decode012(br) as i32;
        if subblkpat != 0 {
            subblkpat ^= 3;
        }
        if ttblk == TT_8X4_TOP || ttblk == TT_8X4_BOTTOM {
            ttblk = TT_8X4;
        }
        if ttblk == TT_4X8_RIGHT || ttblk == TT_4X8_LEFT {
            ttblk = TT_4X8;
        }
    }
    if ttblk == TT_8X4_TOP || ttblk == TT_8X4_BOTTOM {
        subblkpat = 2 - (ttblk == TT_8X4_TOP) as i32;
        ttblk = TT_8X4;
    }
    if ttblk == TT_4X8_RIGHT || ttblk == TT_4X8_LEFT {
        subblkpat = 2 - (ttblk == TT_4X8_LEFT) as i32;
        ttblk = TT_4X8;
    }
    let cs = v.codingset2;
    // the 8x4 and 4x8 scans of the Advanced profile differ from the WMV2 ones (FFmpeg zz_8x4/zz_4x8)
    // and the pictures of an interlaced sequence coded as fields or interlaced frames use the
    // interlaced scans
    let interlaced = v.fcm != 0;
    let (scan8x4, scan4x8): (&[u8], &[u8]) = if interlaced {
        (&ADV_INTERLACED_8X4_ZZ, &ADV_INTERLACED_4X8_ZZ)
    } else if v.profile == PROFILE_ADVANCED {
        (&ADV_PROGRESSIVE_8X4_ZZ, &ADV_PROGRESSIVE_4X8_ZZ)
    } else {
        (&WMV2_SCANTABLE_A, &WMV2_SCANTABLE_B)
    };
    let set = |block: &mut [i16; 64], idx: usize, value: i32| {
        let mut x = value * scale;
        if !pquantizer {
            x += if x < 0 { -quant } else { quant };
        }
        block[idx] = x as i16;
    };
    let zz8 = if interlaced { v.zzi_8x8 } else { v.zz_8x8[0] };
    let scan4x4: &[u8; 16] = if interlaced { &ADV_INTERLACED_4X4_ZZ } else { &VC1_SIMPLE_PROGRESSIVE_4X4_ZZ };
    let pat: i32;
    match ttblk {
        TT_8X8 => {
            pat = 0xF;
            let mut i = 0usize;
            let mut last = false;
            while !last {
                let (lst, skip, value) = decode_ac_coeff(v, br, cs)?;
                last = lst;
                i += skip;
                if i > 63 {
                    break;
                }
                set(&mut block, zz8[i] as usize, value);
                i += 1;
            }
            if i == 1 {
                inv_trans_8x8_dc(dst, pos, stride, &block);
            } else {
                inv_trans_8x8(&mut block);
                add_pixels_clamped(&block, dst, pos, stride);
            }
        }
        TT_4X4 => {
            pat = !subblkpat & 0xF;
            for j in 0..4 {
                let mut last = subblkpat & (1 << (3 - j)) != 0;
                let mut i = 0usize;
                let off = (j & 1) * 4 + (j & 2) * 16;
                while !last {
                    let (lst, skip, value) = decode_ac_coeff(v, br, cs)?;
                    last = lst;
                    i += skip;
                    if i > 15 {
                        break;
                    }
                    let idx = scan4x4[i] as usize;
                    i += 1;
                    set(&mut block, idx + off, value);
                }
                if subblkpat & (1 << (3 - j)) == 0 {
                    let p = pos + (j & 1) * 4 + (j & 2) * 2 * stride;
                    if i == 1 {
                        inv_trans_4x4_dc(dst, p, stride, &block[off..]);
                    } else {
                        inv_trans_4x4(dst, p, stride, &mut block[off..]);
                    }
                }
            }
        }
        TT_8X4 => {
            pat = !((subblkpat & 2) * 6 + (subblkpat & 1) * 3) & 0xF;
            for j in 0..2 {
                let mut last = subblkpat & (1 << (1 - j)) != 0;
                let mut i = 0usize;
                let off = j * 32;
                while !last {
                    let (lst, skip, value) = decode_ac_coeff(v, br, cs)?;
                    last = lst;
                    i += skip;
                    if i > 31 {
                        break;
                    }
                    let idx = scan8x4[i] as usize + off;
                    i += 1;
                    set(&mut block, idx, value);
                }
                if subblkpat & (1 << (1 - j)) == 0 {
                    let p = pos + j * 4 * stride;
                    if i == 1 {
                        inv_trans_8x4_dc(dst, p, stride, &block[off..]);
                    } else {
                        inv_trans_8x4(dst, p, stride, &mut block[off..]);
                    }
                }
            }
        }
        _ => {
            // TT_4X8
            pat = !(subblkpat * 5) & 0xF;
            for j in 0..2 {
                let mut last = subblkpat & (1 << (1 - j)) != 0;
                let mut i = 0usize;
                let off = j * 4;
                while !last {
                    let (lst, skip, value) = decode_ac_coeff(v, br, cs)?;
                    last = lst;
                    i += skip;
                    if i > 31 {
                        break;
                    }
                    let idx = scan4x8[i] as usize + off;
                    i += 1;
                    set(&mut block, idx, value);
                }
                if subblkpat & (1 << (1 - j)) == 0 {
                    let p = pos + j * 4;
                    if i == 1 {
                        inv_trans_4x8_dc(dst, p, stride, &block[off..]);
                    } else {
                        inv_trans_4x8(dst, p, stride, &mut block[off..]);
                    }
                }
            }
        }
    }
    Ok(((pat & 0xF) as u32, ttblk as u32))
}

/// The residual of one macroblock's blocks (the loop over the six blocks of `vc1_decode_p_mb`):
/// the intra blocks are kept for the put, the coded inter blocks are added to the prediction.
/// Returns the coded block pattern, the transform types and the intra blocks' mask.
pub(super) fn p_residual(ctx: &mut Ctx, mb_idx: usize, idx: &[usize; 6], intra: &[bool; 6], coded: &[bool; 6], mquant: i32, mut ttmb: i32) -> Result<(u32, u32, u8)> {
    let (mb_x, mb_y) = (ctx.mb_x, ctx.mb_y);
    let (ys, cs) = (ctx.m.mb_w * 16, ctx.m.mb_w * 8);
    let mut first_block = true;
    let (mut cbp, mut tt, mut imask) = (0u32, 0u32, 0u8);
    for k in 0..6 {
        if intra[k] {
            let wrap = if k < 4 { ctx.m.b8 } else { ctx.m.mb_stride };
            let a_avail = (k == 2 || k == 3 || !ctx.first_slice_line) && ctx.m.mb_type[idx[k] - wrap] != 0;
            let c_avail = (k == 1 || k == 3 || mb_x > 0) && ctx.m.mb_type[idx[k] - 1] != 0;
            let cset = if k >= 4 { ctx.v.codingset2 } else { ctx.v.codingset };
            let mut block = [0i16; 64];
            decode_p_intra_block(ctx, &mut block, k, idx[k], coded[k], mquant, cset, a_avail, c_avail)?;
            inv_trans_8x8(&mut block);
            if ctx.v.rangeredfrm {
                for x in block.iter_mut() {
                    *x = x.wrapping_mul(2);
                }
            }
            ctx.m.blocks[mb_idx][BLOCK_MAP[k]] = block;
            cbp |= 0xF << (k * 4);
            imask |= 1 << k;
        } else if coded[k] {
            let (pos, stride) = if k < 4 {
                ((mb_y * 16 + (k >> 1) * 8) * ys + mb_x * 16 + (k & 1) * 8, ys)
            } else {
                (mb_y * 8 * cs + mb_x * 8, cs)
            };
            let v = &mut *ctx.v;
            let br = &mut *ctx.br;
            let dst: &mut [u8] = match k {
                0..=3 => &mut ctx.cur.y,
                4 => &mut ctx.cur.u,
                _ => &mut ctx.cur.v,
            };
            let (pat, t) = decode_p_block(v, br, dst, pos, stride, mquant, ttmb, first_block)?;
            cbp |= pat << (k * 4);
            tt |= t << (k * 4);
            if !ctx.v.ttmbf && ttmb < 8 {
                ttmb = -1;
            }
            first_block = false;
        }
    }
    Ok((cbp, tt, imask))
}

/// The predicted intra flags of the blocks of a four-vector macroblock: the intra prediction needs
/// the AC prediction bit (`ac_pred`) when an intra block has an intra neighbour.
fn needs_ac_pred_bit(ctx: &Ctx, idx: &[usize; 6], intra: &[bool; 6]) -> bool {
    (0..6).any(|k| {
        intra[k] && {
            let wrap = if k < 4 { ctx.m.b8 } else { ctx.m.mb_stride };
            ((!ctx.first_slice_line || k == 2 || k == 3) && ctx.m.mb_type[idx[k] - wrap] != 0)
                || ((ctx.mb_x > 0 || k == 1 || k == 3) && ctx.m.mb_type[idx[k] - 1] != 0)
        }
    })
}

/// The motion compensation of a block's chroma from the four-vector macroblock's blocks, when at
/// least two of them are inter; returns the macroblock's chroma vector (zero otherwise).
fn chroma_4mv(ctx: &mut Ctx, rf: &Picture, idx: &[usize; 6]) -> [i16; 2] {
    // the co-located vector of a later B picture is the median (zero without two inter blocks)
    match chroma_mv_4mv(ctx.m, &ctx.cur.mv[0], idx) {
        Some(t) => {
            ctx.cur.mv[1][idx[0]] = [t[0] as i16, t[1] as i16];
            inter::mc_4mv_chroma(ctx.v, ctx.cur, rf, ctx.m.mb_w, ctx.m.mb_h, ctx.mb_x, ctx.mb_y, t)
        }
        None => {
            ctx.cur.mv[1][idx[0]] = [0, 0];
            [0, 0]
        }
    }
}

/// The progressive P macroblock (`vc1_decode_p_mb`): the motion vectors and their prediction,
/// the coded blocks, and the values the loop filter reads (the quantiser, the coded block pattern,
/// the transform types, the intra blocks and the chroma vector).
fn decode_p_mb(ctx: &mut Ctx, mb_idx: usize, rf: &Picture) -> Result<()> {
    let (mb_x, mb_y) = (ctx.mb_x, ctx.mb_y);
    let pos = ctx.m.mb_pos(mb_x as isize, mb_y as isize);
    let idx = ctx.m.block_index(mb_x, mb_y);
    let (mb_w, mb_h) = (ctx.m.mb_w, ctx.m.mb_h);
    let mut mquant = ctx.v.pq as i32;
    let ttmb = ctx.v.ttfrm as i32;
    for &b in &idx {
        ctx.m.dc_val[b] = 0;
    }
    let fourmv = if ctx.v.mv_type_is_raw { ctx.br.bit() } else { ctx.v.mv_type_mb_plane[mb_idx] != 0 };
    let skipped = if ctx.v.skip_is_raw { ctx.br.bit() } else { ctx.v.skip_plane[mb_idx] != 0 };
    let (mut cbp_out, mut tt_out, mut imask) = (0u32, 0u32, 0u8);

    if !fourmv {
        if !skipped {
            let (dx, dy, has, intra) = get_mvdata(ctx)?;
            let flags = [intra; 6];
            for &b in &idx {
                ctx.m.mb_type[b] = intra as u8;
            }
            let mut cbp = 0u32;
            if intra {
                ctx.m.luma_mv[pos] = [0, 0];
                ctx.cur.mv[0][idx[0]] = [0, 0];
            } else {
                let mv = pred_mv(ctx, 0, [dx, dy], true, &idx)?;
                ctx.m.luma_mv[pos] = inter::mc_1mv(ctx.v, ctx.cur, rf, mb_w, mb_h, mb_x, mb_y, mv);
                ctx.cur.mv[1][idx[0]] = mv;
            }
            if intra && !has {
                get_mquant(ctx, &mut mquant);
                ctx.v.ac_pred = ctx.br.bit();
            } else if has {
                if intra {
                    ctx.v.ac_pred = ctx.br.bit();
                }
                cbp = sym(ctx.br, &vlcs().cbpcy[ctx.v.cbptab])? as u32;
                get_mquant(ctx, &mut mquant);
            } else {
                mquant = ctx.v.pq as i32;
            }
            ctx.m.qscale[pos] = mquant;
            let mut ttmb_now = ttmb;
            if !ctx.v.ttmbf && !intra && has {
                ttmb_now = sym(ctx.br, &vlcs().ttmb[ctx.v.tt_index])? as i32;
            }
            let coded: [bool; 6] = std::array::from_fn(|i| (cbp >> (5 - i)) & 1 != 0);
            let (c, t, im) = p_residual(ctx, mb_idx, &idx, &flags, &coded, mquant, ttmb_now)?;
            cbp_out = c;
            tt_out = t;
            imask = im;
        } else {
            for &b in &idx {
                ctx.m.mb_type[b] = 0;
            }
            ctx.m.qscale[pos] = 0;
            let mv = pred_mv(ctx, 0, [0, 0], true, &idx)?;
            ctx.m.luma_mv[pos] = inter::mc_1mv(ctx.v, ctx.cur, rf, mb_w, mb_h, mb_x, mb_y, mv);
            ctx.cur.mv[1][idx[0]] = mv;
        }
    } else if !skipped {
        let cbp = sym(ctx.br, &vlcs().cbpcy[ctx.v.cbptab])? as u32;
        let mut is_intra = [false; 6];
        let mut is_coded = [false; 6];
        let mut intra_count = 0;
        for i in 0..6 {
            let val = (cbp >> (5 - i)) & 1 != 0;
            if i < 4 {
                let mut dmv = [0i32; 2];
                let mut has = false;
                let mut intra = false;
                if val {
                    let (dx, dy, h, it) = get_mvdata(ctx)?;
                    dmv = [dx, dy];
                    has = h;
                    intra = it;
                }
                is_intra[i] = intra;
                is_coded[i] = has;
                ctx.m.mb_type[idx[i]] = intra as u8;
                if !intra {
                    let mv = pred_mv(ctx, i, dmv, false, &idx)?;
                    inter::mc_4mv_luma(ctx.v, ctx.cur, rf, mb_w, mb_h, mb_x, mb_y, i, mv);
                } else {
                    ctx.cur.mv[0][idx[i]] = [0, 0];
                }
                intra_count += intra as i32;
            } else {
                is_intra[i] = intra_count >= 3;
                is_coded[i] = val;
                ctx.m.mb_type[idx[i]] = is_intra[i] as u8;
            }
            if i == 4 {
                ctx.m.luma_mv[pos] = chroma_4mv(ctx, rf, &idx);
            }
        }
        let coded_inter = (0..6).any(|i| !is_intra[i] && is_coded[i]);
        if intra_count != 0 || coded_inter {
            get_mquant(ctx, &mut mquant);
            ctx.m.qscale[pos] = mquant;
            ctx.v.ac_pred = if needs_ac_pred_bit(ctx, &idx, &is_intra) { ctx.br.bit() } else { false };
            let mut ttmb_now = ttmb;
            if !ctx.v.ttmbf && coded_inter {
                ttmb_now = sym(ctx.br, &vlcs().ttmb[ctx.v.tt_index])? as i32;
            }
            let (c, t, im) = p_residual(ctx, mb_idx, &idx, &is_intra, &is_coded, mquant, ttmb_now)?;
            cbp_out = c;
            tt_out = t;
            imask = im;
        } else {
            ctx.m.qscale[pos] = 0;
        }
    } else {
        for &b in &idx {
            ctx.m.mb_type[b] = 0;
        }
        ctx.m.qscale[pos] = 0;
        for i in 0..4 {
            let mv = pred_mv(ctx, i, [0, 0], false, &idx)?;
            inter::mc_4mv_luma(ctx.v, ctx.cur, rf, mb_w, mb_h, mb_x, mb_y, i, mv);
        }
        ctx.m.luma_mv[pos] = chroma_4mv(ctx, rf, &idx);
    }
    ctx.m.cbp[pos] = cbp_out;
    ctx.m.ttblk[pos] = tt_out;
    ctx.m.is_intra[pos] = imask;
    Ok(())
}

/// The P picture of the progressive profiles (`vc1_decode_p_blocks`): each macroblock is decoded
/// from the forward reference, its overlap smoothing is applied, and the intra blocks are kept for
/// the put of the picture.
pub(super) fn decode_p_blocks(ctx: &mut Ctx, rows: Range<usize>) -> Result<()> {
    let rf = ctx.last.clone().ok_or_else(inter::missing_reference)?;
    p_codingsets(ctx.v)?;
    let start = rows.start;
    for mb_y in rows {
        ctx.mb_y = mb_y;
        ctx.first_slice_line = mb_y == start;
        for mb_x in 0..ctx.m.mb_w {
            ctx.mb_x = mb_x;
            let mb_idx = mb_y * ctx.m.mb_w + mb_x;
            decode_p_mb(ctx, mb_idx, &rf)?;
            if ctx.v.overlap && ctx.v.pq >= 9 {
                super::loopfilter::p_overlap_filter(ctx.m, mb_x, mb_y, None);
            }
            if ctx.br.overrun() {
                return Err(Error::invalid_input("VC-1: the P picture runs past its data"));
            }
        }
    }
    Ok(())
}

/// The motion compensation of a B macroblock (`vc1_b_mc`): the forward vector from the forward
/// reference, the backward one from the backward reference, and for the direct and interpolated
/// macroblocks the backward prediction averaged into the forward one (`ff_vc1_interp_mc`).
fn b_mc(ctx: &mut Ctx, fwd: &Picture, bwd: &Picture, mv: [[i16; 2]; 2], direct: bool, mvtype: u8) {
    let (mb_x, mb_y) = (ctx.mb_x, ctx.mb_y);
    let (mb_w, mb_h) = (ctx.m.mb_w, ctx.m.mb_h);
    let v = &*ctx.v;
    let cur = &mut *ctx.cur;
    if direct || mvtype == inter::BMV_INTERPOLATED {
        inter::mc_block(v, cur, fwd, mb_w, mb_h, mb_x, mb_y, mv[0], 0, false, false);
        inter::mc_block(v, cur, bwd, mb_w, mb_h, mb_x, mb_y, mv[1], 1, true, true);
    } else if mvtype == inter::BMV_FORWARD {
        inter::mc_block(v, cur, fwd, mb_w, mb_h, mb_x, mb_y, mv[0], 0, false, false);
    } else {
        inter::mc_block(v, cur, bwd, mb_w, mb_h, mb_x, mb_y, mv[1], 1, false, false);
    }
}

/// The B macroblock of a progressive B picture (`vc1_decode_b_mb`): the direct, skipped, forward,
/// backward and interpolated macroblocks, with their vectors, the coded blocks and the intra
/// blocks. The macroblock's prediction is made before its residual is added.
fn decode_b_mb(ctx: &mut Ctx, mb_idx: usize, fwd: &Picture, bwd: &Picture) -> Result<()> {
    let (mb_x, mb_y) = (ctx.mb_x, ctx.mb_y);
    let pos = ctx.m.mb_pos(mb_x as isize, mb_y as isize);
    let idx = ctx.m.block_index(mb_x, mb_y);
    let mut mquant = ctx.v.pq as i32;
    let mut ttmb = ctx.v.ttfrm as i32;
    let direct = if ctx.v.dmb_is_raw { ctx.br.bit() } else { ctx.v.direct_plane[mb_idx] != 0 };
    let skipped = if ctx.v.skip_is_raw { ctx.br.bit() } else { ctx.v.skip_plane[mb_idx] != 0 };
    for &b in &idx {
        ctx.m.mb_type[b] = 0;
        ctx.m.dc_val[b] = 0;
    }
    ctx.m.qscale[pos] = 0;

    // the differentials of the forward and the backward vector, the vector types, and whether the
    // macroblock is intra or has coefficients (both set by the differential's code)
    let mut dmv = [[0i32; 2]; 2];
    let mut bmvtype = inter::BMV_BACKWARD;
    let mut mb_intra = false;
    let mut has = false;
    if !direct {
        if !skipped {
            let (dx, dy, h, intra) = get_mvdata(ctx)?;
            has = h;
            mb_intra = intra;
            dmv = [[dx, dy], [dx, dy]];
        }
        if skipped || !mb_intra {
            bmvtype = match decode012(ctx.br) {
                0 => {
                    if ctx.v.bfraction >= 128 {
                        inter::BMV_BACKWARD
                    } else {
                        inter::BMV_FORWARD
                    }
                }
                1 => {
                    if ctx.v.bfraction >= 128 {
                        inter::BMV_FORWARD
                    } else {
                        inter::BMV_BACKWARD
                    }
                }
                _ => {
                    dmv[0] = [0, 0];
                    inter::BMV_INTERPOLATED
                }
            };
        }
    }
    for &b in &idx {
        ctx.m.mb_type[b] = mb_intra as u8;
    }

    if skipped {
        if direct {
            bmvtype = inter::BMV_INTERPOLATED;
        }
        let mv = inter::pred_b_mv(ctx, bwd, dmv, direct, bmvtype, mb_intra, &idx);
        b_mc(ctx, fwd, bwd, mv, direct, bmvtype);
        return Ok(());
    }

    let mut cbp = 0u32;
    if direct {
        cbp = sym(ctx.br, &vlcs().cbpcy[ctx.v.cbptab])? as u32;
        get_mquant(ctx, &mut mquant);
        ctx.m.qscale[pos] = mquant;
        if !ctx.v.ttmbf {
            ttmb = sym(ctx.br, &vlcs().ttmb[ctx.v.tt_index])? as i32;
        }
        let mv = inter::pred_b_mv(ctx, bwd, [[0, 0], [0, 0]], true, bmvtype, false, &idx);
        b_mc(ctx, fwd, bwd, mv, true, bmvtype);
    } else {
        if !has && !mb_intra {
            // no coded blocks: the macroblock is predicted and nothing else is read
            let mv = inter::pred_b_mv(ctx, bwd, dmv, false, bmvtype, false, &idx);
            b_mc(ctx, fwd, bwd, mv, false, bmvtype);
            return Ok(());
        }
        if mb_intra && !has {
            get_mquant(ctx, &mut mquant);
            ctx.m.qscale[pos] = mquant;
            ctx.v.ac_pred = ctx.br.bit();
            inter::pred_b_mv(ctx, bwd, dmv, false, bmvtype, true, &idx);
        } else {
            if bmvtype == inter::BMV_INTERPOLATED {
                // the backward differential follows the coded block flag of the forward one
                let (dx, dy, h, intra) = get_mvdata(ctx)?;
                dmv[0] = [dx, dy];
                has = h;
                mb_intra = intra;
                if !has {
                    let mv = inter::pred_b_mv(ctx, bwd, dmv, false, bmvtype, mb_intra, &idx);
                    if !mb_intra {
                        b_mc(ctx, fwd, bwd, mv, false, bmvtype);
                    }
                    return Ok(());
                }
            }
            let mv = inter::pred_b_mv(ctx, bwd, dmv, false, bmvtype, mb_intra, &idx);
            if !mb_intra {
                b_mc(ctx, fwd, bwd, mv, false, bmvtype);
            } else {
                ctx.v.ac_pred = ctx.br.bit();
            }
            cbp = sym(ctx.br, &vlcs().cbpcy[ctx.v.cbptab])? as u32;
            get_mquant(ctx, &mut mquant);
            ctx.m.qscale[pos] = mquant;
            if !ctx.v.ttmbf && !mb_intra && has {
                ttmb = sym(ctx.br, &vlcs().ttmb[ctx.v.tt_index])? as i32;
            }
        }
    }

    let coded: [bool; 6] = std::array::from_fn(|i| (cbp >> (5 - i)) & 1 != 0);
    let flags = [mb_intra; 6];
    let (c, t, im) = p_residual(ctx, mb_idx, &idx, &flags, &coded, mquant, ttmb)?;
    ctx.m.cbp[pos] = c;
    ctx.m.ttblk[pos] = t;
    ctx.m.is_intra[pos] = im;
    Ok(())
}

/// The B picture of the progressive profiles (`vc1_decode_b_blocks`): each macroblock is decoded
/// from the two anchors. B pictures are not references, so nothing of them is kept but the picture.
pub(super) fn decode_b_blocks(ctx: &mut Ctx, rows: Range<usize>) -> Result<()> {
    let fwd = ctx.last.clone().ok_or_else(inter::missing_reference)?;
    let bwd = ctx.next.clone().ok_or_else(inter::missing_reference)?;
    p_codingsets(ctx.v)?;
    let start = rows.start;
    for mb_y in rows {
        ctx.mb_y = mb_y;
        ctx.first_slice_line = mb_y == start;
        for mb_x in 0..ctx.m.mb_w {
            ctx.mb_x = mb_x;
            let mb_idx = mb_y * ctx.m.mb_w + mb_x;
            decode_b_mb(ctx, mb_idx, &fwd, &bwd)?;
            if ctx.br.overrun() {
                return Err(Error::invalid_input("VC-1: the B picture runs past its data"));
            }
        }
    }
    Ok(())
}

/// Puts every intra block of the picture into its place (`vc1_put_blocks_clamped`, whole picture):
/// the blocks flagged intra in the macroblock's mask, the others keep their prediction. When
/// `fieldtx` is given (interlaced frame pictures), macroblocks with `fieldtx[mb] != 0` place their
/// luma blocks in field order (stride `2 * ys`).
pub(super) fn put_intra_blocks(cur: &mut Picture, m: &mut Mbs, put_signed: bool, fieldtx: Option<&[u8]>) {
    let ys = m.mb_w * 16;
    let cs = m.mb_w * 8;
    for mb_y in 0..m.mb_h {
        for mb_x in 0..m.mb_w {
            let mb_idx = mb_y * m.mb_w + mb_x;
            let blocks = &m.blocks[mb_idx];
            let mask = m.is_intra[m.mb_pos(mb_x as isize, mb_y as isize)];
            let ftx = fieldtx.is_some_and(|f| f[mb_idx] != 0);
            for k in 0..6 {
                if (mask >> k) & 1 == 0 {
                    continue;
                }
                let (plane, stride, px, py) = if k < 4 {
                    if ftx {
                        (&mut cur.y, ys * 2, mb_x * 16 + (k & 1) * 8, mb_y * 16 + ((k & 2) >> 1))
                    } else {
                        (&mut cur.y, ys, mb_x * 16 + (k & 1) * 8, mb_y * 16 + (k & 2) * 4)
                    }
                } else if k == 4 {
                    (&mut cur.u, cs, mb_x * 8, mb_y * 8)
                } else {
                    (&mut cur.v, cs, mb_x * 8, mb_y * 8)
                };
                let block = &blocks[BLOCK_MAP[k]];
                let pos = if k < 4 && ftx { py * ys + px } else { py * stride + px };
                if put_signed {
                    put_signed_pixels_clamped(block, plane, pos, stride);
                } else {
                    put_pixels_clamped(block, plane, pos, stride);
                }
            }
        }
    }
}
