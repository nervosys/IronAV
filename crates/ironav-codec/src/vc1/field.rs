//! The interlaced field pictures of the Advanced profile (FCM FIELD): the field picture headers,
//! the I and P field macroblock layers, the motion vector prediction and compensation of P fields,
//! and the frame that two fields make. Translated from FFmpeg's `vc1.c` (the field branches of
//! `ff_vc1_parse_frame_header_adv`), `vc1_block.c` (`vc1_decode_p_mb_intfi`,
//! `get_mvdata_interlaced`), `vc1_pred.c` (`ff_vc1_pred_mv`, `scaleforsame`, `scaleforopp`) and
//! `vc1_mc.c` (`ff_vc1_mc_1mv`, `ff_vc1_mc_4mv_luma`, `ff_vc1_mc_4mv_chroma`, `get_luma_mv`).
//!
//! A field is decoded as a picture of its own: its planes hold the field's rows, and its macroblock
//! arrays are those of a picture of half the frame's macroblock rows. The two fields make the frame
//! by interleaving their rows (the top field at even rows, the bottom at odd rows). A field that
//! refers to the other field of its own frame, or to a field of the last anchor frame, reads it as
//! a picture of the field's rows, which is what FFmpeg's field-stride addressing reads.
//!
//! Not supported here: field B and BI pictures and interlaced frames (refused by the caller).

use std::sync::{Arc, OnceLock};

use super::block::{self, get_mquant, p_residual, sym};
use super::dsp::*;
use super::header::*;
use super::inter::{self, chroma_mv_4mv, median3, median4};
use super::loopfilter;
use super::tables::*;
use super::{Ctx, Lut, Mbs, Picture, Pict, Vc1};
use crate::mpeg4::bits::{Bits, Vlc};
use ironav_core::{Error, ErrorCode, Result};

/// The FCM values of an interlaced sequence: a frame (`ILACE_FRAME`) or a pair of fields (`ILACE_FIELD`).
pub(super) const FCM_FRAME: u8 = 1;
pub(super) const FCM_FIELD: u8 = 2;

/// The pictures a field predicts from: the two fields of the last anchor frame, by parity, and
/// the first field of the frame being decoded (for the second field).
pub(super) struct FieldRefs {
    pub last: [Option<Arc<Picture>>; 2],
    pub first: Option<Arc<Picture>>,
}

fn bad(msg: &str) -> Error {
    Error::invalid_input(format!("VC-1: {msg}"))
}

fn unsupported(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, format!("VC-1: {msg}"))
}

fn missing_reference() -> Error {
    bad("a field refers to a picture that is not decoded")
}

/// The field pictures of the field-coded macroblock layer: the VLCs of the field tables.
struct FieldVlcs {
    /// the motion vector data with one reference field (by `imvtab`) and with two (by `imvtab`)
    mv1: Vec<Vlc>,
    mv2: Vec<Vlc>,
    /// the macroblock modes with the mixed-MV macroblocks (by `mbmodetab`) and without them
    mmv: Vec<Vlc>,
    one_mv: Vec<Vlc>,
    /// the coded block pattern (by `icbptab`; symbol + 1 is the pattern) and the 4-MV pattern
    icbp: Vec<Vlc>,
    fourmv: Vec<Vlc>,
}

fn fvlcs() -> &'static FieldVlcs {
    static V: OnceLock<FieldVlcs> = OnceLock::new();
    V.get_or_init(|| {
        let mv1 = (0..4).map(|t| Vlc::new((0..72).map(|s| (VC1_1REF_MVDATA_CODES[t][s], VC1_1REF_MVDATA_BITS[t][s] as u32)))).collect();
        let mv2 = (0..8).map(|t| Vlc::new((0..126).map(|s| (VC1_2REF_MVDATA_CODES[t][s], VC1_2REF_MVDATA_BITS[t][s] as u32)))).collect();
        let mmv = (0..8).map(|t| Vlc::new((0..8).map(|s| (VC1_IF_MMV_MBMODE_CODES[t][s] as u32, VC1_IF_MMV_MBMODE_BITS[t][s] as u32)))).collect();
        let one_mv = (0..8).map(|t| Vlc::new((0..6).map(|s| (VC1_IF_1MV_MBMODE_CODES[t][s] as u32, VC1_IF_1MV_MBMODE_BITS[t][s] as u32)))).collect();
        let icbp = (0..8).map(|t| Vlc::new((0..63).map(|s| (VC1_ICBPCY_P_CODES[t][s] as u32, VC1_ICBPCY_P_BITS[t][s] as u32)))).collect();
        let fourmv = (0..4).map(|t| Vlc::new((0..16).map(|s| (VC1_4MV_BLOCK_PATTERN_CODES[t][s] as u32, VC1_4MV_BLOCK_PATTERN_BITS[t][s] as u32)))).collect();
        FieldVlcs { mv1, mv2, mmv, one_mv, icbp, fourmv }
    })
}

/// The mixed-MV macroblocks of a P field: a picture with some four-vector macroblocks.
fn mixed_mv(v: &Vc1) -> bool {
    v.mv_mode == MV_PMODE_MIXED_MV || (v.mv_mode == MV_PMODE_INTENSITY_COMP && v.mv_mode2 == MV_PMODE_MIXED_MV)
}

/// Builds the intensity compensation table of one parity (`INIT_LUT`) into `luty` and `lutuv`.
fn init_lut_pair(lumscale: u32, lumshift: u32, slot: &mut Lut, parity: usize, slot_index: usize, chain: bool) {
    // the slot's tables of this parity: `slot_index` is the reference slot, `parity` the field's table
    let (luty, lutuv) = (&mut slot.luty[slot_index][parity], &mut slot.lutuv[slot_index][parity]);
    init_lut(lumscale, lumshift, luty, lutuv, chain);
}

/// The header of a field picture (`ff_vc1_parse_frame_header_adv`, the FIELD branches). The first
/// field's header comes in the frame's packet with `second` false; the second field's header, which
/// has no picture-level flags of its own, comes with `second` true. Field B pictures are refused.
pub(super) fn parse_field_header(v: &mut Vc1, br: &mut Bits, second: bool) -> Result<()> {
    v.field_mode = true;
    v.fcm = FCM_FIELD;
    v.p_frame_skipped = false;
    v.second_field = second;
    v.bi_type = false;
    if !second {
        v.fptype = br.read(3) as u8;
        if v.fptype & 4 != 0 {
            return Err(unsupported("interlaced B field pictures are not supported by this decoder"));
        }
        v.pict = if v.fptype & 2 != 0 { Pict::P } else { Pict::I };
        if v.tfcntrflag {
            br.skip(8);
        }
        if v.broadcast {
            v.tff = br.bit();
            br.skip(1); // RFF
        } else {
            v.tff = true;
        }
        if v.panscanflag {
            return Err(unsupported("pan-scan information is not supported by this decoder"));
        }
        v.rnd = br.read(1) as i32;
        br.skip(1); // UVSAMP
        if !v.refdist_flag {
            v.refdist = 0;
        } else if v.pict != Pict::B {
            let mut rd = br.read(2);
            if rd == 3 {
                rd += get_unary(br, false, 14);
            }
            if rd > 16 {
                return Err(bad("REFDIST out of range"));
            }
            v.refdist = rd;
        }
    } else {
        if v.fptype & 4 != 0 {
            return Err(unsupported("interlaced B field pictures are not supported by this decoder"));
        }
        v.pict = if v.fptype & 1 != 0 { Pict::P } else { Pict::I };
    }
    // the field type: 0 for the top field, 1 for the bottom one (cur_field_type = !(tff ^ second_field))
    v.cur_field_type = (!(v.tff ^ second)) as u8;
    let pqindex = br.read(5) as usize;
    if pqindex == 0 {
        return Err(bad("PQINDEX 0"));
    }
    let mode = v.quantizer_mode;
    v.pq = VC1_PQUANT_TABLE[if mode == QUANT_FRAME_IMPLICIT { 0 } else { 1 }][pqindex];
    v.pqindex = pqindex as u8;
    v.halfpq = if pqindex < 9 { br.bit() } else { false };
    v.pquantizer = match mode {
        QUANT_FRAME_IMPLICIT => pqindex < 9,
        QUANT_NON_UNIFORM => false,
        QUANT_FRAME_EXPLICIT => br.bit(),
        _ => true,
    };
    v.dquantfrm = false;
    if v.postprocflag {
        br.skip(2);
    }
    if !second {
        rotate_luts(v);
    }
    let (mbw, mbh) = (v.mb_width, v.mb_height / 2);
    match v.pict {
        Pict::I => {
            let mut raw = false;
            bitplane_decoding(br, &mut v.acpred_plane, mbw, mbh, &mut raw)?;
            v.acpred_is_raw = raw;
            v.condover = CONDOVER_NONE;
            if v.overlap && v.pq <= 8 {
                v.condover = decode012(br) as u8;
                if v.condover == CONDOVER_SELECT {
                    let mut raw = false;
                    bitplane_decoding(br, &mut v.over_flags_plane, mbw, mbh, &mut raw)?;
                    v.overflg_is_raw = raw;
                }
            }
        }
        Pict::P => {
            v.numref = br.bit() as u8;
            if v.numref == 0 {
                v.reffield = br.bit() as u8;
                v.ref_field_type[0] = v.reffield ^ (1 - v.cur_field_type);
            }
            v.mvrange = if v.extended_mv { get_unary(br, false, 3) as u8 } else { 0 };
            v.dmvrange = if v.interlace && v.extended_dmv { get_unary(br, false, 3) as u8 } else { 0 };
            v.k_x = v.mvrange as u32 + 9 + (v.mvrange as u32 >> 1);
            v.k_y = v.mvrange as u32 + 8;
            v.range_x = 1 << (v.k_x - 1);
            v.range_y = 1 << (v.k_y - 1);
            v.tt_index = (v.pq > 4) as usize + (v.pq > 12) as usize;
            let lowquant = if v.pq > 12 { 0 } else { 1 };
            v.mv_mode = VC1_MV_PMODE_TABLE[lowquant][get_unary(br, true, 4) as usize];
            if v.mv_mode == MV_PMODE_INTENSITY_COMP {
                v.mv_mode2 = VC1_MV_PMODE_TABLE2[lowquant][get_unary(br, true, 3) as usize];
                v.intcompfield = decode210(br) as u8 ^ 3;
                v.lumscale2 = 32;
                v.lumscale = 32;
                v.lumshift2 = 0;
                v.lumshift = 0;
                if v.intcompfield & 1 != 0 {
                    v.lumscale = br.read(6) as u8;
                    v.lumshift = br.read(6) as u8;
                }
                if v.intcompfield & 2 != 0 {
                    v.lumscale2 = br.read(6) as u8;
                    v.lumshift2 = br.read(6) as u8;
                }
                let (ls, lh, ls2, lh2) = (v.lumscale as u32, v.lumshift as u32, v.lumscale2 as u32, v.lumshift2 as u32);
                let cur = v.cur_field_type as usize;
                if second {
                    // the current picture's table is the next slot, the last frame's the last slot
                    if cur == 1 {
                        init_lut_pair(ls, lh, &mut v.lut, cur ^ 1, 1, false);
                        init_lut_pair(ls2, lh2, &mut v.lut, cur, 0, true);
                    } else {
                        init_lut_pair(ls2, lh2, &mut v.lut, cur ^ 1, 1, false);
                        init_lut_pair(ls, lh, &mut v.lut, cur, 0, true);
                    }
                    v.lut.use_ic[1] = true;
                } else {
                    init_lut_pair(ls, lh, &mut v.lut, 0, 0, true);
                    init_lut_pair(ls2, lh2, &mut v.lut, 1, 0, true);
                }
                v.lut.use_ic[0] = true;
            }
            if v.mv_mode == MV_PMODE_INTENSITY_COMP {
                v.quarter_sample = v.mv_mode2 != MV_PMODE_1MV_HPEL && v.mv_mode2 != MV_PMODE_1MV_HPEL_BILIN;
                v.mspel = v.mv_mode2 != MV_PMODE_1MV_HPEL_BILIN;
            } else {
                v.quarter_sample = v.mv_mode != MV_PMODE_1MV_HPEL && v.mv_mode != MV_PMODE_1MV_HPEL_BILIN;
                v.mspel = v.mv_mode != MV_PMODE_1MV_HPEL_BILIN;
            }
            v.mbmodetab = br.read(3) as usize;
            v.imvtab = br.read(2 + v.numref as u32) as usize;
            v.icbptab = br.read(3) as usize;
            if mixed_mv(v) {
                v.fourmvbptab = br.read(2) as usize;
            }
            if v.dquant != 0 {
                vop_dquant_decoding(v, br);
            }
            if v.vstransform {
                v.ttmbf = br.bit();
                v.ttfrm = if v.ttmbf { VC1_TTFRM_TO_TT[br.read(2) as usize] } else { 0 };
            } else {
                v.ttmbf = true;
                v.ttfrm = 0;
            }
        }
        Pict::B | Pict::BI => return Err(unsupported("interlaced B field pictures are not supported by this decoder")),
    }
    v.c_ac_table_index = decode012(br);
    if v.pict == Pict::I {
        v.y_ac_table_index = decode012(br);
    } else if !v.quarter_sample {
        v.range_x <<= 1;
        v.range_y <<= 1;
    }
    v.dc_table_index = br.bit() as usize;
    if v.pict == Pict::I && v.dquant != 0 {
        vop_dquant_decoding(v, br);
    }
    v.bi_type = false;
    Ok(())
}

/// The field of parity `parity` of a frame of `mb_h` macroblock rows: its rows, of which row `r`
/// is row `2 * r + parity` of the frame.
pub(super) fn field_of(frame: &Picture, mb_w: usize, mb_h: usize, parity: usize) -> Picture {
    let (ys, cs) = (mb_w * 16, mb_w * 8);
    let (fh, fch) = (mb_h / 2 * 16, mb_h / 2 * 8);
    let take = |src: &[u8], stride: usize, rows: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(stride * rows);
        for r in 0..rows {
            let row = (2 * r + parity) * stride;
            out.extend_from_slice(&src[row..row + stride]);
        }
        out
    };
    Picture { y: take(&frame.y, ys, fh), u: take(&frame.u, cs, fch), v: take(&frame.v, cs, fch), mv: [Vec::new(), Vec::new()] }
}

/// The frame of two fields: `fields[p]` is the field of parity `p`, interleaved into the rows of
/// the frame. The frame's motion vector arrays are sized for a frame of `mb_h` macroblock rows.
pub(super) fn interleave(fields: [&Picture; 2], mb_w: usize, mb_h: usize) -> Picture {
    let (ys, cs) = (mb_w * 16, mb_w * 8);
    let (fh, fch) = (mb_h / 2 * 16, mb_h / 2 * 8);
    let weave = |a: &[u8], b: &[u8], stride: usize, rows: usize| -> Vec<u8> {
        let mut out = vec![0u8; stride * rows * 2];
        for r in 0..rows {
            out[2 * r * stride..(2 * r + 1) * stride].copy_from_slice(&a[r * stride..(r + 1) * stride]);
            out[(2 * r + 1) * stride..(2 * r + 2) * stride].copy_from_slice(&b[r * stride..(r + 1) * stride]);
        }
        out
    };
    let mv_len = Mbs::new(mb_w, mb_h).blk_len();
    Picture {
        y: weave(&fields[0].y, &fields[1].y, ys, fh),
        u: weave(&fields[0].u, &fields[1].u, cs, fch),
        v: weave(&fields[0].v, &fields[1].v, cs, fch),
        mv: [vec![[0; 2]; mv_len], vec![[0; 2]; mv_len]],
    }
}

/// The reference of a block whose reference field has parity `ref_type`: the current frame's first
/// field (slot 1, the second field's reference when the parities differ), or the last anchor's
/// field of that parity (slot 0). Returns the picture and the intensity compensation slot.
/// A missing last-anchor field (a frame with no anchor before it) falls back to the current frame's
/// first field; FFmpeg skips the prediction of such a block instead, which no test sample exercises.
fn field_source(v: &Vc1, fref: &FieldRefs, ref_type: u8) -> Result<(Arc<Picture>, usize)> {
    let from_first = v.cur_field_type != ref_type && v.second_field;
    let got = if from_first {
        fref.first.clone().map(|p| (p, 1))
    } else {
        fref.last[ref_type as usize].clone().map(|p| (p, 0))
    };
    got.or_else(|| fref.first.clone().map(|p| (p, 1))).ok_or_else(missing_reference)
}

/// The intensity compensation table of the luma and the chroma of a reference slot and parity, when
/// the slot is compensated. Both rows of a field block use the table of the reference's parity.
fn field_luts(v: &Vc1, slot: usize, ref_type: u8) -> (Option<[u8; 256]>, Option<[u8; 256]>) {
    if v.lut.use_ic[slot] {
        (Some(v.lut.luty[slot][ref_type as usize]), Some(v.lut.lutuv[slot][ref_type as usize]))
    } else {
        (None, None)
    }
}

/// Reads one motion vector data element of a field block (`get_mvdata_interlaced`): the differential
/// and, with two reference fields, the predictor selection bit.
fn get_mvdata_interlaced(v: &Vc1, br: &mut Bits) -> Result<(i32, i32, bool)> {
    const OFFSET_TABLE: [[i32; 9]; 2] = [[0, 1, 2, 4, 8, 16, 32, 64, 128], [0, 1, 3, 7, 15, 31, 63, 127, 255]];
    let numref = v.numref as usize;
    let (vlc, esc) = if numref != 0 { (&fvlcs().mv2[v.imvtab], 125) } else { (&fvlcs().mv1[v.imvtab], 71) };
    let extend_x = (v.dmvrange & 1) as usize;
    let extend_y = ((v.dmvrange >> 1) & 1) as usize;
    let index = sym(br, vlc)?;
    let dmv_x: i32;
    let mut dmv_y: i32;
    let mut pred = false;
    if index == esc {
        dmv_x = br.read(v.k_x) as i32;
        dmv_y = br.read(v.k_y) as i32;
        if numref != 0 {
            pred = dmv_y & 1 != 0;
            dmv_y = (dmv_y + (dmv_y & 1)) >> 1;
        }
    } else {
        let index1 = (index + 1) % 9;
        if index1 != 0 {
            let val = br.read((index1 + extend_x) as u32) as i32;
            let sign = -(val & 1);
            dmv_x = (sign ^ ((val >> 1) + OFFSET_TABLE[extend_x][index1])) - sign;
        } else {
            dmv_x = 0;
        }
        let index1 = (index + 1) / 9;
        if index1 > numref {
            let val = br.read(((index1 >> numref) + extend_y) as u32) as i32;
            let sign = -(val & 1);
            dmv_y = (sign ^ ((val >> 1) + OFFSET_TABLE[extend_y][index1 >> numref])) - sign;
        } else {
            dmv_y = 0;
        }
        if numref != 0 {
            pred = index1 & 1 != 0;
        }
    }
    Ok((dmv_x, dmv_y, pred))
}

/// The scaled predictor component of a same-parity reference (`scaleforsame_x` and `scaleforsame_y`
/// with the P picture's REFDIST), for the horizontal (`dim` 0) or the vertical (`dim` 1) component.
fn scale_same(v: &Vc1, n: i32, dim: usize, dir: usize) -> i32 {
    let hpel = 1 - v.quarter_sample as i32;
    let n = n >> hpel;
    let table_index = dir ^ v.second_field as usize;
    let refdist = (v.refdist as usize).min(3);
    let t = &VC1_FIELD_MVPRED_SCALES[table_index];
    let scalesame1 = t[1][refdist] as i32;
    let scalesame2 = t[2][refdist] as i32;
    let (zone1, offset, limit) = if dim == 0 { (t[3][refdist] as i32, t[5][refdist] as i32, 255) } else { (t[4][refdist] as i32, t[6][refdist] as i32, 63) };
    let scaled = if n.abs() > limit {
        n
    } else if n.abs() < zone1 {
        (n * scalesame1) >> 8
    } else if n < 0 {
        ((n * scalesame2) >> 8) - offset
    } else {
        ((n * scalesame2) >> 8) + offset
    };
    let out = if dim == 0 {
        scaled.clamp(-v.range_x, v.range_x - 1)
    } else if v.cur_field_type != 0 && v.ref_field_type[dir] == 0 {
        scaled.clamp(-v.range_y / 2 + 1, v.range_y / 2)
    } else {
        scaled.clamp(-v.range_y / 2, v.range_y / 2 - 1)
    };
    out * (1 << hpel)
}

/// The scaled predictor component of an opposite-parity reference (`scaleforopp`).
fn scale_opp(v: &Vc1, n: i32, dir: usize) -> i32 {
    let hpel = 1 - v.quarter_sample as i32;
    let n = n >> hpel;
    let refdist = (v.refdist as usize).min(3);
    let scaleopp = VC1_FIELD_MVPRED_SCALES[dir ^ v.second_field as usize][0][refdist] as i32;
    ((n * scaleopp) >> 8) * (1 << hpel)
}

/// Predicts the motion vector of block `n` of a P field macroblock and adds its differential
/// (`ff_vc1_pred_mv` for field pictures). `mv1` is the one-vector macroblock. The reference parity
/// of the block is stored in `v.ref_field_type[0]`, and the opposite-parity flags of the blocks in
/// `m.mv_f[0]`. Returns the vector, which is stored in the picture's grid.
#[allow(clippy::too_many_arguments)]
fn pred_mv_field(v: &mut Vc1, m: &mut Mbs, cur: &mut Picture, br: &mut Bits, mb_x: usize, first_slice_line: bool, n: usize, dmv: [i32; 2], mv1: bool, idx: &[usize; 6], pred_flag: bool) -> [i16; 2] {
    let (mut dmv_x, mut dmv_y) = (dmv[0], dmv[1]);
    if !v.quarter_sample {
        dmv_x *= 2;
        dmv_y *= 2;
    }
    let wrap = m.b8 as isize;
    let xy = idx[n] as isize;
    let (mb_w, last_col) = (m.mb_w, mb_x + 1 == m.mb_w);
    let a_all = !first_slice_line || n == 2 || n == 3;
    let mut a_valid = a_all;
    let mut b_valid = a_all;
    let c_valid = mb_x > 0 || n == 1 || n == 3;
    let off: isize = if mv1 {
        let o = if mixed_mv(v) {
            if last_col {
                -2
            } else {
                2
            }
        } else if last_col {
            -1
        } else {
            2
        };
        b_valid = b_valid && mb_w > 1;
        o
    } else {
        let o = match n {
            0 => {
                if mb_x > 0 {
                    -1
                } else if v.res_rtm_flag {
                    1
                } else {
                    2 * mb_w as isize - wrap - 1
                }
            }
            1 => {
                if last_col {
                    -1
                } else {
                    1
                }
            }
            2 => 1,
            _ => -1,
        };
        if mb_w == 1 {
            b_valid = b_valid && c_valid;
        }
        o
    };
    let (ai, bi, ci) = ((xy - wrap) as usize, (xy - wrap + off) as usize, (xy - 1) as usize);
    a_valid = a_valid && m.mb_type[ai] == 0;
    b_valid = b_valid && m.mb_type[bi] == 0;
    let c_valid = c_valid && m.mb_type[ci] == 0;
    let (mut num_same, mut num_opp) = (0i32, 0i32);
    let mut pred = [[0i32; 2]; 3];
    let mut flag = [0i32; 3];
    let cells = [(a_valid, ai), (b_valid, bi), (c_valid, ci)];
    for (k, &(valid, at)) in cells.iter().enumerate() {
        if valid {
            let f = m.mv_f[0][at] as i32;
            flag[k] = f;
            num_opp += f;
            num_same += 1 - f;
            pred[k] = [cur.mv[0][at][0] as i32, cur.mv[0][at][1] as i32];
        }
    }
    let (a_f, b_f, c_f) = (flag[0], flag[1], flag[2]);
    let opposite = if v.numref == 0 {
        1 - v.reffield as i32
    } else if num_same <= num_opp {
        1 - pred_flag as i32
    } else {
        pred_flag as i32
    };
    let here = xy as usize;
    if opposite != 0 {
        m.mv_f[0][here] = 1;
        v.ref_field_type[0] = 1 - v.cur_field_type;
        for (k, valid, f) in [(0usize, a_valid, a_f), (1, b_valid, b_f), (2, c_valid, c_f)] {
            if valid && f == 0 {
                pred[k][0] = scale_opp(v, pred[k][0], 0);
                pred[k][1] = scale_opp(v, pred[k][1], 0);
            }
        }
    } else {
        m.mv_f[0][here] = 0;
        v.ref_field_type[0] = v.cur_field_type;
        for (k, valid, f) in [(0usize, a_valid, a_f), (1, b_valid, b_f), (2, c_valid, c_f)] {
            if valid && f != 0 {
                pred[k][0] = scale_same(v, pred[k][0], 0, 0);
                pred[k][1] = scale_same(v, pred[k][1], 1, 0);
            }
        }
    }
    let (mut px, mut py) = if a_valid {
        (pred[0][0], pred[0][1])
    } else if c_valid {
        (pred[2][0], pred[2][1])
    } else if b_valid {
        (pred[1][0], pred[1][1])
    } else {
        (0, 0)
    };
    if num_same + num_opp > 1 {
        px = median3(pred[0][0], pred[1][0], pred[2][0]);
        py = median3(pred[0][1], pred[1][1], pred[2][1]);
    }
    // the hybrid prediction: A or C by a bit of the stream when the predictors disagree
    if a_valid && c_valid {
        let sum = if m.mb_type[ai] != 0 { px.abs() + py.abs() } else { (px - pred[0][0]).abs() + (py - pred[0][1]).abs() };
        if sum > 32 {
            if br.bit() {
                px = pred[0][0];
                py = pred[0][1];
            } else {
                px = pred[2][0];
                py = pred[2][1];
            }
        } else {
            let sum = if m.mb_type[ci] != 0 { px.abs() + py.abs() } else { (px - pred[2][0]).abs() + (py - pred[2][1]).abs() };
            if sum > 32 {
                if br.bit() {
                    px = pred[0][0];
                    py = pred[0][1];
                } else {
                    px = pred[2][0];
                    py = pred[2][1];
                }
            }
        }
    }
    let (r_x, mut r_y) = (v.range_x, v.range_y);
    if v.numref != 0 {
        r_y >>= 1;
    }
    let y_bias = if v.cur_field_type != 0 && v.ref_field_type[0] == 0 { 1 } else { 0 };
    let mx = ((px + dmv_x + r_x) & ((r_x << 1) - 1)) - r_x;
    let my = ((py + dmv_y + r_y - y_bias) & ((r_y << 1) - 1)) - r_y + y_bias;
    let out = [mx as i16, my as i16];
    cur.mv[0][here] = out;
    if mv1 {
        let f = m.mv_f[0][here];
        for d in [1, wrap, wrap + 1] {
            let at = (xy + d) as usize;
            cur.mv[0][at] = out;
            m.mv_f[0][at] = f;
        }
    }
    out
}

/// The popcount of the four flags of a macroblock (FFmpeg's `popcount4`).
const POPCOUNT4: [u32; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/// The luma vector of a four-vector macroblock from its blocks' vectors and opposite-parity flags
/// (`get_luma_mv`): the median of the four, or of the three or the two blocks that have the same
/// parity as the predicted block. Returns the number of opposite-parity blocks and the vector.
fn get_luma_mv(mv: &[[i16; 2]], mvf: &[u8], idx: &[usize; 6]) -> (u32, [i32; 2]) {
    const INDEX2: [usize; 16] = [0, 0, 0, 0x23, 0, 0x13, 0x03, 0, 0, 0x12, 0x02, 0, 0x01, 0, 0, 0];
    let bits = (mvf[idx[0]] as usize) | (mvf[idx[1]] as usize) << 1 | (mvf[idx[2]] as usize) << 2 | (mvf[idx[3]] as usize) << 3;
    let opp = POPCOUNT4[bits];
    let p = |k: usize| [mv[idx[k]][0] as i32, mv[idx[k]][1] as i32];
    let t = match opp {
        0 | 4 => {
            let (a, b, c, d) = (p(0), p(1), p(2), p(3));
            [median4(a[0], b[0], c[0], d[0]), median4(a[1], b[1], c[1], d[1])]
        }
        1 => {
            let (a, b, c) = (p((bits < 2) as usize), p(1 + (bits < 4) as usize), p(2 + (bits < 8) as usize));
            [median3(a[0], b[0], c[0]), median3(a[1], b[1], c[1])]
        }
        3 => {
            let (a, b, c) = (p((bits > 0xd) as usize), p(1 + (bits > 0xb) as usize), p(2 + (bits > 0x7) as usize));
            [median3(a[0], b[0], c[0]), median3(a[1], b[1], c[1])]
        }
        _ => {
            let (i, j) = (INDEX2[bits] >> 4, INDEX2[bits] & 0xf);
            let (a, b) = (p(i), p(j));
            [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
        }
    };
    (opp, t)
}

/// The fetch of a `k` by `k` block of a field plane at (`x0`, `y0`) with its edges replicated
/// (the field's `emulated_edge_mc`), intensity compensated by `lut` when given.
#[allow(clippy::too_many_arguments)]
fn fetch_field(src: &[u8], stride: usize, w: usize, h: usize, x0: isize, y0: isize, k: usize, lut: Option<&[u8; 256]>) -> Vec<u8> {
    let mut buf = vec![0u8; k * k];
    for j in 0..k {
        let row = (y0 + j as isize).clamp(0, h as isize - 1) as usize * stride;
        for i in 0..k {
            let xx = (x0 + i as isize).clamp(0, w as isize - 1) as usize;
            let mut s = src[row + xx];
            if let Some(l) = lut {
                s = l[s as usize];
            }
            buf[j * k + i] = s;
        }
    }
    buf
}

/// The vector rounding of a luma component to a chroma one, and the FASTUVMC adjustment.
fn fast_uv(t: i32) -> i32 {
    t + if t < 0 { t & 1 } else { -(t & 1) }
}

/// The luma edge sizes of a field plane (`h_edge_pos`, `v_edge_pos >> 1`): the coded width and the
/// field's height.
fn field_edges(v: &Vc1, mb_w: usize, mb_h: usize) -> (usize, usize) {
    let _ = mb_w;
    (v.coded_width as usize, mb_h * 16)
}

/// The chroma edge sizes of a field plane.
fn field_chroma_edges(v: &Vc1, mb_w: usize, mb_h: usize) -> (usize, usize) {
    let _ = mb_w;
    (v.coded_width as usize >> 1, mb_h * 8)
}

/// The motion compensation of a one-vector field macroblock (`ff_vc1_mc_1mv`, field pictures).
/// `mv` is the stored vector, `bias` is the reference parity difference and `slot`/`ref_type` pick
/// the reference. Returns the macroblock's chroma vector, which the loop filter compares.
#[allow(clippy::too_many_arguments)]
fn mc_1mv_field(v: &Vc1, cur: &mut Picture, rf: &Picture, lut: (Option<[u8; 256]>, Option<[u8; 256]>), mb_w: usize, mb_h: usize, mb_x: usize, mb_y: usize, mv: [i16; 2]) -> [i16; 2] {
    let (mx, mut my) = (mv[0] as i32, mv[1] as i32);
    let mut uvmx = (mx + ((mx & 3) == 3) as i32) >> 1;
    let mut uvmy = (my + ((my & 3) == 3) as i32) >> 1;
    let luma_mv = [uvmx as i16, uvmy as i16];
    let (cur_t, ref_t) = (v.cur_field_type as i32, v.ref_field_type[0] as i32);
    if cur_t != ref_t {
        my = my - 2 + 4 * cur_t;
        uvmy = uvmy - 2 + 4 * cur_t;
    }
    if v.fastuvmc {
        uvmx = fast_uv(uvmx);
        uvmy = fast_uv(uvmy);
    }
    let ys = mb_w * 16;
    let cs = mb_w * 8;
    let mspel = v.mspel as usize;
    let (ew, eh) = field_edges(v, mb_w, mb_h);
    let (src_x, src_y) = inter::luma_origin(v, mb_w, mb_h, mb_x as i32 * 16, mb_y as i32 * 16, mx, my);
    let k = 17 + 2 * mspel;
    let buf = fetch_field(&rf.y, ys, ew, eh, src_x - mspel as isize, src_y - mspel as isize, k, lut.0.as_ref());
    let dpos = mb_y * 16 * ys + mb_x * 16;
    let origin = mspel * k + mspel;
    if mspel != 0 {
        mspel_mc(&mut cur.y, dpos, ys, &buf, origin, k, 16, (mx & 3) as u32, (my & 3) as u32, v.rnd, false);
    } else {
        let dxy = ((my & 2) | ((mx & 2) >> 1)) as u32;
        hpel_mc(&mut cur.y, dpos, ys, &buf, origin, k, 16, 16, dxy, v.rnd == 0, false);
    }
    let (cw, ch) = field_chroma_edges(v, mb_w, mb_h);
    let (uvsx, uvsy) = inter::chroma_origin(v, mb_w, mb_h, mb_x as i32 * 8, mb_y as i32 * 8, uvmx, uvmy);
    let bu = fetch_field(&rf.u, cs, cw, ch, uvsx, uvsy, 9, lut.1.as_ref());
    let bv = fetch_field(&rf.v, cs, cw, ch, uvsx, uvsy, 9, lut.1.as_ref());
    let cx = ((uvmx & 3) << 1) as u32;
    let cy = ((uvmy & 3) << 1) as u32;
    let cpos = mb_y * 8 * cs + mb_x * 8;
    chroma_mc(&mut cur.u, cpos, cs, &bu, 0, 9, 8, 8, cx, cy, v.rnd == 0, false);
    chroma_mc(&mut cur.v, cpos, cs, &bv, 0, 9, 8, 8, cx, cy, v.rnd == 0, false);
    luma_mv
}

/// The luma motion compensation of block `n` of a four-vector field macroblock (`ff_vc1_mc_4mv_luma`).
/// The vector is `mv` and the reference is `rf`. Block 3 also stores the macroblock's vector in the
/// second grid, with the opposite-parity flags of its blocks (FFmpeg's `get_luma_mv` call).
#[allow(clippy::too_many_arguments)]
fn mc_4mv_luma_field(v: &Vc1, cur: &mut Picture, m: &mut Mbs, rf: &Picture, lut: Option<[u8; 256]>, idx: &[usize; 6], mb_w: usize, mb_h: usize, mb_x: usize, mb_y: usize, n: usize, mv: [i16; 2]) {
    let (mx, mut my) = (mv[0] as i32, mv[1] as i32);
    if v.cur_field_type != v.ref_field_type[0] {
        my = my - 2 + 4 * v.cur_field_type as i32;
    }
    if n == 3 {
        let (opp, t) = get_luma_mv(&cur.mv[0], &m.mv_f[0], idx);
        cur.mv[1][idx[0]] = [t[0] as i16, t[1] as i16];
        for &b in idx.iter().take(4) {
            m.mv_f[1][b] = (opp > 2) as u8;
        }
    }
    let ys = mb_w * 16;
    let (ox, oy) = ((n & 1) * 8, (n >> 1) * 8);
    let (ew, eh) = field_edges(v, mb_w, mb_h);
    let (src_x, src_y) = inter::luma_origin(v, mb_w, mb_h, mb_x as i32 * 16 + ox as i32, mb_y as i32 * 16 + oy as i32, mx, my);
    let mspel = v.mspel as usize;
    let k = 9 + 2 * mspel;
    let buf = fetch_field(&rf.y, ys, ew, eh, src_x - mspel as isize, src_y - mspel as isize, k, lut.as_ref());
    let dpos = (mb_y * 16 + oy) * ys + mb_x * 16 + ox;
    let origin = mspel * k + mspel;
    if mspel != 0 {
        mspel_mc(&mut cur.y, dpos, ys, &buf, origin, k, 8, (mx & 3) as u32, (my & 3) as u32, v.rnd, false);
    } else {
        let dxy = ((my & 2) | ((mx & 2) >> 1)) as u32;
        hpel_mc(&mut cur.y, dpos, ys, &buf, origin, k, 8, 8, dxy, v.rnd == 0, false);
    }
}

/// The chroma motion compensation of a four-vector field macroblock (`ff_vc1_mc_4mv_chroma`): the
/// chroma vector is the median of the inter blocks' vectors, or with two reference fields the
/// macroblock's vector from `get_luma_mv`. The reference parity of the chroma is `chroma_ref`.
#[allow(clippy::too_many_arguments)]
fn mc_4mv_chroma_field(v: &Vc1, cur: &mut Picture, m: &mut Mbs, fref: &FieldRefs, idx: &[usize; 6], mb_w: usize, mb_h: usize, mb_x: usize, mb_y: usize, luma_mv: &mut [[i16; 2]]) -> Result<()> {
    let (t, chroma_ref): ([i32; 2], u8) = if v.numref == 0 {
        match chroma_mv_4mv(m, &cur.mv[0], idx) {
            Some(t) => (t, v.ref_field_type[0]),
            None => {
                cur.mv[1][idx[0]] = [0, 0];
                luma_mv[0] = [0, 0];
                return Ok(());
            }
        }
    } else {
        let (opp, t) = get_luma_mv(&cur.mv[0], &m.mv_f[0], idx);
        (t, v.cur_field_type ^ (opp > 2) as u8)
    };
    cur.mv[1][idx[0]] = [t[0] as i16, t[1] as i16];
    let mut uvmx = (t[0] + ((t[0] & 3) == 3) as i32) >> 1;
    let mut uvmy = (t[1] + ((t[1] & 3) == 3) as i32) >> 1;
    luma_mv[0] = [uvmx as i16, uvmy as i16];
    if v.fastuvmc {
        uvmx = fast_uv(uvmx);
        uvmy = fast_uv(uvmy);
    }
    if v.cur_field_type != chroma_ref {
        uvmy += 2 - 4 * chroma_ref as i32;
    }
    let (rf, slot) = field_source(v, fref, chroma_ref)?;
    let (_, lut_uv) = field_luts(v, slot, chroma_ref);
    let cs = mb_w * 8;
    let (cw, ch) = field_chroma_edges(v, mb_w, mb_h);
    let (uvsx, uvsy) = inter::chroma_origin(v, mb_w, mb_h, mb_x as i32 * 8, mb_y as i32 * 8, uvmx, uvmy);
    let bu = fetch_field(&rf.u, cs, cw, ch, uvsx, uvsy, 9, lut_uv.as_ref());
    let bv = fetch_field(&rf.v, cs, cw, ch, uvsx, uvsy, 9, lut_uv.as_ref());
    let cx = ((uvmx & 3) << 1) as u32;
    let cy = ((uvmy & 3) << 1) as u32;
    let cpos = mb_y * 8 * cs + mb_x * 8;
    chroma_mc(&mut cur.u, cpos, cs, &bu, 0, 9, 8, 8, cx, cy, v.rnd == 0, false);
    chroma_mc(&mut cur.v, cpos, cs, &bv, 0, 9, 8, 8, cx, cy, v.rnd == 0, false);
    // the chroma blocks' opposite-parity flags, which the loop filter compares
    let f = (v.cur_field_type != chroma_ref) as u8;
    m.mv_f[0][idx[4]] = f;
    m.mv_f[0][idx[5]] = f;
    Ok(())
}

/// The P field macroblock (`vc1_decode_p_mb_intfi`): the mode, the motion vectors and their
/// prediction and compensation, the coded blocks and the values the loop filter reads.
fn decode_p_mb_field(ctx: &mut Ctx, mb_idx: usize, fref: &FieldRefs) -> Result<()> {
    let (mb_x, mb_y) = (ctx.mb_x, ctx.mb_y);
    let pos = ctx.m.mb_pos(mb_x as isize, mb_y as isize);
    let idx = ctx.m.block_index(mb_x, mb_y);
    let (mb_w, mb_h) = (ctx.m.mb_w, ctx.m.mb_h);
    let mut mquant = ctx.v.pq as i32;
    let mut ttmb = ctx.v.ttfrm as i32;
    for &b in &idx {
        ctx.m.dc_val[b] = 0;
    }
    let vlc = if mixed_mv(ctx.v) { &fvlcs().mmv[ctx.v.mbmodetab] } else { &fvlcs().one_mv[ctx.v.mbmodetab] };
    let idx_mbmode = sym(ctx.br, vlc)?;
    let (cbp_out, tt_out, imask): (u32, u32, u8);
    if idx_mbmode <= 1 {
        // an intra macroblock: its blocks are all intra, with the coded blocks of the pattern
        for &b in &idx {
            ctx.m.mb_type[b] = 1;
            ctx.cur.mv[0][b] = [0, 0];
        }
        ctx.cur.mv[1][idx[0]] = [0, 0];
        get_mquant(ctx, &mut mquant);
        ctx.m.qscale[pos] = mquant;
        ctx.v.ac_pred = ctx.br.bit();
        let mb_has = idx_mbmode & 1 != 0;
        let cbp = if mb_has { 1 + sym(ctx.br, &fvlcs().icbp[ctx.v.icbptab])? as u32 } else { 0 };
        let coded: [bool; 6] = std::array::from_fn(|i| (cbp >> (5 - i)) & 1 != 0);
        let (c, t, im) = p_residual(ctx, mb_idx, &idx, &[true; 6], &coded, mquant, ttmb)?;
        cbp_out = c;
        tt_out = t;
        imask = im;
    } else {
        for &b in &idx {
            ctx.m.mb_type[b] = 0;
        }
        let luma_mv: [i16; 2];
        let mb_has: bool;
        if idx_mbmode <= 5 {
            let (dx, dy, pred) = if idx_mbmode & 1 != 0 { get_mvdata_interlaced(ctx.v, ctx.br)? } else { (0, 0, false) };
            let mv = pred_mv_field(ctx.v, ctx.m, ctx.cur, ctx.br, mb_x, ctx.first_slice_line, 0, [dx, dy], true, &idx, pred);
            let (rf, slot) = field_source(ctx.v, fref, ctx.v.ref_field_type[0])?;
            let lut = field_luts(ctx.v, slot, ctx.v.ref_field_type[0]);
            luma_mv = mc_1mv_field(ctx.v, ctx.cur, &rf, lut, mb_w, mb_h, mb_x, mb_y, mv);
            for &b in idx.iter().take(4) {
                ctx.cur.mv[1][b] = mv;
            }
            // the chroma blocks' opposite-parity flags (FFmpeg's mc_1mv stores them for dir 0)
            let f = (ctx.v.cur_field_type != ctx.v.ref_field_type[0]) as u8;
            ctx.m.mv_f[0][idx[4]] = f;
            ctx.m.mv_f[0][idx[5]] = f;
            mb_has = idx_mbmode & 2 == 0;
        } else {
            let fourmvbp = sym(ctx.br, &fvlcs().fourmv[ctx.v.fourmvbptab])?;
            for i in 0..4 {
                let (dx, dy, pred) = if fourmvbp & (8 >> i) != 0 { get_mvdata_interlaced(ctx.v, ctx.br)? } else { (0, 0, false) };
                let mv = pred_mv_field(ctx.v, ctx.m, ctx.cur, ctx.br, mb_x, ctx.first_slice_line, i, [dx, dy], false, &idx, pred);
                let (rf, slot) = field_source(ctx.v, fref, ctx.v.ref_field_type[0])?;
                let lut = field_luts(ctx.v, slot, ctx.v.ref_field_type[0]).0;
                mc_4mv_luma_field(ctx.v, ctx.cur, ctx.m, &rf, lut, &idx, mb_w, mb_h, mb_x, mb_y, i, mv);
            }
            let mut lm = [[0i16; 2]];
            mc_4mv_chroma_field(ctx.v, ctx.cur, ctx.m, fref, &idx, mb_w, mb_h, mb_x, mb_y, &mut lm)?;
            luma_mv = lm[0];
            mb_has = idx_mbmode & 1 != 0;
        }
        ctx.m.luma_mv[pos] = luma_mv;
        let cbp = if mb_has { 1 + sym(ctx.br, &fvlcs().icbp[ctx.v.icbptab])? as u32 } else { 0 };
        if cbp != 0 {
            get_mquant(ctx, &mut mquant);
        }
        ctx.m.qscale[pos] = mquant;
        if !ctx.v.ttmbf && cbp != 0 {
            ttmb = sym(ctx.br, block::ttmb_vlc(ctx.v.tt_index))? as i32;
        }
        let coded: [bool; 6] = std::array::from_fn(|i| (cbp >> (5 - i)) & 1 != 0);
        let (c, t, im) = p_residual(ctx, mb_idx, &idx, &[false; 6], &coded, mquant, ttmb)?;
        cbp_out = c;
        tt_out = t;
        imask = im;
    }
    ctx.m.cbp[pos] = cbp_out;
    ctx.m.ttblk[pos] = tt_out;
    ctx.m.is_intra[pos] = imask;
    Ok(())
}

/// The P field picture: each macroblock of the rows, with its overlap smoothing.
fn decode_p_field_blocks(ctx: &mut Ctx, rows: std::ops::Range<usize>, fref: &FieldRefs) -> Result<()> {
    block::p_codingsets(ctx.v)?;
    let start = rows.start;
    for mb_y in rows {
        ctx.mb_y = mb_y;
        ctx.first_slice_line = mb_y == start;
        for mb_x in 0..ctx.m.mb_w {
            ctx.mb_x = mb_x;
            let mb_idx = mb_y * ctx.m.mb_w + mb_x;
            decode_p_mb_field(ctx, mb_idx, fref)?;
            if ctx.v.overlap && ctx.v.pq >= 9 {
                loopfilter::p_overlap_filter(ctx.m, mb_x, mb_y);
            }
            if ctx.br.overrun() {
                return Err(bad("the field runs past its data"));
            }
        }
    }
    Ok(())
}

/// Decodes the macroblocks of a field picture into `cur` (whose macroblock arrays are `m`), then
/// puts its intra blocks and runs its in-loop filter. The field's references are `fref`.
pub(super) fn decode_field(v: &mut Vc1, br: &mut Bits, cur: &mut Picture, m: &mut Mbs, fref: &Arc<FieldRefs>) -> Result<()> {
    v.esc3_level_length = 0;
    let mb_h = m.mb_h;
    let mut ctx = Ctx {
        v,
        br,
        cur,
        last: None,
        next: None,
        m,
        mb_x: 0,
        mb_y: 0,
        first_slice_line: true,
    };
    match ctx.v.pict {
        Pict::I => block::decode_i_blocks_adv(&mut ctx, 0..mb_h)?,
        Pict::P => decode_p_field_blocks(&mut ctx, 0..mb_h, fref)?,
        _ => return Err(unsupported("interlaced B field pictures are not supported by this decoder")),
    }
    let (v, cur, m) = (ctx.v, ctx.cur, ctx.m);
    let put_signed = match v.pict {
        Pict::I => v.profile == PROFILE_ADVANCED || (v.overlap && v.pq >= 9),
        _ => true,
    };
    block::put_intra_blocks(cur, m, put_signed);
    if v.loop_filter {
        let mut slice_top = vec![false; mb_h];
        slice_top[0] = true;
        match v.pict {
            Pict::P => loopfilter::p_loop_filter(cur, m, v, &slice_top),
            _ => loopfilter::i_loop_filter(cur, m, v, &slice_top),
        }
    }
    Ok(())
}
