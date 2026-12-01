//! The VC-1 sequence header (the Simple and Main profile fields) and the frame header of a
//! progressive picture, from FFmpeg's `vc1.c` (`ff_vc1_decode_sequence_header`,
//! `ff_vc1_parse_frame_header`, `bitplane_decoding`, `vop_dquant_decoding`, `rotate_luts`).

use super::tables::*;
use super::{Pict, Vc1};
use crate::mpeg4::bits::Bits;
use ironav_core::{Error, ErrorCode, Result};

/// Profiles, as the 2-bit PROFILE field gives them.
pub(super) const PROFILE_SIMPLE: u8 = 0;
pub(super) const PROFILE_MAIN: u8 = 1;
pub(super) const PROFILE_COMPLEX: u8 = 2;
pub(super) const PROFILE_ADVANCED: u8 = 3;

/// QUANT_* modes (`quantizer_mode`).
pub(super) const QUANT_FRAME_IMPLICIT: u8 = 0;
pub(super) const QUANT_FRAME_EXPLICIT: u8 = 1;
pub(super) const QUANT_NON_UNIFORM: u8 = 2;

/// DQPROFILE values.
pub(super) const DQPROFILE_FOUR_EDGES: u8 = 0;
pub(super) const DQPROFILE_DOUBLE_EDGES: u8 = 1;
pub(super) const DQPROFILE_SINGLE_EDGE: u8 = 2;
pub(super) const DQPROFILE_ALL_MBS: u8 = 3;

/// MV_PMODE values (the motion vector modes of P pictures).
pub(super) const MV_PMODE_1MV_HPEL_BILIN: u8 = 0;
pub(super) const MV_PMODE_1MV: u8 = 1;
pub(super) const MV_PMODE_1MV_HPEL: u8 = 2;
pub(super) const MV_PMODE_MIXED_MV: u8 = 3;
pub(super) const MV_PMODE_INTENSITY_COMP: u8 = 4;

/// The bitplane image modes (`IMODE_*`).
const IMODE_RAW: u32 = 0;
const IMODE_NORM2: u32 = 1;
const IMODE_DIFF2: u32 = 2;
const IMODE_NORM6: u32 = 3;
const IMODE_DIFF6: u32 = 4;
const IMODE_ROWSKIP: u32 = 5;
const IMODE_COLSKIP: u32 = 6;

fn bad(msg: &str) -> Error {
    Error::invalid_input(format!("VC-1: {msg}"))
}

fn unsupported(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, format!("VC-1: {msg}"))
}

/// `get_unary(gb, stop, len)`: the number of bits read before one equal to `stop`, at most `len`.
pub(super) fn get_unary(br: &mut Bits, stop: bool, len: u32) -> u32 {
    let mut i = 0;
    while i < len && br.bit() != stop {
        i += 1;
    }
    i
}

/// `decode012`: 0 for a 0 bit, else 1 or 2 by the next bit.
pub(super) fn decode012(br: &mut Bits) -> usize {
    if !br.bit() {
        0
    } else {
        br.bit() as usize + 1
    }
}

/// `decode210`: 2 for a 0 then 0 bit, 1 for a 0 then 1 bit, 0 for a 1 bit.
pub(super) fn decode210(br: &mut Bits) -> usize {
    if br.bit() {
        0
    } else {
        2 - br.bit() as usize
    }
}

/// Decodes a sequence header (the STRUCT_C fields of the Simple and Main profiles, which is the
/// whole of a WMV3 extradata). Sets the profile and the sequence-level flags on `v`.
pub(super) fn decode_sequence_header(v: &mut Vc1, br: &mut Bits) -> Result<()> {
    v.profile = br.read(2) as u8;
    if v.profile == PROFILE_ADVANCED {
        return Err(unsupported("Advanced profile is not supported by this decoder (stage 1: Simple and Main)"));
    }
    if v.profile == PROFILE_COMPLEX {
        return Err(unsupported("the Complex profile is not supported by this decoder (stage 1: Simple and Main)"));
    }
    v.res_y411 = br.bit();
    v.res_sprite = br.bit();
    if v.res_y411 {
        return Err(unsupported("old interlaced mode is not supported"));
    }
    v.frmrtq_postproc = br.read(3) as u8;
    v.bitrtq_postproc = br.read(5) as u8;
    v.loop_filter = br.bit();
    v.res_x8 = br.bit();
    v.multires = br.bit();
    v.res_fasttx = br.bit();
    v.fastuvmc = br.bit();
    if v.profile == PROFILE_SIMPLE && !v.fastuvmc {
        return Err(bad("FASTUVMC unavailable in Simple Profile"));
    }
    v.extended_mv = br.bit();
    if v.profile == PROFILE_SIMPLE && v.extended_mv {
        return Err(bad("extended MVs unavailable in Simple Profile"));
    }
    v.dquant = br.read(2) as u8;
    v.vstransform = br.bit();
    v.res_transtab = br.bit();
    if v.res_transtab {
        return Err(bad("1 for reserved RES_TRANSTAB is forbidden"));
    }
    v.overlap = br.bit();
    v.resync_marker = br.bit();
    v.rangered = br.bit();
    v.max_b_frames = br.read(3) as u8;
    v.quantizer_mode = br.read(2) as u8;
    v.finterpflag = br.bit();
    if v.res_sprite {
        // the sprite fields of a WMV3 image stream: the size, a frame rate and the sprite flags
        let _w = br.read(11);
        let _h = br.read(11);
        br.skip(5);
        v.res_x8 = br.bit();
        if br.bit() {
            return Err(unsupported("unsupported sprite feature"));
        }
        br.skip(3);
        v.res_rtm_flag = false;
    } else {
        v.res_rtm_flag = br.bit();
    }
    if !v.res_fasttx {
        br.skip(16);
    }
    Ok(())
}

/// The bitplane of `mb_w` by `mb_h` macroblock flags, decoded from the frame header (or read raw
/// per macroblock when the mode is raw: then `raw` is set and the plane is left as it is).
/// Returns the plane's invert flag and image mode, as FFmpeg's `(imode << 1) + invert`.
pub(super) fn bitplane_decoding(br: &mut Bits, plane: &mut [u8], mb_w: usize, mb_h: usize, raw: &mut bool) -> Result<u32> {
    let width = mb_w;
    let height = mb_h;
    let stride = mb_w;
    let invert = br.bit() as u8;
    let n2 = norm2_vlc();
    let n6 = norm6_vlc();
    let imode = vlc_read(br, &imode_vlc())?;
    *raw = false;
    let mut mode = imode as u32;
    match mode {
        IMODE_RAW => {
            // the data is read in the macroblock layer
            *raw = true;
            return Ok(invert as u32);
        }
        IMODE_DIFF2 | IMODE_NORM2 => {
            // decode the bitplane as one long line of pairs, first element alone if the count is odd
            let total = height * width;
            let mut idx = 0usize;
            if total & 1 == 1 {
                plane[0] = br.bit() as u8;
                idx = 1;
            }
            while idx < total {
                let code = vlc_read(br, &n2)? as u8;
                plane[idx] = code & 1;
                idx += 1;
                if idx < total {
                    plane[idx] = code >> 1;
                    idx += 1;
                }
            }
        }
        IMODE_DIFF6 | IMODE_NORM6 => {
            if height.is_multiple_of(3) && !width.is_multiple_of(3) {
                // use 2x3 decoding
                let mut y = 0;
                while y < height {
                    let mut x = width & 1;
                    while x < width {
                        let code = vlc_read(br, &n6)? as u8;
                        let p = |dx: usize, dy: usize| (y + dy) * stride + x + dx;
                        plane[p(0, 0)] = code & 1;
                        plane[p(1, 0)] = (code >> 1) & 1;
                        plane[p(0, 1)] = (code >> 2) & 1;
                        plane[p(1, 1)] = (code >> 3) & 1;
                        plane[p(0, 2)] = (code >> 4) & 1;
                        plane[p(1, 2)] = (code >> 5) & 1;
                        x += 2;
                    }
                    y += 3;
                }
                if width & 1 == 1 {
                    decode_colskip(br, plane, 0, 1, height, stride);
                }
            } else {
                // 3x2 decoding
                let mut y = height & 1;
                while y < height {
                    let mut x = width % 3;
                    while x < width {
                        let code = vlc_read(br, &n6)? as u8;
                        let at = |dx: usize, dy: usize| (y + dy) * stride + x + dx;
                        plane[at(0, 0)] = code & 1;
                        plane[at(1, 0)] = (code >> 1) & 1;
                        plane[at(2, 0)] = (code >> 2) & 1;
                        plane[at(0, 1)] = (code >> 3) & 1;
                        plane[at(1, 1)] = (code >> 4) & 1;
                        plane[at(2, 1)] = (code >> 5) & 1;
                        x += 3;
                    }
                    y += 2;
                }
                let x = width % 3;
                if x != 0 {
                    decode_colskip(br, plane, 0, x, height, stride);
                }
                if height & 1 == 1 {
                    decode_rowskip(br, plane, x, width - x, 1, stride);
                }
            }
        }
        IMODE_ROWSKIP => decode_rowskip(br, plane, 0, width, height, stride),
        IMODE_COLSKIP => decode_colskip(br, plane, 0, width, height, stride),
        _ => {}
    }
    // the diff operator
    if mode == IMODE_DIFF2 || mode == IMODE_DIFF6 {
        plane[0] ^= invert;
        for x in 1..width {
            plane[x] ^= plane[x - 1];
        }
        for y in 1..height {
            let row = y * stride;
            plane[row] ^= plane[row - stride];
            for x in 1..width {
                if plane[row + x - 1] != plane[row + x - stride] {
                    plane[row + x] ^= invert;
                } else {
                    plane[row + x] ^= plane[row + x - 1];
                }
            }
        }
    } else if invert == 1 {
        for x in 0..stride * height {
            plane[x] = (plane[x] == 0) as u8;
        }
    }
    mode = mode << 1 | invert as u32;
    Ok(mode)
}

/// A row-skip plane of `width` by `height` flags starting at `x0` (FFmpeg's `decode_rowskip`).
fn decode_rowskip(br: &mut Bits, plane: &mut [u8], x0: usize, width: usize, height: usize, stride: usize) {
    for y in 0..height {
        let row = y * stride + x0;
        if !br.bit() {
            plane[row..row + width].fill(0);
        } else {
            for x in 0..width {
                plane[row + x] = br.bit() as u8;
            }
        }
    }
}

/// A column-skip plane of `width` by `height` flags starting at column `x0` (FFmpeg's `decode_colskip`).
fn decode_colskip(br: &mut Bits, plane: &mut [u8], x0: usize, width: usize, height: usize, stride: usize) {
    for x in 0..width {
        if !br.bit() {
            for y in 0..height {
                plane[y * stride + x0 + x] = 0;
            }
        } else {
            for y in 0..height {
                plane[y * stride + x0 + x] = br.bit() as u8;
            }
        }
    }
}

/// Reads one symbol of a prefix code given by its (code, length) tables.
fn vlc_read(br: &mut Bits, vlc: &crate::mpeg4::bits::Vlc) -> Result<usize> {
    vlc.read(br).ok_or_else(|| bad("invalid VLC code in a bitplane"))
}

fn imode_vlc() -> crate::mpeg4::bits::Vlc {
    crate::mpeg4::bits::Vlc::new(VC1_IMODE_CODES.iter().zip(VC1_IMODE_BITS.iter()).map(|(&c, &l)| (c as u32, l as u32)))
}

fn norm2_vlc() -> crate::mpeg4::bits::Vlc {
    crate::mpeg4::bits::Vlc::new(VC1_NORM2_CODES.iter().zip(VC1_NORM2_BITS.iter()).map(|(&c, &l)| (c as u32, l as u32)))
}

fn norm6_vlc() -> crate::mpeg4::bits::Vlc {
    crate::mpeg4::bits::Vlc::new(VC1_NORM6_CODES.iter().zip(VC1_NORM6_BITS.iter()).map(|(&c, &l)| (c as u32, l as u32)))
}

/// The DQUANT fields of a picture (`vop_dquant_decoding`).
fn vop_dquant_decoding(v: &mut Vc1, br: &mut Bits) {
    if v.dquant != 2 {
        v.dquantfrm = br.bit();
        if !v.dquantfrm {
            return;
        }
        v.dqprofile = br.read(2) as u8;
        match v.dqprofile {
            DQPROFILE_SINGLE_EDGE | DQPROFILE_DOUBLE_EDGES => v.dqsbedge = br.read(2) as u8,
            DQPROFILE_ALL_MBS => {
                v.dqbilevel = br.bit();
                if !v.dqbilevel {
                    v.halfpq = false;
                    return;
                }
            }
            _ => {}
        }
    }
    let pqdiff = br.read(3);
    v.altpq = if pqdiff == 7 { br.read(5) as u8 } else { (v.pq as u32 + pqdiff + 1) as u8 };
}

/// Builds the intensity compensation look-up tables for a scale and shift (`INIT_LUT`): the luma
/// table `luty` and the chroma table `lutuv`, each chained on its current contents when `chain`.
fn init_lut(lumscale: u32, lumshift: u32, luty: &mut [u8; 256], lutuv: &mut [u8; 256], chain: bool) {
    let (scale, shift): (i64, i64);
    if lumscale == 0 {
        scale = -64;
        let mut s = (255 - lumshift as i64 * 2) * 64;
        if lumshift > 31 {
            s += 128 << 6;
        }
        shift = s;
    } else {
        scale = lumscale as i64 + 32;
        shift = if lumshift > 31 { (lumshift as i64 - 64) * 64 } else { (lumshift as i64) << 6 };
    }
    for i in 0..256 {
        let iy = if chain { luty[i] as i64 } else { i as i64 };
        let iu = if chain { lutuv[i] as i64 } else { i as i64 };
        luty[i] = ((scale * iy + shift + 32) >> 6).clamp(0, 255) as u8;
        lutuv[i] = ((scale * (iu - 128) + 128 * 64 + 32) >> 6).clamp(0, 255) as u8;
    }
}

/// Rotates the intensity compensation tables for the picture about to be decoded (`rotate_luts`).
fn rotate_luts(v: &mut Vc1) {
    if v.pict == Pict::B || v.pict == Pict::BI {
        v.curr_slot = 2;
    } else {
        // the last and next references swap, and the picture uses the next one
        v.lut.luty.swap(0, 1);
        v.lut.lutuv.swap(0, 1);
        v.lut.use_ic.swap(0, 1);
        v.curr_slot = 1;
    }
    let s = v.curr_slot;
    let (luty, lutuv) = (&mut v.lut.luty[s], &mut v.lut.lutuv[s]);
    for c in 0..2 {
        init_lut(32, 0, &mut luty[c], &mut lutuv[c], false);
    }
    v.lut.use_ic[s] = false;
}

/// Decodes the frame header of a progressive Simple or Main profile picture (`ff_vc1_parse_frame_header`).
pub(super) fn parse_frame_header(v: &mut Vc1, br: &mut Bits) -> Result<()> {
    v.field_mode = false;
    if v.finterpflag {
        v.interpfrm = br.bit();
    }
    br.skip(2); // FRAMECNT, unused
    v.rangeredfrm = false;
    if v.rangered {
        v.rangeredfrm = br.bit();
    }
    v.pict = if br.bit() {
        Pict::P
    } else if v.max_b_frames != 0 && !br.bit() {
        Pict::B
    } else {
        Pict::I
    };
    v.bi_type = false;
    if v.pict == Pict::B {
        let index = {
            let i = br.read(3);
            if i == 7 {
                7 + br.read(4)
            } else {
                i
            }
        };
        if index == 21 {
            return Err(bad("invalid BFRACTION"));
        }
        v.bfraction = VC1_BFRACTION_LUT[index as usize] as i32;
        if v.bfraction == 0 {
            v.pict = Pict::BI;
        }
    }
    if v.pict == Pict::I || v.pict == Pict::BI {
        br.skip(7); // the buffer fullness
    }
    // the rounding control: set by I pictures, toggled by P pictures
    if v.pict == Pict::I || v.pict == Pict::BI {
        v.rnd = 1;
    }
    if v.pict == Pict::P {
        v.rnd ^= 1;
    }
    if br.left() < 5 {
        return Err(bad("truncated frame header"));
    }
    // the quantiser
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
    if v.extended_mv {
        v.mvrange = get_unary(br, false, 3) as u8;
    }
    v.k_x = v.mvrange as u32 + 9 + (v.mvrange as u32 >> 1);
    v.k_y = v.mvrange as u32 + 8;
    v.range_x = 1 << (v.k_x - 1);
    v.range_y = 1 << (v.k_y - 1);
    if v.multires && v.pict != Pict::B {
        v.respic = br.read(2) as u8;
    }
    if v.res_x8 && (v.pict == Pict::I || v.pict == Pict::BI) {
        v.x8_type = br.bit();
    } else {
        v.x8_type = false;
    }
    if v.x8_type {
        return Err(unsupported("the intra X8 frame type is not supported"));
    }
    rotate_luts(v);
    match v.pict {
        Pict::P => {
            v.tt_index = (v.pq > 4) as usize + (v.pq > 12) as usize;
            let lowquant = if v.pq > 12 { 0 } else { 1 };
            v.mv_mode = VC1_MV_PMODE_TABLE[lowquant][get_unary(br, true, 4) as usize];
            if v.mv_mode == MV_PMODE_INTENSITY_COMP {
                v.mv_mode2 = VC1_MV_PMODE_TABLE2[lowquant][get_unary(br, true, 3) as usize];
                v.lumscale = br.read(6) as u8;
                v.lumshift = br.read(6) as u8;
                v.lut.use_ic[0] = true;
                let (ls, lh) = (v.lumscale as u32, v.lumshift as u32);
                for c in 0..2 {
                    let (luty, lutuv) = (&mut v.lut.luty[0][c], &mut v.lut.lutuv[0][c]);
                    init_lut(ls, lh, luty, lutuv, true);
                }
            }
            if v.mv_mode == MV_PMODE_INTENSITY_COMP {
                v.quarter_sample = v.mv_mode2 != MV_PMODE_1MV_HPEL && v.mv_mode2 != MV_PMODE_1MV_HPEL_BILIN;
                v.mspel = v.mv_mode2 != MV_PMODE_1MV_HPEL_BILIN;
            } else {
                v.quarter_sample = v.mv_mode != MV_PMODE_1MV_HPEL && v.mv_mode != MV_PMODE_1MV_HPEL_BILIN;
                v.mspel = v.mv_mode != MV_PMODE_1MV_HPEL_BILIN;
            }
            let mixed = (v.mv_mode == MV_PMODE_INTENSITY_COMP && v.mv_mode2 == MV_PMODE_MIXED_MV) || v.mv_mode == MV_PMODE_MIXED_MV;
            let (mbw, mbh) = (v.mb_width, v.mb_height);
            if mixed {
                let mut raw = false;
                bitplane_decoding(br, &mut v.mv_type_mb_plane, mbw, mbh, &mut raw)?;
                v.mv_type_is_raw = raw;
            } else {
                v.mv_type_is_raw = false;
                v.mv_type_mb_plane.fill(0);
            }
            let mut raw = false;
            bitplane_decoding(br, &mut v.skip_plane, mbw, mbh, &mut raw)?;
            v.skip_is_raw = raw;
            if br.left() < 4 {
                return Err(bad("truncated frame header"));
            }
            v.mv_table_index = br.read(2) as usize;
            v.cbptab = br.read(2) as usize;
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
        Pict::B | Pict::BI => {
            v.tt_index = (v.pq > 4) as usize + (v.pq > 12) as usize;
            v.mv_mode = if br.bit() { MV_PMODE_1MV } else { MV_PMODE_1MV_HPEL_BILIN };
            v.quarter_sample = v.mv_mode == MV_PMODE_1MV;
            v.mspel = v.quarter_sample;
            let (mbw, mbh) = (v.mb_width, v.mb_height);
            let mut raw = false;
            bitplane_decoding(br, &mut v.direct_plane, mbw, mbh, &mut raw)?;
            v.dmb_is_raw = raw;
            let mut raw = false;
            bitplane_decoding(br, &mut v.skip_plane, mbw, mbh, &mut raw)?;
            v.skip_is_raw = raw;
            v.mv_table_index = br.read(2) as usize;
            v.cbptab = br.read(2) as usize;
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
        Pict::I => {}
    }
    v.c_ac_table_index = decode012(br);
    if v.pict == Pict::I || v.pict == Pict::BI {
        v.y_ac_table_index = decode012(br);
    }
    v.dc_table_index = br.bit() as usize;
    if v.pict == Pict::BI {
        v.pict = Pict::B;
        v.bi_type = true;
    }
    Ok(())
}
