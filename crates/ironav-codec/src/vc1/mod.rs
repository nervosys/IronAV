//! The VC-1 decoder for the Simple and Main profiles (WMV3) and the Advanced profile (VC-1, WVC1),
//! progressive, interlaced frame and interlaced field pictures: I, P and B pictures with motion
//! compensation, the in-loop filter and the overlap smoothing of those profiles. A translation of
//! FFmpeg's `vc1.c`, `vc1dec.c`, `vc1_block.c`, `vc1_pred.c`, `vc1_mc.c` and `vc1_loopfilter.c`
//! (LGPL-2.1 or later; Copyright (c) 2006-2011 Konstantin Shishkov, Mashiat Sarker Shakkhar,
//! Anonymous, Alex Beregszaszi, Michael Niedermayer).
//!
//! The decoder is bit-exact with FFmpeg's decode of the same stream, with two structural changes
//! that do not change the output. The macroblock layer writes the intra blocks of a picture into
//! a per-macroblock store, and the picture is put (clamped) once every block has had its overlap
//! smoothing, instead of through FFmpeg's ring of delayed puts; and the two in-loop filter passes
//! run over the whole picture (all horizontal edges, then all vertical edges, in raster order of
//! macroblocks), which is the order FFmpeg's scheduled filters produce, slice boundaries excepted
//! as FFmpeg excepts them.
//!
//! Covered: Simple and Main profile sequence headers with `RES_FASTTX` set (the only transform
//! FFmpeg's VC-1 path implements exactly), Advanced profile sequence headers and entry points with
//! slices, progressive frames, interlaced frames (I, P and B frames, FCM FRAME; see `intfr`) and
//! field pictures (I, P and B fields, FCM FIELD; see `field`), no sprites, no intra X8, 8-bit 4:2:0
//! output. Anything else is reported as an error.

mod block;
pub(crate) mod dsp;
mod field;
mod header;
mod inter;
mod intfr;
mod loopfilter;
mod tables;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use crate::mpeg4::bits::Bits;
use ironav_core::{CodecId, Decoder, Error, ErrorCode, FieldOrder, Frame, Packet, PixelFormat, Result, VideoFrame};

use header::*;
use tables::{ADV_INTERLACED_8X8_ZZ, WMV1_SCANTABLE};

/// The picture types of the progressive path: `BI` is an intra picture coded in a B slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pict {
    P,
    B,
    I,
    BI,
}

/// The intensity compensation tables: slot 0 is the last reference, 1 the next, 2 the auxiliary
/// (B pictures). Each slot has a table for each row parity.
#[derive(Clone)]
pub(super) struct Lut {
    pub luty: [[[u8; 256]; 2]; 3],
    pub lutuv: [[[u8; 256]; 2]; 3],
    pub use_ic: [bool; 3],
}

/// The header-level state of the sequence and the picture being decoded (`VC1Context`).
pub(super) struct Vc1 {
    // sequence
    pub profile: u8,
    pub res_y411: bool,
    pub res_sprite: bool,
    pub frmrtq_postproc: u8,
    pub bitrtq_postproc: u8,
    pub loop_filter: bool,
    pub res_x8: bool,
    pub multires: bool,
    pub res_fasttx: bool,
    pub fastuvmc: bool,
    pub extended_mv: bool,
    pub dquant: u8,
    pub vstransform: bool,
    pub res_transtab: bool,
    pub overlap: bool,
    pub resync_marker: bool,
    pub rangered: bool,
    pub max_b_frames: u8,
    pub quantizer_mode: u8,
    pub finterpflag: bool,
    pub res_rtm_flag: bool,
    pub mb_width: usize,
    pub mb_height: usize,
    // picture
    pub field_mode: bool,
    pub interpfrm: bool,
    pub rangeredfrm: bool,
    pub pict: Pict,
    pub bi_type: bool,
    pub bfraction: i32,
    pub rnd: i32,
    pub pq: u8,
    pub pqindex: u8,
    pub halfpq: bool,
    pub pquantizer: bool,
    pub dquantfrm: bool,
    pub dqprofile: u8,
    pub dqsbedge: u8,
    pub dqbilevel: bool,
    pub altpq: u8,
    pub mvrange: u8,
    pub k_x: u32,
    pub k_y: u32,
    pub range_x: i32,
    pub range_y: i32,
    pub respic: u8,
    pub x8_type: bool,
    pub tt_index: usize,
    pub mv_mode: u8,
    pub mv_mode2: u8,
    pub lumscale: u8,
    pub lumshift: u8,
    pub quarter_sample: bool,
    pub mspel: bool,
    pub mv_type_mb_plane: Vec<u8>,
    pub mv_type_is_raw: bool,
    pub skip_plane: Vec<u8>,
    pub skip_is_raw: bool,
    pub direct_plane: Vec<u8>,
    pub dmb_is_raw: bool,
    pub mv_table_index: usize,
    pub cbptab: usize,
    pub ttmbf: bool,
    pub ttfrm: u8,
    pub c_ac_table_index: usize,
    pub y_ac_table_index: usize,
    pub dc_table_index: usize,
    pub lut: Lut,
    pub curr_slot: usize,
    // block layer
    pub codingset: usize,
    pub codingset2: usize,
    pub esc3_level_length: u32,
    pub esc3_run_length: u32,
    pub ac_pred: bool,
    pub y_dc_scale: i32,
    pub zz_8x8: [[u8; 64]; 4],
    /// the interlaced 8x8 scan, transposed (FFmpeg `zzi_8x8`)
    pub zzi_8x8: [u8; 64],
    // the Advanced profile
    pub postprocflag: bool,
    pub max_coded_width: u32,
    pub max_coded_height: u32,
    /// The coded size of the pictures (FFmpeg's `coded_width` and `coded_height`): the entry point's
    /// size when it has one, else the sequence header's maximum. The Advanced profile's motion
    /// compensation reads its references with edges at this size.
    pub coded_width: u32,
    pub coded_height: u32,
    pub broadcast: bool,
    pub interlace: bool,
    pub tfcntrflag: bool,
    pub panscanflag: bool,
    pub refdist_flag: bool,
    pub hrd_param_flag: bool,
    pub hrd_num_leaky_buckets: usize,
    pub extended_dmv: bool,
    pub p_frame_skipped: bool,
    /// The AC prediction and the overlap control flags of the macroblocks of an intra picture.
    pub acpred_plane: Vec<u8>,
    pub acpred_is_raw: bool,
    pub condover: u8,
    pub over_flags_plane: Vec<u8>,
    pub overflg_is_raw: bool,
    // the field pictures
    pub fcm: u8,
    pub second_field: bool,
    pub tff: bool,
    pub fptype: u8,
    pub numref: u8,
    pub reffield: u8,
    pub ref_field_type: [u8; 2],
    pub cur_field_type: u8,
    pub refdist: u32,
    pub dmvrange: u8,
    pub intcompfield: u8,
    pub lumscale2: u8,
    pub lumshift2: u8,
    pub mbmodetab: usize,
    pub imvtab: usize,
    pub icbptab: usize,
    pub fourmvbptab: usize,
    /// The forward and backward field fractions of a B field (FFmpeg's FRFD and BRFD).
    pub frfd: u32,
    pub brfd: u32,
    /// The forward-MB flags of a B field (FFmpeg's forward_mb_plane) and whether they are raw.
    pub forward_plane: Vec<u8>,
    pub fmb_is_raw: bool,
    // the interlaced frame pictures (FCM FRAME)
    pub fieldtx_plane: Vec<u8>,
    pub fieldtx_is_raw: bool,
    pub fourmvswitch: bool,
    pub intcomp: bool,
    pub twomvbptab: usize,
}

impl Vc1 {
    fn new(mb_width: usize, mb_height: usize) -> Self {
        let mbs = mb_width * mb_height;
        Vc1 {
            profile: 0,
            res_y411: false,
            res_sprite: false,
            frmrtq_postproc: 0,
            bitrtq_postproc: 0,
            loop_filter: false,
            res_x8: false,
            multires: false,
            res_fasttx: false,
            fastuvmc: false,
            extended_mv: false,
            dquant: 0,
            vstransform: false,
            res_transtab: false,
            overlap: false,
            resync_marker: false,
            rangered: false,
            max_b_frames: 0,
            quantizer_mode: 0,
            finterpflag: false,
            res_rtm_flag: false,
            mb_width,
            mb_height,
            field_mode: false,
            interpfrm: false,
            rangeredfrm: false,
            pict: Pict::I,
            bi_type: false,
            bfraction: 0,
            rnd: 1,
            pq: 0,
            pqindex: 0,
            halfpq: false,
            pquantizer: false,
            dquantfrm: false,
            dqprofile: 0,
            dqsbedge: 0,
            dqbilevel: false,
            altpq: 0,
            mvrange: 0,
            k_x: 0,
            k_y: 0,
            range_x: 0,
            range_y: 0,
            respic: 0,
            x8_type: false,
            tt_index: 0,
            mv_mode: 0,
            mv_mode2: 0,
            lumscale: 0,
            lumshift: 0,
            quarter_sample: false,
            mspel: false,
            mv_type_mb_plane: vec![0; mbs],
            mv_type_is_raw: false,
            skip_plane: vec![0; mbs],
            skip_is_raw: false,
            direct_plane: vec![0; mbs],
            dmb_is_raw: false,
            mv_table_index: 0,
            cbptab: 0,
            ttmbf: false,
            ttfrm: 0,
            c_ac_table_index: 0,
            y_ac_table_index: 0,
            dc_table_index: 0,
            lut: Lut { luty: [[[0; 256]; 2]; 3], lutuv: [[[0; 256]; 2]; 3], use_ic: [false; 3] },
            curr_slot: 0,
            codingset: 0,
            codingset2: 0,
            esc3_level_length: 0,
            esc3_run_length: 0,
            ac_pred: false,
            y_dc_scale: 0,
            zz_8x8: [[0; 64]; 4],
            zzi_8x8: [0; 64],
            postprocflag: false,
            max_coded_width: 0,
            max_coded_height: 0,
            coded_width: 0,
            coded_height: 0,
            broadcast: false,
            interlace: false,
            tfcntrflag: false,
            panscanflag: false,
            refdist_flag: false,
            hrd_param_flag: false,
            hrd_num_leaky_buckets: 0,
            extended_dmv: false,
            p_frame_skipped: false,
            acpred_plane: vec![0; mbs],
            acpred_is_raw: false,
            condover: 0,
            over_flags_plane: vec![0; mbs],
            overflg_is_raw: false,
            fcm: 0,
            second_field: false,
            tff: true,
            fptype: 0,
            numref: 0,
            reffield: 0,
            ref_field_type: [0; 2],
            cur_field_type: 0,
            refdist: 0,
            dmvrange: 0,
            intcompfield: 0,
            lumscale2: 0,
            lumshift2: 0,
            mbmodetab: 0,
            imvtab: 0,
            icbptab: 0,
            fourmvbptab: 0,
            frfd: 0,
            brfd: 0,
            forward_plane: vec![0; mbs],
            fmb_is_raw: false,
            fieldtx_plane: vec![0; mbs],
            fieldtx_is_raw: false,
            fourmvswitch: false,
            intcomp: false,
            twomvbptab: 0,
        }
    }
}

/// A decoded picture: the planes at macroblock-aligned size, and the motion vectors of its 4x4
/// blocks in the flat grid of the macroblock layer (`motion_val[0]` is the forward vector,
/// `motion_val[1]` the vector a later B picture takes as its co-located one).
#[derive(Clone)]
pub(super) struct Picture {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub field_order: FieldOrder,
    pub mv: [Vec<[i16; 2]>; 2],
    /// The motion of the two fields of an anchor frame, which the direct mode of later B fields reads.
    pub(super) colo: Option<Arc<[field::FieldMotion; 2]>>,
}

/// The per-picture macroblock arrays of the macroblock layer: the flat block grid (with the
/// one-block border FFmpeg's `block_index` arithmetic assumes), the per-macroblock values read by
/// the prediction and the loop filter, and the intra blocks awaiting their put.
pub(super) struct Mbs {
    pub mb_w: usize,
    pub mb_h: usize,
    /// Macroblock stride (`mb_width + 1`) and 4x4 block stride (`2 * mb_width + 1`).
    pub mb_stride: usize,
    pub b8: usize,
    /// Offsets of the block grid and the macroblock arrays, so that every index is non-negative.
    pub base: usize,
    pub mbase: usize,
    pub mb_type: Vec<u8>,
    pub coded_block: Vec<u8>,
    pub dc_val: Vec<i16>,
    pub ac_val: Vec<[i16; 16]>,
    pub qscale: Vec<i32>,
    pub cbp: Vec<u32>,
    pub ttblk: Vec<u32>,
    pub is_intra: Vec<u8>,
    pub luma_mv: Vec<[i16; 2]>,
    /// The opposite-parity flags of the blocks of the two vector predictions of a field picture.
    pub mv_f: [Vec<u8>; 2],
    /// Per-block field-MV flag of an interlaced frame picture (`blk_mv_type`).
    pub blk_mv_type: Vec<u8>,
    /// The intra blocks of each macroblock in storage order (FFmpeg's `block_map`), by `mb_y * mb_w + mb_x`.
    pub blocks: Vec<[[i16; 64]; 6]>,
}

impl Mbs {
    fn new(mb_w: usize, mb_h: usize) -> Self {
        let mb_stride = mb_w + 1;
        let b8 = mb_w * 2 + 1;
        let base = 2 * b8 + 8;
        let mbase = 2 * mb_stride + 2;
        let blk_len = base + b8 * 2 * mb_h + mb_stride * (2 * mb_h + 4) + mb_w + 16;
        let mb_len = mbase + mb_stride * (mb_h + 4) + 8;
        Mbs {
            mb_w,
            mb_h,
            mb_stride,
            b8,
            base,
            mbase,
            mb_type: vec![0; blk_len],
            coded_block: vec![0; blk_len],
            dc_val: vec![1024; blk_len],
            ac_val: vec![[0; 16]; blk_len],
            qscale: vec![0; mb_len],
            cbp: vec![0; mb_len],
            ttblk: vec![0; mb_len],
            is_intra: vec![0; mb_len],
            luma_mv: vec![[0; 2]; mb_len],
            mv_f: [vec![0; blk_len], vec![0; blk_len]],
            blk_mv_type: vec![0; blk_len],
            blocks: vec![[[0; 64]; 6]; mb_w * mb_h],
        }
    }

    /// The flat block indices of the six blocks of macroblock (`x`, `y`), FFmpeg's `block_index`.
    pub fn block_index(&self, x: usize, y: usize) -> [usize; 6] {
        let (b8, ms, mh) = (self.b8 as isize, self.mb_stride as isize, self.mb_h as isize);
        let (x, y) = (x as isize, y as isize);
        let base = self.base as isize;
        let at = |v: isize| (base + v) as usize;
        [
            at(b8 * (2 * y) - 2 + 2 * x),
            at(b8 * (2 * y) - 1 + 2 * x),
            at(b8 * (2 * y + 1) - 2 + 2 * x),
            at(b8 * (2 * y + 1) - 1 + 2 * x),
            at(ms * (y + 1) + b8 * mh * 2 + x - 1),
            at(ms * (y + mh + 2) + b8 * mh * 2 + x - 1),
        ]
    }

    /// The length of a flat block grid (every index the grid is used with is below it).
    pub fn blk_len(&self) -> usize {
        self.base + self.b8 * 2 * self.mb_h + self.mb_stride * (2 * self.mb_h + 4) + self.mb_w + 16
    }

    /// The index of macroblock (`x`, `y`) in the per-macroblock arrays; `x` and `y` may be -1 or -2.
    pub fn mb_pos(&self, x: isize, y: isize) -> usize {
        (self.mbase as isize + x + y * self.mb_stride as isize) as usize
    }
}

/// The state of one picture's decode: the header state, the bit reader, the picture being built,
/// its references and the macroblock arrays.
pub(super) struct Ctx<'a, 'b> {
    pub v: &'a mut Vc1,
    pub br: &'a mut Bits<'b>,
    pub cur: &'a mut Picture,
    pub last: Option<Arc<Picture>>,
    /// The backward reference of a B picture (the next anchor).
    pub next: Option<Arc<Picture>>,
    pub m: &'a mut Mbs,
    pub mb_x: usize,
    pub mb_y: usize,
    pub first_slice_line: bool,
}

/// The VC-1 decoder (`Decoder`). One packet is one picture; output follows FFmpeg's reference
/// rules, so a picture with B pictures comes out one anchor late.
pub struct Vc1Decoder {
    v: Vc1,
    width: u32,
    height: u32,
    mbs: Mbs,
    last: Option<Arc<Picture>>,
    next: Option<Arc<Picture>>,
    low_delay: bool,
    pending: VecDeque<Arc<Picture>>,
    orders: Vec<FieldOrder>,
    /// The presentation times of the decoded pictures that are not output yet. A picture is output
    /// with the least of them: the packets of a stream with B pictures come in decode order, and
    /// this gives each output picture its place in presentation order (FFmpeg's guess when the
    /// packets carry no presentation time of their own).
    pts: BinaryHeap<Reverse<i64>>,
}

fn unsupported(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, format!("VC-1: {msg}"))
}

/// The start codes of the VC-1 elementary stream: the last byte of `00 00 01 xx`.
const FIELD: u8 = 0x0C;
const FRAME: u8 = 0x0D;
const ENTRY_POINT: u8 = 0x0E;
const SEQ_HDR: u8 = 0x0F;
const SLICE: u8 = 0x0B;
const END_OF_SEQ: u8 = 0x0A;

/// A start-code segment of a packet: the code's last byte (`None` when the packet does not begin
/// with a start code, so that the leading bytes are the frame) and the escaped payload after it, up
/// to the next start code. For the Advanced profile (`split_embedded`), start codes inside a packet
/// that lacks a leading FRAME start code (such as container-wrapped WVC1 interlaced frames with a
/// FIELD divider) are also split out. Empty payloads are dropped.
fn segments(data: &[u8], split_embedded: bool) -> Vec<(Option<u8>, &[u8])> {
    let is_start = |i: usize| i + 4 <= data.len() && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1;
    let mut out = Vec::new();
    let mut start = if is_start(0) {
        0
    } else if split_embedded {
        let first = (1..data.len()).find(|&i| is_start(i)).unwrap_or(data.len());
        if first > 0 {
            out.push((None, &data[..first]));
        }
        if first >= data.len() {
            return out;
        }
        first
    } else {
        return vec![(None, data)];
    };
    loop {
        let next = (start + 4..data.len()).find(|&i| is_start(i)).unwrap_or(data.len());
        if next > start + 4 {
            out.push((Some(data[start + 3]), &data[start + 4..next]));
        }
        if next >= data.len() {
            break;
        }
        start = next;
    }
    out
}

/// The payload without its emulation prevention bytes (`vc1_unescape_buffer`): a 03 after two zero
/// bytes, followed by a byte below 4, is dropped.
fn unescape(src: &[u8]) -> Vec<u8> {
    let size = src.len();
    if size < 4 {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(size);
    let mut i = 0;
    while i < size {
        if src[i] == 3 && i >= 2 && src[i - 1] == 0 && src[i - 2] == 0 && i < size - 1 && src[i + 1] < 4 {
            out.push(src[i + 1]);
            i += 2;
        } else {
            out.push(src[i]);
            i += 1;
        }
    }
    out
}

/// The sequence header and entry point of the extradata, as start-code segments (which begin with
/// a start code). A sequence header is required.
fn decode_extradata_segments(v: &mut Vc1, data: &[u8]) -> Result<()> {
    let mut seq = false;
    for (code, payload) in segments(data, false) {
        let bytes = unescape(payload);
        match code {
            Some(SEQ_HDR) => {
                decode_sequence_header(v, &mut Bits::new(&bytes))?;
                seq = true;
            }
            Some(ENTRY_POINT) => {
                decode_entry_point(v, &mut Bits::new(&bytes));
            }
            _ => {}
        }
    }
    if !seq {
        return Err(Error::invalid_input("VC-1: no sequence header"));
    }
    Ok(())
}

/// Parses a picture header with the header of the stream's profile.
fn parse_picture_header(v: &mut Vc1, br: &mut Bits, first_pic_header: bool) -> Result<()> {
    if v.profile == PROFILE_ADVANCED {
        parse_frame_header_adv(v, br, first_pic_header)
    } else {
        parse_frame_header(v, br)
    }
}

/// Decodes the macroblock rows `rows` of the picture being built, with the bit reader of the frame
/// or of a slice: the intra, P or B macroblocks of the picture type.
fn decode_rows(v: &mut Vc1, br: &mut Bits, cur: &mut Picture, refs: (&Option<Arc<Picture>>, &Option<Arc<Picture>>), m: &mut Mbs, rows: Range<usize>) -> Result<()> {
    let (pict, adv, bi_type, intfr_mode) = (v.pict, v.profile == PROFILE_ADVANCED, v.bi_type, v.fcm == field::FCM_FRAME);
    // the escape-3 lengths are read afresh in every frame or slice (ff_vc1_decode_blocks)
    v.esc3_level_length = 0;
    let mut ctx = Ctx {
        v,
        br,
        cur,
        last: refs.0.clone(),
        next: refs.1.clone(),
        m,
        mb_x: 0,
        mb_y: 0,
        first_slice_line: true,
    };
    match pict {
        Pict::I | Pict::BI => {
            if adv {
                block::decode_i_blocks_adv(&mut ctx, rows)
            } else {
                block::decode_i_blocks(&mut ctx, rows)
            }
        }
        Pict::P => {
            if intfr_mode {
                intfr::decode_p_blocks_intfr(&mut ctx, rows)
            } else {
                block::decode_p_blocks(&mut ctx, rows)
            }
        }
        Pict::B => {
            if bi_type {
                if adv {
                    block::decode_i_blocks_adv(&mut ctx, rows)
                } else {
                    block::decode_i_blocks(&mut ctx, rows)
                }
            } else if intfr_mode {
                intfr::decode_b_blocks_intfr(&mut ctx, rows)
            } else {
                block::decode_b_blocks(&mut ctx, rows)
            }
        }
    }
}

impl Vc1Decoder {
    /// Opens the decoder from the stream's headers and the picture size. `codec` is `Vc1` (the
    /// Advanced profile) or `Wmv3`. For `Vc1`, `extradata` is what the container gives: start-code
    /// segments (a sequence header, and an entry point), found from the first start code on, as
    /// FFmpeg's `ff_vc1_decode_extradata` does (a WVC1 extradata may start with a size byte). For
    /// `Wmv3` it is the same, or the bare sequence header of a WMV3 stream.
    pub fn new(codec: CodecId, extradata: &[u8], width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::invalid_input("VC-1: zero picture size"));
        }
        let mb_w = (width as usize).div_ceil(16);
        let mb_h = (height as usize).div_ceil(16);
        let mut v = Vc1::new(mb_w, mb_h);
        if extradata.is_empty() {
            return Err(Error::invalid_input("VC-1: no sequence header"));
        }
        let first = extradata.windows(4).position(|w| w[..3] == [0, 0, 1]);
        if codec == CodecId::Vc1 {
            let start = first.ok_or_else(|| Error::invalid_input("VC-1: no sequence header"))?;
            decode_extradata_segments(&mut v, &extradata[start..])?;
        } else if extradata.starts_with(&[0, 0, 1]) {
            decode_extradata_segments(&mut v, extradata)?;
        } else {
            decode_sequence_header(&mut v, &mut Bits::new(extradata))?;
        }
        // ff_vc1_init_transposed_scantables: the scans of the transform path, transposed
        for i in 0..4 {
            for k in 0..64 {
                let x = WMV1_SCANTABLE[i][k] as usize;
                v.zz_8x8[i][k] = ((x >> 3) | ((x & 7) << 3)) as u8;
            }
        }
        for (k, &x) in ADV_INTERLACED_8X8_ZZ.iter().enumerate() {
            v.zzi_8x8[k] = (x >> 3) | ((x & 7) << 3);
        }
        if v.profile != PROFILE_ADVANCED && !v.res_fasttx {
            return Err(unsupported("RES_FASTTX 0 (the FFmpeg simple IDCT path) is not supported by this decoder"));
        }
        let low_delay = v.max_b_frames == 0;
        Ok(Vc1Decoder {
            v,
            width,
            height,
            mbs: Mbs::new(mb_w, mb_h),
            last: None,
            next: None,
            low_delay,
            pending: VecDeque::new(),
            orders: Vec::new(),
            pts: BinaryHeap::new(),
        })
    }

    /// The presentation time of the next output picture: the least one still waiting.
    fn next_pts(&mut self) -> i64 {
        self.pts.pop().map_or(0, |Reverse(t)| t)
    }

    fn picture_frame(&self, p: &Picture, pts: i64) -> VideoFrame {
        let (w, h) = (self.width as usize, self.height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let (ys, cs) = (self.v.mb_width * 16, self.v.mb_width * 8);
        let mut planes = Vec::with_capacity(3);
        for (src, stride, pw, ph) in [(&p.y, ys, w, h), (&p.u, cs, cw, ch), (&p.v, cs, cw, ch)] {
            let mut out = Vec::with_capacity(pw * ph);
            for row in 0..ph {
                out.extend_from_slice(&src[row * stride..row * stride + pw]);
            }
            planes.push(out);
        }
        let mut data = Vec::with_capacity(w * h + 2 * cw * ch);
        for p in planes {
            data.extend_from_slice(&p);
        }
        VideoFrame { width: self.width, height: self.height, pix_fmt: PixelFormat::Yuv420p, pts, planes: vec![data] }
    }

    /// Emits a picture and its field order together, after presentation reordering.
    fn output_picture(&mut self, picture: &Picture) -> Frame {
        let pts = self.next_pts();
        self.orders.push(picture.field_order);
        Frame::Video(self.picture_frame(picture, pts))
    }

    /// Decodes a frame coded as two fields: the first field is the frame packet's (its header is
    /// read into `br`), the second the field packet's. Each field is decoded as a picture of its own
    /// (`field::decode_field`), and the two make the frame, which is a reference and an output
    /// picture as a frame is.
    fn decode_field_pair(&mut self, br: &mut Bits, second: Option<Vec<u8>>, pts: i64) -> Result<()> {
        let second = second.ok_or_else(|| Error::invalid_input("VC-1: a field frame without its second field"))?;
        let (mb_w, mb_h) = (self.v.mb_width, self.v.mb_height);
        if mb_h % 2 != 0 {
            return Err(unsupported("field pictures need an even number of macroblock rows"));
        }
        let fh = mb_h / 2;
        let pict = self.v.pict;
        // the references of the first field: a P field predicts from the last anchor (`next`, which
        // becomes its last); a B field from the anchors around it (`last` forward, `next` backward)
        let (fwd, bwd) = match pict {
            Pict::P => (self.next.clone(), None),
            Pict::B => (self.last.clone(), self.next.clone()),
            _ => (None, None),
        };
        if pict == Pict::B && (fwd.is_none() || bwd.is_none()) {
            return Ok(());
        }
        self.pts.push(Reverse(pts));
        let fields_of = |p: &Option<Arc<Picture>>| -> [Option<Arc<Picture>>; 2] {
            match p {
                Some(p) => [Some(Arc::new(field::field_of(p, mb_w, mb_h, 0))), Some(Arc::new(field::field_of(p, mb_w, mb_h, 1)))],
                None => [None, None],
            }
        };
        let last_fields = fields_of(&fwd);
        let next_fields = fields_of(&bwd);
        let colo = bwd.as_ref().and_then(|n| n.colo.clone());
        let blank = || {
            let m = Mbs::new(mb_w, fh);
            let mv_len = m.blk_len();
            let pic = Picture {
                y: vec![0; mb_w * 16 * fh * 16],
                u: vec![0; mb_w * 8 * fh * 8],
                v: vec![0; mb_w * 8 * fh * 8],
                mv: [vec![[0; 2]; mv_len], vec![[0; 2]; mv_len]],
                field_order: FieldOrder::Unknown,
                colo: None,
            };
            (pic, m)
        };
        let (mut cur1, mut m1) = blank();
        let refs1 = Arc::new(field::FieldRefs { last: last_fields.clone(), next: next_fields.clone(), first: None, colo: colo.clone() });
        field::decode_field(&mut self.v, br, &mut cur1, &mut m1, &refs1)?;
        let first_parity = self.v.cur_field_type as usize;
        let mut br2 = Bits::new(&second);
        field::parse_field_header(&mut self.v, &mut br2, true)?;
        let second_parity = self.v.cur_field_type as usize;
        let (mut cur2, mut m2) = blank();
        let refs2 = Arc::new(field::FieldRefs { last: last_fields, next: next_fields, first: Some(Arc::new(cur1.clone())), colo: colo.clone() });
        field::decode_field(&mut self.v, &mut br2, &mut cur2, &mut m2, &refs2)?;
        debug_assert!(first_parity != second_parity);
        let fields = if first_parity == 0 { [&cur1, &cur2] } else { [&cur2, &cur1] };
        let order = if first_parity == 0 { FieldOrder::TopFirst } else { FieldOrder::BottomFirst };
        let mut frame = field::interleave(fields, mb_w, mb_h, order);
        // B pictures (B or BI) are not references; an anchor keeps the motion of its two fields
        let is_b = matches!(self.v.pict, Pict::B | Pict::BI);
        if !is_b {
            frame.colo = Some(Arc::new([field::FieldMotion::of(&m1, &cur1), field::FieldMotion::of(&m2, &cur2)]));
        }
        let cur = Arc::new(frame);
        if !is_b {
            self.last = self.next.take();
            self.next = Some(cur.clone());
        }
        if is_b || self.low_delay {
            self.pending.push_back(cur);
        } else if let Some(prev) = self.last.clone() {
            self.pending.push_back(prev);
        }
        Ok(())
    }

    /// Decodes one packet: its frame, the slices of the frame and any sequence or entry point headers
    /// in it, and the picture they make. Output follows the rules of `vc1dec.c` (see `decode`).
    fn decode_packet(&mut self, data: &[u8], pts: i64) -> Result<()> {
        let mut frame: Option<Vec<u8>> = None;
        let mut slices: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut field2: Option<Vec<u8>> = None;
        for (code, payload) in segments(data, self.v.profile == PROFILE_ADVANCED) {
            match code {
                None | Some(FRAME) => frame = Some(unescape(payload)),
                Some(SEQ_HDR) => decode_sequence_header(&mut self.v, &mut Bits::new(&unescape(payload)))?,
                Some(ENTRY_POINT) => {
                    decode_entry_point(&mut self.v, &mut Bits::new(&unescape(payload)));
                }
                Some(SLICE) => {
                    if self.v.profile != PROFILE_ADVANCED {
                        return Err(unsupported("slices are not supported by the Simple and Main profiles"));
                    }
                    let bytes = unescape(payload);
                    let row = Bits::new(&bytes).read(9) as usize;
                    slices.push((row, bytes));
                }
                Some(FIELD) => field2 = Some(unescape(payload)),
                Some(_) => {}
            }
        }
        let frame = match frame {
            Some(f) => f,
            // a packet of sequence and entry point headers only: the headers are taken, no picture
            None if slices.is_empty() => return Ok(()),
            None => return Err(Error::invalid_input("VC-1: slices with no frame")),
        };
        let mut br = Bits::new(&frame);
        parse_picture_header(&mut self.v, &mut br, true)?;
        if self.v.fcm == field::FCM_FIELD {
            return self.decode_field_pair(&mut br, field2, pts);
        }
        let pict = self.v.pict;
        if pict == Pict::B && !self.v.bi_type && (self.last.is_none() || self.next.is_none()) {
            return Ok(());
        }
        self.pts.push(Reverse(pts));
        let mv_len = self.mbs.blk_len();
        let field_order = if self.v.fcm == field::FCM_FRAME {
            if self.v.tff {
                FieldOrder::TopFirst
            } else {
                FieldOrder::BottomFirst
            }
        } else {
            FieldOrder::Progressive
        };
        let mut cur = Picture {
            y: vec![0; self.v.mb_width * 16 * self.v.mb_height * 16],
            u: vec![0; self.v.mb_width * 8 * self.v.mb_height * 8],
            v: vec![0; self.v.mb_width * 8 * self.v.mb_height * 8],
            mv: [vec![[0; 2]; mv_len], vec![[0; 2]; mv_len]],
            field_order,
            colo: None,
        };
        // the references (ff_mpv_frame_start): a P picture predicts from the next picture of the
        // previous anchor, which becomes its last; a B picture predicts from both anchors
        let (last_ref, next_ref) = if pict == Pict::B { (self.last.clone(), self.next.clone()) } else { (self.next.clone(), None) };
        self.mbs.mb_type.iter_mut().for_each(|x| *x = 0);
        self.mbs.coded_block.iter_mut().for_each(|x| *x = 0);
        self.mbs.dc_val.iter_mut().for_each(|x| *x = 1024);
        self.mbs.ac_val.iter_mut().for_each(|x| *x = [0; 16]);
        self.mbs.qscale.iter_mut().for_each(|x| *x = 0);
        self.mbs.cbp.iter_mut().for_each(|x| *x = 0);
        self.mbs.ttblk.iter_mut().for_each(|x| *x = 0);
        self.mbs.is_intra.iter_mut().for_each(|x| *x = 0);
        self.mbs.luma_mv.iter_mut().for_each(|x| *x = [0; 2]);
        self.mbs.blk_mv_type.iter_mut().for_each(|x| *x = 0);
        let mb_h = self.v.mb_height;
        if self.v.p_frame_skipped {
            // a skipped picture is a copy of the picture it predicts from (vc1_decode_skip_blocks)
            let next = self.next.clone().ok_or_else(|| Error::invalid_input("VC-1: a skipped picture without a reference"))?;
            cur.y.copy_from_slice(&next.y);
            cur.u.copy_from_slice(&next.u);
            cur.v.copy_from_slice(&next.v);
        } else {
            let frame_end = slices.first().map_or(mb_h, |s| s.0.min(mb_h));
            decode_rows(&mut self.v, &mut br, &mut cur, (&last_ref, &next_ref), &mut self.mbs, 0..frame_end)?;
            for i in 0..slices.len() {
                let end = slices.get(i + 1).map_or(mb_h, |s| s.0.min(mb_h));
                let (row, bytes) = (slices[i].0, &slices[i].1);
                let mut sbr = Bits::new(bytes);
                sbr.skip(9);
                if sbr.bit() {
                    parse_frame_header_adv(&mut self.v, &mut sbr, false)?;
                }
                if row < end {
                    decode_rows(&mut self.v, &mut sbr, &mut cur, (&last_ref, &next_ref), &mut self.mbs, row..end)?;
                }
            }
        }
        let pict = self.v.pict;
        // the intra blocks are put, then the in-loop filter runs over the whole picture
        let put_signed = match pict {
            Pict::I => self.v.profile == PROFILE_ADVANCED || (self.v.overlap && self.v.pq >= 9),
            Pict::B if self.v.bi_type => self.v.profile == PROFILE_ADVANCED || (self.v.overlap && self.v.pq >= 9),
            _ => true,
        };
        let fieldtx = if self.v.fcm == field::FCM_FRAME { Some(self.v.fieldtx_plane.as_slice()) } else { None };
        block::put_intra_blocks(&mut cur, &mut self.mbs, put_signed, fieldtx);
        if self.v.loop_filter {
            // the first macroblock row of each slice: the edge above it is never filtered
            let mut slice_top = vec![false; mb_h];
            slice_top[0] = true;
            for (row, _) in &slices {
                if *row < mb_h {
                    slice_top[*row] = true;
                }
            }
            let is_intfr = self.v.fcm == field::FCM_FRAME;
            match pict {
                Pict::P if is_intfr => loopfilter::p_intfr_loop_filter(&mut cur, &self.mbs, &self.v, &slice_top),
                Pict::B if is_intfr && !self.v.bi_type => loopfilter::p_intfr_loop_filter(&mut cur, &self.mbs, &self.v, &slice_top),
                Pict::P => loopfilter::p_loop_filter(&mut cur, &self.mbs, &self.v, &slice_top),
                _ => loopfilter::i_loop_filter(&mut cur, &self.mbs, &self.v, &slice_top),
            }
        }
        // the picture becomes a reference (ff_mpv_frame_start): the next picture of an I or P
        // picture; B pictures are not references
        let cur = Arc::new(cur);
        if pict != Pict::B {
            self.last = self.next.take();
            self.next = Some(cur.clone());
        }
        // the output rules of vc1dec.c: a B picture (or a low-delay stream) is output at once,
        // an I or P picture outputs the previous anchor
        if pict == Pict::B || self.low_delay {
            self.pending.push_back(cur);
        } else if let Some(prev) = self.last.clone() {
            self.pending.push_back(prev);
        }
        Ok(())
    }
}

impl Decoder for Vc1Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        self.orders.clear();
        if packet.data.is_empty() {
            return Ok(Vec::new());
        }
        let mut data = &packet.data[..];
        if data.ends_with(&[0, 0, 1, END_OF_SEQ]) {
            data = &data[..data.len() - 4];
        }
        if data.is_empty() {
            // a packet of the end-of-sequence marker only (FFmpeg 8's VC-1 parser splits it off):
            // vc1_decode_frame releases the anchor picture it holds back, as at the end of the stream
            let mut out = Vec::new();
            if !self.low_delay {
                if let Some(n) = self.next.take() {
                    out.push(self.output_picture(&n));
                }
            }
            return Ok(out);
        }
        self.decode_packet(data, packet.pts)?;
        let mut out = Vec::new();
        while let Some(p) = self.pending.pop_front() {
            out.push(self.output_picture(&p));
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        self.orders.clear();
        let mut out = Vec::new();
        while let Some(p) = self.pending.pop_front() {
            out.push(self.output_picture(&p));
        }
        if !self.low_delay {
            if let Some(n) = self.next.take() {
                out.push(self.output_picture(&n));
            }
        }
        Ok(out)
    }

    fn field_orders(&self) -> Vec<FieldOrder> {
        self.orders.clone()
    }

    fn reset(&mut self) -> bool {
        self.orders.clear();
        self.last = None;
        self.next = None;
        self.pending.clear();
        self.pts.clear();
        true
    }
}
