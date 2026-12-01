//! The VC-1 decoder for the Simple and Main profiles (WMV3), progressive pictures: I, P and B
//! pictures with the motion compensation, the in-loop filter and the overlap smoothing of those
//! profiles. A translation of FFmpeg's `vc1.c`, `vc1dec.c`, `vc1_block.c`, `vc1_pred.c`,
//! `vc1_mc.c` and `vc1_loopfilter.c` (LGPL-2.1 or later; Copyright (c) 2006-2011 Konstantin
//! Shishkov, Mashiat Sarker Shakkhar, Anonymous, Alex Beregszaszi, Michael Niedermayer).
//!
//! The decoder is bit-exact with FFmpeg's decode of the same stream, with two structural changes
//! that do not change the output. The macroblock layer writes the intra blocks of a picture into
//! a per-macroblock store, and the picture is put (clamped) once every block has had its overlap
//! smoothing, instead of through FFmpeg's ring of delayed puts; and the two in-loop filter passes
//! run over the whole picture (all horizontal edges, then all vertical edges, in raster order of
//! macroblocks), which is the order FFmpeg's scheduled filters produce.
//!
//! Stage 1 covers: Simple and Main profile sequence headers with `RES_FASTTX` set (the only
//! transform FFmpeg's VC-1 path implements exactly), progressive frames (no field or frame
//! interlacing, no Advanced profile, no sprites, no intra X8), 8-bit 4:2:0 output. Anything else
//! is reported as an error.

mod block;
pub(crate) mod dsp;
mod header;
mod inter;
mod loopfilter;
mod tables;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::Arc;

use crate::mpeg4::bits::Bits;
use ironav_core::{Decoder, Error, ErrorCode, Frame, Packet, PixelFormat, Result, VideoFrame};

use header::*;
use tables::WMV1_SCANTABLE;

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
        }
    }
}

/// A decoded picture: the planes at macroblock-aligned size, and the motion vectors of its 4x4
/// blocks in the flat grid of the macroblock layer (`motion_val[0]` is the forward vector,
/// `motion_val[1]` the vector a later B picture takes as its co-located one).
pub(super) struct Picture {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub mv: [Vec<[i16; 2]>; 2],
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
    /// The presentation times of the decoded pictures that are not output yet. A picture is output
    /// with the least of them: the packets of a stream with B pictures come in decode order, and
    /// this gives each output picture its place in presentation order (FFmpeg's guess when the
    /// packets carry no presentation time of their own).
    pts: BinaryHeap<Reverse<i64>>,
}

fn unsupported(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, format!("VC-1: {msg}"))
}

impl Vc1Decoder {
    /// Opens the decoder from the 4-byte sequence header (`extradata`) and the picture size.
    pub fn new(extradata: &[u8], width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::invalid_input("VC-1: zero picture size"));
        }
        let mb_w = (width as usize).div_ceil(16);
        let mb_h = (height as usize).div_ceil(16);
        let mut v = Vc1::new(mb_w, mb_h);
        if extradata.is_empty() {
            return Err(Error::invalid_input("VC-1: no sequence header"));
        }
        let mut br = Bits::new(extradata);
        decode_sequence_header(&mut v, &mut br)?;
        // ff_vc1_init_transposed_scantables: the scans of the transform path, transposed
        for i in 0..4 {
            for k in 0..64 {
                let x = WMV1_SCANTABLE[i][k] as usize;
                v.zz_8x8[i][k] = ((x >> 3) | ((x & 7) << 3)) as u8;
            }
        }
        if !v.res_fasttx {
            return Err(unsupported("RES_FASTTX 0 (the FFmpeg simple IDCT path) is not supported by this decoder"));
        }
        if v.profile > PROFILE_MAIN {
            return Err(unsupported("only the Simple and Main profiles are supported by this decoder"));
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

    /// Decodes one picture of the packet and returns the pictures it makes ready for output.
    fn decode_picture(&mut self, data: &[u8], pts: i64) -> Result<()> {
        let mut br = Bits::new(data);
        parse_frame_header(&mut self.v, &mut br)?;
        let pict = self.v.pict;
        if pict == Pict::B && !self.v.bi_type && (self.last.is_none() || self.next.is_none()) {
            return Ok(());
        }
        self.pts.push(Reverse(pts));
        let mv_len = self.mbs.blk_len();
        let mut cur = Picture {
            y: vec![0; self.v.mb_width * 16 * self.v.mb_height * 16],
            u: vec![0; self.v.mb_width * 8 * self.v.mb_height * 8],
            v: vec![0; self.v.mb_width * 8 * self.v.mb_height * 8],
            mv: [vec![[0; 2]; mv_len], vec![[0; 2]; mv_len]],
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
        // the intra blocks of an intra picture (a BI picture is a B picture here) are put with the
        // overlap range of their quantiser; the blocks of the inter pictures are always signed
        let put_signed = match pict {
            Pict::I => self.v.overlap && self.v.pq >= 9,
            Pict::B if self.v.bi_type => self.v.overlap && self.v.pq >= 9,
            _ => true,
        };
        {
            let mut ctx = Ctx {
                v: &mut self.v,
                br: &mut br,
                cur: &mut cur,
                last: last_ref,
                next: next_ref,
                m: &mut self.mbs,
                mb_x: 0,
                mb_y: 0,
                first_slice_line: true,
            };
            // the escape-3 lengths are read afresh in every picture (ff_vc1_decode_blocks)
            ctx.v.esc3_level_length = 0;
            match pict {
                Pict::I | Pict::BI => {
                    block::decode_i_blocks(&mut ctx)?;
                }
                Pict::P => block::decode_p_blocks(&mut ctx)?,
                Pict::B => {
                    if ctx.v.bi_type {
                        block::decode_i_blocks(&mut ctx)?;
                    } else {
                        block::decode_b_blocks(&mut ctx)?;
                    }
                }
            }
        }
        // the intra blocks are put, then the in-loop filter runs over the whole picture
        block::put_intra_blocks(&mut cur, &mut self.mbs, put_signed);
        if self.v.loop_filter {
            match pict {
                Pict::P => loopfilter::p_loop_filter(&mut cur, &self.mbs, &self.v),
                _ => loopfilter::i_loop_filter(&mut cur, &self.mbs, &self.v),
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
        if packet.data.is_empty() {
            return Ok(Vec::new());
        }
        self.decode_picture(&packet.data, packet.pts)?;
        let mut out = Vec::new();
        while let Some(p) = self.pending.pop_front() {
            let pts = self.next_pts();
            out.push(Frame::Video(self.picture_frame(&p, pts)));
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        let mut out = Vec::new();
        while let Some(p) = self.pending.pop_front() {
            let pts = self.next_pts();
            out.push(Frame::Video(self.picture_frame(&p, pts)));
        }
        if !self.low_delay {
            if let Some(n) = self.next.take() {
                let pts = self.next_pts();
                out.push(Frame::Video(self.picture_frame(&n, pts)));
            }
        }
        Ok(out)
    }

    fn reset(&mut self) -> bool {
        self.last = None;
        self.next = None;
        self.pending.clear();
        self.pts.clear();
        true
    }
}
