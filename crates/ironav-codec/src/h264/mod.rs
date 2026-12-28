//! A software H.264 decoder (ITU-T H.264 / ISO 14496-10) for frame pictures, progressive and
//! MBAFF (macroblock-adaptive frame/field) interlaced: 8- and 10-bit 4:2:0, 4:2:2 and 4:4:4, and
//! monochrome. Field pictures (PAFF) are not decoded.
//!
//! Intra pictures (I slices, CAVLC and CABAC, 4x4 / 8x8 / 16x16 prediction, I_PCM, 8x8 transform,
//! scaling matrices, multiple slices, the loop filter), P slices and B slices (all partition sizes,
//! skip and direct modes, multiple reference frames, bi-prediction, weighted prediction) are decoded
//! with CAVLC and CABAC, with reference picture marking and output reordering. The MBAFF parts
//! (macroblock pair neighbours, field macroblocks predicting from reference fields, direct
//! prediction between field and frame macroblocks, the mixed-edge loop filter) follow FFmpeg's
//! h264 decoder (LGPL-2.1-or-later), which they were checked against sample for sample.

pub(crate) mod bits;
pub(crate) mod cabac;
mod cavlc;
mod deblock;
mod dpb;
pub(crate) use dpb::Dpb;
pub(crate) mod enc;
mod idct;
mod inter;
mod intra;
mod mb;
#[cfg(target_arch = "aarch64")]
mod neon;
pub(crate) mod ps;
mod shared;
pub(crate) mod tables;

use bits::{split_annexb, unescape};
use crate::picture_workers::PictureWorkers;
use crate::plane_copy::{append_u16_window, append_u8_window, copy_u16_window, copy_u8_window};
pub use enc::H264Encoder;
use dpb::{DecodedPic, Pending, RefList};
use ironav_core::{ColorInfo, Decoder, Error, ErrorCode, FieldOrder, Frame, HdrMetadata, Packet, PixelFormat, Result, SharedFrame, SharedVideoFrame, VideoFrame};
use mb::{LevelScale, Picture, SliceDec, SliceParams};
use ps::{parse_pps, parse_slice_header, parse_sps, Pps, SliceHeader, SliceType, Sps};
use shared::{BufPool, Published, Publisher};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

pub struct H264Decoder {
    sps: Vec<Option<Sps>>,
    sps_arc: Vec<Option<Arc<Sps>>>,
    pps: Vec<Option<Pps>>,
    pps_arc: Vec<Option<(Arc<Pps>, Arc<LevelScale>)>>,
    cur: Option<Current>,
    dpb: Dpb,
    out: Vec<SharedFrame>,
    /// The caller has asked for shared frames, so reference pictures need not be copied out.
    share: bool,
    /// Pictures decoded at once, each on its own thread; 1 decodes on the caller's thread.
    threads: usize,
    /// Pictures being decoded on other threads, in decoding order.
    running: PictureWorkers<Option<Error>>,
    /// Pictures in output order, waiting for their decoding to finish.
    ready: VecDeque<Pending>,
    /// An error of a picture decoded on another thread, for the next call to return.
    failed: Option<Error>,
    /// The field order of each frame in `out`, and of those the last call returned.
    out_orders: Vec<FieldOrder>,
    last_orders: Vec<FieldOrder>,
    /// The colour description of the sequence parameter set the latest picture used.
    color: Option<ColorInfo>,
    /// HDR metadata from the SEI messages seen so far.
    hdr: HdrMetadata,
    /// Shared buffer pool for decoded planes, collocated MV grids, work metadata, and output planes.
    bufs: Arc<BufPool>,
}

struct Current {
    /// The picture being decoded, on this thread.
    pic: Option<Picture>,
    /// The slices to decode on another thread.
    slices: Vec<SliceJob>,
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    scale: Arc<LevelScale>,
    hdr: SliceHeader,
    pts: i64,
    /// Order counts of the top and bottom fields.
    poc: [i32; 2],
    mbs_done: usize,
}

struct SliceJob {
    rbsp: Vec<u8>,
    hdr: SliceHeader,
    refs: [RefList; 2],
}

/// Direct-into-`Published` progressive row publisher: slice decoding writes directly into
/// `Publisher`'s unpublished plane tail, deblocking runs in place one MB row behind, rows are
/// published immediately for waiting frames, and output bytes are packed row-by-row while L2-hot.
pub(super) struct RowPub {
    out: Publisher,
    bd: u32,
    is_ref: bool,
    zero_copy: bool,
    decoded: usize,
    filtered: usize,
    active_rows: usize,
    row_counts: Vec<u16>,
    out_planes: Option<Vec<Vec<u8>>>,
}

impl RowPub {
    fn new(out: Publisher, bd: u32, is_ref: bool) -> Self {
        let pic = out.pic();
        let mb_h = pic.mb_h;
        let [cl, cr, ct, _cb] = pic.crop;
        let zero_copy = !is_ref && out.is_u8() && cl == 0 && cr == 0 && ct == 0 && pic.cf != 0;
        // a shared reference picture is its own output, made when it is emitted
        let shared = is_ref && pic.shares_planes();
        let mut rp = RowPub { out, bd, is_ref, zero_copy, decoded: 0, filtered: 0, active_rows: 0, row_counts: vec![0; mb_h], out_planes: None };
        if !zero_copy && !shared {
            rp.prepare_output();
        }
        rp
    }

    #[inline(always)]
    pub(super) fn is_u8(&self) -> bool {
        self.out.is_u8()
    }

    #[inline(always)]
    pub(super) fn note_mb(&mut self, mby: usize) {
        if let Some(c) = self.row_counts.get_mut(mby) {
            *c += 1;
            if mby + 1 > self.active_rows {
                self.active_rows = mby + 1;
            }
        }
    }

    fn prepare_output(&mut self) {
        let pic = self.out.pic();
        let [cl, cr, ct, cb] = pic.crop;
        let (w, h) = (pic.mb_w * 16 - cl - cr, pic.mb_h * 16 - ct - cb);
        let c422 = pic.cf == 2;
        let c444 = pic.cf == 3;
        let (cw, ch) = (if c444 { w } else { w.div_ceil(2) }, if c422 || c444 { h } else { h.div_ceil(2) });
        let wide = pic.bit_depth > 8;
        let gray = pic.cf == 0 && !wide;
        let ch_mb = if c422 || c444 { 16 } else { 8 };
        let y_cap = if !wide { (pic.mb_w * 16 * pic.mb_h * 16).max(w * h) } else { (w * h) << 1 };
        let c_cap = if !wide { (pic.mb_w * pic.cw * pic.mb_h * ch_mb).max(cw * ch) } else { (cw * ch) << 1 };
        let mut planes = Vec::with_capacity(if gray { 1 } else { 3 });
        planes.push(pic.planes.take(y_cap));
        if !gray {
            planes.push(pic.planes.take(c_cap));
            planes.push(pic.planes.take(c_cap));
        }
        self.out_planes = Some(planes);
    }

    fn pack_rows(&mut self, from_mb: usize, to_mb: usize) {
        let Some(planes) = self.out_planes.as_mut() else {
            return;
        };
        if to_mb <= from_mb {
            return;
        }
        let pic = self.out.pic();
        let [cl, cr, ct, cb] = pic.crop;
        let (w, h) = (pic.mb_w * 16 - cl - cr, pic.mb_h * 16 - ct - cb);
        let wide = pic.bit_depth > 8;
        let is_u8 = self.out.is_u8();
        let y0 = (from_mb * 16).max(ct);
        let y1 = (to_mb * 16).min(ct + h);
        if y0 < y1 {
            if is_u8 {
                append_u8_window(&mut planes[0], self.out.published_plane8(0), pic.mb_w * 16, (cl, y0), (w, y1 - y0));
            } else {
                append_u16_window(&mut planes[0], self.out.published_plane(0), pic.mb_w * 16, (cl, y0), (w, y1 - y0), wide);
            }
        }
        let gray = pic.cf == 0 && !wide;
        if !gray {
            let c422 = pic.cf == 2;
            let c444 = pic.cf == 3;
            let (cw, ch) = (if c444 { w } else { w.div_ceil(2) }, if c422 || c444 { h } else { h.div_ceil(2) });
            let ch_mb = if c422 || c444 { 16 } else { 8 };
            let (cx, cy_ct) = (if c444 { cl } else { cl / 2 }, if c422 || c444 { ct } else { ct / 2 });
            let cy0 = (from_mb * ch_mb).max(cy_ct);
            let cy1 = (to_mb * ch_mb).min(cy_ct + ch);
            if cy0 < cy1 {
                let cs = pic.mb_w * pic.cw;
                if is_u8 {
                    for pl in 1..3 {
                        append_u8_window(&mut planes[pl], self.out.published_plane8(pl), cs, (cx, cy0), (cw, cy1 - cy0));
                    }
                } else {
                    for pl in 1..3 {
                        append_u16_window(&mut planes[pl], self.out.published_plane(pl), cs, (cx, cy0), (cw, cy1 - cy0), wide);
                    }
                }
            }
        }
    }

    fn take_output_frame(&mut self) -> Option<VideoFrame> {
        let planes = self.out_planes.take()?;
        let pic = self.out.pic();
        let [cl, cr, ct, cb] = pic.crop;
        let (w, h) = (pic.mb_w * 16 - cl - cr, pic.mb_h * 16 - ct - cb);
        let c422 = pic.cf == 2;
        let c444 = pic.cf == 3;
        let wide = pic.bit_depth > 8;
        let gray = pic.cf == 0 && !wide;
        let pix_fmt = match (c422, wide) {
            _ if gray => PixelFormat::Gray8,
            _ if c444 && wide => PixelFormat::Yuv444p10,
            _ if c444 => PixelFormat::Yuv444p,
            (true, true) => PixelFormat::Yuv422p10,
            (true, false) => PixelFormat::Yuv422p,
            (false, true) => PixelFormat::Yuv420p10,
            (false, false) => PixelFormat::Yuv420p,
        };
        Some(VideoFrame { width: w as u32, height: h as u32, pix_fmt, pts: 0, planes })
    }

    #[inline(always)]
    pub(super) fn rows(&self) -> usize {
        self.out.rows()
    }

    #[inline(always)]
    pub(super) fn plane_tail_ref(&self, pl: usize) -> &[u16] {
        self.out.plane_tail_ref(pl)
    }

    #[inline(always)]
    pub(super) fn plane_tail(&mut self, pl: usize) -> &mut [u16] {
        self.out.plane_tail(pl)
    }

    #[inline(always)]
    pub(super) fn plane8_tail_ref(&self, pl: usize) -> &[u8] {
        self.out.plane8_tail_ref(pl)
    }

    #[inline(always)]
    pub(super) fn plane8_tail(&mut self, pl: usize) -> &mut [u8] {
        self.out.plane8_tail(pl)
    }

    pub(super) fn advance(&mut self, pic: &Picture) {
        let w = pic.mb_w as u16;
        while self.decoded < pic.mb_h && self.row_counts[self.decoded] == w {
            self.decoded += 1;
        }
        // Filter row r once row r + 1 is decoded (so intra prediction sees unfiltered row r);
        // publish row r once row r + 1 is filtered too.
        if self.decoded > self.filtered + 1 {
            let row0 = self.out.rows();
            if self.out.is_u8() {
                let mut tails = self.out.plane8_tails();
                deblock::deblock_rows_on_u8(&mut tails, row0, &pic.mbs, pic.ring_mask, &pic.slices, (pic.mb_w, pic.cf, pic.ch), self.filtered..self.decoded - 1);
            } else {
                let mut tails = self.out.plane_tails();
                deblock::deblock_rows_on(&mut tails, row0, &pic.mbs, pic.ring_mask, &pic.slices, (pic.mb_w, pic.cf, pic.ch), self.bd, self.filtered..self.decoded - 1);
            }
            self.filtered = self.decoded - 1;
            let new_done = self.filtered - 1;
            if self.is_ref {
                self.out.publish_direct_ring(&pic.mbs, pic.ring_mask, new_done);
            } else {
                self.out.advance_non_ref(new_done);
            }
            self.pack_rows(row0, self.out.rows());
        }
    }

    fn finish(mut self, pic: &Picture) {
        let h = pic.mb_h;
        let row0 = self.out.rows();
        let filter_end = if pic.ring_mask != 0 { self.active_rows.min(h) } else { h };
        if self.filtered < filter_end {
            if self.out.is_u8() {
                let mut tails = self.out.plane8_tails();
                deblock::deblock_rows_on_u8(&mut tails, row0, &pic.mbs, pic.ring_mask, &pic.slices, (pic.mb_w, pic.cf, pic.ch), self.filtered..filter_end);
            } else {
                let mut tails = self.out.plane_tails();
                deblock::deblock_rows_on(&mut tails, row0, &pic.mbs, pic.ring_mask, &pic.slices, (pic.mb_w, pic.cf, pic.ch), self.bd, self.filtered..filter_end);
            }
        }
        if self.is_ref {
            // Advance local cursor to pack final rows and store `frame` before signaling `is_complete`,
            // eliminating any race with `emit_ready` while still keeping dependent-frame latency < 3 us.
            self.out.advance_non_ref(h);
            self.pack_rows(row0, h);
            if let Some(frame) = self.take_output_frame() {
                *self.out.pic().frame.lock().unwrap_or_else(PoisonError::into_inner) = Some(frame);
            }
            // Reset cursor to `row0` so `publish_remaining_ref_ring` packs ColMb for `row0..h` and marks `h`.
            self.out.publish_remaining_ref_ring(&pic.mbs, pic.ring_mask, row0, self.active_rows, h);
        } else if self.zero_copy {
            let pic = self.out.pic();
            let [cl, cr, ct, cb] = pic.crop;
            let (w, h) = (pic.mb_w * 16 - cl - cr, pic.mb_h * 16 - ct - cb);
            let c422 = pic.cf == 2;
            let c444 = pic.cf == 3;
            let (cw, ch) = (if c444 { w } else { w.div_ceil(2) }, if c422 || c444 { h } else { h.div_ceil(2) });
            let pix_fmt = if c444 {
                PixelFormat::Yuv444p
            } else if c422 {
                PixelFormat::Yuv422p
            } else {
                PixelFormat::Yuv420p
            };
            // SAFETY: `!self.is_ref` and `mark_complete()` has not been called yet, so zero other
            // threads can access `planes8`.
            let [mut y, mut u, mut v] = unsafe { self.out.take_planes8_zero_copy() };
            y.truncate(w * h);
            u.truncate(cw * ch);
            v.truncate(cw * ch);
            let frame = VideoFrame { width: w as u32, height: h as u32, pix_fmt, pts: 0, planes: vec![y, u, v] };
            *self.out.pic().frame.lock().unwrap_or_else(PoisonError::into_inner) = Some(frame);
            self.out.mark_complete();
        } else {
            self.out.advance_non_ref(h);
            self.pack_rows(row0, h);
            if let Some(frame) = self.take_output_frame() {
                *self.out.pic().frame.lock().unwrap_or_else(PoisonError::into_inner) = Some(frame);
            }
            self.out.mark_complete();
        }
    }
}

/// The pixel work of a picture on another thread: allocates/resets work metadata on the worker
/// thread, decodes slices, deblocks row-by-row, publishes rows as they finish, and packs output
/// planes while L2-hot.
#[allow(clippy::too_many_arguments)]
fn decode_picture(sps: Arc<Sps>, pps: Arc<Pps>, scale: Arc<LevelScale>, slices: Vec<SliceJob>, poc: [i32; 2], is_ref: bool, out: Publisher, pool: Arc<BufPool>) -> Option<Error> {
    let (mb_w, mb_h, cf, bd) = (sps.mb_width, sps.mb_height, sps.chroma_format_idc as u8, sps.bit_depth_luma);
    let mut err = None;

    if !sps.mb_adaptive_frame_field {
        // Progressive zero-copy fast path: decode & deblock directly in `Published::planes8`/`planes`,
        // using a 4-row L2-resident `MbInfo` ring for single-slice pictures (153 KB vs 2.61 MB at 1080p).
        let use_ring = slices.len() == 1 && slices[0].hdr.first_mb == 0 && mb_h > 4;
        let (mbs, ring_mask) = if use_ring { (pool.take_work_mbs(4 * mb_w), 3) } else { (pool.take_work_mbs(mb_w * mb_h), 0) };
        let mut pic = Picture::metadata_ring(mb_w, mb_h, cf, mbs, ring_mask);
        let mut row_pub = RowPub::new(out, bd, is_ref);
        for s in &slices {
            let hdr = &s.hdr;
            pic.slices.push(SliceParams { disable_deblocking: hdr.disable_deblocking, alpha_offset: hdr.alpha_offset, beta_offset: hdr.beta_offset, chroma_qp_offset: pps.chroma_qp_offset });
            let id = pic.slices.len() as u16;
            let r = SliceDec::new(&sps, &pps, hdr, &mut pic, &scale, id, &s.rbsp, &s.refs, poc, Some(&mut row_pub)).and_then(|mut d| d.decode());
            if let Err(e) = r {
                err.get_or_insert(e);
            }
        }
        row_pub.finish(&pic);
        pool.give_work_mbs(pic.mbs);
        return err;
    }

    let mbs = pool.take_work_mbs(mb_w * mb_h);

    // MBAFF path: decode into pooled work planes and publish MB-pair rows to `Published`.
    let ch = if cf >= 2 { 16 } else { 8 };
    let cw = if cf == 3 { 16 } else { 8 };
    let grey = 1u16 << (bd - 1);
    let lens = [mb_w * mb_h * 256, mb_w * mb_h * cw * ch, mb_w * mb_h * cw * ch];
    let planes = pool.take_work_planes(lens, grey, cf);
    let mut pic = Picture::from_parts(mb_w, mb_h, cf, planes, mbs, true);
    let mut decoded = 0usize;
    let mut filtered = 0usize;
    let mut out = out;
    for s in &slices {
        let hdr = &s.hdr;
        pic.slices.push(SliceParams { disable_deblocking: hdr.disable_deblocking, alpha_offset: hdr.alpha_offset, beta_offset: hdr.beta_offset, chroma_qp_offset: pps.chroma_qp_offset });
        let id = pic.slices.len() as u16;
        let r = SliceDec::new(&sps, &pps, hdr, &mut pic, &scale, id, &s.rbsp, &s.refs, poc, None).and_then(|mut d| d.decode());
        if let Err(e) = r {
            err.get_or_insert(e);
        }
        let w = pic.mb_w;
        while decoded < pic.mb_h && pic.mbs[decoded * w..][..w].iter().all(|m| m.slice != 0) {
            decoded += 1;
        }
        let dec_even = decoded & !1;
        if dec_even > filtered + 2 {
            deblock::deblock_rows(&mut pic, bd, filtered..dec_even - 2);
            filtered = dec_even - 2;
            out.publish_copy(&pic, filtered - 2);
        }
    }
    deblock::deblock_rows(&mut pic, bd, filtered..mb_h);
    out.publish_copy(&pic, mb_h);
    let shared = out.pic();
    let frame = output(shared, [&pic.planes[0][..], &pic.planes[1], &pic.planes[2]]);
    *shared.frame.lock().unwrap_or_else(PoisonError::into_inner) = Some(frame);
    pool.give_work_planes(pic.planes);
    pool.give_work_mbs(pic.mbs);
    err
}

/// The output frame of a picture whose samples are `planes`.
fn output(pic: &DecodedPic, planes: [&[u16]; 3]) -> VideoFrame {
    let [cl, cr, ct, cb] = pic.crop;
    let (w, h) = (pic.mb_w * 16 - cl - cr, pic.mb_h * 16 - ct - cb);
    let c422 = pic.cf == 2;
    let c444 = pic.cf == 3;
    let (cw, ch) = (if c444 { w } else { w.div_ceil(2) }, if c422 || c444 { h } else { h.div_ceil(2) });
    let wide = pic.bit_depth > 8;
    let gray = pic.cf == 0 && !wide;
    let copy = |src: &[u16], stride: usize, at: (usize, usize), (w, h): (usize, usize)| {
        copy_u16_window(pic.planes.take((w * h) << usize::from(wide)), src, stride, at, (w, h), wide)
    };
    let mut out = vec![copy(planes[0], pic.mb_w * 16, (cl, ct), (w, h))];
    let cs = pic.mb_w * pic.cw;
    let (cx, cy) = (if c444 { cl } else { cl / 2 }, if c422 || c444 { ct } else { ct / 2 });
    for pl in 1..if gray { 1 } else { 3 } {
        out.push(copy(planes[pl], cs, (cx, cy), (cw, ch)));
    }
    let pix_fmt = match (c422, wide) {
        _ if gray => PixelFormat::Gray8,
        _ if c444 && wide => PixelFormat::Yuv444p10,
        _ if c444 => PixelFormat::Yuv444p,
        (true, true) => PixelFormat::Yuv422p10,
        (true, false) => PixelFormat::Yuv422p,
        (false, true) => PixelFormat::Yuv420p10,
        (false, false) => PixelFormat::Yuv420p,
    };
    VideoFrame { width: w as u32, height: h as u32, pix_fmt, pts: 0, planes: out }
}

/// The output frame of an 8-bit picture stored in native `u8` planes.
fn output_u8(pic: &DecodedPic, planes: [&[u8]; 3]) -> VideoFrame {
    let [cl, cr, ct, cb] = pic.crop;
    let (w, h) = (pic.mb_w * 16 - cl - cr, pic.mb_h * 16 - ct - cb);
    let c422 = pic.cf == 2;
    let c444 = pic.cf == 3;
    let (cw, ch) = (if c444 { w } else { w.div_ceil(2) }, if c422 || c444 { h } else { h.div_ceil(2) });
    let gray = pic.cf == 0;
    let copy = |src: &[u8], stride: usize, at: (usize, usize), (w, h): (usize, usize)| {
        copy_u8_window(pic.planes.take(w * h), src, stride, at, (w, h))
    };
    let mut out = vec![copy(planes[0], pic.mb_w * 16, (cl, ct), (w, h))];
    let cs = pic.mb_w * pic.cw;
    let (cx, cy) = (if c444 { cl } else { cl / 2 }, if c422 || c444 { ct } else { ct / 2 });
    for pl in 1..if gray { 1 } else { 3 } {
        out.push(copy(planes[pl], cs, (cx, cy), (cw, ch)));
    }
    let pix_fmt = if gray {
        PixelFormat::Gray8
    } else if c444 {
        PixelFormat::Yuv444p
    } else if c422 {
        PixelFormat::Yuv422p
    } else {
        PixelFormat::Yuv420p
    };
    VideoFrame { width: w as u32, height: h as u32, pix_fmt, pts: 0, planes: out }
}

fn unsupported(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, msg.to_string())
}

/// Pictures decoded at once by default, at most. They wait for rows of each other, so fewer than there
/// are cores leaves cores idle; each one more holds one more picture's memory.
const MAX_THREADS: usize = 24;

impl H264Decoder {
    /// Decodes up to as many pictures at once as there are cores, at most 24. Pictures then come
    /// out a few calls later than with one thread.
    pub fn new() -> Self {
        Self::with_threads(std::thread::available_parallelism().map_or(1, |n| n.get()).min(MAX_THREADS))
    }

    /// Decodes up to `n` pictures at once, each on its own thread; 1 decodes on the caller's thread.
    pub fn with_threads(n: usize) -> Self {
        let n = n.max(1);
        H264Decoder {
            sps: vec![None; 32],
            sps_arc: vec![None; 32],
            pps: vec![None; 256],
            pps_arc: vec![None; 256],
            cur: None,
            dpb: Dpb::default(),
            out: Vec::new(),
            share: false,
            threads: n,
            running: PictureWorkers::new(n, "h264", None),
            ready: VecDeque::new(),
            failed: None,
            out_orders: Vec::new(),
            last_orders: Vec::new(),
            color: None,
            hdr: HdrMetadata::default(),
            bufs: Arc::new(BufPool::default()),
        }
    }

    /// For live sources: when the stream does not declare how deep its reordering goes (VUI
    /// `num_reorder_frames`), pictures are output at once, and the depth grows only when a picture
    /// turns up that should have been shown earlier (that one is not output). Otherwise, as
    /// `with_threads(1)`: on the caller's thread, so that no picture waits for others.
    pub fn low_delay() -> Self {
        let mut d = Self::with_threads(1);
        d.dpb.low_delay = true;
        d
    }

    /// Pictures low-delay mode left out because they came after a later one.
    pub fn late_pictures(&self) -> u64 {
        self.dpb.late
    }

    /// Whether a slice starts a new picture (7.4.1.2.4, for frame pictures).
    fn new_picture(prev: &SliceHeader, h: &SliceHeader) -> bool {
        prev.frame_num != h.frame_num
            || prev.pps_id != h.pps_id
            || (prev.nal_ref_idc == 0) != (h.nal_ref_idc == 0)
            || prev.idr != h.idr
            || (h.idr && prev.idr_pic_id != h.idr_pic_id)
            || prev.poc_lsb != h.poc_lsb
            || prev.delta_poc_bottom != h.delta_poc_bottom
            || prev.delta_poc != h.delta_poc
    }

    fn emit(&mut self, p: Pending) {
        let pic = &p.pic;
        let frame = pic.frame.lock().unwrap_or_else(PoisonError::into_inner).take();
        self.out_orders.push(pic.order);
        if frame.is_none() && pic.shares_planes() {
            let (w, h) = (pic.mb_w * 16, pic.mb_h * 16 - pic.crop[3]);
            let (cw, ch, pix_fmt) = match pic.cf {
                1 => (w / 2, h.div_ceil(2), PixelFormat::Yuv420p),
                2 => (w / 2, h, PixelFormat::Yuv422p),
                _ => (w, h, PixelFormat::Yuv444p),
            };
            let source: Arc<dyn ironav_core::PlaneSource> = p.pic;
            let frame = SharedVideoFrame::new(w as u32, h as u32, pix_fmt, p.pts, source, vec![0..w * h, 0..cw * ch, 0..cw * ch]);
            self.out.push(SharedFrame::Video(frame));
            return;
        }
        let mut frame = frame.unwrap_or_else(|| {
            if pic.data.is_u8() {
                output_u8(pic, [0, 1, 2].map(|pl| pic.data.plane8(pl, pic.mb_h)))
            } else {
                output(pic, [0, 1, 2].map(|pl| pic.data.plane(pl, pic.mb_h)))
            }
        });
        frame.pts = p.pts;
        self.dpb.release(p.pic);
        self.out.push(SharedFrame::Video(SharedVideoFrame::with_recycler(frame, self.bufs.planes.clone())));
    }

    fn finish_picture(&mut self) {
        let Some(mut c) = self.cur.take() else { return };
        let (mb_w, mb_h, cf, bd, crop) = (c.sps.mb_width, c.sps.mb_height, c.sps.chroma_format_idc as u8, c.sps.bit_depth_luma, c.sps.crop);
        let id = self.dpb.new_id();
        // memory_management_control_operation 5 makes the picture's order count 0 (8.2.1): its
        // frame order count is the lesser of its fields', which is subtracted from both
        let mmco5 = c.hdr.nal_ref_idc != 0 && c.hdr.marking.adaptive && c.hdr.marking.ops.iter().any(|o| o.0 == 5);
        let frame_poc = c.poc[0].min(c.poc[1]);
        let field_poc = if mmco5 { c.poc.map(|p| p - frame_poc) } else { c.poc };
        let poc = if mmco5 { 0 } else { frame_poc };
        // a stream that allows interlaced pictures says so in its sequence parameters; the order of the
        // fields is the order of their counts (a picture whose counts are equal does not say)
        let order = match (c.sps.frame_mbs_only, c.poc[0].cmp(&c.poc[1])) {
            (true, _) => FieldOrder::Progressive,
            (false, std::cmp::Ordering::Less) => FieldOrder::TopFirst,
            (false, std::cmp::Ordering::Greater) => FieldOrder::BottomFirst,
            (false, std::cmp::Ordering::Equal) => FieldOrder::Interlaced,
        };
        let bufs = self.bufs.clone();
        let share = self.share;
        let decoded = |data| DecodedPic {
            data,
            frame: Mutex::new(None),
            planes: bufs.planes.clone(),
            mb_w,
            mb_h,
            cf,
            cw: if cf == 3 { 16 } else { 8 },
            poc,
            field_poc,
            id,
            crop,
            bit_depth: bd,
            order,
            share,
        };
        let pic = match c.pic.take() {
            Some(mut p) => {
                deblock::deblock_picture(&mut p, bd);
                let published = Published::from_decoded(&self.bufs, p.planes, &p.mbs, mb_w, mb_h);
                self.bufs.give_work_mbs(p.mbs);
                Arc::new(decoded(published))
            }
            None => {
                while self.running.len() >= self.threads {
                    self.join_oldest();
                }
                let is_ref = c.hdr.nal_ref_idc != 0;
                let published = Published::alloc(&self.bufs, mb_w, mb_h, cf, bd, is_ref);
                let (pic, out) = Publisher::new(decoded(published));
                let (sps, pps, scale, slices, poc, pool) = (c.sps.clone(), c.pps.clone(), c.scale.clone(), std::mem::take(&mut c.slices), c.poc, self.bufs.clone());
                if let Err(e) = self.running.start(move || decode_picture(sps, pps, scale, slices, poc, is_ref, out, pool)) {
                    self.failed.get_or_insert(Error::new(ErrorCode::Internal, format!("could not start an H.264 decoding thread: {e}")));
                }
                pic
            }
        };
        let ready = self.dpb.finish(&c.sps, &c.hdr, pic, c.pts);
        self.ready.extend(ready);
        self.emit_ready(false);
    }

    /// Waits for the oldest picture decoded on another thread and keeps its error.
    fn join_oldest(&mut self) {
        let Some(result) = self.running.join_oldest() else { return };
        match result {
            Ok(err) => {
                if let Some(e) = err {
                    self.failed.get_or_insert(e);
                }
            }
            Err(()) => {
                self.failed.get_or_insert(Error::new(ErrorCode::Internal, "an H.264 decoding thread panicked"));
            }
        }
    }

    /// Outputs the pictures due whose decoding has finished, or all of them, waiting for them.
    fn emit_ready(&mut self, wait: bool) {
        while let Some(p) = self.ready.front() {
            if !wait && !p.pic.data.is_complete() {
                break;
            }
            let p = self.ready.pop_front().unwrap();
            self.emit(p);
        }
    }

    fn slice(&mut self, nal_type: u8, nal_ref_idc: u32, rbsp: Vec<u8>, pts: i64) -> Result<()> {
        let hdr = parse_slice_header(&rbsp, nal_type, nal_ref_idc, &self.sps, &self.pps)?;
        if hdr.redundant_pic_cnt > 0 {
            return Ok(());
        }
        let sps_id = self.pps[hdr.pps_id as usize].as_ref().map(|p| p.sps_id as usize).unwrap_or(0);
        let sps = self.sps[sps_id].as_ref().ok_or_else(|| Error::invalid_input("H.264 slice has no sequence parameter set"))?;
        if sps.chroma_format_idc > 3 || sps.bit_depth_luma != sps.bit_depth_chroma || !(8..=10).contains(&sps.bit_depth_luma) {
            return Err(unsupported("this H.264 decoder handles monochrome, 4:2:0, 4:2:2 and 4:4:4 video with 8 or 10 bits per sample only"));
        }
        let starts_new = match &self.cur {
            Some(c) => Self::new_picture(&c.hdr, &hdr),
            None => true,
        };
        if starts_new {
            self.finish_picture();
            let sps = self.sps_arc[sps_id].as_ref().unwrap().clone();
            let (pps, scale) = self.pps_arc[hdr.pps_id as usize].as_ref().unwrap().clone();
            let poc = self.dpb.compute_poc(&sps, &hdr);
            self.color = sps.color;
            let pic = (self.threads == 1).then(|| {
                let (mb_w, mb_h, cf, bd) = (sps.mb_width, sps.mb_height, sps.chroma_format_idc as u8, sps.bit_depth_luma);
                let ch = if cf >= 2 { 16 } else { 8 };
                let cw = if cf == 3 { 16 } else { 8 };
                let grey = 1u16 << (bd - 1);
                let lens = [mb_w * mb_h * 256, mb_w * mb_h * cw * ch, mb_w * mb_h * cw * ch];
                let planes = self.bufs.take_work_planes(lens, grey, cf);
                let mbs = self.bufs.take_work_mbs(mb_w * mb_h);
                Picture::from_parts(mb_w, mb_h, cf, planes, mbs, sps.mb_adaptive_frame_field)
            });
            self.cur = Some(Current { pic, slices: Vec::new(), sps, pps, scale, hdr: hdr.clone(), pts, poc, mbs_done: 0 });
        }
        let cur = self.cur.as_mut().unwrap();
        let refs: [RefList; 2] = if hdr.slice_type == SliceType::I { [Vec::new(), Vec::new()] } else { self.dpb.ref_lists(&cur.sps, &hdr, cur.poc[0].min(cur.poc[1]))? };
        let Some(pic) = cur.pic.as_mut() else {
            cur.slices.push(SliceJob { rbsp, hdr: hdr.clone(), refs });
            cur.hdr = hdr;
            return Ok(());
        };
        pic.slices.push(SliceParams { disable_deblocking: hdr.disable_deblocking, alpha_offset: hdr.alpha_offset, beta_offset: hdr.beta_offset, chroma_qp_offset: cur.pps.chroma_qp_offset });
        let id = pic.slices.len() as u16;
        let mut dec = SliceDec::new(&cur.sps, &cur.pps, &hdr, pic, &cur.scale, id, &rbsp, &refs, cur.poc, None)?;
        let r = dec.decode();
        cur.mbs_done = pic.mbs.iter().filter(|m| m.slice != 0).count();
        cur.hdr = hdr;
        r
    }
}

impl Default for H264Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Decoder {
    /// Decodes a packet's pictures; those ready for output are returned.
    fn decode_frames(&mut self, packet: &Packet) -> Result<Vec<SharedFrame>> {
        let mut err = None;
        for nal in split_annexb(&packet.data) {
            if nal.is_empty() {
                continue;
            }
            let (ref_idc, ty) = (((nal[0] >> 5) & 3) as u32, nal[0] & 31);
            let rbsp = unescape(&nal[1..]);
            let r = match ty {
                7 => parse_sps(&rbsp).map(|s| {
                    let id = s.id as usize;
                    self.sps_arc[id] = Some(Arc::new(s.clone()));
                    self.sps[id] = Some(s);
                }),
                8 => parse_pps(&rbsp, &self.sps).map(|p| {
                    let id = p.id as usize;
                    let scale = Arc::new(LevelScale::new(&p));
                    self.pps_arc[id] = Some((Arc::new(p.clone()), scale));
                    self.pps[id] = Some(p);
                }),
                6 => {
                    crate::hdr::parse_sei(&rbsp, &mut self.hdr);
                    Ok(())
                }
                1 | 5 => self.slice(ty, ref_idc, rbsp, packet.pts),
                _ => Ok(()),
            };
            if let Err(e) = r {
                err = Some(e);
                break;
            }
        }
        // a packet holds whole access units, so a complete picture is ready now (decoding on other
        // threads, the picture starts when the next one does)
        if let Some(c) = &self.cur {
            if c.pic.as_ref().is_some_and(|p| c.mbs_done == p.mb_w * p.mb_h) {
                self.finish_picture();
            }
        }
        while self.running.oldest_is_finished() {
            self.join_oldest();
        }
        self.emit_ready(false);
        if let Some(e) = err.or_else(|| self.failed.take()) {
            return Err(e);
        }
        self.last_orders = std::mem::take(&mut self.out_orders);
        Ok(std::mem::take(&mut self.out))
    }

    /// Decodes and outputs every picture still held.
    fn flush_frames(&mut self) -> Result<Vec<SharedFrame>> {
        self.finish_picture();
        while !self.running.is_empty() {
            self.join_oldest();
        }
        let ready = self.dpb.drain_all();
        self.ready.extend(ready);
        self.emit_ready(true);
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        self.last_orders = std::mem::take(&mut self.out_orders);
        Ok(std::mem::take(&mut self.out))
    }
}

impl Decoder for H264Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        Ok(self.decode_frames(packet)?.into_iter().map(Frame::from).collect())
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        Ok(self.flush_frames()?.into_iter().map(Frame::from).collect())
    }

    fn decode_shared(&mut self, packet: &Packet) -> Result<Vec<SharedFrame>> {
        self.share = true;
        self.decode_frames(packet)
    }

    fn flush_shared(&mut self) -> Result<Vec<SharedFrame>> {
        self.share = true;
        self.flush_frames()
    }

    fn reset(&mut self) -> bool {
        // the pictures decoding on other threads are dropped once they finish
        self.cur = None;
        while !self.running.is_empty() {
            self.join_oldest();
        }
        self.ready.clear();
        self.out.clear();
        self.out_orders.clear();
        self.failed = None;
        self.dpb.reset();
        self.last_orders.clear();
        true
    }

    fn field_orders(&self) -> Vec<FieldOrder> {
        self.last_orders.clone()
    }

    fn hdr_metadata(&self) -> Option<HdrMetadata> {
        Some(self.hdr).filter(|h| !h.is_empty())
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.color
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            self.bufs.planes.give(v.planes);
        }
    }
}
