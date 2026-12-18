//! A software VP9 decoder.
//!
//! Handles profiles 0 to 3 (8, 10 and 12 bit output), every subsampling (4:2:0, 4:2:2, 4:4:0, 4:4:4),
//! tiles, segmentation, compound prediction, and superframes. Reference frames of a different size
//! than the frame being decoded (spatial resampling) are refused.

#![allow(dead_code)]

mod adapt;
mod block;
mod dec;
mod enc;
mod header;
mod intrapred;
mod itx;
mod lpf;
mod lpf_dsp;
mod mvs;
mod rac;
mod recon;
mod shared;
mod tables;

pub use enc::Vp9Encoder;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ironav_core::{ColorInfo, Decoder, Error, ErrorCode, Frame as OutFrame, Packet, PixelFormat, Result, VideoFrame};

use crate::picture_workers::PictureWorkers;
use crate::plane_copy::{append_u16_window, copy_u16_window, PlanePool};
use dec::*;
use header::*;
use rac::Rac;
use shared::{BufPool, Publisher, SharedPic};
use tables::*;

fn nolf_enabled() -> bool {
    static NOLF: OnceLock<bool> = OnceLock::new();
    *NOLF.get_or_init(|| std::env::var_os("IRONAV_VP9_NOLF").is_some())
}

fn err(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, msg.to_string())
}

fn bad(e: HeaderError) -> Error {
    match e {
        HeaderError::Invalid(m) => Error::new(ErrorCode::InvalidInput, m.to_string()),
        HeaderError::Unsupported(m) => err(m),
    }
}

fn vp9_pix_fmt(bpp: u32, ss_h: bool, ss_v: bool) -> Result<PixelFormat> {
    match (bpp, ss_h, ss_v) {
        (8, true, true) => Ok(PixelFormat::Yuv420p),
        (8, true, false) => Ok(PixelFormat::Yuv422p),
        (8, false, true) => Ok(PixelFormat::Yuv440p),
        (8, false, false) => Ok(PixelFormat::Yuv444p),
        (10, true, true) => Ok(PixelFormat::Yuv420p10),
        (10, true, false) => Ok(PixelFormat::Yuv422p10),
        (10, false, true) => Ok(PixelFormat::Yuv440p10),
        (10, false, false) => Ok(PixelFormat::Yuv444p10),
        (12, true, true) => Ok(PixelFormat::Yuv420p12),
        (12, true, false) => Ok(PixelFormat::Yuv422p12),
        (12, false, true) => Ok(PixelFormat::Yuv440p12),
        (12, false, false) => Ok(PixelFormat::Yuv444p12),
        _ => Err(err("VP9 pixel format has no output format")),
    }
}

struct Pending {
    pic: Arc<SharedPic>,
    pts: i64,
}

pub struct Vp9Decoder {
    st: HeaderState,
    refs: [Option<Arc<SharedPic>>; 8],
    last_pic: Option<Arc<SharedPic>>,
    segmap_ref: Option<Arc<SharedPic>>,
    prev_seg: (bool, bool),
    last_keyframe: bool,
    /// The colour of the latest key or intra-only frame, which is where VP9 states it.
    color: Option<ColorInfo>,
    out: Vec<OutFrame>,
    /// Maximum frames decoded in parallel (`1` decodes synchronously on the caller's thread).
    threads: usize,
    running: PictureWorkers<Option<Error>>,
    ready: VecDeque<Pending>,
    failed: Option<Error>,
    /// Picture buffers for synchronous tile-column forks.
    pool: Vec<Pic>,
    /// Shared buffer pool for frame-parallel `SharedPic`s and output planes.
    bufs: Arc<BufPool>,
}

impl Vp9Decoder {
    pub fn new() -> Self {
        Self::with_threads(thread_count().min(16))
    }

    pub fn with_threads(n: usize) -> Self {
        let n = n.max(1);
        Vp9Decoder {
            st: HeaderState::new(),
            refs: Default::default(),
            last_pic: None,
            segmap_ref: None,
            prev_seg: (false, false),
            last_keyframe: false,
            color: None,
            out: Vec::new(),
            threads: n,
            running: PictureWorkers::new(n, "vp9", None),
            ready: VecDeque::new(),
            failed: None,
            pool: Vec::new(),
            bufs: Arc::new(BufPool::default()),
        }
    }

    /// Decodes synchronously on the caller's thread so each packet emits its frame immediately.
    pub fn low_delay() -> Self {
        Self::with_threads(1)
    }

    fn join_oldest(&mut self) {
        let Some(res) = self.running.join_oldest() else { return };
        match res {
            Ok(Some(e)) => {
                self.failed.get_or_insert(e);
            }
            Ok(None) => {}
            Err(()) => {
                self.failed.get_or_insert(Error::new(ErrorCode::Internal, "a VP9 decoding thread panicked"));
            }
        }
    }

    fn drain_running(&mut self) {
        while !self.running.is_empty() {
            self.join_oldest();
        }
    }

    fn pack_full(&self, p: &SharedPic, pts: i64) -> Result<VideoFrame> {
        let pix_fmt = vp9_pix_fmt(p.bpp, p.ss_h, p.ss_v)?;
        let wide = p.bpp > 8;
        let mut planes = Vec::with_capacity(3);
        for pl in 0..3 {
            let (w, h) = if pl == 0 { (p.w, p.h) } else { ((p.w + p.ss_h as usize) >> p.ss_h as usize, (p.h + p.ss_v as usize) >> p.ss_v as usize) };
            let buf = self.bufs.planes.take((w * h) << usize::from(wide));
            planes.push(copy_u16_window(buf, p.full_plane(pl), p.stride[pl], (0, 0), (w, h), wide));
        }
        Ok(VideoFrame { width: p.w as u32, height: p.h as u32, pix_fmt, pts, planes })
    }

    fn emit_ready(&mut self, wait: bool) -> Result<()> {
        while let Some(front) = self.ready.front() {
            if !wait && !front.pic.is_complete() {
                break;
            }
            let p = self.ready.pop_front().unwrap();
            p.pic.wait_complete();
            let vf = match p.pic.take_output() {
                Some(mut v) => {
                    v.pts = p.pts;
                    v
                }
                None => self.pack_full(&p.pic, p.pts)?,
            };
            self.out.push(OutFrame::Video(vf));
        }
        Ok(())
    }

    fn decode_frame(&mut self, data: &[u8], pts: i64) -> Result<()> {
        let mut infos: [Option<RefInfo>; 8] = [None; 8];
        for i in 0..8 {
            infos[i] = self.refs[i].as_ref().map(|p| p.info());
        }
        let retain_segmap = self.segmap_ref.is_some() && (!self.prev_seg.0 || !self.prev_seg.1);
        let mut h = parse_uncompressed(data, &mut self.st, &infos).map_err(bad)?;
        if h.keyframe || h.intraonly {
            self.color = color_of(h.color_space, h.full_range);
        }
        if h.show_existing {
            let p = self.refs[h.show_existing_idx].clone().ok_or_else(|| Error::new(ErrorCode::InvalidInput, "requested reference not available".to_string()))?;
            self.ready.push_back(Pending { pic: p, pts });
            return self.emit_ready(self.threads == 1);
        }

        // Backward-adapted entropy contexts require the previous frame's symbol counts before
        // parsing this frame's compressed header.
        let can_parallel = self.threads > 1 && (!h.refreshctx || h.parallelmode);
        if !can_parallel && !self.running.is_empty() {
            self.drain_running();
            self.emit_ready(true)?;
            if let Some(e) = self.failed.take() {
                return Err(e);
            }
        }

        let comp = &data[h.uncompressed_size..h.uncompressed_size + h.compressed_size];
        let (probs, coef) = parse_compressed(comp, &mut h, &self.st).map_err(bad)?;

        let intra = h.keyframe || h.intraonly;
        let src: Option<Arc<SharedPic>> = if !intra && !h.errorres { self.last_pic.clone() } else { None };
        if !retain_segmap || intra {
            self.segmap_ref = src.clone();
        }
        if src.as_ref().is_none_or(|p| p.w != h.width || p.h != h.height) {
            self.segmap_ref = None;
        }

        if h.refreshctx && h.parallelmode {
            let ctx = &mut self.st.prob_ctx[h.framectxid];
            for i in 0..4 {
                for j in 0..2 {
                    for k in 0..2 {
                        for l in 0..6 {
                            for m in 0..6 {
                                ctx.coef[i][j][k][l][m].copy_from_slice(&coef[i][j][k][l][m][..3]);
                            }
                        }
                    }
                }
                if h.txfmmode as usize == i {
                    break;
                }
            }
            ctx.p = probs;
        }

        let tiles_slice = &data[h.uncompressed_size + h.compressed_size..];

        if can_parallel {
            while self.running.len() >= self.threads {
                self.join_oldest();
            }
            let (shared, publ, reused) = SharedPic::alloc(&self.bufs, h.width, h.height, h.ss_h, h.ss_v, h.bpp, pts);
            let mut refs: [Option<Arc<SharedPic>>; 3] = [None, None, None];
            if !intra {
                for i in 0..3 {
                    refs[i] = self.refs[h.refidx[i]].clone();
                }
            }
            let prev = if h.use_last_frame_mvs { src } else { None };
            let segmap_ref = self.segmap_ref.clone();
            let tiles_arc: Arc<[u8]> = Arc::from(tiles_slice);
            let plane_pool = self.bufs.planes.clone();
            let show = !h.invisible;

            for i in 0..8 {
                if h.refreshrefmask & (1 << i) != 0 {
                    self.refs[i] = Some(shared.clone());
                }
            }
            self.last_pic = Some(shared.clone());
            self.st.last_invisible = h.invisible;
            self.st.last_size = Some((h.width, h.height));
            self.last_keyframe = h.keyframe;
            self.prev_seg = (h.seg.enabled, h.seg.update_map);
            if show {
                self.ready.push_back(Pending { pic: shared, pts });
            }

            if let Err(e) = self.running.start(move || {
                decode_frame_worker(h, probs, coef, publ, reused, refs, prev, segmap_ref, tiles_arc, plane_pool, show)
            }) {
                self.failed.get_or_insert(Error::new(ErrorCode::Internal, format!("could not start a VP9 decoding thread: {e}")));
            }
            while self.running.oldest_is_finished() {
                self.join_oldest();
            }
            self.emit_ready(false)?;
            if let Some(e) = self.failed.take() {
                return Err(e);
            }
            return Ok(());
        }

        // Synchronous path (low-delay or backward-adapted non-parallelmode frame).
        let (cur, cur_reused) = Pic::from_pool_raw(&mut self.pool, h.width, h.height, h.ss_h, h.ss_v, h.bpp, pts);
        let mut d = Dec::new(h.clone(), probs, coef, cur);
        d.segmap_ref = self.segmap_ref.clone();
        d.pool = std::mem::take(&mut self.pool);
        if !intra {
            for i in 0..3 {
                d.refs[i] = self.refs[h.refidx[i]].clone();
            }
        }
        d.prev = if h.use_last_frame_mvs { src } else { None };

        let res = d.decode_tiles(tiles_slice, cur_reused);
        self.pool = std::mem::take(&mut d.pool);
        res.map_err(|m| Error::new(ErrorCode::InvalidInput, m.to_string()))?;

        if h.refreshctx && !h.parallelmode {
            adapt::adapt_probs(&d, &mut self.st, self.last_keyframe);
        }
        if !nolf_enabled() {
            d.loopfilter(h.lf_sharpness);
        }

        let Dec { cur, refs, prev, .. } = d;
        drop(refs);
        drop(prev);
        let pic = SharedPic::from_pic(cur);
        for i in 0..8 {
            if h.refreshrefmask & (1 << i) != 0 {
                self.refs[i] = Some(pic.clone());
            }
        }
        self.last_pic = Some(pic.clone());
        self.st.last_invisible = h.invisible;
        self.st.last_size = Some((h.width, h.height));
        self.last_keyframe = h.keyframe;
        self.prev_seg = (h.seg.enabled, h.seg.update_map);
        if !h.invisible {
            self.ready.push_back(Pending { pic, pts });
            self.emit_ready(true)?;
        }
        Ok(())
    }
}

/// Worker-thread frame decode: SB-row-interleaved across all tile columns directly into
/// `Publisher`, row-following loopfilter on `sbr - 1`, incremental row publishing, and L2-hot
/// output byte packing.
#[allow(clippy::too_many_arguments)]
fn decode_frame_worker(
    h: FrameHeader,
    probs: Probs,
    coef: CoefProbs,
    mut publ: Publisher,
    reused: bool,
    refs: [Option<Arc<SharedPic>>; 3],
    prev: Option<Arc<SharedPic>>,
    segmap_ref: Option<Arc<SharedPic>>,
    tiles: Arc<[u8]>,
    plane_pool: Arc<PlanePool>,
    show: bool,
) -> Option<Error> {
    if reused {
        publ.clear_metadata();
    }
    let pix_fmt = match vp9_pix_fmt(h.bpp, h.ss_h, h.ss_v) {
        Ok(f) => f,
        Err(e) => return Some(e),
    };
    let wide = h.bpp > 8;
    let (w, h_px, ss_h, ss_v) = (h.width, h.height, h.ss_h as usize, h.ss_v as usize);
    let (cw, ch) = ((w + ss_h) >> ss_h, (h_px + ss_v) >> ss_v);
    let mut out_planes = show.then(|| {
        let v = vec![
            plane_pool.take((w * h_px) << usize::from(wide)),
            plane_pool.take((cw * ch) << usize::from(wide)),
            plane_pool.take((cw * ch) << usize::from(wide)),
        ];
        v
    });

    let tile_rows = 1usize << h.log2_tile_rows;
    let tile_cols = 1usize << h.log2_tile_cols;
    let mut racs: Vec<Vec<Rac>> = (0..tile_cols).map(|_| Vec::with_capacity(tile_rows)).collect();
    let mut off = 0usize;
    let total = tiles.len();
    for tile_row in 0..tile_rows {
        for tile_col in 0..tile_cols {
            let size = if tile_col == tile_cols - 1 && tile_row == tile_rows - 1 {
                total - off
            } else {
                if total - off < 4 {
                    return Some(Error::new(ErrorCode::InvalidInput, "truncated tile size".to_string()));
                }
                let s = u32::from_be_bytes([tiles[off], tiles[off + 1], tiles[off + 2], tiles[off + 3]]) as usize;
                off += 4;
                s
            };
            if size > total - off {
                return Some(Error::new(ErrorCode::InvalidInput, "tile larger than the frame data".to_string()));
            }
            let Some(mut r) = Rac::from_arc(tiles.clone(), off, off + size) else {
                return Some(Error::new(ErrorCode::InvalidInput, "empty tile".to_string()));
            };
            if r.get(128) {
                return Some(Error::new(ErrorCode::InvalidInput, "tile marker bit set".to_string()));
            }
            racs[tile_col].push(r);
            off += size;
        }
    }

    let do_lf = h.lf_level > 0 && !nolf_enabled();
    let luts = lpf::Luts::new(h.lf_sharpness);
    let lf_sharp_bpp = h.bpp;
    let log2_tile_rows = h.log2_tile_rows;
    let log2_tile_cols = h.log2_tile_cols;

    let mut d = Dec::with_publisher(h, probs, coef, publ);
    d.refs = refs;
    d.prev = prev;
    d.segmap_ref = segmap_ref;

    let keyintra = d.keyintra();
    d.above_partition.fill(0);
    d.above_skip.fill(0);
    d.above_mode.fill(if keyintra { DC_PRED } else { NEARESTMV });
    d.above_y_nnz.fill(0);
    d.above_uv_nnz[0].fill(0);
    d.above_uv_nnz[1].fill(0);
    d.above_segpred.fill(0);

    let col_ranges: Vec<(usize, usize)> = (0..tile_cols).map(|tc| set_tile_offset(tc, log2_tile_cols, d.sb_cols)).collect();
    let mut packed_y = 0usize;
    let mut packed_cy = 0usize;
    let strides = d.cur_stride;
    let sb_cols = d.sb_cols;
    let sb_rows = d.sb_rows;
    let pts = d.publ.as_ref().unwrap().pic().pts;

    let pack_up_to = |publ: &Publisher, out_planes: &mut Option<Vec<Vec<u8>>>, packed_y: &mut usize, packed_cy: &mut usize, to_y: usize| {
        let Some(planes) = out_planes.as_mut() else { return };
        let y1 = to_y.min(h_px);
        if y1 > *packed_y {
            let src = publ.plane_prefix_for_pack(0, y1);
            append_u16_window(&mut planes[0], src, strides[0], (0, *packed_y), (w, y1 - *packed_y), wide);
            *packed_y = y1;
        }
        let cy1 = if y1 >= h_px { ch } else { y1 >> ss_v };
        if cy1 > *packed_cy {
            for pl in 1..3 {
                let src = publ.plane_prefix_for_pack(pl, y1);
                append_u16_window(&mut planes[pl], src, strides[pl], (0, *packed_cy), (cw, cy1 - *packed_cy), wide);
            }
            *packed_cy = cy1;
        }
    };

    for tile_row in 0..tile_rows {
        let (row_start, row_end) = set_tile_offset(tile_row, log2_tile_rows, sb_rows);
        for sbr in (row_start / 8)..(row_end / 8) {
            let row = sbr * 8;
            for (tile_col, &(col_start, col_end)) in col_ranges.iter().enumerate() {
                std::mem::swap(&mut d.c, &mut racs[tile_col][tile_row]);
                d.tile_col_start = col_start;
                d.left_partition = [0; 8];
                d.left_skip = [0; 8];
                d.left_mode = [if keyintra { DC_PRED } else { NEARESTMV }; 16];
                d.left_y_nnz = [0; 16];
                d.left_uv_nnz = [[0; 16]; 2];
                d.left_segpred = [0; 8];
                let mut col = col_start;
                while col < col_end {
                    let sb = sbr * sb_cols + (col >> 3);
                    d.lflvl[sb] = Filt::default();
                    if let Err(m) = d.decode_sb::<false>(row, col, 0) {
                        return Some(Error::new(ErrorCode::InvalidInput, m.to_string()));
                    }
                    col += 8;
                }
                std::mem::swap(&mut d.c, &mut racs[tile_col][tile_row]);
            }

            // SB row `sbr` motion + segmap are now final across all tile columns.
            let p = d.publ.as_mut().unwrap();
            p.publish_mv((sbr + 1) * 8);

            // Filter SB row `sbr - 1` once SB row `sbr` no longer needs its bottom unfiltered edge.
            if sbr >= 1 {
                if do_lf {
                    let (mut tails, row0) = p.plane_tails_mut();
                    lpf::loopfilter_sb_row_on(&mut tails, row0, strides, &d.lflvl, sb_cols, ss_h, ss_v, lf_sharp_bpp, &luts, sbr - 1);
                }
                let done_y = (sbr * 64).saturating_sub(16).min(h_px);
                p.publish_pixels(done_y);
                pack_up_to(p, &mut out_planes, &mut packed_y, &mut packed_cy, done_y);
            }
        }
    }

    // Filter the final SB row, pack remaining output rows, store `VideoFrame`, then mark complete.
    let p = d.publ.as_mut().unwrap();
    if do_lf && sb_rows > 0 {
        let (mut tails, row0) = p.plane_tails_mut();
        lpf::loopfilter_sb_row_on(&mut tails, row0, strides, &d.lflvl, sb_cols, ss_h, ss_v, lf_sharp_bpp, &luts, sb_rows - 1);
    }
    pack_up_to(p, &mut out_planes, &mut packed_y, &mut packed_cy, h_px);
    if let Some(planes) = out_planes {
        p.set_output(VideoFrame { width: w as u32, height: h_px as u32, pix_fmt, pts, planes });
    }
    p.publish_pixels(h_px);
    None
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Splits a packet into its frames using the superframe index, if it has one.
fn split_superframe(data: &[u8]) -> Vec<&[u8]> {
    if let Some(&last) = data.last() {
        if last & 0xe0 == 0xc0 {
            let frames = (last & 7) as usize + 1;
            let mag = ((last >> 3) & 3) as usize + 1;
            let idx = 2 + mag * frames;
            if data.len() >= idx && data[data.len() - idx] == last {
                let mut out = Vec::new();
                let mut pos = 0;
                let table = &data[data.len() - idx + 1..];
                for f in 0..frames {
                    let mut sz = 0usize;
                    for b in 0..mag {
                        sz |= (table[f * mag + b] as usize) << (8 * b);
                    }
                    if pos + sz > data.len() - idx {
                        break;
                    }
                    if sz > 0 {
                        out.push(&data[pos..pos + sz]);
                    }
                    pos += sz;
                }
                return out;
            }
        }
    }
    vec![data]
}

/// The H.273 code points for a VP9 color_space. VP9 has no transfer field, so BT.2020 leaves it
/// unspecified (2): the stream could be SDR, PQ or HLG, and only the container says (the player
/// takes the container's description when the transfer is unspecified). `None` for an
/// unknown or reserved colour space.
fn color_of(color_space: u8, full_range: bool) -> Option<ColorInfo> {
    let (primaries, transfer, matrix) = match color_space {
        1 | 3 => (6, 6, 6),
        2 => (1, 1, 1),
        4 => (7, 7, 7),
        5 => (9, 2, 9),
        7 => (1, 13, 0),
        _ => return None,
    };
    Some(ColorInfo { primaries, transfer, matrix, full_range })
}

impl Decoder for Vp9Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<OutFrame>> {
        for f in split_superframe(&packet.data) {
            self.decode_frame(f, packet.pts)?;
        }
        while self.running.oldest_is_finished() {
            self.join_oldest();
        }
        self.emit_ready(false)?;
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        Ok(std::mem::take(&mut self.out))
    }

    fn flush(&mut self) -> Result<Vec<OutFrame>> {
        self.drain_running();
        self.emit_ready(true)?;
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        Ok(std::mem::take(&mut self.out))
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.color
    }

    fn reset(&mut self) -> bool {
        self.drain_running();
        let pool = std::mem::take(&mut self.pool);
        let bufs = self.bufs.clone();
        let threads = self.threads;
        *self = Self { pool, bufs, ..Self::with_threads(threads) };
        true
    }

    fn recycle(&mut self, frame: OutFrame) {
        if let OutFrame::Video(v) = frame {
            self.bufs.planes.give(v.planes);
        }
    }
}

fn set_tile_offset(idx: usize, log2_n: u32, n: usize) -> (usize, usize) {
    let start = ((idx * n) >> log2_n).min(n) << 3;
    let end = (((idx + 1) * n) >> log2_n).min(n) << 3;
    (start, end)
}

impl Dec {
    fn decode_tiles(&mut self, data: &[u8], cur_reused: bool) -> std::result::Result<(), &'static str> {
        let tile_rows = 1usize << self.h.log2_tile_rows;
        let tile_cols = 1usize << self.h.log2_tile_cols;
        let keyintra = self.keyintra();
        let need_counts = self.h.refreshctx && !self.h.parallelmode;

        self.above_partition.fill(0);
        self.above_skip.fill(0);
        self.above_mode.fill(if keyintra { DC_PRED } else { NEARESTMV });
        self.above_y_nnz.fill(0);
        self.above_uv_nnz[0].fill(0);
        self.above_uv_nnz[1].fill(0);
        self.above_segpred.fill(0);

        let tiles_arc: Arc<[u8]> = Arc::from(data);
        let mut off = 0usize;
        let total = tiles_arc.len();
        let mut racs: Vec<Vec<Rac>> = (0..tile_cols).map(|_| Vec::with_capacity(tile_rows)).collect();
        for tile_row in 0..tile_rows {
            for tile_col in 0..tile_cols {
                let size = if tile_col == tile_cols - 1 && tile_row == tile_rows - 1 {
                    total - off
                } else {
                    if total - off < 4 {
                        return Err("truncated tile size");
                    }
                    let s = u32::from_be_bytes([tiles_arc[off], tiles_arc[off + 1], tiles_arc[off + 2], tiles_arc[off + 3]]) as usize;
                    off += 4;
                    s
                };
                if size > total - off {
                    return Err("tile larger than the frame data");
                }
                let mut r = Rac::from_arc(tiles_arc.clone(), off, off + size).ok_or("empty tile")?;
                if r.get(128) {
                    return Err("tile marker bit set");
                }
                racs[tile_col].push(r);
                off += size;
            }
        }

        let threads = thread_count().min(tile_cols);
        if threads <= 1 {
            if cur_reused {
                self.cur.clear_cols(0, self.sb_cols * 8);
            }
            for (tile_col, r) in racs.into_iter().enumerate() {
                if need_counts {
                    self.decode_tile_col::<true>(tile_col, r)?;
                } else {
                    self.decode_tile_col::<false>(tile_col, r)?;
                }
            }
            return Ok(());
        }
        let per = tile_cols.div_ceil(threads);
        let (log2_cols, sb_cols) = (self.h.log2_tile_cols, self.sb_cols);
        let range = |first: usize| {
            let last = (first + per).min(tile_cols) - 1;
            (set_tile_offset(first, log2_cols, sb_cols).0, set_tile_offset(last, log2_cols, sb_cols).1)
        };
        struct Job {
            first: usize,
            cols_range: (usize, usize),
            racs: Vec<Vec<Rac>>,
            dec: Dec,
            reused: bool,
            res: std::result::Result<(), &'static str>,
        }
        let mut jobs: Vec<Mutex<Job>> = Vec::with_capacity(threads);
        let mut it = racs.into_iter();
        let like = self.cur.info();
        let pts = self.cur.pts;
        for (job_idx, first) in (0..tile_cols).step_by(per).enumerate() {
            let (cur, reused) = if job_idx == 0 {
                (std::mem::replace(&mut self.cur, Pic::empty()), cur_reused)
            } else {
                Pic::from_pool_raw(&mut self.pool, like.w, like.h, like.ss_h, like.ss_v, like.bpp, pts)
            };
            let dec = self.fork_with(cur);
            jobs.push(Mutex::new(Job {
                first,
                cols_range: range(first),
                racs: it.by_ref().take(per).collect(),
                dec,
                reused,
                res: Ok(()),
            }));
        }
        crate::pool::run(jobs.len(), |idx| {
            let mut j = jobs[idx].lock().unwrap_or_else(PoisonError::into_inner);
            let (col_start, col_end) = j.cols_range;
            if j.reused {
                j.dec.cur.clear_cols(col_start, col_end);
            }
            let first = j.first;
            let cols = std::mem::take(&mut j.racs);
            let mut r = Ok(());
            for (i, rac) in cols.into_iter().enumerate() {
                let step = if need_counts {
                    j.dec.decode_tile_col::<true>(first + i, rac)
                } else {
                    j.dec.decode_tile_col::<false>(first + i, rac)
                };
                if let Err(e) = step {
                    r = Err(e);
                    break;
                }
            }
            j.res = r;
        });
        let mut done: Vec<Job> = jobs.into_iter().map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner)).collect();
        let mut first_err = None;
        for j in &done {
            if j.res.is_err() && first_err.is_none() {
                first_err = Some(j.res);
            }
        }
        let job0 = done.remove(0);
        self.cur = job0.dec.cur;
        self.cur_stride = self.cur.stride;
        self.lflvl = job0.dec.lflvl;
        self.counts = job0.dec.counts;
        if let Some(err) = first_err {
            for j in done {
                if self.pool.len() < 16 {
                    self.pool.push(j.dec.cur);
                }
            }
            return err;
        }
        for j in done {
            let (col_start, col_end) = j.cols_range;
            self.merge_cols(&j.dec, col_start, col_end);
            if self.pool.len() < 16 {
                self.pool.push(j.dec.cur);
            }
        }
        Ok(())
    }

    /// Decodes one tile column, top to bottom through every tile row.
    fn decode_tile_col<const COUNT: bool>(&mut self, tile_col: usize, racs: Vec<Rac>) -> std::result::Result<(), &'static str> {
        let keyintra = self.keyintra();
        let (col_start, col_end) = set_tile_offset(tile_col, self.h.log2_tile_cols, self.sb_cols);
        self.tile_col_start = col_start;
        for (tile_row, rac) in racs.into_iter().enumerate() {
            let (row_start, row_end) = set_tile_offset(tile_row, self.h.log2_tile_rows, self.sb_rows);
            self.c = rac;
            let mut row = row_start;
            while row < row_end {
                self.left_partition = [0; 8];
                self.left_skip = [0; 8];
                self.left_mode = [if keyintra { DC_PRED } else { NEARESTMV }; 16];
                self.left_y_nnz = [0; 16];
                self.left_uv_nnz = [[0; 16]; 2];
                self.left_segpred = [0; 8];
                let mut col = col_start;
                while col < col_end {
                    let sb = (row >> 3) * self.sb_cols + (col >> 3);
                    self.lflvl[sb] = Filt::default();
                    self.decode_sb::<COUNT>(row, col, 0)?;
                    col += 8;
                }
                row += 8;
            }
        }
        Ok(())
    }

    fn decode_sb<const COUNT: bool>(&mut self, row: usize, col: usize, bl: usize) -> std::result::Result<(), &'static str> {
        let c = ((self.above_partition[col] >> (3 - bl)) & 1) as usize | ((((self.left_partition[row & 7] >> (3 - bl)) & 1) as usize) << 1);
        let p: [u8; 3] = if self.keyintra() { DEFAULT_KF_PARTITION_PROBS[bl][c] } else { self.p.partition[bl][c] };
        let hbs = 4usize >> bl;
        let bp: usize;
        if bl == 3 {
            bp = self.c.tree(&PARTITION_TREE, &p);
            self.decode_block::<COUNT>(row, col, bl, bp)?;
        } else if col + hbs < self.cols {
            if row + hbs < self.rows {
                bp = self.c.tree(&PARTITION_TREE, &p);
                match bp {
                    0 => self.decode_block::<COUNT>(row, col, bl, bp)?,
                    1 => {
                        self.decode_block::<COUNT>(row, col, bl, bp)?;
                        self.decode_block::<COUNT>(row + hbs, col, bl, bp)?;
                    }
                    2 => {
                        self.decode_block::<COUNT>(row, col, bl, bp)?;
                        self.decode_block::<COUNT>(row, col + hbs, bl, bp)?;
                    }
                    _ => {
                        self.decode_sb::<COUNT>(row, col, bl + 1)?;
                        self.decode_sb::<COUNT>(row, col + hbs, bl + 1)?;
                        self.decode_sb::<COUNT>(row + hbs, col, bl + 1)?;
                        self.decode_sb::<COUNT>(row + hbs, col + hbs, bl + 1)?;
                    }
                }
            } else if self.c.get(p[1]) {
                bp = 3;
                self.decode_sb::<COUNT>(row, col, bl + 1)?;
                self.decode_sb::<COUNT>(row, col + hbs, bl + 1)?;
            } else {
                bp = 1;
                self.decode_block::<COUNT>(row, col, bl, bp)?;
            }
        } else if row + hbs < self.rows {
            if self.c.get(p[2]) {
                bp = 3;
                self.decode_sb::<COUNT>(row, col, bl + 1)?;
                self.decode_sb::<COUNT>(row + hbs, col, bl + 1)?;
            } else {
                bp = 2;
                self.decode_block::<COUNT>(row, col, bl, bp)?;
            }
        } else {
            bp = 3;
            self.decode_sb::<COUNT>(row, col, bl + 1)?;
        }
        if COUNT {
            self.counts.partition[bl][c][bp] += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod color_tests {
    use super::*;

    #[test]
    fn color_spaces_map_to_code_points() {
        assert_eq!(color_of(2, false), Some(ColorInfo { primaries: 1, transfer: 1, matrix: 1, full_range: false }));
        assert_eq!(color_of(5, true), Some(ColorInfo { primaries: 9, transfer: 2, matrix: 9, full_range: true }));
        assert_eq!(color_of(7, true), Some(ColorInfo { primaries: 1, transfer: 13, matrix: 0, full_range: true }));
        assert_eq!(color_of(1, false).map(|c| c.matrix), Some(6));
        assert_eq!(color_of(0, true), None);
        assert_eq!(color_of(6, true), None);
    }
}
