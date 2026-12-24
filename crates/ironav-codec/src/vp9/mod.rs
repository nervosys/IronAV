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

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ironav_core::{ColorInfo, Decoder, Error, ErrorCode, Frame as OutFrame, Packet, PixelFormat, PlaneSource, Result, SharedFrame, SharedVideoFrame, VideoFrame};

use crate::picture_workers::PictureWorkers;
use crate::plane_copy::{append_u16_window, append_u8_window, copy_u16_window, copy_u8_window};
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
    out: Vec<SharedFrame>,
    /// Set by `decode_shared`: shown pictures that can lend their planes are not packed.
    share: bool,
    /// Maximum frames decoded in parallel (`1` decodes synchronously on the caller's thread).
    threads: usize,
    running: PictureWorkers<Option<Error>>,
    ready: VecDeque<Pending>,
    failed: Option<Error>,
    /// Shared buffer pool for `SharedPic`s and output planes.
    bufs: Arc<BufPool>,
}

std::thread_local! {
    /// For the first pass over a tile column of a frame decoded in two: its strip has no planes.
    static READ_SCRATCH: std::cell::RefCell<Option<DecScratch>> = const { std::cell::RefCell::new(None) };
    static WORKER_SCRATCH: std::cell::RefCell<Option<DecScratch>> = const { std::cell::RefCell::new(None) };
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
            share: false,
            threads: n,
            running: PictureWorkers::new(n, "vp9", None),
            ready: VecDeque::new(),
            failed: None,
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
        let use_u8 = !wide && p.is_u8();
        let mut planes = Vec::with_capacity(3);
        for pl in 0..3 {
            let (w, h) = if pl == 0 { (p.w, p.h) } else { ((p.w + p.ss_h as usize) >> p.ss_h as usize, (p.h + p.ss_v as usize) >> p.ss_v as usize) };
            let buf = self.bufs.planes.take((w * h) << usize::from(wide));
            if use_u8 {
                planes.push(copy_u8_window(buf, p.full_plane8(pl), p.stride[pl], (0, 0), (w, h)));
            } else {
                planes.push(copy_u16_window(buf, p.full_plane(pl), p.stride[pl], (0, 0), (w, h), wide));
            }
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
            let packed = p.pic.take_output();
            let vf = if self.share && p.pic.lends_planes() {
                // the frame reads the picture's own planes; it keeps the picture alive
                if let Some(v) = packed {
                    self.bufs.planes.give(v.planes);
                }
                let (w, h) = (p.pic.w, p.pic.h);
                let (cw, ch) = ((w + p.pic.ss_h as usize) >> p.pic.ss_h as usize, (h + p.pic.ss_v as usize) >> p.pic.ss_v as usize);
                let pix_fmt = vp9_pix_fmt(p.pic.bpp, p.pic.ss_h, p.pic.ss_v)?;
                let source: Arc<dyn PlaneSource> = p.pic;
                SharedVideoFrame::new(w as u32, h as u32, pix_fmt, p.pts, source, vec![0..w * h, 0..cw * ch, 0..cw * ch])
            } else {
                let v = match packed {
                    Some(mut v) => {
                        v.pts = p.pts;
                        v
                    }
                    None => self.pack_full(&p.pic, p.pts)?,
                };
                SharedVideoFrame::with_recycler(v, self.bufs.planes.clone())
            };
            self.out.push(SharedFrame::Video(vf));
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

        let tiles: Arc<[u8]> = Arc::from(tiles_slice);
        // Without padding a picture can lend its planes to its frame, but has to be written from
        // strips: another copy, unless there are tile columns to write so anyway
        let strips = (h.log2_tile_rows == 0 || (h.refreshctx && !h.parallelmode)) && h.height > 64 && crate::pool::threads() > 1;
        let tight = strips && (self.share || h.log2_tile_cols > 0) && SharedPic::can_be_tight(h.width, h.ss_h, h.bpp);
        // before the picture is taken, so that it can be the one of a frame that is done
        let tile_cols = 1usize << h.log2_tile_cols;
        let max_in_flight = if tile_cols > 1 && h.log2_tile_rows == 0 && h.height >= 128 {
            (thread_count() / tile_jobs(h.width, h.height, tile_cols)).clamp(2, self.threads.max(2))
        } else {
            self.threads
        };
        while self.running.len() >= max_in_flight {
            self.join_oldest();
        }
        let (shared, mut publ, reused) = SharedPic::alloc(&self.bufs, h.width, h.height, h.ss_h, h.ss_v, h.bpp, pts, tight);
        let mut prev = if h.use_last_frame_mvs { src } else { None };
        // With backward adaptation the next frame's probabilities depend on this frame's symbols, so
        // it is read here, and only its reconstruction runs alongside other frames'.
        let recs = if h.refreshctx && !h.parallelmode {
            let (recs, counts) = read_frame(&h, &probs, &coef, &shared, prev.take(), &self.segmap_ref, &tiles, &self.bufs).map_err(|m| Error::new(ErrorCode::InvalidInput, m.to_string()))?;
            publ.publish_mv(usize::MAX);
            adapt::adapt_probs(&h, &probs, &counts, &mut self.st, self.last_keyframe);
            Some(recs)
        } else {
            None
        };

        let mut refs: [Option<Arc<SharedPic>>; 3] = [None, None, None];
        if !intra {
            for i in 0..3 {
                refs[i] = self.refs[h.refidx[i]].clone();
            }
        }
        let segmap_ref = self.segmap_ref.clone();
        let bufs = self.bufs.clone();
        let show = !h.invisible;
        // a picture whose planes its frame will lend needs no packed copy
        let pack = show && !(self.share && shared.lends_planes());
        let (refresh, invisible, size, keyframe, seg) = (h.refreshrefmask, h.invisible, (h.width, h.height), h.keyframe, (h.seg.enabled, h.seg.update_map));
        let decode = move || decode_frame_worker(h, probs, coef, publ, reused, refs, prev, segmap_ref, tiles, recs, bufs, pack);
        if self.threads == 1 {
            if let Some(e) = decode() {
                return Err(e);
            }
        } else if let Err(e) = self.running.start(decode) {
            self.failed.get_or_insert(Error::new(ErrorCode::Internal, format!("could not start a VP9 decoding thread: {e}")));
        }

        for i in 0..8 {
            if refresh & (1 << i) != 0 {
                self.refs[i] = Some(shared.clone());
            }
        }
        self.last_pic = Some(shared.clone());
        self.st.last_invisible = invisible;
        self.st.last_size = Some(size);
        self.last_keyframe = keyframe;
        self.prev_seg = seg;
        if show {
            self.ready.push_back(Pending { pic: shared, pts });
        }
        while self.running.oldest_is_finished() {
            self.join_oldest();
        }
        self.emit_ready(self.threads == 1)?;
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        Ok(())
    }
}

/// How many threads share the tile columns of a frame. Frames wait for each other's rows, which come
/// sooner with a thread for each column; but the rows of large pictures are work enough that two
/// threads a frame, and more frames at once, are faster.
fn tile_jobs(w: usize, h: usize, tile_cols: usize) -> usize {
    if w * h > 2560 * 1600 {
        tile_cols.min(2)
    } else {
        tile_cols
    }
}

/// The range decoders of a frame's tiles, by tile column and row.
fn split_tiles(h: &FrameHeader, tiles: &Arc<[u8]>) -> std::result::Result<Vec<Vec<Rac>>, &'static str> {
    let (tile_rows, tile_cols) = (1usize << h.log2_tile_rows, 1usize << h.log2_tile_cols);
    let mut racs: Vec<Vec<Rac>> = (0..tile_cols).map(|_| Vec::with_capacity(tile_rows)).collect();
    let mut off = 0usize;
    let total = tiles.len();
    for tile_row in 0..tile_rows {
        for tile_col in 0..tile_cols {
            let size = if tile_col == tile_cols - 1 && tile_row == tile_rows - 1 {
                total - off
            } else {
                let Some(b) = tiles.get(off..off + 4) else {
                    return Err("truncated tile size");
                };
                off += 4;
                u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize
            };
            if size > total - off {
                return Err("tile larger than the frame data");
            }
            let mut r = Rac::from_arc(tiles.clone(), off, off + size).ok_or("empty tile")?;
            if r.get(128) {
                return Err("tile marker bit set");
            }
            racs[tile_col].push(r);
            off += size;
        }
    }
    Ok(racs)
}

/// The first pass over a frame with backward adaptation: reads its tile columns in parallel, writes
/// the motion vectors and segment map to `pic`, whose publisher must not have published any, and
/// returns each tile column's records and the frame's symbol counts.
#[allow(clippy::too_many_arguments)]
fn read_frame(
    h: &FrameHeader,
    probs: &Probs,
    coef: &CoefProbs,
    pic: &SharedPic,
    prev: Option<Arc<SharedPic>>,
    segmap_ref: &Option<Arc<SharedPic>>,
    tiles: &Arc<[u8]>,
    bufs: &BufPool,
) -> std::result::Result<(Vec<TileRecs>, Box<Counts>), &'static str> {
    type Read = std::result::Result<(TileRecs, Box<Counts>), &'static str>;
    let cols: Vec<Mutex<(Vec<Rac>, Option<Read>)>> = split_tiles(h, tiles)?.into_iter().map(|r| Mutex::new((r, None))).collect();
    let (sb_cols, sb_rows) = (h.width.div_ceil(64), h.height.div_ceil(64));
    let w8 = sb_cols * 8;
    let keyintra = h.keyframe || h.intraonly;
    crate::pool::run(cols.len(), |tc| {
        let mut job = cols[tc].lock().unwrap_or_else(PoisonError::into_inner);
        let (col_start, col_end) = set_tile_offset(tc, h.log2_tile_cols, sb_cols);
        // The motion vectors and segment map of one superblock row, below 3 rows of the one above
        let mut scratch = READ_SCRATCH.with(|cell| cell.borrow_mut().take());
        let mut strip = scratch.as_mut().and_then(|s| s.tile_pic.take()).unwrap_or_else(Pic::empty);
        strip.stride = pic.stride;
        strip.mv.resize(11 * w8, MvRef::default());
        strip.segmap.resize(8 * w8, 0);
        let mut d = Dec::new_with_scratch(h.clone(), *probs, *coef, strip, scratch, true);
        d.prev = prev.clone();
        d.segmap_ref = segmap_ref.clone();
        d.tile_col_start = col_start;
        d.rec = bufs.take_recs();
        d.start_tile_cols(keyintra);
        let read = (|| {
            for (tile_row, rac) in std::mem::take(&mut job.0).into_iter().enumerate() {
                d.c = rac;
                let (row_start, row_end) = set_tile_offset(tile_row, h.log2_tile_rows, sb_rows);
                for row in (row_start..row_end).step_by(8) {
                    let above = if row > 0 { 3 } else { 0 };
                    for r in 0..8 {
                        d.cur.mv[(above + r) * w8..][col_start..col_end].fill(MvRef::default());
                        d.cur.segmap[r * w8..][col_start..col_end].fill(0);
                    }
                    d.start_sb_row(keyintra);
                    for col in (col_start..col_end).step_by(8) {
                        d.decode_sb::<true>(row, col, 0)?;
                    }
                    // SAFETY: the tile columns are disjoint, nothing of the picture's motion is
                    // published, and its publisher is not used until every tile column is read.
                    unsafe { pic.write_tile_mv_seg_strip(row, col_start, col_end, &d.cur.mv, above, &d.cur.segmap, 8) };
                    for k in 0..3 {
                        let from = (above + 5 + k) * w8;
                        d.cur.mv.copy_within(from + col_start..from + col_end, k * w8 + col_start);
                    }
                    d.cur_mv_off = (row + 8 - 3) * w8;
                    d.cur_segmap_off = (row + 8) * w8;
                }
            }
            Ok(())
        })();
        let rec = std::mem::take(&mut d.rec);
        let counts = std::mem::take(&mut d.counts);
        job.1 = Some(read.map(|()| (rec, counts)));
        let (strip, mut sc) = d.into_scratch();
        sc.tile_pic = Some(strip);
        READ_SCRATCH.with(|cell| *cell.borrow_mut() = Some(sc));
    });
    let mut recs = Vec::with_capacity(cols.len());
    let mut total: Option<Box<Counts>> = None;
    for col in cols {
        let (_, read) = col.into_inner().unwrap_or_else(PoisonError::into_inner);
        let (rec, counts) = read.ok_or("a tile column was not read")??;
        recs.push(rec);
        match &mut total {
            Some(t) => t.add(&counts),
            None => total = Some(counts),
        }
    }
    Ok((recs, total.unwrap_or_default()))
}

/// Decodes a frame, or with `recs` reconstructs one that `read_frame` has read: SB-row-interleaved across all tile columns directly into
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
    recs: Option<Vec<TileRecs>>,
    bufs: Arc<BufPool>,
    show: bool,
) -> Option<Error> {
    let pix_fmt = match vp9_pix_fmt(h.bpp, h.ss_h, h.ss_v) {
        Ok(f) => f,
        Err(e) => return Some(e),
    };
    let wide = h.bpp > 8;
    let use_u8 = publ.pic().is_u8();
    let (w, h_px, ss_h, ss_v) = (h.width, h.height, h.ss_h as usize, h.ss_v as usize);
    let (cw, ch) = ((w + ss_h) >> ss_h, (h_px + ss_v) >> ss_v);
    let mut out_planes = show.then(|| {
        vec![
            bufs.planes.take((w * h_px) << usize::from(wide)),
            bufs.planes.take((cw * ch) << usize::from(wide)),
            bufs.planes.take((cw * ch) << usize::from(wide)),
        ]
    });

    let tile_rows = 1usize << h.log2_tile_rows;
    let tile_cols = 1usize << h.log2_tile_cols;
    let mut racs = match &recs {
        Some(_) => Vec::new(),
        None => match split_tiles(&h, &tiles) {
            Ok(r) => r,
            Err(m) => return Some(Error::new(ErrorCode::InvalidInput, m.to_string())),
        },
    };

    let do_lf = h.lf_level > 0 && !nolf_enabled();
    let luts = lpf::Luts::new(h.lf_sharpness);
    let lf_sharp_bpp = h.bpp;
    let log2_tile_rows = h.log2_tile_rows;
    let log2_tile_cols = h.log2_tile_cols;
    let sb_cols = h.width.div_ceil(64);
    let sb_rows = h.height.div_ceil(64);
    let strides = publ.pic().stride;
    let pts = publ.pic().pts;
    let col_ranges: Vec<(usize, usize)> = (0..tile_cols).map(|tc| set_tile_offset(tc, log2_tile_cols, sb_cols)).collect();

    let pack_up_to = |publ: &Publisher, out_planes: &mut Option<Vec<Vec<u8>>>, packed_y: &mut usize, packed_cy: &mut usize, to_y: usize| {
        let Some(planes) = out_planes.as_mut() else { return };
        let y1 = to_y.min(h_px);
        if y1 > *packed_y {
            if use_u8 {
                let src = publ.plane8_prefix_for_pack(0, y1);
                append_u8_window(&mut planes[0], src, strides[0], (0, *packed_y), (w, y1 - *packed_y));
            } else {
                let src = publ.plane_prefix_for_pack(0, y1);
                append_u16_window(&mut planes[0], src, strides[0], (0, *packed_y), (w, y1 - *packed_y), wide);
            }
            *packed_y = y1;
        }
        let cy1 = if y1 >= h_px { ch } else { y1 >> ss_v };
        if cy1 > *packed_cy {
            for pl in 1..3 {
                if use_u8 {
                    let src = publ.plane8_prefix_for_pack(pl, y1);
                    append_u8_window(&mut planes[pl], src, strides[pl], (0, *packed_cy), (cw, cy1 - *packed_cy));
                } else {
                    let src = publ.plane_prefix_for_pack(pl, y1);
                    append_u16_window(&mut planes[pl], src, strides[pl], (0, *packed_cy), (cw, cy1 - *packed_cy), wide);
                }
            }
            *packed_cy = cy1;
        }
    };

    // Hybrid frame + tile-column parallelism: when a frame has multiple tile columns in a single
    // tile row (e.g. 1080p/4K VP9 with 4 tile columns), decode all tile columns in parallel into
    // L2-resident 1-SB-row strips, stream each completed SB row into `SharedPic`, and overlap
    // row-following LPF + pixel publishing with the remaining tile columns.
    // Pictures without padding are always written so.
    let tight = strides[0] < sb_cols * 64;
    if (tile_cols > 1 || tight) && (tile_rows == 1 || recs.is_some()) && sb_rows >= 2 && crate::pool::threads() > 1 {
        struct SharedLflvl(Vec<UnsafeCell<Filt>>);
        // SAFETY: each tile column writes strictly disjoint SB columns `[sb0..sb1)` in row `sbr`;
        // LPF reads row `r` only after `row_done[r] == tile_cols` with Acquire ordering.
        unsafe impl Sync for SharedLflvl {}
        impl SharedLflvl {
            fn from_vec(v: Vec<Filt>) -> Self {
                let mut v = std::mem::ManuallyDrop::new(v);
                // SAFETY: `UnsafeCell<Filt>` is `#[repr(transparent)]` over `Filt`.
                SharedLflvl(unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) })
            }
            fn into_vec(self) -> Vec<Filt> {
                let mut v = std::mem::ManuallyDrop::new(self.0);
                // SAFETY: `UnsafeCell<Filt>` is `#[repr(transparent)]` over `Filt`.
                unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
            }
            #[inline(always)]
            unsafe fn write(&self, idx: usize, val: Filt) {
                unsafe { *self.0[idx].get() = val };
            }
            #[inline(always)]
            unsafe fn prefix(&self, len: usize) -> &[Filt] {
                unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), len) }
            }
        }
        struct RowCommit {
            publ: Publisher,
            out_planes: Option<Vec<Vec<u8>>>,
            packed_y: usize,
            packed_cy: usize,
            next_sbr: usize,
        }

        // Take a read/write handle to the underlying `SharedPic` (kept alive by `commit.publ`).
        let pic_ref: *const SharedPic = publ.pic() as *const SharedPic;
        #[derive(Clone, Copy)]
        struct PicPtr(*const SharedPic);
        // SAFETY: `commit.publ` keeps `Arc<SharedPic>` alive for the entire `crate::pool::run`
        // scope, and tile columns write strictly disjoint column ranges past published rows.
        unsafe impl Send for PicPtr {}
        unsafe impl Sync for PicPtr {}
        let pic_ptr = PicPtr(pic_ref);
        impl PicPtr {
            #[inline(always)]
            fn get(&self) -> *const SharedPic {
                self.0
            }
        }

        let shared_lflvl = SharedLflvl::from_vec(bufs.take_lflvl(sb_cols * sb_rows));
        // A row is filtered as soon as it is decoded, since intra prediction reads the strips. Only when
        // filtering it uses the start of the row below (see `loopfilter_sb_row_u8_on`) must that be done.
        let lf_lag = usize::from(!strides[1].is_multiple_of(8));
        let row_done_stack: [AtomicUsize; 64] = std::array::from_fn(|_| AtomicUsize::new(0));
        let row_done_heap: Vec<AtomicUsize> = if sb_rows > 64 {
            (0..sb_rows).map(|_| AtomicUsize::new(0)).collect()
        } else {
            Vec::new()
        };
        let row_done: &[AtomicUsize] = if sb_rows <= 64 { &row_done_stack[..sb_rows] } else { &row_done_heap[..] };
        let commit = Mutex::new(RowCommit { publ, out_planes, packed_y: 0, packed_cy: 0, next_sbr: 0 });
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        let jobs = tile_jobs(w, h_px, tile_cols);
        let tile_racs: Vec<Mutex<Option<Rac>>> = racs.into_iter().map(|mut v| Mutex::new(v.pop())).collect();
        let w8 = sb_cols * 8;
        let sbh_c = 64 >> ss_v;
        let keyintra = h.keyframe || h.intraonly;

        let strip_strides = [sb_cols * 64, (sb_cols * 64) >> ss_h, (sb_cols * 64) >> ss_h];

        crate::pool::run(jobs, |job| {
            // each tile column's range decoder, or how far its records have been replayed
            let job_cols = job * tile_cols / jobs..(job + 1) * tile_cols / jobs;
            let mut tiles: Vec<(usize, Option<Rac>, RecPos)> = job_cols.clone().map(|tc| (tc, tile_racs.get(tc).and_then(|r| r.lock().unwrap_or_else(PoisonError::into_inner).take()), RecPos::default())).collect();
            let (col_start, col_end) = (col_ranges[job_cols.start].0, col_ranges[job_cols.end - 1].1);
            let mut scratch = WORKER_SCRATCH.with(|cell| cell.borrow_mut().take());
            let mut strip = scratch.as_mut().and_then(|s| s.tile_pic.take()).unwrap_or_else(Pic::empty);
            let need_y = 65 * strip_strides[0];
            let need_c = (sbh_c + 1) * strip_strides[1];
            let need_mv = 11 * w8;
            let need_seg = 8 * w8;
            let planes_ok = if use_u8 {
                strip.planes8[0].len() >= need_y && strip.planes8[1].len() >= need_c
            } else {
                strip.planes[0].len() >= need_y && strip.planes[1].len() >= need_c
            };
            if strip.stride != strip_strides || !planes_ok || strip.mv.len() < need_mv || strip.segmap.len() < need_seg {
                let (planes, planes8) = if use_u8 {
                    ([Vec::new(), Vec::new(), Vec::new()], [vec![0u8; need_y], vec![0u8; need_c], vec![0u8; need_c]])
                } else {
                    ([vec![0u16; need_y], vec![0u16; need_c], vec![0u16; need_c]], [Vec::new(), Vec::new(), Vec::new()])
                };
                strip = Pic {
                    w,
                    h: h_px,
                    ss_h: h.ss_h,
                    ss_v: h.ss_v,
                    bpp: lf_sharp_bpp,
                    planes,
                    planes8,
                    stride: strip_strides,
                    mv: vec![MvRef::default(); need_mv],
                    segmap: vec![0u8; need_seg],
                    pts,
                };
            } else {
                strip.w = w;
                strip.h = h_px;
                strip.ss_h = h.ss_h;
                strip.ss_v = h.ss_v;
                strip.bpp = lf_sharp_bpp;
                strip.pts = pts;
            }
            for r in 0..8 {
                strip.mv[r * w8 + col_start..r * w8 + col_end].fill(MvRef::default());
                strip.segmap[r * w8 + col_start..r * w8 + col_end].fill(0);
            }

            let mut d = Dec::new_with_scratch(h.clone(), probs, coef, strip, scratch, false);
            d.refs = refs.clone();
            d.prev = prev.clone();
            d.segmap_ref = segmap_ref.clone();
            d.start_tile_cols(keyintra);

            let (x0_y, x1_y) = (col_start * 8, col_end * 8);
            let (x0_c, x1_c) = (x0_y >> ss_h, x1_y >> ss_h);
            let mut tile_err = None;
            for sbr in 0..sb_rows {
                if sbr > 0 {
                    for r in 3..11 {
                        d.cur.mv[r * w8 + col_start..r * w8 + col_end].fill(MvRef::default());
                    }
                    for r in 0..8 {
                        d.cur.segmap[r * w8 + col_start..r * w8 + col_end].fill(0);
                    }
                }
                let row = sbr * 8;
                'tiles: for (tc, rac, at) in &mut tiles {
                    if let Some(rac) = rac {
                        std::mem::swap(&mut d.c, rac);
                    }
                    d.tile_col_start = col_ranges[*tc].0;
                    d.start_sb_row(keyintra);
                    for col in (col_ranges[*tc].0..col_ranges[*tc].1).step_by(8) {
                        let sb = sbr * sb_cols + (col >> 3);
                        d.lflvl[sb] = Filt::default();
                        let done = match &recs {
                            Some(recs) => d.replay_sb(&recs[*tc], at, row, col),
                            None => d.decode_sb::<false>(row, col, 0),
                        };
                        if let Err(m) = done {
                            tile_err = Some(Error::new(ErrorCode::InvalidInput, m.to_string()));
                            break 'tiles;
                        }
                        // SAFETY: `sb` belongs to this job's tile columns and SB row `sbr` alone.
                        unsafe { shared_lflvl.write(sb, d.lflvl[sb]) };
                    }
                    if let Some(rac) = rac {
                        std::mem::swap(&mut d.c, rac);
                    }
                }
                if tile_err.is_some() {
                    break;
                }

                // Stream this tile column's SB row into `SharedPic`.
                let src_y0 = usize::from(sbr > 0);
                let src_mv_r0 = if sbr > 0 { 3 } else { 0 };
                // SAFETY: `pic_ptr.get()` is live and `[x0..x1)` / `[col_start..col_end)` are disjoint.
                let spic = unsafe { &*pic_ptr.get() };
                unsafe {
                    if use_u8 {
                        spic.write_tile_plane8_strip(0, sbr * 64, x0_y, x1_y, &d.cur.planes8[0], strip_strides[0], src_y0, 64);
                        spic.write_tile_plane8_strip(1, sbr * sbh_c, x0_c, x1_c, &d.cur.planes8[1], strip_strides[1], src_y0, sbh_c);
                        spic.write_tile_plane8_strip(2, sbr * sbh_c, x0_c, x1_c, &d.cur.planes8[2], strip_strides[2], src_y0, sbh_c);
                    } else {
                        spic.write_tile_plane_strip(0, sbr * 64, x0_y, x1_y, &d.cur.planes[0], strip_strides[0], src_y0, 64);
                        spic.write_tile_plane_strip(1, sbr * sbh_c, x0_c, x1_c, &d.cur.planes[1], strip_strides[1], src_y0, sbh_c);
                        spic.write_tile_plane_strip(2, sbr * sbh_c, x0_c, x1_c, &d.cur.planes[2], strip_strides[2], src_y0, sbh_c);
                    }
                    if recs.is_none() {
                        spic.write_tile_mv_seg_strip(sbr * 8, col_start, col_end, &d.cur.mv, src_mv_r0, &d.cur.segmap, 8);
                    }
                }

                // Roll bottom border rows to row 0 for the next SB row's intra/MV prediction.
                if sbr + 1 < sb_rows {
                    let last_y = (src_y0 + 63) * strip_strides[0];
                    let last_c = (src_y0 + sbh_c - 1) * strip_strides[1];
                    if use_u8 {
                        d.cur.planes8[0].copy_within(last_y + x0_y..last_y + x1_y, x0_y);
                        d.cur.planes8[1].copy_within(last_c + x0_c..last_c + x1_c, x0_c);
                        d.cur.planes8[2].copy_within(last_c + x0_c..last_c + x1_c, x0_c);
                    } else {
                        d.cur.planes[0].copy_within(last_y + x0_y..last_y + x1_y, x0_y);
                        d.cur.planes[1].copy_within(last_c + x0_c..last_c + x1_c, x0_c);
                        d.cur.planes[2].copy_within(last_c + x0_c..last_c + x1_c, x0_c);
                    }
                    d.cur_plane_row0 = [(sbr + 1) * 64 - 1, (sbr + 1) * sbh_c - 1, (sbr + 1) * sbh_c - 1];
                    for k in 0..3 {
                        let s_row = (src_mv_r0 + 5 + k) * w8;
                        let d_row = k * w8;
                        d.cur.mv.copy_within(s_row + col_start..s_row + col_end, d_row + col_start);
                    }
                    d.cur_mv_off = ((sbr + 1) * 8 - 3) * w8;
                    d.cur_segmap_off = (sbr + 1) * 8 * w8;
                }

                if row_done[sbr].fetch_add(1, Ordering::AcqRel) + 1 == jobs {
                    let mut st = commit.lock().unwrap_or_else(PoisonError::into_inner);
                    while st.next_sbr < sb_rows && row_done[st.next_sbr].load(Ordering::Acquire) == jobs {
                        let r = st.next_sbr;
                        st.publ.publish_mv((r + 1) * 8);
                        if r >= lf_lag {
                            let r = r - lf_lag;
                            if do_lf {
                                // SAFETY: every job has finished row `r`, and does not write its masks again.
                                let lf_slice = unsafe { shared_lflvl.prefix((r + 1) * sb_cols) };
                                if use_u8 {
                                    let (mut tails, row0) = st.publ.plane8_tails_mut_up_to((r + 1) * 64);
                                    lpf::loopfilter_sb_row_u8_on(&mut tails, row0, strides, lf_slice, sb_cols, ss_h, ss_v, &luts, r);
                                } else {
                                    let (mut tails, row0) = st.publ.plane_tails_mut_up_to((r + 1) * 64);
                                    lpf::loopfilter_sb_row_on(&mut tails, row0, strides, lf_slice, sb_cols, ss_h, ss_v, lf_sharp_bpp, &luts, r);
                                }
                            }
                            // filtering the next row changes the last eight rows of each plane
                            let done_y = ((r + 1) * 64 - 16).min(h_px);
                            let RowCommit { publ, out_planes, packed_y, packed_cy, .. } = &mut *st;
                            // a frame is complete only once its packed copy is there to take
                            publ.publish_pixels(done_y.min(h_px - usize::from(out_planes.is_some())));
                            pack_up_to(publ, out_planes, packed_y, packed_cy, done_y);
                        }
                        st.next_sbr += 1;
                    }
                }
            }

            if let Some(e) = tile_err {
                first_err.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
            }
            let (strip_back, mut sc) = d.into_scratch();
            sc.tile_pic = Some(strip_back);
            WORKER_SCRATCH.with(|cell| {
                *cell.borrow_mut() = Some(sc);
            });
        });

        if let Some(e) = first_err.into_inner().unwrap_or_else(PoisonError::into_inner) {
            bufs.give_lflvl(shared_lflvl.into_vec());
            return Some(e);
        }
        let mut st = commit.into_inner().unwrap_or_else(PoisonError::into_inner);
        if do_lf && lf_lag > 0 {
            // SAFETY: `crate::pool::run` joined all tile workers.
            let lf_slice = unsafe { shared_lflvl.prefix(sb_rows * sb_cols) };
            if use_u8 {
                let (mut tails, row0) = st.publ.plane8_tails_mut();
                lpf::loopfilter_sb_row_u8_on(&mut tails, row0, strides, lf_slice, sb_cols, ss_h, ss_v, &luts, sb_rows - 1);
            } else {
                let (mut tails, row0) = st.publ.plane_tails_mut();
                lpf::loopfilter_sb_row_on(&mut tails, row0, strides, lf_slice, sb_cols, ss_h, ss_v, lf_sharp_bpp, &luts, sb_rows - 1);
            }
        }
        bufs.give_lflvl(shared_lflvl.into_vec());
        pack_up_to(&st.publ, &mut st.out_planes, &mut st.packed_y, &mut st.packed_cy, h_px);
        if let Some(planes) = st.out_planes {
            st.publ.set_output(VideoFrame { width: w as u32, height: h_px as u32, pix_fmt, pts, planes });
        }
        st.publ.publish_pixels(h_px);
        recs.into_iter().flatten().for_each(|r| bufs.give_recs(r));
        return None;
    }

    if reused && recs.is_none() {
        publ.clear_metadata();
    }
    let scratch = WORKER_SCRATCH.with(|cell| cell.borrow_mut().take());
    let mut d = Dec::with_publisher_scratch(h, probs, coef, publ, scratch);
    d.refs = refs;
    d.prev = prev;
    d.segmap_ref = segmap_ref;

    let keyintra = d.keyintra();
    d.start_tile_cols(keyintra);

    let mut packed_y = 0usize;
    let mut packed_cy = 0usize;
    let mut at: Vec<RecPos> = (0..tile_cols).map(|_| RecPos::default()).collect();

    for tile_row in 0..tile_rows {
        let (row_start, row_end) = set_tile_offset(tile_row, log2_tile_rows, sb_rows);
        for sbr in (row_start / 8)..(row_end / 8) {
            let row = sbr * 8;
            for (tile_col, &(col_start, col_end)) in col_ranges.iter().enumerate() {
                if recs.is_none() {
                    std::mem::swap(&mut d.c, &mut racs[tile_col][tile_row]);
                }
                d.tile_col_start = col_start;
                d.start_sb_row(keyintra);
                let mut col = col_start;
                while col < col_end {
                    let sb = sbr * sb_cols + (col >> 3);
                    d.lflvl[sb] = Filt::default();
                    let done = match &recs {
                        Some(recs) => d.replay_sb(&recs[tile_col], &mut at[tile_col], row, col),
                        None => d.decode_sb::<false>(row, col, 0),
                    };
                    if let Err(m) = done {
                        return Some(Error::new(ErrorCode::InvalidInput, m.to_string()));
                    }
                    col += 8;
                }
                if recs.is_none() {
                    std::mem::swap(&mut d.c, &mut racs[tile_col][tile_row]);
                }
            }

            // SB row `sbr` motion + segmap are now final across all tile columns.
            let p = d.publ.as_mut().unwrap();
            p.publish_mv((sbr + 1) * 8);

            // Filter SB row `sbr - 1` once SB row `sbr` no longer needs its bottom unfiltered edge.
            if sbr >= 1 {
                if do_lf {
                    if use_u8 {
                        let (mut tails, row0) = p.plane8_tails_mut();
                        lpf::loopfilter_sb_row_u8_on(&mut tails, row0, strides, &d.lflvl, sb_cols, ss_h, ss_v, &luts, sbr - 1);
                    } else {
                        let (mut tails, row0) = p.plane_tails_mut();
                        lpf::loopfilter_sb_row_on(&mut tails, row0, strides, &d.lflvl, sb_cols, ss_h, ss_v, lf_sharp_bpp, &luts, sbr - 1);
                    }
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
        if use_u8 {
            let (mut tails, row0) = p.plane8_tails_mut();
            lpf::loopfilter_sb_row_u8_on(&mut tails, row0, strides, &d.lflvl, sb_cols, ss_h, ss_v, &luts, sb_rows - 1);
        } else {
            let (mut tails, row0) = p.plane_tails_mut();
            lpf::loopfilter_sb_row_on(&mut tails, row0, strides, &d.lflvl, sb_cols, ss_h, ss_v, lf_sharp_bpp, &luts, sb_rows - 1);
        }
    }
    pack_up_to(p, &mut out_planes, &mut packed_y, &mut packed_cy, h_px);
    if let Some(planes) = out_planes {
        p.set_output(VideoFrame { width: w as u32, height: h_px as u32, pix_fmt, pts, planes });
    }
    p.publish_pixels(h_px);
    let (_, scratch) = d.into_scratch();
    WORKER_SCRATCH.with(|cell| {
        *cell.borrow_mut() = Some(scratch);
    });
    recs.into_iter().flatten().for_each(|r| bufs.give_recs(r));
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

impl Vp9Decoder {
    fn decode_frames(&mut self, packet: &Packet) -> Result<Vec<SharedFrame>> {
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

    fn flush_frames(&mut self) -> Result<Vec<SharedFrame>> {
        self.drain_running();
        self.emit_ready(true)?;
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        Ok(std::mem::take(&mut self.out))
    }
}

impl Decoder for Vp9Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<OutFrame>> {
        Ok(self.decode_frames(packet)?.into_iter().map(OutFrame::from).collect())
    }

    fn flush(&mut self) -> Result<Vec<OutFrame>> {
        Ok(self.flush_frames()?.into_iter().map(OutFrame::from).collect())
    }

    fn decode_shared(&mut self, packet: &Packet) -> Result<Vec<SharedFrame>> {
        self.share = true;
        self.decode_frames(packet)
    }

    fn flush_shared(&mut self) -> Result<Vec<SharedFrame>> {
        self.share = true;
        self.flush_frames()
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.color
    }

    fn reset(&mut self) -> bool {
        self.drain_running();
        let bufs = self.bufs.clone();
        let threads = self.threads;
        *self = Self { bufs, ..Self::with_threads(threads) };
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
    /// Resets the above contexts, for the start of a frame's tile columns.
    fn start_tile_cols(&mut self, keyintra: bool) {
        self.above_partition.fill(0);
        self.above_skip.fill(0);
        self.above_mode.fill(if keyintra { DC_PRED } else { NEARESTMV });
        self.above_y_nnz.fill(0);
        self.above_uv_nnz[0].fill(0);
        self.above_uv_nnz[1].fill(0);
        self.above_segpred.fill(0);
    }

    /// Resets the left contexts, for the start of a tile's superblock row.
    fn start_sb_row(&mut self, keyintra: bool) {
        self.left_partition = [0; 8];
        self.left_skip = [0; 8];
        self.left_mode = [if keyintra { DC_PRED } else { NEARESTMV }; 16];
        self.left_y_nnz = [0; 16];
        self.left_uv_nnz = [[0; 16]; 2];
        self.left_segpred = [0; 8];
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
