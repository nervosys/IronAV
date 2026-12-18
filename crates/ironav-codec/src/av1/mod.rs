//! A software AV1 decoder: key, intra-only and inter frames at 8, 10 and 12 bits, every
//! subsampling, tiles, palettes, intra block filters, lossless coding, every inter tool (compound
//! modes, masks, inter-intra, OBMC, warped and global motion, reference scaling, temporal motion
//! vectors), intra block copy, the deblocking filter, CDEF, loop restoration, quantiser matrices
//! and film grain. Superres upscales the decoded frame after CDEF, before loop restoration.

pub mod block;
pub mod cdef;
pub mod cdf_tables;
pub mod enc;
pub use enc::Av1Encoder;
pub mod film_grain;
pub mod grain_tables;
pub mod inter;
pub mod inter_tables;
pub mod intermode;
pub mod ipred;
pub mod itx;
pub mod itx1d;
pub mod lf;
pub mod lr;
pub mod mvpred;
pub mod obu;
pub mod qm_tables;
pub mod quant_tables;
pub mod scan_tables;
pub mod superres;
pub mod symbol;
pub mod tables;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use ironav_core::{ColorInfo, Decoder, Error, ErrorCode, Frame, HdrMetadata, Packet, PixelFormat, Result, VideoFrame};

use crate::picture_workers::PictureWorkers;
use crate::plane_copy::{copy_u16_window, PlanePool};
use block::{Av1BufPool, FrameDec, FrameScratch, Picture};
use ipred::Plane;
use obu::*;
use symbol::Cdfs;

fn unsupported(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedFormat, format!("AV1: {msg}"))
}

/// The post filters of a decoded frame, in the spec's order: deblocking, CDEF on the frame at its
/// downscaled width, superres upscaling, then loop restoration on the upscaled frame. Restoration
/// reads the deblocked planes beside each stripe, so they are kept (and upscaled) before CDEF.
/// Reuses a thread-local `PRE` plane buffer to eliminate per-frame full-plane OS allocations.
pub(crate) fn postfilter(f: &mut FrameDec, threads: usize) {
    if f.h.lf_level[0] != 0 || f.h.lf_level[1] != 0 {
        lf::deblock(f, threads);
    }
    let has_cdef = !f.cdef_idx.iter().all(|&i| i < 0);
    let uses_lr = f.h.uses_lr;
    if !has_cdef && !uses_lr {
        superres::upscale_in_place(f);
        return;
    }
    std::thread_local! {
        static PRE: std::cell::RefCell<[Plane; 3]> = const {
            std::cell::RefCell::new([
                Plane { data: Vec::new(), stride: 0 },
                Plane { data: Vec::new(), stride: 0 },
                Plane { data: Vec::new(), stride: 0 },
            ])
        };
    }
    PRE.with(|cell| {
        let mut pre = cell.borrow_mut();
        for p in 0..f.num_planes {
            if has_cdef || f.h.lr_type[p] != lr::RESTORE_NONE {
                let src = &f.planes[p];
                pre[p].data.resize(src.data.len(), 0);
                pre[p].data.copy_from_slice(&src.data);
                pre[p].stride = src.stride;
            }
        }
        if has_cdef {
            cdef::cdef_with_pre(f, Some(&*pre), threads);
        }
        if uses_lr {
            superres::upscale(f, &mut pre);
        }
        superres::upscale_in_place(f);
        if uses_lr {
            lr::loop_restore(f, &pre, threads);
        }
    });
}

/// A plane's rows from `row0` on, for one thread to filter: `data` holds whole rows of `stride`.
pub(crate) struct Band<'a> {
    pub data: &'a mut [u16],
    pub stride: usize,
    pub row0: usize,
}

/// Splits a plane into bands of `rows` rows, each with its first row.
pub(crate) fn bands(p: &mut Plane, rows: usize) -> impl Iterator<Item = Band<'_>> {
    let stride = p.stride;
    p.data.chunks_mut(stride * rows).enumerate().map(move |(k, data)| Band { data, stride, row0: k * rows })
}

/// Runs `job` on every item, sharing the items round-robin over `threads` threads via the
/// persistent codec thread pool (on the caller's thread when that is 1).
pub(crate) fn for_each_par<T: Send>(items: Vec<T>, threads: usize, job: impl Fn(T) + Sync) {
    let n = threads.min(items.len()).max(1);
    if n == 1 {
        items.into_iter().for_each(job);
        return;
    }
    let mut per: Vec<Vec<T>> = (0..n).map(|_| Vec::new()).collect();
    for (i, it) in items.into_iter().enumerate() {
        per[i % n].push(it);
    }
    let buckets: Vec<std::sync::Mutex<Vec<T>>> = per.into_iter().map(std::sync::Mutex::new).collect();
    crate::pool::run(n, |i| {
        let batch = std::mem::take(&mut *buckets[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        batch.into_iter().for_each(&job);
    });
}

type ReadyPair = (Arc<Picture>, Arc<Cdfs>);

/// Reference slot shared between the parser thread and frame-parallel worker threads.
/// Header metadata (`state`) is known immediately on submission; decoded `(Picture, Cdfs)` and
/// pre-packed output `Frame` are published once the frame's worker finishes.
struct SharedSlot {
    state: RefState,
    ready: AtomicBool,
    data: Mutex<Option<std::result::Result<ReadyPair, String>>>,
    cv: Condvar,
    output: Mutex<Option<Result<Frame>>>,
}

impl SharedSlot {
    fn new(state: RefState) -> Self {
        Self {
            state,
            ready: AtomicBool::new(false),
            data: Mutex::new(None),
            cv: Condvar::new(),
            output: Mutex::new(None),
        }
    }

    #[inline]
    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn publish(&self, pic: Arc<Picture>, cdfs: Arc<Cdfs>, output: Option<Result<Frame>>) {
        if let Some(out) = output {
            *self.output.lock().unwrap_or_else(PoisonError::into_inner) = Some(out);
        }
        let mut g = self.data.lock().unwrap_or_else(PoisonError::into_inner);
        *g = Some(Ok((pic, cdfs)));
        self.ready.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    fn fail(&self, msg: String) {
        let mut g = self.data.lock().unwrap_or_else(PoisonError::into_inner);
        if g.is_none() {
            *g = Some(Err(msg));
            self.ready.store(true, Ordering::Release);
            self.cv.notify_all();
        }
    }

    fn wait_ready(&self) -> Result<ReadyPair> {
        if !self.is_ready() {
            for _ in 0..64 {
                if self.is_ready() {
                    break;
                }
                std::hint::spin_loop();
            }
        }
        let mut g = self.data.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(ref res) = *g {
                return match res {
                    Ok(pair) => Ok((pair.0.clone(), pair.1.clone())),
                    Err(msg) => Err(invalid(msg)),
                };
            }
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn take_output(&self) -> Result<Frame> {
        let out = self.output.lock().unwrap_or_else(PoisonError::into_inner).take();
        match out {
            Some(res) => res,
            None => {
                // Worker failed before packing output; surface its error.
                self.wait_ready()?;
                Err(invalid("AV1 missing output frame"))
            }
        }
    }
}

/// Ensures any panic or early exit in a worker publishes failure to `slot` so downstream frames
/// waiting on this reference slot never deadlock.
struct SlotGuard {
    slot: Arc<SharedSlot>,
    published: bool,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        if !self.published {
            self.slot.fail("AV1 worker aborted".to_string());
        }
    }
}

/// Accumulated OBUs of a frame whose tile groups are still arriving.
struct PendingFrame {
    seq: SequenceHeader,
    h: FrameHeader,
    tile_groups: Vec<Vec<u8>>,
}

/// A frame scheduled for emission in exact display order.
enum DisplayItem {
    Coded(Arc<SharedSlot>),
    Existing { slot: Arc<SharedSlot>, pts: i64 },
}

impl DisplayItem {
    fn slot(&self) -> &SharedSlot {
        match self {
            DisplayItem::Coded(s) | DisplayItem::Existing { slot: s, .. } => s,
        }
    }
}

/// Decodes `tiles` (tile numbers and data) on up to `threads` threads: each tile from `cdf` into
/// a worker of its own (`FrameShared::tile_worker`), which then writes its outputs into the
/// tile's part of `f` (`FrameDec::split_outputs`).
fn decode_tiles_par(f: &mut FrameDec, cdf: &Cdfs, tiles: &[(usize, &[u8])], threads: usize) -> Vec<(usize, Result<Box<Cdfs>>)> {
    let cols = f.h.tile_cols;
    let shared = f.shared();
    let next = std::sync::atomic::AtomicUsize::new(0);
    type Done = (usize, Result<Box<Cdfs>>, [lr::Units; 3], [usize; 4]);
    let mut done: Vec<Done> = {
        let outs: Vec<Mutex<Option<block::TileOut>>> = f.split_outputs().into_iter().map(|o| Mutex::new(Some(o))).collect();
        let nworkers = threads.min(tiles.len()).min(crate::pool::threads()).max(1);
        let buckets: Vec<Mutex<Vec<Done>>> = (0..nworkers).map(|_| Mutex::new(Vec::new())).collect();
        crate::pool::run(nworkers, |wi| {
            let mut out = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(tn, data)) = tiles.get(i) else { break };
                let mut w = shared.tile_worker(tn / cols, tn % cols);
                let res = w.decode_tile(data, tn / cols, tn % cols, Box::new(cdf.clone()));
                if res.is_ok() {
                    if let Some(mut o) = outs[tn].lock().ok().and_then(|mut o| o.take()) {
                        w.write_out(&mut o);
                    }
                }
                out.push((i, res, std::mem::take(&mut w.lr), w.tile));
            }
            *buckets[wi].lock().unwrap_or_else(PoisonError::into_inner) = out;
        });
        buckets
            .into_iter()
            .flat_map(|b| b.into_inner().unwrap_or_else(PoisonError::into_inner))
            .collect()
    };
    done.sort_by_key(|d| d.0);
    done.into_iter()
        .map(|(i, res, lr, tile)| {
            if res.is_ok() {
                f.merge_lr(&lr, tile);
            }
            (tiles[i].0, res)
        })
        .collect()
}

/// Checks whether a tile group holds the frame's last tile without decoding it.
fn is_last_tile_group(h: &FrameHeader, data: &[u8]) -> Result<bool> {
    let num = h.num_tiles();
    let mut b = Bits::new(data);
    let (start, end) = if num > 1 && b.flag()? {
        let bits = h.tile_cols_log2 + h.tile_rows_log2;
        (b.f(bits)? as usize, b.f(bits)? as usize)
    } else {
        (0, num - 1)
    };
    if end >= num || start > end {
        return Err(invalid("tile group tile range out of bounds"));
    }
    Ok(end == num - 1)
}

/// Decodes one tile group into `f` from `cdf`, updating `saved` when the context update tile runs.
fn decode_tile_group(f: &mut FrameDec, cdf: &Cdfs, saved: &mut Option<Box<Cdfs>>, data: &[u8], threads: usize) -> Result<()> {
    let h = &f.h;
    let num = h.num_tiles();
    let mut b = Bits::new(data);
    let (start, end) = if num > 1 && b.flag()? {
        let bits = h.tile_cols_log2 + h.tile_rows_log2;
        (b.f(bits)? as usize, b.f(bits)? as usize)
    } else {
        (0, num - 1)
    };
    if end >= num || start > end {
        return Err(invalid("tile group tile range out of bounds"));
    }
    b.byte_align();
    let mut p = b.byte_pos();
    let (cols, tsb, ctx_tile) = (h.tile_cols, h.tile_size_bytes, h.context_update_tile_id);
    let mut tiles = Vec::with_capacity(end + 1 - start);
    for tn in start..=end {
        let size = if tn == end {
            data.len().checked_sub(p).ok_or_else(|| invalid("tile group too short"))?
        } else {
            let b = data.get(p..p + tsb).ok_or_else(|| invalid("tile size runs past the tile group"))?;
            p += tsb;
            b.iter().rev().fold(0usize, |a, &x| (a << 8) | x as usize) + 1
        };
        tiles.push((tn, data.get(p..p + size).ok_or_else(|| invalid("tile runs past the tile group"))?));
        p += size;
    }
    // Intra block copy predicts from the frame being decoded, so its tiles decode in place.
    if threads > 1 && tiles.len() > 1 && !h.allow_intrabc {
        for (tn, res) in decode_tiles_par(f, cdf, &tiles, threads) {
            let out = res?;
            if tn == ctx_tile {
                *saved = Some(out);
            }
        }
    } else {
        for (tn, tile) in tiles {
            let out = f.decode_tile(tile, tn / cols, tn % cols, Box::new(cdf.clone()))?;
            if tn == ctx_tile {
                *saved = Some(out);
            }
        }
    }
    Ok(())
}

/// Packs a decoded `Picture` (with optional film grain) into an output `Frame`, reusing plane
/// buffers from `out_pool`.
fn pack_frame(p: &Picture, grain: Option<&film_grain::FilmGrain>, pts: i64, out_pool: &Mutex<PlanePool>) -> Result<Frame> {
    let grained;
    let pix: &[Plane; 3] = match grain {
        Some(g) => {
            grained = film_grain::apply(g, &p.planes, p.width, p.height, p.bd, if p.mono { 1 } else { 3 }, p.rgb);
            &grained
        }
        None => &p.planes,
    };
    if p.rgb && !p.mono {
        if p.bd != 8 || p.ss != [0, 0] {
            return Err(unsupported("RGB above 8 bits or subsampled has no output format"));
        }
        let mut v = Vec::with_capacity(p.width * p.height * 3);
        let [g, b, r] = pix;
        for y in 0..p.height {
            for x in 0..p.width {
                v.extend([r.at(x, y), g.at(x, y), b.at(x, y)].map(|s| s as u8));
            }
        }
        return Ok(Frame::Video(VideoFrame { width: p.width as u32, height: p.height as u32, pix_fmt: PixelFormat::Rgb24, pts, planes: vec![v] }));
    }
    let pix_fmt = match (p.bd, p.mono, p.ss) {
        (8, true, _) => PixelFormat::Gray8,
        (_, true, _) => return Err(unsupported("monochrome above 8 bits has no output format")),
        (8, _, [1, 1]) => PixelFormat::Yuv420p,
        (8, _, [1, 0]) => PixelFormat::Yuv422p,
        (8, _, [0, 0]) => PixelFormat::Yuv444p,
        (10, _, [1, 1]) => PixelFormat::Yuv420p10,
        (10, _, [1, 0]) => PixelFormat::Yuv422p10,
        (10, _, [0, 0]) => PixelFormat::Yuv444p10,
        (12, _, [1, 1]) => PixelFormat::Yuv420p12,
        (12, _, [1, 0]) => PixelFormat::Yuv422p12,
        (12, _, [0, 0]) => PixelFormat::Yuv444p12,
        _ => return Err(unsupported("this subsampling has no output format")),
    };
    let wide = p.bd > 8;
    let nplanes = if p.mono { 1 } else { 3 };
    let mut bufs: [Vec<u8>; 3] = Default::default();
    {
        let pool = out_pool.lock().unwrap_or_else(PoisonError::into_inner);
        for (pl, dst) in bufs.iter_mut().enumerate().take(nplanes) {
            let (w, h) = if pl == 0 { (p.width, p.height) } else { ((p.width + p.ss[0]) >> p.ss[0], (p.height + p.ss[1]) >> p.ss[1]) };
            *dst = pool.take((w * h) << usize::from(wide));
        }
    }
    let mut planes = Vec::with_capacity(nplanes);
    for (pl, buf) in bufs.into_iter().enumerate().take(nplanes) {
        let (w, h) = if pl == 0 { (p.width, p.height) } else { ((p.width + p.ss[0]) >> p.ss[0], (p.height + p.ss[1]) >> p.ss[1]) };
        let src = &pix[pl];
        planes.push(copy_u16_window(buf, &src.data, src.stride, (0, 0), (w, h), wide));
    }
    Ok(Frame::Video(VideoFrame { width: p.width as u32, height: p.height as u32, pix_fmt, pts, planes }))
}

struct FrameJob {
    seq: SequenceHeader,
    h: FrameHeader,
    tile_groups: Vec<Vec<u8>>,
    pts: i64,
    primary: Option<Arc<SharedSlot>>,
    ref_slots: [Option<Arc<SharedSlot>>; 7],
    slot: Arc<SharedSlot>,
    inner_threads: usize,
    buf_pool: Arc<Av1BufPool>,
    out_pool: Arc<Mutex<PlanePool>>,
}

fn run_frame_job(job: FrameJob) -> Option<Error> {
    let mut guard = SlotGuard { slot: job.slot.clone(), published: false };
    let res = (|| -> Result<()> {
        // Wait for dependencies BEFORE taking/touching frame working buffers.
        let mut primary_pair: Option<ReadyPair> = None;
        if let Some(ref ps) = job.primary {
            primary_pair = Some(ps.wait_ready()?);
        }
        let mut resolved_refs: [Option<Arc<Picture>>; 7] = Default::default();
        if !job.h.frame_is_intra() {
            for i in 0..7 {
                if let Some(ref rs) = job.ref_slots[i] {
                    // Reuse already-resolved Arc if another ref_idx points to the same slot.
                    let existing = (0..i).find_map(|k| {
                        job.ref_slots[k]
                            .as_ref()
                            .filter(|prev| Arc::ptr_eq(prev, rs))
                            .and_then(|_| resolved_refs[k].clone())
                    });
                    resolved_refs[i] = Some(match existing {
                        Some(p) => p,
                        None => rs.wait_ready()?.0,
                    });
                }
            }
        }

        let cdf = match &primary_pair {
            Some((_, c)) => Box::new((**c).clone()),
            None => Cdfs::new(job.h.base_q_idx),
        };

        std::thread_local! {
            static SCRATCH: std::cell::RefCell<FrameScratch> = std::cell::RefCell::new(FrameScratch::default());
        }
        SCRATCH.with(|cell| -> Result<()> {
            let mut sc = cell.borrow_mut();
            let mut f = FrameDec::new_reused(job.seq, job.h, &job.buf_pool, &mut sc);
            for (i, rp) in resolved_refs.into_iter().enumerate() {
                f.refs[i + 1] = rp;
            }
            if let Some((ref ppic, _)) = primary_pair {
                if ppic.mi_rows == f.h.mi_rows && ppic.mi_cols == f.h.mi_cols && !ppic.seg_ids.is_empty() {
                    f.prev_seg = Some(ppic.clone());
                }
            }
            if f.h.use_ref_frame_mvs {
                f.setup_motion_field();
            }

            let mut saved: Option<Box<Cdfs>> = None;
            let dec_res = (|| -> Result<()> {
                for tg in &job.tile_groups {
                    decode_tile_group(&mut f, &cdf, &mut saved, tg, job.inner_threads)?;
                }
                Ok(())
            })();
            if let Err(e) = dec_res {
                f.recycle_into(&job.buf_pool, &mut sc);
                return Err(e);
            }

            postfilter(&mut f, job.inner_threads);

            let mut final_cdfs = if f.h.disable_frame_end_update_cdf { cdf } else { saved.unwrap_or(cdf) };
            final_cdfs.clear_counts();

            let seg_ids = if !f.h.seg_enabled {
                Vec::new()
            } else if !f.h.seg_update_map {
                f.prev_seg.as_ref().map_or_else(Vec::new, |p| p.seg_ids.clone())
            } else {
                f.mi.iter().map(|m| m.seg).collect()
            };
            let show_frame = f.h.show_frame;
            let grain = f.h.grain.clone();
            let pic = Arc::new(Picture {
                width: f.h.upscaled_width as usize,
                height: f.h.height as usize,
                bd: f.bd,
                ss: f.ss,
                mono: f.num_planes == 1,
                rgb: f.seq.rgb,
                planes: std::mem::replace(&mut f.planes, [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)]),
                frame_type: f.h.frame_type,
                order_hint: f.h.order_hint,
                saved_hints: f.h.order_hints,
                mi_rows: f.h.mi_rows,
                mi_cols: f.h.mi_cols,
                mvs: std::mem::take(&mut f.saved_mvs),
                seg_ids,
                pool: Some(job.buf_pool.clone()),
            });
            f.recycle_into(&job.buf_pool, &mut sc);

            let output = show_frame.then(|| pack_frame(&pic, grain.as_ref(), job.pts, &job.out_pool));
            job.slot.publish(pic, Arc::from(final_cdfs), output);
            guard.published = true;
            Ok(())
        })
    })();
    match res {
        Ok(()) => None,
        Err(e) => {
            job.slot.fail(e.to_string());
            guard.published = true;
            Some(e)
        }
    }
}

pub struct Av1Decoder {
    seq: Option<SequenceHeader>,
    refs: [Option<Arc<SharedSlot>>; 8],
    pending: Option<PendingFrame>,
    display: VecDeque<DisplayItem>,
    out: Vec<Frame>,
    /// Maximum frame-parallel worker threads (1 runs synchronously on the caller's thread).
    threads: usize,
    workers: PictureWorkers<Option<Error>>,
    /// HDR metadata from the metadata OBUs seen so far.
    hdr: HdrMetadata,
    /// Reusable reference plane and MV buffer pool.
    buf_pool: Arc<Av1BufPool>,
    /// Output plane buffers returned via `Decoder::recycle`.
    out_pool: Arc<Mutex<PlanePool>>,
}

impl Av1Decoder {
    /// `extradata` is the av1C box (or Matroska CodecPrivate), whose config OBUs may hold the
    /// sequence header. Decodes independent frames in parallel across up to 16 worker threads.
    pub fn new(extradata: &[u8]) -> Self {
        Self::with_threads(extradata, std::thread::available_parallelism().map_or(1, |n| n.get()).min(16))
    }

    /// Single-threaded low-delay decoder: returns each decoded picture immediately from the
    /// `decode()` call that completes it, with zero worker threads.
    pub fn low_delay(extradata: &[u8]) -> Self {
        Self::with_threads(extradata, 1)
    }

    /// As `new`, using up to `threads` threads; 1 runs synchronously on the caller's thread.
    /// The decoded pixels are bit-for-bit identical at any thread count.
    pub fn with_threads(extradata: &[u8], threads: usize) -> Self {
        let threads = threads.max(1);
        let mut d = Av1Decoder {
            seq: None,
            refs: Default::default(),
            pending: None,
            display: VecDeque::new(),
            out: Vec::new(),
            threads,
            workers: PictureWorkers::new(threads, "ironav-av1", None),
            hdr: HdrMetadata::default(),
            buf_pool: Arc::new(Av1BufPool::default()),
            out_pool: Arc::new(Mutex::new(PlanePool::default())),
        };
        if extradata.len() > 4 && extradata[0] & 0x80 != 0 {
            if let Ok(obus) = split_obus(&extradata[4..]) {
                for o in obus.iter().filter(|o| o.kind == OBU_SEQUENCE_HEADER) {
                    d.seq = parse_sequence_header(o.payload).ok();
                }
            }
        }
        d
    }

    fn ref_info(&self) -> RefInfo {
        RefInfo { slots: std::array::from_fn(|i| self.refs[i].as_ref().map(|s| s.state.clone())) }
    }

    fn join_oldest_worker(&mut self) -> Result<()> {
        if let Some(res) = self.workers.join_oldest() {
            match res {
                Ok(Some(err)) => return Err(err),
                Ok(None) => {}
                Err(()) => return Err(invalid("AV1 worker thread panicked")),
            }
        }
        Ok(())
    }

    fn drain_ready(&mut self) -> Result<()> {
        while self.workers.oldest_is_finished() {
            self.join_oldest_worker()?;
        }
        while let Some(front) = self.display.front() {
            if !front.slot().is_ready() {
                break;
            }
            let item = self.display.pop_front().unwrap();
            let frame = match item {
                DisplayItem::Coded(slot) => slot.take_output()?,
                DisplayItem::Existing { slot, pts } => {
                    let (pic, _) = slot.wait_ready()?;
                    pack_frame(&pic, slot.state.grain.as_ref(), pts, &self.out_pool)?
                }
            };
            self.out.push(frame);
        }
        Ok(())
    }

    fn dispatch_frame(&mut self, pending: PendingFrame, pts: i64) -> Result<()> {
        let PendingFrame { seq, h, tile_groups } = pending;
        let primary = if h.primary_ref_frame != 7 {
            let idx = h.ref_frame_idx[h.primary_ref_frame as usize];
            let s = self.refs[idx].as_ref().ok_or_else(|| invalid("the primary reference frame is missing"))?;
            Some(s.clone())
        } else {
            None
        };
        let mut ref_slots: [Option<Arc<SharedSlot>>; 7] = Default::default();
        if !h.frame_is_intra() {
            for i in 0..7 {
                let s = self.refs[h.ref_frame_idx[i]].as_ref().ok_or_else(|| invalid("a reference frame is missing"))?;
                ref_slots[i] = Some(s.clone());
            }
        }
        let state = RefState {
            frame_type: h.frame_type,
            order_hint: h.order_hint,
            upscaled_width: h.upscaled_width,
            height: h.height,
            render_width: h.render_width,
            render_height: h.render_height,
            lf_ref_deltas: h.lf_ref_deltas,
            lf_mode_deltas: h.lf_mode_deltas,
            feature_enabled: h.feature_enabled,
            feature_data: h.feature_data,
            gm_params: h.gm_params,
            grain: h.grain.clone(),
        };
        let slot = Arc::new(SharedSlot::new(state));
        let show_frame = h.show_frame;
        let refresh = h.refresh_frame_flags;
        let is_key = h.frame_type == KEY_FRAME;

        // When a keyframe arrives with no other frames in flight, let its tile/postfilter stages
        // fan out across the codec pool so downstream frames unblock faster.
        let inner_threads = if self.threads > 1 && is_key && self.workers.is_empty() {
            self.threads
        } else {
            1
        };

        let job = FrameJob {
            seq,
            h,
            tile_groups,
            pts,
            primary,
            ref_slots,
            slot: slot.clone(),
            inner_threads,
            buf_pool: self.buf_pool.clone(),
            out_pool: self.out_pool.clone(),
        };

        for i in 0..8 {
            if refresh >> i & 1 == 1 {
                self.refs[i] = Some(slot.clone());
            }
        }
        let err_slot = slot.clone();
        if show_frame {
            self.display.push_back(DisplayItem::Coded(slot));
        }

        if self.threads == 1 {
            if let Some(err) = run_frame_job(job) {
                return Err(err);
            }
            return self.drain_ready();
        }

        while self.workers.len() >= self.threads {
            self.join_oldest_worker()?;
            self.drain_ready()?;
        }
        if self.workers.start(move || run_frame_job(job)).is_err() {
            err_slot.fail("AV1 failed to start worker thread".to_string());
            return Err(invalid("AV1 failed to start worker thread"));
        }
        self.drain_ready()
    }

    fn temporal_unit(&mut self, data: &[u8], pts: i64) -> Result<()> {
        for o in split_obus(data)? {
            let (tid, sid) = o.ext.map_or((0, 0), |(t, s)| (t as u32, s as u32));
            if let (Some(_), Some(seq)) = (o.ext, &self.seq) {
                if seq.op_idc != 0 && ((seq.op_idc >> tid) & 1 == 0 || (seq.op_idc >> (sid + 8)) & 1 == 0) {
                    continue;
                }
            }
            match o.kind {
                OBU_SEQUENCE_HEADER => self.seq = Some(parse_sequence_header(o.payload)?),
                OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER | OBU_FRAME => {
                    if o.kind != OBU_FRAME && self.pending.is_some() {
                        continue;
                    }
                    let seq = self.seq.clone().ok_or_else(|| invalid("a frame before any sequence header"))?;
                    let h = parse_frame_header(o.payload, &seq, &self.ref_info(), tid, sid)?;
                    if h.show_existing_frame {
                        self.show_existing(&h, pts)?;
                        continue;
                    }
                    let rest = h.header_bytes;
                    self.pending = Some(PendingFrame { seq, h, tile_groups: Vec::with_capacity(1) });
                    if o.kind == OBU_FRAME {
                        self.tile_group(&o.payload[rest..], pts)?;
                    }
                }
                OBU_TILE_GROUP => self.tile_group(o.payload, pts)?,
                OBU_METADATA => parse_metadata_obu(o.payload, &mut self.hdr),
                _ => {}
            }
        }
        Ok(())
    }

    fn tile_group(&mut self, data: &[u8], pts: i64) -> Result<()> {
        let last = {
            let Some(pending) = self.pending.as_mut() else {
                return Err(invalid("a tile group without a frame header"));
            };
            match is_last_tile_group(&pending.h, data) {
                Ok(l) => {
                    pending.tile_groups.push(data.to_vec());
                    l
                }
                Err(e) => {
                    self.pending = None;
                    return Err(e);
                }
            }
        };
        if last {
            if let Some(pending) = self.pending.take() {
                self.dispatch_frame(pending, pts)?;
            }
        }
        Ok(())
    }

    fn show_existing(&mut self, h: &FrameHeader, pts: i64) -> Result<()> {
        let slot = self.refs[h.frame_to_show].clone().ok_or_else(|| invalid("show_existing_frame of an empty reference slot"))?;
        if slot.state.frame_type == KEY_FRAME {
            for r in self.refs.iter_mut() {
                *r = Some(slot.clone());
            }
        }
        self.display.push_back(DisplayItem::Existing { slot, pts });
        self.drain_ready()
    }
}

impl Decoder for Av1Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        self.temporal_unit(&packet.data, packet.pts)?;
        self.drain_ready()?;
        Ok(std::mem::take(&mut self.out))
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        while !self.workers.is_empty() {
            self.join_oldest_worker()?;
            self.drain_ready()?;
        }
        while let Some(item) = self.display.pop_front() {
            let frame = match item {
                DisplayItem::Coded(slot) => slot.take_output()?,
                DisplayItem::Existing { slot, pts } => {
                    let (pic, _) = slot.wait_ready()?;
                    pack_frame(&pic, slot.state.grain.as_ref(), pts, &self.out_pool)?
                }
            };
            self.out.push(frame);
        }
        Ok(std::mem::take(&mut self.out))
    }

    fn reset(&mut self) -> bool {
        while !self.workers.is_empty() {
            let _ = self.workers.join_oldest();
        }
        // the sequence header stays: a keyframe packet repeats it, but one without would need it
        self.refs = Default::default();
        self.pending = None;
        self.display.clear();
        self.out.clear();
        true
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            self.out_pool.lock().unwrap_or_else(PoisonError::into_inner).give(v.planes);
        }
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.seq.as_ref().map(|s| s.color)
    }

    fn hdr_metadata(&self) -> Option<HdrMetadata> {
        Some(self.hdr).filter(|h| !h.is_empty())
    }
}
