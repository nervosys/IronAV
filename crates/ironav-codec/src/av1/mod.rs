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
pub mod motion;
pub mod mvpred;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon256;
pub mod obu;
pub mod qm_tables;
pub mod quant_tables;
mod rows;
pub mod scan_tables;
pub mod superres;
pub mod symbol;
pub mod tables;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use ironav_core::{ColorInfo, Decoder, Error, ErrorCode, Frame, HdrMetadata, Packet, PixelFormat, PlaneRecycler, PlaneSource, Result, SharedFrame, SharedVideoFrame, VideoFrame};

use crate::picture_workers::PictureWorkers;
use crate::plane_copy::{copy_u16_window, copy_u8_window, PlanePool};
use block::{Av1BufPool, FrameDec, FrameScratch, Pass, Picture, RowGate, RowPlane8};
use ipred::{Plane, Plane8};
use motion::MotionField;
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

#[derive(Default)]
struct StreamPfScratch {
    prev_pre: [[Vec<u8>; 2]; 3],
    next_pre: [[Vec<u8>; 2]; 3],
    sub_prev: [[Vec<u8>; 2]; 3],
    cdef_in: [Vec<u8>; 3],
}

/// Ensures `pic.mark_ready_y(usize::MAX)` fires even on early return or panic so dependent inter
/// frames waiting on `pic.wait_y(...)` never deadlock.
struct ReadyGuard<'a> {
    pic: &'a Picture,
}

impl Drop for ReadyGuard<'_> {
    fn drop(&mut self) {
        self.pic.mark_ready_y(usize::MAX);
    }
}

std::thread_local! {
    static PF8: std::cell::RefCell<StreamPfScratch> = std::cell::RefCell::new(StreamPfScratch::default());
}

/// Zero-`PRE`-clone 64-row streaming postfilter for native 8-bit non-superres frames: streams
/// deblock -> CDEF -> loop restoration stripe-by-stripe in L2 cache (~200 KB total) and updates
/// `pic.mark_ready_y(...)` after every 64-luma-row stripe so dependent frames overlap immediately.
///
/// Stripe `m` filters luma rows from `64 m - 8` and reads reconstructed rows up to about
/// `64 m + 80`, so it can run as soon as `64 m + 128` rows are reconstructed (`ready`), which lets
/// `reconstruct_streaming` interleave it with reconstruction.
struct StreamPf {
    sc: StreamPfScratch,
    m: usize,
    any: bool,
    has_lf: bool,
    has_cdef: bool,
    uses_lr: bool,
    num_planes: usize,
    need_plane_pre: [bool; 3],
    need_plane_cdef: [bool; 3],
    height: usize,
    mi_rows: usize,
    grid_h: usize,
    ss: [usize; 2],
    strides: [usize; 3],
}

impl StreamPf {
    fn new(f: &FrameDec, pic: &Picture) -> Self {
        let has_lf = f.h.lf_level[0] != 0 || f.h.lf_level[1] != 0;
        let num_planes = f.num_planes;
        let cdef_n = 1usize << f.h.cdef_bits;
        let cdef_enabled = f.seq.enable_cdef && !f.h.coded_lossless && !f.h.allow_intrabc;
        let has_cdef_y = cdef_enabled && (0..cdef_n).any(|i| f.h.cdef_y_pri[i] != 0 || f.h.cdef_y_sec[i] != 0);
        let has_cdef_uv = cdef_enabled && num_planes > 1 && (0..cdef_n).any(|i| f.h.cdef_uv_pri[i] != 0 || f.h.cdef_uv_sec[i] != 0);
        let has_cdef = (has_cdef_y || has_cdef_uv) && !f.cdef_idx.iter().all(|&i| i < 0);
        // The CDEF direction is searched on luma whenever any primary strength is set, chroma's
        // included (see `cdef_stripe_u8`), so luma's input is needed even when luma is not filtered.
        let cdef_reads_y = has_cdef_y || (cdef_enabled && num_planes > 1 && (0..cdef_n).any(|i| f.h.cdef_uv_pri[i] != 0));
        let uses_lr = f.h.uses_lr;
        let need_plane_pre = [
            cdef_reads_y || f.h.lr_type[0] != lr::RESTORE_NONE,
            num_planes > 1 && (has_cdef_uv || f.h.lr_type[1] != lr::RESTORE_NONE),
            num_planes > 2 && (has_cdef_uv || f.h.lr_type[2] != lr::RESTORE_NONE),
        ];
        let need_plane_cdef = [cdef_reads_y, has_cdef_uv, has_cdef_uv];
        let strides = [pic.planes8[0].stride, pic.planes8[1].stride, pic.planes8[2].stride];
        let any = has_lf || has_cdef || uses_lr;
        let mut sc = if any { PF8.with(|cell| std::mem::take(&mut *cell.borrow_mut())) } else { StreamPfScratch::default() };
        if has_cdef || uses_lr {
            for p in 0..num_planes {
                if !need_plane_pre[p] {
                    continue;
                }
                let st = strides[p];
                for r in 0..2 {
                    sc.prev_pre[p][r].resize(st, 0);
                    sc.next_pre[p][r].resize(st, 0);
                    if need_plane_cdef[p] {
                        sc.sub_prev[p][r].resize(st, 0);
                    }
                }
            }
        }
        StreamPf {
            sc,
            m: 0,
            any,
            has_lf,
            has_cdef,
            uses_lr,
            num_planes,
            need_plane_pre,
            need_plane_cdef,
            height: f.h.height as usize,
            mi_rows: f.h.mi_rows,
            grid_h: f.h.mi_rows * 4,
            ss: f.ss,
            strides,
        }
    }

    /// Whether the next stripe can run once `done` luma rows are reconstructed.
    fn ready(&self, done: usize) -> bool {
        self.any && 64 * self.m < self.grid_h + 8 && done >= (64 * self.m + 128).min(self.grid_h)
    }

    /// Runs the remaining stripes and releases every row.
    fn finish(mut self, f: &FrameDec, pic: &Picture) {
        while self.any && 64 * self.m < self.grid_h + 8 {
            self.step(f, pic);
        }
        pic.mark_ready_y(self.height);
    }

    /// Filters stripe `m` and releases the rows above its last 8.
    fn step(&mut self, f: &FrameDec, pic: &Picture) {
        let StreamPf { has_lf, has_cdef, uses_lr, num_planes, need_plane_pre, need_plane_cdef, height, mi_rows, grid_h: _, ss, strides, m, .. } = *self;
        let sc = &mut self.sc;
        self.m += 1;
        let ss_y = 64 * m as isize - 8;
        let y0_luma = ss_y.max(0) as usize;
        let y0s = [y0_luma, y0_luma >> ss[1], y0_luma >> ss[1]];

        // SAFETY: this thread is the sole postfilter writer; `pic.ready_y <= y0_luma`, so
        // `tail_mut(y0s[p])` is strictly disjoint from all readers' `prefix(<= y0s[p])`.
        let mut tails: [&mut [u8]; 3] = unsafe {
            [
                pic.planes8[0].tail_mut(y0s[0]),
                pic.planes8[1].tail_mut(y0s[1]),
                pic.planes8[2].tail_mut(y0s[2]),
            ]
        };

        // 1) Deblock band `m` (Pass 0 shifted +2 MI rows ahead so Pass 1 never reads
        //    un-vertically-filtered pixels and never writes into rows < y0s[p]).
        if has_lf {
            let v0 = if m == 0 { 0 } else { (16 * m + 2).min(mi_rows) };
            let v1 = (16 * m + 18).min(mi_rows);
            let h0 = (16 * m).min(mi_rows);
            let h1 = (16 * m + 16).min(mi_rows);
            if v0 < v1 || h0 < h1 {
                lf::deblock_band_u8(f, &mut tails, strides, y0s, v0..v1, h0..h1);
            }
        }

        // 2) Save the bottom 2 deblocked rows of stripe `m` for stripe `m + 1`'s CDEF & LR.
        let r0 = y0_luma / 4;
        let r1 = ((64 * m + 56) / 4).min(mi_rows);
        if has_cdef || uses_lr {
            for p in 0..num_planes {
                if !need_plane_pre[p] {
                    continue;
                }
                let sy = if p == 0 { 0 } else { ss[1] };
                let st = strides[p];
                let y0 = y0s[p];
                let next_ss = (64 * (m + 1) - 8) >> sy;
                if next_ss <= pic.planes8[p].rows() && next_ss >= y0 + 2 {
                    let ra = next_ss - 2 - y0;
                    let rb = next_ss - 1 - y0;
                    sc.next_pre[p][0][..st].copy_from_slice(&tails[p][ra * st..(ra + 1) * st]);
                    sc.next_pre[p][1][..st].copy_from_slice(&tails[p][rb * st..(rb + 1) * st]);
                }
            }
        }

        // 3) Run CDEF in 16-luma-row L1D-hot sub-strips (<= 38 KB `cdef_in` vs 130 KB),
        //    writing directly into `tails[p]` and leaving rows `>= se + 1` untouched for LR.
        let stripe_has_cdef = has_cdef && r0 < r1 && {
            let cr0 = r0 >> 4;
            let cr1 = ((r1 - 1) >> 4).min(f.h.mi_rows.div_ceil(16).saturating_sub(1));
            let mut any = false;
            for cr in cr0..=cr1 {
                let row_slice = &f.cdef_idx[cr * f.cdef_stride..(cr + 1) * f.cdef_stride];
                if row_slice.iter().any(|&v| {
                    v >= 0 && {
                        let u = v as usize;
                        f.h.cdef_y_pri[u] != 0
                            || f.h.cdef_y_sec[u] != 0
                            || (num_planes > 1 && (f.h.cdef_uv_pri[u] != 0 || f.h.cdef_uv_sec[u] != 0))
                    }
                }) {
                    any = true;
                    break;
                }
            }
            any
        };
        if stripe_has_cdef {
            if m > 0 {
                for p in 0..num_planes {
                    if need_plane_cdef[p] {
                        let st = strides[p];
                        sc.sub_prev[p][0][..st].copy_from_slice(&sc.prev_pre[p][0][..st]);
                        sc.sub_prev[p][1][..st].copy_from_slice(&sc.prev_pre[p][1][..st]);
                    }
                }
            }
            let mut sr0 = r0;
            while sr0 < r1 {
                let sr1 = (sr0 + 4).min(r1);
                let sub_y0_luma = sr0 * 4;
                let sub_y0s = [sub_y0_luma, sub_y0_luma >> ss[1], sub_y0_luma >> ss[1]];
                for p in 0..num_planes {
                    if !need_plane_cdef[p] {
                        continue;
                    }
                    let sy = if p == 0 { 0 } else { ss[1] };
                    let st = strides[p];
                    let rel_y = sub_y0s[p] - y0s[p];
                    let sh_cdef = (((sr1 - sr0 + 1) & !1) * 4) >> sy;
                    let need = (sh_cdef + 4) * st;
                    if sc.cdef_in[p].len() < need {
                        sc.cdef_in[p].resize(need, 0);
                    }
                    let cin = &mut sc.cdef_in[p][..need];
                    if sub_y0s[p] >= 2 {
                        cin[..st].copy_from_slice(&sc.sub_prev[p][0][..st]);
                        cin[st..2 * st].copy_from_slice(&sc.sub_prev[p][1][..st]);
                    }
                    let avail_rows = (tails[p].len() / st.max(1)).saturating_sub(rel_y);
                    let copy_rows = (sh_cdef + 2).min(avail_rows);
                    if copy_rows > 0 {
                        cin[2 * st..(2 + copy_rows) * st].copy_from_slice(&tails[p][rel_y * st..(rel_y + copy_rows) * st]);
                    }
                    if sr1 < r1 && sh_cdef >= 2 {
                        sc.sub_prev[p][0][..st].copy_from_slice(&cin[sh_cdef * st..(sh_cdef + 1) * st]);
                        sc.sub_prev[p][1][..st].copy_from_slice(&cin[(sh_cdef + 1) * st..(sh_cdef + 2) * st]);
                    }
                }
                let [t0, t1, t2] = &mut tails;
                let mut sub_tails: [&mut [u8]; 3] = [
                    &mut t0[(sub_y0s[0] - y0s[0]) * strides[0]..],
                    &mut t1[(sub_y0s[1] - y0s[1]) * strides[1]..],
                    &mut t2[(sub_y0s[2] - y0s[2]) * strides[2]..],
                ];
                let cin_refs: [&[u8]; 3] = [&sc.cdef_in[0], &sc.cdef_in[1], &sc.cdef_in[2]];
                cdef::cdef_stripe_u8(f, &cin_refs, &mut sub_tails, strides, sub_y0s, sr0, sr1);
                sr0 = sr1;
            }
        }

        // 4) Run Loop Restoration on stripe `m`, reading CDEF output from `tails[p]` inside
        //    `[ss, se]`, `prev_pre` above `ss`, and untouched deblocked `tails[p]` below `se`.
        if uses_lr {
            for p in 0..num_planes {
                if f.h.lr_type[p] == lr::RESTORE_NONE {
                    continue;
                }
                let sy = if p == 0 { 0 } else { ss[1] };
                let ph = (height + sy) >> sy;
                let ss_p = (64 * m as isize - 8) >> sy;
                if ss_p >= ph as isize {
                    continue;
                }
                let se_p = ss_p + (64 >> sy) as isize - 1;
                let y0 = y0s[p];
                let y1 = (se_p.min(ph as isize - 1)) as usize;
                let sh_lr = y1 + 1 - y0;
                let st = strides[p];
                let (band, rest) = tails[p].split_at_mut(sh_lr * st);
                let pre_above = [&sc.prev_pre[p][0][..], &sc.prev_pre[p][1][..]];
                let pre_below = if rest.len() >= 2 * st {
                    [&rest[..st], &rest[st..2 * st]]
                } else if rest.len() >= st {
                    [&rest[..st], &rest[..st]]
                } else {
                    [&[][..], &[][..]]
                };
                lr::lr_stripe_u8_inplace(f, p, m, band, st, pre_above, pre_below);
            }
        }

        if has_cdef || uses_lr {
            std::mem::swap(&mut sc.prev_pre, &mut sc.next_pre);
        }
        let _ = tails;
        pic.mark_ready_y((64 * m + 56).min(height));
    }
}

impl Drop for StreamPf {
    fn drop(&mut self) {
        if self.any {
            let sc = std::mem::take(&mut self.sc);
            PF8.with(|cell| *cell.borrow_mut() = sc);
        }
    }
}

/// Filters a fully reconstructed frame (see `StreamPf`).
fn postfilter_u8_streaming(f: &FrameDec, pic: &Picture) {
    let _done_guard = ReadyGuard { pic };
    StreamPf::new(f, pic).finish(f, pic);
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

/// What a `SharedSlot`'s frame has published so far.
#[derive(Default)]
struct Published {
    pic: Option<Arc<Picture>>,
    cdfs: Option<Arc<Cdfs>>,
    /// Set once the frame and every frame it refers to are parsed, or have failed.
    parsed: Option<std::result::Result<(), String>>,
}

/// Reference slot shared between the parser thread and frame-parallel worker threads.
/// Header metadata (`state`) is known immediately on submission. The frame then publishes, in turn:
/// - its picture, before anything is in it (`wait_pic`): the motion vectors and pixels have gates
///   of their own, which open row by row as the frame is parsed and reconstructed;
/// - its CDFs, with the segment ids, once it is parsed (`wait_cdfs`);
/// - whether all of that was sound (`wait_parsed`): a frame that a damaged one led astray may
///   itself have parsed without an error;
/// - the packed output `Frame`, separately.
///
/// A frame only ever waits for frames before it in decoding order, so some frame can always go on.
struct SharedSlot {
    state: RefState,
    parsed: AtomicBool,
    data: Mutex<Published>,
    cv: Condvar,
    output_ready: AtomicBool,
    output: Mutex<Option<Result<SharedFrame>>>,
    output_cv: Condvar,
}

impl SharedSlot {
    fn new(state: RefState) -> Self {
        Self {
            state,
            parsed: AtomicBool::new(false),
            data: Mutex::default(),
            cv: Condvar::new(),
            output_ready: AtomicBool::new(false),
            output: Mutex::new(None),
            output_cv: Condvar::new(),
        }
    }

    #[inline]
    fn is_parsed(&self) -> bool {
        self.parsed.load(Ordering::Acquire)
    }

    #[inline]
    fn is_output_ready(&self) -> bool {
        self.output_ready.load(Ordering::Acquire)
    }

    fn publish(&self, set: impl FnOnce(&mut Published)) {
        let mut g = self.data.lock().unwrap_or_else(PoisonError::into_inner);
        set(&mut g);
        self.parsed.store(g.parsed.is_some(), Ordering::Release);
        self.cv.notify_all();
    }

    fn publish_pic(&self, pic: Arc<Picture>) {
        self.publish(|p| p.pic = Some(pic));
    }

    fn publish_cdfs(&self, cdfs: Arc<Cdfs>) {
        self.publish(|p| p.cdfs = Some(cdfs));
    }

    fn publish_parsed(&self) {
        self.publish(|p| p.parsed = Some(Ok(())));
    }

    /// Waits until `get` finds what it looks for, or the frame has failed without it.
    fn wait<T>(&self, get: impl Fn(&Published) -> Option<T>) -> Result<T> {
        let mut g = self.data.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(v) = get(&g) {
                return Ok(v);
            }
            if let Some(Err(msg)) = &g.parsed {
                return Err(invalid(msg));
            }
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn wait_pic(&self) -> Result<Arc<Picture>> {
        self.wait(|p| p.pic.clone())
    }

    fn wait_cdfs(&self) -> Result<Arc<Cdfs>> {
        self.wait(|p| p.cdfs.clone())
    }

    fn wait_parsed(&self) -> Result<()> {
        self.wait(|p| p.parsed.as_ref().filter(|r| r.is_ok()).map(|_| ()))
    }

    fn publish_output(&self, output: Result<SharedFrame>) {
        let mut g = self.output.lock().unwrap_or_else(PoisonError::into_inner);
        *g = Some(output);
        self.output_ready.store(true, Ordering::Release);
        self.output_cv.notify_all();
    }

    fn fail(&self, msg: String) {
        let mut pic = None;
        self.publish(|p| {
            p.parsed.get_or_insert_with(|| Err(msg.clone()));
            pic = p.pic.clone();
        });
        // nothing writes to the picture any more, and later frames may be waiting for its rows
        if let Some(pic) = pic {
            pic.open();
        }
        {
            let mut g = self.output.lock().unwrap_or_else(PoisonError::into_inner);
            if g.is_none() {
                *g = Some(Err(invalid(&msg)));
                self.output_ready.store(true, Ordering::Release);
                self.output_cv.notify_all();
            }
        }
    }

    fn take_output(&self) -> Result<SharedFrame> {
        let mut g = self.output.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(res) = g.take() {
                return res;
            }
            if self.is_output_ready() {
                return Err(invalid("AV1 missing output frame"));
            }
            g = self.output_cv.wait(g).unwrap_or_else(PoisonError::into_inner);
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
    fn is_ready_to_emit(&self) -> bool {
        match self {
            DisplayItem::Coded(s) => s.is_output_ready(),
            DisplayItem::Existing { slot, .. } => slot.is_parsed(),
        }
    }
}

/// Decodes `tiles` (tile numbers and data) on up to `threads` threads: each tile from `cdf` into
/// a worker of its own (`FrameShared::tile_worker`), which then writes its outputs into the
/// tile's part of `f` (`FrameDec::split_outputs`).
///
/// In the parse pass the workers, from `pool`, only parse: each into a record set from `spare`, which
/// then goes to `f.tile_recs` for the second pass.
///
/// The context update tile goes first: later frames wait for its CDFs, and encoders tend to choose
/// the longest tile. `early` takes those CDFs as soon as they are known, in place of the caller.
#[allow(clippy::too_many_arguments)]
fn decode_tiles_par(f: &mut FrameDec, cdf: &Cdfs, tiles: &[(usize, &[u8])], threads: usize, spare: &mut Vec<block::BlockRecs>, pool: &Av1BufPool, early: Option<TakeCdfs>) -> Vec<(usize, Result<Option<Box<Cdfs>>>)> {
    let cols = f.h.tile_cols;
    let ctx_tile = f.h.context_update_tile_id;
    let first = tiles.iter().position(|t| t.0 == ctx_tile).unwrap_or(0);
    let shared = f.shared();
    let parse = f.pass == Pass::Parse;
    let recs: Vec<Mutex<block::BlockRecs>> = tiles.iter().map(|_| Mutex::new(if parse { spare.pop().unwrap_or_default() } else { Default::default() })).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    type Done = (usize, Result<Option<Box<Cdfs>>>, [lr::Units; 3], [usize; 4], block::BlockRecs);
    let mut done: Vec<Done> = {
        let outs: Vec<Mutex<Option<block::TileOut>>> = f.split_outputs().into_iter().map(|o| Mutex::new(Some(o))).collect();
        let nworkers = threads.min(tiles.len()).min(crate::pool::threads()).max(1);
        let buckets: Vec<Mutex<Vec<Done>>> = (0..nworkers).map(|_| Mutex::new(Vec::new())).collect();
        crate::pool::run(nworkers, |wi| {
            let mut out = Vec::new();
            loop {
                let i = match next.fetch_add(1, Ordering::Relaxed) {
                    0 => first,
                    n if n <= first => n - 1,
                    n => n,
                };
                let Some(&(tn, data)) = tiles.get(i) else { break };
                let mut w = if parse {
                    let r = std::mem::take(&mut *recs[i].lock().unwrap_or_else(PoisonError::into_inner));
                    shared.parse_worker(tn / cols, tn % cols, r, pool)
                } else {
                    Box::new(shared.tile_worker(tn / cols, tn % cols))
                };
                let res = w.decode_tile(data, tn / cols, tn % cols, Box::new(cdf.clone())).map(|out| match early {
                    Some(take) if tn == ctx_tile => {
                        take(out);
                        None
                    }
                    _ => Some(out),
                });
                if res.is_ok() {
                    if let Some(mut o) = outs[tn].lock().ok().and_then(|mut o| o.take()) {
                        w.write_out(&mut o);
                    }
                }
                let reuse = parse && res.is_ok();
                out.push((i, res, std::mem::take(&mut w.lr), w.tile, w.take_recs()));
                if reuse {
                    pool.give_parser(w);
                }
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
        .map(|(i, res, lr, tile, recs)| {
            if res.is_ok() {
                f.merge_lr(&lr, tile);
            }
            if parse {
                f.tile_recs.push(recs);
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

/// Takes the context update tile's CDFs from whichever thread decoded it.
type TakeCdfs<'a> = &'a (dyn Fn(Box<Cdfs>) + Sync);

/// Decodes one tile group into `f` from `cdf`, updating `saved` when the context update tile runs.
/// When `owned_cdf` is `Some` and the tile group has a single tile (`tiles.len() == 1`), moves
/// `owned_cdf` directly into `decode_tile` without cloning the 40 KB `Cdfs` table.
/// `early`, if it is called, gets the CDFs that `saved` would.
#[allow(clippy::too_many_arguments)]
fn decode_tile_group(f: &mut FrameDec, cdf: Option<&Cdfs>, owned_cdf: &mut Option<Box<Cdfs>>, saved: &mut Option<Box<Cdfs>>, data: &[u8], threads: usize, spare: &mut Vec<block::BlockRecs>, pool: &Av1BufPool, early: Option<TakeCdfs>) -> Result<()> {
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
        let base = cdf.unwrap_or_else(|| owned_cdf.as_deref().expect("cdf"));
        for (tn, res) in decode_tiles_par(f, base, &tiles, threads, spare, pool, early) {
            let out = res?;
            if tn == ctx_tile {
                *saved = out;
            }
        }
    } else if tiles.len() == 1 {
        let (tn, tile) = tiles[0];
        let tile_cdf = owned_cdf.take().unwrap_or_else(|| Box::new(cdf.expect("cdf").clone()));
        let out = f.decode_tile(tile, tn / cols, tn % cols, tile_cdf)?;
        if tn == ctx_tile {
            *saved = Some(out);
        }
    } else {
        let base = cdf.unwrap_or_else(|| owned_cdf.as_deref().expect("cdf"));
        for (tn, tile) in tiles {
            let out = f.decode_tile(tile, tn / cols, tn % cols, Box::new(base.clone()))?;
            if tn == ctx_tile {
                *saved = Some(out);
            }
        }
    }
    Ok(())
}

/// Packs a decoded `Picture` (with optional film grain) into an output `Frame`, reusing plane
/// buffers from `out_pool`.
fn pack_frame(p: &Picture, grain: Option<&film_grain::FilmGrain>, pts: i64, buf_pool: &Av1BufPool, out_pool: &Mutex<PlanePool>) -> Result<Frame> {
    p.wait_y(p.height);
    if p.is_u8() && grain.is_none() && !p.rgb {
        let pix_fmt = match (p.mono, p.ss) {
            (true, _) => PixelFormat::Gray8,
            (false, [1, 1]) => PixelFormat::Yuv420p,
            (false, [1, 0]) => PixelFormat::Yuv422p,
            (false, [0, 0]) => PixelFormat::Yuv444p,
            _ => return Err(unsupported("this subsampling has no output format")),
        };
        let nplanes = if p.mono { 1 } else { 3 };
        let mut planes = Vec::with_capacity(nplanes);
        for pl in 0..nplanes {
            let (w, h) = if pl == 0 { (p.width, p.height) } else { ((p.width + p.ss[0]) >> p.ss[0], (p.height + p.ss[1]) >> p.ss[1]) };
            let src = &p.planes8[pl];
            let cap_hint = (src.rows() * src.stride).max(w * h);
            let buf = buf_pool.take_u8_out(cap_hint);
            // SAFETY: `p.wait_y(p.height)` above guarantees all rows are finalized and immutable.
            let slice = unsafe { src.prefix(src.rows()) };
            planes.push(copy_u8_window(buf, slice, src.stride, (0, 0), (w, h)));
        }
        return Ok(Frame::Video(VideoFrame { width: p.width as u32, height: p.height as u32, pix_fmt, pts, planes }));
    }
    let wide_tmp;
    let base_planes: &[Plane; 3] = if p.is_u8() {
        wide_tmp = p.to_u16_planes();
        &wide_tmp
    } else {
        &p.planes
    };
    let grained;
    let pix: &[Plane; 3] = match grain {
        Some(g) => {
            grained = film_grain::apply(g, base_planes, p.width, p.height, p.bd, if p.mono { 1 } else { 3 }, p.rgb);
            &grained
        }
        None => base_planes,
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

/// Returns the planes of frames from `pack_frame` (wider than 8 bits) to `out_pool`.
struct OutPoolRecycler(Arc<Mutex<PlanePool>>);

impl PlaneRecycler for OutPoolRecycler {
    fn recycle(&self, planes: Vec<Vec<u8>>) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).give(planes);
    }
}

fn is_u8_format(pix_fmt: PixelFormat) -> bool {
    matches!(pix_fmt, PixelFormat::Gray8 | PixelFormat::Yuv420p | PixelFormat::Yuv422p | PixelFormat::Yuv444p)
}

/// A frame the decoder owns, whose planes go back to the pool they came from (as
/// `Decoder::recycle` would send them) when the last holder drops them.
fn owned_frame(frame: Frame, buf_pool: &Arc<Av1BufPool>, out_pool: &Arc<Mutex<PlanePool>>) -> SharedFrame {
    match frame {
        Frame::Video(v) if is_u8_format(v.pix_fmt) => SharedFrame::Video(SharedVideoFrame::with_recycler(v, buf_pool.clone())),
        Frame::Video(v) => SharedFrame::Video(SharedVideoFrame::with_recycler(v, Arc::new(OutPoolRecycler(out_pool.clone())))),
        other => SharedFrame::from(other),
    }
}

/// `pic` as an output frame that reads its planes, when it can: 8-bit YUV or grey without film
/// grain, with rows exactly as long as the output's (the width a multiple of the superblock).
/// Waits for the whole picture first: once it is complete nothing writes to it again.
fn lend_picture(pic: &Arc<Picture>, grain: Option<&film_grain::FilmGrain>, pts: i64) -> Option<SharedFrame> {
    if grain.is_some() || !pic.is_u8() || pic.rgb {
        return None;
    }
    let pix_fmt = match (pic.mono, pic.ss) {
        (true, _) => PixelFormat::Gray8,
        (false, [1, 1]) => PixelFormat::Yuv420p,
        (false, [1, 0]) => PixelFormat::Yuv422p,
        (false, [0, 0]) => PixelFormat::Yuv444p,
        _ => return None,
    };
    let (w, h) = (pic.width, pic.height);
    let (cw, ch) = ((w + pic.ss[0]) >> pic.ss[0], (h + pic.ss[1]) >> pic.ss[1]);
    let planes = if pic.mono { 1 } else { 3 };
    let ranges: Vec<_> = (0..planes).map(|pl| if pl == 0 { 0..w * h } else { 0..cw * ch }).collect();
    let fits = |pl: usize, w: usize, h: usize| pic.planes8[pl].stride == w && pic.planes8[pl].rows() >= h;
    if !fits(0, w, h) || (!pic.mono && !(fits(1, cw, ch) && fits(2, cw, ch))) {
        return None;
    }
    pic.wait_y(h);
    let source: Arc<dyn PlaneSource> = pic.clone();
    Some(SharedFrame::Video(SharedVideoFrame::new(w as u32, h as u32, pix_fmt, pts, source, ranges)))
}

struct ActiveGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

struct FrameJob {
    seq: SequenceHeader,
    h: FrameHeader,
    tile_groups: Vec<Vec<u8>>,
    pts: i64,
    primary: Option<Arc<SharedSlot>>,
    ref_slots: [Option<Arc<SharedSlot>>; 7],
    slot: Arc<SharedSlot>,
    max_threads: usize,
    active_running: Arc<AtomicUsize>,
    buf_pool: Arc<Av1BufPool>,
    out_pool: Arc<Mutex<PlanePool>>,
    /// Shown reference frames lend their pictures to the output (`decode_shared`).
    share: bool,
}

/// Reconstructs a frame the parse pass has read (`Pass::Parse`) into `pic`'s planes, which were
/// the frame's own and were published, unwritten, with its CDFs and motion vectors so dependent
/// frames could start parsing. Filters each stripe as soon as the rows it reads are
/// reconstructed and releases its rows, so dependent frames' motion compensation follows the
/// reconstruction down the picture instead of waiting for all of it.
fn reconstruct_streaming(f: &mut FrameDec, pic: &Picture) -> Result<()> {
    /// Lends `pic`'s rows from `row0` on to `f` as its planes, and takes them back without
    /// freeing them (`pic` owns them) however reconstruction ends; on a panic it also releases
    /// the rows dependent frames may be waiting on.
    struct Lend<'a> {
        f: &'a mut FrameDec,
        pic: &'a Picture,
    }
    impl Lend<'_> {
        fn lend(&mut self, row0: usize) {
            for (p, (dst, src)) in self.f.planes8.iter_mut().zip(&self.pic.planes8).enumerate() {
                let r0 = if p == 0 { row0 } else { row0 >> self.f.ss[1] };
                // SAFETY: readers only read rows below `pic`'s row gate, after `wait_y`, and the
                // gate stays below `row0` (see `reconstruct_streaming`); this thread is the only
                // writer. The `Vec` borrows `pic`'s allocation: `take_back` forgets it before
                // anything else touches these rows, and nothing resizes a plane while decoding.
                let data = unsafe {
                    let tail = src.tail_mut(r0);
                    Vec::from_raw_parts(tail.as_mut_ptr(), tail.len(), tail.len())
                };
                std::mem::forget(std::mem::replace(dst, Plane8 { data, stride: src.stride }));
                self.f.row_base[p] = r0;
            }
        }
        fn take_back(&mut self) {
            for p in &mut self.f.planes8 {
                std::mem::forget(std::mem::replace(p, Plane8::new(0, 0)));
            }
        }
    }
    impl Drop for Lend<'_> {
        fn drop(&mut self) {
            self.take_back();
            self.f.end_reconstruct();
            if std::thread::panicking() {
                self.pic.mark_ready_y(usize::MAX);
            }
        }
    }
    let mut pf = StreamPf::new(f, pic);
    let height = f.h.height as usize;
    let mut lend = Lend { f, pic };
    lend.f.begin_reconstruct();
    // `lend` keeps the planes empty between rows: the parse pass never wrote them.
    lend.take_back();
    let mut top = 0usize;
    loop {
        // Intra prediction reads the row above the superblock row; lend from 8 rows up to keep
        // chroma rows whole. Every stripe run so far released only rows above `top - 64`.
        lend.lend(top.saturating_sub(8));
        let done = lend.f.reconstruct_sb_row();
        lend.take_back();
        let Some(done) = done? else { break };
        if pf.any {
            while pf.ready(done) {
                pf.step(lend.f, pic);
            }
        } else {
            pic.mark_ready_y(done.min(height));
        }
        top = done;
    }
    drop(lend);
    pf.finish(f, pic);
    Ok(())
}

fn run_frame_job(job: FrameJob) -> Option<Error> {
    let mut guard = SlotGuard { slot: job.slot.clone(), published: false };
    let res = (|| -> Result<()> {
        // Wait for dependencies BEFORE taking/touching frame working buffers or counting active cores.
        // The primary reference has to be parsed; the others only have to have begun.
        let primary_pair = match &job.primary {
            Some(ps) => Some((ps.wait_pic()?, ps.wait_cdfs()?)),
            None => None,
        };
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
                        None => rs.wait_pic()?,
                    });
                }
            }
        }

        // Track how many frame workers are actively computing (not asleep waiting for their references) so
        // critical-path bottleneck frames (keyframes, ARFs, Golden frames) dynamically fan out
        // tile decode and postfilter across all idle cores without oversubscribing.
        job.active_running.fetch_add(1, Ordering::AcqRel);
        let active_guard = ActiveGuard { active: job.active_running.clone() };
        let spare_threads = |max_t: usize, act: &AtomicUsize| -> usize {
            if max_t <= 1 {
                1
            } else {
                (max_t / act.load(Ordering::Acquire).max(1)).max(1)
            }
        };

        let single_tile_reuse = job.tile_groups.len() == 1 && job.h.num_tiles() == 1 && !job.h.disable_frame_end_update_cdf;
        let cdf_ref: Option<Arc<Cdfs>>;
        let mut owned_cdf: Option<Box<Cdfs>>;
        if single_tile_reuse {
            owned_cdf = Some(match &primary_pair {
                Some((_, c)) => Box::new((**c).clone()),
                None => Cdfs::new(job.h.base_q_idx),
            });
            cdf_ref = primary_pair.as_ref().map(|(_, c)| c.clone());
        } else {
            cdf_ref = None;
            owned_cdf = Some(match &primary_pair {
                Some((_, c)) => Box::new((**c).clone()),
                None => Cdfs::new(job.h.base_q_idx),
            });
        }

        // The workers share a pool of scratch, so there are only as many as frames decoding at once
        // (they wait for their references without one), and each is reused while still warm.
        let mut scratch = job.buf_pool.take_frame_scratch();
        let res = (|| -> Result<()> {
            let sc: &mut FrameScratch = &mut scratch;
            let mut f = FrameDec::new_reused(job.seq, job.h, &job.buf_pool, sc);
            for (i, rp) in resolved_refs.into_iter().enumerate() {
                f.refs[i + 1] = rp;
            }
            if let Some((ref ppic, _)) = primary_pair {
                if ppic.mi_rows == f.h.mi_rows && ppic.mi_cols == f.h.mi_cols && !ppic.seg_ids().is_empty() {
                    f.prev_seg = Some(ppic.clone());
                }
            }
            if f.h.use_ref_frame_mvs {
                f.motion = Arc::new(MotionField::new(&f.seq, &f.h, &f.refs));
            }

            // Reference frames parse first and publish their CDFs and motion vectors, then
            // reconstruct, so the frames that depend on them start parsing a whole
            // reconstruction earlier. Intra block copy predicts from the frame as it is parsed,
            // so those frames decode in one pass.
            //
            // The parse pass gives each tile a worker, which writes no pixels. Otherwise tiles
            // decode one after another in the frame's own buffers: the other threads have other
            // frames to decode. Workers that reconstruct too allocate and copy a frame's worth of buffers,
            // and hold dependent frames back until every tile is done. They are for a key frame
            // of many tiles that is decoding alone, and for the frames of more than 8 bits,
            // whose rows are not released as they are done.
            let alone = job.active_running.load(Ordering::Acquire) <= 1;
            let tile_workers = job.max_threads > 1 && (!f.use_u8 || (alone && f.h.frame_is_intra() && f.h.num_tiles() >= 4));
            let is_ref = f.h.refresh_frame_flags != 0;
            let two_pass = f.use_u8 && is_ref && !(tile_workers && f.h.num_tiles() > 1) && !f.h.allow_intrabc;
            if is_ref && !f.h.frame_is_intra() {
                f.mv_out = Some(Arc::new(job.buf_pool.take_mvs(f.h.mi_rows, f.h.mi_cols)));
            }
            let picture = |f: &mut FrameDec, rows: usize| Picture {
                width: f.h.upscaled_width as usize,
                height: f.h.height as usize,
                bd: f.bd,
                ss: f.ss,
                mono: f.num_planes == 1,
                rgb: f.seq.rgb,
                planes: std::mem::replace(&mut f.planes, [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)]),
                planes8: std::mem::replace(&mut f.planes8, [Plane8::new(0, 0), Plane8::new(0, 0), Plane8::new(0, 0)]).map(RowPlane8::from_plane8),
                gate: RowGate::new(rows),
                frame_type: f.h.frame_type,
                order_hint: f.h.order_hint,
                saved_hints: f.h.order_hints,
                mi_rows: f.h.mi_rows,
                mi_cols: f.h.mi_cols,
                mvs: f.mv_out.clone().unwrap_or_default(),
                seg_ids: Default::default(),
                pool: Some(job.buf_pool.clone()),
            };
            // Whether every frame this one read from was sound. Only known once they are parsed.
            let refs_parsed = || job.primary.iter().chain(job.ref_slots.iter().flatten()).try_for_each(|s| s.wait_parsed());
            // The picture goes out before it is parsed, so later frames can follow the parsing for
            // its motion vectors. (Several tile groups may repeat or leave out tiles: those wait.)
            let mut early = None;
            if two_pass {
                f.pass = Pass::Parse;
                if job.tile_groups.len() == 1 {
                    let pic = Arc::new(picture(&mut f, 0));
                    job.slot.publish_pic(pic.clone());
                    early = Some(pic);
                }
            }
            let mut saved: Option<Box<Cdfs>> = None;
            // Later frames can start from the CDFs before the other tiles are parsed, unless they
            // need the segment ids too.
            let early_cdfs = AtomicBool::new(false);
            let publish_early = |mut c: Box<Cdfs>| {
                c.clear_counts();
                early_cdfs.store(true, Ordering::Release);
                job.slot.publish_cdfs(Arc::from(c));
            };
            let take_cdfs: Option<TakeCdfs> = match &early {
                Some(pic) if !f.h.seg_enabled && !f.h.disable_frame_end_update_cdf => {
                    let _ = pic.seg_ids.set(Vec::new());
                    Some(&publish_early)
                }
                _ => None,
            };
            let dec_res = (|| -> Result<()> {
                let tile_threads = if tile_workers {
                    spare_threads(job.max_threads, &job.active_running)
                } else if two_pass {
                    // dependent frames wait for this parse, so its tiles are worth a thread each
                    job.max_threads
                } else {
                    1
                };
                if single_tile_reuse {
                    // Move `owned_cdf` directly into the single tile with zero extra 40 KB clone.
                    decode_tile_group(&mut f, None, &mut owned_cdf, &mut saved, &job.tile_groups[0], tile_threads, &mut sc.spare_recs, &job.buf_pool, take_cdfs)?;
                } else {
                    let base = owned_cdf.as_deref();
                    let mut no_take = None;
                    for tg in &job.tile_groups {
                        decode_tile_group(&mut f, base, &mut no_take, &mut saved, tg, tile_threads, &mut sc.spare_recs, &job.buf_pool, take_cdfs)?;
                    }
                }
                Ok(())
            })();
            if let Err(e) = dec_res {
                f.recycle_into(&job.buf_pool, sc);
                // a damaged reference is the cause to report, whatever it led to here
                refs_parsed()?;
                return Err(e);
            }
            if let Some(mvs) = &f.mv_out {
                mvs.open();
            }

            let show_frame = f.h.show_frame;
            let grain = f.h.grain.clone();
            if f.use_u8 && !is_ref {
                // Non-reference leaf frame (~50% of B-pyramid frames): nobody will ever reference
                // this picture, so skip CDF/seg_id/Arc publication and hand `planes8` directly into
                // the output `VideoFrame` with ZERO memcpy when `stride == width`!
                if let Err(e) = refs_parsed() {
                    f.recycle_into(&job.buf_pool, sc);
                    return Err(e);
                }
                let mut pic = picture(&mut f, 0);
                postfilter_u8_streaming(&f, &pic);
                f.recycle_into(&job.buf_pool, sc);
                drop(active_guard);
                if show_frame {
                    let nplanes = if pic.mono { 1 } else { 3 };
                    let can_zero_copy = grain.is_none()
                        && !pic.rgb
                        && pic.planes8[0].stride == pic.width
                        && (nplanes == 1 || pic.planes8[1].stride == ((pic.width + pic.ss[0]) >> pic.ss[0]));
                    let output = if can_zero_copy {
                        match (pic.mono, pic.ss) {
                            (true, _) => Some(PixelFormat::Gray8),
                            (false, [1, 1]) => Some(PixelFormat::Yuv420p),
                            (false, [1, 0]) => Some(PixelFormat::Yuv422p),
                            (false, [0, 0]) => Some(PixelFormat::Yuv444p),
                            _ => None,
                        }
                        .map(|pix_fmt| {
                            let mut planes = Vec::with_capacity(nplanes);
                            for pl in 0..nplanes {
                                let (w, h) = if pl == 0 {
                                    (pic.width, pic.height)
                                } else {
                                    ((pic.width + pic.ss[0]) >> pic.ss[0], (pic.height + pic.ss[1]) >> pic.ss[1])
                                };
                                let mut v = pic.planes8[pl].take_vec();
                                v.truncate(w * h);
                                planes.push(v);
                            }
                            Ok(Frame::Video(VideoFrame { width: pic.width as u32, height: pic.height as u32, pix_fmt, pts: job.pts, planes }))
                        })
                        .unwrap_or_else(|| pack_frame(&pic, grain.as_ref(), job.pts, &job.buf_pool, &job.out_pool))
                    } else {
                        pack_frame(&pic, grain.as_ref(), job.pts, &job.buf_pool, &job.out_pool)
                    };
                    job.slot.publish_output(output.map(|f| owned_frame(f, &job.buf_pool, &job.out_pool)));
                }
                guard.published = true;
                return Ok(());
            }

            let final_cdfs: Option<Arc<Cdfs>> = if early_cdfs.into_inner() {
                None
            } else if f.h.disable_frame_end_update_cdf {
                if let Some(mut c) = owned_cdf {
                    c.clear_counts();
                    Some(Arc::from(c))
                } else {
                    cdf_ref
                }
            } else if let Some(mut s) = saved {
                s.clear_counts();
                Some(Arc::from(s))
            } else if let Some(mut c) = owned_cdf {
                c.clear_counts();
                Some(Arc::from(c))
            } else {
                cdf_ref
            };

            let seg_ids = if !f.h.seg_enabled {
                Vec::new()
            } else if !f.h.seg_update_map {
                f.prev_seg.as_ref().map_or_else(Vec::new, |p| p.seg_ids().to_vec())
            } else {
                (0..f.h.mi_rows).flat_map(|r| (0..f.h.mi_cols).map(move |c| (r, c))).map(|(r, c)| f.mi_at(r, c).seg()).collect()
            };
            // Lets later frames start from this one's CDFs, then finds out whether what this one was
            // read from was sound.
            let publish = |pic: &Arc<Picture>, new: bool| -> Result<()> {
                let _ = pic.seg_ids.set(seg_ids);
                if new {
                    refs_parsed()?;
                    job.slot.publish_pic(pic.clone());
                }
                if let Some(c) = final_cdfs {
                    job.slot.publish_cdfs(c);
                }
                if !new {
                    refs_parsed()?;
                }
                job.slot.publish_parsed();
                Ok(())
            };
            let pic = if f.use_u8 {
                let new = early.is_none();
                let pic = early.unwrap_or_else(|| Arc::new(picture(&mut f, 0)));
                // before the postfilter, so that dependent frames start in parallel
                if let Err(e) = publish(&pic, new) {
                    f.recycle_into(&job.buf_pool, sc);
                    return Err(e);
                }
                if two_pass {
                    if let Err(e) = reconstruct_streaming(&mut f, &pic) {
                        pic.mark_ready_y(usize::MAX);
                        f.recycle_into(&job.buf_pool, sc);
                        return Err(e);
                    }
                } else {
                    postfilter_u8_streaming(&f, &pic);
                }
                f.recycle_into(&job.buf_pool, sc);
                drop(active_guard);
                pic
            } else {
                let pf_threads = spare_threads(job.max_threads, &job.active_running);
                postfilter(&mut f, pf_threads);
                let h = f.h.height as usize;
                let pic = Arc::new(picture(&mut f, h));
                f.recycle_into(&job.buf_pool, sc);
                drop(active_guard);
                publish(&pic, true)?;
                pic
            };

            if show_frame {
                let lent = if job.share { lend_picture(&pic, grain.as_ref(), job.pts) } else { None };
                let output = match lent {
                    Some(frame) => Ok(frame),
                    None => pack_frame(&pic, grain.as_ref(), job.pts, &job.buf_pool, &job.out_pool).map(|f| owned_frame(f, &job.buf_pool, &job.out_pool)),
                };
                job.slot.publish_output(output);
            }
            guard.published = true;
            Ok(())
        })();
        job.buf_pool.give_frame_scratch(scratch);
        res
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
    /// The first error of a frame since the last packet's result. Frames fail while later ones are being
    /// queued, which must go on: the frames after those wait for them.
    failed: Option<Error>,
    out: Vec<SharedFrame>,
    /// Set by `decode_shared`: shown reference frames lend their pictures instead of copies.
    share: bool,
    /// Maximum frame-parallel worker threads (1 runs synchronously on the caller's thread).
    threads: usize,
    workers: PictureWorkers<Option<Error>>,
    /// Number of frame workers currently actively executing (not waiting for their references).
    active_running: Arc<AtomicUsize>,
    /// HDR metadata from the metadata OBUs seen so far.
    hdr: HdrMetadata,
    /// Reusable reference plane and MV buffer pool.
    buf_pool: Arc<Av1BufPool>,
    /// Output plane buffers returned via `Decoder::recycle`.
    out_pool: Arc<Mutex<PlanePool>>,
}

impl Av1Decoder {
    /// `extradata` is the av1C box (or Matroska CodecPrivate), whose config OBUs may hold the
    /// sequence header. Decodes frames in parallel on one worker thread per hardware thread (at most
    /// 32): with two-pass reference frames, more frames in flight keep scaling (24 workers decode
    /// 1080p about 14% faster than 12).
    pub fn new(extradata: &[u8]) -> Self {
        Self::with_threads(extradata, std::thread::available_parallelism().map_or(1, |n| n.get()).min(32))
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
            failed: None,
            out: Vec::new(),
            share: false,
            threads,
            workers: PictureWorkers::new(threads, "ironav-av1", None),
            active_running: Arc::new(AtomicUsize::new(0)),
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

    fn join_oldest_worker(&mut self) {
        match self.workers.join_oldest() {
            Some(Ok(Some(err))) => self.note(err),
            Some(Err(())) => self.note(invalid("AV1 worker thread panicked")),
            _ => {}
        }
    }

    fn note(&mut self, err: Error) {
        self.failed.get_or_insert(err);
    }

    fn emit(&mut self, item: DisplayItem) {
        let frame = match item {
            DisplayItem::Coded(slot) => slot.take_output(),
            DisplayItem::Existing { slot, pts } => self.existing_output(&slot, pts),
        };
        match frame {
            Ok(f) => self.out.push(f),
            Err(e) => self.note(e),
        }
    }

    fn drain_ready(&mut self) {
        while self.workers.oldest_is_finished() {
            self.join_oldest_worker();
        }
        while self.display.front().is_some_and(DisplayItem::is_ready_to_emit) {
            if let Some(item) = self.display.pop_front() {
                self.emit(item);
            }
        }
    }

    /// The frames that are ready, or the error of a frame that failed: then the frames come with the
    /// next call.
    fn take_ready(&mut self) -> Result<Vec<SharedFrame>> {
        match self.failed.take() {
            Some(e) => Err(e),
            None => Ok(std::mem::take(&mut self.out)),
        }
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

        let job = FrameJob {
            seq,
            h,
            tile_groups,
            pts,
            primary,
            ref_slots,
            slot: slot.clone(),
            max_threads: self.threads,
            active_running: self.active_running.clone(),
            buf_pool: self.buf_pool.clone(),
            out_pool: self.out_pool.clone(),
            share: self.share,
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
                self.note(err);
            }
            self.drain_ready();
            return Ok(());
        }

        while self.workers.len() >= self.threads {
            self.join_oldest_worker();
            self.drain_ready();
        }
        if self.workers.start(move || run_frame_job(job)).is_err() {
            err_slot.fail("AV1 failed to start worker thread".to_string());
            return Err(invalid("AV1 failed to start worker thread"));
        }
        self.drain_ready();
        Ok(())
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

    /// The output of a `show_existing_frame`: the reference picture lent when sharing, else packed.
    fn existing_output(&self, slot: &SharedSlot, pts: i64) -> Result<SharedFrame> {
        slot.wait_parsed()?;
        let pic = slot.wait_pic()?;
        let grain = slot.state.grain.as_ref();
        if self.share {
            if let Some(frame) = lend_picture(&pic, grain, pts) {
                return Ok(frame);
            }
        }
        Ok(owned_frame(pack_frame(&pic, grain, pts, &self.buf_pool, &self.out_pool)?, &self.buf_pool, &self.out_pool))
    }

    fn show_existing(&mut self, h: &FrameHeader, pts: i64) -> Result<()> {
        let slot = self.refs[h.frame_to_show].clone().ok_or_else(|| invalid("show_existing_frame of an empty reference slot"))?;
        if slot.state.frame_type == KEY_FRAME {
            for r in self.refs.iter_mut() {
                *r = Some(slot.clone());
            }
        }
        self.display.push_back(DisplayItem::Existing { slot, pts });
        self.drain_ready();
        Ok(())
    }
}

impl Av1Decoder {
    fn decode_frames(&mut self, packet: &Packet) -> Result<Vec<SharedFrame>> {
        self.temporal_unit(&packet.data, packet.pts)?;
        self.drain_ready();
        self.take_ready()
    }

    fn flush_frames(&mut self) -> Result<Vec<SharedFrame>> {
        while !self.workers.is_empty() {
            self.join_oldest_worker();
            self.drain_ready();
        }
        while let Some(item) = self.display.pop_front() {
            self.emit(item);
        }
        self.take_ready()
    }
}

impl Decoder for Av1Decoder {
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
        while !self.workers.is_empty() {
            let _ = self.workers.join_oldest();
        }
        // the sequence header stays: a keyframe packet repeats it, but one without would need it
        self.refs = Default::default();
        self.pending = None;
        self.display.clear();
        self.failed = None;
        self.out.clear();
        true
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            if is_u8_format(v.pix_fmt) {
                for p in v.planes {
                    self.buf_pool.give_plane8(p);
                }
            } else {
                self.out_pool.lock().unwrap_or_else(PoisonError::into_inner).give(v.planes);
            }
        }
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.seq.as_ref().map(|s| s.color)
    }

    fn hdr_metadata(&self) -> Option<HdrMetadata> {
        Some(self.hdr).filter(|h| !h.is_empty())
    }
}
