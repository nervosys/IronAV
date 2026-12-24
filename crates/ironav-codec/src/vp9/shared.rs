//! Shared VP9 picture state for frame-level multi-threading: one worker decodes a frame's
//! superblock rows across all tile columns, runs row-following loop filtering, publishes motion
//! and filtered sample rows as they become final, and packs output bytes while L2-hot.

use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use ironav_core::VideoFrame;

use super::dec::{Filt, MvRef, Pic, TileRecs};
use super::header::RefInfo;
use crate::plane_copy::PlanePool;

/// A buffer whose front part is read by several threads while one thread writes past it.
struct Cells<T>(Vec<UnsafeCell<T>>);

// SAFETY: elements are written only by a picture's one `Publisher`, and only past the published
// progress gate; readers access only published prefixes, so no write overlaps a read.
unsafe impl<T: Sync> Sync for Cells<T> {}

impl<T: Copy> Cells<T> {
    fn new(v: Vec<T>) -> Self {
        let mut v = ManuallyDrop::new(v);
        // SAFETY: `UnsafeCell<T>` is `#[repr(transparent)]` over `T`.
        Cells(unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) })
    }

    fn take_vec(&mut self) -> Vec<T> {
        let v = std::mem::take(&mut self.0);
        let mut v = ManuallyDrop::new(v);
        // SAFETY: as in `new`.
        unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
    }

    /// SAFETY: nothing may write the first `n` elements while the slice lives.
    #[inline(always)]
    unsafe fn prefix(&self, n: usize) -> &[T] {
        let n = n.min(self.0.len());
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), n) }
    }

    /// SAFETY: nothing may read or write elements from `from` on while the slice lives.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    unsafe fn tail(&self, from: usize) -> &mut [T] {
        let t = &self.0[from..];
        unsafe { std::slice::from_raw_parts_mut(t.as_ptr().cast_mut().cast(), t.len()) }
    }

    /// SAFETY: no concurrent `&mut` may overlap `from..to`, and no other thread may write `from..to`.
    #[inline(always)]
    unsafe fn range_ref(&self, from: usize, to: usize) -> &[T] {
        let t = &self.0[from..to];
        unsafe { std::slice::from_raw_parts(t.as_ptr().cast(), t.len()) }
    }

    /// SAFETY: no concurrent reader/writer overlaps `from..to`.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    unsafe fn range_mut(&self, from: usize, to: usize) -> &mut [T] {
        let t = &self.0[from..to];
        unsafe { std::slice::from_raw_parts_mut(t.as_ptr().cast_mut().cast(), t.len()) }
    }

    /// SAFETY: no concurrent reader/writer overlaps `at..at + src.len()`.
    #[inline(always)]
    unsafe fn write_at(&self, at: usize, src: &[T]) {
        debug_assert!(at + src.len() <= self.0.len());
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), UnsafeCell::raw_get(self.0.as_ptr().add(at)), src.len());
        }
    }
}

const MAX_SPARE: usize = 36;

/// Thread-safe picture, loop-filter metadata, and output-plane pool shared across all in-flight `SharedPic`s.
#[derive(Default)]
pub struct BufPool {
    pics: Mutex<Vec<Pic>>,
    lflvl: Mutex<Vec<Vec<Filt>>>,
    recs: Mutex<Vec<TileRecs>>,
    pub planes: Arc<PlanePool>,
}

impl BufPool {
    pub fn take_pic(&self, w: usize, h: usize, ss_h: bool, ss_v: bool, bpp: u32, pts: i64, tight: bool) -> (Pic, bool) {
        let stride = if tight { w } else { w.next_multiple_of(64) };
        let reused = {
            let mut p = self.pics.lock().unwrap_or_else(PoisonError::into_inner);
            p.iter()
                .rposition(|pic| (pic.w, pic.h, pic.ss_h, pic.ss_v, pic.bpp, pic.stride[0]) == (w, h, ss_h, ss_v, bpp, stride))
                .map(|idx| p.swap_remove(idx))
        };
        if let Some(mut pic) = reused {
            pic.pts = pts;
            return (pic, true);
        }
        (Pic::new_zeroed(w, h, ss_h, ss_v, bpp, pts, tight), false)
    }

    pub fn give_pic(&self, pic: Pic) {
        if pic.planes[0].is_empty() && pic.planes8[0].is_empty() {
            return;
        }
        let mut p = self.pics.lock().unwrap_or_else(PoisonError::into_inner);
        if p.len() < MAX_SPARE {
            p.push(pic);
        }
    }

    pub fn take_recs(&self) -> TileRecs {
        self.recs.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default()
    }

    pub fn give_recs(&self, mut r: TileRecs) {
        r.clear();
        let mut pool = self.recs.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.len() < 2 * MAX_SPARE {
            pool.push(r);
        }
    }

    pub fn take_lflvl(&self, len: usize) -> Vec<Filt> {
        let mut pool = self.lflvl.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(mut v) = pool.pop() {
            if v.len() < len {
                v.resize(len, Filt::default());
            }
            return v;
        }
        vec![Filt::default(); len]
    }

    pub fn give_lflvl(&self, v: Vec<Filt>) {
        if v.is_empty() {
            return;
        }
        let mut pool = self.lflvl.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.len() < 16 {
            pool.push(v);
        }
    }
}

/// Monotonic progress gate with spin-wait and `min_wait`-filtered condvar wakeups.
struct Gate {
    done: AtomicUsize,
    waiters: AtomicUsize,
    min_wait: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Gate {
    fn new(initial: usize) -> Self {
        Gate {
            done: AtomicUsize::new(initial),
            waiters: AtomicUsize::new(0),
            min_wait: AtomicUsize::new(usize::MAX),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    #[inline(always)]
    fn load(&self) -> usize {
        self.done.load(Ordering::Acquire)
    }

    fn wait(&self, need: usize, limit: usize) -> usize {
        let need = need.min(limit);
        let d = self.done.load(Ordering::Acquire);
        if d >= need {
            return d;
        }
        for _ in 0..64 {
            std::hint::spin_loop();
            let d = self.done.load(Ordering::Acquire);
            if d >= need {
                return d;
            }
        }
        let mut g = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let res = loop {
            self.min_wait.fetch_min(need, Ordering::SeqCst);
            let d = self.done.load(Ordering::SeqCst);
            if d >= need {
                break d;
            }
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        };
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        res
    }

    fn advance(&self, val: usize, limit: usize) {
        self.done.store(val, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) != 0 && (val >= limit || val >= self.min_wait.load(Ordering::SeqCst)) {
            let _g = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            self.min_wait.store(usize::MAX, Ordering::SeqCst);
            self.cv.notify_all();
        }
    }
}

/// A VP9 picture shared between its decoding worker, dependent later frames, and output emission.
pub struct SharedPic {
    pub w: usize,
    pub h: usize,
    pub ss_h: bool,
    pub ss_v: bool,
    pub bpp: u32,
    pub stride: [usize; 3],
    pub pts: i64,
    pub w8: usize,
    pub h8: usize,
    planes: [Cells<u16>; 3],
    planes8: [Cells<u8>; 3],
    mv: Cells<MvRef>,
    segmap: Cells<u8>,
    mv_gate: Gate,
    pixel_gate: Gate,
    output: Mutex<Option<VideoFrame>>,
    pool: Option<Arc<BufPool>>,
}

impl SharedPic {
    /// Wraps an already-finished `Pic` (used by synchronous decoding and the VP9 encoder).
    pub fn from_pic(p: Pic) -> Arc<Self> {
        let w8 = p.w.div_ceil(64) * 8;
        let h8 = p.h.div_ceil(64) * 8;
        let [y, u, v] = p.planes;
        let [y8, u8p, v8] = if p.bpp == 8 && p.planes8[0].is_empty() && !y.is_empty() {
            [
                y.iter().map(|&s| s as u8).collect(),
                u.iter().map(|&s| s as u8).collect(),
                v.iter().map(|&s| s as u8).collect(),
            ]
        } else {
            p.planes8
        };
        Arc::new(SharedPic {
            w: p.w,
            h: p.h,
            ss_h: p.ss_h,
            ss_v: p.ss_v,
            bpp: p.bpp,
            stride: p.stride,
            pts: p.pts,
            w8,
            h8,
            planes: [Cells::new(y), Cells::new(u), Cells::new(v)],
            planes8: [Cells::new(y8), Cells::new(u8p), Cells::new(v8)],
            mv: Cells::new(p.mv),
            segmap: Cells::new(p.segmap),
            mv_gate: Gate::new(h8),
            pixel_gate: Gate::new(p.h),
            output: Mutex::new(None),
            pool: None,
        })
    }

    /// Allocates (or reuses from `pool`) an unfinished picture and its unique `Publisher`. A `tight`
    /// picture has no padding after its rows, so it must be written with `write_tile_plane8_strip`.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(pool: &Arc<BufPool>, w: usize, h: usize, ss_h: bool, ss_v: bool, bpp: u32, pts: i64, tight: bool) -> (Arc<Self>, Publisher, bool) {
        let (p, reused) = pool.take_pic(w, h, ss_h, ss_v, bpp, pts, tight);
        let w8 = p.w.div_ceil(64) * 8;
        let h8 = p.h.div_ceil(64) * 8;
        let [y, u, v] = p.planes;
        let [y8, u8p, v8] = p.planes8;
        let shared = Arc::new(SharedPic {
            w: p.w,
            h: p.h,
            ss_h: p.ss_h,
            ss_v: p.ss_v,
            bpp: p.bpp,
            stride: p.stride,
            pts: p.pts,
            w8,
            h8,
            planes: [Cells::new(y), Cells::new(u), Cells::new(v)],
            planes8: [Cells::new(y8), Cells::new(u8p), Cells::new(v8)],
            mv: Cells::new(p.mv),
            segmap: Cells::new(p.segmap),
            mv_gate: Gate::new(0),
            pixel_gate: Gate::new(0),
            output: Mutex::new(None),
            pool: Some(pool.clone()),
        });
        let publ = Publisher { pic: shared.clone(), mv_n: 0, pix_n: 0 };
        (shared, publ, reused)
    }

    /// Whether a picture can be `tight`: 8-bit, and either whole 8x8 blocks wide in every plane, or
    /// with chroma that ends in half a block after an odd number of whole ones. Then no loop filter
    /// needs samples from past the end of a row, and only that half block writes there
    /// (`lpf::loopfilter_sb_row_u8_on` puts those samples back).
    pub fn can_be_tight(w: usize, ss_h: bool, bpp: u32) -> bool {
        let cw = w >> ss_h as usize;
        bpp == 8 && w > 64 && w.is_multiple_of(8) && !w.is_multiple_of(64) && (cw.is_multiple_of(8) || cw % 16 == 12)
    }

    /// Whether this picture's planes can be lent to its output frame: 8-bit, with rows exactly as
    /// long as the output's.
    pub fn lends_planes(&self) -> bool {
        self.is_u8() && self.stride[0] == self.w && self.stride[1] == (self.w + self.ss_h as usize) >> self.ss_h as usize
    }

    #[inline(always)]
    pub fn is_u8(&self) -> bool {
        !self.planes8[0].0.is_empty()
    }

    #[inline(always)]
    pub fn has_u16(&self) -> bool {
        !self.planes[0].0.is_empty()
    }

    #[inline]
    pub fn info(&self) -> RefInfo {
        RefInfo { w: self.w, h: self.h, ss_h: self.ss_h, ss_v: self.ss_v, bpp: self.bpp }
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.pixel_gate.load() >= self.h
    }

    pub fn wait_complete(&self) {
        self.pixel_gate.wait(self.h, self.h);
    }

    #[inline(always)]
    fn plane_rows(&self, pl: usize, luma_rows: usize) -> usize {
        if pl == 0 {
            luma_rows.min(self.h)
        } else if luma_rows >= self.h {
            (self.h + self.ss_v as usize) >> self.ss_v as usize
        } else {
            luma_rows >> self.ss_v as usize
        }
    }

    /// Returns published rows of plane `pl` covering at least `need_y` luma rows, using a
    /// per-consumer cached progress counter to avoid repeated atomic loads.
    #[inline(always)]
    pub fn plane_cached(&self, pl: usize, need_y: usize, cached_y: &mut usize) -> &[u16] {
        let need_y = need_y.min(self.h);
        if *cached_y < need_y {
            *cached_y = self.pixel_gate.wait(need_y, self.h);
        }
        let rows = self.plane_rows(pl, *cached_y);
        // SAFETY: rows below `pixel_gate` are final and never written again.
        unsafe { self.planes[pl].prefix(rows * self.stride[pl]) }
    }

    /// Returns published rows of native 8-bit plane `pl` covering at least `need_y` luma rows.
    #[inline(always)]
    pub fn plane8_cached(&self, pl: usize, need_y: usize, cached_y: &mut usize) -> &[u8] {
        let need_y = need_y.min(self.h);
        if *cached_y < need_y {
            *cached_y = self.pixel_gate.wait(need_y, self.h);
        }
        let rows = self.plane_rows(pl, *cached_y);
        // SAFETY: rows below `pixel_gate` are final and never written again.
        unsafe { self.planes8[pl].prefix(rows * self.stride[pl]) }
    }

    /// Returns the full plane `pl` once the picture is final.
    pub fn full_plane(&self, pl: usize) -> &[u16] {
        let d = self.pixel_gate.wait(self.h, self.h);
        let rows = self.plane_rows(pl, d);
        // SAFETY: the whole picture is final.
        unsafe { self.planes[pl].prefix(rows * self.stride[pl]) }
    }

    /// Returns the full native 8-bit plane `pl` once the picture is final.
    pub fn full_plane8(&self, pl: usize) -> &[u8] {
        let d = self.pixel_gate.wait(self.h, self.h);
        let rows = self.plane_rows(pl, d);
        // SAFETY: the whole picture is final.
        unsafe { self.planes8[pl].prefix(rows * self.stride[pl]) }
    }

    /// Returns published 8x8 motion rows covering at least `need_r8` rows.
    #[inline(always)]
    pub fn mv_rows_cached(&self, need_r8: usize, cached_r8: &mut usize) -> &[MvRef] {
        let need_r8 = need_r8.min(self.h8);
        if *cached_r8 < need_r8 {
            *cached_r8 = self.mv_gate.wait(need_r8, self.h8);
        }
        // SAFETY: rows below `mv_gate` are final and never written again.
        unsafe { self.mv.prefix((*cached_r8) * self.w8) }
    }

    /// Returns published 8x8 segmap rows covering at least `need_r8` rows.
    #[inline(always)]
    pub fn segmap_rows_cached(&self, need_r8: usize, cached_r8: &mut usize) -> &[u8] {
        let need_r8 = need_r8.min(self.h8);
        if *cached_r8 < need_r8 {
            *cached_r8 = self.mv_gate.wait(need_r8, self.h8);
        }
        // SAFETY: rows below `mv_gate` are final and never written again.
        unsafe { self.segmap.prefix((*cached_r8) * self.w8) }
    }

    /// Takes the worker-packed output frame, if present.
    pub fn take_output(&self) -> Option<VideoFrame> {
        self.output.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    /// Writes a disjoint tile column's SB-row plane strip into `self.planes[pl]`.
    ///
    /// SAFETY: caller guarantees `[x0..x1)` in rows `dst_y..dst_y + rows` is strictly disjoint
    /// from all other concurrent tile writers and past `pixel_gate` / active LPF rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn write_tile_plane_strip(
        &self,
        pl: usize,
        dst_y: usize,
        x0: usize,
        x1: usize,
        src: &[u16],
        src_stride: usize,
        src_y0: usize,
        rows: usize,
    ) {
        let stride = self.stride[pl];
        let w = x1 - x0;
        for r in 0..rows {
            let s_off = (src_y0 + r) * src_stride + x0;
            let d_off = (dst_y + r) * stride + x0;
            unsafe { self.planes[pl].write_at(d_off, &src[s_off..s_off + w]) };
        }
    }

    /// Writes a disjoint tile column's SB-row native 8-bit plane strip into `self.planes8[pl]`.
    ///
    /// SAFETY: caller guarantees `[x0..x1)` in rows `dst_y..dst_y + rows` is strictly disjoint
    /// from all other concurrent tile writers and past `pixel_gate` / active LPF rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn write_tile_plane8_strip(
        &self,
        pl: usize,
        dst_y: usize,
        x0: usize,
        x1: usize,
        src: &[u8],
        src_stride: usize,
        src_y0: usize,
        rows: usize,
    ) {
        let stride = self.stride[pl];
        // what is past the end of a row belongs to the next one in a tight picture
        let w = x1.min(stride) - x0;
        for r in 0..rows {
            let s_off = (src_y0 + r) * src_stride + x0;
            let d_off = (dst_y + r) * stride + x0;
            unsafe { self.planes8[pl].write_at(d_off, &src[s_off..s_off + w]) };
        }
    }

    /// Writes a disjoint tile column's SB-row MV and segmap strip into `self.mv` and `self.segmap`.
    ///
    /// SAFETY: caller guarantees `[c0..c1)` in rows `dst_r8..dst_r8 + rows8` is strictly disjoint
    /// from all other concurrent tile writers and past `mv_gate`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn write_tile_mv_seg_strip(
        &self,
        dst_r8: usize,
        c0: usize,
        c1: usize,
        src_mv: &[MvRef],
        src_mv_r0: usize,
        src_seg: &[u8],
        rows8: usize,
    ) {
        let w8 = self.w8;
        let w = c1 - c0;
        for r in 0..rows8 {
            let sm = (src_mv_r0 + r) * w8 + c0;
            let ss = r * w8 + c0;
            let d = (dst_r8 + r) * w8 + c0;
            unsafe {
                self.mv.write_at(d, &src_mv[sm..sm + w]);
                self.segmap.write_at(d, &src_seg[ss..ss + w]);
            }
        }
    }
}

impl ironav_core::PlaneSource for SharedPic {
    /// The whole of 8-bit plane `index`, rows `stride` apart (lent only by `lends_planes` pictures).
    fn plane(&self, index: usize) -> &[u8] {
        self.full_plane8(index)
    }
}

impl Drop for SharedPic {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.take() {
            let [y, u, v] = &mut self.planes;
            let [y8, u8p, v8] = &mut self.planes8;
            let pic = Pic {
                w: self.w,
                h: self.h,
                ss_h: self.ss_h,
                ss_v: self.ss_v,
                bpp: self.bpp,
                planes: [y.take_vec(), u.take_vec(), v.take_vec()],
                planes8: [y8.take_vec(), u8p.take_vec(), v8.take_vec()],
                stride: self.stride,
                mv: self.mv.take_vec(),
                segmap: self.segmap.take_vec(),
                pts: self.pts,
            };
            pool.give_pic(pic);
        }
    }
}

/// The unique writer handle for a `SharedPic` being decoded on a worker thread.
pub struct Publisher {
    pic: Arc<SharedPic>,
    mv_n: usize,
    pix_n: usize,
}

impl Publisher {
    #[inline(always)]
    pub fn pic(&self) -> &SharedPic {
        &self.pic
    }

    #[inline(always)]
    pub fn pix_rows(&self) -> usize {
        self.pix_n
    }

    #[inline(always)]
    pub fn mv_rows(&self) -> usize {
        self.mv_n
    }

    #[inline(always)]
    pub fn plane_row0(&self, pl: usize) -> usize {
        if pl == 0 {
            self.pix_n
        } else {
            self.pix_n >> self.pic.ss_v as usize
        }
    }

    /// Clears `mv` and `segmap` when reusing a pooled buffer (must be called while `mv_n == 0`).
    pub fn clear_metadata(&mut self) {
        debug_assert_eq!(self.mv_n, 0);
        // SAFETY: unique publisher, `mv_n == 0`, no reader can read any `mv` or `segmap` slot.
        unsafe {
            self.pic.mv.tail(0).fill(MvRef::default());
            self.pic.segmap.tail(0).fill(0);
        }
    }

    /// Read-only access to the unpublished tail of plane `pl`, plus its starting row in plane `pl`.
    #[inline(always)]
    pub fn plane_tail_ref(&self, pl: usize) -> (&[u16], usize) {
        let row0 = self.plane_row0(pl);
        let from = row0 * self.pic.stride[pl];
        // SAFETY: `&self` guarantees no `&mut` exists; no reader reads `>= pix_n`.
        let slice = unsafe { self.pic.planes[pl].range_ref(from, self.pic.planes[pl].0.len()) };
        (slice, row0)
    }

    /// Mutable access to the unpublished tail of plane `pl`, plus its starting row in plane `pl`.
    #[inline(always)]
    pub fn plane_tail_mut(&mut self, pl: usize) -> (&mut [u16], usize) {
        let row0 = self.plane_row0(pl);
        let from = row0 * self.pic.stride[pl];
        // SAFETY: only this publisher writes, and only past `pix_n`.
        let slice = unsafe { self.pic.planes[pl].tail(from) };
        (slice, row0)
    }

    /// Mutable access to the unpublished tails of all three planes simultaneously.
    #[inline(always)]
    pub fn plane_tails_mut(&mut self) -> ([&mut [u16]; 3], [usize; 3]) {
        let r0 = [self.plane_row0(0), self.plane_row0(1), self.plane_row0(2)];
        // SAFETY: the three planes are disjoint allocations; only this publisher writes past `pix_n`.
        let tails = [0, 1, 2].map(|pl| unsafe { self.pic.planes[pl].tail(r0[pl] * self.pic.stride[pl]) });
        (tails, r0)
    }

    /// Mutable access to unpublished rows `pix_n..to_luma_y` of all three planes (strictly disjoint
    /// from rows `>= to_luma_y` that concurrent tile workers may still be writing).
    #[inline(always)]
    pub fn plane_tails_mut_up_to(&mut self, to_luma_y: usize) -> ([&mut [u16]; 3], [usize; 3]) {
        let r0 = [self.plane_row0(0), self.plane_row0(1), self.plane_row0(2)];
        let r1 = [
            to_luma_y.min(self.pic.planes[0].0.len() / self.pic.stride[0]),
            (to_luma_y >> self.pic.ss_v as usize).min(self.pic.planes[1].0.len() / self.pic.stride[1]),
            (to_luma_y >> self.pic.ss_v as usize).min(self.pic.planes[2].0.len() / self.pic.stride[2]),
        ];
        // SAFETY: rows `r0..r1` are unpublished (`>= pix_n`) and already finished by all tile workers.
        let tails = [0, 1, 2].map(|pl| unsafe { self.pic.planes[pl].range_mut(r0[pl] * self.pic.stride[pl], r1[pl] * self.pic.stride[pl]) });
        (tails, r0)
    }

    /// Read-only access to the already-final rows of plane `pl` (up to `to_luma_rows`).
    #[inline(always)]
    pub fn plane_prefix_for_pack(&self, pl: usize, to_luma_rows: usize) -> &[u16] {
        let rows = self.pic.plane_rows(pl, to_luma_rows);
        // SAFETY: caller has already finished LPF through `to_luma_rows` and holds `&self` (no `&mut`).
        unsafe { self.pic.planes[pl].prefix(rows * self.pic.stride[pl]) }
    }

    #[inline(always)]
    pub fn plane8_tail_ref(&self, pl: usize) -> (&[u8], usize) {
        let row0 = self.plane_row0(pl);
        let from = row0 * self.pic.stride[pl];
        // SAFETY: `&self` guarantees no `&mut` exists; no reader reads `>= pix_n`.
        let slice = unsafe { self.pic.planes8[pl].range_ref(from, self.pic.planes8[pl].0.len()) };
        (slice, row0)
    }

    #[inline(always)]
    pub fn plane8_tail_mut(&mut self, pl: usize) -> (&mut [u8], usize) {
        let row0 = self.plane_row0(pl);
        let from = row0 * self.pic.stride[pl];
        // SAFETY: only this publisher writes, and only past `pix_n`.
        let slice = unsafe { self.pic.planes8[pl].tail(from) };
        (slice, row0)
    }

    #[inline(always)]
    pub fn plane8_tails_mut(&mut self) -> ([&mut [u8]; 3], [usize; 3]) {
        let r0 = [self.plane_row0(0), self.plane_row0(1), self.plane_row0(2)];
        // SAFETY: the three planes are disjoint allocations; only this publisher writes past `pix_n`.
        let tails = [0, 1, 2].map(|pl| unsafe { self.pic.planes8[pl].tail(r0[pl] * self.pic.stride[pl]) });
        (tails, r0)
    }

    #[inline(always)]
    pub fn plane8_tails_mut_up_to(&mut self, to_luma_y: usize) -> ([&mut [u8]; 3], [usize; 3]) {
        let r0 = [self.plane_row0(0), self.plane_row0(1), self.plane_row0(2)];
        // the loop filter writes past the end of a tight picture's last chroma row (see `can_be_tight`)
        let spare = usize::from(!self.pic.stride[1].is_multiple_of(8));
        let r1 = [
            to_luma_y.min(self.pic.planes8[0].0.len() / self.pic.stride[0]),
            ((to_luma_y >> self.pic.ss_v as usize) + spare).min(self.pic.planes8[1].0.len() / self.pic.stride[1]),
            ((to_luma_y >> self.pic.ss_v as usize) + spare).min(self.pic.planes8[2].0.len() / self.pic.stride[2]),
        ];
        // SAFETY: rows `r0..r1` are unpublished (`>= pix_n`) and already finished by all tile workers.
        let tails = [0, 1, 2].map(|pl| unsafe { self.pic.planes8[pl].range_mut(r0[pl] * self.pic.stride[pl], r1[pl] * self.pic.stride[pl]) });
        (tails, r0)
    }

    #[inline(always)]
    pub fn plane8_prefix_for_pack(&self, pl: usize, to_luma_rows: usize) -> &[u8] {
        let rows = self.pic.plane_rows(pl, to_luma_rows);
        // SAFETY: caller has already finished LPF through `to_luma_rows` and holds `&self` (no `&mut`).
        unsafe { self.pic.planes8[pl].prefix(rows * self.pic.stride[pl]) }
    }

    /// Reads an already-written `MvRef` of the current picture (either published or in unpublished tail).
    #[inline(always)]
    pub fn mv_get(&self, idx: usize) -> MvRef {
        // SAFETY: `&self` guarantees no `&mut` exists on the unpublished tail, and published prefix is immutable.
        unsafe { *self.pic.mv.0[idx].get() }
    }

    /// Mutable access to unpublished `mv` tail starting at 8x8 row `mv_n`.
    #[inline(always)]
    pub fn mv_tail_mut(&mut self) -> (&mut [MvRef], usize) {
        let from = self.mv_n * self.pic.w8;
        // SAFETY: only this publisher writes, and only past `mv_n`.
        (unsafe { self.pic.mv.tail(from) }, from)
    }

    /// Mutable access to unpublished `segmap` tail starting at 8x8 row `mv_n`.
    #[inline(always)]
    pub fn segmap_tail_mut(&mut self) -> (&mut [u8], usize) {
        let from = self.mv_n * self.pic.w8;
        // SAFETY: only this publisher writes, and only past `mv_n`.
        (unsafe { self.pic.segmap.tail(from) }, from)
    }

    pub fn publish_mv(&mut self, rows8: usize) {
        let rows8 = rows8.min(self.pic.h8);
        if rows8 > self.mv_n {
            self.mv_n = rows8;
            self.pic.mv_gate.advance(rows8, self.pic.h8);
        }
    }

    pub fn publish_pixels(&mut self, rows_y: usize) {
        let rows_y = rows_y.min(self.pic.h);
        if rows_y > self.pix_n {
            self.pix_n = rows_y;
            self.pic.pixel_gate.advance(rows_y, self.pic.h);
        }
    }

    pub fn set_output(&self, v: VideoFrame) {
        *self.pic.output.lock().unwrap_or_else(PoisonError::into_inner) = Some(v);
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        if self.mv_n < self.pic.h8 {
            self.mv_n = self.pic.h8;
            self.pic.mv_gate.advance(self.pic.h8, self.pic.h8);
        }
        if self.pix_n < self.pic.h {
            self.pix_n = self.pic.h;
            self.pic.pixel_gate.advance(self.pic.h, self.pic.h);
        }
    }
}
