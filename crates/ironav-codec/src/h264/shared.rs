//! Pictures that other threads read while they are still being decoded: one thread publishes their
//! macroblock rows in order as the rows become final, and readers wait for the rows they need.

use super::dpb::DecodedPic;
use super::mb::{Kind, MbInfo, Picture};
use crate::plane_copy::PlanePool;
use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// Compact per-macroblock collocated motion data published for B-slice direct prediction
/// (88 bytes instead of 312-byte `MbInfo`).
#[derive(Clone, Copy)]
pub struct ColMb {
    pub inter: bool,
    pub field: bool,
    /// First active list's reference index per 8x8 block (`-1` if neither list used).
    pub ref_idx: [i8; 4],
    /// First active list's resolved picture id per 8x8 block.
    pub ref_id: [i32; 4],
    /// First active list's motion vector per 4x4 block.
    pub mv: [[i16; 2]; 16],
}

impl Default for ColMb {
    fn default() -> Self {
        ColMb { inter: false, field: false, ref_idx: [-1; 4], ref_id: [-1; 4], mv: [[0; 2]; 16] }
    }
}

impl ColMb {
    #[inline]
    pub fn from_mb(m: &MbInfo) -> Self {
        let mut c = ColMb { inter: m.kind == Kind::Inter, field: m.field, ref_idx: [-1; 4], ref_id: [-1; 4], mv: [[0; 2]; 16] };
        if c.inter {
            for b8 in 0..4usize {
                let l = if m.ref_idx[0][b8] >= 0 {
                    0
                } else if m.ref_idx[1][b8] >= 0 {
                    1
                } else {
                    continue;
                };
                c.ref_idx[b8] = m.ref_idx[l][b8];
                c.ref_id[b8] = m.ref_id[l][b8];
                let (bx0, by0) = ((b8 & 1) * 2, (b8 >> 1) * 2);
                for dy in 0..2 {
                    let row = (by0 + dy) * 4 + bx0;
                    c.mv[row] = m.mv[l][row];
                    c.mv[row + 1] = m.mv[l][row + 1];
                }
            }
        }
        c
    }
}

/// A buffer whose front part is read by several threads while one thread writes past it.
struct Cells<T>(UnsafeCell<Vec<UnsafeCell<T>>>);

// SAFETY: elements are written only by a picture's one `Publisher`, and only past the published
// rows; readers see only the published rows (see `Published`), so no write overlaps a reference.
// `take_vec_shared` is only called by the unique `Publisher` on non-reference pictures before
// signaling completion, when zero other threads can read the buffer.
unsafe impl<T: Sync> Sync for Cells<T> {}

impl<T: Copy> Cells<T> {
    fn new(v: Vec<T>) -> Self {
        let mut v = ManuallyDrop::new(v);
        // SAFETY: UnsafeCell<T> has the same in-memory representation as T
        Cells(UnsafeCell::new(unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }))
    }

    #[inline(always)]
    fn len(&self) -> usize {
        // SAFETY: the `Vec` header is never mutated while readers exist.
        unsafe { (*self.0.get()).len() }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn take_vec(&mut self) -> Vec<T> {
        let v = std::mem::take(self.0.get_mut());
        let mut v = ManuallyDrop::new(v);
        // SAFETY: as in `new`
        unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
    }

    /// SAFETY: caller must be the sole `Publisher` of a non-reference picture before `mark_complete`,
    /// guaranteeing no other thread reads or drops this buffer concurrently.
    unsafe fn take_vec_shared(&self) -> Vec<T> {
        let v = std::mem::take(&mut *self.0.get());
        let mut v = ManuallyDrop::new(v);
        unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
    }

    /// SAFETY: nothing may write the first `n` elements while the slice lives.
    unsafe fn prefix(&self, n: usize) -> &[T] {
        let v = &*self.0.get();
        unsafe { std::slice::from_raw_parts(v[..n].as_ptr().cast(), n) }
    }

    /// SAFETY: nothing may read or write elements from `from` on while the slice lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn tail(&self, from: usize) -> &mut [T] {
        let v = &*self.0.get();
        let t = &v[from..];
        unsafe { std::slice::from_raw_parts_mut(t.as_ptr().cast_mut().cast(), t.len()) }
    }

    /// SAFETY: no reference to the elements written may exist, and no other thread may write them.
    unsafe fn write(&self, at: usize, src: &[T]) {
        let v = &*self.0.get();
        let dst = &v[at..at + src.len()];
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), UnsafeCell::raw_get(dst.as_ptr()), src.len()) }
    }
}

/// Pooled sample planes and collocated motion buffers of a finished picture.
pub struct SharedSpare {
    pub planes: [Vec<u16>; 3],
    pub planes8: [Vec<u8>; 3],
    pub mbs: Vec<ColMb>,
}

const MAX_SPARE: usize = 48;

/// Thread-safe buffer pool shared across the decoder and all in-flight `DecodedPic`s so buffers
/// automatically return on `Drop` regardless of which thread drops the last `Arc<DecodedPic>`.
#[derive(Default)]
pub struct BufPool {
    shared: Mutex<Vec<SharedSpare>>,
    work_mbs: Mutex<Vec<Vec<MbInfo>>>,
    work_planes: Mutex<Vec<[Vec<u16>; 3]>>,
    /// Output frame planes handed back by the caller.
    pub planes: Arc<PlanePool>,
}

impl BufPool {
    pub fn take_shared(&self, lens: [usize; 3], nmb: usize, is_u8: bool) -> Option<SharedSpare> {
        let mut s = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let pos = s.iter().rposition(|b| {
            b.mbs.len() == nmb
                && if is_u8 {
                    b.planes8.iter().zip(lens).all(|(p, n)| p.len() == n)
                } else {
                    b.planes.iter().zip(lens).all(|(p, n)| p.len() == n)
                }
        })?;
        Some(s.swap_remove(pos))
    }

    pub fn give_shared(&self, spare: SharedSpare) {
        let mut s = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        if s.len() < MAX_SPARE {
            s.push(spare);
        }
    }

    pub fn take_work_mbs(&self, nmb: usize) -> Vec<MbInfo> {
        let reused = {
            let mut w = self.work_mbs.lock().unwrap_or_else(PoisonError::into_inner);
            w.iter().rposition(|m| m.len() == nmb).map(|i| w.swap_remove(i))
        };
        if let Some(mut m) = reused {
            for x in &mut m {
                x.slice = 0;
            }
            return m;
        }
        vec![MbInfo::default(); nmb]
    }

    pub fn give_work_mbs(&self, mbs: Vec<MbInfo>) {
        let mut w = self.work_mbs.lock().unwrap_or_else(PoisonError::into_inner);
        if w.len() < MAX_SPARE {
            w.push(mbs);
        }
    }

    pub fn take_work_planes(&self, lens: [usize; 3], grey: u16, cf: u8) -> [Vec<u16>; 3] {
        let reused = {
            let mut w = self.work_planes.lock().unwrap_or_else(PoisonError::into_inner);
            w.iter().rposition(|p| p.iter().zip(lens).all(|(v, n)| v.len() == n)).map(|i| w.swap_remove(i))
        };
        if let Some(mut p) = reused {
            if cf == 0 {
                p[1].fill(grey);
                p[2].fill(grey);
            }
            return p;
        }
        if cf == 0 {
            [vec![0; lens[0]], vec![grey; lens[1]], vec![grey; lens[2]]]
        } else {
            [vec![0; lens[0]], vec![0; lens[1]], vec![0; lens[2]]]
        }
    }

    pub fn give_work_planes(&self, planes: [Vec<u16>; 3]) {
        let mut w = self.work_planes.lock().unwrap_or_else(PoisonError::into_inner);
        if w.len() < MAX_SPARE {
            w.push(planes);
        }
    }
}

/// The samples and collocated macroblock motion of a picture, and how many of its macroblock rows are final.
pub struct Published {
    planes: [Cells<u16>; 3],
    planes8: [Cells<u8>; 3],
    plane_row_lengths: [usize; 3],
    mbs: Cells<ColMb>,
    mb_w: usize,
    mb_h: usize,
    /// Final macroblock rows. It only grows, and rows below it are never written again.
    done: AtomicUsize,
    waiters: AtomicUsize,
    min_wait_row: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    pool: Arc<BufPool>,
}

impl Published {
    #[inline(always)]
    pub fn is_u8(&self) -> bool {
        !self.planes8[0].is_empty()
    }

    /// Allocates (or reuses from `pool`) buffers for a picture whose rows are not yet final (`done = 0`).
    pub fn alloc(pool: &Arc<BufPool>, mb_w: usize, mb_h: usize, cf: u8, bd: u32, is_ref: bool) -> Self {
        let ch = if cf >= 2 { 16 } else { 8 };
        let cw = if cf == 3 { 16 } else { 8 };
        let is_u8 = bd == 8;
        let lens = [mb_w * mb_h * 256, mb_w * mb_h * cw * ch, mb_w * mb_h * cw * ch];
        let nmb = if is_ref { mb_w * mb_h } else { 0 };
        let mb_h_nz = mb_h.max(1);
        let plane_row_lengths = [lens[0] / mb_h_nz, lens[1] / mb_h_nz, lens[2] / mb_h_nz];
        let (planes, planes8, mbs) = if is_u8 && !is_ref {
            // Non-reference 8-bit picture: pull planes directly from the caller's recycled `PlanePool`
            // so `RowPub::finish` can hand them straight back as `VideoFrame` with ZERO memcpy and
            // skip allocating the 718 KB `ColMb` array!
            // Decoding writes every sample, except the chroma of a monochrome picture, which must be grey.
            let take_chroma = |len: usize| {
                if cf == 0 {
                    let mut v = pool.planes.take(len);
                    v.resize(len, 128);
                    v
                } else {
                    pool.planes.take_overwritten(len, 0)
                }
            };
            let a = pool.planes.take_overwritten(lens[0], 0);
            let b = take_chroma(lens[1]);
            let c = take_chroma(lens[2]);
            ([Cells::new(Vec::new()), Cells::new(Vec::new()), Cells::new(Vec::new())], [Cells::new(a), Cells::new(b), Cells::new(c)], Vec::new())
        } else if is_u8 {
            let SharedSpare { mut planes8, mbs, .. } = pool.take_shared(lens, nmb, true).unwrap_or_else(|| SharedSpare {
                planes: [Vec::new(), Vec::new(), Vec::new()],
                planes8: if cf == 0 {
                    [vec![0u8; lens[0]], vec![128u8; lens[1]], vec![128u8; lens[2]]]
                } else {
                    [vec![0u8; lens[0]], vec![0u8; lens[1]], vec![0u8; lens[2]]]
                },
                mbs: vec![ColMb::default(); nmb],
            });
            if cf == 0 {
                planes8[1].fill(128);
                planes8[2].fill(128);
            }
            let [a, b, c] = planes8;
            ([Cells::new(Vec::new()), Cells::new(Vec::new()), Cells::new(Vec::new())], [Cells::new(a), Cells::new(b), Cells::new(c)], mbs)
        } else {
            let grey = 1u16 << (bd - 1);
            let SharedSpare { mut planes, mbs, .. } = pool.take_shared(lens, nmb, false).unwrap_or_else(|| SharedSpare {
                planes: if cf == 0 {
                    [vec![0; lens[0]], vec![grey; lens[1]], vec![grey; lens[2]]]
                } else {
                    [vec![0; lens[0]], vec![0; lens[1]], vec![0; lens[2]]]
                },
                planes8: [Vec::new(), Vec::new(), Vec::new()],
                mbs: vec![ColMb::default(); nmb],
            });
            if cf == 0 {
                planes[1].fill(grey);
                planes[2].fill(grey);
            }
            let [a, b, c] = planes;
            ([Cells::new(a), Cells::new(b), Cells::new(c)], [Cells::new(Vec::new()), Cells::new(Vec::new()), Cells::new(Vec::new())], mbs)
        };
        Published {
            planes,
            planes8,
            plane_row_lengths,
            mbs: Cells::new(mbs),
            mb_w: mb_w.max(1),
            mb_h: mb_h_nz,
            done: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            min_wait_row: AtomicUsize::new(usize::MAX),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            pool: pool.clone(),
        }
    }

    /// A whole picture already decoded on the calling thread (`done = mb_h`).
    pub fn from_decoded(pool: &Arc<BufPool>, planes: [Vec<u16>; 3], src_mbs: &[MbInfo], mb_w: usize, mb_h: usize) -> Self {
        let [a, b, c] = planes;
        let mb_h_nz = mb_h.max(1);
        let plane_row_lengths = [a.len() / mb_h_nz, b.len() / mb_h_nz, c.len() / mb_h_nz];
        let mbs: Vec<ColMb> = src_mbs.iter().map(ColMb::from_mb).collect();
        Published {
            planes: [Cells::new(a), Cells::new(b), Cells::new(c)],
            planes8: [Cells::new(Vec::new()), Cells::new(Vec::new()), Cells::new(Vec::new())],
            plane_row_lengths,
            mbs: Cells::new(mbs),
            mb_w: mb_w.max(1),
            mb_h: mb_h_nz,
            done: AtomicUsize::new(mb_h_nz),
            waiters: AtomicUsize::new(0),
            min_wait_row: AtomicUsize::new(usize::MAX),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            pool: pool.clone(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.done.load(Ordering::Acquire) == self.mb_h
    }

    /// Waits until the first `rows` macroblock rows (all of them, if there are fewer) are final;
    /// returns how many rows are.
    fn wait(&self, rows: usize) -> usize {
        let rows = rows.min(self.mb_h);
        let d = self.done.load(Ordering::Acquire);
        if d >= rows {
            return d;
        }
        for _ in 0..64 {
            std::hint::spin_loop();
            let d = self.done.load(Ordering::Acquire);
            if d >= rows {
                return d;
            }
        }
        let mut g = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let res = loop {
            self.min_wait_row.fetch_min(rows, Ordering::SeqCst);
            let d = self.done.load(Ordering::SeqCst);
            if d >= rows {
                break d;
            }
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        };
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        res
    }

    /// Returns the final rows of all three planes assuming `known_done` rows were already observed
    /// via a prior Acquire load (`planes_cached`).
    #[inline(always)]
    pub fn planes_cached(&self, rows: usize, cached_done: &mut usize) -> [&[u16]; 3] {
        let rows = rows.min(self.mb_h);
        if *cached_done < rows {
            *cached_done = self.wait(rows);
        }
        let d = *cached_done;
        // SAFETY: `cached_done` was obtained from a prior `wait` Acquire load of `done`.
        [0, 1, 2].map(|pl| unsafe { self.planes[pl].prefix(self.plane_row_lengths[pl] * d) })
    }

    /// The final rows of a plane, at least its first `rows` macroblock rows: waits for them.
    pub fn plane(&self, pl: usize, rows: usize) -> &[u16] {
        let d = self.wait(rows);
        let c = &self.planes[pl];
        // SAFETY: the publisher wrote these rows before its release store of `done`, which `wait`
        // loaded with acquire, and from then on it writes only rows past them
        unsafe { c.prefix(self.plane_row_lengths[pl] * d) }
    }

    /// Gets the final rows of all three planes with a single wait on their shared progress.
    pub fn planes(&self, rows: usize) -> [&[u16]; 3] {
        let d = self.wait(rows);
        // SAFETY: every plane was published before the same release store of `done`.
        [0, 1, 2].map(|pl| unsafe { self.planes[pl].prefix(self.plane_row_lengths[pl] * d) })
    }

    /// Returns the final 8-bit rows of all three planes using a caller-cached `done` bound.
    #[inline(always)]
    pub fn planes8_cached(&self, rows: usize, cached_done: &mut usize) -> [&[u8]; 3] {
        let rows = rows.min(self.mb_h);
        if *cached_done < rows {
            *cached_done = self.wait(rows);
        }
        let d = *cached_done;
        // SAFETY: `cached_done` was obtained from a prior `wait` Acquire load of `done`.
        [0, 1, 2].map(|pl| unsafe { self.planes8[pl].prefix(self.plane_row_lengths[pl] * d) })
    }

    /// Gets the final 8-bit rows of all three planes with a single wait on their shared progress.
    pub fn planes8(&self, rows: usize) -> [&[u8]; 3] {
        let d = self.wait(rows);
        // SAFETY: every plane was published before the same release store of `done`.
        [0, 1, 2].map(|pl| unsafe { self.planes8[pl].prefix(self.plane_row_lengths[pl] * d) })
    }

    /// The final 8-bit rows of a plane, at least its first `rows` macroblock rows: waits for them.
    pub fn plane8(&self, pl: usize, rows: usize) -> &[u8] {
        let d = self.wait(rows);
        let c = &self.planes8[pl];
        // SAFETY: the publisher wrote these rows before its release store of `done`.
        unsafe { c.prefix(self.plane_row_lengths[pl] * d) }
    }

    /// The collocated motion of macroblock `i`, once its row is final.
    pub fn mb(&self, i: usize) -> Option<&ColMb> {
        if i >= self.mbs.len() {
            return None;
        }
        let d = self.wait(i / self.mb_w + 1);
        // SAFETY: as in `plane`
        unsafe { self.mbs.prefix(self.mb_w * d) }.get(i)
    }
}

impl Drop for Published {
    fn drop(&mut self) {
        let [a, b, c] = &mut self.planes;
        let planes = [a.take_vec(), b.take_vec(), c.take_vec()];
        let [a8, b8, c8] = &mut self.planes8;
        let planes8 = [a8.take_vec(), b8.take_vec(), c8.take_vec()];
        let mbs = self.mbs.take_vec();
        if mbs.is_empty() && !planes8[0].is_empty() {
            self.pool.planes.give(planes8.into_iter().filter(|v| !v.is_empty()).collect());
        } else if !planes[0].is_empty() || !planes8[0].is_empty() {
            self.pool.give_shared(SharedSpare { planes, planes8, mbs });
        }
    }
}

/// The one writer of a picture that other threads read while it is decoded. Dropping it marks the
/// whole picture final, so that if decoding stops early (a panic) no reader waits forever.
pub struct Publisher {
    pic: Arc<DecodedPic>,
    n: usize,
}

impl Publisher {
    /// Shares a picture none of whose rows are final yet.
    pub fn new(mut pic: DecodedPic) -> (Arc<DecodedPic>, Publisher) {
        *pic.data.done.get_mut() = 0;
        let pic = Arc::new(pic);
        (pic.clone(), Publisher { pic, n: 0 })
    }

    pub fn pic(&self) -> &DecodedPic {
        &self.pic
    }

    /// Macroblock rows published so far.
    #[inline(always)]
    pub fn rows(&self) -> usize {
        self.n
    }

    /// Read-only access to the unpublished rows of plane `pl` (starting at macroblock row `self.n`).
    #[inline(always)]
    pub fn plane_tail_ref(&self, pl: usize) -> &[u16] {
        let p = &self.pic.data;
        // SAFETY: `&self` on the unique `Publisher` guarantees no concurrent `&mut`, and no reader accesses `>= self.n`.
        unsafe { p.planes[pl].tail(self.n * p.plane_row_lengths[pl]) }
    }

    /// Mutable access to the unpublished rows of plane `pl` (starting at macroblock row `self.n`).
    #[inline(always)]
    pub fn plane_tail(&mut self, pl: usize) -> &mut [u16] {
        let p = &self.pic.data;
        // SAFETY: only this publisher writes, and only past `self.n` (`done`), which no reader accesses.
        unsafe { p.planes[pl].tail(self.n * p.plane_row_lengths[pl]) }
    }

    /// Mutable access to the unpublished rows of all three planes (starting at macroblock row `self.n`).
    #[inline(always)]
    pub fn plane_tails(&mut self) -> [&mut [u16]; 3] {
        let p = &self.pic.data;
        // SAFETY: as in `plane_tail`; the three planes are disjoint allocations.
        [0, 1, 2].map(|pl| unsafe { p.planes[pl].tail(self.n * p.plane_row_lengths[pl]) })
    }

    /// Read-only access to the already-published prefix of plane `pl` (rows `0..self.n`).
    #[inline(always)]
    pub fn published_plane(&self, pl: usize) -> &[u16] {
        let p = &self.pic.data;
        // SAFETY: rows `0..self.n` are final and will never be mutated again.
        unsafe { p.planes[pl].prefix(self.n * p.plane_row_lengths[pl]) }
    }

    /// Whether this picture stores samples in native `u8` planes (`bd == 8`).
    #[inline(always)]
    pub fn is_u8(&self) -> bool {
        self.pic.data.is_u8()
    }

    /// Read-only access to the unpublished 8-bit rows of plane `pl` (starting at macroblock row `self.n`).
    #[inline(always)]
    pub fn plane8_tail_ref(&self, pl: usize) -> &[u8] {
        let p = &self.pic.data;
        // SAFETY: `&self` on the unique `Publisher` guarantees no concurrent `&mut`, and no reader accesses `>= self.n`.
        unsafe { p.planes8[pl].tail(self.n * p.plane_row_lengths[pl]) }
    }

    /// Mutable access to the unpublished 8-bit rows of plane `pl` (starting at macroblock row `self.n`).
    #[inline(always)]
    pub fn plane8_tail(&mut self, pl: usize) -> &mut [u8] {
        let p = &self.pic.data;
        // SAFETY: only this publisher writes, and only past `self.n` (`done`), which no reader accesses.
        unsafe { p.planes8[pl].tail(self.n * p.plane_row_lengths[pl]) }
    }

    /// Mutable access to the unpublished 8-bit rows of all three planes (starting at macroblock row `self.n`).
    #[inline(always)]
    pub fn plane8_tails(&mut self) -> [&mut [u8]; 3] {
        let p = &self.pic.data;
        // SAFETY: as in `plane8_tail`; the three planes are disjoint allocations.
        [0, 1, 2].map(|pl| unsafe { p.planes8[pl].tail(self.n * p.plane_row_lengths[pl]) })
    }

    /// Read-only access to the already-published 8-bit prefix of plane `pl` (rows `0..self.n`).
    #[inline(always)]
    pub fn published_plane8(&self, pl: usize) -> &[u8] {
        let p = &self.pic.data;
        // SAFETY: rows `0..self.n` are final and will never be mutated again.
        unsafe { p.planes8[pl].prefix(self.n * p.plane_row_lengths[pl]) }
    }

    /// Publishes macroblock rows `self.n..rows` whose samples were already decoded and deblocked
    /// directly into `Published::planes` / `planes8` (zero sample copy; packs only compact `ColMb`s).
    /// When `ring_mask != 0`, `src_mbs` holds `(ring_mask + 1)` wrapped rows indexed by `(r & ring_mask)`.
    pub fn publish_direct_ring(&mut self, src_mbs: &[MbInfo], ring_mask: usize, rows: usize) {
        let p = &self.pic.data;
        let rows = rows.min(p.mb_h);
        if rows <= self.n {
            return;
        }
        let w = p.mb_w;
        // SAFETY: only this publisher writes, and only past `self.n` (`done`).
        let dst = unsafe { p.mbs.tail(self.n * w) };
        if ring_mask == 0 {
            let from = self.n * w;
            let to = rows * w;
            for (d, m) in dst[..to - from].iter_mut().zip(&src_mbs[from..to]) {
                *d = ColMb::from_mb(m);
            }
        } else {
            for (k, r) in (self.n..rows).enumerate() {
                let srow = &src_mbs[(r & ring_mask) * w..(r & ring_mask) * w + w];
                let drow = &mut dst[k * w..k * w + w];
                for (d, m) in drow.iter_mut().zip(srow) {
                    *d = ColMb::from_mb(m);
                }
            }
        }
        self.n = rows;
        self.mark(rows);
    }

    /// Publishes rows `self.n..rows` by copying planes from `src` (used for MBAFF frames).
    pub fn publish_copy(&mut self, src: &Picture, rows: usize) {
        let p = &self.pic.data;
        let rows = rows.min(p.mb_h);
        if rows <= self.n {
            return;
        }
        if p.is_u8() {
            for ((c, s), r) in p.planes8.iter().zip(&src.planes).zip(p.plane_row_lengths) {
                assert_eq!(c.len(), s.len(), "a picture is published into buffers of its size");
                // SAFETY: only this publisher writes, and only past `done`.
                let dst = unsafe { c.tail(self.n * r) };
                let s_slice = &s[self.n * r..rows * r];
                for (d, &v) in dst[..s_slice.len()].iter_mut().zip(s_slice) {
                    *d = v as u8;
                }
            }
        } else {
            for ((c, s), r) in p.planes.iter().zip(&src.planes).zip(p.plane_row_lengths) {
                assert_eq!(c.len(), s.len(), "a picture is published into buffers of its size");
                // SAFETY: only this publisher writes, and only past `done`.
                unsafe { c.write(self.n * r, &s[self.n * r..rows * r]) }
            }
        }
        if !p.mbs.is_empty() {
            self.publish_direct_ring(&src.mbs, src.ring_mask, rows);
        } else {
            self.n = rows;
            self.mark(rows);
        }
    }

    /// Takes ownership of the 3 native 8-bit plane buffers for zero-copy output of a non-reference
    /// picture.
    ///
    /// SAFETY: caller must guarantee this picture is non-reference (`mbs.is_empty()`) and
    /// `mark_complete()` has not been called yet, so zero other threads can access `planes8`.
    pub unsafe fn take_planes8_zero_copy(&mut self) -> [Vec<u8>; 3] {
        let p = &self.pic.data;
        debug_assert!(p.mbs.is_empty(), "zero-copy take_planes8 only valid for non-reference pictures");
        [
            unsafe { p.planes8[0].take_vec_shared() },
            unsafe { p.planes8[1].take_vec_shared() },
            unsafe { p.planes8[2].take_vec_shared() },
        ]
    }

    /// Advances local published row cursor without packing `ColMb` or atomic signaling
    /// (used for non-reference pictures that no other picture can reference).
    #[inline(always)]
    pub fn advance_non_ref(&mut self, rows: usize) {
        let rows = rows.min(self.pic.data.mb_h);
        if rows > self.n {
            self.n = rows;
        }
    }

    /// Packs `ColMb` for rows `from_row..to_row` (after local `advance_non_ref` packed output rows)
    /// and publishes `to_row`. When `ring_mask != 0`, rows `>= active_rows` get `ColMb::default()`.
    pub fn publish_remaining_ref_ring(&mut self, src_mbs: &[MbInfo], ring_mask: usize, from_row: usize, active_rows: usize, to_row: usize) {
        let p = &self.pic.data;
        let to_row = to_row.min(p.mb_h);
        if to_row > from_row {
            let w = p.mb_w;
            // SAFETY: only this publisher writes, and no reader reads `>= from_row` until `mark(to_row)`.
            let dst = unsafe { p.mbs.tail(from_row * w) };
            if ring_mask == 0 {
                let from = from_row * w;
                let to = to_row * w;
                for (d, m) in dst[..to - from].iter_mut().zip(&src_mbs[from..to]) {
                    *d = ColMb::from_mb(m);
                }
            } else {
                let act = active_rows.min(to_row);
                for (k, r) in (from_row..to_row).enumerate() {
                    let drow = &mut dst[k * w..k * w + w];
                    if r < act {
                        let srow = &src_mbs[(r & ring_mask) * w..(r & ring_mask) * w + w];
                        for (d, m) in drow.iter_mut().zip(srow) {
                            *d = ColMb::from_mb(m);
                        }
                    } else {
                        drow.fill(ColMb::default());
                    }
                }
            }
        }
        self.n = to_row;
        self.mark(to_row);
    }

    /// Marks the entire picture complete once (used after packing a non-reference picture).
    #[inline(always)]
    pub fn mark_complete(&mut self) {
        let h = self.pic.data.mb_h;
        self.n = h;
        self.mark(h);
    }

    fn mark(&self, rows: usize) {
        let p = &self.pic.data;
        p.done.store(rows, Ordering::SeqCst);
        if p.waiters.load(Ordering::SeqCst) != 0 && (rows >= p.mb_h || rows >= p.min_wait_row.load(Ordering::SeqCst)) {
            let _g = p.lock.lock().unwrap_or_else(PoisonError::into_inner);
            p.min_wait_row.store(usize::MAX, Ordering::SeqCst);
            p.cv.notify_all();
        }
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        if self.n < self.pic.data.mb_h {
            // nothing writes the picture any more, so all of it can be read as it is
            self.mark(self.pic.data.mb_h);
        }
    }
}
