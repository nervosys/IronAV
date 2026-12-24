//! Loop filter: walks the per-superblock edge masks built while parsing blocks.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

use super::dec::*;
use super::lpf_dsp::{filter_edge_u8_with, filter_edge_with, Samples, Samples8};

pub(super) struct Luts {
    lim: [u8; 64],
    mblim: [u8; 64],
}

impl Luts {
    pub(super) fn new(sharpness: u8) -> Self {
        let mut luts = Luts { lim: [0; 64], mblim: [0; 64] };
        let sharp = sharpness as i32;
        for i in 1..64i32 {
            let mut limit = i;
            if sharp > 0 {
                limit >>= (sharp + 3) >> 2;
                limit = limit.min(9 - sharp);
            }
            limit = limit.max(1);
            luts.lim[i as usize] = limit as u8;
            luts.mblim[i as usize] = (2 * (i + 2) + limit) as u8;
        }
        luts
    }
}

/// A plane that several loop-filter threads write at once.
///
/// Superblock rows are filtered as a wavefront: superblock (r, c) starts only after row r - 1 has finished
/// superblock c + 1, the last one there whose edges reach the samples that (r, c) reads or writes (an edge
/// reaches eight samples into the superblocks above and to the left). Superblocks filtered at the same time
/// therefore never touch the same sample, and the release/acquire progress counters make every sample a
/// thread reads one that was finished before it.
#[derive(Clone, Copy)]
struct Shared<'a> {
    ptr: *mut u16,
    len: usize,
    _plane: PhantomData<&'a mut [u16]>,
}

// SAFETY: concurrent use is limited to the disjoint superblocks described above.
unsafe impl Send for Shared<'_> {}
unsafe impl Sync for Shared<'_> {}

impl<'a> Shared<'a> {
    fn new(plane: &'a mut [u16]) -> Self {
        Shared { ptr: plane.as_mut_ptr(), len: plane.len(), _plane: PhantomData }
    }
}

impl Samples for Shared<'_> {
    #[inline]
    fn get(&self, i: usize) -> u16 {
        assert!(i < self.len);
        // SAFETY: in bounds, and no other thread is writing this sample (see `Shared`).
        unsafe { *self.ptr.add(i) }
    }

    #[inline]
    fn set(&mut self, i: usize, v: u16) {
        assert!(i < self.len);
        // SAFETY: in bounds, and no other thread is using this sample (see `Shared`).
        unsafe { *self.ptr.add(i) = v }
    }

    #[inline]
    fn as_mut_ptr_len(&mut self) -> (*mut u16, usize) {
        (self.ptr, self.len)
    }
}

#[derive(Clone, Copy)]
struct Shared8<'a> {
    ptr: *mut u8,
    len: usize,
    _plane: PhantomData<&'a mut [u8]>,
}

// SAFETY: same disjoint-superblock invariant as `Shared`.
unsafe impl Send for Shared8<'_> {}
unsafe impl Sync for Shared8<'_> {}

impl<'a> Shared8<'a> {
    fn new(plane: &'a mut [u8]) -> Self {
        Shared8 { ptr: plane.as_mut_ptr(), len: plane.len(), _plane: PhantomData }
    }
}

impl Samples8 for Shared8<'_> {
    #[inline]
    fn get(&self, i: usize) -> u8 {
        debug_assert!(i < self.len);
        // SAFETY: in bounds, and no other thread is writing this sample.
        unsafe { *self.ptr.add(i) }
    }

    #[inline]
    fn set(&mut self, i: usize, v: u8) {
        debug_assert!(i < self.len);
        // SAFETY: in bounds, and no other thread is using this sample.
        unsafe { *self.ptr.add(i) = v }
    }

    #[inline]
    fn as_mut_ptr_len(&mut self) -> (*mut u8, usize) {
        (self.ptr, self.len)
    }
}

/// Cache-line-aligned row progress with waiters-guarded condvar sleep (avoids false sharing and
/// `yield_now()` spin-wait thrashing under CPU contention).
#[repr(align(64))]
struct DoneRow {
    pos: AtomicUsize,
    waiters: AtomicUsize,
    mu: Mutex<()>,
    cv: Condvar,
}

impl DoneRow {
    fn new() -> Self {
        Self { pos: AtomicUsize::new(0), waiters: AtomicUsize::new(0), mu: Mutex::new(()), cv: Condvar::new() }
    }

    #[inline]
    fn advance(&self, val: usize) {
        self.pos.store(val, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) != 0 {
            let _g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
            self.cv.notify_all();
        }
    }

    #[inline]
    fn wait_for(&self, need: usize) {
        if self.pos.load(Ordering::Acquire) >= need {
            return;
        }
        for _ in 0..32 {
            std::hint::spin_loop();
            if self.pos.load(Ordering::Acquire) >= need {
                return;
            }
        }
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        while self.pos.load(Ordering::SeqCst) < need {
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        drop(g);
        self.waiters.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Marks a superblock row finished when dropped, also when filtering it panicked, so that the
/// threads waiting on it do not wait for ever.
struct RowDone<'a>(&'a DoneRow);

impl Drop for RowDone<'_> {
    fn drop(&mut self) {
        self.0.advance(usize::MAX);
    }
}

trait EdgeFilter {
    fn ls(&self) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn f(&mut self, dir: usize, pos: usize, count: usize, wd: usize, e: i32, i: i32, h: i32);

    /// Two 8-sample runs along the edge with their own thresholds; merges into a single 16-wide
    /// AVX2 call when both runs share identical width and filter thresholds.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn mix2(&mut self, dir: usize, pos: usize, wd1: usize, wd2: usize, e: (i32, i32), i: (i32, i32), h: (i32, i32)) {
        if wd1 == wd2 && e.0 == e.1 && i.0 == i.1 && h.0 == h.1 {
            self.f(dir, pos, 16, wd1, e.0, i.0, h.0);
            return;
        }
        let second = if dir == 0 { 8 * self.ls() } else { 8 };
        self.f(dir, pos, 8, wd1, e.0, i.0, h.0);
        self.f(dir, pos + second, 8, wd2, e.1, i.1, h.1);
    }
}

struct Plane<'a> {
    buf: Shared<'a>,
    ls: usize,
    bpp: u32,
    has_sse41: bool,
}

impl EdgeFilter for Plane<'_> {
    #[inline(always)]
    fn ls(&self) -> usize {
        self.ls
    }

    /// `dir` 0 filters the edges between columns, 1 the edges between rows.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn f(&mut self, dir: usize, pos: usize, count: usize, wd: usize, e: i32, i: i32, h: i32) {
        if dir == 0 {
            filter_edge_with(&mut self.buf, pos, 1, self.ls, count, wd, e, i, h, self.bpp, self.has_sse41);
        } else {
            filter_edge_with(&mut self.buf, pos, self.ls, 1, count, wd, e, i, h, self.bpp, self.has_sse41);
        }
    }
}

struct Plane8<'a> {
    buf: Shared8<'a>,
    ls: usize,
    has_avx2: bool,
    has_sse41: bool,
}

impl EdgeFilter for Plane8<'_> {
    #[inline(always)]
    fn ls(&self) -> usize {
        self.ls
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn f(&mut self, dir: usize, pos: usize, count: usize, wd: usize, e: i32, i: i32, h: i32) {
        if dir == 0 {
            filter_edge_u8_with(&mut self.buf, pos, 1, self.ls, count, wd, e, i, h, self.has_avx2, self.has_sse41);
        } else {
            filter_edge_u8_with(&mut self.buf, pos, self.ls, 1, count, wd, e, i, h, self.has_avx2, self.has_sse41);
        }
    }
}

fn thr(l: &Luts, lv: u8) -> (i32, i32, i32) {
    (l.mblim[lv as usize] as i32, l.lim[lv as usize] as i32, (lv >> 4) as i32)
}

#[allow(clippy::too_many_arguments)]
fn plane_cols<P: EdgeFilter>(p: &mut P, luts: &Luts, col: usize, ss_h: usize, ss_v: usize, level: &[u8; 64], mask: &[[u8; 4]; 8], dst: usize) {
    let ls = p.ls();
    let mut dst = dst;
    let mut lvl = 0usize;
    let mut y = 0;
    while y < 8 {
        let mut ptr = dst;
        let mut l = lvl;
        let hmask1 = mask[y];
        let hmask2 = mask[y + 1 + ss_v];
        let hm1 = (hmask1[0] | hmask1[1] | hmask1[2]) as u32;
        let hm13 = hmask1[3] as u32;
        let hm2 = (hmask2[1] | hmask2[2]) as u32;
        let hm23 = hmask2[3] as u32;
        let hm = hm1 | hm2 | hm13 | hm23;
        let l2 = 8usize << ss_v;
        let mut x = 1u32;
        while hm & !(x - 1) != 0 {
            if col != 0 || x > 1 {
                if hm1 & x != 0 {
                    let lv = level[l];
                    let (e, i, h) = thr(luts, lv);
                    if hmask1[0] as u32 & x != 0 {
                        if hmask2[0] as u32 & x != 0 {
                            p.f(0, ptr, 16, 16, e, i, h);
                        } else {
                            p.f(0, ptr, 8, 16, e, i, h);
                        }
                    } else if hm2 & x != 0 {
                        let (e2, i2, h2) = thr(luts, level[l + l2]);
                        let a = if hmask1[1] as u32 & x != 0 { 8 } else { 4 };
                        let b = if hmask2[1] as u32 & x != 0 { 8 } else { 4 };
                        p.mix2(0, ptr, a, b, (e, e2), (i, i2), (h, h2));
                    } else {
                        let wd = if hmask1[1] as u32 & x != 0 { 8 } else { 4 };
                        p.f(0, ptr, 8, wd, e, i, h);
                    }
                } else if hm2 & x != 0 {
                    let (e, i, h) = thr(luts, level[l + l2]);
                    let wd = if hmask2[1] as u32 & x != 0 { 8 } else { 4 };
                    p.f(0, ptr + 8 * ls, 8, wd, e, i, h);
                }
            }
            if ss_h != 0 {
                if x & 0xAA != 0 {
                    l += 2;
                }
            } else {
                if hm13 & x != 0 {
                    let (e, i, h) = thr(luts, level[l]);
                    if hm23 & x != 0 {
                        let (e2, i2, h2) = thr(luts, level[l + l2]);
                        p.mix2(0, ptr + 4, 4, 4, (e, e2), (i, i2), (h, h2));
                    } else {
                        p.f(0, ptr + 4, 8, 4, e, i, h);
                    }
                } else if hm23 & x != 0 {
                    let (e, i, h) = thr(luts, level[l + l2]);
                    p.f(0, ptr + 8 * ls + 4, 8, 4, e, i, h);
                }
                l += 1;
            }
            x <<= 1;
            ptr += 8 >> ss_h;
        }
        y += 2 << ss_v;
        dst += 16 * ls;
        lvl += 16 << ss_v;
    }
}

#[allow(clippy::too_many_arguments)]
fn plane_rows<P: EdgeFilter>(p: &mut P, luts: &Luts, row: usize, ss_h: usize, ss_v: usize, level: &[u8; 64], mask: &[[u8; 4]; 8], dst: usize) {
    let ls = p.ls();
    let mut dst = dst;
    let mut lvl = 0usize;
    for y in 0..8 {
        let mut ptr = dst;
        let mut l = lvl;
        let vmask = mask[y];
        let vm = (vmask[0] | vmask[1] | vmask[2]) as u32;
        let vm3 = vmask[3] as u32;
        let nx = 1u32 << (1 + ss_h);
        let mut x = 1u32;
        while vm & !(x - 1) != 0 {
            if row != 0 || y != 0 {
                if vm & x != 0 {
                    let (e, i, h) = thr(luts, level[l]);
                    if vmask[0] as u32 & x != 0 {
                        if vmask[0] as u32 & (x << (1 + ss_h)) != 0 {
                            p.f(1, ptr, 16, 16, e, i, h);
                        } else {
                            p.f(1, ptr, 8, 16, e, i, h);
                        }
                    } else if vm & (x << (1 + ss_h)) != 0 {
                        let (e2, i2, h2) = thr(luts, level[l + 1 + ss_h]);
                        let a = if vmask[1] as u32 & x != 0 { 8 } else { 4 };
                        let b = if vmask[1] as u32 & (x << (1 + ss_h)) != 0 { 8 } else { 4 };
                        p.mix2(1, ptr, a, b, (e, e2), (i, i2), (h, h2));
                    } else {
                        let wd = if vmask[1] as u32 & x != 0 { 8 } else { 4 };
                        p.f(1, ptr, 8, wd, e, i, h);
                    }
                } else if vm & (x << (1 + ss_h)) != 0 {
                    let (e, i, h) = thr(luts, level[l + 1 + ss_h]);
                    let wd = if vmask[1] as u32 & (x << (1 + ss_h)) != 0 { 8 } else { 4 };
                    p.f(1, ptr + 8, 8, wd, e, i, h);
                }
            }
            if ss_v == 0 {
                if vm3 & x != 0 {
                    let (e, i, h) = thr(luts, level[l]);
                    if vm3 & (x << (1 + ss_h)) != 0 {
                        let (e2, i2, h2) = thr(luts, level[l + 1 + ss_h]);
                        p.mix2(1, ptr + ls * 4, 4, 4, (e, e2), (i, i2), (h, h2));
                    } else {
                        p.f(1, ptr + ls * 4, 8, 4, e, i, h);
                    }
                } else if vm3 & (x << (1 + ss_h)) != 0 {
                    let (e, i, h) = thr(luts, level[l + 1 + ss_h]);
                    p.f(1, ptr + ls * 4 + 8, 8, 4, e, i, h);
                }
            }
            x <<= 2 << ss_h;
            ptr += 16;
            l += 2 << ss_h;
            let _ = nx;
        }
        if ss_v != 0 {
            if y & 1 != 0 {
                lvl += 16;
            }
        } else {
            lvl += 8;
        }
        dst += (8 * ls) >> ss_v;
    }
}

/// Filters a single superblock row `sbr` directly on mutable 8-bit `u8` plane tails beginning at `row0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn loopfilter_sb_row_u8_on(
    tails: &mut [&mut [u8]; 3],
    row0: [usize; 3],
    strides: [usize; 3],
    lflvl: &[Filt],
    sb_cols: usize,
    ss_h: usize,
    ss_v: usize,
    luts: &Luts,
    sbr: usize,
) {
    let uvm = if ss_h | ss_v != 0 { 1 } else { 0 };
    #[cfg(target_arch = "x86_64")]
    let (has_avx2, has_sse41) = (
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("sse4.1"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let (has_avx2, has_sse41) = (false, false);
    let [y, u, v] = tails;
    let planes = [Shared8::new(y), Shared8::new(u), Shared8::new(v)];
    let row = sbr * 8;
    let ly = row * 8 - row0[0];
    let cy = ((row * 8) >> ss_v) - row0[1];
    // The chroma of a tight picture may end in half a block (see `SharedPic::can_be_tight`), whose
    // other half is the start of the next row. The rows that filtering the last superblock touches
    // so are kept, and put back after it.
    let half = strides[1] % 8;
    let kept_rows = cy.saturating_sub(7) + 1..cy + (64 >> ss_v) + 1;
    let mut kept = [[0u8; 8]; 80];
    for sbc in 0..sb_cols {
        let f = &lflvl[sbr * sb_cols + sbc];
        let col = sbc * 8;
        let keep = half != 0 && sbc + 1 == sb_cols;
        {
            let mut p = Plane8 { buf: planes[0], ls: strides[0], has_avx2, has_sse41 };
            let dst = ly * strides[0] + col * 8;
            plane_cols(&mut p, luts, col, 0, 0, &f.level, &f.mask[0][0], dst);
            plane_rows(&mut p, luts, row, 0, 0, &f.level, &f.mask[0][1], dst);
        }
        for pl in 1..3 {
            let mut p = Plane8 { buf: planes[pl], ls: strides[pl], has_avx2, has_sse41 };
            let dst = cy * strides[pl] + ((col * 8) >> ss_h);
            plane_cols(&mut p, luts, col, ss_h, ss_v, &f.level, &f.mask[uvm][0], dst);
            if keep {
                for (k, y) in kept.iter_mut().zip(kept_rows.clone()) {
                    for (x, k) in k[..8 - half].iter_mut().enumerate() {
                        *k = p.buf.get(y * strides[pl] + x);
                    }
                }
            }
            plane_rows(&mut p, luts, row, ss_h, ss_v, &f.level, &f.mask[uvm][1], dst);
            if keep {
                for (k, y) in kept.iter().zip(kept_rows.clone()) {
                    for (x, &k) in k[..8 - half].iter().enumerate() {
                        p.buf.set(y * strides[pl] + x, k);
                    }
                }
            }
        }
    }
}

/// Filters a single superblock row `sbr` directly on mutable plane tails beginning at `row0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn loopfilter_sb_row_on(
    tails: &mut [&mut [u16]; 3],
    row0: [usize; 3],
    strides: [usize; 3],
    lflvl: &[Filt],
    sb_cols: usize,
    ss_h: usize,
    ss_v: usize,
    bpp: u32,
    luts: &Luts,
    sbr: usize,
) {
    let uvm = if ss_h | ss_v != 0 { 1 } else { 0 };
    #[cfg(target_arch = "x86_64")]
    let has_sse41 = std::arch::is_x86_feature_detected!("sse4.1");
    #[cfg(not(target_arch = "x86_64"))]
    let has_sse41 = false;
    let [y, u, v] = tails;
    let planes = [Shared::new(y), Shared::new(u), Shared::new(v)];
    let row = sbr * 8;
    let ly = row * 8 - row0[0];
    let cy = ((row * 8) >> ss_v) - row0[1];
    for sbc in 0..sb_cols {
        let f = &lflvl[sbr * sb_cols + sbc];
        let col = sbc * 8;
        {
            let mut p = Plane { buf: planes[0], ls: strides[0], bpp, has_sse41 };
            let dst = ly * strides[0] + col * 8;
            plane_cols(&mut p, luts, col, 0, 0, &f.level, &f.mask[0][0], dst);
            plane_rows(&mut p, luts, row, 0, 0, &f.level, &f.mask[0][1], dst);
        }
        for pl in 1..3 {
            let mut p = Plane { buf: planes[pl], ls: strides[pl], bpp, has_sse41 };
            let dst = cy * strides[pl] + ((col * 8) >> ss_h);
            plane_cols(&mut p, luts, col, ss_h, ss_v, &f.level, &f.mask[uvm][0], dst);
            plane_rows(&mut p, luts, row, ss_h, ss_v, &f.level, &f.mask[uvm][1], dst);
        }
    }
}

impl Dec {
    pub fn loopfilter(&mut self, sharpness: u8) {
        if self.h.lf_level == 0 {
            return;
        }
        let luts = Luts::new(sharpness);
        let (ss_h, ss_v) = (self.ss_h, self.ss_v);
        let bpp = self.bpp;
        let has_sse41 = self.has_sse41;
        let strides = self.cur.stride;
        let uvm = if ss_h | ss_v != 0 { 1 } else { 0 };
        let (sb_rows, sb_cols) = (self.sb_rows, self.sb_cols);
        let lflvl = &self.lflvl;
        let [y, u, v] = &mut self.cur.planes;
        let planes = [Shared::new(y), Shared::new(u), Shared::new(v)];
        let filter_sb = |sbr: usize, sbc: usize| {
            let f = &lflvl[sbr * sb_cols + sbc];
            let (row, col) = (sbr * 8, sbc * 8);
            {
                let mut p = Plane { buf: planes[0], ls: strides[0], bpp, has_sse41 };
                let dst = row * 8 * strides[0] + col * 8;
                plane_cols(&mut p, &luts, col, 0, 0, &f.level, &f.mask[0][0], dst);
                plane_rows(&mut p, &luts, row, 0, 0, &f.level, &f.mask[0][1], dst);
            }
            for pl in 1..3 {
                let mut p = Plane { buf: planes[pl], ls: strides[pl], bpp, has_sse41 };
                let dst = ((row * 8) >> ss_v) * strides[pl] + ((col * 8) >> ss_h);
                plane_cols(&mut p, &luts, col, ss_h, ss_v, &f.level, &f.mask[uvm][0], dst);
                plane_rows(&mut p, &luts, row, ss_h, ss_v, &f.level, &f.mask[uvm][1], dst);
            }
        };

        let threads = thread_count().min(crate::pool::threads()).min(4).min(sb_rows);
        if threads <= 1 {
            for sbr in 0..sb_rows {
                for sbc in 0..sb_cols {
                    filter_sb(sbr, sbc);
                }
            }
            return;
        }
        // Each thread takes the next unfiltered superblock row and follows two superblocks behind the
        // row above it (see `Shared`).
        let done: Vec<DoneRow> = (0..sb_rows).map(|_| DoneRow::new()).collect();
        let next = AtomicUsize::new(0);
        crate::pool::run(threads, |_| loop {
            let sbr = next.fetch_add(1, Ordering::Relaxed);
            if sbr >= sb_rows {
                break;
            }
            let _done = RowDone(&done[sbr]);
            for sbc in 0..sb_cols {
                if sbr > 0 {
                    done[sbr - 1].wait_for((sbc + 2).min(sb_cols));
                }
                filter_sb(sbr, sbc);
                done[sbr].advance(sbc + 1);
            }
        });
    }
}
