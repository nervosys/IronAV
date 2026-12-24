//! Loop filter: walks the per-superblock edge masks built while parsing blocks.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

use super::dec::*;
use super::lpf_dsp::{filter_edge_u8_with, filter_edge_with, Samples, Samples8};
#[cfg(target_arch = "x86_64")]
use super::lpf_dsp::{filter_col_edge32_avx2, filter_row_edge32_avx2, Edge32};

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

/// An edge along four units of eight samples, from the masks and the level of each unit and the bit of
/// the masks that is the unit's. `inner` picks the edges inside 8x8 blocks.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn edge32(luts: &Luts, inner: bool, masks: [&[u8; 4]; 4], bits: [usize; 4], levels: [u8; 4]) -> Edge32 {
    let mut edge = Edge32::default();
    for u in 0..4 {
        let on = |k: usize| (masks[u][k] >> bits[u] & 1) << u;
        if inner {
            edge.narrow |= on(3);
        } else {
            edge.wide |= on(0);
            edge.mid |= on(1);
            edge.narrow |= on(2);
        }
        let level = levels[u] as usize & 63;
        (edge.e[u], edge.i[u], edge.h[u]) = (luts.mblim[level], luts.lim[level], levels[u] >> 4);
    }
    // the widest one counts
    edge.mid &= !edge.wide;
    edge.narrow &= !(edge.wide | edge.mid);
    edge
}

/// [`plane_cols`] and [`plane_rows`] for a superblock at `dst` of an 8-bit plane, 32 samples at a time.
///
/// # Safety
/// AVX2 must be there, and `mask` have edges only where `buf` has samples on both sides of them: four,
/// or eight for the widest filter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn plane_sb32(p: &mut Plane8, luts: &Luts, row: usize, col: usize, ss_h: usize, ss_v: usize, level: &[u8; 64], masks: &[[[u8; 4]; 8]; 2], dst: usize) {
    let ls = p.ls;
    let (ptr, len) = p.buf.as_mut_ptr_len();
    let mask = &masks[0];
    for group in 0..2 >> ss_v {
        let ys = [0, 1, 2, 3].map(|u| (4 * group + u) << ss_v);
        let units = [&mask[ys[0]], &mask[ys[1]], &mask[ys[2]], &mask[ys[3]]];
        let base = dst + 32 * group * ls;
        let (mut main, mut inner) = (0, 0);
        for m in units {
            main |= m[0] | m[1] | m[2];
            inner |= m[3];
        }
        if ss_h != 0 {
            inner = 0;
        }
        if col == 0 {
            main &= !1;
        }
        let mut left = main | inner;
        while left != 0 {
            let x = left.trailing_zeros() as usize;
            left &= left - 1;
            let lx = if ss_h != 0 { x & !1 } else { x };
            let levels = [level[ys[0] * 8 + lx], level[ys[1] * 8 + lx], level[ys[2] * 8 + lx], level[ys[3] * 8 + lx]];
            for (on, inner, at) in [(main, false, base + (x << (3 - ss_h))), (inner, true, base + 8 * x + 4)] {
                if on >> x & 1 != 0 {
                    let edge = edge32(luts, inner, units, [x; 4], levels);
                    let span = if edge.wide != 0 { 8 } else { 4 };
                    assert!(at >= span && at + 31 * ls + span <= len);
                    filter_col_edge32_avx2(ptr.add(at), ls, &edge);
                }
            }
        }
    }

    let mask = &masks[1];
    for y in 0..8 {
        let m = &mask[y];
        let main = if row == 0 && y == 0 { 0 } else { m[0] | m[1] | m[2] };
        let inner = if ss_v == 0 { m[3] } else { 0 };
        let level = &level[if ss_v != 0 { y & !1 } else { y } * 8..][..8];
        for group in 0..2 >> ss_h {
            // the bits of the group's units
            let units = (if ss_h != 0 { 0x55 } else { 0x0f }) << (4 * group);
            let base = dst + ((8 * y) >> ss_v) * ls + 32 * group;
            let x = [(4 * group) << ss_h, (4 * group + 1) << ss_h, (4 * group + 2) << ss_h, (4 * group + 3) << ss_h];
            let levels = [level[x[0]], level[x[1]], level[x[2]], level[x[3]]];
            for (on, inner, at) in [(main, false, base), (inner, true, base + 4 * ls)] {
                if on & units == 0 {
                    continue;
                }
                let edge = edge32(luts, inner, [m; 4], x, levels);
                let span = if edge.wide != 0 { 8 } else { 4 };
                assert!(at >= span * ls);
                if at + (span - 1) * ls + 32 <= len {
                    filter_row_edge32_avx2(ptr.add(at), ls, &edge);
                    continue;
                }
                // the last rows of a picture without padding end before the superblock does
                for u in 0..4 {
                    let wd = [(edge.wide, 16), (edge.mid, 8), (edge.narrow, 4)].into_iter().find(|w| w.0 >> u & 1 != 0);
                    if let Some((_, wd)) = wd {
                        p.f(1, at + 8 * u, 8, wd, edge.e[u] as i32, edge.i[u] as i32, edge.h[u] as i32);
                    }
                }
            }
        }
    }
}

/// Filters a superblock of an 8-bit plane.
#[allow(clippy::too_many_arguments)]
fn plane_sb8(p: &mut Plane8, luts: &Luts, row: usize, col: usize, ss_h: usize, ss_v: usize, level: &[u8; 64], masks: &[[[u8; 4]; 8]; 2], dst: usize) {
    #[cfg(target_arch = "x86_64")]
    if p.has_avx2 {
        // SAFETY: AVX2 checked above; `Dec::lf_masks` sets edges only inside the picture.
        return unsafe { plane_sb32(p, luts, row, col, ss_h, ss_v, level, masks, dst) };
    }
    plane_cols(p, luts, col, ss_h, ss_v, level, &masks[0], dst);
    plane_rows(p, luts, row, ss_h, ss_v, level, &masks[1], dst);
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
            plane_sb8(&mut p, luts, row, col, 0, 0, &f.level, &f.mask[0], dst);
        }
        for pl in 1..3 {
            let mut p = Plane8 { buf: planes[pl], ls: strides[pl], has_avx2, has_sse41 };
            let dst = cy * strides[pl] + ((col * 8) >> ss_h);
            if keep {
                for (k, y) in kept.iter_mut().zip(kept_rows.clone()) {
                    for (x, k) in k[..8 - half].iter_mut().enumerate() {
                        *k = p.buf.get(y * strides[pl] + x);
                    }
                }
            }
            plane_sb8(&mut p, luts, row, col, ss_h, ss_v, &f.level, &f.mask[uvm], dst);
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

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// 32 samples at a time or 8 and 16, a superblock comes out the same.
    #[test]
    fn wide_kernels_match_the_narrow_ones() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) % n
        };
        const LS: usize = 96;
        let mut changed = 0;
        for trial in 0..4000 {
            let (ss_h, ss_v) = [(0, 0), (1, 1), (0, 1), (1, 0)][trial % 4];
            let luts = Luts::new(random(8) as u8);
            // blocks of two units of the plane a side, as the widest filter's are, which it reaches
            // across: one level and one kind of edge in each
            let mut level = [0u8; 64];
            let mut masks = [[[0u8; 4]; 8]; 2];
            let top = 1 + random(63);
            let size = 2 << (ss_h | ss_v);
            for (by, bx) in (0..8).step_by(size).flat_map(|y| (0..8).step_by(size).map(move |x| (y, x))) {
                let lv = 1 + random(top) as u8;
                let kinds = [random(5), random(5)];
                for (y, x) in (0..size * size).map(|k| (k / size, k % size)) {
                    level[(by + y) * 8 + bx + x] = lv;
                    for (dir, masks) in masks.iter_mut().enumerate() {
                        let (across, sub) = if dir == 0 { (x, ss_h) } else { (y, ss_v) };
                        let m = &mut masks[by + y];
                        match kinds[dir] {
                            0 if across == 0 => m[0] |= 1 << (bx + x),
                            1 | 2 if across % (1 << sub) == 0 => m[1] |= 1 << (bx + x),
                            3 => m[2] |= 1 << (bx + x),
                            _ => {}
                        }
                        // 4x4 transforms have edges around the 8x8 block too
                        if m[2] >> (bx + x) & 1 != 0 && random(4) != 0 {
                            m[3] |= 1 << (bx + x);
                        }
                    }
                }
            }
            let (base, noise) = (random(256) as i32, [1, 2, 6, 40, 256][random(5) as usize]);
            let mut a: Vec<u8> = (0..LS * 96).map(|_| (base + random(noise) as i32 - noise as i32 / 2).clamp(0, 255) as u8).collect();
            let mut b = a.clone();
            let before = a.clone();
            let (row, col) = (8 * random(2) as usize, 8 * random(2) as usize);
            let dst = 16 * LS + 16;
            let mut p = Plane8 { buf: Shared8::new(&mut a), ls: LS, has_avx2: true, has_sse41: true };
            plane_sb8(&mut p, &luts, row, col, ss_h, ss_v, &level, &masks, dst);
            let mut p = Plane8 { buf: Shared8::new(&mut b), ls: LS, has_avx2: false, has_sse41: false };
            plane_sb8(&mut p, &luts, row, col, ss_h, ss_v, &level, &masks, dst);
            assert!(a == b, "trial {trial}, subsampling {ss_h} {ss_v}, first at {:?}", a.iter().zip(&b).position(|(a, b)| a != b).map(|i| (i / LS - 16, i % LS - 16)));
            changed += usize::from(a != before);
        }
        assert!(changed > 1000, "only {changed} trials filtered anything");
    }
}
