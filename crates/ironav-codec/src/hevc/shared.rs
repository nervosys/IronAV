//! Pictures that other threads read while they are still being decoded: one thread publishes the rows
//! of a picture in order as they become final, and readers (motion compensation and temporal motion
//! vector prediction in the pictures that refer to it) wait for the rows they need.

use super::frame::{CurPic, MvField, PRED_INTER};
use super::ps::Sps;
use crate::plane_copy::PlanePool;
use ironav_core::VideoFrame;
use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// A buffer whose front part is read by several threads while one thread writes past it.
struct Cells<T>(Vec<UnsafeCell<T>>);

// SAFETY: elements are written only by a picture's one `Publisher`, and only past the published rows;
// readers see only the published rows (see `SharedFrame`), so no write overlaps a reference.
unsafe impl<T: Sync> Sync for Cells<T> {}

impl<T: Copy> Cells<T> {
    fn new(v: Vec<T>) -> Self {
        let mut v = ManuallyDrop::new(v);
        // SAFETY: UnsafeCell<T> has the same in-memory representation as T
        Cells(unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) })
    }

    fn into_vec(self) -> Vec<T> {
        let mut v = ManuallyDrop::new(self.0);
        // SAFETY: as in `new`
        unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
    }

    /// SAFETY: nothing may write the first `n` elements while the slice lives.
    unsafe fn prefix(&self, n: usize) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.0[..n].as_ptr().cast(), n) }
    }

    /// SAFETY: nothing may read or write the elements from `from` on while the slice lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn tail(&self, from: usize) -> &mut [T] {
        let t = &self.0[from..];
        unsafe { std::slice::from_raw_parts_mut(t.as_ptr().cast_mut().cast(), t.len()) }
    }
}

/// 16-bit samples in a byte buffer, read and written like `Cells<u16>`. Kept as bytes so that the
/// buffer can become an output frame's plane of samples (`Publisher::hand_over_planes`), which is a
/// `Vec<u8>`: a `Vec<u16>` cannot be one, as it is freed with a different alignment.
struct Words(Cells<u8>);

impl Words {
    /// Panics unless `b` holds whole samples at an address they can be read from. (An empty buffer,
    /// as an 8-bit picture has, may be anywhere: no sample is read from it.)
    fn new(b: Vec<u8>) -> Self {
        assert!(b.is_empty() || (b.len().is_multiple_of(2) && b.as_ptr().align_offset(2) == 0), "16-bit planes need aligned whole samples");
        Words(Cells::new(b))
    }

    fn into_bytes(self) -> Vec<u8> {
        self.0.into_vec()
    }

    /// SAFETY: as `Cells::prefix`, for samples.
    unsafe fn prefix(&self, n: usize) -> &[u16] {
        let b = &self.0 .0[..2 * n];
        if b.is_empty() {
            return &[];
        }
        // SAFETY: `b` holds `n` samples and is aligned for them (`new`); the caller excludes writes.
        unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), n) }
    }

    /// SAFETY: as `Cells::tail`, for samples.
    #[allow(clippy::mut_from_ref)]
    unsafe fn tail(&self, from: usize) -> &mut [u16] {
        let b = &self.0 .0[2 * from..];
        if b.is_empty() {
            return &mut [];
        }
        // SAFETY: as in `prefix`; the caller excludes other access, and `UnsafeCell` allows the write.
        unsafe { std::slice::from_raw_parts_mut(b.as_ptr().cast_mut().cast(), b.len() / 2) }
    }
}

/// A plane of `n` 16-bit samples of value `v`, in native byte order.
fn sample_bytes(n: usize, v: u16) -> Vec<u8> {
    if v == 0 {
        // demand-zero pages, which the workers fault in in parallel
        vec![0; 2 * n]
    } else {
        v.to_ne_bytes().repeat(n)
    }
}

fn fill_samples(b: &mut [u8], v: u16) {
    for s in b.as_chunks_mut::<2>().0 {
        s.copy_from_slice(&v.to_ne_bytes());
    }
}

/// The buffers of a published picture, for a new one to reuse.
struct Spare {
    /// 16-bit samples, as bytes (`Words`).
    planes: [Vec<u8>; 3],
    planes8: [Vec<u8>; 3],
    mv: Vec<MvField>,
}

/// Buffers of finished pictures, for the next ones: a buffer that was in use before is faster than a
/// fresh allocation, which costs page faults.
#[derive(Default)]
pub(super) struct BufPool {
    shared: Mutex<Vec<Spare>>,
    work: Mutex<Vec<CurPic>>,
    /// Output frame planes handed back by the caller.
    pub(super) planes: PlanePool,
}

const MAX_SPARE: usize = 40;

impl ironav_core::PlaneRecycler for BufPool {
    fn recycle(&self, planes: Vec<Vec<u8>>) {
        self.planes.give(planes);
    }
}

impl BufPool {
    /// Scratch buffers from a finished picture, including its decoding metadata.
    pub(super) fn take_work(&self) -> Option<CurPic> {
        self.work.lock().unwrap_or_else(PoisonError::into_inner).pop()
    }

    pub(super) fn give_work(&self, pic: CurPic) {
        let mut w = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        if w.len() < MAX_SPARE {
            w.push(pic);
        }
    }

    fn take_shared(&self, lens: [usize; 3], mv: usize, use_u8: bool) -> Option<Spare> {
        let mut s = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let idx = s
            .iter()
            .rposition(|b| {
                b.mv.len() == mv
                    && if use_u8 {
                        b.planes8.iter().zip(lens).all(|(p, n)| p.len() == n)
                    } else {
                        b.planes.iter().zip(lens).all(|(p, n)| p.len() == 2 * n)
                    }
            })
            // The planes of a picture that handed them to its output frame come back as output planes
            // (`Decoder::recycle`), so the spares of such pictures have none: take them from there.
            .or_else(|| s.iter().rposition(|b| b.mv.len() == mv))?;
        let mut spare = s.swap_remove(idx);
        drop(s);
        if use_u8 {
            for (p, n) in spare.planes8.iter_mut().zip(lens) {
                if p.len() != n {
                    *p = self.planes.take_overwritten(n, 0);
                }
            }
        } else {
            for (p, n) in spare.planes.iter_mut().zip(lens) {
                if p.len() != 2 * n {
                    *p = self.planes.take_overwritten(2 * n, 0);
                    if p.as_ptr().align_offset(2) != 0 {
                        // (no allocator hands out a buffer this large at an odd address)
                        *p = sample_bytes(n, 0);
                    }
                }
            }
        }
        Some(spare)
    }
}

/// A picture as other pictures and the output see it: its samples and motion field, and how many of its
/// luma rows are final.
pub struct SharedFrame {
    planes: [Words; 3],
    planes8: [Cells<u8>; 3],
    mv: Cells<MvField>,
    pub width: usize,
    pub height: usize,
    pub cwidth: usize,
    pub cheight: usize,
    /// Dimensions of the 16x16 collocated motion grid (ITU-T H.265 8.5.3.2.8).
    w16: usize,
    h16: usize,
    /// Vertical chroma subsampling shift.
    sy: usize,
    pub poc: i32,
    pub pts: i64,
    /// Conformance window: left, right, top, bottom (luma samples).
    pub crop: [usize; 4],
    pub bit_depth: u32,
    pub chroma_format: u32,
    /// Final luma rows. It only grows, and rows below it are never written again. Chroma rows are final
    /// in proportion; a value short of the height is a multiple of 4 and of the chroma row height.
    done: AtomicUsize,
    waiters: AtomicUsize,
    min_wait_row: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    /// The output frame, built by the thread that decoded the picture.
    output: Mutex<Option<VideoFrame>>,
    pool: Arc<BufPool>,
    /// A sub-layer non-reference picture of the highest sub-layer, which no picture refers to (ITU-T
    /// H.265 3.150): the decoded picture buffer marks it unused at once, keeping it out of every
    /// reference list, so nothing but its output frame reads its samples.
    pub(super) unreferenced: bool,
    /// Its planes became the planes of its output frame (`Publisher::hand_over_planes`).
    handed_over: AtomicBool,
    /// The caller takes frames that may share their planes with the decoder
    /// ([`ironav_core::Decoder::decode_shared`]).
    pub(super) share: bool,
}

impl SharedFrame {
    /// A picture of the size and format of `sps` none of whose rows are final yet (`grey` false), or a
    /// finished grey one.
    pub(super) fn new(pool: &Arc<BufPool>, sps: &Sps, poc: i32, pts: i64, grey: bool) -> SharedFrame {
        let (w, h) = (sps.width, sps.height);
        let (cw, ch) = match sps.chroma_format_idc {
            0 => (0, 0),
            1 => (w / 2, h / 2),
            2 => (w / 2, h),
            _ => (w, h),
        };
        let (w16, h16) = (w.div_ceil(16), h.div_ceil(16));
        let use_u8 = sps.bit_depth_luma == 8 && sps.bit_depth_chroma == 8;
        let mid = |bd: u32| 1u16 << (bd - 1);
        let lens = [w * h, cw * ch, cw * ch];
        let Spare { planes, planes8, mv } = match pool.take_shared(lens, w16 * h16, use_u8) {
            Some(mut s) => {
                if grey {
                    if use_u8 {
                        for p in &mut s.planes8 {
                            p.fill(128u8);
                        }
                    } else {
                        fill_samples(&mut s.planes[0], mid(sps.bit_depth_luma));
                        fill_samples(&mut s.planes[1], mid(sps.bit_depth_chroma));
                        fill_samples(&mut s.planes[2], mid(sps.bit_depth_chroma));
                    }
                    s.mv.fill(MvField::default());
                }
                s
            }
            None => {
                if use_u8 {
                    let v = if grey { 128u8 } else { 0u8 };
                    Spare {
                        planes: [Vec::new(), Vec::new(), Vec::new()],
                        planes8: [vec![v; lens[0]], vec![v; lens[1]], vec![v; lens[2]]],
                        mv: vec![MvField::default(); w16 * h16],
                    }
                } else if grey {
                    Spare {
                        planes: [sample_bytes(lens[0], mid(sps.bit_depth_luma)), sample_bytes(lens[1], mid(sps.bit_depth_chroma)), sample_bytes(lens[2], mid(sps.bit_depth_chroma))],
                        planes8: [Vec::new(), Vec::new(), Vec::new()],
                        mv: vec![MvField::default(); w16 * h16],
                    }
                } else {
                    // Demand-zero pages so workers fault them in parallel instead of serially on the caller thread.
                    Spare {
                        planes: [sample_bytes(lens[0], 0), sample_bytes(lens[1], 0), sample_bytes(lens[2], 0)],
                        planes8: [Vec::new(), Vec::new(), Vec::new()],
                        mv: vec![MvField::default(); w16 * h16],
                    }
                }
            }
        };
        let [a, b, c] = planes;
        let [a8, b8, c8] = planes8;
        SharedFrame {
            planes: [Words::new(a), Words::new(b), Words::new(c)],
            planes8: [Cells::new(a8), Cells::new(b8), Cells::new(c8)],
            mv: Cells::new(mv),
            width: w,
            height: h,
            cwidth: cw,
            cheight: ch,
            w16,
            h16,
            sy: sps.chroma_shift().1,
            poc,
            pts,
            crop: sps.crop,
            bit_depth: sps.bit_depth_luma,
            chroma_format: sps.chroma_format_idc,
            done: AtomicUsize::new(if grey { h } else { 0 }),
            waiters: AtomicUsize::new(0),
            min_wait_row: AtomicUsize::new(usize::MAX),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            output: Mutex::new(None),
            pool: pool.clone(),
            unreferenced: false,
            handed_over: AtomicBool::new(false),
            share: false,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.done.load(Ordering::Acquire) >= self.height
    }

    /// Waits until the first `rows` luma rows (all of them, if there are fewer) are final; returns how
    /// many rows are.
    pub fn wait(&self, rows: usize) -> usize {
        let rows = rows.min(self.height);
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

    /// Rows of component `c` that `d` final luma rows make final.
    fn plane_rows(&self, c: usize, d: usize) -> usize {
        match (c, d >= self.height) {
            (0, _) => d.min(self.height),
            (_, true) => self.cheight,
            _ => d >> self.sy,
        }
    }

    /// Number of 16x16 collocated motion rows ready once `d` luma rows are final.
    /// Row `y16` samples the 4x4 block at luma rows `16 * y16..16 * y16 + 4`.
    fn mv_rows(&self, d: usize) -> usize {
        if d >= self.height {
            self.h16
        } else {
            ((d + 12) / 16).min(self.h16)
        }
    }

    /// Whether this picture stores samples natively as `u8` (8-bit luma and chroma).
    #[inline(always)]
    pub fn is_u8(&self) -> bool {
        !self.planes8[0].0.is_empty()
    }

    /// Waits for `rows` luma rows using a caller-owned high-water cache to skip atomic loads on hit.
    #[inline(always)]
    pub fn wait_cached(&self, rows: usize, cached: &mut usize) -> usize {
        let rows = rows.min(self.height);
        if *cached >= rows {
            return *cached;
        }
        let d = self.wait(rows);
        *cached = d;
        d
    }

    /// The final rows of a plane, at least those that go with the first `rows` luma rows: waits for them.
    pub fn plane(&self, c: usize, rows: usize) -> &[u16] {
        let d = self.wait(rows);
        let stride = if c == 0 { self.width } else { self.cwidth };
        // SAFETY: the publisher wrote these rows before its release store of `done`, which `wait`
        // loaded with acquire, and from then on it writes only rows past them
        unsafe { self.planes[c].prefix(self.plane_rows(c, d) * stride) }
    }

    #[inline(always)]
    pub fn plane_cached(&self, c: usize, rows: usize, cached: &mut usize) -> &[u16] {
        let d = self.wait_cached(rows, cached);
        let stride = if c == 0 { self.width } else { self.cwidth };
        // SAFETY: as in `plane`
        unsafe { self.planes[c].prefix(self.plane_rows(c, d) * stride) }
    }

    /// The final rows of both chroma planes, waiting once for `rows` luma rows.
    #[inline]
    pub fn chroma_planes(&self, rows: usize) -> (&[u16], &[u16]) {
        let d = self.wait(rows);
        let len = self.plane_rows(1, d) * self.cwidth;
        // SAFETY: as in `plane`, rows below `done` are final and never written again.
        unsafe { (self.planes[1].prefix(len), self.planes[2].prefix(len)) }
    }

    #[inline(always)]
    pub fn chroma_planes_cached(&self, rows: usize, cached: &mut usize) -> (&[u16], &[u16]) {
        let d = self.wait_cached(rows, cached);
        let len = self.plane_rows(1, d) * self.cwidth;
        // SAFETY: as in `plane`
        unsafe { (self.planes[1].prefix(len), self.planes[2].prefix(len)) }
    }

    /// The final rows of an 8-bit plane, waiting via `cached`.
    #[inline(always)]
    pub fn plane8_cached(&self, c: usize, rows: usize, cached: &mut usize) -> &[u8] {
        let d = self.wait_cached(rows, cached);
        let stride = if c == 0 { self.width } else { self.cwidth };
        // SAFETY: as in `plane`
        unsafe { self.planes8[c].prefix(self.plane_rows(c, d) * stride) }
    }

    /// The final rows of both 8-bit chroma planes, waiting via `cached`.
    #[inline(always)]
    pub fn chroma_planes8_cached(&self, rows: usize, cached: &mut usize) -> (&[u8], &[u8]) {
        let d = self.wait_cached(rows, cached);
        let len = self.plane_rows(1, d) * self.cwidth;
        // SAFETY: as in `plane`
        unsafe { (self.planes8[1].prefix(len), self.planes8[2].prefix(len)) }
    }

    /// The whole plane, once the picture is final.
    pub fn full_plane(&self, c: usize) -> &[u16] {
        self.plane(c, self.height)
    }

    /// The whole 8-bit plane, once the picture is final.
    pub fn full_plane8(&self, c: usize) -> &[u8] {
        let d = self.wait(self.height);
        let stride = if c == 0 { self.width } else { self.cwidth };
        // SAFETY: as in `plane`
        unsafe { self.planes8[c].prefix(self.plane_rows(c, d) * stride) }
    }

    /// The collocated motion of the 16x16 block containing luma position (`x`, `y`), once its rows are final.
    pub fn mv(&self, x: usize, y: usize) -> Option<MvField> {
        let (x16, y16) = (x >> 4, y >> 4);
        if x16 >= self.w16 || y16 >= self.h16 {
            return None;
        }
        let d = self.wait(y16 * 16 + 4);
        // SAFETY: as in `plane`
        unsafe { self.mv.prefix(self.mv_rows(d) * self.w16) }.get(y16 * self.w16 + x16).copied()
    }

    #[inline(always)]
    pub fn mv_cached(&self, x: usize, y: usize, cached: &mut usize) -> Option<MvField> {
        let (x16, y16) = (x >> 4, y >> 4);
        if x16 >= self.w16 || y16 >= self.h16 {
            return None;
        }
        let d = self.wait_cached(y16 * 16 + 4, cached);
        // SAFETY: as in `plane`
        unsafe { self.mv.prefix(self.mv_rows(d) * self.w16) }.get(y16 * self.w16 + x16).copied()
    }

    /// The output frame built when the picture was decoded, if it was.
    pub fn take_output(&self) -> Option<VideoFrame> {
        self.output.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    pub fn set_output(&self, v: VideoFrame) {
        *self.output.lock().unwrap_or_else(PoisonError::into_inner) = Some(v);
    }

    /// Where the output frame's planes come from.
    pub(super) fn plane_pool(&self) -> &PlanePool {
        &self.pool.planes
    }

    /// Whether the output frame can lend this picture's own planes: nothing is cropped but rows at the
    /// bottom, so each plane's rows are its leading samples, one after another, and 16-bit samples
    /// are in the little-endian order output frames use.
    pub(super) fn lends_planes(&self) -> bool {
        let [cl, cr, ct, _] = self.crop;
        self.share && (self.is_u8() || cfg!(target_endian = "little")) && self.chroma_format != 0 && cl == 0 && cr == 0 && ct == 0
    }
}

impl ironav_core::PlaneSource for SharedFrame {
    fn plane(&self, c: usize) -> &[u8] {
        let d = self.wait(self.height);
        let n = self.plane_rows(c, d) * if c == 0 { self.width } else { self.cwidth };
        // SAFETY: as in `plane`: rows below `done` are final and never written again
        unsafe {
            if self.is_u8() {
                self.planes8[c].prefix(n)
            } else {
                self.planes[c].0.prefix(2 * n)
            }
        }
    }
}

impl Drop for SharedFrame {
    fn drop(&mut self) {
        let handed_over = *self.handed_over.get_mut();
        let keep = |v: Vec<u8>| {
            if handed_over {
                // the output frame owns this buffer now
                std::mem::forget(v);
                return Vec::new();
            }
            v
        };
        let take16 = |c: &mut Words| keep(std::mem::replace(c, Words(Cells(Vec::new()))).into_bytes());
        let take8 = |c: &mut Cells<u8>| keep(std::mem::replace(c, Cells(Vec::new())).into_vec());
        let [a, b, c] = &mut self.planes;
        let [a8, b8, c8] = &mut self.planes8;
        let spare = Spare {
            planes: [take16(a), take16(b), take16(c)],
            planes8: [take8(a8), take8(b8), take8(c8)],
            mv: std::mem::replace(&mut self.mv, Cells(Vec::new())).into_vec(),
        };
        let mut s = self.pool.shared.lock().unwrap_or_else(PoisonError::into_inner);
        if s.len() < MAX_SPARE {
            s.push(spare);
        }
    }
}

/// The one writer of a picture that other threads read while it is decoded. Dropping it marks the whole
/// picture final, so that if decoding stops early (a panic) no reader waits forever.
pub struct Publisher {
    pic: Arc<SharedFrame>,
    /// Final luma rows; what `done` holds, as this is its only writer.
    n: usize,
}

impl Publisher {
    pub(super) fn new(pic: SharedFrame) -> (Arc<SharedFrame>, Publisher) {
        let pic = Arc::new(pic);
        (pic.clone(), Publisher { pic, n: 0 })
    }

    pub fn pic(&self) -> &SharedFrame {
        &self.pic
    }

    /// Luma rows published so far.
    pub fn rows(&self) -> usize {
        self.n
    }

    /// The three planes from the first row that is not final on; the loop filters work on them in place
    /// until their rows are published.
    pub fn tails(&mut self) -> [&mut [u16]; 3] {
        let p = &*self.pic;
        let stride = [p.width, p.cwidth, p.cwidth];
        // SAFETY: readers see only rows below `done`, which equals `n`, and this publisher, borrowed
        // here for as long as the slices live, is the only writer
        std::array::from_fn(|c| unsafe { p.planes[c].tail(p.plane_rows(c, self.n) * stride[c]) })
    }

    /// One plane from its first unpublished row on, with its row stride and starting sample row.
    #[inline(always)]
    pub fn plane_tail(&mut self, c: usize) -> (&mut [u16], usize, usize) {
        let p = &*self.pic;
        let stride = if c == 0 { p.width } else { p.cwidth };
        let row0 = p.plane_rows(c, self.n);
        // SAFETY: as in `tails`, readers see only rows below `done`, and `&mut self` is unique.
        (unsafe { p.planes[c].tail(row0 * stride) }, stride, row0)
    }

    /// Published rows of component `c` (`0..plane_rows(c, self.n)`).
    #[inline(always)]
    pub fn published_plane(&self, c: usize) -> &[u16] {
        let p = &*self.pic;
        let stride = if c == 0 { p.width } else { p.cwidth };
        // SAFETY: only this publisher writes `planes`, and rows below `self.n` are final and never written again.
        unsafe { p.planes[c].prefix(p.plane_rows(c, self.n) * stride) }
    }

    /// The three 8-bit planes from the first row that is not final on.
    pub fn tails8(&mut self) -> [&mut [u8]; 3] {
        let p = &*self.pic;
        let stride = [p.width, p.cwidth, p.cwidth];
        // SAFETY: readers see only rows below `done`, which equals `n`, and `&mut self` is unique.
        std::array::from_fn(|c| unsafe { p.planes8[c].tail(p.plane_rows(c, self.n) * stride[c]) })
    }

    /// One 8-bit plane from its first unpublished row on, with its row stride and starting sample row.
    #[inline(always)]
    pub fn plane8_tail(&mut self, c: usize) -> (&mut [u8], usize, usize) {
        let p = &*self.pic;
        let stride = if c == 0 { p.width } else { p.cwidth };
        let row0 = p.plane_rows(c, self.n);
        // SAFETY: as in `tails8`, readers see only rows below `done`, and `&mut self` is unique.
        (unsafe { p.planes8[c].tail(row0 * stride) }, stride, row0)
    }

    /// Published rows of 8-bit component `c` (`0..plane_rows(c, self.n)`).
    #[inline(always)]
    pub fn published_plane8(&self, c: usize) -> &[u8] {
        let p = &*self.pic;
        let stride = if c == 0 { p.width } else { p.cwidth };
        // SAFETY: only this publisher writes `planes8`, and rows below `self.n` are final and never written again.
        unsafe { p.planes8[c].prefix(p.plane_rows(c, self.n) * stride) }
    }

    /// Rows of component `c` that `d` final luma rows make final.
    #[inline(always)]
    pub fn plane_rows(&self, c: usize, d: usize) -> usize {
        self.pic.plane_rows(c, d)
    }

    /// Makes the first `rows` luma rows final, publishing the 16x16 collocated motion grid from
    /// `mv` (4x4 rows masked by `mv_row_mask`) and `pred_mode` (both of width `w4`). The samples
    /// must have been written into `tails` already.
    pub fn advance(&mut self, rows: usize, mv: &[MvField], mv_row_mask: usize, pred_mode: &[u8], w4: usize) {
        let p = &*self.pic;
        let rows = rows.min(p.height);
        if rows <= self.n {
            return;
        }
        let (from_row, to_row) = (p.mv_rows(self.n), p.mv_rows(rows));
        if to_row > from_row {
            // SAFETY: only this publisher writes, and only 16x16 rows at or past `done`, to which
            // no reader has a reference.
            let dst = unsafe { p.mv.tail(from_row * p.w16) };
            for (dy, y16) in (from_row..to_row).enumerate() {
                let y4 = y16 * 4;
                let row4 = y4 * w4;
                let mv_row4 = (y4 & mv_row_mask) * w4;
                let out = &mut dst[dy * p.w16..(dy + 1) * p.w16];
                for (x16, slot) in out.iter_mut().enumerate() {
                    let x4 = x16 * 4;
                    *slot = if pred_mode[row4 + x4] == PRED_INTER { mv[mv_row4 + x4] } else { MvField::default() };
                }
            }
        }
        self.n = rows;
        self.mark(rows);
    }

    /// Stores the output frame, for the thread that emits it to find.
    pub fn set_output(&self, v: VideoFrame) {
        self.pic.set_output(v);
    }

    /// Gives the planes of an `unreferenced` picture away, to be the planes of its output frame instead
    /// of copies of them: 8-bit samples, or 16-bit ones in native byte order. Call it once, when every
    /// sample is written and before the last rows are published, and store the output frame before
    /// publishing them: the thread that emits the picture takes the stored frame once the picture is
    /// complete and then never reads its samples.
    pub fn hand_over_planes(&mut self) -> [Vec<u8>; 3] {
        let p = &*self.pic;
        assert!(p.unreferenced && self.n < p.height);
        assert!(!p.handed_over.swap(true, Ordering::Relaxed), "planes handed over twice");
        let u8 = p.is_u8();
        std::array::from_fn(|c| {
            let v = if u8 { &p.planes8[c].0 } else { &p.planes[c].0 .0 };
            // SAFETY: from here on the returned vector is the buffer's only owner: `SharedFrame::drop`
            // forgets the planes once `handed_over` is set. No other thread reads the samples: no
            // reference list holds an unreferenced picture, and its output frame is this vector.
            // `UnsafeCell<u8>` has the layout of `u8`.
            unsafe { Vec::from_raw_parts(v.as_ptr().cast_mut().cast::<u8>(), v.len(), v.capacity()) }
        })
    }

    fn mark(&self, rows: usize) {
        let p = &*self.pic;
        p.done.store(rows, Ordering::SeqCst);
        if p.waiters.load(Ordering::SeqCst) != 0 && (rows >= p.height || rows >= p.min_wait_row.load(Ordering::SeqCst)) {
            let _g = p.lock.lock().unwrap_or_else(PoisonError::into_inner);
            p.min_wait_row.store(usize::MAX, Ordering::SeqCst);
            p.cv.notify_all();
        }
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        if self.n < self.pic.height {
            // nothing writes the picture any more, so all of it can be read as it is
            self.mark(self.pic.height);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::frame::{PRED_INTRA, PRED_NONE};
    use super::super::{enc::syntax, ps::parse_sps};

    #[test]
    fn collocated_mv_publishes_on_16x16_grid_and_masks_non_inter() {
        // Height 40 is not a multiple of 16 (3 rows of 16x16 blocks: y=0, 16, 32).
        let sps = parse_sps(&syntax::sps(48, 40, [0; 4], 93, 0)).unwrap();
        let pool = Arc::new(BufPool::default());
        let (frame, mut publ) = Publisher::new(SharedFrame::new(&pool, &sps, 0, 0, false));
        let (w4, h4) = (sps.width / 4, sps.height / 4);
        let stale = MvField { mv: [[9, -7], [0, 0]], ref_idx: [0, -1], ref_poc: [1, 0], pred: 1 };
        let valid = MvField { mv: [[-3, 5], [0, 0]], ref_idx: [0, -1], ref_poc: [2, 0], pred: 1 };
        let mut mv = vec![stale; w4 * h4];
        let mut pred_mode = vec![PRED_NONE; w4 * h4];
        // Mark (16, 0) as inter with `valid`, (0, 16) as intra (stale `mv` must be masked),
        // and (32, 32) as inter in the partial bottom 16x16 row.
        pred_mode[4] = PRED_INTER;
        mv[4] = valid;
        pred_mode[4 * w4] = PRED_INTRA;
        pred_mode[8 * w4 + 8] = PRED_INTER;
        mv[8 * w4 + 8] = valid;

        // Advance incrementally (like row-following loop filters without SAO).
        publ.advance(20, &mv, usize::MAX, &pred_mode, w4);
        assert_eq!(frame.mv(0, 0), Some(MvField::default()));
        assert_eq!(frame.mv(16, 0), Some(valid));
        assert_eq!(frame.mv(0, 16), Some(MvField::default()));
        publ.advance(40, &mv, usize::MAX, &pred_mode, w4);
        assert_eq!(frame.mv(32, 32), Some(valid));
        assert_eq!(frame.mv(48, 0), None);
        assert_eq!(frame.mv(0, 48), None);
    }
}
