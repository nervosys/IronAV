//! Wavefront parallel decoding of one slice segment: with `entropy_coding_sync_enabled_flag` every CTB row
//! of the segment is a substream with an entry point of its own, and a row may start its CTB `x` once the
//! row above has finished CTB `x + 1` (intra prediction, merge candidates and the CABAC contexts all
//! reach no further than that). Rows go to the threads in order, each thread decoding one row after
//! another, so the row a thread waits for is always held by a thread that is running or waiting for an
//! earlier one: the earliest unfinished row never waits. A row that fails (or a thread that panics)
//! aborts the segment and wakes every waiter.

use super::cabac::MAX_CONTEXTS;
use super::frame::CurPic;
use super::slice::{bad, Carry, Dec, PicRef, SliceCtx};
use ironav_core::{Error, ErrorCode, Result};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

/// The threads a decoder may run at once, shared by its pictures (each decoding thread holds one slot)
/// and the extra threads of wavefront rows: a picture decoded alone gets the whole machine, many
/// pictures at once leave nothing over.
pub(super) struct Budget {
    cap: usize,
    in_use: AtomicUsize,
    /// Slice segments decoded on several threads, for tests.
    segments: AtomicUsize,
    /// Whether to measure and pick whichever of rows-in-parallel and one-thread-per-segment is faster
    /// (a machine with every core busy, or a small picture, can make the parallel one slower); else
    /// rows always go in parallel when threads are free.
    adaptive: bool,
    /// Smoothed nanoseconds per CTB of segments decoded serially / in parallel (0: not measured yet).
    ns_per_ctb: [AtomicU64; 2],
    tick: AtomicUsize,
}

/// Threads taken from a `Budget`, given back when this is dropped.
pub(super) struct Slot<'a> {
    budget: &'a Budget,
    n: usize,
}

impl Slot<'_> {
    pub(super) fn count(&self) -> usize {
        self.n
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.budget.in_use.fetch_sub(self.n, Ordering::AcqRel);
    }
}

impl Budget {
    /// A budget that leaves the choice between serial and parallel rows to measurement.
    pub(super) fn adaptive(cap: usize) -> Self {
        Budget { adaptive: true, ..Self::new(cap) }
    }

    /// A budget under which rows always go in parallel when threads are free.
    pub(super) fn new(cap: usize) -> Self {
        Budget { cap: cap.max(1), in_use: AtomicUsize::new(0), segments: AtomicUsize::new(0), adaptive: false, ns_per_ctb: [AtomicU64::new(0), AtomicU64::new(0)], tick: AtomicUsize::new(0) }
    }

    /// Whether the next segment that could go by rows should: the faster way so far, trying the other now
    /// and then (the machine's load changes).
    pub(super) fn prefer_parallel(&self) -> bool {
        if !self.adaptive {
            return true;
        }
        let (s, p) = (self.ns_per_ctb[0].load(Ordering::Relaxed), self.ns_per_ctb[1].load(Ordering::Relaxed));
        if s == 0 {
            return false;
        }
        if p == 0 {
            return true;
        }
        let n = self.tick.fetch_add(1, Ordering::Relaxed);
        let parallel_wins = p.saturating_mul(16) < s.saturating_mul(15);
        if n % 24 == 23 {
            !parallel_wins
        } else {
            parallel_wins
        }
    }

    /// A segment of `ctbs` CTBs took `ns` nanoseconds, decoded in parallel or not.
    pub(super) fn record(&self, parallel: bool, ns: u64, ctbs: usize) {
        if ctbs == 0 {
            return;
        }
        let v = (ns / ctbs as u64).max(1);
        let a = &self.ns_per_ctb[usize::from(parallel)];
        let old = a.load(Ordering::Relaxed);
        a.store(if old == 0 { v } else { (old * 3 + v) / 4 }, Ordering::Relaxed);
    }

    pub(super) fn cap(&self) -> usize {
        self.cap
    }

    pub(super) fn segments(&self) -> usize {
        self.segments.load(Ordering::Relaxed)
    }

    /// The thread that is calling counts as one.
    pub(super) fn enter(&self) -> Slot<'_> {
        self.in_use.fetch_add(1, Ordering::AcqRel);
        Slot { budget: self, n: 1 }
    }

    /// Up to `want` more threads, as many as are free (possibly none).
    pub(super) fn extra(&self, want: usize) -> Slot<'_> {
        let mut cur = self.in_use.load(Ordering::Acquire);
        loop {
            let take = want.min(self.cap.saturating_sub(cur));
            if take == 0 {
                return Slot { budget: self, n: 0 };
            }
            match self.in_use.compare_exchange_weak(cur, cur + take, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Slot { budget: self, n: take },
                Err(c) => cur = c,
            }
        }
    }
}

/// What the threads decoding the rows of one slice segment share.
pub(super) struct WppRows {
    /// The picture CTB row of the segment's first row, and the CTB column its first CTB is in.
    pub(super) row0: usize,
    pub(super) x0: usize,
    /// Tile-scan (= raster) address of the segment's first CTB.
    pub(super) first_ts: usize,
    pub(super) rows: usize,
    /// Where each row's data starts, in bytes of the RBSP.
    pub(super) starts: Vec<usize>,
    /// The contexts the segment's first row starts from when it is not the first of the picture.
    pub(super) carry_wpp_ctx: Option<[u8; MAX_CONTEXTS]>,
    progress: Vec<AtomicUsize>,
    ctx: Vec<Mutex<Option<[u8; MAX_CONTEXTS]>>>,
    next: AtomicUsize,
    abort: AtomicBool,
    error: Mutex<Option<Error>>,
    waiting: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    /// The next row whose end the loop filters have not been told of, and which rows are complete.
    order: Mutex<(usize, Vec<bool>)>,
    fin: Mutex<Option<([u8; MAX_CONTEXTS], i32)>>,
}

impl WppRows {
    fn new(row0: usize, x0: usize, first_ts: usize, starts: Vec<usize>, carry_wpp_ctx: Option<[u8; MAX_CONTEXTS]>) -> Self {
        let rows = starts.len();
        let progress = (0..rows).map(|k| AtomicUsize::new(if k == 0 { x0 } else { 0 })).collect();
        WppRows {
            row0,
            x0,
            first_ts,
            rows,
            starts,
            carry_wpp_ctx,
            progress,
            ctx: (0..rows).map(|_| Mutex::new(None)).collect(),
            next: AtomicUsize::new(0),
            abort: AtomicBool::new(false),
            error: Mutex::new(None),
            waiting: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            order: Mutex::new((0, vec![false; rows])),
            fin: Mutex::new(None),
        }
    }

    pub(super) fn aborted(&self) -> bool {
        self.abort.load(Ordering::Acquire)
    }

    /// The next row nobody has taken.
    fn claim(&self) -> Option<usize> {
        if self.aborted() {
            return None;
        }
        let k = self.next.fetch_add(1, Ordering::AcqRel);
        (k < self.rows).then_some(k)
    }

    pub(super) fn row_ctx(&self, k: usize) -> Option<[u8; MAX_CONTEXTS]> {
        *self.ctx[k].lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn set_row_ctx(&self, k: usize, c: Option<[u8; MAX_CONTEXTS]>) {
        *self.ctx[k].lock().unwrap_or_else(PoisonError::into_inner) = c;
    }

    pub(super) fn set_final(&self, ctx: [u8; MAX_CONTEXTS], last_qp_y: i32) {
        *self.fin.lock().unwrap_or_else(PoisonError::into_inner) = Some((ctx, last_qp_y));
    }

    /// Row `k` has decoded up to CTB column `ctbs` (exclusive).
    pub(super) fn publish(&self, k: usize, ctbs: usize) {
        self.progress[k].store(ctbs, Ordering::SeqCst);
        self.wake_if_waiting();
    }

    fn wake_if_waiting(&self) {
        if self.waiting.load(Ordering::SeqCst) > 0 {
            // taking the lock orders this with a waiter between its check and its wait
            drop(self.lock.lock().unwrap_or_else(PoisonError::into_inner));
            self.cv.notify_all();
        }
    }

    /// Waits until row `k` has decoded up to CTB column `need`; returns how far it has got. Fails if the
    /// segment is aborted first.
    ///
    /// A CTB takes tens of microseconds, so a row follows the one above at about that distance: waiting is
    /// by spinning, then yielding, and only then by sleeping.
    pub(super) fn wait(&self, k: usize, need: usize) -> Result<usize> {
        let cur = |s: &Self| s.progress[k].load(Ordering::Acquire);
        let p = cur(self);
        if p >= need {
            return if self.aborted() { Err(bad("another CTB row failed")) } else { Ok(p) };
        }
        for i in 0..4000 {
            std::hint::spin_loop();
            let p = cur(self);
            if p >= need {
                return Ok(p);
            }
            if i % 256 == 255 && self.aborted() {
                return Err(bad("another CTB row failed"));
            }
        }
        for _ in 0..100 {
            std::thread::yield_now();
            let p = cur(self);
            if p >= need {
                return Ok(p);
            }
            if self.aborted() {
                return Err(bad("another CTB row failed"));
            }
        }
        let mut g = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let r = loop {
            let p = self.progress[k].load(Ordering::SeqCst);
            if p >= need {
                break Ok(p);
            }
            if self.aborted() {
                break Err(bad("another CTB row failed"));
            }
            // the timeout only guards against a lost wake-up; none is expected
            g = self.cv.wait_timeout(g, Duration::from_millis(20)).unwrap_or_else(PoisonError::into_inner).0;
        };
        self.waiting.fetch_sub(1, Ordering::SeqCst);
        r
    }

    /// Stops the segment, keeping the first error.
    fn fail(&self, e: Option<Error>) {
        if let Some(e) = e {
            self.error.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
        }
        self.abort.store(true, Ordering::SeqCst);
        drop(self.lock.lock().unwrap_or_else(PoisonError::into_inner));
        self.cv.notify_all();
    }

    /// Row `k` is decoded to its end: tells `hook` of the rows that are complete, in order.
    pub(super) fn row_complete(&self, k: usize, pic: &CurPic, hook: &(dyn Fn(&CurPic, usize) + Sync)) {
        let mut g = self.order.lock().unwrap_or_else(PoisonError::into_inner);
        g.1[k] = true;
        while g.0 < self.rows && g.1[g.0] {
            hook(pic, self.row0 + g.0 + 1);
            g.0 += 1;
        }
    }
}

/// Aborts the segment if the thread panics, so that no other waits for it for ever.
struct AbortOnPanic<'a>(&'a WppRows);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail(Some(Error::new(ErrorCode::Internal, "an HEVC wavefront thread panicked")));
        }
    }
}

/// How many rows the segment `ctx.hdr` can be decoded in, if it can be decoded by rows at all: pure
/// wavefronts (no tiles) with entry points inside the data and rows inside the picture.
pub(super) fn plan(ctx: &SliceCtx, rbsp_len: usize) -> Option<usize> {
    let (sps, pps, hdr) = (ctx.sps, ctx.pps, ctx.hdr);
    if !pps.entropy_sync || pps.tiles || hdr.entry_starts.len() < 2 {
        return None;
    }
    let row0 = hdr.segment_address / sps.ctb_w;
    let ok = row0 + hdr.entry_starts.len() <= sps.ctb_h && hdr.entry_starts.windows(2).all(|w| w[0] < w[1]) && hdr.entry_starts.iter().all(|&s| s < rbsp_len);
    ok.then_some(hdr.entry_starts.len())
}

fn worker(sh: &WppRows, ctx: &SliceCtx, pic: PicRef, rbsp: &[u8], carry: &Carry, hook: &(dyn Fn(&CurPic, usize) + Sync), ctbs: &AtomicUsize) {
    let _guard = AbortOnPanic(sh);
    let mut dec = match Dec::new(ctx, pic, rbsp, carry) {
        Ok(d) => d,
        Err(e) => return sh.fail(Some(e)),
    };
    let mut result = Ok(());
    while let Some(k) = sh.claim() {
        result = dec.run_wpp_row(sh, k, hook);
        if result.is_err() {
            break;
        }
    }
    ctbs.fetch_add(dec.take_ctbs_decoded(), Ordering::AcqRel);
    if let Err(e) = result {
        sh.fail(Some(e));
    }
}

/// Decodes the segment described by `ctx` with `extra` threads besides the calling one, `hook` being told
/// (in order) of each CTB row that is complete. `plan` must have approved it.
pub(super) fn run_segment(ctx: &SliceCtx, pic: &mut CurPic, rbsp: &[u8], carry: &mut Carry, hook: &(dyn Fn(&CurPic, usize) + Sync), extra: usize, budget: &Budget) -> Result<()> {
    let (sps, hdr) = (ctx.sps, ctx.hdr);
    let w = sps.ctb_w;
    let sh = WppRows::new(hdr.segment_address / w, hdr.segment_address % w, hdr.segment_address, hdr.entry_starts.clone(), carry.wpp_ctx);
    budget.segments.fetch_add(1, Ordering::Relaxed);
    let ctbs = AtomicUsize::new(0);
    {
        let base = PicRef::new(pic);
        let carry_in: &Carry = carry;
        std::thread::scope(|s| {
            for _ in 0..extra.min(sh.rows - 1) {
                // SAFETY: see `PicRef::share`; the rows are decoded in the order and lag `run_wpp_row` keeps
                let p = unsafe { base.share() };
                let (sh, ctbs) = (&sh, &ctbs);
                // a thread that cannot be started leaves its rows to the others
                let _ = std::thread::Builder::new().name("hevc-wpp".into()).stack_size(8 << 20).spawn_scoped(s, move || worker(sh, ctx, p, rbsp, carry_in, hook, ctbs));
            }
            // SAFETY: as above
            let p = unsafe { base.share() };
            worker(&sh, ctx, p, rbsp, carry_in, hook, &ctbs);
        });
    }
    pic.ctbs_done += ctbs.load(Ordering::Acquire);
    if let Some(e) = sh.error.lock().unwrap_or_else(PoisonError::into_inner).take() {
        return Err(e);
    }
    let Some((end_ctx, last_qp_y)) = sh.fin.lock().unwrap_or_else(PoisonError::into_inner).take() else {
        return Err(bad("slice segment has no end"));
    };
    carry.end_ctx = Some(end_ctx);
    carry.last_qp_y = last_qp_y;
    // what the next segment's first row starts from: the latest saved
    for k in (0..sh.rows).rev() {
        if let Some(c) = sh.row_ctx(k) {
            carry.wpp_ctx = Some(c);
            break;
        }
    }
    Ok(())
}
