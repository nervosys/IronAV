//! What frames read of each other's motion: the vectors a frame saves (`MvRows`), published one row
//! of 64x64 blocks at a time while it is still being parsed, and the motion field (7.9) that a
//! later frame projects from them (`MotionField`), a row at a time as its own parsing gets there.
//!
//! A vector is only ever projected within its own row of 64x64 blocks, and a block only reads the
//! field in its own row, so row `k` of a field needs row `k` of each reference and nothing else.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, RwLock, RwLockReadGuard};

use super::block::Picture;
use super::inter_tables::DIV_MULT;
use super::mvpred::{SavedMv, MAX_FRAME_DISTANCE};
use super::obu::{rel_dist, FrameHeader, SequenceHeader, INTRA_ONLY_FRAME, KEY_FRAME};

/// No motion saved.
pub(crate) const NO_MV: SavedMv = SavedMv { rf: -1, mv: [0, 0] };
/// 8x8 rows in a row of 64x64 blocks.
const ROW8: usize = 8;

/// A frame's saved motion vectors (SavedRefFrames and SavedMvs), one per 8x8, in rows of 64x64
/// blocks that readers wait for.
#[derive(Default)]
pub struct MvRows {
    /// Per row of 64x64 blocks: `ROW8` rows of `stride`.
    rows: Vec<RwLock<Vec<SavedMv>>>,
    /// Per row, how many of its 4x4 columns are not saved yet; 0 once it can be read.
    left: Vec<AtomicUsize>,
    stride: usize,
    mu: Mutex<()>,
    cv: Condvar,
}

impl MvRows {
    /// For a frame of `mi_rows` by `mi_cols` 4x4s, with nothing saved, in `old`'s buffers.
    pub(crate) fn new(old: Option<MvRows>, mi_rows: usize, mi_cols: usize) -> MvRows {
        let (n, stride) = (mi_rows.div_ceil(16), mi_cols.div_ceil(2));
        let mut rows = old.map_or_else(Vec::new, |o| o.rows);
        rows.resize_with(n, Default::default);
        for r in &mut rows {
            let r = r.get_mut().unwrap_or_else(PoisonError::into_inner);
            r.clear();
            r.resize(ROW8 * stride, NO_MV);
        }
        MvRows { rows, left: (0..n).map(|_| AtomicUsize::new(mi_cols)).collect(), stride, mu: Mutex::new(()), cv: Condvar::new() }
    }

    /// Saves the 4x4 columns `mi_c0..mi_c1` of row `k` from `src`, `ROW8` rows of `src_stride` that
    /// start at `mi_c0`. Each column of a row is saved once, by the tile that holds it.
    pub(crate) fn save(&self, k: usize, (mi_c0, mi_c1): (usize, usize), src: &[SavedMv], src_stride: usize) {
        let Some(row) = self.rows.get(k) else { return };
        let (c0, n) = (mi_c0 / 2, mi_c1.div_ceil(2) - mi_c0 / 2);
        let mut row = row.write().unwrap_or_else(PoisonError::into_inner);
        for (d, s) in row.chunks_exact_mut(self.stride).zip(src.chunks(src_stride)) {
            d[c0..c0 + n].copy_from_slice(&s[..n]);
        }
        // Tiles count down one at a time, under the row's lock. A damaged stream may code one twice.
        let left = self.left[k].load(Ordering::Relaxed).saturating_sub(mi_c1 - mi_c0);
        self.left[k].store(left, Ordering::Release);
        drop(row);
        if left == 0 {
            self.wake();
        }
    }

    fn wake(&self) {
        // taken so that a reader is either yet to look or already waiting
        drop(self.mu.lock().unwrap_or_else(PoisonError::into_inner));
        self.cv.notify_all();
    }

    /// Lets readers have every row, saved or not: the frame is parsed, or never will be.
    pub(crate) fn open(&self) {
        for l in &self.left {
            l.store(0, Ordering::Release);
        }
        self.wake();
    }

    /// Row `k`, once it is saved.
    fn wait(&self, k: usize) -> RwLockReadGuard<'_, Vec<SavedMv>> {
        if self.left[k].load(Ordering::Acquire) != 0 {
            let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
            while self.left[k].load(Ordering::Acquire) != 0 {
                g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
        }
        self.rows[k].read().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A projected motion field entry: the motion vector and the distance it spans.
#[derive(Clone, Copy)]
pub(crate) struct Tpl {
    pub mv: [i16; 2],
    pub offset: i16,
}

/// `Tpl::mv[0]` where nothing was projected.
pub(crate) const INVALID_MV: i16 = i16::MIN;

/// A reference whose vectors a motion field projects.
struct Source {
    pic: Arc<Picture>,
    backward: bool,
    /// By the reference a vector points to: the distance it spans, and its projection's factor
    /// (get_mv_projection, before the division by 2^14). No distance: its vectors are not used.
    by_ref: [(i16, i32); 8],
}

/// A frame's motion field, shared by its tiles. Whichever needs a row first projects it.
#[derive(Default)]
pub(crate) struct MotionField {
    /// In projection order: later ones overwrite earlier ones.
    sources: Vec<Source>,
    rows: Vec<OnceLock<Vec<Tpl>>>,
    stride: usize,
    /// The 8x8 rows that references have vectors for. A row of 64x64 blocks may reach past them.
    saved_rows: usize,
    /// The 8x8 rows and columns vectors are projected into.
    max: [i32; 2],
}

impl MotionField {
    /// Picks the references to project, as libaom's av1_setup_motion_field. Reads their headers only.
    pub(crate) fn new(seq: &SequenceHeader, h: &FrameHeader, refs: &[Option<Arc<Picture>>; 8]) -> MotionField {
        let mut m = MotionField {
            sources: Vec::new(),
            rows: (0..h.mi_rows.div_ceil(16)).map(|_| OnceLock::new()).collect(),
            stride: h.mi_cols.div_ceil(2),
            saved_rows: h.mi_rows.div_ceil(2),
            max: [(h.mi_rows >> 1) as i32, (h.mi_cols >> 1) as i32],
        };
        if !seq.enable_order_hint {
            return m;
        }
        let ahead = |rf: usize| rel_dist(seq, h.order_hints[rf], h.order_hint) > 0;
        let mut stamp = 2i32;
        // LAST, unless it is the overlay of the golden frame
        if let Some(last) = &refs[1] {
            if last.saved_hints[7] != h.order_hints[4] {
                m.add(seq, h, last, true);
            }
            stamp -= 1;
        }
        for rf in [5, 6, 7] {
            if let Some(r) = &refs[rf] {
                if ahead(rf) && (rf != 7 || stamp >= 0) && m.add(seq, h, r, false) {
                    stamp -= 1;
                }
            }
        }
        if let (true, Some(r)) = (stamp >= 0, &refs[2]) {
            m.add(seq, h, r, true);
        }
        m
    }

    /// Projects from `r` too, if it has motion to project; `backward` is libaom's dir == 2.
    fn add(&mut self, seq: &SequenceHeader, h: &FrameHeader, r: &Arc<Picture>, backward: bool) -> bool {
        if r.frame_type == KEY_FRAME || r.frame_type == INTRA_ONLY_FRAME || r.mi_rows != h.mi_rows || r.mi_cols != h.mi_cols {
            return false;
        }
        let mut to_cur = rel_dist(seq, r.order_hint, h.order_hint);
        if backward {
            to_cur = -to_cur;
        }
        let mut by_ref = [(0i16, 0i32); 8];
        if to_cur.abs() <= MAX_FRAME_DISTANCE {
            for (rf, e) in by_ref.iter_mut().enumerate().skip(1) {
                let off = rel_dist(seq, r.order_hint, r.saved_hints[rf]);
                if off > 0 && off <= MAX_FRAME_DISTANCE {
                    *e = (off as i16, to_cur * DIV_MULT[off as usize]);
                }
            }
        }
        self.sources.push(Source { pic: r.clone(), backward, by_ref });
        true
    }

    /// The entry of the 8x8 at row `r8` and column `c8`. The first call in a row of 64x64 blocks
    /// waits for the references to have parsed that row.
    #[inline]
    pub(crate) fn at(&self, r8: usize, c8: usize) -> Tpl {
        let k = r8 / ROW8;
        self.rows[k].get_or_init(|| self.project_row(k))[(r8 % ROW8) * self.stride + c8]
    }

    /// motion_field_projection of row `k` of 64x64 blocks.
    fn project_row(&self, k: usize) -> Vec<Tpl> {
        let mut out = vec![Tpl { mv: [INVALID_MV, 0], offset: 0 }; ROW8 * self.stride];
        let rows = (self.max[0] - (k * ROW8) as i32).min(ROW8 as i32);
        for s in &self.sources {
            // How many 8x8 blocks a component moves a vector's position by. A saved component is at
            // most 4095 and a factor at most 31 * 2^14, so the product fits.
            let blocks = |v: i16, factor: i32| -> i32 {
                let x = v as i32 * factor;
                let n = ((x.abs() + (1 << 13)) >> 14) >> 6;
                if (x < 0) != s.backward {
                    -n
                } else {
                    n
                }
            };
            let mvs = s.pic.mvs.wait(k);
            for (br, row_mvs) in mvs.chunks_exact(self.stride).enumerate().take(self.saved_rows - k * ROW8) {
                for (bc, m) in row_mvs.iter().enumerate() {
                    if m.rf <= 0 {
                        continue;
                    }
                    let (offset, factor) = s.by_ref[m.rf as usize];
                    if offset == 0 {
                        continue;
                    }
                    let (row, col) = (br as i32 + blocks(m.mv[0], factor), bc as i32 + blocks(m.mv[1], factor));
                    let base_c = (bc & !7) as i32;
                    if row < 0 || row >= rows || col < (base_c - 8).max(0) || col >= (base_c + 16).min(self.max[1]) {
                        continue;
                    }
                    out[row as usize * self.stride + col as usize] = Tpl { mv: m.mv, offset };
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MV: SavedMv = SavedMv { rf: 1, mv: [8, -8] };

    #[test]
    fn a_row_is_readable_once_every_tile_has_saved_its_columns() {
        // 40 rows and 50 columns of 4x4s: three rows of 64x64 blocks, 25 8x8s wide
        let m = MvRows::new(None, 40, 50);
        let src = vec![MV; ROW8 * 25];
        std::thread::scope(|s| {
            let reader = s.spawn(|| m.wait(1).iter().filter(|v| v.rf == 1).count());
            m.save(1, (0, 32), &src, 16);
            assert_eq!(m.left[1].load(Ordering::Acquire), 18);
            assert!(!reader.is_finished());
            m.save(1, (32, 50), &src, 9);
            assert_eq!(reader.join().unwrap(), ROW8 * 25);
        });
        assert_eq!(m.left[0].load(Ordering::Acquire), 50);
        assert_eq!(m.left[2].load(Ordering::Acquire), 50);
    }

    #[test]
    fn opening_releases_readers_of_rows_that_were_never_saved() {
        let m = MvRows::new(None, 16, 16);
        std::thread::scope(|s| {
            let reader = s.spawn(|| m.wait(0).iter().all(|v| v.rf == -1));
            m.open();
            assert!(reader.join().unwrap());
        });
    }

    #[test]
    fn reused_buffers_hold_nothing_of_the_last_frame() {
        let m = MvRows::new(None, 16, 16);
        m.save(0, (0, 16), &[MV; ROW8 * 8], 8);
        let m = MvRows::new(Some(m), 32, 20);
        m.open();
        for k in 0..2 {
            let r = m.wait(k);
            assert_eq!(r.len(), ROW8 * 10);
            assert!(r.iter().all(|v| v.rf == -1));
        }
    }
}
