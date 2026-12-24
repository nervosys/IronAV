//! Tile decoding of intra frames (spec 5.11 and 7.10 to 7.13): superblock partitions, intra mode
//! info, palettes, transform sizes and types, coefficients, prediction and reconstruction.

use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use super::inter_tables::*;
use super::ipred::{predict_cfl, predict_cfl_u8, predict_intra, predict_intra_u8, Edges, Plane, Plane8};
use super::itx::{dc_only_add_u8, inverse_transform_add, inverse_transform_add_u8};
use super::lr;
use super::motion::{MotionField, MvRows, NO_MV};
use super::mvpred::*;
use super::obu::{seg_qidx, FrameHeader, SequenceHeader, TX_MODE_SELECT};
use super::qm_tables::weights;
use super::quant_tables::*;
use super::scan_tables::*;
use super::symbol::{Cdfs, SymbolDecoder};
use super::tables::*;
use ironav_core::Result;

pub(crate) const DC_PRED: u8 = 0;
/// interp_filter BILINEAR, the filter of intra block copy.
pub(crate) const BILINEAR: u8 = 3;
/// INTRABC_DELAY_PIXELS: how far the default intra block copy vector reaches left of its superblock.
const INTRABC_DELAY_PIXELS: i32 = 256;
/// MvCtx of intra block copy vectors, which keep their own MV CDFs.
const MV_INTRABC_CONTEXT: usize = 1;
/// The first and the last directional mode.
const V_PRED: u8 = 1;
const D67_PRED: u8 = 8;
pub(crate) const SMOOTH_PRED: u8 = 9;
const SMOOTH_H_PRED: u8 = 11;
const UV_CFL_PRED: u8 = 13;
pub(crate) const SEG_LVL_REF_FRAME: usize = 5;
pub(crate) const SEG_LVL_SKIP: usize = 6;
pub(crate) const SEG_LVL_GLOBALMV: usize = 7;

/// Block size by log2 width and height in 4-sample units (22 where there is none).
const BLOCK_BY_DIMS: [[u8; 6]; 6] = [
    [0, 1, 16, 22, 22, 22],
    [2, 3, 4, 18, 22, 22],
    [17, 5, 6, 7, 20, 22],
    [22, 19, 8, 9, 10, 22],
    [22, 22, 21, 11, 12, 13],
    [22, 22, 22, 22, 14, 15],
];

pub fn block_of(wl: i32, hl: i32) -> usize {
    BLOCK_BY_DIMS[wl.max(0) as usize][hl.max(0) as usize] as usize
}

/// get_plane_residual_size.
pub fn plane_block(b: usize, ssx: usize, ssy: usize) -> usize {
    block_of(MI_W_LOG2[b] as i32 - ssx as i32, MI_H_LOG2[b] as i32 - ssy as i32)
}

pub(crate) fn partition_subsize(p: usize, b: usize) -> usize {
    let (wl, hl) = (MI_W_LOG2[b] as i32, MI_H_LOG2[b] as i32);
    match p {
        0 => b,
        1 | 4 | 5 => block_of(wl, hl - 1),
        2 | 6 | 7 => block_of(wl - 1, hl),
        3 => block_of(wl - 1, hl - 1),
        8 => block_of(wl, hl - 2),
        _ => block_of(wl - 2, hl),
    }
}

pub(crate) const INTRA_MODE_CONTEXT: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];
const FILTER_INTRA_DIR: [u8; 5] = [0, 1, 2, 6, 0];
const COEFF_BASE_POS_CTX_OFFSET: [usize; 3] = [26, 31, 36];

/// What is kept of each block of the frame, packed to 16 bytes.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Mi {
    /// Motion vectors in eighth-pels (AV1 spec range fits in `i16`).
    pub mv_raw: [[i16; 2]; 2],
    /// RefFrames: -1 none, 0 intra, 1 to 7 LAST_FRAME to ALTREF_FRAME.
    pub ref_frame: [i8; 2],
    /// Bits 0..5: `size` (0..=21); bit 5: `skip`; bit 6: `is_inter`; bit 7: `skip_mode`.
    pub size_flags: u8,
    /// Bits 0..5: `y_mode` (0..=24); bits 5..8: `seg` (0..=7).
    pub ymode_seg: u8,
    /// Bits 0..4: `uv_mode` (0..=13); bits 4..6: `interp[0]`; bits 6..8: `interp[1]`.
    pub uv_interp: u8,
    /// Bits 0..5: `tx` (0..=18); bit 5: `comp_group_idx`; bit 6: `compound_idx`; bit 7: `MI_VAR_TX`.
    pub tx_comp: u8,
    /// Bits 0..4: `pal[0]` (0..=8); bits 4..8: `pal[1]` (0..=8).
    pub pal_packed: u8,
}

/// `Mi::tx_comp` bit 7: the transform size varies inside the block, and is in `FrameDec::mi_tx`.
const MI_VAR_TX: u8 = 0x80;

/// A `FrameDec::mi_at4` entry packs how far a 4x4 is from its block's top-left 4x4 (bits 0..5 columns,
/// bits 5..10 rows) and the generation of the frame that coded it (bits 10..16).
const MI_GEN_SHIFT: u32 = 10;
/// Generations run from 1 to this; 0 marks a 4x4 that was never coded.
const MI_GEN_MAX: u8 = 63;

const _: () = assert!(std::mem::size_of::<Mi>() == 16);

impl Mi {
    #[inline(always)]
    pub fn size(self) -> u8 {
        self.size_flags & 0x1F
    }
    #[inline(always)]
    pub fn skip(self) -> bool {
        (self.size_flags & 0x20) != 0
    }
    #[inline(always)]
    pub fn is_inter(self) -> bool {
        (self.size_flags & 0x40) != 0
    }
    #[inline(always)]
    pub fn skip_mode(self) -> bool {
        (self.size_flags & 0x80) != 0
    }
    #[inline(always)]
    pub fn y_mode(self) -> u8 {
        self.ymode_seg & 0x1F
    }
    #[inline(always)]
    pub fn seg(self) -> u8 {
        self.ymode_seg >> 5
    }
    #[inline(always)]
    pub fn uv_mode(self) -> u8 {
        self.uv_interp & 0x0F
    }
    #[inline(always)]
    pub fn interp(self) -> [u8; 2] {
        [(self.uv_interp >> 4) & 3, self.uv_interp >> 6]
    }
    #[inline(always)]
    pub fn tx(self) -> u8 {
        self.tx_comp & 0x1F
    }
    #[inline(always)]
    pub fn set_tx(&mut self, tx: u8) {
        self.tx_comp = (self.tx_comp & !0x1F) | (tx & 0x1F);
    }
    #[inline(always)]
    pub fn comp_group_idx(self) -> u8 {
        (self.tx_comp >> 5) & 1
    }
    #[inline(always)]
    pub fn compound_idx(self) -> u8 {
        (self.tx_comp >> 6) & 1
    }
    #[inline(always)]
    pub fn pal(self, plane: usize) -> u8 {
        if plane == 0 { self.pal_packed & 0x0F } else { self.pal_packed >> 4 }
    }
    #[inline(always)]
    pub fn mv(self, l: usize) -> Mv {
        [self.mv_raw[l][0] as i32, self.mv_raw[l][1] as i32]
    }
}

pub(crate) const MOTION_OBMC: u8 = 1;
pub(crate) const MOTION_LOCALWARP: u8 = 2;
pub(crate) const COMPOUND_WEDGE: u8 = 0;
pub(crate) const COMPOUND_DIFFWTD: u8 = 1;
pub(crate) const COMPOUND_AVERAGE: u8 = 2;
pub(crate) const COMPOUND_INTRA: u8 = 3;
pub(crate) const COMPOUND_DISTANCE: u8 = 4;

/// Which half of the work `decode_tile` does (see `FrameDec::pass`).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Pass {
    /// Parse and reconstruct each block as it is read.
    #[default]
    Fused,
    /// Read the symbols only: mode info, motion vectors, CDF updates and coefficients, recording
    /// what reconstruction needs in `FrameDec::recs`. Writes no pixels.
    Parse,
    /// Replay the parse pass's records: predict and reconstruct (`FrameDec::reconstruct`).
    Recon,
}

/// What the parse pass records for `FrameDec::reconstruct_sb_row`: each block's mode info in
/// decode order, and each coded transform block's end of its nonzero coefficients in `coef`, end
/// of block and type, with the dequantized nonzero coefficients themselves (position, value).
#[derive(Default)]
pub(crate) struct BlockRecs {
    blocks: Vec<Block>,
    tx: Vec<(u32, u16, u8)>,
    coef: Vec<(u16, i32)>,
    /// The colour maps of the blocks with a palette, each `color_map_size` in size.
    cmap: Vec<u8>,
    /// Where each tile's records start, in the order the tiles were parsed.
    tiles: Vec<TileRecs>,
}

/// One tile's place in the `BlockRecs`: its bounds (as `FrameDec::tile`), and its next block,
/// transform block, coefficient and color map to reconstruct.
#[derive(Clone, Copy)]
struct TileRecs {
    tile: [usize; 4],
    block: usize,
    /// The end of the tile's blocks.
    end: usize,
    tx: usize,
    coef: usize,
    cmap: usize,
}

impl BlockRecs {
    fn clear(&mut self) {
        self.blocks.clear();
        self.tx.clear();
        self.coef.clear();
        self.cmap.clear();
        self.tiles.clear();
    }
}

/// The mode info of the block being decoded.
#[derive(Default, Clone)]
pub(crate) struct Block {
    pub row: usize,
    pub col: usize,
    pub size: usize,
    pub bw4: usize,
    pub bh4: usize,
    pub has_chroma: bool,
    pub avail_u: bool,
    pub avail_l: bool,
    pub avail_u_c: bool,
    pub avail_l_c: bool,
    pub skip: bool,
    pub seg: usize,
    pub lossless: bool,
    pub y_mode: u8,
    pub uv_mode: u8,
    pub angle_y: i32,
    pub angle_uv: i32,
    pub cfl: [i32; 2],
    pub filter: Option<u8>,
    pub pal_size: [usize; 2],
    pub pal: [[u16; 8]; 3],
    pub tx: usize,
    pub max_luma_w: usize,
    pub max_luma_h: usize,
    pub qidx: i32,
    pub is_inter: bool,
    pub skip_mode: bool,
    pub ref_frame: [i8; 2],
    pub mv: [Mv; 2],
    pub interintra: bool,
    pub ii_mode: u8,
    pub wedge_ii: bool,
    pub wedge_index: usize,
    pub wedge_sign: usize,
    pub mask_type: usize,
    pub motion_mode: u8,
    pub compound_type: u8,
    pub comp_group_idx: u8,
    pub compound_idx: u8,
    pub interp: [u8; 2],
    /// Whether the transform sizes vary inside the block (read_var_tx_size wrote them).
    pub var_tx: bool,
    pub local_warp: [i32; 6],
    pub local_valid: bool,
}

/// Thread-safe recycle pool for AV1 reference plane (`Vec<u16>`) and saved-MV buffers.
/// Eliminates ~6-10 MB/frame of OS `VirtualAlloc`/`VirtualFree` + page-fault thrashing across
/// frame-parallel worker threads.
#[derive(Default)]
pub(crate) struct Av1BufPool {
    planes: Mutex<Vec<Vec<u16>>>,
    planes8: Mutex<Vec<Vec<u8>>>,
    mvs: Mutex<Vec<MvRows>>,
    scratch: Mutex<Vec<FrameScratch>>,
    /// Idle tile parsing workers (see `FrameShared::parse_worker`).
    parsers: Mutex<Vec<Box<FrameDec>>>,
}

/// The most idle tile parsing workers kept.
const MAX_PARSERS: usize = 48;

impl Av1BufPool {
    /// Per-frame decoder scratch: the most recently returned (warmest), or a new one.
    pub(crate) fn take_frame_scratch(&self) -> FrameScratch {
        self.scratch.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default()
    }

    /// Keeps a tile parsing worker for a later frame, letting go of the frame it worked on.
    pub(crate) fn give_parser(&self, mut w: Box<FrameDec>) {
        w.refs = Default::default();
        w.prev_seg = None;
        w.motion = Arc::default();
        w.mv_out = None;
        let mut idle = self.parsers.lock().unwrap_or_else(PoisonError::into_inner);
        if idle.len() >= MAX_PARSERS {
            idle.remove(0);
        }
        idle.push(w);
    }

    pub(crate) fn give_frame_scratch(&self, sc: FrameScratch) {
        self.scratch.lock().unwrap_or_else(PoisonError::into_inner).push(sc);
    }

    pub(crate) fn take_plane(&self, w: usize, h: usize) -> Plane {
        let need = w * h;
        if need == 0 {
            return Plane { data: Vec::new(), stride: w };
        }
        let reused = {
            let mut pool = self.planes.lock().unwrap_or_else(PoisonError::into_inner);
            let idx = pool
                .iter()
                .rposition(|v| v.len() == need)
                .or_else(|| pool.iter().rposition(|v| v.capacity() >= need && v.capacity() <= need.saturating_mul(2)));
            idx.map(|i| pool.swap_remove(i))
        };
        let data = match reused {
            Some(mut v) => {
                // Every pixel in `[0..mi_rows*4, 0..mi_cols*4]` is overwritten during tile decode,
                // and all postfilters/MC/output clamp to the active grid; skip 6.27 MB memset/frame.
                v.resize(need, 0);
                v
            }
            None => vec![0u16; need],
        };
        Plane { data, stride: w }
    }

    pub(crate) fn give_plane(&self, v: Vec<u16>) {
        if v.is_empty() {
            return;
        }
        let mut pool = self.planes.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.len() < 64 {
            pool.push(v);
        }
    }

    pub(crate) fn take_plane8(&self, w: usize, h: usize) -> Plane8 {
        let need = w * h;
        if need == 0 {
            return Plane8 { data: Vec::new(), stride: w };
        }
        let reused = {
            let mut pool = self.planes8.lock().unwrap_or_else(PoisonError::into_inner);
            let idx = pool
                .iter()
                .rposition(|v| v.len() == need)
                .or_else(|| pool.iter().rposition(|v| v.capacity() >= need && v.capacity() <= need.saturating_mul(2)));
            idx.map(|i| pool.swap_remove(i))
        };
        let data = match reused {
            Some(mut v) => {
                v.resize(need, 0);
                v
            }
            None => vec![0u8; need],
        };
        Plane8 { data, stride: w }
    }

    pub(crate) fn take_u8_out(&self, cap_need: usize) -> Vec<u8> {
        let reused = {
            let mut pool = self.planes8.lock().unwrap_or_else(PoisonError::into_inner);
            let idx = pool
                .iter()
                .rposition(|v| v.capacity() >= cap_need && v.capacity() <= cap_need.saturating_mul(2));
            idx.map(|i| pool.swap_remove(i))
        };
        match reused {
            Some(mut v) => {
                v.clear();
                v
            }
            None => Vec::with_capacity(cap_need),
        }
    }

    pub(crate) fn give_plane8(&self, v: Vec<u8>) {
        if v.is_empty() {
            return;
        }
        let mut pool = self.planes8.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.len() < 64 {
            pool.push(v);
        }
    }

    /// Saved motion vectors for a frame of `mi_rows` by `mi_cols` 4x4s, none saved yet.
    pub(crate) fn take_mvs(&self, mi_rows: usize, mi_cols: usize) -> MvRows {
        let old = self.mvs.lock().unwrap_or_else(PoisonError::into_inner).pop();
        MvRows::new(old, mi_rows, mi_cols)
    }

    pub(crate) fn give_mvs(&self, v: MvRows) {
        let mut pool = self.mvs.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.len() < 32 {
            pool.push(v);
        }
    }
}

/// Reusable per-worker scratch buffers for `FrameDec` (~6.5 MB for 1080p) so persistent frame
/// worker threads never hit OS alloc/free after frame 1.
#[derive(Default)]
pub(crate) struct FrameScratch {
    mi: Vec<Mi>,
    mi_at4: Vec<u16>,
    mi_tx: Vec<u8>,
    mi_stride: usize,
    mi_gen: u8,
    pal_colors: Vec<[u16; 16]>,
    cdef_idx: Vec<i8>,
    lf_tx: [Vec<u8>; 3],
    delta_lf: Vec<[i8; 4]>,
    above_lvl: [Vec<u8>; 3],
    above_dc: [Vec<u8>; 3],
    left_lvl: [Vec<u8>; 3],
    left_dc: [Vec<u8>; 3],
    above_seg_pred: Vec<u8>,
    left_seg_pred: Vec<u8>,
    color_map: [Vec<u8>; 2],
    dq: Vec<i32>,
    res: Vec<i32>,
    recs: BlockRecs,
    /// Record sets for tile workers to parse into.
    pub(crate) spare_recs: Vec<BlockRecs>,
    saved_mvs: Vec<SavedMv>,
    pred: [Vec<i32>; 2],
    pred16: [Vec<i16>; 2],
    tmp: Vec<i16>,
    mask: Vec<u8>,
}

/// Thread-safe 8-bit plane whose top rows (`< ready_y`) are read concurrently by dependent frames
/// while the producing worker streams postfilters into disjoint rows (`>= ready_y`).
pub struct RowPlane8 {
    data: Vec<UnsafeCell<u8>>,
    pub stride: usize,
}

// SAFETY: writers only access `tail_mut(row0)` for `row0 >= ready_y`; readers only access
// `prefix(rows)` for `rows <= ready_y` after synchronizing on `RowGate::wait_y`.
unsafe impl Sync for RowPlane8 {}

impl RowPlane8 {
    pub fn empty() -> Self {
        Self { data: Vec::new(), stride: 0 }
    }

    pub fn from_plane8(p: Plane8) -> Self {
        let mut v = ManuallyDrop::new(p.data);
        // SAFETY: `UnsafeCell<u8>` is `#[repr(transparent)]` with identical layout to `u8`.
        let data = unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) };
        Self { data, stride: p.stride }
    }

    pub fn take_vec(&mut self) -> Vec<u8> {
        let v = std::mem::take(&mut self.data);
        self.stride = 0;
        let mut v = ManuallyDrop::new(v);
        // SAFETY: inverse of `from_plane8`.
        unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
    }

    #[inline(always)]
    pub fn rows(&self) -> usize {
        self.data.len().checked_div(self.stride).unwrap_or(0)
    }

    /// Returns a shared view of the first `rows` finalized rows.
    ///
    /// # Safety
    /// Caller must have synchronized via `Picture::wait_y` so nothing mutates rows `< rows`.
    #[inline(always)]
    pub unsafe fn prefix(&self, rows: usize) -> &[u8] {
        let n = (rows * self.stride).min(self.data.len());
        unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast(), n) }
    }

    /// Returns a mutable view of rows `row0..` for the sole postfilter writer.
    ///
    /// # Safety
    /// Only the single postfilter thread may call this, and `row0` must be `>=` the
    /// plane's published `ready_y` row count so no reader aliases the returned slice.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub unsafe fn tail_mut(&self, row0: usize) -> &mut [u8] {
        let off = (row0 * self.stride).min(self.data.len());
        let len = self.data.len() - off;
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr().add(off).cast_mut().cast(), len) }
    }
}

/// Per-picture row-readiness gate for overlapping reference postfiltering with dependent inter frames.
pub struct RowGate {
    ready_y: AtomicUsize,
    waiters: AtomicUsize,
    mu: Mutex<()>,
    cv: Condvar,
}

impl RowGate {
    pub fn new(initial_y: usize) -> Self {
        Self {
            ready_y: AtomicUsize::new(initial_y),
            waiters: AtomicUsize::new(0),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    #[inline(always)]
    pub fn ready_y(&self) -> usize {
        self.ready_y.load(Ordering::Acquire)
    }

    #[inline]
    pub fn mark_ready_y(&self, y: usize) {
        self.ready_y.fetch_max(y, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) != 0 {
            let _g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
            self.cv.notify_all();
        }
    }

    #[inline]
    pub fn wait_y(&self, need_y: usize) -> usize {
        let cur = self.ready_y.load(Ordering::Acquire);
        if cur >= need_y {
            return cur;
        }
        for _ in 0..64 {
            std::hint::spin_loop();
            let cur = self.ready_y.load(Ordering::Acquire);
            if cur >= need_y {
                return cur;
            }
        }
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let res = loop {
            let cur = self.ready_y.load(Ordering::SeqCst);
            if cur >= need_y {
                break cur;
            }
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        };
        self.waiters.fetch_sub(1, Ordering::Relaxed);
        res
    }
}

/// A decoded frame as a reference: its pictures and what later frames read of its motion.
pub struct Picture {
    pub planes: [Plane; 3],
    pub planes8: [RowPlane8; 3],
    pub gate: RowGate,
    /// The upscaled width and the height.
    pub width: usize,
    pub height: usize,
    pub bd: u32,
    pub ss: [usize; 2],
    pub mono: bool,
    pub rgb: bool,
    pub frame_type: u8,
    pub order_hint: u32,
    /// SavedOrderHints: the order hints of the frame's references, by reference frame.
    pub saved_hints: [u32; 8],
    pub mi_rows: usize,
    pub mi_cols: usize,
    /// SavedRefFrames and SavedMvs, readable row by row while the frame is parsed. None of an intra
    /// frame's.
    pub mvs: Arc<MvRows>,
    /// SavedSegmentIds, one per 4x4, or empty. Set before the frame's CDFs are published: only a
    /// frame that starts from those reads them.
    pub seg_ids: OnceLock<Vec<u8>>,
    /// Optional buffer pool to return planes and MV arrays to on drop.
    pub(crate) pool: Option<Arc<Av1BufPool>>,
}

impl Picture {
    #[inline(always)]
    pub fn is_u8(&self) -> bool {
        self.planes8[0].stride > 0
    }

    #[inline(always)]
    pub fn wait_y(&self, need_y: usize) -> usize {
        self.gate.wait_y(need_y)
    }

    #[inline(always)]
    pub fn mark_ready_y(&self, y: usize) {
        self.gate.mark_ready_y(y);
    }

    /// The segment ids, or none.
    pub fn seg_ids(&self) -> &[u8] {
        self.seg_ids.get().map_or(&[], Vec::as_slice)
    }

    /// Releases everything a later frame may be waiting for, when nothing more will be written.
    pub(crate) fn open(&self) {
        self.mvs.open();
        self.mark_ready_y(usize::MAX);
    }

    /// Materializes `u16` planes from `planes8` (only used by rare paths such as film grain).
    pub fn to_u16_planes(&self) -> [Plane; 3] {
        self.wait_y(self.height);
        std::array::from_fn(|p| {
            let src = &self.planes8[p];
            if src.stride == 0 {
                Plane::new(0, 0)
            } else {
                // SAFETY: `wait_y(self.height)` above guarantees all rows are finalized and immutable.
                let s = unsafe { src.prefix(src.rows()) };
                Plane { data: s.iter().map(|&v| v as u16).collect(), stride: src.stride }
            }
        })
    }
}

impl ironav_core::PlaneSource for Picture {
    /// The whole of 8-bit plane `index`, rows `stride` apart. Lent only once every row is final
    /// (`lend_picture` waits for the whole picture), after which nothing writes to it.
    fn plane(&self, index: usize) -> &[u8] {
        let p = &self.planes8[index];
        // SAFETY: see above; a lent picture is complete, so its rows are immutable.
        unsafe { p.prefix(p.rows()) }
    }
}

impl ironav_core::PlaneRecycler for Av1BufPool {
    fn recycle(&self, planes: Vec<Vec<u8>>) {
        for p in planes {
            self.give_plane8(p);
        }
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.take() {
            for p in &mut self.planes {
                pool.give_plane(std::mem::take(&mut p.data));
            }
            for p in &mut self.planes8 {
                pool.give_plane8(p.take_vec());
            }
            if let Ok(mvs) = Arc::try_unwrap(std::mem::take(&mut self.mvs)) {
                pool.give_mvs(mvs);
            }
        }
    }
}

/// One tile's symbol decoder and CDFs.
pub struct Tile<'a> {
    pub sd: SymbolDecoder<'a>,
    pub cdf: Box<Cdfs>,
}

/// decode_signed_subexp_with_ref_bool: a value in [`low`, `high`) coded against `r`.
fn decode_signed_subexp(t: &mut Tile, low: i32, high: i32, k: u32, r: i32) -> i32 {
    let (mx, r) = (high - low, r - low);
    let v = decode_subexp(t, mx, k);
    let x = if (r << 1) <= mx { inverse_recenter(r, v) } else { mx - 1 - inverse_recenter(mx - 1 - r, v) };
    x + low
}

/// decode_subexp_bool (spec 5.11.58 helpers).
fn decode_subexp(t: &mut Tile, num_syms: i32, k: u32) -> i32 {
    let (mut i, mut mk) = (0u32, 0i32);
    loop {
        let b2 = if i > 0 { k + i - 1 } else { k };
        let a = 1i32 << b2;
        if num_syms <= mk + 3 * a {
            return t.sd.ns((num_syms - mk) as u32) as i32 + mk;
        }
        if t.sd.literal(1) == 0 {
            return t.sd.literal(b2) as i32 + mk;
        }
        i += 1;
        mk += a;
    }
}

fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if v & 1 != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

/// The decoding state of one frame: its pictures, the per-4x4 mode info and the tile contexts.
///
/// Its fields fall in three groups:
/// - frame-wide state that tile decoding only reads (`FrameShared`): the headers, the
///   reference pictures, the previous segment ids and the motion field;
/// - the frame's outputs, which tile decoding writes and reads within the tile's rectangle only:
///   the planes, the mode info grid and the palette colours, transform types, delta LF values,
///   CDEF indices, loop filter transform sizes, saved motion vectors and restoration units;
/// - the scratch state of the tile being decoded: the above and left contexts, the block, the
///   coefficient buffers and the prediction buffers.
///
/// The frame's own `FrameDec` holds the whole frame's outputs, and decodes tiles one after
/// another into them. A tile worker (`FrameShared::tile_worker`) is a `FrameDec` whose outputs
/// are a window over one tile's rectangle (`org` is the window's first 4x4 row and column).
/// Tiles are independent: above and left availability, the MV candidate scans, the warp
/// samples, OBMC neighbours, the intra edges (above-right and below-left availability) and the
/// segment id and CDEF contexts all stop at the tile's edges, and intra block copy (which reads
/// the frame being decoded) keeps its tiles on the frame. So workers decode on separate threads,
/// then each copies its window into its own part of the frame (`split_outputs`, `write_out`).
pub struct FrameDec {
    pub seq: SequenceHeader,
    pub h: FrameHeader,
    /// True when decoding an 8-bit non-superres non-RGB frame into native `u8` `planes8`.
    pub use_u8: bool,
    /// The output planes: the frame's, or a tile worker's window (from its `pix_org`).
    pub planes: [Plane; 3],
    /// Native 8-bit output planes when `use_u8` is true.
    pub planes8: [Plane8; 3],
    /// Mode info of each block, at the block's top-left 4x4 only: the other 4x4s of the window are
    /// stale. Read it with `mi_at`. Writing each block once, not once per 4x4, keeps most of this
    /// 2 MB grid (at 1080p) out of the caches.
    mi: Vec<Mi>,
    /// Per 4x4 of the window, `mi_stride` apart (see `mi_idx`): where its block's `mi` is, and the
    /// generation of the frame that coded it (see `MI_GEN_SHIFT`).
    mi_at4: Vec<u16>,
    /// The transform size per 4x4, written only in blocks where it varies (`MI_VAR_TX`).
    mi_tx: Vec<u8>,
    pub mi_stride: usize,
    /// Current frame's generation stamp in `mi_at4`, so that it need not be cleared for each frame.
    pub(crate) mi_gen: u8,
    /// The 4x4 row and column of the output window's top-left: 0, 0 but in a tile worker.
    pub(crate) org: [usize; 2],
    pal_colors: Vec<[u16; 16]>,
    /// cdef_idx per 64x64 block (-1 where none was read).
    pub cdef_idx: Vec<i8>,
    pub cdef_stride: usize,
    /// The transform size of each 4x4 of each plane, for the loop filter.
    pub lf_tx: [Vec<u8>; 3],
    pub lf_stride: [usize; 3],
    /// DeltaLF of each 4x4 block.
    pub delta_lf: Vec<[i8; 4]>,
    pub ss: [usize; 2],
    pub bd: u32,
    pub num_planes: usize,
    pub(crate) sb4: usize,
    above_lvl: [Vec<u8>; 3],
    above_dc: [Vec<u8>; 3],
    left_lvl: [Vec<u8>; 3],
    left_dc: [Vec<u8>; 3],
    above_seg_pred: Vec<u8>,
    left_seg_pred: Vec<u8>,
    pub(crate) tile: [usize; 4],
    current_q: i32,
    dlf: [i32; 4],
    read_deltas: bool,
    pub(crate) decoded: [[u64; DEC_STRIDE]; 3],
    pub(crate) b: Block,
    color_map: [Vec<u8>; 2],
    /// Padded 36x36 coefficient level grid (`4`-px zero border on right & bottom) for zero-bounds-check
    /// `base_ctx` and `br_ctx`. Kept zero between TUs by clearing written `eob` positions.
    levels: [u8; LVL_STRIDE * LVL_STRIDE],
    dq: Vec<i32>,
    res: Vec<i32>,
    pub(crate) has_avx2: bool,
    /// The restoration units of each plane (empty where the plane has none).
    pub lr: [lr::Units; 3],
    /// RefLrWiener and RefSgrXqd: the previous unit's values, which the next unit codes against.
    ref_wiener: [[[i32; 3]; 2]; 3],
    ref_sgr: [[i32; 2]; 3],
    /// The reference pictures by reference frame (LAST_FRAME to ALTREF_FRAME).
    pub refs: [Option<Arc<Picture>>; 8],
    /// PrevSegmentIds, when the primary reference frame has them.
    pub prev_seg: Option<Arc<Picture>>,
    /// The motion field, shared with the tile workers.
    pub(crate) motion: Arc<MotionField>,
    /// Where the frame's motion vectors go for later frames, shared with the tile workers.
    pub(crate) mv_out: Option<Arc<MvRows>>,
    /// The vectors of the superblock row being decoded, per 8x8 of the window's columns,
    /// `mvs_stride` apart. `decode_tile` copies them to `mv_out`. Empty for a frame that no other
    /// refers to.
    pub saved_mvs: Vec<SavedMv>,
    pub(crate) mvs_stride: usize,
    /// TxTypes of the luma 4x4s within the current block (at most 32x32 4x4s = 1 KB L1-hot).
    tx_types: [u8; 32 * 32],
    /// Shear parameters of each global motion model, when it can warp.
    pub(crate) gm_shear: [Option<[i32; 4]>; 8],
    pub(crate) pred: [Vec<i32>; 2],
    pub(crate) pred16: [Vec<i16>; 2],
    pub(crate) tmp: Vec<i16>,
    pub(crate) mask: Vec<u8>,
    /// Cached per-reference `ready_y` watermark to skip atomic loads on 99.9% of inter blocks.
    pub(crate) ref_done_y: [usize; 8],
    /// Whether `decode_tile` reconstructs as it parses or only parses (and records for
    /// `reconstruct`).
    pub(crate) pass: Pass,
    /// The parse pass's records, and `reconstruct`'s read positions in them.
    recs: BlockRecs,
    /// The records of the tiles that workers parsed (see `FrameShared::tile_worker`), a set per tile;
    /// tiles parsed in place are in `recs`.
    pub(crate) tile_recs: Vec<BlockRecs>,
    rec_tx: usize,
    rec_coef: usize,
    /// The first 4x4 row of the superblock row the second pass is at.
    rec_row: usize,
    /// The first plane row the planes hold, by plane: 0, but while `reconstruct_sb_row` writes
    /// into a published picture, the rows from just above the superblock row on (`pix_org`).
    pub(crate) row_base: [usize; 3],
}

const DEC_STRIDE: usize = 35;
const LVL_STRIDE: usize = 36;

/// What tile workers share with their frame: the frame-wide state that tile decoding reads and
/// never writes. Each tile starts from the same CDFs, which the caller hands to `decode_tile`.
#[derive(Clone)]
pub(crate) struct FrameShared {
    seq: SequenceHeader,
    h: FrameHeader,
    use_u8: bool,
    mi_gen: u8,
    refs: [Option<Arc<Picture>>; 8],
    prev_seg: Option<Arc<Picture>>,
    motion: Arc<MotionField>,
    mv_out: Option<Arc<MvRows>>,
}

impl FrameShared {
    /// The worker that decodes tile (`tile_row`, `tile_col`) on a thread of its own: the frame's
    /// shared state, fresh tile contexts, and outputs over the tile's rectangle (the superblocks
    /// it covers), for `write_out` and `merge_lr`.
    pub(crate) fn tile_worker(&self, tile_row: usize, tile_col: usize) -> FrameDec {
        let h = &self.h;
        let win = [h.mi_row_starts[tile_row], h.mi_row_starts[tile_row + 1], h.mi_col_starts[tile_col], h.mi_col_starts[tile_col + 1]];
        let mut w = FrameDec::with_window_mode(self.seq.clone(), self.h.clone(), win, self.use_u8, false);
        self.attach(&mut w);
        w
    }

    /// Gives a worker the frame's references and motion field.
    fn attach(&self, w: &mut FrameDec) {
        w.mi_gen = self.mi_gen;
        w.refs = self.refs.clone();
        w.prev_seg = self.prev_seg.clone();
        w.motion = self.motion.clone();
        w.mv_out = self.mv_out.clone();
    }

    /// As `tile_worker`, but it only parses, into `recs`, and has no planes. It reuses an idle worker
    /// from `pool` that had the same tile of a frame of the same shape: allocating its grids for every
    /// frame costs more than parsing a small tile.
    pub(crate) fn parse_worker(&self, tile_row: usize, tile_col: usize, mut recs: BlockRecs, pool: &Av1BufPool) -> Box<FrameDec> {
        let h = &self.h;
        let win = [h.mi_row_starts[tile_row], h.mi_row_starts[tile_row + 1], h.mi_col_starts[tile_col], h.mi_col_starts[tile_col + 1]];
        let idle = {
            let mut idle = pool.parsers.lock().unwrap_or_else(PoisonError::into_inner);
            idle.iter().rposition(|w| w.parses_like(self, win)).map(|i| idle.remove(i))
        };
        let mut w = match idle {
            Some(mut w) => {
                // `decode_tile` resets the contexts, and every block writes its own entries of the
                // other grids before anything reads them
                w.mi_at4.fill(0);
                w.cdef_idx.fill(-1);
                w.lr = lr_units(&self.seq, h);
                let mi_n = w.mi_at4.len();
                w.pal_colors.resize(if h.allow_screen_content_tools { mi_n } else { 0 }, [0; 16]);
                w.delta_lf.resize(if h.delta_lf_present { mi_n } else { 0 }, [0; 4]);
                w.gm_shear = std::array::from_fn(|i| super::inter::setup_shear(&h.gm_params[i]));
                w.ref_done_y = [0; 8];
                w.seq = self.seq.clone();
                w.h = h.clone();
                w
            }
            None => Box::new(FrameDec::with_window_mode(self.seq.clone(), h.clone(), win, self.use_u8, true)),
        };
        self.attach(&mut w);
        recs.clear();
        w.recs = recs;
        w.pass = Pass::Parse;
        w
    }
}

/// One tile's part of the frame's outputs: the rows of its rectangle in each output grid, which
/// the tile's worker writes (`FrameDec::write_out`) while the other tiles write theirs.
pub(crate) struct TileOut<'a> {
    planes: [Vec<&'a mut [u16]>; 3],
    planes8: [Vec<&'a mut [u8]>; 3],
    mi: Vec<&'a mut [Mi]>,
    mi_at4: Vec<&'a mut [u16]>,
    mi_tx: Vec<&'a mut [u8]>,
    pal_colors: Vec<&'a mut [[u16; 16]]>,
    delta_lf: Vec<&'a mut [[i8; 4]]>,
    cdef_idx: Vec<&'a mut [i8]>,
    lf_tx: [Vec<&'a mut [u8]>; 3],
}

/// The frame's restoration units, by plane, none of them read yet.
fn lr_units(seq: &SequenceHeader, h: &FrameHeader) -> [lr::Units; 3] {
    std::array::from_fn(|p| {
        if p >= seq.num_planes() || h.lr_type[p] == lr::RESTORE_NONE {
            return lr::Units::default();
        }
        let (sx, sy) = if p == 0 { (0, 0) } else { (seq.subsampling_x as usize, seq.subsampling_y as usize) };
        let unit = h.lr_size[p] as usize;
        let cols = lr::count_units(unit, (h.upscaled_width as usize + sx) >> sx);
        let rows = lr::count_units(unit, (h.height as usize + sy) >> sy);
        lr::Units { cols, rows, u: vec![lr::Unit::default(); cols * rows] }
    })
}

/// Splits a grid of rows `stride` long at the row bounds `rows` and the column bounds `cols`
/// (each from 0 to the grid's extent, ascending): each rectangle's rows, in raster order. Rows
/// past the last row bound are left out.
fn split_grid<'a, T>(data: &'a mut [T], stride: usize, rows: &[usize], cols: &[usize]) -> Vec<Vec<&'a mut [T]>> {
    let nc = cols.len() - 1;
    let mut out: Vec<Vec<&mut [T]>> = (0..(rows.len() - 1) * nc).map(|_| Vec::new()).collect();
    if stride == 0 {
        return out;
    }
    let mut tr = 0;
    for (y, mut rest) in data.chunks_mut(stride).enumerate() {
        while tr + 1 < rows.len() && y >= rows[tr + 1] {
            tr += 1;
        }
        if tr + 1 == rows.len() {
            break;
        }
        for k in 0..nc {
            let w = (cols[k + 1] - cols[k]).min(rest.len());
            let (seg, r) = std::mem::take(&mut rest).split_at_mut(w);
            out[tr * nc + k].push(seg);
            rest = r;
        }
    }
    out
}

/// Copies the grid `src` (rows `stride` long) into the rows `dst`.
fn paste<T: Copy>(dst: &mut [&mut [T]], src: &[T], stride: usize) {
    if stride == 0 {
        return;
    }
    for (d, s) in dst.iter_mut().zip(src.chunks_exact(stride)) {
        let n = d.len().min(s.len());
        d[..n].copy_from_slice(&s[..n]);
    }
}

impl FrameDec {
    pub fn new(seq: SequenceHeader, h: FrameHeader) -> FrameDec {
        let win = [0, h.mi_rows, 0, h.mi_cols];
        FrameDec::with_window(seq, h, win)
    }

    /// Constructs a full-frame `FrameDec` reusing planes/MVs from `pool` and per-frame scratch
    /// buffers from `sc`, avoiding OS heap allocation/deallocation on steady-state frames.
    pub(crate) fn new_reused(seq: SequenceHeader, h: FrameHeader, pool: &Av1BufPool, sc: &mut FrameScratch) -> FrameDec {
        #[inline]
        fn reset_vec<T: Clone>(src: &mut Vec<T>, len: usize, val: T) -> Vec<T> {
            let mut v = std::mem::take(src);
            v.resize(len, val.clone());
            v.fill(val);
            v
        }
        #[inline]
        fn take_scratch<T: Clone>(src: &mut Vec<T>, len: usize, val: T) -> Vec<T> {
            let mut v = std::mem::take(src);
            v.resize(len, val);
            v
        }
        let sb = if seq.use_128x128_superblock { 128 } else { 64 };
        let ss = [seq.subsampling_x as usize, seq.subsampling_y as usize];
        let (r1, c1) = (h.mi_rows, h.mi_cols);
        let (aw, ah) = ((c1 * 4).div_ceil(sb) * sb, (r1 * 4).div_ceil(sb) * sb);
        let num_planes = seq.num_planes();
        let use_u8 = seq.bit_depth == 8 && h.superres_denom == 8 && !seq.rgb;
        let (planes, planes8) = if use_u8 {
            (
                [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)],
                [
                    pool.take_plane8(aw, ah),
                    if num_planes > 1 { pool.take_plane8(aw >> ss[0], ah >> ss[1]) } else { Plane8::new(0, 0) },
                    if num_planes > 1 { pool.take_plane8(aw >> ss[0], ah >> ss[1]) } else { Plane8::new(0, 0) },
                ],
            )
        } else {
            (
                [
                    pool.take_plane(aw, ah),
                    pool.take_plane(aw >> ss[0], ah >> ss[1]),
                    pool.take_plane(aw >> ss[0], ah >> ss[1]),
                ],
                [Plane8::new(0, 0), Plane8::new(0, 0), Plane8::new(0, 0)],
            )
        };
        let mi_n = c1 * r1;
        let cdef_stride = c1.div_ceil(16);
        let lf_stride = [aw / 4, (aw >> ss[0]) / 4, (aw >> ss[0]) / 4];
        // Every 4x4 inside `mi_rows x mi_cols` is written by `transform_block` before `lf` reads it.
        let lf_tx = [
            take_scratch(&mut sc.lf_tx[0], lf_stride[0] * ah / 4, 0),
            take_scratch(&mut sc.lf_tx[1], lf_stride[1] * (ah >> ss[1]) / 4, 0),
            take_scratch(&mut sc.lf_tx[2], lf_stride[2] * (ah >> ss[1]) / 4, 0),
        ];
        // Entries left from earlier frames have other generations, so clear them only when those run
        // out, or when the grid's shape changes and their offsets no longer fit it.
        let mi = take_scratch(&mut sc.mi, mi_n, Mi::default());
        let mi_tx = take_scratch(&mut sc.mi_tx, mi_n, 0);
        let mut mi_at4 = std::mem::take(&mut sc.mi_at4);
        let mi_gen = if sc.mi_gen >= MI_GEN_MAX || mi_at4.len() != mi_n || sc.mi_stride != c1 {
            mi_at4.clear();
            mi_at4.resize(mi_n, 0);
            1u8
        } else {
            sc.mi_gen + 1
        };
        sc.mi_gen = mi_gen;
        sc.mi_stride = c1;
        let mvs_stride = c1.div_ceil(2);
        let actx_len = aw / 4 + 32;
        let lctx_len = ah / 4 + 32;
        let lr_units: [lr::Units; 3] = std::array::from_fn(|p| {
            if p >= num_planes || h.lr_type[p] == lr::RESTORE_NONE {
                return lr::Units::default();
            }
            let (sx, sy) = if p == 0 { (0, 0) } else { (ss[0], ss[1]) };
            let unit = h.lr_size[p] as usize;
            let cols = lr::count_units(unit, (h.upscaled_width as usize + sx) >> sx);
            let rows = lr::count_units(unit, (h.height as usize + sy) >> sy);
            lr::Units { cols, rows, u: vec![lr::Unit::default(); cols * rows] }
        });
        let pal_colors = if h.allow_screen_content_tools {
            // read only for a neighbour with a palette, which has written its entries in this frame
            take_scratch(&mut sc.pal_colors, mi_n, [0; 16])
        } else {
            Vec::new()
        };
        let delta_lf = if h.delta_lf_present {
            reset_vec(&mut sc.delta_lf, mi_n, [0; 4])
        } else {
            Vec::new()
        };
        // Non-reference leaf frames (`refresh_frame_flags == 0`) are never referenced by later
        // frames' motion fields, so skip writing `saved_mvs`.
        let saved_mvs = if h.refresh_frame_flags != 0 {
            take_scratch(&mut sc.saved_mvs, sb / 8 * mvs_stride, NO_MV)
        } else {
            Vec::new()
        };
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;
        FrameDec {
            lr: lr_units,
            ref_wiener: [[lr::WIENER_TAPS_MID; 2]; 3],
            ref_sgr: [lr::SGRPROJ_XQD_MID; 3],
            pal_colors,
            cdef_idx: reset_vec(&mut sc.cdef_idx, cdef_stride * r1.div_ceil(16), -1),
            cdef_stride,
            delta_lf,
            mi,
            mi_at4,
            mi_tx,
            mi_stride: c1,
            mi_gen,
            org: [0, 0],
            lf_tx,
            lf_stride,
            use_u8,
            planes,
            planes8,
            ss,
            bd: seq.bit_depth,
            num_planes,
            sb4: sb / 4,
            above_lvl: [
                reset_vec(&mut sc.above_lvl[0], actx_len, 0),
                reset_vec(&mut sc.above_lvl[1], actx_len, 0),
                reset_vec(&mut sc.above_lvl[2], actx_len, 0),
            ],
            above_dc: [
                reset_vec(&mut sc.above_dc[0], actx_len, 0),
                reset_vec(&mut sc.above_dc[1], actx_len, 0),
                reset_vec(&mut sc.above_dc[2], actx_len, 0),
            ],
            left_lvl: [
                reset_vec(&mut sc.left_lvl[0], lctx_len, 0),
                reset_vec(&mut sc.left_lvl[1], lctx_len, 0),
                reset_vec(&mut sc.left_lvl[2], lctx_len, 0),
            ],
            left_dc: [
                reset_vec(&mut sc.left_dc[0], lctx_len, 0),
                reset_vec(&mut sc.left_dc[1], lctx_len, 0),
                reset_vec(&mut sc.left_dc[2], lctx_len, 0),
            ],
            tile: [0; 4],
            current_q: h.base_q_idx,
            dlf: [0; 4],
            read_deltas: false,
            decoded: [[0u64; DEC_STRIDE]; 3],
            b: Block::default(),
            color_map: [take_scratch(&mut sc.color_map[0], 64 * 64, 0), take_scratch(&mut sc.color_map[1], 64 * 64, 0)],
            levels: [0u8; LVL_STRIDE * LVL_STRIDE],
            dq: reset_vec(&mut sc.dq, 1024, 0),
            res: take_scratch(&mut sc.res, 4096, 0),
            has_avx2,
            above_seg_pred: reset_vec(&mut sc.above_seg_pred, actx_len, 0),
            left_seg_pred: reset_vec(&mut sc.left_seg_pred, lctx_len, 0),
            refs: Default::default(),
            prev_seg: None,
            motion: Arc::default(),
            mv_out: None,
            saved_mvs,
            mvs_stride,
            tx_types: [0u8; 32 * 32],
            gm_shear: std::array::from_fn(|i| super::inter::setup_shear(&h.gm_params[i])),
            pred: if use_u8 {
                [std::mem::take(&mut sc.pred[0]), std::mem::take(&mut sc.pred[1])]
            } else {
                [take_scratch(&mut sc.pred[0], 128 * 128, 0), take_scratch(&mut sc.pred[1], 128 * 128, 0)]
            },
            pred16: if use_u8 {
                [take_scratch(&mut sc.pred16[0], 128 * 128, 0), take_scratch(&mut sc.pred16[1], 128 * 128, 0)]
            } else {
                [std::mem::take(&mut sc.pred16[0]), std::mem::take(&mut sc.pred16[1])]
            },
            tmp: take_scratch(&mut sc.tmp, 128 * (128 * 2 + 16 + 8), 0),
            mask: take_scratch(&mut sc.mask, 128 * 128, 0),
            ref_done_y: [0; 8],
            pass: Pass::Fused,
            recs: {
                let mut r = std::mem::take(&mut sc.recs);
                r.clear();
                r
            },
            tile_recs: Vec::new(),
            rec_tx: 0,
            rec_coef: 0,
            rec_row: 0,
            row_base: [0; 3],
            seq,
            h,
        }
    }

    /// Returns this `FrameDec`'s scratch buffers back into `sc` (and any unconsumed planes/MVs
    /// into `pool`) so the worker thread can reuse them on its next frame without OS allocs.
    pub(crate) fn recycle_into(mut self, pool: &Av1BufPool, sc: &mut FrameScratch) {
        for p in &mut self.planes {
            pool.give_plane(std::mem::take(&mut p.data));
        }
        for p in &mut self.planes8 {
            pool.give_plane8(std::mem::take(&mut p.data));
        }
        sc.mi = self.mi;
        sc.mi_at4 = self.mi_at4;
        sc.mi_tx = self.mi_tx;
        if !self.pal_colors.is_empty() {
            sc.pal_colors = self.pal_colors;
        }
        sc.cdef_idx = self.cdef_idx;
        sc.lf_tx = self.lf_tx;
        if !self.delta_lf.is_empty() {
            sc.delta_lf = self.delta_lf;
        }
        sc.above_lvl = self.above_lvl;
        sc.above_dc = self.above_dc;
        sc.left_lvl = self.left_lvl;
        sc.left_dc = self.left_dc;
        sc.above_seg_pred = self.above_seg_pred;
        sc.left_seg_pred = self.left_seg_pred;
        sc.color_map = self.color_map;
        sc.dq = self.dq;
        sc.res = self.res;
        sc.recs = self.recs;
        sc.spare_recs.append(&mut self.tile_recs);
        if !self.saved_mvs.is_empty() {
            sc.saved_mvs = self.saved_mvs;
        }
        sc.pred = self.pred;
        sc.pred16 = self.pred16;
        sc.tmp = self.tmp;
        sc.mask = self.mask;
    }

    /// Whether this idle parsing worker's grids fit the tile `win` (its 4x4 rows and columns) of
    /// `frame`.
    fn parses_like(&self, frame: &FrameShared, win: [usize; 4]) -> bool {
        let (h, seq) = (&frame.h, &frame.seq);
        self.org == [win[0], win[2]]
            && self.mi_stride == win[3] - win[2]
            && self.mi_at4.len() == (win[1] - win[0]) * (win[3] - win[2])
            && (self.h.mi_rows, self.h.mi_cols) == (h.mi_rows, h.mi_cols)
            && self.sb4 == if seq.use_128x128_superblock { 32 } else { 16 }
            && self.ss == [seq.subsampling_x as usize, seq.subsampling_y as usize]
            && self.num_planes == seq.num_planes()
            && self.bd == seq.bit_depth
            && self.use_u8 == frame.use_u8
            && self.saved_mvs.is_empty() == (h.refresh_frame_flags == 0)
    }

    /// The records a tile worker parsed.
    pub(crate) fn take_recs(&mut self) -> BlockRecs {
        std::mem::take(&mut self.recs)
    }

    /// The frame-wide state its tile workers share.
    pub(crate) fn shared(&self) -> FrameShared {
        FrameShared {
            seq: self.seq.clone(),
            h: self.h.clone(),
            use_u8: self.use_u8,
            mi_gen: self.mi_gen,
            refs: self.refs.clone(),
            prev_seg: self.prev_seg.clone(),
            motion: self.motion.clone(),
            mv_out: self.mv_out.clone(),
        }
    }

    /// A frame state like this one's, with nothing coded: the same headers, references and motion
    /// field, and outputs over the whole frame. A tile encoder's worker codes one tile into it, and
    /// `merge_tile` then copies the tile into the frame.
    pub(crate) fn peer(&self) -> FrameDec {
        let mut w = FrameDec::with_window(self.seq.clone(), self.h.clone(), [0, self.h.mi_rows, 0, self.h.mi_cols]);
        w.refs = self.refs.clone();
        w.prev_seg = self.prev_seg.clone();
        w.motion = self.motion.clone();
        w
    }

    /// Copies into this frame the outputs of tile `tile` (its 4x4 rows and columns, as
    /// `FrameDec::tile`) from `w`, a frame state over the whole frame (see `peer`) that coded it:
    /// planes, mode info, palette colours, delta LF values, CDEF indices, loop filter transform sizes
    /// and restoration units. The tile's superblocks are copied whole.
    pub(crate) fn merge_tile(&mut self, w: &FrameDec, tile: [usize; 4]) {
        // copies the rectangle of rows `r0..r1` and columns `c0..c1` of a grid `stride` wide
        fn copy<T: Copy>(dst: &mut [T], src: &[T], stride: usize, (r0, r1): (usize, usize), (c0, c1): (usize, usize)) {
            if stride == 0 {
                return;
            }
            for r in r0..r1 {
                let (a, b) = (r * stride + c0, r * stride + c1.min(stride));
                if b > dst.len() || b > src.len() {
                    break;
                }
                dst[a..b].copy_from_slice(&src[a..b]);
            }
        }
        let [rs, re, cs, ce] = tile;
        let sb4 = self.sb4;
        // the tile's superblocks: the end rounded up to whole superblocks
        let (re_sb, ce_sb) = (re.div_ceil(sb4) * sb4, ce.div_ceil(sb4) * sb4);
        for p in 0..self.num_planes {
            let (sx, sy) = if p == 0 { (0, 0) } else { (self.ss[0], self.ss[1]) };
            let (stride, rows) = (self.planes[p].stride, self.planes[p].data.len() / self.planes[p].stride.max(1));
            let rect = ((rs * 4) >> sy, ((re_sb * 4) >> sy).min(rows));
            copy(&mut self.planes[p].data, &w.planes[p].data, stride, rect, ((cs * 4) >> sx, (ce_sb * 4) >> sx));
            let ls = self.lf_stride[p];
            let rows = self.lf_tx[p].len() / ls.max(1);
            copy(&mut self.lf_tx[p], &w.lf_tx[p], ls, (rs >> sy, (re_sb >> sy).min(rows)), (cs >> sx, ce_sb >> sx));
        }
        let ms = self.mi_stride;
        copy(&mut self.mi, &w.mi, ms, (rs, re), (cs, ce));
        copy(&mut self.mi_at4, &w.mi_at4, ms, (rs, re), (cs, ce));
        copy(&mut self.mi_tx, &w.mi_tx, ms, (rs, re), (cs, ce));
        copy(&mut self.pal_colors, &w.pal_colors, ms, (rs, re), (cs, ce));
        copy(&mut self.delta_lf, &w.delta_lf, ms, (rs, re), (cs, ce));
        copy(&mut self.cdef_idx, &w.cdef_idx, self.cdef_stride, (rs >> 4, re.div_ceil(16)), (cs >> 4, ce.div_ceil(16)));
        self.merge_lr(&w.lr, tile);
    }

    /// The frame's outputs split by tile, in tile order: disjoint parts, one per tile worker.
    pub(crate) fn split_outputs(&mut self) -> Vec<TileOut<'_>> {
        let h = &self.h;
        // the tile bounds in an output grid: the tile starts scaled by `f`, then `end`
        let bounds = |starts: &[usize], f: &dyn Fn(usize) -> usize, end: usize| -> Vec<usize> {
            let mut v: Vec<usize> = starts[..starts.len() - 1].iter().map(|&s| f(s)).collect();
            v.push(end);
            v
        };
        let (rs, cs) = (&h.mi_row_starts, &h.mi_col_starts);
        let (mi_rows, mi_cols) = (bounds(rs, &|s| s, h.mi_rows), bounds(cs, &|s| s, h.mi_cols));
        let n = (rs.len() - 1) * (cs.len() - 1);
        let mut it_planes: Vec<std::vec::IntoIter<Vec<&mut [u16]>>> = Vec::new();
        let mut it_planes8: Vec<std::vec::IntoIter<Vec<&mut [u8]>>> = Vec::new();
        let mut it_lf: Vec<std::vec::IntoIter<Vec<&mut [u8]>>> = Vec::new();
        for (p, ((pl, pl8), lf)) in self.planes.iter_mut().zip(self.planes8.iter_mut()).zip(self.lf_tx.iter_mut()).enumerate() {
            let (sx, sy) = if p == 0 { (0, 0) } else { (self.ss[0], self.ss[1]) };
            let rows = bounds(rs, &|s| (s * 4) >> sy, pl.data.len() / pl.stride.max(1));
            let cols = bounds(cs, &|s| (s * 4) >> sx, pl.stride);
            it_planes.push(split_grid(&mut pl.data, pl.stride, &rows, &cols).into_iter());
            let rows8 = bounds(rs, &|s| (s * 4) >> sy, pl8.data.len() / pl8.stride.max(1));
            let cols8 = bounds(cs, &|s| (s * 4) >> sx, pl8.stride);
            it_planes8.push(split_grid(&mut pl8.data, pl8.stride, &rows8, &cols8).into_iter());
            let ls = self.lf_stride[p];
            let rows = bounds(rs, &|s| s >> sy, lf.len() / ls.max(1));
            let cols = bounds(cs, &|s| s >> sx, ls);
            it_lf.push(split_grid(lf, ls, &rows, &cols).into_iter());
        }
        let ms = self.mi_stride;
        let mut mi = split_grid(&mut self.mi, ms, &mi_rows, &mi_cols).into_iter();
        let mut mi_at4 = split_grid(&mut self.mi_at4, ms, &mi_rows, &mi_cols).into_iter();
        let mut mi_tx = split_grid(&mut self.mi_tx, ms, &mi_rows, &mi_cols).into_iter();
        let mut pal = split_grid(&mut self.pal_colors, ms, &mi_rows, &mi_cols).into_iter();
        let mut dlf = split_grid(&mut self.delta_lf, ms, &mi_rows, &mi_cols).into_iter();
        let cdef_rows = bounds(rs, &|s| s >> 4, h.mi_rows.div_ceil(16));
        let mut cdef = split_grid(&mut self.cdef_idx, self.cdef_stride, &cdef_rows, &bounds(cs, &|s| s >> 4, self.cdef_stride)).into_iter();
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let lf_tx = std::array::from_fn(|p| it_lf[p].next().unwrap_or_default());
            out.push(TileOut {
                planes: std::array::from_fn(|p| it_planes[p].next().unwrap_or_default()),
                planes8: std::array::from_fn(|p| it_planes8[p].next().unwrap_or_default()),
                mi: mi.next().unwrap_or_default(),
                mi_at4: mi_at4.next().unwrap_or_default(),
                mi_tx: mi_tx.next().unwrap_or_default(),
                pal_colors: pal.next().unwrap_or_default(),
                delta_lf: dlf.next().unwrap_or_default(),
                cdef_idx: cdef.next().unwrap_or_default(),
                lf_tx,
            });
        }
        out
    }

    /// Copies a tile worker's outputs into its tile's part of the frame: its planes, mode info,
    /// palette colours, delta LF values, CDEF indices, and loop filter transform sizes
    /// (the restoration units are `merge_lr`'s, and `decode_tile` saves the motion vectors).
    pub(crate) fn write_out(&self, o: &mut TileOut) {
        if self.use_u8 {
            for p in 0..self.num_planes {
                paste(&mut o.planes8[p], &self.planes8[p].data, self.planes8[p].stride);
            }
        } else {
            for p in 0..self.num_planes {
                paste(&mut o.planes[p], &self.planes[p].data, self.planes[p].stride);
            }
        }
        if self.pass == Pass::Parse {
            // a block's mode info is at its top-left 4x4 only, and its palette is for parsing only
            for b in &self.recs.blocks {
                o.mi[b.row - self.org[0]][b.col - self.org[1]] = self.mi[self.mi_idx(b.row, b.col)];
            }
        } else {
            paste(&mut o.mi, &self.mi, self.mi_stride);
            paste(&mut o.pal_colors, &self.pal_colors, self.mi_stride);
        }
        paste(&mut o.mi_at4, &self.mi_at4, self.mi_stride);
        paste(&mut o.mi_tx, &self.mi_tx, self.mi_stride);
        paste(&mut o.delta_lf, &self.delta_lf, self.mi_stride);
        paste(&mut o.cdef_idx, &self.cdef_idx, self.cdef_stride);
        for p in 0..3 {
            paste(&mut o.lf_tx[p], &self.lf_tx[p], self.lf_stride[p]);
        }
    }

    /// Copies into the frame the restoration units that the superblocks of tile `tile` (its 4x4
    /// rows and columns, as `FrameDec::tile`) read into `lr`.
    pub(crate) fn merge_lr(&mut self, lr: &[lr::Units; 3], tile: [usize; 4]) {
        let [rs, re, cs, ce] = tile;
        for plane in 0..self.num_planes {
            if self.h.lr_type[plane] == lr::RESTORE_NONE || self.h.allow_intrabc {
                continue;
            }
            let ncols = self.lr[plane].cols;
            for r in (rs..re).step_by(self.sb4) {
                for c in (cs..ce).step_by(self.sb4) {
                    let (rows, cols) = self.lr_unit_ranges(plane, r, c, self.sb4);
                    for ur in rows {
                        let i = ur * ncols;
                        self.lr[plane].u[i + cols.start..i + cols.end].copy_from_slice(&lr[plane].u[i + cols.start..i + cols.end]);
                    }
                }
            }
        }
    }

    /// A `FrameDec` whose outputs cover the 4x4 rows `win[0]..win[1]` and columns `win[2]..win[3]`
    /// (the whole frame, or a tile); its planes and loop filter sizes reach the superblocks' ends.
    fn with_window(seq: SequenceHeader, h: FrameHeader, win: [usize; 4]) -> FrameDec {
        Self::with_window_mode(seq, h, win, false, false)
    }

    /// As `with_window`; with `use_u8` and `parse_only` it has no planes, for a worker that writes no
    /// pixels.
    fn with_window_mode(seq: SequenceHeader, h: FrameHeader, win: [usize; 4], use_u8: bool, parse_only: bool) -> FrameDec {
        let sb = if seq.use_128x128_superblock { 128 } else { 64 };
        let ss = [seq.subsampling_x as usize, seq.subsampling_y as usize];
        let [r0, r1, c0, c1] = win;
        let (aw, ah) = ((c1 * 4).div_ceil(sb) * sb - c0 * 4, (r1 * 4).div_ceil(sb) * sb - r0 * 4);
        let num_planes = seq.num_planes();
        let (planes, planes8) = if use_u8 && parse_only {
            ([Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)], [Plane8::new(0, 0), Plane8::new(0, 0), Plane8::new(0, 0)])
        } else if use_u8 {
            (
                [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)],
                [
                    Plane8::new(aw, ah),
                    if num_planes > 1 { Plane8::new(aw >> ss[0], ah >> ss[1]) } else { Plane8::new(0, 0) },
                    if num_planes > 1 { Plane8::new(aw >> ss[0], ah >> ss[1]) } else { Plane8::new(0, 0) },
                ],
            )
        } else {
            (
                [Plane::new(aw, ah), Plane::new(aw >> ss[0], ah >> ss[1]), Plane::new(aw >> ss[0], ah >> ss[1])],
                [Plane8::new(0, 0), Plane8::new(0, 0), Plane8::new(0, 0)],
            )
        };
        let mi_n = (c1 - c0) * (r1 - r0);
        let cdef_stride = c1.div_ceil(16) - c0 / 16;
        let lf_stride = [aw / 4, (aw >> ss[0]) / 4, (aw >> ss[0]) / 4];
        let lf_tx = [vec![0; lf_stride[0] * ah / 4], vec![0; lf_stride[1] * (ah >> ss[1]) / 4], vec![0; lf_stride[2] * (ah >> ss[1]) / 4]];
        let mvs_stride = c1.div_ceil(2) - c0 / 2;
        // the contexts are indexed by frame position
        let (fw, fh) = ((h.mi_cols * 4).div_ceil(sb) * sb, (h.mi_rows * 4).div_ceil(sb) * sb);
        let actx = || vec![0u8; fw / 4 + 32];
        let lctx = || vec![0u8; fh / 4 + 32];
        FrameDec {
            lr: lr_units(&seq, &h),
            ref_wiener: [[lr::WIENER_TAPS_MID; 2]; 3],
            ref_sgr: [lr::SGRPROJ_XQD_MID; 3],
            pal_colors: if h.allow_screen_content_tools { vec![[0; 16]; mi_n] } else { Vec::new() },
            cdef_idx: vec![-1; cdef_stride * (r1.div_ceil(16) - r0 / 16)],
            cdef_stride,
            delta_lf: if h.delta_lf_present { vec![[0; 4]; mi_n] } else { Vec::new() },
            mi: vec![Mi::default(); mi_n],
            mi_at4: vec![0; mi_n],
            mi_tx: vec![0; mi_n],
            mi_stride: c1 - c0,
            mi_gen: 1,
            org: [r0, c0],
            lf_tx,
            lf_stride,
            use_u8,
            planes,
            planes8,
            ss,
            bd: seq.bit_depth,
            num_planes,
            sb4: sb / 4,
            above_lvl: [actx(), actx(), actx()],
            above_dc: [actx(), actx(), actx()],
            left_lvl: [lctx(), lctx(), lctx()],
            left_dc: [lctx(), lctx(), lctx()],
            tile: [0; 4],
            current_q: h.base_q_idx,
            dlf: [0; 4],
            read_deltas: false,
            decoded: [[0u64; DEC_STRIDE]; 3],
            b: Block::default(),
            color_map: [vec![0; 64 * 64], vec![0; 64 * 64]],
            levels: [0u8; LVL_STRIDE * LVL_STRIDE],
            dq: vec![0; 1024],
            res: vec![0; 4096],
            #[cfg(target_arch = "x86_64")]
            has_avx2: std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(not(target_arch = "x86_64"))]
            has_avx2: false,
            above_seg_pred: vec![0; fw / 4 + 32],
            left_seg_pred: vec![0; fh / 4 + 32],
            refs: Default::default(),
            prev_seg: None,
            motion: Arc::default(),
            mv_out: None,
            saved_mvs: if h.refresh_frame_flags != 0 {
                vec![NO_MV; sb / 8 * mvs_stride]
            } else {
                Vec::new()
            },
            mvs_stride,
            tx_types: [0u8; 32 * 32],
            gm_shear: std::array::from_fn(|i| super::inter::setup_shear(&h.gm_params[i])),
            pred: if use_u8 { [Vec::new(), Vec::new()] } else { [vec![0; 128 * 128], vec![0; 128 * 128]] },
            pred16: if use_u8 { [vec![0; 128 * 128], vec![0; 128 * 128]] } else { [Vec::new(), Vec::new()] },
            tmp: vec![0; 128 * (128 * 2 + 16 + 8)],
            mask: vec![0; 128 * 128],
            ref_done_y: [0; 8],
            pass: Pass::Fused,
            recs: BlockRecs::default(),
            tile_recs: Vec::new(),
            rec_tx: 0,
            rec_coef: 0,
            rec_row: 0,
            row_base: [0; 3],
            seq,
            h,
        }
    }

    /// The index of the 4x4 at frame row `r` and column `c` in the window's mode info grids (`mi`,
    /// `pal_colors`, `delta_lf`, `tx_types`); it must lie in the window.
    #[inline]
    pub(crate) fn mi_idx(&self, r: usize, c: usize) -> usize {
        debug_assert!(r >= self.org[0] && c >= self.org[1] && c - self.org[1] < self.mi_stride, "4x4 ({r}, {c}) outside the window at {:?}", self.org);
        (r - self.org[0]) * self.mi_stride + c - self.org[1]
    }

    /// The mode info of the block that covers the 4x4 at frame row `r` and column `c`, which must
    /// be coded (see `mi_coded`), with the transform size at that 4x4.
    #[inline]
    pub(crate) fn mi_at(&self, r: usize, c: usize) -> Mi {
        let i = self.mi_idx(r, c);
        let at = self.mi_at4[i] as usize;
        let mut m = self.mi[i - ((at >> 5) & 31) * self.mi_stride - (at & 31)];
        if m.tx_comp & MI_VAR_TX != 0 {
            m.set_tx(self.mi_tx[i]);
        }
        m
    }

    /// Whether the current frame has coded the 4x4 at frame row `r` and column `c`.
    #[inline]
    pub(crate) fn mi_coded(&self, r: usize, c: usize) -> bool {
        self.mi_at4[self.mi_idx(r, c)] >> MI_GEN_SHIFT == self.mi_gen as u16
    }

    /// Sets the transform size at the 4x4 at frame row `r` and column `c`, in a block whose transform
    /// sizes vary.
    #[inline]
    pub(crate) fn set_mi_tx(&mut self, r: usize, c: usize, tx: u8) {
        let i = self.mi_idx(r, c);
        self.mi_tx[i] = tx;
    }

    /// The transform size `set_mi_tx` gave the 4x4, for reading back inside the block being parsed.
    #[inline]
    pub(crate) fn mi_tx_at(&self, r: usize, c: usize) -> usize {
        self.mi_tx[self.mi_idx(r, c)] as usize
    }

    /// The frame position of the first sample of the window's `plane`: tile decoding writes the
    /// sample at frame (x, y) at (x - x0, y - y0) of the plane.
    #[inline]
    pub(crate) fn pix_org(&self, plane: usize) -> (usize, usize) {
        let (sx, sy) = self.sub(plane);
        ((self.org[1] * 4) >> sx, ((self.org[0] * 4) >> sy) + self.row_base[plane])
    }

    #[inline]
    pub(crate) fn inside(&self, r: isize, c: isize) -> bool {
        let [rs, re, cs, ce] = self.tile;
        c >= cs as isize && c < ce as isize && r >= rs as isize && r < re as isize
    }

    pub(crate) fn sub(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            (self.ss[0], self.ss[1])
        }
    }

    /// decode_tile: the tile at (`tile_row`, `tile_col`) from `data`, starting from `cdf`. Returns
    /// the CDFs as the tile leaves them.
    pub fn decode_tile(&mut self, data: &[u8], tile_row: usize, tile_col: usize, cdf: Box<Cdfs>) -> Result<Box<Cdfs>> {
        self.tile = [self.h.mi_row_starts[tile_row], self.h.mi_row_starts[tile_row + 1], self.h.mi_col_starts[tile_col], self.h.mi_col_starts[tile_col + 1]];
        let mut t = Tile { sd: SymbolDecoder::new(data), cdf };
        t.sd.adapt = !self.h.disable_cdf_update;
        self.current_q = self.h.base_q_idx;
        self.dlf = [0; 4];
        for p in 0..3 {
            self.above_lvl[p].fill(0);
            self.above_dc[p].fill(0);
        }
        self.ref_wiener = [[lr::WIENER_TAPS_MID; 2]; 3];
        self.ref_sgr = [lr::SGRPROJ_XQD_MID; 3];
        self.above_seg_pred.fill(0);
        let sb4 = self.sb4;
        let sb_size = if sb4 == 32 { BLOCK_128X128 } else { BLOCK_64X64 };
        let [rs, re, cs, ce] = self.tile;
        if self.pass == Pass::Parse {
            let r = &mut self.recs;
            let block = r.blocks.len();
            r.tiles.push(TileRecs { tile: self.tile, block, end: block, tx: r.tx.len(), coef: r.coef.len(), cmap: r.cmap.len() });
        }
        for r in (rs..re).step_by(sb4) {
            for p in 0..3 {
                self.left_lvl[p].fill(0);
                self.left_dc[p].fill(0);
            }
            self.left_seg_pred.fill(0);
            for c in (cs..ce).step_by(sb4) {
                self.read_deltas = self.h.delta_q_present;
                self.clear_cdef(r, c);
                self.clear_block_decoded(r, c);
                self.read_lr(&mut t, r, c, sb4);
                self.decode_partition(&mut t, r, c, sb_size)?;
            }
            if let (Some(out), false) = (&self.mv_out, self.saved_mvs.is_empty()) {
                let src = &self.saved_mvs[(cs - self.org[1]) / 2..];
                for i in 0..sb4 / 16 {
                    out.save(r / 16 + i, (cs, ce), &src[i * 8 * self.mvs_stride..], self.mvs_stride);
                }
            }
        }
        if let (Pass::Parse, Some(last)) = (self.pass, self.recs.tiles.last_mut()) {
            last.end = self.recs.blocks.len();
        }
        Ok(t.cdf)
    }

    /// read_lr (spec 5.11.57): the restoration units whose top-left sample lies in this superblock.
    fn read_lr(&mut self, t: &mut Tile, r: usize, c: usize, sb4: usize) {
        if self.h.allow_intrabc {
            return;
        }
        for plane in 0..self.num_planes {
            if self.h.lr_type[plane] == lr::RESTORE_NONE {
                continue;
            }
            let (rows, cols) = self.lr_unit_ranges(plane, r, c, sb4);
            let ncols = self.lr[plane].cols;
            for ur in rows {
                for uc in cols.clone() {
                    self.read_lr_unit(t, plane, ur * ncols + uc);
                }
            }
        }
    }

    /// The restoration units of `plane` whose top-left sample lies in the superblock at (`r`, `c`):
    /// the unit rows and the unit columns (read_lr's ranges).
    pub(crate) fn lr_unit_ranges(&self, plane: usize, r: usize, c: usize, sb4: usize) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let (sx, sy) = self.sub(plane);
        let unit = self.h.lr_size[plane] as usize;
        let (rows, cols) = (self.lr[plane].rows, self.lr[plane].cols);
        let row0 = (r * (4 >> sy)).div_ceil(unit);
        let row1 = rows.min(((r + sb4) * (4 >> sy)).div_ceil(unit));
        // Columns of the upscaled frame: with superres a superblock spans SuperresDenom / 8 times
        // as many units' worth of upscaled samples.
        let (num, den) = if self.h.superres_denom != 8 { ((4 >> sx) * self.h.superres_denom as usize, unit * 8) } else { (4 >> sx, unit) };
        let col0 = (c * num).div_ceil(den);
        let col1 = cols.min(((c + sb4) * num).div_ceil(den));
        (row0..row1, col0..col1)
    }

    /// read_lr_unit (spec 5.11.58).
    fn read_lr_unit(&mut self, t: &mut Tile, plane: usize, idx: usize) {
        let typ = match self.h.lr_type[plane] {
            lr::RESTORE_WIENER => if t.sd.symbol(&mut t.cdf.wiener) == 1 { lr::RESTORE_WIENER } else { lr::RESTORE_NONE },
            lr::RESTORE_SGRPROJ => if t.sd.symbol(&mut t.cdf.sgrproj) == 1 { lr::RESTORE_SGRPROJ } else { lr::RESTORE_NONE },
            _ => t.sd.symbol(&mut t.cdf.switchable_restore) as u8,
        };
        let mut u = lr::Unit { typ, ..Default::default() };
        if typ == lr::RESTORE_WIENER {
            for pass in 0..2 {
                let first = if plane > 0 { 1 } else { 0 };
                for j in first..3 {
                    let v = decode_signed_subexp(t, lr::WIENER_TAPS_MIN[j], lr::WIENER_TAPS_MAX[j] + 1, lr::WIENER_TAPS_K[j], self.ref_wiener[plane][pass][j]);
                    u.wiener[pass][j] = v;
                    self.ref_wiener[plane][pass][j] = v;
                }
            }
        } else if typ == lr::RESTORE_SGRPROJ {
            let set = t.sd.literal(lr::SGRPROJ_PARAMS_BITS) as usize;
            u.set = set;
            for i in 0..2 {
                let radius = lr::SGR_PARAMS[set][i * 2];
                let (min, max) = (lr::SGRPROJ_XQD_MIN[i], lr::SGRPROJ_XQD_MAX[i]);
                let v = if radius != 0 {
                    decode_signed_subexp(t, min, max + 1, lr::SGRPROJ_PRJ_SUBEXP_K, self.ref_sgr[plane][i])
                } else if i == 1 {
                    ((1 << 7) - self.ref_sgr[plane][0]).clamp(min, max)
                } else {
                    0
                };
                u.xqd[i] = v;
                self.ref_sgr[plane][i] = v;
            }
        }
        self.lr[plane].u[idx] = u;
    }

    /// The index of the 64x64 block at frame row `y` and column `x` (in 64x64 units) in the
    /// window's `cdef_idx`.
    #[inline]
    fn cdef_at(&self, y: usize, x: usize) -> usize {
        (y - (self.org[0] >> 4)) * self.cdef_stride + x - (self.org[1] >> 4)
    }

    fn clear_cdef(&mut self, r: usize, c: usize) {
        let n = if self.sb4 == 32 { 2 } else { 1 };
        for y in (r >> 4)..((r >> 4) + n).min(self.h.mi_rows.div_ceil(16)) {
            for x in (c >> 4)..((c >> 4) + n).min(self.h.mi_cols.div_ceil(16)) {
                let i = self.cdef_at(y, x);
                self.cdef_idx[i] = -1;
            }
        }
    }

    fn clear_block_decoded(&mut self, r: usize, c: usize) {
        let sb4 = self.sb4;
        for plane in 0..self.num_planes {
            let (ssx, ssy) = self.sub(plane);
            let sb_w4 = (self.tile[3] - c) >> ssx;
            let sb_h4 = (self.tile[1] - r) >> ssy;
            let d = &mut self.decoded[plane];
            let rows = (sb4 >> ssy) + 1;
            let top_n = (sb_w4 + 1).min((sb4 >> ssx) + 2);
            d[0] = (1u64 << top_n) - 1;
            let left_end = sb_h4.min(sb4 >> ssy);
            if left_end > 0 {
                d[1..=left_end].fill(1);
            }
            if left_end < rows {
                d[left_end + 1..=rows].fill(0);
            }
            d[rows] = 0;
        }
    }

    #[inline(always)]
    fn is_decoded(&self, plane: usize, y: isize, x: isize) -> bool {
        (self.decoded[plane][(y + 1) as usize] >> ((x + 1) as usize)) & 1 != 0
    }

    fn decode_partition(&mut self, t: &mut Tile, r: usize, c: usize, bs: usize) -> Result<()> {
        let (mi_rows, mi_cols) = (self.h.mi_rows, self.h.mi_cols);
        if r >= mi_rows || c >= mi_cols {
            return Ok(());
        }
        let avail_u = self.inside(r as isize - 1, c as isize);
        let avail_l = self.inside(r as isize, c as isize - 1);
        let half = NUM_4X4_W[bs] as usize >> 1;
        let quarter = half >> 1;
        let has_rows = r + half < mi_rows;
        let has_cols = c + half < mi_cols;
        let p = if bs < BLOCK_8X8 {
            0
        } else {
            let bsl = MI_W_LOG2[bs] as usize;
            let above = avail_u && (MI_W_LOG2[self.mi_at(r - 1, c).size() as usize] as usize) < bsl;
            let left = avail_l && (MI_H_LOG2[self.mi_at(r, c - 1).size() as usize] as usize) < bsl;
            let ctx = left as usize * 2 + above as usize;
            let cdf: &mut [u16] = match bsl {
                1 => &mut t.cdf.partition_w8[ctx],
                5 => &mut t.cdf.partition_w128[ctx],
                _ => &mut t.cdf.partition[(bsl - 2) * 4 + ctx],
            };
            if has_rows && has_cols {
                t.sd.symbol(cdf)
            } else if has_cols || has_rows {
                // split_or_horz / split_or_vert: the probability of the partitions that would split
                let prob = |e: usize| -> u32 {
                    let at = |i: usize| if i + 1 >= cdf.len() { 0 } else { cdf[i] as u32 };
                    (if e > 0 { at(e - 1) } else { 32768 }) - at(e)
                };
                let set: &[usize] = if has_cols { &[2, 3, 4, 6, 7, 9] } else { &[1, 3, 4, 5, 6, 8] };
                let n = if bs == BLOCK_128X128 { 5 } else { 6 };
                let psum: u32 = set[..n].iter().map(|&e| prob(e)).sum();
                let split = t.sd.bool_with_prob(psum as u16);
                if split {
                    3
                } else if has_cols {
                    1
                } else {
                    2
                }
            } else {
                3
            }
        };
        let sub = partition_subsize(p, bs);
        let split = partition_subsize(3, bs);
        match p {
            0 => self.decode_block(t, r, c, sub)?,
            1 => {
                self.decode_block(t, r, c, sub)?;
                if has_rows {
                    self.decode_block(t, r + half, c, sub)?;
                }
            }
            2 => {
                self.decode_block(t, r, c, sub)?;
                if has_cols {
                    self.decode_block(t, r, c + half, sub)?;
                }
            }
            3 => {
                self.decode_partition(t, r, c, sub)?;
                self.decode_partition(t, r, c + half, sub)?;
                self.decode_partition(t, r + half, c, sub)?;
                self.decode_partition(t, r + half, c + half, sub)?;
            }
            4 => {
                self.decode_block(t, r, c, split)?;
                self.decode_block(t, r, c + half, split)?;
                self.decode_block(t, r + half, c, sub)?;
            }
            5 => {
                self.decode_block(t, r, c, sub)?;
                self.decode_block(t, r + half, c, split)?;
                self.decode_block(t, r + half, c + half, split)?;
            }
            6 => {
                self.decode_block(t, r, c, split)?;
                self.decode_block(t, r + half, c, split)?;
                self.decode_block(t, r, c + half, sub)?;
            }
            7 => {
                self.decode_block(t, r, c, sub)?;
                self.decode_block(t, r, c + half, split)?;
                self.decode_block(t, r + half, c + half, split)?;
            }
            8 => {
                for i in 0..4 {
                    if r + quarter * i < mi_rows {
                        self.decode_block(t, r + quarter * i, c, sub)?;
                    }
                }
            }
            _ => {
                for i in 0..4 {
                    if c + quarter * i < mi_cols {
                        self.decode_block(t, r, c + quarter * i, sub)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_block(&mut self, t: &mut Tile, r: usize, c: usize, bs: usize) -> Result<()> {
        let bw4 = NUM_4X4_W[bs] as usize;
        let bh4 = NUM_4X4_H[bs] as usize;
        let [ssx, ssy] = self.ss;
        let has_chroma = self.num_planes > 1 && !(ssy == 1 && bh4 == 1 && r & 1 == 0) && !(ssx == 1 && bw4 == 1 && c & 1 == 0);
        let (ri, ci) = (r as isize, c as isize);
        let avail_u = self.inside(ri - 1, ci);
        let avail_l = self.inside(ri, ci - 1);
        let (mut avail_u_c, mut avail_l_c) = (avail_u, avail_l);
        if has_chroma {
            if ssy == 1 && bh4 == 1 {
                avail_u_c = self.inside(ri - 2, ci);
            }
            if ssx == 1 && bw4 == 1 {
                avail_l_c = self.inside(ri, ci - 2);
            }
        } else {
            avail_u_c = false;
            avail_l_c = false;
        }
        self.b = Block { row: r, col: c, size: bs, bw4, bh4, has_chroma, avail_u, avail_l, avail_u_c, avail_l_c, ref_frame: [0, -1], compound_idx: 1, ..Default::default() };
        if self.h.frame_is_intra() {
            self.intra_frame_mode_info(t)?;
        } else {
            self.inter_frame_mode_info(t)?;
        }
        self.b.qidx = seg_qidx(&self.h, self.b.seg, false, self.current_q);
        self.palette_tokens(t);
        self.read_block_tx_size(t);
        if self.b.skip {
            self.reset_block_context();
        }
        self.store_mi();
        if !self.h.frame_is_intra() && !self.saved_mvs.is_empty() {
            self.save_mvs();
        }
        if self.pass == Pass::Parse {
            self.record_block();
        } else if self.b.is_inter {
            self.predict_inter_block();
        }
        self.residual(Some(t))
    }

    /// The width and height of the block's colour map for luma (`pt` 0) or chroma (1).
    fn color_map_size(&self, pt: usize) -> (usize, usize) {
        let (w, h) = (4usize << MI_W_LOG2[self.b.size], 4usize << MI_H_LOG2[self.b.size]);
        if pt == 0 {
            return (w, h);
        }
        let grow = |n: usize| if n < 4 { n + 2 } else { n };
        (grow(w >> self.ss[0]), grow(h >> self.ss[1]))
    }

    /// Records the block just parsed for `reconstruct`: its mode info and, with a palette, its
    /// color maps (`palette_tokens` rewrites them for every block).
    fn record_block(&mut self) {
        self.recs.blocks.push(self.b.clone());
        for pt in 0..2 {
            if self.b.pal_size[pt] > 0 {
                let (w, h) = self.color_map_size(pt);
                for row in self.color_map[pt].as_chunks::<64>().0.iter().take(h) {
                    self.recs.cmap.extend_from_slice(&row[..w]);
                }
            }
        }
    }

    /// Starts the second pass of a `Pass::Parse` decode: `reconstruct_sb_row` then predicts and
    /// reconstructs the blocks the parse pass recorded, exactly as a fused decode would have.
    pub(crate) fn begin_reconstruct(&mut self) {
        self.pass = Pass::Recon;
        self.rec_row = 0;
    }

    /// Reconstructs the next superblock row, across the tiles it runs through. Returns the luma rows reconstructed so far (the
    /// row's bottom), or `None` when every block is done. Inter prediction waits on the
    /// references' rows as usual. Reconstruction writes only from the row above the superblock
    /// row down and reads nothing above it.
    pub(crate) fn reconstruct_sb_row(&mut self) -> Result<Option<usize>> {
        let sb_row = self.rec_row;
        if sb_row >= self.h.mi_rows {
            return Ok(None);
        }
        self.reconstruct_recs_row(sb_row)?;
        for set in 0..self.tile_recs.len() {
            std::mem::swap(&mut self.recs, &mut self.tile_recs[set]);
            let done = self.reconstruct_recs_row(sb_row);
            std::mem::swap(&mut self.recs, &mut self.tile_recs[set]);
            done?;
        }
        self.rec_row += self.sb4;
        Ok(Some(((sb_row + self.sb4) * 4).min(self.h.mi_rows * 4)))
    }

    /// Reconstructs the part of superblock row `sb_row` that is in `recs`.
    fn reconstruct_recs_row(&mut self, sb_row: usize) -> Result<()> {
        let mask = !(self.sb4 - 1);
        for ti in 0..self.recs.tiles.len() {
            let mut at = self.recs.tiles[ti];
            if sb_row < at.tile[0] || sb_row >= at.tile[1] {
                continue;
            }
            self.tile = at.tile;
            (self.rec_tx, self.rec_coef) = (at.tx, at.coef);
            let mut sb = usize::MAX;
            while at.block < at.end && self.recs.blocks[at.block].row & mask == sb_row {
                self.b = self.recs.blocks[at.block].clone();
                at.block += 1;
                let sb_col = self.b.col & mask;
                if sb_col != sb {
                    self.clear_block_decoded(sb_row, sb_col);
                    sb = sb_col;
                }
                for pt in 0..2 {
                    if self.b.pal_size[pt] > 0 {
                        let (w, h) = self.color_map_size(pt);
                        let rec = &self.recs.cmap[at.cmap..at.cmap + w * h];
                        for (row, rec) in self.color_map[pt].as_chunks_mut::<64>().0.iter_mut().zip(rec.chunks_exact(w)) {
                            row[..w].copy_from_slice(rec);
                        }
                        at.cmap += w * h;
                    }
                }
                if self.b.is_inter {
                    self.predict_inter_block();
                }
                self.residual(None)?;
            }
            (at.tx, at.coef) = (self.rec_tx, self.rec_coef);
            self.recs.tiles[ti] = at;
        }
        Ok(())
    }

    /// Ends the second pass.
    pub(crate) fn end_reconstruct(&mut self) {
        self.pass = Pass::Fused;
        self.row_base = [0; 3];
    }

    pub(crate) fn seg_feature(&self, seg: usize, f: usize) -> bool {
        self.h.seg_enabled && self.h.feature_enabled[seg][f]
    }

    fn read_skip(&mut self, t: &mut Tile) {
        let (r, c) = (self.b.row, self.b.col);
        self.b.skip = if self.h.seg_id_pre_skip && self.seg_feature(self.b.seg, SEG_LVL_SKIP) {
            true
        } else {
            let ctx = (self.b.avail_u && self.mi_at(r - 1, c).skip()) as usize + (self.b.avail_l && self.mi_at(r, c - 1).skip()) as usize;
            t.sd.symbol2(&mut t.cdf.skip[ctx]) == 1
        };
    }

    fn intra_frame_mode_info(&mut self, t: &mut Tile) -> Result<()> {
        if self.h.seg_id_pre_skip {
            self.intra_segment_id(t);
        }
        self.read_skip(t);
        if !self.h.seg_id_pre_skip {
            self.intra_segment_id(t);
        }
        self.b.lossless = self.h.lossless[self.b.seg];
        self.read_cdef(t);
        self.read_delta_q(t);
        self.read_delta_lf(t);
        self.read_deltas = false;
        if self.h.allow_intrabc && t.sd.symbol(&mut t.cdf.intrabc) == 1 {
            self.intrabc_mode_info(t);
        } else {
            self.intra_block_mode_info(t, true);
        }
        Ok(())
    }

    /// The mode info of an intra block copy block (use_intrabc): an integer displacement into the
    /// current frame, predicted from the stack of the frame's other intra block copy vectors.
    fn intrabc_mode_info(&mut self, t: &mut Tile) {
        let r = self.b.row;
        self.b.is_inter = true;
        self.b.y_mode = DC_PRED;
        self.b.uv_mode = DC_PRED;
        self.b.interp = [BILINEAR, BILINEAR];
        self.b.compound_type = COMPOUND_AVERAGE;
        let st = self.find_mv_stack();
        // assign_mv: the first non-zero of the two nearest vectors, else a default that points
        // a superblock up (or, on the tile's top row, a superblock and the delay to the left)
        let mut pred = st.mv[0][0];
        if pred == [0, 0] {
            pred = st.mv[1][0];
        }
        if pred == [0, 0] {
            let sb4 = self.sb4 as i32;
            pred = if r as i32 - sb4 < self.tile[0] as i32 { [0, -(sb4 * 4 + INTRABC_DELAY_PIXELS) * 8] } else { [-(sb4 * 4 * 8), 0] };
        }
        self.b.mv[0] = self.read_mv(t, pred, MV_INTRABC_CONTEXT);
    }

    fn inter_frame_mode_info(&mut self, t: &mut Tile) -> Result<()> {
        self.inter_segment_id(t, true);
        self.read_skip_mode(t);
        if self.b.skip_mode {
            self.b.skip = true;
        } else {
            self.read_skip(t);
        }
        if !self.h.seg_id_pre_skip {
            self.inter_segment_id(t, false);
        }
        self.b.lossless = self.h.lossless[self.b.seg];
        self.read_cdef(t);
        self.read_delta_q(t);
        self.read_delta_lf(t);
        self.read_deltas = false;
        self.read_is_inter(t);
        if self.b.is_inter {
            self.inter_block_mode_info(t);
        } else {
            self.intra_block_mode_info(t, false);
        }
        Ok(())
    }

    /// The intra mode info of a block of an intra frame (`kf`) or an inter frame.
    fn intra_block_mode_info(&mut self, t: &mut Tile, kf: bool) {
        let (r, c) = (self.b.row, self.b.col);
        let y = if kf {
            let above = if self.b.avail_u { self.mi_at(r - 1, c).y_mode() } else { DC_PRED };
            let left = if self.b.avail_l { self.mi_at(r, c - 1).y_mode() } else { DC_PRED };
            t.sd.symbol(&mut t.cdf.kf_y_mode[INTRA_MODE_CONTEXT[above as usize]][INTRA_MODE_CONTEXT[left as usize]]) as u8
        } else {
            t.sd.symbol(&mut t.cdf.y_mode[SIZE_GROUP[self.b.size] as usize]) as u8
        };
        self.b.y_mode = y;
        let bs = self.b.size;
        if bs >= BLOCK_8X8 && (1..=8).contains(&y) {
            self.b.angle_y = t.sd.symbol(&mut t.cdf.angle_delta[y as usize - 1]) as i32 - 3;
        }
        let (bw, bh) = (4usize << MI_W_LOG2[bs], 4usize << MI_H_LOG2[bs]);
        if self.b.has_chroma {
            let cfl_allowed = if self.b.lossless { plane_block(bs, self.ss[0], self.ss[1]) == BLOCK_4X4 } else { bw.max(bh) <= 32 };
            let uv = if cfl_allowed { t.sd.symbol(&mut t.cdf.uv_mode_cfl[y as usize]) } else { t.sd.symbol(&mut t.cdf.uv_mode[y as usize]) } as u8;
            self.b.uv_mode = uv;
            if uv == UV_CFL_PRED {
                let signs = t.sd.symbol(&mut t.cdf.cfl_sign) + 1;
                let (su, sv) = (signs / 3, signs % 3);
                for (i, (s, o)) in [(su, sv), (sv, su)].into_iter().enumerate() {
                    if s != 0 {
                        let a = t.sd.symbol(&mut t.cdf.cfl_alpha[(s - 1) * 3 + o]) as i32 + 1;
                        self.b.cfl[i] = if s == 1 { -a } else { a };
                    }
                }
            }
            if bs >= BLOCK_8X8 && (1..=8).contains(&uv) {
                self.b.angle_uv = t.sd.symbol(&mut t.cdf.angle_delta[uv as usize - 1]) as i32 - 3;
            }
        }
        if bs >= BLOCK_8X8 && bw <= 64 && bh <= 64 && self.h.allow_screen_content_tools {
            self.palette_mode_info(t);
        }
        if self.seq.enable_filter_intra && y == DC_PRED && self.b.pal_size[0] == 0 && bw.max(bh) <= 32 && t.sd.symbol(&mut t.cdf.filter_intra[bs]) == 1 {
            self.b.filter = Some(t.sd.symbol(&mut t.cdf.filter_intra_mode) as u8);
        }
    }

    /// inter_segment_id.
    fn inter_segment_id(&mut self, t: &mut Tile, pre_skip: bool) {
        if !self.h.seg_enabled {
            self.b.seg = 0;
            return;
        }
        let (r, c, bw4, bh4) = (self.b.row, self.b.col, self.b.bw4, self.b.bh4);
        // get_segment_id: the smallest previous segment id over the block
        let pred = match &self.prev_seg {
            Some(p) => {
                let mut s = 7;
                for y in r..(r + bh4).min(self.h.mi_rows) {
                    for x in c..(c + bw4).min(self.h.mi_cols) {
                        s = s.min(p.seg_ids()[y * self.h.mi_cols + x]);
                    }
                }
                s as usize
            }
            None => 0,
        };
        if !self.h.seg_update_map {
            self.b.seg = pred;
            return;
        }
        if pre_skip && !self.h.seg_id_pre_skip {
            self.b.seg = 0;
            return;
        }
        if !pre_skip && self.b.skip {
            self.above_seg_pred[c..c + bw4].fill(0);
            self.left_seg_pred[r..r + bh4].fill(0);
            self.intra_segment_id(t);
            return;
        }
        if self.h.seg_temporal_update {
            let ctx = self.left_seg_pred[r] as usize + self.above_seg_pred[c] as usize;
            let p = t.sd.symbol(&mut t.cdf.segment_pred[ctx]) as u8;
            if p == 1 {
                self.b.seg = pred;
            } else {
                self.intra_segment_id(t);
            }
            self.above_seg_pred[c..c + bw4].fill(p);
            self.left_seg_pred[r..r + bh4].fill(p);
        } else {
            self.intra_segment_id(t);
        }
    }

    /// read_segment_id (the spatial prediction of the segment id).
    fn intra_segment_id(&mut self, t: &mut Tile) {
        if !self.h.seg_enabled {
            self.b.seg = 0;
            return;
        }
        let (r, c) = (self.b.row, self.b.col);
        let (au, al) = (self.b.avail_u, self.b.avail_l);
        let u = if au { self.mi_at(r - 1, c).seg() as i32 } else { -1 };
        let l = if al { self.mi_at(r, c - 1).seg() as i32 } else { -1 };
        let ul = if au && al { self.mi_at(r - 1, c - 1).seg() as i32 } else { -1 };
        let pred = if u == -1 {
            l.max(0)
        } else if l == -1 || ul == u {
            u
        } else {
            l
        };
        if self.b.skip {
            self.b.seg = pred as usize;
            return;
        }
        let ctx = if ul < 0 {
            0
        } else if ul == u && ul == l {
            2
        } else if ul == u || ul == l || u == l {
            1
        } else {
            0
        };
        let v = t.sd.symbol(&mut t.cdf.spatial_seg[ctx]) as i32;
        let last = self.h.last_active_seg_id as i32;
        self.b.seg = neg_deinterleave(v, pred, last + 1).clamp(0, last) as usize;
    }

    fn read_cdef(&mut self, t: &mut Tile) {
        if self.b.skip || self.h.coded_lossless || !self.seq.enable_cdef || self.h.allow_intrabc {
            return;
        }
        let (r, c) = (self.b.row, self.b.col);
        let i = self.cdef_at(r >> 4, c >> 4);
        if self.cdef_idx[i] == -1 {
            let v = t.sd.literal(self.h.cdef_bits) as i8;
            self.cdef_idx[i] = v;
            let (bw4, bh4) = (self.b.bw4, self.b.bh4);
            for y in (r..r + bh4).step_by(16).filter(|&y| y < self.h.mi_rows) {
                for x in (c..c + bw4).step_by(16).filter(|&x| x < self.h.mi_cols) {
                    let j = self.cdef_at(y >> 4, x >> 4);
                    self.cdef_idx[j] = v;
                }
            }
        }
    }

    fn sb_skip(&self) -> bool {
        let sb_size = if self.sb4 == 32 { BLOCK_128X128 } else { BLOCK_64X64 };
        self.b.size == sb_size && self.b.skip
    }

    fn read_delta_q(&mut self, t: &mut Tile) {
        if self.sb_skip() || !self.read_deltas {
            return;
        }
        let mut abs = t.sd.symbol(&mut t.cdf.delta_q) as i32;
        if abs == 3 {
            let bits = t.sd.literal(3) + 1;
            abs = t.sd.literal(bits) as i32 + (1 << bits) + 1;
        }
        if abs != 0 {
            let v = if t.sd.literal(1) == 1 { -abs } else { abs };
            self.current_q = (self.current_q + (v << self.h.delta_q_res)).clamp(1, 255);
        }
    }

    fn read_delta_lf(&mut self, t: &mut Tile) {
        if self.sb_skip() || !self.read_deltas || !self.h.delta_lf_present {
            return;
        }
        let n = if self.h.delta_lf_multi { if self.num_planes > 1 { 4 } else { 2 } } else { 1 };
        for i in 0..n {
            let cdf: &mut [u16] = if self.h.delta_lf_multi { &mut t.cdf.delta_lf_multi[i] } else { &mut t.cdf.delta_lf };
            let mut abs = t.sd.symbol(cdf) as i32;
            if abs == 3 {
                let bits = t.sd.literal(3) + 1;
                abs = t.sd.literal(bits) as i32 + (1 << bits) + 1;
            }
            if abs != 0 {
                let v = if t.sd.literal(1) == 1 { -abs } else { abs };
                self.dlf[i] = (self.dlf[i] + (v << self.h.delta_lf_res)).clamp(-63, 63);
            }
        }
    }

    /// get_palette_cache: the sorted, distinct colours of the above and left palettes.
    fn palette_cache(&self, plane: usize, cache: &mut [u16; 16]) -> usize {
        let (r, c) = (self.b.row, self.b.col);
        let above_n = if (r * 4) % 64 != 0 && self.b.avail_u { self.mi_at(r - 1, c).pal(plane) as usize } else { 0 };
        let left_n = if self.b.avail_l { self.mi_at(r, c - 1).pal(plane) as usize } else { 0 };
        let above = if above_n > 0 { &self.pal_colors[self.mi_idx(r - 1, c)][plane * 8..] } else { &[][..] };
        let left = if left_n > 0 { &self.pal_colors[self.mi_idx(r, c - 1)][plane * 8..] } else { &[][..] };
        let (mut ai, mut li, mut n) = (0, 0, 0);
        let mut push = |v: u16, n: &mut usize| {
            if *n == 0 || v != cache[*n - 1] {
                cache[*n] = v;
                *n += 1;
            }
        };
        while ai < above_n && li < left_n {
            let (a, l) = (above[ai], left[li]);
            if l < a {
                push(l, &mut n);
                li += 1;
            } else {
                push(a, &mut n);
                ai += 1;
                if l == a {
                    li += 1;
                }
            }
        }
        for &v in &above[ai..above_n] {
            push(v, &mut n);
        }
        for &v in &left[li..left_n] {
            push(v, &mut n);
        }
        n
    }

    /// The colours of a luma or U palette: cached ones, then ascending deltas (`plus` is 1 for luma).
    fn palette_colors(&mut self, t: &mut Tile, plane: usize, n: usize, plus: u32) {
        let mut cache = [0u16; 16];
        let cn = self.palette_cache(plane, &mut cache);
        let bd = self.bd;
        let mut colors = [0u16; 8];
        let mut idx = 0;
        for &v in &cache[..cn] {
            if idx >= n {
                break;
            }
            if t.sd.literal(1) == 1 {
                colors[idx] = v;
                idx += 1;
            }
        }
        if idx < n {
            colors[idx] = t.sd.literal(bd) as u16;
            idx += 1;
        }
        if idx < n {
            let mut bits = bd - 3 + t.sd.literal(2);
            while idx < n {
                let delta = t.sd.literal(bits) + plus;
                colors[idx] = (colors[idx - 1] as u32 + delta).min((1 << bd) - 1) as u16;
                let range = (1i32 << bd) - colors[idx] as i32 - plus as i32;
                bits = bits.min(ceil_log2(range));
                idx += 1;
            }
        }
        colors[..n].sort_unstable();
        self.b.pal[plane] = colors;
    }

    fn palette_mode_info(&mut self, t: &mut Tile) {
        let (r, c, bs) = (self.b.row, self.b.col, self.b.size);
        let bsize_ctx = MI_W_LOG2[bs] as usize + MI_H_LOG2[bs] as usize - 2;
        let bd = self.bd;
        if self.b.y_mode == DC_PRED {
            let ctx = (self.b.avail_u && self.mi_at(r - 1, c).pal(0) > 0) as usize + (self.b.avail_l && self.mi_at(r, c - 1).pal(0) > 0) as usize;
            if t.sd.symbol2(&mut t.cdf.palette_y_mode[bsize_ctx][ctx]) == 1 {
                let n = t.sd.symbol(&mut t.cdf.palette_y_size[bsize_ctx]) + 2;
                self.b.pal_size[0] = n;
                self.palette_colors(t, 0, n, 1);
            }
        }
        if self.b.has_chroma && self.b.uv_mode == DC_PRED {
            let ctx = (self.b.pal_size[0] > 0) as usize;
            if t.sd.symbol(&mut t.cdf.palette_uv_mode[ctx]) == 1 {
                let n = t.sd.symbol(&mut t.cdf.palette_uv_size[bsize_ctx]) + 2;
                self.b.pal_size[1] = n;
                self.palette_colors(t, 1, n, 0);
                let mut v = [0u16; 8];
                if t.sd.literal(1) == 1 {
                    let max = 1i32 << bd;
                    let bits = bd - 4 + t.sd.literal(2);
                    v[0] = t.sd.literal(bd) as u16;
                    for i in 1..n {
                        let mut d = t.sd.literal(bits) as i32;
                        if d != 0 && t.sd.literal(1) == 1 {
                            d = -d;
                        }
                        let mut val = v[i - 1] as i32 + d;
                        if val < 0 {
                            val += max;
                        }
                        if val >= max {
                            val -= max;
                        }
                        v[i] = val.clamp(0, max - 1) as u16;
                    }
                } else {
                    for x in v.iter_mut().take(n) {
                        *x = t.sd.literal(bd) as u16;
                    }
                }
                self.b.pal[2] = v;
            }
        }
    }

    fn palette_tokens(&mut self, t: &mut Tile) {
        let (r, c, bs) = (self.b.row, self.b.col, self.b.size);
        let (bw, bh) = (4usize << MI_W_LOG2[bs], 4usize << MI_H_LOG2[bs]);
        let oh = bh.min((self.h.mi_rows - r) * 4);
        let ow = bw.min((self.h.mi_cols - c) * 4);
        if self.b.pal_size[0] > 0 {
            self.color_map(t, 0, bw, bh, ow, oh);
        }
        if self.b.pal_size[1] > 0 {
            let [ssx, ssy] = self.ss;
            let (cw, ch) = self.color_map_size(1);
            let (ow, oh) = ((ow >> ssx) + cw - (bw >> ssx), (oh >> ssy) + ch - (bh >> ssy));
            self.color_map(t, 1, cw, ch, ow, oh);
        }
    }

    fn color_map(&mut self, t: &mut Tile, pt: usize, bw: usize, bh: usize, ow: usize, oh: usize) {
        let n = self.b.pal_size[pt];
        let map = &mut self.color_map[pt];
        map[0] = t.sd.ns(n as u32) as u8;
        for i in 1..(oh + ow - 1) {
            let lo = (i + 1).saturating_sub(oh);
            for j in (lo..=i.min(ow - 1)).rev() {
                let at = (i - j) * 64 + j;
                // get_palette_color_context: the left (weight 2), above (2) and above-left (1)
                // colours by falling score, equal ones by index, then the others by index
                let (first, k, ctx) = if j == 0 {
                    ([map[at - 64], 0, 0], 1, 0)
                } else if i == j {
                    ([map[at - 1], 0, 0], 1, 0)
                } else {
                    let (l, a, al) = (map[at - 1], map[at - 64], map[at - 65]);
                    if l == a {
                        if al == l { ([l, 0, 0], 1, 4) } else { ([l, al, 0], 2, 3) }
                    } else if al == l {
                        ([l, a, 0], 2, 2)
                    } else if al == a {
                        ([a, l, 0], 2, 2)
                    } else {
                        ([l.min(a), l.max(a), al], 3, 1)
                    }
                };
                let cdf = if pt == 0 { &mut t.cdf.palette_y_color[n - 2][ctx][..n] } else { &mut t.cdf.palette_uv_color[n - 2][ctx][..n] };
                let sym = t.sd.symbol(cdf);
                map[at] = if sym < k { first[sym] } else { nth_other_color(&first[..k], (sym - k) as u8) };
            }
        }
        for i in 0..oh {
            let v = map[i * 64 + ow - 1];
            map[i * 64 + ow..i * 64 + bw].fill(v);
        }
        for i in oh..bh {
            map.copy_within((oh - 1) * 64..(oh - 1) * 64 + bw, i * 64);
        }
    }

    pub(crate) fn read_tx_size(&mut self, t: &mut Tile, allow_select: bool) {
        let bs = self.b.size;
        if self.b.lossless {
            self.b.tx = TX_4X4;
            return;
        }
        let max_rect = MAX_TX_SIZE_RECT[bs];
        let mut tx = max_rect;
        if bs > BLOCK_4X4 && allow_select && self.h.tx_mode == TX_MODE_SELECT {
            let (r, c) = (self.b.row, self.b.col);
            let above_w = if self.b.avail_u {
                let m = self.mi_at(r - 1, c);
                if m.is_inter() { 4usize << MI_W_LOG2[m.size() as usize] } else { 1usize << TX_W_LOG2[m.tx() as usize] }
            } else {
                0
            };
            let left_h = if self.b.avail_l {
                let m = self.mi_at(r, c - 1);
                if m.is_inter() { 4usize << MI_H_LOG2[m.size() as usize] } else { 1usize << TX_H_LOG2[m.tx() as usize] }
            } else {
                0
            };
            let ctx = (above_w >= 1 << TX_W_LOG2[max_rect]) as usize + (left_h >= 1 << TX_H_LOG2[max_rect]) as usize;
            let cat = MAX_TX_DEPTH_OF[bs] as usize - 1;
            let depth = if cat == 0 { t.sd.symbol(&mut t.cdf.tx_size_8x8[ctx]) } else { t.sd.symbol(&mut t.cdf.tx_size[cat - 1][ctx]) };
            for _ in 0..depth {
                tx = SPLIT_TX_SIZE[tx];
            }
        }
        self.b.tx = tx;
    }

    fn reset_block_context(&mut self) {
        let (r, c) = (self.b.row, self.b.col);
        for plane in 0..1 + 2 * self.b.has_chroma as usize {
            let (ssx, ssy) = self.sub(plane);
            for i in (c >> ssx)..((c + self.b.bw4) >> ssx) {
                self.above_lvl[plane][i] = 0;
                self.above_dc[plane][i] = 0;
            }
            for i in (r >> ssy)..((r + self.b.bh4) >> ssy) {
                self.left_lvl[plane][i] = 0;
                self.left_dc[plane][i] = 0;
            }
        }
    }

    pub(crate) fn store_mi(&mut self) {
        let b = &self.b;
        let (r, c) = (b.row, b.col);
        let rows = b.bh4.min(self.h.mi_rows - r);
        let cols = b.bw4.min(self.h.mi_cols - c);
        let i0 = self.mi_idx(r, c);
        let stride = self.mi_stride;
        let base = Mi {
            mv_raw: [
                [b.mv[0][0] as i16, b.mv[0][1] as i16],
                [b.mv[1][0] as i16, b.mv[1][1] as i16],
            ],
            ref_frame: b.ref_frame,
            size_flags: (b.size as u8 & 0x1F)
                | ((b.skip as u8) << 5)
                | ((b.is_inter as u8) << 6)
                | ((b.skip_mode as u8) << 7),
            ymode_seg: (b.y_mode & 0x1F) | ((b.seg as u8) << 5),
            uv_interp: (if b.has_chroma { b.uv_mode & 0x0F } else { 0 })
                | ((b.interp[0] & 3) << 4)
                | ((b.interp[1] & 3) << 6),
            tx_comp: (b.tx as u8 & 0x1F)
                | ((b.comp_group_idx & 1) << 5)
                | ((b.compound_idx & 1) << 6)
                | if b.var_tx { MI_VAR_TX } else { 0 },
            pal_packed: (b.pal_size[0] as u8 & 0x0F) | ((b.pal_size[1] as u8) << 4),
        };
        let pal = b.pal_size[0] > 0 || b.pal_size[1] > 0;
        let has_dlf = !self.delta_lf.is_empty();
        self.mi[i0] = base;
        let gen = (self.mi_gen as u16) << MI_GEN_SHIFT;
        for y in 0..rows {
            let row = i0 + y * stride;
            let first = gen | (y as u16) << 5;
            for (x, at) in self.mi_at4[row..row + cols].iter_mut().enumerate() {
                *at = first | x as u16;
            }
        }
        if pal {
            let mut colors = [0u16; 16];
            colors[..8].copy_from_slice(&b.pal[0]);
            colors[8..].copy_from_slice(&b.pal[1]);
            for y in 0..rows {
                let row = i0 + y * stride;
                self.pal_colors[row..row + cols].fill(colors);
            }
        }
        if has_dlf {
            let dlf = [self.dlf[0] as i8, self.dlf[1] as i8, self.dlf[2] as i8, self.dlf[3] as i8];
            for y in 0..rows {
                let row = i0 + y * stride;
                self.delta_lf[row..row + cols].fill(dlf);
            }
        }
    }

    /// get_tx_size for a plane.
    fn plane_tx(&self, plane: usize) -> usize {
        if self.b.lossless {
            return TX_4X4;
        }
        if plane == 0 {
            return self.b.tx;
        }
        let uv = MAX_TX_SIZE_RECT[plane_block(self.b.size, self.ss[0], self.ss[1])];
        if TX_W_LOG2[uv] == 6 || TX_H_LOG2[uv] == 6 {
            return if TX_W_LOG2[uv] == 4 {
                9
            } else if TX_H_LOG2[uv] == 4 {
                10
            } else {
                TX_32X32
            };
        }
        uv
    }

    /// Visits the block's transform blocks: reading their coefficients from `t`, or with `None`
    /// (`Pass::Recon`) from the parse pass's records.
    fn residual(&mut self, mut t: Option<&mut Tile>) -> Result<()> {
        let (r, c, bs) = (self.b.row, self.b.col, self.b.size);
        let (bw, bh) = (4usize << MI_W_LOG2[bs], 4usize << MI_H_LOG2[bs]);
        let (wc, hc) = ((bw >> 6).max(1), (bh >> 6).max(1));
        let size_chunk = if wc > 1 || hc > 1 { BLOCK_64X64 } else { bs };
        for cy in 0..hc {
            for cx in 0..wc {
                for plane in 0..1 + 2 * self.b.has_chroma as usize {
                    let tx = self.plane_tx(plane);
                    let step_x = 1usize << (TX_W_LOG2[tx] - 2);
                    let step_y = 1usize << (TX_H_LOG2[tx] - 2);
                    let (ssx, ssy) = self.sub(plane);
                    let psz = plane_block(size_chunk, ssx, ssy);
                    let (n4w, n4h) = (NUM_4X4_W[psz] as usize, NUM_4X4_H[psz] as usize);
                    let (base_x, base_y) = ((c >> ssx) * 4, (r >> ssy) * 4);
                    if self.b.is_inter && !self.b.lossless && plane == 0 {
                        self.transform_tree(t.as_deref_mut(), base_x + cx * 64, base_y + cy * 64, n4w * 4, n4h * 4)?;
                        continue;
                    }
                    for y in (0..n4h).step_by(step_y) {
                        for x in (0..n4w).step_by(step_x) {
                            self.transform_block(t.as_deref_mut(), plane, base_x, base_y, tx, x + ((cx << 4) >> ssx), y + ((cy << 4) >> ssy))?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn transform_tree(&mut self, mut t: Option<&mut Tile>, x: usize, y: usize, w: usize, h: usize) -> Result<()> {
        if x >= self.h.mi_cols * 4 || y >= self.h.mi_rows * 4 {
            return Ok(());
        }
        let tx = self.mi_at(y >> 2, x >> 2).tx() as usize;
        if w <= 1 << TX_W_LOG2[tx] && h <= 1 << TX_H_LOG2[tx] {
            return self.transform_block(t, 0, x, y, tx, 0, 0);
        }
        if w > h {
            self.transform_tree(t.as_deref_mut(), x, y, w / 2, h)?;
            self.transform_tree(t, x + w / 2, y, w / 2, h)
        } else if w < h {
            self.transform_tree(t.as_deref_mut(), x, y, w, h / 2)?;
            self.transform_tree(t, x, y + h / 2, w, h / 2)
        } else {
            self.transform_tree(t.as_deref_mut(), x, y, w / 2, h / 2)?;
            self.transform_tree(t.as_deref_mut(), x + w / 2, y, w / 2, h / 2)?;
            self.transform_tree(t.as_deref_mut(), x, y + h / 2, w / 2, h / 2)?;
            self.transform_tree(t, x + w / 2, y + h / 2, w / 2, h / 2)
        }
    }

    /// get_filter_type: whether a neighbour of the block uses a smooth predictor.
    fn filter_type(&self, plane: usize) -> bool {
        let (r, c) = (self.b.row, self.b.col);
        let [ssx, ssy] = self.ss;
        let smooth = |r: usize, c: usize| {
            let m = self.mi_at(r, c);
            if plane > 0 && m.ref_frame[0] > 0 {
                return false;
            }
            let mode = if plane == 0 { m.y_mode() } else { m.uv_mode() };
            (SMOOTH_PRED..=SMOOTH_H_PRED).contains(&mode)
        };
        let mut s = false;
        if if plane == 0 { self.b.avail_u } else { self.b.avail_u_c } {
            let (mut rr, mut cc) = (r - 1, c);
            if plane > 0 {
                if ssx == 1 && c & 1 == 0 {
                    cc += 1;
                }
                if ssy == 1 && r & 1 == 1 {
                    rr -= 1;
                }
            }
            s |= smooth(rr, cc);
        }
        if if plane == 0 { self.b.avail_l } else { self.b.avail_l_c } {
            let (mut rr, mut cc) = (r, c - 1);
            if plane > 0 {
                if ssx == 1 && c & 1 == 1 {
                    cc -= 1;
                }
                if ssy == 1 && r & 1 == 0 {
                    rr += 1;
                }
            }
            s |= smooth(rr, cc);
        }
        s
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_block(&mut self, t: Option<&mut Tile>, plane: usize, base_x: usize, base_y: usize, tx: usize, x: usize, y: usize) -> Result<()> {
        let (sx, sy) = (base_x + 4 * x, base_y + 4 * y);
        let (ssx, ssy) = self.sub(plane);
        let (max_x, max_y) = ((self.h.mi_cols * 4) >> ssx, (self.h.mi_rows * 4) >> ssy);
        if sx >= max_x || sy >= max_y {
            return Ok(());
        }
        let row = (sy << ssy) >> 2;
        let col = (sx << ssx) >> 2;
        let mask = self.sb4 - 1;
        let (dr, dc) = ((row & mask) >> ssy, (col & mask) >> ssx);
        let (log2w, log2h) = (TX_W_LOG2[tx] as u32, TX_H_LOG2[tx] as u32);
        let (step_x, step_y) = (1usize << (log2w - 2), 1usize << (log2h - 2));
        let pt = (plane > 0) as usize;
        // the block's position in the window's plane
        let (x0, y0) = self.pix_org(plane);
        let (px, py) = (sx - x0, sy - y0);
        if self.b.is_inter || self.pass == Pass::Parse {
        } else if self.b.pal_size[pt] > 0 {
            let (w, h) = (1usize << log2w, 1usize << log2h);
            let map = &self.color_map[pt];
            let pal = &self.b.pal[plane];
            if self.use_u8 {
                let p = &mut self.planes8[plane];
                for i in 0..h {
                    let row = (py + i) * p.stride + px;
                    for j in 0..w {
                        p.data[row + j] = pal[map[(y * 4 + i) * 64 + x * 4 + j] as usize] as u8;
                    }
                }
            } else {
                let p = &mut self.planes[plane];
                for i in 0..h {
                    let row = (py + i) * p.stride + px;
                    for j in 0..w {
                        p.data[row + j] = pal[map[(y * 4 + i) * 64 + x * 4 + j] as usize];
                    }
                }
            }
        } else {
            let is_cfl = plane > 0 && self.b.uv_mode == UV_CFL_PRED;
            let mode = if plane == 0 {
                self.b.y_mode
            } else if is_cfl {
                DC_PRED
            } else {
                self.b.uv_mode
            };
            let e = Edges {
                have_left: (if plane == 0 { self.b.avail_l } else { self.b.avail_l_c }) || x > 0,
                have_above: (if plane == 0 { self.b.avail_u } else { self.b.avail_u_c }) || y > 0,
                have_above_right: self.is_decoded(plane, dr as isize - 1, (dc + step_x) as isize),
                have_below_left: self.is_decoded(plane, (dr + step_y) as isize, dc as isize - 1),
                max_x: (max_x - x0) as i32 - 1,
                max_y: (max_y - y0) as i32 - 1,
            };
            let edge_filter = self.seq.enable_intra_edge_filter;
            // only directional prediction filters its edges
            let smooth = edge_filter && (V_PRED..=D67_PRED).contains(&mode) && self.filter_type(plane);
            let (angle, filter) = if plane == 0 { (self.b.angle_y, self.b.filter) } else { (self.b.angle_uv, None) };
            let bd = self.bd;
            if self.use_u8 {
                predict_intra_u8(&mut self.planes8[plane], px, py, log2w, log2h, mode, angle, filter, &e, smooth, edge_filter);
                if is_cfl {
                    let (lx0, ly0) = self.pix_org(0);
                    let (mw, mh) = (self.b.max_luma_w - lx0, self.b.max_luma_h - ly0);
                    let (luma, chroma) = self.planes8.split_at_mut(1);
                    predict_cfl_u8(&mut chroma[plane - 1], px, py, log2w, log2h, ssx as u32, ssy as u32, self.b.cfl[plane - 1], &luma[0], mw, mh);
                }
            } else {
                predict_intra(&mut self.planes[plane], px, py, log2w, log2h, mode, angle, filter, &e, smooth, edge_filter, bd);
                if is_cfl {
                    // the luma window starts at the chroma window's position scaled up (tiles start on
                    // superblocks)
                    let (lx0, ly0) = self.pix_org(0);
                    let (mw, mh) = (self.b.max_luma_w - lx0, self.b.max_luma_h - ly0);
                    let (luma, chroma) = self.planes.split_at_mut(1);
                    predict_cfl(&mut chroma[plane - 1], px, py, log2w, log2h, ssx as u32, ssy as u32, self.b.cfl[plane - 1], &luma[0], mw, mh, bd);
                }
            }
        }
        if plane == 0 {
            self.b.max_luma_w = sx + step_x * 4;
            self.b.max_luma_h = sy + step_y * 4;
        }
        if !self.b.skip {
            let (eob, tx_type) = match t {
                Some(t) => self.coeffs(t, plane, sx, sy, tx)?,
                None => self.replay_coeffs(),
            };
            if self.pass == Pass::Parse {
                self.record_coeffs(eob, tx_type);
            } else if eob > 0 {
                let lossless = self.b.lossless;
                if self.use_u8 {
                    let p = &mut self.planes8[plane];
                    let off = py * p.stride + px;
                    if eob == 1 && tx_type == 0 && !lossless {
                        dc_only_add_u8(self.dq[0], tx, &mut p.data[off..], p.stride);
                        self.dq[0] = 0;
                    } else {
                        inverse_transform_add_u8(&self.dq, tx, tx_type, lossless, &mut p.data[off..], p.stride, &mut self.res);
                        let adj = ADJUSTED_TX_SIZE[tx];
                        let n = 1usize << (TX_W_LOG2[adj] + TX_H_LOG2[adj]);
                        if eob * 4 <= n {
                            let scan = scan_for(tx, tx_type);
                            for &pos in &scan[..eob] {
                                self.dq[pos as usize] = 0;
                            }
                        } else {
                            self.dq[..n].fill(0);
                        }
                    }
                } else {
                    let p = &mut self.planes[plane];
                    let off = py * p.stride + px;
                    if eob == 1 && tx_type == 0 && !lossless {
                        super::itx::dc_only_add(self.dq[0], tx, self.bd, &mut p.data[off..], p.stride);
                        self.dq[0] = 0;
                    } else {
                        inverse_transform_add(&self.dq, tx, tx_type, self.bd, lossless, &mut p.data[off..], p.stride, &mut self.res);
                        let adj = ADJUSTED_TX_SIZE[tx];
                        let n = 1usize << (TX_W_LOG2[adj] + TX_H_LOG2[adj]);
                        if eob * 4 <= n {
                            let scan = scan_for(tx, tx_type);
                            for &pos in &scan[..eob] {
                                self.dq[pos as usize] = 0;
                            }
                        } else {
                            self.dq[..n].fill(0);
                        }
                    }
                }
            }
        }
        if self.pass != Pass::Recon {
            let ls = self.lf_stride[plane];
            let (lr0, lc0) = ((row >> ssy) - (self.org[0] >> ssy), (col >> ssx) - (self.org[1] >> ssx));
            let tx_u8 = tx as u8;
            let lf = &mut self.lf_tx[plane];
            let lf_len = lf.len();
            for i in 0..step_y {
                let start = (lr0 + i) * ls + lc0;
                let end = (start + step_x).min(lf_len);
                if start < end {
                    lf[start..end].fill(tx_u8);
                }
            }
        }
        if self.pass != Pass::Parse {
            let dmask = ((1u64 << step_x) - 1) << (dc + 1);
            for rm in &mut self.decoded[plane][dr + 1..dr + 1 + step_y] {
                *rm |= dmask;
            }
        }
        Ok(())
    }

    /// A dequantized coefficient: into `dq`, or with `Pass::Parse` into the records (`dq` then
    /// stays zero).
    #[inline(always)]
    fn put_coef(&mut self, pos: usize, v: i32) {
        if self.pass == Pass::Parse {
            self.recs.coef.push((pos as u16, v));
        } else {
            self.dq[pos] = v;
        }
    }

    /// Records a parsed transform block for `reconstruct_sb_row` (its coefficients are already
    /// recorded, by `put_coef`).
    fn record_coeffs(&mut self, eob: usize, tx_type: u8) {
        self.recs.tx.push((self.recs.coef.len() as u32, eob as u16, tx_type));
    }

    /// Puts the next recorded transform block's coefficients into `dq`, as `coeffs` would have,
    /// and returns its end of block and type.
    fn replay_coeffs(&mut self) -> (usize, u8) {
        let (end, eob, tx_type) = self.recs.tx[self.rec_tx];
        self.rec_tx += 1;
        let end = end as usize;
        for &(pos, v) in &self.recs.coef[self.rec_coef..end] {
            self.dq[pos as usize] = v;
        }
        self.rec_coef = end;
        (eob as usize, tx_type)
    }

    /// get_tx_set: 0 DCT only, 1 and 2 the intra sets, 3 to 5 the inter sets.
    fn tx_set(&self, tx: usize) -> u8 {
        let (sqr, up) = (TX_SIZE_SQR[tx], TX_SIZE_SQR_UP[tx]);
        if self.b.is_inter {
            if up > TX_32X32 {
                0
            } else if self.h.reduced_tx_set || up == TX_32X32 {
                5
            } else if sqr == TX_16X16 {
                4
            } else {
                3
            }
        } else if up >= TX_32X32 {
            0
        } else if self.h.reduced_tx_set || sqr == TX_16X16 {
            2
        } else {
            1
        }
    }

    /// The transform type of a transform block: read for luma (transform_type), derived for chroma.
    fn tx_type(&mut self, t: &mut Tile, plane: usize, tx: usize, x4: usize, y4: usize) -> u8 {
        let set = self.tx_set(tx);
        if plane == 0 {
            let q = if self.h.seg_enabled { seg_qidx(&self.h, self.b.seg, true, 0) } else { self.h.base_q_idx };
            if set == 0 || q == 0 {
                return DCT_DCT;
            }
            let sqr = TX_SIZE_SQR[tx];
            let c = &mut t.cdf;
            let tt = match set {
                1 | 2 => {
                    let dir = match self.b.filter {
                        Some(m) => FILTER_INTRA_DIR[m as usize],
                        None => self.b.y_mode,
                    } as usize;
                    if set == 1 {
                        TX_TYPE_INTRA_INV_SET1[t.sd.symbol(&mut c.intra_tx_1[sqr][dir])]
                    } else {
                        TX_TYPE_INTRA_INV_SET2[t.sd.symbol(&mut c.intra_tx_2[sqr][dir])]
                    }
                }
                3 => TX_TYPE_INTER_INV_SET1[t.sd.symbol(&mut c.inter_tx_1[sqr])],
                4 => TX_TYPE_INTER_INV_SET2[t.sd.symbol(&mut c.inter_tx_2[sqr])],
                _ => TX_TYPE_INTER_INV_SET3[t.sd.symbol(&mut c.inter_tx_3[sqr])],
            };
            return if self.b.lossless { DCT_DCT } else { tt };
        }
        if self.b.lossless || TX_SIZE_SQR_UP[tx] > TX_32X32 {
            return DCT_DCT;
        }
        let tt = if self.b.is_inter {
            let (ssx, ssy) = self.sub(plane);
            let (x, y) = (self.b.col.max(x4 << ssx), self.b.row.max(y4 << ssy));
            self.tx_types[(y - self.b.row) * 32 + (x - self.b.col)]
        } else {
            MODE_TO_TXFM[self.b.uv_mode as usize]
        };
        let ok = match set {
            0..=2 => tx_type_in_intra_set(set, tt),
            3 => true,
            4 => tt < 12,
            _ => tt == DCT_DCT || tt == IDTX,
        };
        if ok {
            tt
        } else {
            DCT_DCT
        }
    }

    /// coeffs: reads a transform block's coefficients, dequantises them into `dq` and updates the
    /// above and left contexts. Returns the end of block and the transform type.
    fn coeffs(&mut self, t: &mut Tile, plane: usize, sx: usize, sy: usize, tx: usize) -> Result<(usize, u8)> {
        let (x4, y4) = (sx >> 2, sy >> 2);
        let (log2w, log2h) = (TX_W_LOG2[tx] as usize, TX_H_LOG2[tx] as usize);
        let (w4, h4) = (1usize << (log2w - 2), 1usize << (log2h - 2));
        let (ssx, ssy) = self.sub(plane);
        let (max_x4, max_y4) = (self.h.mi_cols >> ssx, self.h.mi_rows >> ssy);
        let tx_ctx = (TX_SIZE_SQR[tx] + TX_SIZE_SQR_UP[tx] + 1) >> 1;
        let ptype = (plane > 0) as usize;
        let bsize = plane_block(self.b.size, ssx, ssy);
        let (bw, bh) = (4usize << MI_W_LOG2[bsize], 4usize << MI_H_LOG2[bsize]);
        let ax_end = (x4 + w4).min(max_x4);
        let ly_end = (y4 + h4).min(max_y4);
        let ctx = if plane == 0 {
            if bw == 1 << log2w && bh == 1 << log2h {
                0
            } else {
                let top = self.above_lvl[0][x4..ax_end].iter().copied().max().unwrap_or(0);
                let left = self.left_lvl[0][y4..ly_end].iter().copied().max().unwrap_or(0);
                if top == 0 && left == 0 {
                    1
                } else if top == 0 || left == 0 {
                    2 + (top.max(left) > 3) as usize
                } else if top.max(left) <= 3 {
                    4
                } else if top.min(left) <= 3 {
                    5
                } else {
                    6
                }
            }
        } else {
            let above = (x4..ax_end).any(|i| self.above_lvl[plane][i] | self.above_dc[plane][i] != 0);
            let left = (y4..ly_end).any(|i| self.left_lvl[plane][i] | self.left_dc[plane][i] != 0);
            7 + above as usize + left as usize + if bw * bh > 1 << (log2w + log2h) { 3 } else { 0 }
        };
        let all_zero = t.sd.symbol2(&mut t.cdf.txb_skip[tx_ctx][ctx]) == 1;
        if all_zero {
            self.above_lvl[plane][x4..x4 + w4].fill(0);
            self.above_dc[plane][x4..x4 + w4].fill(0);
            self.left_lvl[plane][y4..y4 + h4].fill(0);
            self.left_dc[plane][y4..y4 + h4].fill(0);
            if plane == 0 && self.b.is_inter && self.b.has_chroma {
                let n = ax_end - x4;
                for y in y4..ly_end {
                    let i = (y - self.b.row) * 32 + (x4 - self.b.col);
                    self.tx_types[i..i + n].fill(DCT_DCT);
                }
            }
            return Ok((0, DCT_DCT));
        }

        let tt = self.tx_type(t, plane, tx, x4, y4);
        let class = tx_class(tt);
        let eob_multi = log2w.min(5) + log2h.min(5) - 4;
        let ectx = (class != 0) as usize;
        let c = &mut t.cdf;
        let eob_pt = 1 + match eob_multi {
            0 => t.sd.symbol(&mut c.eob16[ptype][ectx]),
            1 => t.sd.symbol(&mut c.eob32[ptype][ectx]),
            2 => t.sd.symbol(&mut c.eob64[ptype][ectx]),
            3 => t.sd.symbol(&mut c.eob128[ptype][ectx]),
            4 => t.sd.symbol(&mut c.eob256[ptype][ectx]),
            5 => t.sd.symbol(&mut c.eob512[ptype][ectx]),
            _ => t.sd.symbol(&mut c.eob1024[ptype][ectx]),
        };
        let mut eob = if eob_pt < 2 { eob_pt } else { (1 << (eob_pt - 2)) + 1 };
        if eob_pt >= 3 {
            if t.sd.symbol2(&mut c.eob_extra[tx_ctx][ptype][eob_pt - 3]) == 1 {
                eob += 1 << (eob_pt - 3);
            }
            for i in 1..eob_pt - 2 {
                if t.sd.bool() {
                    eob += 1 << (eob_pt - 3 - i);
                }
            }
        }
        let br_cdf = tx_ctx.min(TX_32X32);
        let (dcq, acq) = self.plane_quant(plane);
        let qm_level = if self.h.using_qmatrix && !self.b.lossless && tt < IDTX { [self.h.qm_y, self.h.qm_u, self.h.qm_v][plane] } else { 15 };
        let qm = (qm_level < 15).then(|| weights(qm_level, plane, tx, 1 << log2w.min(5), 1 << log2h.min(5)));
        let dq_shift = (1usize << (log2w + log2h) > 256) as u32 + (1usize << (log2w + log2h) > 1024) as u32;
        let lim = 1i64 << (7 + self.bd);

        #[inline(always)]
        fn read_golomb(sd: &mut SymbolDecoder) -> Result<u32> {
            let mut length = 0u32;
            loop {
                length += 1;
                if sd.bool() {
                    break;
                }
                if length > 32 {
                    return Err(super::obu::invalid("coefficient Golomb code too long"));
                }
            }
            let mut x = 1u32;
            for _ in 0..length - 1 {
                x = (x << 1) | sd.bool() as u32;
            }
            Ok(x + 14)
        }

        let mut cul = 0u32;
        let mut dc_cat = 0u8;

        if eob == 1 {
            // Fast path (~40% of nonzero TUs): DC-only block, zero `levels` grid touches!
            let mut level = t.sd.symbol3(&mut t.cdf.coeff_base_eob[tx_ctx][ptype][0]) as u32 + 1;
            if level > 2 {
                for _ in 0..4 {
                    let k = t.sd.symbol4(&mut t.cdf.coeff_br[br_cdf][ptype][0]) as u32;
                    level += k;
                    if k < 3 {
                        break;
                    }
                }
            }
            let mut dc_sign = 0i32;
            for &v in &self.above_dc[plane][x4..ax_end] {
                if v == 1 { dc_sign -= 1; } else if v == 2 { dc_sign += 1; }
            }
            for &v in &self.left_dc[plane][y4..ly_end] {
                if v == 1 { dc_sign -= 1; } else if v == 2 { dc_sign += 1; }
            }
            let dc_ctx = if dc_sign < 0 { 1 } else if dc_sign > 0 { 2 } else { 0 };
            let sign = t.sd.symbol2(&mut t.cdf.dc_sign[ptype][dc_ctx]) == 1;
            if level > 14 {
                level = read_golomb(&mut t.sd)?;
            }
            dc_cat = if sign { 1 } else { 2 };
            level &= 0xFFFFF;
            cul = level.min(63);
            let mut q = dcq;
            if let Some(w) = qm {
                q = (q * w[0] as u32 + 16) >> 5;
            }
            let d = (((level as u64 * q as u64) & 0xFFFFFF) >> dq_shift) as i64;
            self.put_coef(0, (if sign { -d } else { d }).clamp(-lim, lim - 1) as i32);
        } else {
            let scan = scan_for(tx, tt);
            let adj = ADJUSTED_TX_SIZE[tx];
            let bwl = TX_W_LOG2[adj] as usize;
            let txh = 1usize << TX_H_LOG2[adj];
            let n = txh << bwl;
            let col_mask = (1usize << bwl) - 1;
            let levels = &mut self.levels;
            let ctx_off = &COEFF_BASE_CTX_OFFSET[tx];
            // Compact stack list of nonzero coeffs: `pos (10b) | lidx (11b) | level (4b)`.
            let mut nz = [std::mem::MaybeUninit::<u32>::uninit(); 1024];
            let mut nz_len = 1usize;

            // EOB coefficient (`ci == eob - 1`), hoisted out of the reverse loop.
            {
                let ci = eob - 1;
                let pos = scan[ci] as usize;
                let row = pos >> bwl;
                let col = pos & col_mask;
                let lidx = row * LVL_STRIDE + col;
                let eob_ctx = if ci <= n / 8 {
                    1
                } else if ci <= n / 4 {
                    2
                } else {
                    3
                };
                let mut level = t.sd.symbol3(&mut t.cdf.coeff_base_eob[tx_ctx][ptype][eob_ctx]) as u32 + 1;
                if level > 2 {
                    let ctx = br_ctx_padded(levels, class, row, col, lidx);
                    for _ in 0..4 {
                        let k = t.sd.symbol4(&mut t.cdf.coeff_br[br_cdf][ptype][ctx]) as u32;
                        level += k;
                        if k < 3 {
                            break;
                        }
                    }
                }
                levels[lidx] = level as u8;
                nz[0].write((pos as u32) | ((lidx as u32) << 10) | (level << 21));
            }

            // Remaining coefficients `eob - 2` down to `0`, specialized for `class == 0` (>90%).
            let base_cdfs = &mut t.cdf.coeff_base[tx_ctx][ptype];
            let br_cdfs = &mut t.cdf.coeff_br[br_cdf][ptype];
            if class == 0 {
                for ci in (0..eob - 1).rev() {
                    let pos = scan[ci] as usize;
                    let row = pos >> bwl;
                    let col = pos & col_mask;
                    let lidx = row * LVL_STRIDE + col;
                    let mag = levels[lidx + 1].min(3)
                        + levels[lidx + LVL_STRIDE].min(3)
                        + levels[lidx + LVL_STRIDE + 1].min(3)
                        + levels[lidx + 2].min(3)
                        + levels[lidx + 2 * LVL_STRIDE].min(3);
                    let ctx = if pos == 0 {
                        0
                    } else {
                        ((mag + 1) >> 1).min(4) as usize + ctx_off[row.min(4)][col.min(4)] as usize
                    };
                    let mut level = t.sd.symbol4(&mut base_cdfs[ctx]) as u32;
                    if level > 2 {
                        let bmag = levels[lidx + 1] + levels[lidx + LVL_STRIDE] + levels[lidx + LVL_STRIDE + 1];
                        let bctx = ((bmag + 1) >> 1).min(6) as usize
                            + if pos == 0 { 0 } else if row < 2 && col < 2 { 7 } else { 14 };
                        for _ in 0..4 {
                            let k = t.sd.symbol4(&mut br_cdfs[bctx]) as u32;
                            level += k;
                            if k < 3 {
                                break;
                            }
                        }
                    }
                    // Recorded without a branch on `level != 0`, which mispredicts about as often
                    // as zero and nonzero coefficients alternate; a zero is overwritten by the next
                    // entry, and writes the 0 already in `levels`.
                    levels[lidx] = level as u8;
                    nz[nz_len].write((pos as u32) | ((lidx as u32) << 10) | (level << 21));
                    nz_len += (level != 0) as usize;
                }
            } else {
                for ci in (0..eob - 1).rev() {
                    let pos = scan[ci] as usize;
                    let row = pos >> bwl;
                    let col = pos & col_mask;
                    let lidx = row * LVL_STRIDE + col;
                    let ctx = base_ctx_padded(levels, ctx_off, class, row, col, lidx);
                    let mut level = t.sd.symbol4(&mut base_cdfs[ctx]) as u32;
                    if level > 2 {
                        let bctx = br_ctx_padded(levels, class, row, col, lidx);
                        for _ in 0..4 {
                            let k = t.sd.symbol4(&mut br_cdfs[bctx]) as u32;
                            level += k;
                            if k < 3 {
                                break;
                            }
                        }
                    }
                    levels[lidx] = level as u8;
                    nz[nz_len].write((pos as u32) | ((lidx as u32) << 10) | (level << 21));
                    nz_len += (level != 0) as usize;
                }
            }

            // Forward pass over ONLY nonzero coefficients (descending `nz` = ascending `ci` order).
            // SAFETY: `nz[0..nz_len]` were all initialized above.
            let nz_slice: &[u32] = unsafe { std::slice::from_raw_parts(nz.as_ptr().cast(), nz_len) };
            let mut ac_end = nz_len;
            // Handle DC coefficient (`pos == 0`, always at `ci == 0`, i.e., `nz_slice[nz_len - 1]`).
            if ac_end > 0 {
                let first = nz_slice[ac_end - 1];
                if (first & 0x3FF) == 0 {
                    ac_end -= 1;
                    self.levels[0] = 0;
                    let mut dc_sign = 0i32;
                    for &v in &self.above_dc[plane][x4..ax_end] {
                        if v == 1 { dc_sign -= 1; } else if v == 2 { dc_sign += 1; }
                    }
                    for &v in &self.left_dc[plane][y4..ly_end] {
                        if v == 1 { dc_sign -= 1; } else if v == 2 { dc_sign += 1; }
                    }
                    let dc_ctx = if dc_sign < 0 { 1 } else if dc_sign > 0 { 2 } else { 0 };
                    let sign = t.sd.symbol2(&mut t.cdf.dc_sign[ptype][dc_ctx]) == 1;
                    let mut level = first >> 21;
                    if level > 14 {
                        level = read_golomb(&mut t.sd)?;
                    }
                    dc_cat = if sign { 1 } else { 2 };
                    level &= 0xFFFFF;
                    cul += level;
                    let mut q = dcq;
                    if let Some(w) = qm {
                        q = (q * w[0] as u32 + 16) >> 5;
                    }
                    let d = (((level as u64 * q as u64) & 0xFFFFFF) >> dq_shift) as i64;
                    self.put_coef(0, (if sign { -d } else { d }).clamp(-lim, lim - 1) as i32);
                }
            }
            // Handle all nonzero AC coefficients (no `ci == 0` / `pos == 0` branches!).
            if let Some(w) = qm {
                for &packed in nz_slice[..ac_end].iter().rev() {
                    let pos = (packed & 0x3FF) as usize;
                    let lidx = ((packed >> 10) & 0x7FF) as usize;
                    let mut level = packed >> 21;
                    self.levels[lidx] = 0;
                    let sign = t.sd.bool();
                    if level > 14 {
                        level = read_golomb(&mut t.sd)?;
                    }
                    level &= 0xFFFFF;
                    cul += level;
                    let q = (acq * w[pos] as u32 + 16) >> 5;
                    let d = (((level as u64 * q as u64) & 0xFFFFFF) >> dq_shift) as i64;
                    self.put_coef(pos, (if sign { -d } else { d }).clamp(-lim, lim - 1) as i32);
                }
            } else {
                let acq64 = acq as u64;
                for &packed in nz_slice[..ac_end].iter().rev() {
                    let pos = (packed & 0x3FF) as usize;
                    let lidx = ((packed >> 10) & 0x7FF) as usize;
                    let mut level = packed >> 21;
                    self.levels[lidx] = 0;
                    let sign = t.sd.bool();
                    if level > 14 {
                        level = read_golomb(&mut t.sd)?;
                    }
                    level &= 0xFFFFF;
                    cul += level;
                    let d = (((level as u64 * acq64) & 0xFFFFFF) >> dq_shift) as i64;
                    self.put_coef(pos, (if sign { -d } else { d }).clamp(-lim, lim - 1) as i32);
                }
            }
            cul = cul.min(63);
        }
        self.above_lvl[plane][x4..x4 + w4].fill(cul as u8);
        self.above_dc[plane][x4..x4 + w4].fill(dc_cat);
        self.left_lvl[plane][y4..y4 + h4].fill(cul as u8);
        self.left_dc[plane][y4..y4 + h4].fill(dc_cat);
        if plane == 0 && self.b.is_inter && self.b.has_chroma {
            let n = ax_end - x4;
            for y in y4..ly_end {
                let i = (y - self.b.row) * 32 + (x4 - self.b.col);
                self.tx_types[i..i + n].fill(tt);
            }
        }
        Ok((eob, tt))
    }

    /// The DC and AC quantisers of the block for a plane.
    fn plane_quant(&self, plane: usize) -> (u32, u32) {
        let h = &self.h;
        let (dd, ad) = match plane {
            0 => (h.delta_q_y_dc, 0),
            1 => (h.delta_q_u_dc, h.delta_q_u_ac),
            _ => (h.delta_q_v_dc, h.delta_q_v_ac),
        };
        let (dc, ac) = match self.bd {
            8 => (&DC_QLOOKUP_8, &AC_QLOOKUP_8),
            10 => (&DC_QLOOKUP_10, &AC_QLOOKUP_10),
            _ => (&DC_QLOOKUP_12, &AC_QLOOKUP_12),
        };
        let q = self.b.qidx;
        (dc[(q + dd).clamp(0, 255) as usize] as u32, ac[(q + ad).clamp(0, 255) as usize] as u32)
    }
}

/// The `n`th palette index, counted from 0, that is not in `first` (at most 3 distinct ones).
fn nth_other_color(first: &[u8], n: u8) -> u8 {
    (0..8).filter(|c| !first.contains(c)).nth(n as usize).unwrap_or(0)
}

fn ceil_log2(x: i32) -> u32 {
    if x < 2 {
        0
    } else {
        32 - (x as u32 - 1).leading_zeros()
    }
}

fn neg_deinterleave(diff: i32, r: i32, max: i32) -> i32 {
    if r == 0 {
        return diff;
    }
    if r >= max - 1 {
        return max - diff - 1;
    }
    if 2 * r < max {
        if diff <= 2 * r {
            return if diff & 1 == 1 { r + ((diff + 1) >> 1) } else { r - (diff >> 1) };
        }
        return diff;
    }
    if diff <= 2 * (max - r - 1) {
        return if diff & 1 == 1 { r + ((diff + 1) >> 1) } else { r - (diff >> 1) };
    }
    max - (diff + 1)
}

/// Zero-bounds-check `get_coeff_base_ctx` over the 4-px zero-bordered 36x36 `levels` grid.
#[inline(always)]
fn base_ctx_padded(levels: &[u8; LVL_STRIDE * LVL_STRIDE], ctx_off: &[[i8; 5]; 5], class: u8, row: usize, col: usize, idx: usize) -> usize {
    if class == 0 {
        let mag = levels[idx + 1].min(3)
            + levels[idx + LVL_STRIDE].min(3)
            + levels[idx + LVL_STRIDE + 1].min(3)
            + levels[idx + 2].min(3)
            + levels[idx + 2 * LVL_STRIDE].min(3);
        let ctx = ((mag + 1) >> 1).min(4) as usize;
        if row == 0 && col == 0 {
            0
        } else {
            ctx + ctx_off[row.min(4)][col.min(4)] as usize
        }
    } else if class == 1 {
        let mag = levels[idx + 1].min(3)
            + levels[idx + LVL_STRIDE].min(3)
            + levels[idx + 2].min(3)
            + levels[idx + 3].min(3)
            + levels[idx + 4].min(3);
        let ctx = ((mag + 1) >> 1).min(4) as usize;
        ctx + COEFF_BASE_POS_CTX_OFFSET[col.min(2)]
    } else {
        let mag = levels[idx + 1].min(3)
            + levels[idx + LVL_STRIDE].min(3)
            + levels[idx + 2 * LVL_STRIDE].min(3)
            + levels[idx + 3 * LVL_STRIDE].min(3)
            + levels[idx + 4 * LVL_STRIDE].min(3);
        let ctx = ((mag + 1) >> 1).min(4) as usize;
        ctx + COEFF_BASE_POS_CTX_OFFSET[row.min(2)]
    }
}

/// Zero-bounds-check `get_br_ctx` over the 4-px zero-bordered 36x36 `levels` grid.
/// Entries in `levels` are in `0..=15`, so `.min(15)` is implicit.
#[inline(always)]
fn br_ctx_padded(levels: &[u8; LVL_STRIDE * LVL_STRIDE], class: u8, row: usize, col: usize, idx: usize) -> usize {
    let mag = match class {
        0 => levels[idx + 1] + levels[idx + LVL_STRIDE] + levels[idx + LVL_STRIDE + 1],
        1 => levels[idx + 1] + levels[idx + LVL_STRIDE] + levels[idx + 2],
        _ => levels[idx + 1] + levels[idx + LVL_STRIDE] + levels[idx + 2 * LVL_STRIDE],
    };
    let mag = ((mag + 1) >> 1).min(6) as usize;
    if row == 0 && col == 0 {
        return mag;
    }
    let near = match class {
        0 => row < 2 && col < 2,
        1 => col == 0,
        _ => row == 0,
    };
    mag + if near { 7 } else { 14 }
}

/// The coefficient context of a non-final coefficient (get_coeff_base_ctx).
#[inline]
pub(crate) fn base_ctx(q: &[u32], tx: usize, class: u8, bwl: usize, txh: usize, pos: usize) -> usize {
    let row = pos >> bwl;
    let col = pos - (row << bwl);
    let mut mag = 0;
    for &(dr, dc) in &SIG_REF_DIFF_OFFSET[class as usize] {
        let (rr, cc) = (row + dr, col + dc);
        if rr < txh && cc < 1 << bwl {
            mag += q[(rr << bwl) + cc].min(3);
        }
    }
    let ctx = ((mag + 1) >> 1).min(4) as usize;
    match class {
        0 => {
            if row == 0 && col == 0 {
                0
            } else {
                ctx + COEFF_BASE_CTX_OFFSET[tx][row.min(4)][col.min(4)] as usize
            }
        }
        2 => ctx + COEFF_BASE_POS_CTX_OFFSET[row.min(2)],
        _ => ctx + COEFF_BASE_POS_CTX_OFFSET[col.min(2)],
    }
}

/// The context of the coefficient's base range symbols (get_br_ctx).
#[inline]
pub(crate) fn br_ctx(q: &[u32], class: u8, bwl: usize, txh: usize, pos: usize) -> usize {
    let row = pos >> bwl;
    let col = pos - (row << bwl);
    let mut mag = 0;
    for &(dr, dc) in &MAG_REF_OFFSET[class as usize] {
        let (rr, cc) = (row + dr, col + dc);
        if rr < txh && cc < 1 << bwl {
            mag += q[(rr << bwl) + cc].min(15);
        }
    }
    let mag = ((mag + 1) >> 1).min(6) as usize;
    if pos == 0 {
        return mag;
    }
    let near = match class {
        0 => row < 2 && col < 2,
        1 => col == 0,
        _ => row == 0,
    };
    mag + if near { 7 } else { 14 }
}

/// get_scan.
pub(crate) fn scan_for(tx: usize, tt: u8) -> &'static [u16] {
    if tx == TX_16X64 {
        return &DEFAULT_16X32;
    }
    if tx == TX_64X16 {
        return &DEFAULT_32X16;
    }
    if TX_SIZE_SQR_UP[tx] == TX_64X64 {
        return &DEFAULT_32X32;
    }
    let kind = if tt == IDTX { 0 } else { tx_class(tt) };
    // kind 0 default, 1 (horizontal class) column scan, 2 (vertical class) row scan
    match (tx, kind) {
        (0, 0) => &DEFAULT_4X4,
        (0, 1) => &MCOL_4X4,
        (0, _) => &MROW_4X4,
        (1, 0) => &DEFAULT_8X8,
        (1, 1) => &MCOL_8X8,
        (1, _) => &MROW_8X8,
        (2, 0) => &DEFAULT_16X16,
        (2, 1) => &MCOL_16X16,
        (2, _) => &MROW_16X16,
        (3, 0) => &DEFAULT_32X32,
        (3, 1) => &MCOL_32X32,
        (3, _) => &MROW_32X32,
        (5, 0) => &DEFAULT_4X8,
        (5, 1) => &MCOL_4X8,
        (5, _) => &MROW_4X8,
        (6, 0) => &DEFAULT_8X4,
        (6, 1) => &MCOL_8X4,
        (6, _) => &MROW_8X4,
        (7, 0) => &DEFAULT_8X16,
        (7, 1) => &MCOL_8X16,
        (7, _) => &MROW_8X16,
        (8, 0) => &DEFAULT_16X8,
        (8, 1) => &MCOL_16X8,
        (8, _) => &MROW_16X8,
        (9, 0) => &DEFAULT_16X32,
        (9, 1) => &MCOL_16X32,
        (9, _) => &MROW_16X32,
        (10, 0) => &DEFAULT_32X16,
        (10, 1) => &MCOL_32X16,
        (10, _) => &MROW_32X16,
        (13, 0) => &DEFAULT_4X16,
        (13, 1) => &MCOL_4X16,
        (13, _) => &MROW_4X16,
        (14, 0) => &DEFAULT_16X4,
        (14, 1) => &MCOL_16X4,
        (14, _) => &MROW_16X4,
        (15, 0) => &DEFAULT_8X32,
        (15, 1) => &MCOL_8X32,
        (15, _) => &MROW_8X32,
        (16, 0) => &DEFAULT_32X8,
        (16, 1) => &MCOL_32X8,
        _ => &MROW_32X8,
    }
}

#[cfg(test)]
mod tests {
    use super::{paste, split_grid};

    /// A 7x5 grid split into 2x3 uneven rectangles, each filled from its own window: every
    /// element lands once, in its own rectangle.
    #[test]
    fn tile_rectangles_cover_the_grid_once() {
        let (stride, rows, cols) = (7, [0, 2, 5], [0, 3, 4, 7]);
        let mut grid = vec![0u16; stride * 5];
        for (t, mut part) in split_grid(&mut grid, stride, &rows, &cols).into_iter().enumerate() {
            let (tr, tc) = (t / 3, t % 3);
            let (h, w) = (rows[tr + 1] - rows[tr], cols[tc + 1] - cols[tc]);
            assert_eq!(part.len(), h, "tile {t}");
            assert!(part.iter().all(|r| r.len() == w), "tile {t}");
            let window: Vec<u16> = (0..h * w).map(|i| (100 * t + i) as u16 + 1).collect();
            paste(&mut part, &window, w);
        }
        for y in 0..5 {
            for x in 0..stride {
                let tr = (y >= 2) as usize;
                let tc = if x < 3 { 0 } else if x < 4 { 1 } else { 2 };
                let t = tr * 3 + tc;
                let i = (y - rows[tr]) * (cols[tc + 1] - cols[tc]) + x - cols[tc];
                assert_eq!(grid[y * stride + x], (100 * t + i) as u16 + 1, "({x}, {y})");
            }
        }
    }
}
