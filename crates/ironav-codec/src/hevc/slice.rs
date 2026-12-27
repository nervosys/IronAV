//! Slice segment data: the coding tree syntax (ITU-T H.265 7.3.8) with intra reconstruction.

use super::cabac::{Cabac, MAX_CONTEXTS};
use super::filter::RowFilter;
use super::frame::*;
use super::intra;
use super::ps::{Pps, ScalingList, SliceHeader, SliceType, Sps};
use super::tables::*;
use super::transform::{self, ScalingFactors};
use crate::h264::bits::BitReader;
use ironav_core::{Error, Result};
use std::sync::OnceLock;

pub(super) fn bad(msg: &str) -> Error {
    Error::invalid_input(format!("HEVC: {msg}"))
}

pub const MODE_INTRA: u8 = 1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartMode {
    P2Nx2N,
    P2NxN,
    PNx2N,
    PNxN,
    P2NxnU,
    P2NxnD,
    PnLx2N,
    PnRx2N,
}

/// Scan orders: `scan(log2_block, scan_idx)` lists (x, y) positions of a `1 << log2_block` square.
pub struct Scans {
    t: [[Vec<(u8, u8)>; 3]; 4],
    indices: [[[u8; 64]; 3]; 4],
    /// Pre-scanned 4x4 significant_coeff_flag context increments indexed by
    /// `[kind (0..4 = prev_csbf, 4 = 4x4)][scan_idx][pos]`.
    sig_ctx: [[[u8; 16]; 3]; 5],
}

impl Scans {
    fn build() -> Self {
        let diag = |n: usize| -> Vec<(u8, u8)> {
            match n {
                1 => vec![(0, 0)],
                2 => (0..4).map(|i| (DIAG_SCAN2X2_X[i], DIAG_SCAN2X2_Y[i])).collect(),
                4 => (0..16).map(|i| (DIAG_SCAN4X4_X[i], DIAG_SCAN4X4_Y[i])).collect(),
                _ => (0..64).map(|i| (DIAG_SCAN8X8_X[i], DIAG_SCAN8X8_Y[i])).collect(),
            }
        };
        let horiz = |n: usize| -> Vec<(u8, u8)> { (0..n * n).map(|i| ((i % n) as u8, (i / n) as u8)).collect() };
        let vert = |n: usize| -> Vec<(u8, u8)> { (0..n * n).map(|i| ((i / n) as u8, (i % n) as u8)).collect() };
        let t = std::array::from_fn(|l| {
            let n = 1usize << l;
            [diag(n), horiz(n), vert(n)]
        });
        let indices = std::array::from_fn(|log2| {
            std::array::from_fn(|scan| {
                let mut indices = [0; 64];
                for (i, &(x, y)) in t[log2][scan].iter().enumerate() {
                    indices[(usize::from(y) << log2) + usize::from(x)] = i as u8;
                }
                indices
            })
        });
        let sig_ctx = std::array::from_fn(|kind| {
            let map = if kind == 4 { &CTX_IDX_MAP_4X4 } else { &SIG_NEIGHBOUR_CONTEXT[kind] };
            std::array::from_fn(|scan| {
                let mut out = [0u8; 16];
                for (pos, &(xp, yp)) in t[2][scan].iter().enumerate() {
                    out[pos] = map[usize::from(yp * 4 + xp)];
                }
                out
            })
        });
        Scans { t, indices, sig_ctx }
    }

    pub fn get() -> &'static Scans {
        static S: OnceLock<Scans> = OnceLock::new();
        S.get_or_init(Scans::build)
    }

    pub fn scan(&self, log2_block: u32, idx: usize) -> &[(u8, u8)] {
        &self.t[log2_block as usize][idx]
    }

    fn index(&self, log2_block: u32, scan: usize, x: usize, y: usize) -> usize {
        usize::from(self.indices[log2_block as usize][scan][(y << log2_block) + x])
    }
}

/// State that outlives one slice segment: dependent segments continue from it.
#[derive(Default)]
pub struct Carry {
    pub end_ctx: Option<[u8; MAX_CONTEXTS]>,
    pub wpp_ctx: Option<[u8; MAX_CONTEXTS]>,
    pub last_qp_y: i32,
}

pub struct SliceCtx<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub hdr: &'a SliceHeader,
    pub geo: &'a Geometry,
    pub scaling: Option<&'a ScalingFactors>,
    pub slice_idx: u16,
    pub slice_addr_rs: i32,
    pub refs: &'a [Vec<super::RefPic>; 2],
    pub poc: i32,
}

/// The effective scaling list of a picture (7.4.5).
pub fn active_scaling_list<'a>(sps: &'a Sps, pps: &'a Pps) -> Option<ScalingList> {
    if !sps.scaling_list_enabled {
        return None;
    }
    Some(pps.scaling_list.clone().or_else(|| sps.scaling_list.clone()).unwrap_or_else(ScalingList::default_lists))
}

pub struct Dec<'a> {
    pub(super) sps: &'a Sps,
    pub(super) pps: &'a Pps,
    pub(super) hdr: &'a SliceHeader,
    pub(super) geo: &'a Geometry,
    pub(super) scaling: Option<&'a ScalingFactors>,
    pub(super) slice_idx: u16,
    pub(super) slice_addr_rs: i32,
    pub(super) refs: &'a [Vec<super::RefPic>; 2],
    pub(super) poc: i32,
    pub(super) cab: Cabac<'a>,
    pub(super) pic: &'a mut CurPic,
    /// When row-following loop filters are active, slice decoding writes reconstructed samples
    /// directly into the shared picture's unpublished rows through `follow` instead of `pic.frame.planes`.
    pub(super) follow: Option<&'a mut RowFilter>,
    scans: &'static Scans,
    init: &'static [u8; HEVC_CONTEXTS],
    slice_qp: i32,
    // quantisation group state
    qp_y: i32,
    last_qp_y: i32,
    qp_y_pred: i32,
    is_cu_qp_delta_coded: bool,
    cu_qp_delta_val: i32,
    // current coding unit
    cu_bypass: bool,
    pub(super) cu_pred_mode: u8,
    pub(super) part_mode: PartMode,
    /// The chroma prediction mode of the transform unit being decoded.
    chroma_mode: u32,
    /// The chroma prediction modes of the coding unit: one per prediction block in 4:4:4, else one.
    chroma_modes: [u32; 4],
    max_trafo_depth: u32,
    intra_split: bool,
    ctb_x: usize,
    ctb_y: usize,
    coef: Vec<i16>,
    pub(super) mc: super::inter::McScratch,
    pub(super) bd_y: u32,
    pub(super) bd_c: u32,
    /// Native 8-bit `u8` decoding directly into `RowFilter`'s `SharedFrame::planes8`.
    pub(super) use_u8: bool,
    /// Hoisted once per slice to eliminate per-block CPUID checks in MC/intra/ITX.
    pub(super) has_avx2: bool,
    /// Per-reference published row high-water cache (eliminates repeated atomic loads).
    pub(super) ref_done: [[usize; 16]; 2],
}

const CTX_IDX_MAP_4X4: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 0];

/// Significant coefficient context contributions within a group, in raster order.
const SIG_NEIGHBOUR_CONTEXT: [[u8; 16]; 4] = [
    [2, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], // neither neighbour is coded
    [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], // right
    [2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0], // below
    [2; 16],
];

impl<'a> Dec<'a> {
    pub fn new(ctx: &SliceCtx<'a>, pic: &'a mut CurPic, rbsp: &'a [u8], carry: &Carry) -> Result<Self> {
        let hdr = ctx.hdr;
        let init_type = match hdr.slice_type {
            SliceType::I => 0,
            SliceType::P => {
                if hdr.cabac_init {
                    2
                } else {
                    1
                }
            }
            SliceType::B => {
                if hdr.cabac_init {
                    1
                } else {
                    2
                }
            }
        };
        let slice_qp = ctx.pps.init_qp + hdr.qp_delta;
        let qp_bd = 6 * (ctx.sps.bit_depth_luma as i32 - 8);
        if slice_qp < -qp_bd || slice_qp > 51 {
            return Err(bad("slice QP is out of range"));
        }
        let init: &'static [u8; HEVC_CONTEXTS] = &INIT_VALUES[init_type];
        let mut cab = Cabac::new(rbsp, hdr.data_offset, init, slice_qp);
        let mut last_qp_y = slice_qp;
        if hdr.dependent {
            if let Some(c) = &carry.end_ctx {
                cab.set_contexts(c);
            }
            last_qp_y = carry.last_qp_y;
        }
        let mut coef = std::mem::take(&mut pic.coef);
        if coef.len() < 32 * 32 {
            coef.resize(32 * 32, 0);
        }
        let mut mc = std::mem::take(&mut pic.mc);
        mc.ensure();
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;
        Ok(Dec {
            sps: ctx.sps,
            pps: ctx.pps,
            hdr,
            geo: ctx.geo,
            scaling: ctx.scaling,
            slice_idx: ctx.slice_idx,
            slice_addr_rs: ctx.slice_addr_rs,
            refs: ctx.refs,
            poc: ctx.poc,
            cab,
            pic,
            follow: None,
            scans: Scans::get(),
            init,
            slice_qp,
            qp_y: slice_qp,
            last_qp_y,
            qp_y_pred: slice_qp,
            is_cu_qp_delta_coded: false,
            cu_qp_delta_val: 0,
            cu_bypass: false,
            cu_pred_mode: MODE_INTRA,
            part_mode: PartMode::P2Nx2N,
            chroma_mode: 1,
            chroma_modes: [1; 4],
            max_trafo_depth: 0,
            intra_split: false,
            ctb_x: 0,
            ctb_y: 0,
            coef,
            mc,
            bd_y: ctx.sps.bit_depth_luma,
            bd_c: ctx.sps.bit_depth_chroma,
            use_u8: false,
            has_avx2,
            ref_done: [[0; 16]; 2],
        })
    }

    /// Has `follow` receive reconstructed samples directly and filter each CTB row as it completes.
    pub(super) fn with_row_filter(mut self, rf: &'a mut RowFilter) -> Self {
        self.use_u8 = self.bd_y == 8 && self.bd_c == 8 && rf.is_u8();
        self.follow = Some(rf);
        self
    }

    fn grey_ctb(&mut self, rs: usize) {
        let sps = self.sps;
        if let Some(rf) = self.follow.as_mut() {
            rf.grey_ctb(sps, rs);
            self.pic.clear_ctb_pred_mode(sps, rs);
        } else {
            self.pic.grey_ctb(sps, rs);
        }
    }

    #[inline]
    pub(super) fn i4(&self, x: usize, y: usize) -> usize {
        (y >> 2) * self.pic.w4 + (x >> 2)
    }

    /// Z-scan order availability of the block at (`xn`, `yn`) for the block at (`xc`, `yc`) (6.4.1).
    #[inline]
    pub(super) fn avail(&self, xc: usize, yc: usize, xn: i32, yn: i32) -> bool {
        self.geo.avail(self.sps, &self.pic.ctb_slice_addr, self.slice_addr_rs, (xc, yc), (xn, yn))
    }

    #[inline(always)]
    fn fill4<T: Copy>(v: &mut [T], w4: usize, x: usize, y: usize, w: usize, h: usize, val: T) {
        #[inline(always)]
        fn rows<T: Copy, const N: usize>(v: &mut [T], w4: usize, x4: usize, y0: usize, y1: usize, val: T) {
            let fill = [val; N];
            for yy in y0..y1 {
                let d: &mut [T; N] = (&mut v[yy * w4 + x4..yy * w4 + x4 + N]).try_into().expect("in bounds");
                *d = fill;
            }
        }
        let (x4, y0, y1) = (x >> 2, y >> 2, (y + h) >> 2);
        match w >> 2 {
            1 => rows::<T, 1>(v, w4, x4, y0, y1, val),
            2 => rows::<T, 2>(v, w4, x4, y0, y1, val),
            4 => rows::<T, 4>(v, w4, x4, y0, y1, val),
            8 => rows::<T, 8>(v, w4, x4, y0, y1, val),
            16 => rows::<T, 16>(v, w4, x4, y0, y1, val),
            n => {
                for yy in y0..y1 {
                    v[yy * w4 + x4..yy * w4 + x4 + n].fill(val);
                }
            }
        }
    }

    // ---------------------------------------------------------------- slice data loop

    pub fn run(&mut self, carry: &mut Carry) -> Result<()> {
        let sps = self.sps;
        let pps = self.pps;
        let nctb = sps.ctb_w * sps.ctb_h;
        let mut ts = self.geo.rs_to_ts[self.hdr.segment_address];
        let first_ts = ts;
        loop {
            let rs = self.geo.ts_to_rs[ts];
            self.ctb_x = rs % sps.ctb_w;
            self.ctb_y = rs / sps.ctb_w;
            if let Some(rf) = self.follow.as_mut() {
                if self.ctb_y < rf.decoded_rows() {
                    return Err(bad("slice segment address moved backwards past published rows"));
                }
                if self.ctb_y > rf.decoded_rows() {
                    rf.rows_decoded(self.pic, sps, pps, self.geo, self.ctb_y);
                }
            }
            let tile = self.geo.tile_id[ts];
            let tile_start = ts == 0 || self.geo.tile_id[ts - 1] != tile;
            let row_start_in_tile = pps.entropy_sync && (self.ctb_x == 0 || self.geo.tile_id[self.geo.rs_to_ts[rs - 1]] != tile);
            self.pic.ctb_slice_addr[rs] = self.slice_addr_rs;
            self.pic.ctb_slice_idx[rs] = self.slice_idx;
            if tile_start && (ts != first_ts || self.hdr.dependent) {
                self.cab.init_contexts(self.init, self.slice_qp);
                self.last_qp_y = self.slice_qp;
            } else if row_start_in_tile {
                // wavefront: continue from the contexts after the second CTB of the row above, when it exists
                let (x0, y0) = (self.ctb_x << sps.log2_ctb, self.ctb_y << sps.log2_ctb);
                let ctb = 1i32 << sps.log2_ctb;
                // (9.3.1: this comes before a dependent slice segment's carrying on from the one
                // before it, so a row start with no CTB above right, as in a picture one CTB wide,
                // starts from the initial contexts)
                match carry.wpp_ctx {
                    Some(c) if self.avail(x0, y0, x0 as i32 + ctb, y0 as i32 - ctb) => self.cab.set_contexts(&c),
                    _ => self.cab.init_contexts(self.init, self.slice_qp),
                }
                self.last_qp_y = self.slice_qp;
            }
            if self.hdr.sao_luma || self.hdr.sao_chroma {
                if let Err(e) = self.parse_sao(rs) {
                    self.grey_ctb(rs);
                    return Err(e);
                }
            }
            let (x0, y0) = (self.ctb_x << sps.log2_ctb, self.ctb_y << sps.log2_ctb);
            // In row-following mode, `CurPic::reusing_with_planes` skips whole-picture zeroing of
            // `edges`/`nz`; clear just this CTB (256 B) right here while hot in L1 cache.
            if self.follow.is_some() {
                self.pic.clear_ctb_edges_nz(sps, rs);
            }
            // Every completed CTB overwrites all of its luma and chroma samples (via inter, intra
            // or PCM coding units). Grey the CTB only if decoding fails part-way through, so stale
            // samples from a reused buffer cannot leak into damaged pictures.
            if let Err(e) = self.coding_quadtree(x0, y0, sps.log2_ctb, 0) {
                self.grey_ctb(rs);
                return Err(e);
            }
            self.pic.ctbs_done += 1;
            if self.ctb_x + 1 == sps.ctb_w {
                if let Some(rf) = self.follow.as_mut() {
                    rf.rows_decoded(self.pic, sps, pps, self.geo, self.ctb_y + 1);
                }
            }
            let end = self.cab.terminate() == 1;
            if pps.entropy_sync && (self.ctb_x == 1 || (self.ctb_x > 1 && self.geo.tile_id[self.geo.rs_to_ts[rs - 2]] != tile && self.geo.tile_id[self.geo.rs_to_ts[rs - 1]] == tile)) {
                carry.wpp_ctx = Some(self.cab.contexts());
            }
            ts += 1;
            if end {
                break;
            }
            if ts >= nctb {
                return Err(bad("slice data runs past the end of the picture"));
            }
            let nrs = self.geo.ts_to_rs[ts];
            let new_tile = self.geo.tile_id[ts] != tile;
            let new_row = pps.entropy_sync && (nrs.is_multiple_of(sps.ctb_w) || new_tile);
            if (pps.tiles && new_tile) || new_row {
                if self.cab.terminate() != 1 {
                    return Err(bad("missing end_of_subset_one_bit"));
                }
                let next = self.cab.pcm_byte_pos();
                self.cab.restart_at(next);
            }
        }
        carry.end_ctx = Some(self.cab.contexts());
        carry.last_qp_y = self.last_qp_y;
        Ok(())
    }

    // ---------------------------------------------------------------- SAO

    fn parse_sao(&mut self, rs: usize) -> Result<()> {
        let sps = self.sps;
        let (rx, ry) = (self.ctb_x, self.ctb_y);
        let g = self.geo;
        let tile = g.tile_id[g.rs_to_ts[rs]];
        let mut merge_left = false;
        let mut merge_up = false;
        if rx > 0 {
            let left_in_slice = rs as i32 > self.slice_addr_rs && self.pic.ctb_slice_addr[rs - 1] == self.slice_addr_rs;
            let left_in_tile = g.tile_id[g.rs_to_ts[rs - 1]] == tile;
            if left_in_slice && left_in_tile {
                merge_left = self.cab.decision(SAO_MERGE_FLAG_OFFSET) == 1;
            }
        }
        if ry > 0 && !merge_left {
            let up = rs - sps.ctb_w;
            let up_in_slice = up as i32 >= self.slice_addr_rs && self.pic.ctb_slice_addr[up] == self.slice_addr_rs;
            let up_in_tile = g.tile_id[g.rs_to_ts[up]] == tile;
            if up_in_slice && up_in_tile {
                merge_up = self.cab.decision(SAO_MERGE_FLAG_OFFSET) == 1;
            }
        }
        if merge_left {
            self.pic.sao[rs] = self.pic.sao[rs - 1];
            return Ok(());
        }
        if merge_up {
            self.pic.sao[rs] = self.pic.sao[rs - sps.ctb_w];
            return Ok(());
        }
        let mut s = Sao::default();
        let ncomp = if sps.chroma_format_idc != 0 { 3 } else { 1 };
        for c in 0..ncomp {
            if (c == 0 && !self.hdr.sao_luma) || (c > 0 && !self.hdr.sao_chroma) {
                continue;
            }
            if c == 0 || c == 1 {
                s.kind[c] = if self.cab.decision(SAO_TYPE_IDX_OFFSET) == 0 { 0 } else { 1 + self.cab.bypass() as u8 };
            } else {
                s.kind[2] = s.kind[1];
            }
            if s.kind[c] == 0 {
                continue;
            }
            let bd = if c == 0 { self.bd_y } else { self.bd_c };
            let cmax = (1u32 << (bd.min(10) - 5)) - 1;
            let mut abs = [0i16; 4];
            for a in abs.iter_mut() {
                let mut v = 0;
                while v < cmax && self.cab.bypass() == 1 {
                    v += 1;
                }
                *a = v as i16;
            }
            if s.kind[c] == 1 {
                for a in abs.iter_mut() {
                    if *a != 0 && self.cab.bypass() == 1 {
                        *a = -*a;
                    }
                }
                s.band_pos[c] = self.cab.bypass_bits(5) as u8;
            } else {
                if c == 0 || c == 1 {
                    s.eo_class[c] = self.cab.bypass_bits(2) as u8;
                } else {
                    s.eo_class[2] = s.eo_class[1];
                }
                abs[2] = -abs[2];
                abs[3] = -abs[3];
            }
            s.offset[c] = abs;
        }
        self.pic.sao[rs] = s;
        Ok(())
    }

    // ---------------------------------------------------------------- coding quadtree

    fn coding_quadtree(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<()> {
        let sps = self.sps;
        let size = 1usize << log2;
        let split = if x0 + size <= sps.width && y0 + size <= sps.height && log2 > sps.log2_min_cb {
            let mut inc = 0;
            if self.avail(x0, y0, x0 as i32 - 1, y0 as i32) && self.pic.ct_depth[self.i4(x0 - 1, y0)] as u32 > depth {
                inc += 1;
            }
            if self.avail(x0, y0, x0 as i32, y0 as i32 - 1) && self.pic.ct_depth[self.i4(x0, y0 - 1)] as u32 > depth {
                inc += 1;
            }
            self.cab.decision(SPLIT_CODING_UNIT_FLAG_OFFSET + inc) == 1
        } else {
            log2 > sps.log2_min_cb
        };
        if self.pps.cu_qp_delta_enabled && log2 >= sps.log2_ctb - self.pps.diff_cu_qp_delta_depth {
            self.is_cu_qp_delta_coded = false;
            self.cu_qp_delta_val = 0;
            self.start_quant_group(x0, y0);
        }
        if split {
            let h = size / 2;
            for (dx, dy) in [(0, 0), (h, 0), (0, h), (h, h)] {
                if x0 + dx < sps.width && y0 + dy < sps.height {
                    self.coding_quadtree(x0 + dx, y0 + dy, log2 - 1, depth + 1)?;
                }
            }
            Ok(())
        } else {
            self.coding_unit(x0, y0, log2, depth)
        }
    }

    /// QP prediction for a new quantisation group (8.6.1).
    fn start_quant_group(&mut self, xq: usize, yq: usize) {
        let prev = self.last_qp_y;
        let l = self.sps.log2_ctb;
        let same_ctb = |x: usize, y: usize| (x >> l) == (xq >> l) && (y >> l) == (yq >> l);
        let a = if xq > 0 && self.avail(xq, yq, xq as i32 - 1, yq as i32) && same_ctb(xq - 1, yq) { self.pic.qp[self.i4(xq - 1, yq)] as i32 } else { prev };
        let b = if yq > 0 && self.avail(xq, yq, xq as i32, yq as i32 - 1) && same_ctb(xq, yq - 1) { self.pic.qp[self.i4(xq, yq - 1)] as i32 } else { prev };
        self.qp_y_pred = (a + b + 1) >> 1;
        self.qp_y = self.qp_y_pred;
    }

    fn update_qp(&mut self) {
        if self.cu_qp_delta_val == 0 {
            self.qp_y = self.qp_y_pred;
            return;
        }
        let off = 6 * (self.bd_y as i32 - 8);
        self.qp_y = ((self.qp_y_pred + self.cu_qp_delta_val + 52 + 2 * off) % (52 + off)) - off;
    }

    // ---------------------------------------------------------------- coding unit

    fn coding_unit(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<()> {
        let sps = self.sps;
        let size = 1usize << log2;
        let w4 = self.pic.w4;
        if !self.pps.cu_qp_delta_enabled {
            self.qp_y = self.slice_qp;
            self.qp_y_pred = self.slice_qp;
        }
        self.cu_bypass = self.pps.transquant_bypass && self.cab.decision(CU_TRANSQUANT_BYPASS_FLAG_OFFSET) == 1;
        let mut skip = false;
        if self.hdr.slice_type != SliceType::I {
            let mut inc = 0;
            if self.avail(x0, y0, x0 as i32 - 1, y0 as i32) && self.pic.skip[self.i4(x0 - 1, y0)] != 0 {
                inc += 1;
            }
            if self.avail(x0, y0, x0 as i32, y0 as i32 - 1) && self.pic.skip[self.i4(x0, y0 - 1)] != 0 {
                inc += 1;
            }
            skip = self.cab.decision(SKIP_FLAG_OFFSET + inc) == 1;
        }
        Self::fill4(&mut self.pic.skip, w4, x0, y0, size, size, skip as u8);
        Self::fill4(&mut self.pic.ct_depth, w4, x0, y0, size, size, depth as u8);
        if self.pps.transquant_bypass || self.sps.pcm {
            Self::fill4(&mut self.pic.nofilter, w4, x0, y0, size, size, self.cu_bypass as u8);
            if self.cu_bypass {
                self.pic.nofilter_dirty = true;
            }
        }
        self.mark_edges(x0, y0, size, size, EDGE_TU_V | EDGE_TU_H);
        self.part_mode = PartMode::P2Nx2N;
        self.intra_split = false;
        let mut pcm = false;
        let mut merge_2nx2n = false;
        let mut rqt_root_cbf = true;
        if skip {
            self.cu_pred_mode = PRED_INTER;
            Self::fill4(&mut self.pic.pred_mode, w4, x0, y0, size, size, PRED_INTER);
            self.prediction_unit(x0, y0, size, size, x0, y0, size, 0, true)?;
            rqt_root_cbf = false;
        } else {
            self.cu_pred_mode = if self.hdr.slice_type != SliceType::I && self.cab.decision(PRED_MODE_FLAG_OFFSET) == 0 { PRED_INTER } else { PRED_INTRA };
            Self::fill4(&mut self.pic.pred_mode, w4, x0, y0, size, size, self.cu_pred_mode);
            if self.cu_pred_mode != PRED_INTRA || log2 == sps.log2_min_cb {
                self.part_mode = self.parse_part_mode(log2)?;
            }
            if self.cu_pred_mode == PRED_INTRA {
                self.intra_split = self.part_mode == PartMode::PNxN;
                if self.part_mode == PartMode::P2Nx2N && sps.pcm && log2 >= sps.log2_min_pcm_cb && log2 <= sps.log2_max_pcm_cb {
                    pcm = self.cab.terminate() == 1;
                }
                if pcm {
                    self.pcm_samples(x0, y0, log2)?;
                } else {
                    self.parse_intra_modes(x0, y0, size)?;
                }
            } else {
                merge_2nx2n = self.parse_inter_pus(x0, y0, size)?;
            }
            if !pcm && self.cu_pred_mode != PRED_INTRA && !(self.part_mode == PartMode::P2Nx2N && merge_2nx2n) {
                rqt_root_cbf = self.cab.decision(NO_RESIDUAL_DATA_FLAG_OFFSET) == 1;
            }
        }
        if pcm {
            Self::fill4(&mut self.pic.ipm, w4, x0, y0, size, size, 1);
            if sps.pcm_loop_filter_disabled {
                Self::fill4(&mut self.pic.nofilter, w4, x0, y0, size, size, 1);
                self.pic.nofilter_dirty = true;
            }
        } else if rqt_root_cbf {
            self.max_trafo_depth = if self.cu_pred_mode == PRED_INTRA { sps.max_th_depth_intra + self.intra_split as u32 } else { sps.max_th_depth_inter };
            self.transform_tree(x0, y0, x0, y0, log2, 0, 0, [true, true], [false, false])?;
        }
        self.update_qp();
        Self::fill4(&mut self.pic.qp, w4, x0, y0, size, size, self.qp_y as i8);
        self.last_qp_y = self.qp_y;
        Ok(())
    }

    #[inline(always)]
    pub(super) fn mark_edges(&mut self, x0: usize, y0: usize, w: usize, h: usize, flags: u8) {
        let w4 = self.pic.w4;
        let (x4, y4, nw, nh) = (x0 >> 2, y0 >> 2, w >> 2, h >> 2);
        let edges = &mut self.pic.edges;
        // HEVC deblocking only filters edges on the 8-sample grid inside the picture.
        let v = flags & (EDGE_TU_V | EDGE_PU_V);
        if v != 0 && x4 >= 2 && (x4 & 1) == 0 {
            for yy in y4..y4 + nh {
                edges[yy * w4 + x4] |= v;
            }
        }
        let h_flag = flags & (EDGE_TU_H | EDGE_PU_H);
        if h_flag != 0 && y4 >= 2 && (y4 & 1) == 0 {
            for e in &mut edges[y4 * w4 + x4..y4 * w4 + x4 + nw] {
                *e |= h_flag;
            }
        }
    }

    fn parse_part_mode(&mut self, log2: u32) -> Result<PartMode> {
        use PartMode::*;
        if self.cab.decision(PART_MODE_OFFSET) == 1 {
            return Ok(P2Nx2N);
        }
        if self.cu_pred_mode == PRED_INTRA {
            return Ok(PNxN);
        }
        let sps = self.sps;
        if log2 == sps.log2_min_cb {
            if self.cab.decision(PART_MODE_OFFSET + 1) == 1 {
                return Ok(P2NxN);
            }
            if log2 == 3 {
                return Ok(PNx2N);
            }
            return Ok(if self.cab.decision(PART_MODE_OFFSET + 2) == 1 { PNx2N } else { PNxN });
        }
        if !sps.amp {
            return Ok(if self.cab.decision(PART_MODE_OFFSET + 1) == 1 { P2NxN } else { PNx2N });
        }
        let horizontal = self.cab.decision(PART_MODE_OFFSET + 1) == 1;
        if self.cab.decision(PART_MODE_OFFSET + 3) == 1 {
            return Ok(if horizontal { P2NxN } else { PNx2N });
        }
        let second = self.cab.bypass() == 1;
        Ok(match (horizontal, second) {
            (true, false) => P2NxnU,
            (true, true) => P2NxnD,
            (false, false) => PnLx2N,
            (false, true) => PnRx2N,
        })
    }

    // ---------------------------------------------------------------- intra modes and PCM

    fn parse_intra_modes(&mut self, x0: usize, y0: usize, size: usize) -> Result<()> {
        let nparts = if self.part_mode == PartMode::PNxN { 4 } else { 1 };
        let pb = if nparts == 4 { size / 2 } else { size };
        let mut prev_flag = [false; 4];
        for f in prev_flag.iter_mut().take(nparts) {
            *f = self.cab.decision(PREV_INTRA_LUMA_PRED_FLAG_OFFSET) == 1;
        }
        let w4 = self.pic.w4;
        let mut modes = [0u32; 4];
        for p in 0..nparts {
            let (xp, yp) = (x0 + (p & 1) * pb, y0 + (p >> 1) * pb);
            let (mpm_idx, rem) = if prev_flag[p] {
                let idx = if self.cab.bypass() == 0 { 0 } else { 1 + self.cab.bypass() };
                (idx, 0)
            } else {
                (0, self.cab.bypass_bits(5))
            };
            // candidate modes from the left and above neighbours
            let cand = |s: &Self, xn: i32, yn: i32, above: bool| -> u32 {
                if !s.avail(xp, yp, xn, yn) {
                    return 1;
                }
                let i = s.i4(xn as usize, yn as usize);
                if s.pic.pred_mode[i] != PRED_INTRA {
                    return 1;
                }
                if above && (yn as usize) < ((yp >> s.sps.log2_ctb) << s.sps.log2_ctb) {
                    return 1;
                }
                s.pic.ipm[i] as u32
            };
            let a = cand(self, xp as i32 - 1, yp as i32, false);
            let b = cand(self, xp as i32, yp as i32 - 1, true);
            let mut list = if a == b {
                if a < 2 {
                    [0, 1, 26]
                } else {
                    [a, 2 + ((a + 29) % 32), 2 + ((a - 2 + 1) % 32)]
                }
            } else {
                let c = if a != 0 && b != 0 {
                    0
                } else if a != 1 && b != 1 {
                    1
                } else {
                    26
                };
                [a, b, c]
            };
            let mode = if prev_flag[p] {
                list[mpm_idx as usize]
            } else {
                list.sort_unstable();
                let mut m = rem;
                for l in list {
                    if m >= l {
                        m += 1;
                    }
                }
                m
            };
            modes[p] = mode;
            Self::fill4(&mut self.pic.ipm, w4, xp, yp, pb, pb, mode as u8);
        }
        // intra_chroma_pred_mode: one per prediction block in 4:4:4, one per coding unit otherwise
        let chroma = self.sps.chroma_format_idc;
        for p in 0..if chroma == 3 { nparts } else { (chroma != 0) as usize } {
            let idc = if self.cab.decision(INTRA_CHROMA_PRED_MODE_OFFSET) == 0 { 4 } else { self.cab.bypass_bits(2) };
            let mode = if idc == 4 {
                modes[p]
            } else {
                let m = [0, 26, 10, 1][idc as usize];
                if m == modes[p] {
                    34
                } else {
                    m
                }
            };
            // 4:2:2 chroma is twice as tall as it is wide, so its angles are remapped (Table 8-3)
            self.chroma_modes[p] = if chroma == 2 { MODE_422[mode as usize] as u32 } else { mode };
        }
        Ok(())
    }

    fn pcm_samples(&mut self, x0: usize, y0: usize, log2: u32) -> Result<()> {
        let sps = self.sps;
        let start = self.cab.pcm_byte_pos();
        let data = self.cab.data();
        if start > data.len() {
            return Err(bad("PCM data is past the end of the slice"));
        }
        let mut r = BitReader::new(&data[start..]);
        let n = 1usize << log2;
        let (bl, bc) = (sps.pcm_bit_depth_luma, sps.pcm_bit_depth_chroma);
        if self.use_u8 {
            let (p, stride, row0) = plane8_mut_target(&mut self.follow, 0);
            for y in 0..n {
                for x in 0..n {
                    let v = r.bits(bl)? << (8 - bl);
                    p[(y0 + y - row0) * stride + x0 + x] = v as u8;
                }
            }
            if sps.chroma_format_idc != 0 {
                let (sx, sy) = sps.chroma_shift();
                let (cw, ch) = (n >> sx, n >> sy);
                for c in 1..3 {
                    let (p, stride, row0) = plane8_mut_target(&mut self.follow, c);
                    for y in 0..ch {
                        for x in 0..cw {
                            let v = r.bits(bc)? << (8 - bc);
                            p[((y0 >> sy) + y - row0) * stride + (x0 >> sx) + x] = v as u8;
                        }
                    }
                }
            }
            let used = r.pos().div_ceil(8);
            self.cab.restart_at(start + used);
            return Ok(());
        }
        {
            let (p, stride, row0) = plane_mut_target(&mut self.follow, self.pic, 0);
            for y in 0..n {
                for x in 0..n {
                    let v = r.bits(bl)? << (sps.bit_depth_luma - bl);
                    p[(y0 + y - row0) * stride + x0 + x] = v as u16;
                }
            }
        }
        if sps.chroma_format_idc != 0 {
            let (sx, sy) = sps.chroma_shift();
            let (cw, ch) = (n >> sx, n >> sy);
            for c in 1..3 {
                let (p, stride, row0) = plane_mut_target(&mut self.follow, self.pic, c);
                for y in 0..ch {
                    for x in 0..cw {
                        let v = r.bits(bc)? << (sps.bit_depth_chroma - bc);
                        p[((y0 >> sy) + y - row0) * stride + (x0 >> sx) + x] = v as u16;
                    }
                }
            }
        }
        let used = r.pos().div_ceil(8);
        self.cab.restart_at(start + used);
        Ok(())
    }

    // ---------------------------------------------------------------- transform tree

    #[allow(clippy::too_many_arguments)]
    fn transform_tree(&mut self, x0: usize, y0: usize, xb: usize, yb: usize, log2: u32, depth: u32, blk: usize, parent_cb: [bool; 2], parent_cr: [bool; 2]) -> Result<()> {
        let sps = self.sps;
        let chroma = sps.chroma_format_idc;
        if depth == 0 {
            self.chroma_mode = self.chroma_modes[0];
        } else if depth == 1 && self.intra_split && chroma == 3 {
            self.chroma_mode = self.chroma_modes[blk];
        }
        let split = if log2 <= sps.log2_max_tb && log2 > sps.log2_min_tb && depth < self.max_trafo_depth && !(self.intra_split && depth == 0) {
            self.cab.decision(SPLIT_TRANSFORM_FLAG_OFFSET + (5 - log2 as usize)) == 1
        } else {
            let inter_split = sps.max_th_depth_inter == 0 && self.cu_pred_mode == PRED_INTER && self.part_mode != PartMode::P2Nx2N && depth == 0;
            log2 > sps.log2_max_tb || (self.intra_split && depth == 0) || inter_split
        };
        let mut cbf_cb = [false; 2];
        let mut cbf_cr = [false; 2];
        if (log2 > 2 && chroma != 0) || chroma == 3 {
            // 4:2:2 chroma blocks are two squares, one above the other, each with its own flag
            let two = chroma == 2 && (!split || log2 == 3);
            for (cbf, parent) in [(&mut cbf_cb, parent_cb), (&mut cbf_cr, parent_cr)] {
                if depth == 0 || parent[0] {
                    cbf[0] = self.cab.decision(CBF_CB_CR_OFFSET + depth as usize) == 1;
                    if two {
                        cbf[1] = self.cab.decision(CBF_CB_CR_OFFSET + depth as usize) == 1;
                    }
                }
            }
        } else if chroma != 0 && log2 == 2 && depth > 0 {
            cbf_cb = parent_cb;
            cbf_cr = parent_cr;
        }
        if split {
            let h = 1usize << (log2 - 1);
            for (i, (dx, dy)) in [(0, 0), (h, 0), (0, h), (h, h)].into_iter().enumerate() {
                self.transform_tree(x0 + dx, y0 + dy, x0, y0, log2 - 1, depth + 1, i, cbf_cb, cbf_cr)?;
            }
            Ok(())
        } else {
            let any_chroma = cbf_cb[0] || cbf_cr[0] || cbf_cb[1] || cbf_cr[1];
            let cbf_luma = if self.cu_pred_mode == PRED_INTRA || depth != 0 || any_chroma { self.cab.decision(CBF_LUMA_OFFSET + if depth == 0 { 1 } else { 0 }) == 1 } else { true };
            self.transform_unit(x0, y0, xb, yb, log2, blk, cbf_luma, cbf_cb, cbf_cr)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_unit(&mut self, x0: usize, y0: usize, xb: usize, yb: usize, log2: u32, blk: usize, cbf_luma: bool, cbf_cb: [bool; 2], cbf_cr: [bool; 2]) -> Result<()> {
        let sps = self.sps;
        let n = 1usize << log2;
        let intra = self.cu_pred_mode == PRED_INTRA;
        let chroma = sps.chroma_format_idc != 0;
        self.mark_edges(x0, y0, n, n, EDGE_TU_V | EDGE_TU_H);
        let w4 = self.pic.w4;
        if cbf_luma {
            Self::fill4(&mut self.pic.nz, w4, x0, y0, n, n, 1);
        }
        let cbf_chroma = chroma && (cbf_cb[0] || cbf_cr[0] || cbf_cb[1] || cbf_cr[1]);
        if (cbf_luma || cbf_chroma) && self.pps.cu_qp_delta_enabled && !self.is_cu_qp_delta_coded {
            let mut v = 0;
            while v < 5 && self.cab.decision(CU_QP_DELTA_OFFSET + if v == 0 { 0 } else { 1 }) == 1 {
                v += 1;
            }
            if v == 5 {
                let mut k = 0;
                while self.cab.bypass() == 1 {
                    v += 1 << k;
                    k += 1;
                    if k > 30 {
                        return Err(bad("cu_qp_delta_abs is too long"));
                    }
                }
                if k > 0 {
                    v += self.cab.bypass_bits(k) as i32;
                }
            }
            if v != 0 && self.cab.bypass() == 1 {
                v = -v;
            }
            let off = 6 * (self.bd_y as i32 - 8);
            if v < -(26 + off / 2) || v > 25 + off / 2 {
                return Err(bad("CuQpDeltaVal is out of range"));
            }
            self.is_cu_qp_delta_coded = true;
            self.cu_qp_delta_val = v;
            self.update_qp();
        }
        // luma
        if intra {
            let mode = self.pic.ipm[self.i4(x0, y0)] as u32;
            self.intra_predict(0, x0, y0, log2, mode);
        }
        if cbf_luma {
            self.residual_block(0, x0, y0, log2, intra, if intra { self.pic.ipm[self.i4(x0, y0)] as u32 } else { 0 })?;
        }
        // chroma: with the luma block, or (4x4 luma outside 4:4:4) once for the four of them, after the last;
        // 4:2:2 has two square blocks, the second below the first
        let (sx, sy) = sps.chroma_shift();
        let at = if log2 > 2 || sps.chroma_format_idc == 3 {
            Some((x0 >> sx, y0 >> sy, log2 - sx as u32))
        } else if blk == 3 {
            Some((xb >> sx, yb >> sy, 2))
        } else {
            None
        };
        if let (true, Some((xc, yc, l))) = (chroma, at) {
            let blocks = if sps.chroma_format_idc == 2 { 2 } else { 1 };
            for (c, cbf) in [(1usize, cbf_cb), (2, cbf_cr)] {
                for (i, &coded) in cbf.iter().enumerate().take(blocks) {
                    let y = yc + (i << l);
                    if intra {
                        self.intra_predict(c, xc, y, l, self.chroma_mode);
                    }
                    if coded {
                        self.residual_block(c, xc, y, l, intra, self.chroma_mode)?;
                    }
                }
            }
        }
        Ok(())
    }

    // ---------------------------------------------------------------- intra prediction

    /// Predicts the `1 << log2` square at (`x`, `y`) of component `c` into the picture.
    fn intra_predict(&mut self, c: usize, x: usize, y: usize, log2: u32, mode: u32) {
        let n = 1usize << log2;
        let (sx, sy) = if c == 0 { (0, 0) } else { self.sps.chroma_shift() };
        let (xl, yl) = (x << sx, y << sy);
        let (ux, uy) = (4usize >> sx, 4usize >> sy);
        let constrained = self.pps.constrained_intra_pred;
        let has_avx2 = self.has_avx2;
        let (geo, sps, slice_addr_rs, ctb_slice_addr, pred_mode, w4) = (
            self.geo,
            self.sps,
            self.slice_addr_rs,
            &self.pic.ctb_slice_addr[..],
            &self.pic.pred_mode[..],
            self.pic.w4,
        );
        let ok = |xn: i32, yn: i32| -> bool {
            if !geo.avail(sps, ctb_slice_addr, slice_addr_rs, (xl, yl), (xn, yn)) {
                return false;
            }
            !constrained || pred_mode[(yn as usize >> 2) * w4 + (xn as usize >> 2)] == PRED_INTRA
        };
        let ctb_h_c = (1usize << sps.log2_ctb) >> sy;
        let above_from_saved = self.follow.is_some() && y > 0 && (y & (ctb_h_c - 1)) == 0;
        let len = 4 * n + 1;
        let filter = c == 0 || sps.chroma_format_idc == 3;
        if self.use_u8 {
            let mut line = [0u8; 129];
            let mut av = [false; 129];
            let (p, stride, row0, above) = self.follow.as_mut().expect("use_u8 requires row filter").plane8_tail_and_above(c);
            let mut r = 0;
            while r < 2 * n {
                if ok((x as i32 - 1) << sx, ((y + r) << sy) as i32) {
                    for k in r..(r + uy).min(2 * n) {
                        line[2 * n - 1 - k] = p[(y + k - row0) * stride + x - 1];
                        av[2 * n - 1 - k] = true;
                    }
                }
                r += uy;
            }
            if ok((x as i32 - 1) << sx, (y as i32 - 1) << sy) {
                line[2 * n] = if above_from_saved { above[x - 1] } else { p[(y - 1 - row0) * stride + x - 1] };
                av[2 * n] = true;
            }
            let mut i = 0;
            while i < 2 * n {
                if ok(((x + i) << sx) as i32, (y as i32 - 1) << sy) {
                    for k in i..(i + ux).min(2 * n) {
                        line[2 * n + 1 + k] = if above_from_saved { above[x + k] } else { p[(y - 1 - row0) * stride + x + k] };
                        av[2 * n + 1 + k] = true;
                    }
                }
                i += ux;
            }
            intra::substitute_u8(&mut line[..len], &av[..len]);
            intra::predict_strided_u8(&line[..len], log2, mode, filter, c == 0, c == 0 && sps.strong_intra_smoothing, &mut p[(y - row0) * stride + x..], stride, has_avx2);
            return;
        }
        let bd = if c == 0 { self.bd_y } else { self.bd_c };
        let mut line = [0u16; 129];
        let mut av = [false; 129];
        let (p, stride, row0, above): (&mut [u16], usize, usize, &[u16]) = match self.follow.as_mut() {
            Some(rf) => rf.plane_tail_and_above(c),
            None => {
                let stride = if c == 0 { self.pic.frame.width } else { self.pic.frame.cwidth };
                (&mut self.pic.frame.planes[c], stride, 0, &[])
            }
        };
        // left column, bottom to top
        let mut r = 0;
        while r < 2 * n {
            if ok((x as i32 - 1) << sx, ((y + r) << sy) as i32) {
                for k in r..(r + uy).min(2 * n) {
                    line[2 * n - 1 - k] = p[(y + k - row0) * stride + x - 1];
                    av[2 * n - 1 - k] = true;
                }
            }
            r += uy;
        }
        if ok((x as i32 - 1) << sx, (y as i32 - 1) << sy) {
            line[2 * n] = if above_from_saved { above[x - 1] } else { p[(y - 1 - row0) * stride + x - 1] };
            av[2 * n] = true;
        }
        let mut i = 0;
        while i < 2 * n {
            if ok(((x + i) << sx) as i32, (y as i32 - 1) << sy) {
                for k in i..(i + ux).min(2 * n) {
                    line[2 * n + 1 + k] = if above_from_saved { above[x + k] } else { p[(y - 1 - row0) * stride + x + k] };
                    av[2 * n + 1 + k] = true;
                }
            }
            i += ux;
        }
        intra::substitute(&mut line[..len], &av[..len], bd);
        intra::predict_strided_with(&line[..len], log2, mode, filter, c == 0, c == 0 && sps.strong_intra_smoothing, bd, &mut p[(y - row0) * stride + x..], stride, has_avx2);
    }

    // ---------------------------------------------------------------- residual

    /// Parses a residual block and adds its reconstruction to the picture.
    fn residual_block(&mut self, c: usize, x: usize, y: usize, log2: u32, intra: bool, pred_mode: u32) -> Result<()> {
        let n = 1usize << log2;
        let scan_idx = if intra && (log2 == 2 || (log2 == 3 && (c == 0 || self.sps.chroma_format_idc == 3))) {
            match pred_mode {
                6..=14 => 2,
                22..=30 => 1,
                _ => 0,
            }
        } else {
            0
        };
        let bd = if c == 0 { self.bd_y } else { self.bd_c };
        let qp = if !self.cu_bypass { self.block_qp(c) } else { 0 };
        let scaling = if !self.cu_bypass {
            self.scaling.map(|s| s.get(log2, if intra { c } else { 3 + c }))
        } else {
            None
        };
        let (skip, max_x, max_y) = self.residual_coding(log2, c, scan_idx, bd, qp, scaling)?;
        let maxv = (1i32 << bd) - 1;
        let dst_tx = intra && c == 0 && log2 == 2;
        let has_avx2 = self.has_avx2;
        if self.use_u8 {
            if !self.cu_bypass && !skip && !dst_tx && max_x == 0 && max_y == 0 {
                let t = ((64 * self.coef[0] as i32 + 64) >> 7).clamp(-32768, 32767);
                let dc = (64 * t + 2048) >> 12;
                let (p, stride, row0) = plane8_mut_target(&mut self.follow, c);
                add_dc_block_u8(&mut p[(y - row0) * stride + x..], stride, n, dc, has_avx2);
                return Ok(());
            }
            let (p, stride, row0) = plane8_mut_target(&mut self.follow, c);
            if !self.cu_bypass && !skip {
                transform::inverse_add_i16_u8(&self.coef, log2, dst_tx, max_x, max_y, &mut p[(y - row0) * stride + x..], stride, has_avx2);
                return Ok(());
            }
            let mut tmp = [0i32; 32 * 32];
            for (d, &v) in tmp[..n * n].iter_mut().zip(&self.coef[..n * n]) {
                *d = v as i32;
            }
            if !self.cu_bypass {
                transform::skip(&mut tmp[..n * n], log2, 8);
            }
            add_residual_block_u8(&mut p[(y - row0) * stride + x..], stride, &tmp[..n * n], n);
            return Ok(());
        }
        if !self.cu_bypass && !skip && !dst_tx && max_x == 0 && max_y == 0 {
            let shift = 20 - bd;
            let rnd = 1i32 << (shift - 1);
            let t = ((64 * self.coef[0] as i32 + 64) >> 7).clamp(-32768, 32767);
            let dc = (64 * t + rnd) >> shift;
            let (p, stride, row0) = plane_mut_target(&mut self.follow, self.pic, c);
            add_dc_block_with(&mut p[(y - row0) * stride + x..], stride, n, dc, maxv, has_avx2);
            return Ok(());
        }
        let (p, stride, row0) = plane_mut_target(&mut self.follow, self.pic, c);
        if !self.cu_bypass && !skip {
            transform::inverse_add_i16_with(&self.coef, log2, dst_tx, bd, max_x, max_y, &mut p[(y - row0) * stride + x..], stride, has_avx2);
            return Ok(());
        }
        let mut tmp = [0i32; 32 * 32];
        for (d, &v) in tmp[..n * n].iter_mut().zip(&self.coef[..n * n]) {
            *d = v as i32;
        }
        if !self.cu_bypass {
            transform::skip(&mut tmp[..n * n], log2, bd);
        }
        add_residual_block(&mut p[(y - row0) * stride + x..], stride, &tmp[..n * n], n, maxv);
        Ok(())
    }

    /// The quantisation parameter qP of a component (8.6.1), including the bit depth offset.
    fn block_qp(&self, c: usize) -> i32 {
        if c == 0 {
            return self.qp_y + 6 * (self.bd_y as i32 - 8);
        }
        let off_c = 6 * (self.bd_c as i32 - 8);
        let o = if c == 1 { self.pps.cb_qp_offset + self.hdr.cb_qp_offset } else { self.pps.cr_qp_offset + self.hdr.cr_qp_offset };
        let qpi = (self.qp_y + o).clamp(-off_c, 57);
        let qpc = if self.sps.chroma_format_idc == 1 {
            if qpi < 30 {
                qpi
            } else if qpi >= 44 {
                qpi - 6
            } else {
                QP_C_TABLE[(qpi - 30) as usize] as i32
            }
        } else {
            qpi.min(51)
        };
        qpc + off_c
    }

    /// residual_coding() (7.3.8.11): fills `self.coef` with dequantised `i16` coefficients (or raw
    /// levels when `cu_bypass`) of an `n` x `n` block and returns (transform_skip, max_x, max_y).
    fn residual_coding(&mut self, log2: u32, c: usize, scan_idx: usize, bd: u32, qp: i32, scaling: Option<&[u8]>) -> Result<(bool, usize, usize)> {
        let n = 1usize << log2;
        let luma = c == 0;
        let skip = self.pps.transform_skip && !self.cu_bypass && log2 <= 2 && self.cab.decision(TRANSFORM_SKIP_FLAG_OFFSET + if luma { 0 } else { 1 }) == 1;
        let deq_m = if skip && log2 > 2 { None } else { scaling };
        let deq_shift = bd + log2 + 10 - 15;
        let deq_scale = transform::LEVEL_SCALE[(qp % 6) as usize];
        let deq_up = (qp / 6) as u32;
        let flat_exp = deq_shift as i32 - deq_up as i32 - 4;
        let flat_mul = deq_scale << (-flat_exp).max(0);
        let flat_sh = flat_exp.max(0) as u32;
        let flat_rnd = (1i32 << flat_sh) >> 1;
        let mat_scale = (deq_scale as i64) << deq_up;
        let mat_rnd = 1i64 << (deq_shift - 1);
        let cu_bypass = self.cu_bypass;
        let (ctx_off, ctx_shift) = if luma { (3 * (log2 as usize - 2) + ((log2 as usize - 1) >> 2), (log2 as usize + 1) >> 2) } else { (15, log2 as usize - 2) };
        let cmax = (log2 as usize) * 2 - 1;
        let mut px = 0;
        while px < cmax && self.cab.decision(LAST_SIGNIFICANT_COEFF_X_PREFIX_OFFSET + ctx_off + (px >> ctx_shift)) == 1 {
            px += 1;
        }
        let mut py = 0;
        while py < cmax && self.cab.decision(LAST_SIGNIFICANT_COEFF_Y_PREFIX_OFFSET + ctx_off + (py >> ctx_shift)) == 1 {
            py += 1;
        }
        let suffix = |s: &mut Self, p: usize| -> usize {
            if p > 3 {
                let nb = (p >> 1) as u32 - 1;
                (1usize << nb) * (2 + (p & 1)) + s.cab.bypass_bits(nb) as usize
            } else {
                p
            }
        };
        let mut last_x = suffix(self, px);
        let mut last_y = suffix(self, py);
        if scan_idx == 2 {
            std::mem::swap(&mut last_x, &mut last_y);
        }
        if last_x >= n || last_y >= n {
            return Err(bad("last significant coefficient is outside the block"));
        }
        let sb_log2 = log2 - 2;
        let nsbw = 1usize << sb_log2;
        let sb_scan = self.scans.scan(sb_log2, scan_idx);
        let pos_scan = self.scans.scan(2, scan_idx);
        let last_sb = self.scans.index(sb_log2, scan_idx, last_x >> 2, last_y >> 2);
        let last_pos = self.scans.index(2, scan_idx, last_x & 3, last_y & 3);
        if !skip && !self.cu_bypass {
            if last_sb == 0 {
                // Only the top-left 4x4 sub-block is reachable; DC-only (last_pos == 0) writes and
                // reads only `coef[0]`, so no zeroing is needed at all.
                if last_pos != 0 {
                    for row in 0..4 {
                        self.coef[row * n..row * n + 4].fill(0);
                    }
                }
            } else {
                // Only sub-blocks `0..=last_sb` are reachable; `dequantise` and `transform::inverse`
                // never read past `(max_x, max_y)`, which lies inside this bounding box.
                let (mut mxs, mut mys) = (0usize, 0usize);
                for &(xs, ys) in &sb_scan[..=last_sb] {
                    mxs = mxs.max(xs as usize);
                    mys = mys.max(ys as usize);
                }
                let (bw, bh) = ((mxs + 1) * 4, (mys + 1) * 4);
                if bw == n {
                    self.coef[..bh * n].fill(0);
                } else {
                    for row in 0..bh {
                        self.coef[row * n..row * n + bw].fill(0);
                    }
                }
            }
        } else {
            self.coef[..n * n].fill(0);
        }
        let mut csbf = 0u64;
        let mut greater1_ctx = 1usize;
        let (mut max_x, mut max_y) = (0usize, 0usize);
        let sign_hiding = self.pps.sign_data_hiding && !self.cu_bypass;
        let component_offset = if luma { 0 } else { 27 };
        let size_offset = match (log2, luma, scan_idx) {
            (2, _, _) => 0,
            (3, true, 0) | (3, false, _) => 9,
            (3, true, _) => 15,
            (_, true, _) => 21,
            (_, false, _) => 12,
        };
        for i in (0..=last_sb).rev() {
            let (xs, ys) = (sb_scan[i].0 as usize, sb_scan[i].1 as usize);
            let mut infer_dc = false;
            let right = xs + 1 < nsbw && ((csbf >> (ys * 8 + xs + 1)) & 1) != 0;
            let below = ys + 1 < nsbw && ((csbf >> ((ys + 1) * 8 + xs)) & 1) != 0;
            let coded = if i < last_sb && i > 0 {
                let inc = (right || below) as usize + if luma { 0 } else { 2 };
                infer_dc = true;
                self.cab.decision(SIGNIFICANT_COEFF_GROUP_FLAG_OFFSET + inc) == 1
            } else {
                true
            };
            if coded {
                csbf |= 1u64 << (ys * 8 + xs);
            } else {
                continue;
            }
            let prev_csbf = right as usize | ((below as usize) << 1);
            let ctx_scan = &self.scans.sig_ctx[if log2 == 2 { 4 } else { prev_csbf }][scan_idx];
            let group_offset = component_offset + size_offset + if luma && i != 0 { 3 } else { 0 };
            let base = SIGNIFICANT_COEFF_FLAG_OFFSET + group_offset;
            // significant positions in decreasing scan order; pos == 0 is peeled so the inner loop
            // has no DC-inference or DC-context branches
            let mut sig = [0u8; 16];
            let mut nsig = 0;
            let start = if i == last_sb {
                sig[0] = last_pos as u8;
                nsig = 1;
                last_pos as i32 - 1
            } else {
                15
            };
            if start >= 1 {
                for (idx, &inc) in ctx_scan[1..=start as usize].iter().enumerate().rev() {
                    if self.cab.decision(base + usize::from(inc)) == 1 {
                        sig[nsig & 15] = (idx + 1) as u8;
                        nsig += 1;
                    }
                }
            }
            if start >= 0 {
                let dc_sig = if infer_dc && nsig == 0 {
                    true
                } else {
                    let dc_ctx = if log2 > 2 && i == 0 {
                        SIGNIFICANT_COEFF_FLAG_OFFSET + component_offset
                    } else {
                        base + usize::from(ctx_scan[0])
                    };
                    self.cab.decision(dc_ctx) == 1
                };
                if dc_sig {
                    sig[nsig & 15] = 0;
                    nsig += 1;
                }
            }
            if nsig == 0 {
                continue;
            }
            // greater-than-1 flags for the first eight
            let mut ctx_set = if i > 0 && luma { 2 } else { 0 };
            if i != last_sb && greater1_ctx == 0 {
                ctx_set += 1;
            }
            greater1_ctx = 1;
            let mut g1_mask = 0u8;
            let mut first_g1 = usize::MAX;
            let g1_base = COEFF_ABS_LEVEL_GREATER1_FLAG_OFFSET + ctx_set * 4 + if luma { 0 } else { 16 };
            for k in 0..nsig.min(8) {
                let f = self.cab.decision(g1_base + greater1_ctx) == 1;
                if f {
                    g1_mask |= 1 << k;
                    greater1_ctx = 0;
                    if first_g1 == usize::MAX {
                        first_g1 = k;
                    }
                } else if greater1_ctx > 0 && greater1_ctx < 3 {
                    greater1_ctx += 1;
                }
            }
            let mut g2 = false;
            if first_g1 != usize::MAX {
                g2 = self.cab.decision(COEFF_ABS_LEVEL_GREATER2_FLAG_OFFSET + ctx_set + if luma { 0 } else { 4 }) == 1;
            }
            let hidden = sign_hiding && (sig[0] as i32 - sig[nsig - 1] as i32) > 3;
            let nsigns = nsig - hidden as usize;
            let signs = self.cab.bypass_bits(nsigns as u32) << (32 - nsigns as u32).min(31);
            let signs = if nsigns == 0 { 0 } else { signs };
            let mut rice = 0u32;
            let mut sum_abs = 0i32;
            for k in 0..nsig {
                let is_g1 = k < 8 && (g1_mask & (1 << k)) != 0;
                let mut base = 1 + is_g1 as i32;
                if k == first_g1 {
                    base += g2 as i32;
                }
                let thresh = if k < 8 {
                    if k == first_g1 {
                        3
                    } else {
                        2
                    }
                } else {
                    1
                };
                let mut abs = base;
                if base == thresh {
                    let mut prefix = 0u32;
                    while prefix < 32 && self.cab.bypass() == 1 {
                        prefix += 1;
                    }
                    let rem = if prefix < 4 {
                        ((prefix << rice) + self.cab.bypass_bits(rice)) as i64
                    } else {
                        let pm3 = prefix - 3;
                        if pm3 + rice > 32 {
                            return Err(bad("coefficient level is too large"));
                        }
                        ((((1u64 << pm3) + 3 - 1) << rice) + self.cab.bypass_bits(pm3 + rice) as u64) as i64
                    };
                    abs = (base as i64 + rem).min(1 << 20) as i32;
                    if abs > 3 * (1 << rice) {
                        rice = (rice + 1).min(4);
                    }
                }
                sum_abs += abs;
                let neg = if k < nsigns { (signs >> (31 - k)) & 1 == 1 } else { sum_abs & 1 == 1 };
                let pos = sig[k] as usize;
                let (xc, yc) = ((xs << 2) + pos_scan[pos].0 as usize, (ys << 2) + pos_scan[pos].1 as usize);
                let v = (if neg { -abs } else { abs }).clamp(-32768, 32767);
                let idx = yc * n + xc;
                self.coef[idx] = if cu_bypass {
                    v as i16
                } else if let Some(m) = deq_m {
                    (((v as i64 * m[idx] as i64 * mat_scale + mat_rnd) >> deq_shift).clamp(-32768, 32767)) as i16
                } else {
                    (((v * flat_mul + flat_rnd) >> flat_sh).clamp(-32768, 32767)) as i16
                };
                max_x = max_x.max(xc);
                max_y = max_y.max(yc);
            }
        }
        Ok((skip, max_x, max_y))
    }
}

impl Drop for Dec<'_> {
    fn drop(&mut self) {
        self.pic.coef = std::mem::take(&mut self.coef);
        self.pic.mc = std::mem::take(&mut self.mc);
    }
}

/// Returns mutable access to the active destination plane for component `c`, along with its
/// stride and starting sample row (`row0` is 0 when decoding into `pic.frame.planes`, or the
/// published row watermark when decoding directly into `RowFilter`'s shared picture).
#[inline(always)]
pub(super) fn plane_mut_target<'b>(
    follow: &'b mut Option<&mut RowFilter>,
    pic: &'b mut CurPic,
    c: usize,
) -> (&'b mut [u16], usize, usize) {
    match follow.as_mut() {
        Some(rf) => rf.plane_tail(c),
        None => {
            let stride = if c == 0 { pic.frame.width } else { pic.frame.cwidth };
            (&mut pic.frame.planes[c], stride, 0)
        }
    }
}

/// Mutable access to the 8-bit `RowFilter` destination plane for component `c`.
#[inline(always)]
pub(super) fn plane8_mut_target<'b>(
    follow: &'b mut Option<&mut RowFilter>,
    c: usize,
) -> (&'b mut [u8], usize, usize) {
    follow.as_mut().expect("use_u8 requires row filter").plane8_tail(c)
}

/// Adds a constant DC residual `dc` to an `n` x `n` block in `dst` (row stride `stride`), clamping
/// samples to `0..=maxv`.
fn add_dc_block_with(dst: &mut [u16], stride: usize, n: usize, dc: i32, maxv: i32, has_avx2: bool) {
    if dc == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if maxv <= 4095 && has_avx2 {
        // SAFETY: caller verified AVX2 and `maxv <= 4095` keeps `p + dc` within `i16`.
        return unsafe { x86::add_dc_block(dst, stride, n, dc, maxv) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    #[cfg(target_arch = "aarch64")]
    if maxv <= 4095 {
        return super::neon::add_dc(dst, stride, n, dc, maxv);
    }
    add_dc_block_scalar(dst, stride, n, dc, maxv);
}

#[cfg(test)]
fn add_dc_block(dst: &mut [u16], stride: usize, n: usize, dc: i32, maxv: i32) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    add_dc_block_with(dst, stride, n, dc, maxv, has_avx2);
}

/// Adds a constant DC residual `dc` to an 8-bit `n` x `n` block using saturating `vpaddusb`/`vpsubusb`.
fn add_dc_block_u8(dst: &mut [u8], stride: usize, n: usize, dc: i32, has_avx2: bool) {
    if dc == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        return unsafe { x86::add_dc_block_u8(dst, stride, n, dc) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    #[cfg(target_arch = "aarch64")]
    super::neon::add_dc(dst, stride, n, dc, 255);
    #[cfg(not(target_arch = "aarch64"))]
    for yy in 0..n {
        for d in &mut dst[yy * stride..yy * stride + n] {
            *d = (*d as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

fn add_residual_block_u8(dst: &mut [u8], stride: usize, coef: &[i32], n: usize) {
    for yy in 0..n {
        let row = &mut dst[yy * stride..yy * stride + n];
        for (d, &r) in row.iter_mut().zip(&coef[yy * n..yy * n + n]) {
            *d = (*d as i32 + r).clamp(0, 255) as u8;
        }
    }
}

fn add_dc_block_scalar(dst: &mut [u16], stride: usize, n: usize, dc: i32, maxv: i32) {
    for yy in 0..n {
        for d in &mut dst[yy * stride..yy * stride + n] {
            *d = (*d as i32 + dc).clamp(0, maxv) as u16;
        }
    }
}

/// Adds an `n` x `n` residual block `coef` to `dst` (row stride `stride`), clamping to `0..=maxv`.
fn add_residual_block(dst: &mut [u16], stride: usize, coef: &[i32], n: usize, maxv: i32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected just above.
        return unsafe { x86::add_residual_block(dst, stride, coef, n, maxv) };
    }
    add_residual_block_scalar(dst, stride, coef, n, maxv);
}

fn add_residual_block_scalar(dst: &mut [u16], stride: usize, coef: &[i32], n: usize, maxv: i32) {
    for yy in 0..n {
        let row = &mut dst[yy * stride..yy * stride + n];
        for (d, &r) in row.iter_mut().zip(&coef[yy * n..yy * n + n]) {
            *d = (*d as i32 + r).clamp(0, maxv) as u16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// SAFETY: AVX2 must be available and `maxv <= 4095` (so `p + dc.clamp(-maxv, maxv)` fits in `i16`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn add_dc_block(dst: &mut [u16], stride: usize, n: usize, dc: i32, maxv: i32) {
        if n == 0 {
            return;
        }
        assert!(dst.len() >= (n - 1) * stride + n);
        let dc_clamped = dc.clamp(-maxv, maxv) as i16;
        let dp = dst.as_mut_ptr();
        let vdc256 = _mm256_set1_epi16(dc_clamped);
        let zero256 = _mm256_setzero_si256();
        let vmax256 = _mm256_set1_epi16(maxv as i16);
        let vdc128 = _mm256_castsi256_si128(vdc256);
        let zero128 = _mm256_castsi256_si128(zero256);
        let vmax128 = _mm256_castsi256_si128(vmax256);
        // SAFETY: each row r < n stays within (n - 1) * stride + n <= dst.len().
        match n {
            32 => {
                for r in 0..32 {
                    let p = dp.add(r * stride);
                    let v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_loadu_si256(p.cast()), vdc256), zero256), vmax256);
                    let v1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_loadu_si256(p.add(16).cast()), vdc256), zero256), vmax256);
                    _mm256_storeu_si256(p.cast(), v0);
                    _mm256_storeu_si256(p.add(16).cast(), v1);
                }
            }
            16 => {
                for r in 0..16 {
                    let p = dp.add(r * stride);
                    let v = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_loadu_si256(p.cast()), vdc256), zero256), vmax256);
                    _mm256_storeu_si256(p.cast(), v);
                }
            }
            8 => {
                for r in 0..8 {
                    let p = dp.add(r * stride);
                    let v = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(_mm_loadu_si128(p.cast()), vdc128), zero128), vmax128);
                    _mm_storeu_si128(p.cast(), v);
                }
            }
            4 => {
                for r in 0..4 {
                    let p = dp.add(r * stride);
                    let v = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(_mm_loadl_epi64(p.cast()), vdc128), zero128), vmax128);
                    _mm_storel_epi64(p.cast(), v);
                }
            }
            _ => super::add_dc_block_scalar(dst, stride, n, dc, maxv),
        }
    }

    /// 32-wide saturating `vpaddusb`/`vpsubusb` DC residual add directly on `u8` plane.
    #[target_feature(enable = "avx2")]
    pub unsafe fn add_dc_block_u8(dst: &mut [u8], stride: usize, n: usize, dc: i32) {
        if n == 0 {
            return;
        }
        assert!(dst.len() >= (n - 1) * stride + n);
        let dp = dst.as_mut_ptr();
        if dc > 0 {
            let v = dc.min(255) as u8 as i8;
            let v256 = _mm256_set1_epi8(v);
            let v128 = _mm256_castsi256_si128(v256);
            match n {
                32 => for r in 0..32 {
                    let p = dp.add(r * stride);
                    _mm256_storeu_si256(p.cast(), _mm256_adds_epu8(_mm256_loadu_si256(p.cast()), v256));
                },
                16 => for r in 0..16 {
                    let p = dp.add(r * stride);
                    _mm_storeu_si128(p.cast(), _mm_adds_epu8(_mm_loadu_si128(p.cast()), v128));
                },
                8 => for r in 0..8 {
                    let p = dp.add(r * stride);
                    _mm_storel_epi64(p.cast(), _mm_adds_epu8(_mm_loadl_epi64(p.cast()), v128));
                },
                4 => for r in 0..4 {
                    let p = dp.add(r * stride);
                    let cur = _mm_cvtsi32_si128(p.cast::<i32>().read_unaligned());
                    p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_adds_epu8(cur, v128)));
                },
                _ => for yy in 0..n {
                    for d in &mut dst[yy * stride..yy * stride + n] {
                        *d = (*d as i32 + dc).clamp(0, 255) as u8;
                    }
                },
            }
        } else {
            let v = (-dc).min(255) as u8 as i8;
            let v256 = _mm256_set1_epi8(v);
            let v128 = _mm256_castsi256_si128(v256);
            match n {
                32 => for r in 0..32 {
                    let p = dp.add(r * stride);
                    _mm256_storeu_si256(p.cast(), _mm256_subs_epu8(_mm256_loadu_si256(p.cast()), v256));
                },
                16 => for r in 0..16 {
                    let p = dp.add(r * stride);
                    _mm_storeu_si128(p.cast(), _mm_subs_epu8(_mm_loadu_si128(p.cast()), v128));
                },
                8 => for r in 0..8 {
                    let p = dp.add(r * stride);
                    _mm_storel_epi64(p.cast(), _mm_subs_epu8(_mm_loadl_epi64(p.cast()), v128));
                },
                4 => for r in 0..4 {
                    let p = dp.add(r * stride);
                    let cur = _mm_cvtsi32_si128(p.cast::<i32>().read_unaligned());
                    p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_subs_epu8(cur, v128)));
                },
                _ => for yy in 0..n {
                    for d in &mut dst[yy * stride..yy * stride + n] {
                        *d = (*d as i32 + dc).clamp(0, 255) as u8;
                    }
                },
            }
        }
    }

    /// SAFETY: AVX2 must be available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn add_residual_block(dst: &mut [u16], stride: usize, coef: &[i32], n: usize, maxv: i32) {
        if n == 0 {
            return;
        }
        assert!(dst.len() >= (n - 1) * stride + n);
        assert!(coef.len() >= n * n);
        let (dp, rp) = (dst.as_mut_ptr(), coef.as_ptr());
        let zero256 = _mm256_setzero_si256();
        let vmax256 = _mm256_set1_epi32(maxv);
        let zero128 = _mm256_castsi256_si128(zero256);
        let vmax128 = _mm256_castsi256_si128(vmax256);

        #[inline(always)]
        unsafe fn add16(d: *mut u16, r: *const i32, zero: __m256i, vmax: __m256i) {
            let p0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(d.cast()));
            let p1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(d.add(8).cast()));
            let r0 = _mm256_loadu_si256(r.cast());
            let r1 = _mm256_loadu_si256(r.add(8).cast());
            let s0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p0, r0), zero), vmax);
            let s1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p1, r1), zero), vmax);
            let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(s0, s1));
            _mm256_storeu_si256(d.cast(), packed);
        }

        // SAFETY: each row r < n stays within bounds verified above.
        match n {
            32 => {
                for row in 0..32 {
                    let (d, r) = (dp.add(row * stride), rp.add(row * 32));
                    add16(d, r, zero256, vmax256);
                    add16(d.add(16), r.add(16), zero256, vmax256);
                }
            }
            16 => {
                for row in 0..16 {
                    add16(dp.add(row * stride), rp.add(row * 16), zero256, vmax256);
                }
            }
            8 => {
                for row in 0..8 {
                    let (d, r) = (dp.add(row * stride), rp.add(row * 8));
                    let p = _mm256_cvtepu16_epi32(_mm_loadu_si128(d.cast()));
                    let rv = _mm256_loadu_si256(r.cast());
                    let s = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p, rv), zero256), vmax256);
                    let out = _mm_packus_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                    _mm_storeu_si128(d.cast(), out);
                }
            }
            4 => {
                for row in 0..4 {
                    let (d, r) = (dp.add(row * stride), rp.add(row * 4));
                    let p = _mm_cvtepu16_epi32(_mm_loadl_epi64(d.cast()));
                    let rv = _mm_loadu_si128(r.cast());
                    let s = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(p, rv), zero128), vmax128);
                    _mm_storel_epi64(d.cast(), _mm_packus_epi32(s, s));
                }
            }
            _ => super::add_residual_block_scalar(dst, stride, coef, n, maxv),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_and_dc_add_match_scalar_across_sizes_and_depths() {
        let stride = 73usize;
        let mut seed = 42u32;
        let mut next = || -> u32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for bd in [8u32, 10, 12] {
            let maxv = (1i32 << bd) - 1;
            for n in [4usize, 8, 16, 32] {
                let init: Vec<u16> = (0..stride * n).map(|_| (next() as i32 % (maxv + 1)) as u16).collect();
                let coef: Vec<i32> = (0..n * n).map(|_| (next() % 65536) as i32 - 32768).collect();
                let mut got = init.clone();
                let mut want = init.clone();
                add_residual_block(&mut got, stride, &coef, n, maxv);
                add_residual_block_scalar(&mut want, stride, &coef, n, maxv);
                assert_eq!(got, want, "add_residual_block bd={bd} n={n}");

                for dc in [-50000i32, -maxv, -37, 0, 19, maxv, 50000] {
                    let mut got = init.clone();
                    let mut want = init.clone();
                    add_dc_block(&mut got, stride, n, dc, maxv);
                    add_dc_block_scalar(&mut want, stride, n, dc, maxv);
                    assert_eq!(got, want, "add_dc_block bd={bd} n={n} dc={dc}");
                }
            }
        }
    }
}
