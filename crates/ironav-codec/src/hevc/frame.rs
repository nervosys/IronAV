//! Decoded pictures and the per-picture side information the decoder keeps while a picture is
//! being reconstructed.

use super::ps::{Pps, Sps};

/// Motion of one 4x4 luma block. `pred` bit 0 / bit 1 say that list 0 / list 1 is used, bit 2 / bit 3
/// that the list 0 / list 1 reference is a long-term picture.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct MvField {
    pub mv: [[i16; 2]; 2],
    pub ref_idx: [i8; 2],
    pub ref_poc: [i32; 2],
    pub pred: u8,
}

impl MvField {
    pub fn uses(&self, l: usize) -> bool {
        self.pred & (1 << l) != 0
    }

    pub fn long_term(&self, l: usize) -> bool {
        self.pred & (4 << l) != 0
    }
}

/// The samples of the picture being decoded, as they come out of reconstruction (before the loop filters).
pub struct Frame {
    pub planes: [Vec<u16>; 3],
    /// The planes after deblocking, before sample adaptive offset, kept while SAO needs them (empty until then).
    pub snap: [Vec<u16>; 3],
    /// 8-bit SAO snapshot planes reused across frames in `BufPool`.
    pub snap8: [Vec<u8>; 3],
    pub width: usize,
    pub height: usize,
    /// Chroma plane size (zero for monochrome).
    pub cwidth: usize,
    pub cheight: usize,
    pub poc: i32,
    /// Motion on the 4x4 grid, for temporal motion vector prediction.
    pub mv: Vec<MvField>,
    pub w4: usize,
    pub pts: i64,
    /// Conformance window: left, right, top, bottom (luma samples).
    pub crop: [usize; 4],
    pub bit_depth: u32,
    pub chroma_format: u32,
}

/// Sample adaptive offset parameters of one CTB, per colour component.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Sao {
    /// 0 off, 1 band offset, 2 edge offset.
    pub kind: [u8; 3],
    pub band_pos: [u8; 3],
    pub eo_class: [u8; 3],
    pub offset: [[i16; 4]; 3],
}

/// Per-slice values the loop filters need.
#[derive(Clone, Debug)]
pub struct SliceInfo {
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub loop_filter_across_slices: bool,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
}

pub const PRED_NONE: u8 = 0;
pub const PRED_INTRA: u8 = 1;
pub const PRED_INTER: u8 = 2;

/// Edge flags on the 4x4 grid (bit set at the block to the right of / below the edge).
pub const EDGE_TU_V: u8 = 1;
pub const EDGE_TU_H: u8 = 2;
pub const EDGE_PU_V: u8 = 4;
pub const EDGE_PU_H: u8 = 8;

/// The picture being decoded.
pub struct CurPic {
    pub frame: Frame,
    pub w4: usize,
    pub h4: usize,
    /// Bitmask applied to 4x4 row indices into `frame.mv` (`usize::MAX` for whole-picture storage,
    /// or `2 * ctb_rows - 1` when `RowFilter` follows decoding row by row).
    pub mv_row_mask: usize,
    pub pred_mode: Vec<u8>,
    pub skip: Vec<u8>,
    pub ct_depth: Vec<u8>,
    pub ipm: Vec<u8>,
    pub qp: Vec<i8>,
    /// Luma transform block has coded coefficients.
    pub nz: Vec<u8>,
    pub edges: Vec<u8>,
    /// Samples the loop filters must leave alone (PCM with loop filter disabled, transquant bypass).
    pub nofilter: Vec<u8>,
    /// Whether any entry in `nofilter` was written non-zero for this picture.
    pub nofilter_dirty: bool,
    pub ctb_slice_addr: Vec<i32>,
    pub ctb_slice_idx: Vec<u16>,
    pub slices: Vec<SliceInfo>,
    pub sao: Vec<Sao>,
    pub ctbs_done: usize,
    /// Reusable slice decoding scratch buffers (kept across pictures in `BufPool`).
    pub coef: Vec<i16>,
    pub(super) mc: super::inter::McScratch,
}

impl CurPic {
    pub fn new(sps: &Sps, pts: i64, poc: i32) -> Self {
        Self::reusing(sps, pts, poc, None)
    }

    /// A new picture, reusing the buffers of `spare`, a finished picture of the same size and format.
    /// Its samples are overwritten by decoded CTBs, or greyed by `grey_ctb` (on a failed CTB) and
    /// `grey_missing` (for CTBs no slice starts).
    pub fn reusing(sps: &Sps, pts: i64, poc: i32, spare: Option<Self>) -> Self {
        Self::reusing_with_planes(sps, pts, poc, spare, true)
    }

    /// Like [`reusing`](Self::reusing), skipping allocation of `frame.planes` when `need_planes` is
    /// false (when decoding writes directly into `SharedFrame::planes`).
    pub fn reusing_with_planes(sps: &Sps, pts: i64, poc: i32, spare: Option<Self>, need_planes: bool) -> Self {
        let (w, h) = (sps.width, sps.height);
        let (cw, ch) = match sps.chroma_format_idc {
            0 => (0, 0),
            1 => (w / 2, h / 2),
            2 => (w / 2, h),
            _ => (w, h),
        };
        let (w4, h4) = (w.div_ceil(4), h.div_ceil(4));
        let n4 = w4 * h4;
        let mv_rows = if need_planes { h4 } else { 2usize << (sps.log2_ctb - 2) };
        let mv_row_mask = if need_planes { usize::MAX } else { mv_rows - 1 };
        let nctb = sps.ctb_w * sps.ctb_h;
        let mid = |bd: u32| 1u16 << (bd - 1);
        let fits = |pic: &Self| {
            let f = &pic.frame;
            f.width == w && f.height == h && f.cwidth == cw && f.cheight == ch && f.bit_depth == sps.bit_depth_luma && f.chroma_format == sps.chroma_format_idc
        };
        if let Some(mut pic) = spare.filter(fits) {
            // The samples and `frame.mv` keep the last picture's values: every intact CTB
            // overwrites its samples, every inter PU writes `frame.mv`, and all readers guard
            // `frame.mv` with `pred_mode == PRED_INTER` (reset here and on failed CTBs).
            let f = &mut pic.frame;
            if need_planes && f.planes[0].len() != w * h {
                f.planes = [vec![mid(sps.bit_depth_luma); w * h], vec![mid(sps.bit_depth_chroma); cw * ch], vec![mid(sps.bit_depth_chroma); cw * ch]];
            }
            if f.mv.len() != mv_rows * w4 {
                f.mv.resize(mv_rows * w4, MvField::default());
            }
            pic.mv_row_mask = mv_row_mask;
            f.poc = poc;
            f.pts = pts;
            f.crop = sps.crop;
            if need_planes {
                pic.pred_mode.fill(PRED_NONE);
                pic.skip.fill(0);
                pic.ct_depth.fill(0);
                pic.ipm.fill(1);
                pic.qp.fill(0);
                pic.nz.fill(0);
                pic.edges.fill(0);
                pic.nofilter.fill(0);
                pic.nofilter_dirty = false;
            } else if pic.nofilter_dirty {
                // Row-following decoding clears `edges` and `nz` per CTB while hot in L1,
                // writes `skip`/`ct_depth`/`ipm`/`pred_mode`/`qp` before any `avail` neighbor
                // reads them, and resets missing/failed CTBs via `clear_ctb_meta`.
                pic.nofilter.fill(0);
                pic.nofilter_dirty = false;
            }
            // CTB size can change without changing the picture dimensions.
            pic.ctb_slice_addr.clear();
            pic.ctb_slice_addr.resize(nctb, -1);
            pic.ctb_slice_idx.clear();
            pic.ctb_slice_idx.resize(nctb, 0);
            pic.sao.clear();
            pic.sao.resize(nctb, Sao::default());
            pic.slices.clear();
            pic.ctbs_done = 0;
            return pic;
        }
        let planes = if need_planes {
            [vec![mid(sps.bit_depth_luma); w * h], vec![mid(sps.bit_depth_chroma); cw * ch], vec![mid(sps.bit_depth_chroma); cw * ch]]
        } else {
            [Vec::new(), Vec::new(), Vec::new()]
        };
        CurPic {
            frame: Frame {
                planes,
                snap: [Vec::new(), Vec::new(), Vec::new()],
                snap8: [Vec::new(), Vec::new(), Vec::new()],
                width: w,
                height: h,
                cwidth: cw,
                cheight: ch,
                poc,
                mv: vec![MvField::default(); mv_rows * w4],
                w4,
                pts,
                crop: sps.crop,
                bit_depth: sps.bit_depth_luma,
                chroma_format: sps.chroma_format_idc,
            },
            w4,
            h4,
            mv_row_mask,
            pred_mode: vec![PRED_NONE; n4],
            skip: vec![0; n4],
            ct_depth: vec![0; n4],
            ipm: vec![1; n4],
            qp: vec![0; n4],
            nz: vec![0; n4],
            edges: vec![0; n4],
            nofilter: vec![0; n4],
            nofilter_dirty: false,
            ctb_slice_addr: vec![-1; nctb],
            ctb_slice_idx: vec![0; nctb],
            slices: Vec::new(),
            sao: vec![Sao::default(); nctb],
            ctbs_done: 0,
            coef: vec![0; 32 * 32],
            mc: super::inter::McScratch::new(),
        }
    }

    /// Clears `edges` and `nz` for CTB `rs` right before decoding it while its 4x4 block slice is hot in L1.
    #[inline]
    pub fn clear_ctb_edges_nz(&mut self, sps: &Sps, rs: usize) {
        let size = 1usize << sps.log2_ctb;
        let (x0, y0) = ((rs % sps.ctb_w) * size, (rs / sps.ctb_w) * size);
        let (x1, y1) = ((x0 + size).min(sps.width), (y0 + size).min(sps.height));
        let (xa, xb) = (x0 >> 2, x1.div_ceil(4));
        let w4 = self.w4;
        for y4 in (y0 >> 2)..y1.div_ceil(4) {
            let row = y4 * w4;
            self.edges[row + xa..row + xb].fill(0);
            self.nz[row + xa..row + xb].fill(0);
        }
    }

    /// Clears all per-4x4 metadata that loop filters or neighbors could read on a missing or failed CTB.
    pub fn clear_ctb_meta(&mut self, sps: &Sps, rs: usize) {
        let size = 1usize << sps.log2_ctb;
        let (x0, y0) = ((rs % sps.ctb_w) * size, (rs / sps.ctb_w) * size);
        let (x1, y1) = ((x0 + size).min(sps.width), (y0 + size).min(sps.height));
        let (xa, xb) = (x0 >> 2, x1.div_ceil(4));
        let w4 = self.w4;
        for y4 in (y0 >> 2)..y1.div_ceil(4) {
            let row = y4 * w4;
            self.pred_mode[row + xa..row + xb].fill(PRED_NONE);
            self.edges[row + xa..row + xb].fill(0);
            self.nz[row + xa..row + xb].fill(0);
            self.qp[row + xa..row + xb].fill(0);
        }
    }

    /// Clears `pred_mode` for CTB `rs` so unwritten motion entries of a failed CTB are never read.
    pub fn clear_ctb_pred_mode(&mut self, sps: &Sps, rs: usize) {
        self.clear_ctb_meta(sps, rs);
    }

    /// Greys CTB `rs` (raster scan) when a slice fails while decoding it, so stale samples from a
    /// reused picture buffer do not remain where reconstruction did not complete, and clears its
    /// `pred_mode` so unwritten motion entries are never read.
    pub fn grey_ctb(&mut self, sps: &Sps, rs: usize) {
        let [y, cb, cr] = &mut self.frame.planes;
        grey_ctb(sps, rs, [y, cb, cr], [0; 3]);
        self.clear_ctb_pred_mode(sps, rs);
    }

    /// Greys the CTBs that no slice started to decode.
    pub fn grey_missing(&mut self, sps: &Sps) {
        for rs in 0..self.ctb_slice_addr.len() {
            if self.ctb_slice_addr[rs] < 0 {
                self.grey_ctb(sps, rs);
            }
        }
    }
}

/// Fills the samples of CTB `rs` (raster scan) with mid-grey in `planes`, picture-wide planes that
/// begin at sample row `top[c]` of component `c`.
pub fn grey_ctb(sps: &Sps, rs: usize, planes: [&mut [u16]; 3], top: [usize; 3]) {
    let size = 1usize << sps.log2_ctb;
    let (x0, y0) = ((rs % sps.ctb_w) * size, (rs / sps.ctb_w) * size);
    let (x1, y1) = ((x0 + size).min(sps.width), (y0 + size).min(sps.height));
    let components = if sps.chroma_format_idc == 0 { 1 } else { 3 };
    for (c, plane) in planes.into_iter().enumerate().take(components) {
        let ((sx, sy), depth) = if c == 0 { ((0, 0), sps.bit_depth_luma) } else { (sps.chroma_shift(), sps.bit_depth_chroma) };
        let width = sps.width >> sx;
        for y in y0 >> sy..y1 >> sy {
            let row = (y - top[c]) * width;
            plane[row + (x0 >> sx)..row + (x1 >> sx)].fill(1 << (depth - 1));
        }
    }
}

/// Fills the samples of CTB `rs` (raster scan) with mid-grey in 8-bit `planes`, picture-wide planes
/// that begin at sample row `top[c]` of component `c`.
pub fn grey_ctb_u8(sps: &Sps, rs: usize, planes: [&mut [u8]; 3], top: [usize; 3]) {
    let size = 1usize << sps.log2_ctb;
    let (x0, y0) = ((rs % sps.ctb_w) * size, (rs / sps.ctb_w) * size);
    let (x1, y1) = ((x0 + size).min(sps.width), (y0 + size).min(sps.height));
    let components = if sps.chroma_format_idc == 0 { 1 } else { 3 };
    for (c, plane) in planes.into_iter().enumerate().take(components) {
        let (sx, sy) = if c == 0 { (0, 0) } else { sps.chroma_shift() };
        let width = sps.width >> sx;
        for y in y0 >> sy..y1 >> sy {
            let row = (y - top[c]) * width;
            plane[row + (x0 >> sx)..row + (x1 >> sx)].fill(128u8);
        }
    }
}

/// Tile and scan layout of a picture, derived from the active parameter sets (6.5.1, 6.5.2).
pub struct Geometry {
    pub rs_to_ts: Vec<usize>,
    pub ts_to_rs: Vec<usize>,
    /// Tile index per CTB in tile scan.
    pub tile_id: Vec<usize>,
}

impl Geometry {
    pub fn new(sps: &Sps, pps: &Pps) -> Self {
        let (wc, hc) = (sps.ctb_w, sps.ctb_h);
        let (nc, nr) = (pps.num_tile_cols, pps.num_tile_rows);
        let mut col_w = vec![0usize; nc];
        let mut row_h = vec![0usize; nr];
        if pps.uniform_spacing {
            for i in 0..nc {
                col_w[i] = ((i + 1) * wc) / nc - (i * wc) / nc;
            }
            for j in 0..nr {
                row_h[j] = ((j + 1) * hc) / nr - (j * hc) / nr;
            }
        } else {
            let mut sum = 0;
            for i in 0..nc - 1 {
                col_w[i] = pps.col_widths_minus1[i] as usize + 1;
                sum += col_w[i];
            }
            col_w[nc - 1] = wc.saturating_sub(sum);
            sum = 0;
            for j in 0..nr - 1 {
                row_h[j] = pps.row_heights_minus1[j] as usize + 1;
                sum += row_h[j];
            }
            row_h[nr - 1] = hc.saturating_sub(sum);
        }
        let mut col_bd = vec![0usize; nc + 1];
        let mut row_bd = vec![0usize; nr + 1];
        for i in 0..nc {
            col_bd[i + 1] = col_bd[i] + col_w[i];
        }
        for j in 0..nr {
            row_bd[j + 1] = row_bd[j] + row_h[j];
        }
        let n = wc * hc;
        let mut rs_to_ts = vec![0usize; n];
        let mut tile_of_rs = vec![0usize; n];
        for rs in 0..n {
            let (tx, ty) = (rs % wc, rs / wc);
            let tile_x = (0..nc).rev().find(|&i| tx >= col_bd[i]).unwrap_or(0);
            let tile_y = (0..nr).rev().find(|&j| ty >= row_bd[j]).unwrap_or(0);
            let mut ts = 0;
            for i in 0..tile_x {
                ts += row_h[tile_y] * col_w[i];
            }
            for j in 0..tile_y {
                ts += wc * row_h[j];
            }
            ts += (ty - row_bd[tile_y]) * col_w[tile_x] + tx - col_bd[tile_x];
            rs_to_ts[rs] = ts;
            tile_of_rs[rs] = tile_y * nc + tile_x;
        }
        let mut ts_to_rs = vec![0usize; n];
        let mut tile_id = vec![0usize; n];
        for rs in 0..n {
            ts_to_rs[rs_to_ts[rs]] = rs;
            tile_id[rs_to_ts[rs]] = tile_of_rs[rs];
        }
        Geometry { rs_to_ts, ts_to_rs, tile_id }
    }

    /// Z-scan order availability of the block at (`xn`, `yn`) for the block at (`xc`, `yc`) (6.4.1).
    #[inline(always)]
    pub(super) fn avail(&self, sps: &Sps, ctb_slice_addr: &[i32], slice_addr: i32, (xc, yc): (usize, usize), (xn, yn): (i32, i32)) -> bool {
        if xn < 0 || yn < 0 {
            return false;
        }
        let (xn, yn) = (xn as usize, yn as usize);
        if xn >= sps.width || yn >= sps.height {
            return false;
        }
        let l = sps.log2_ctb;
        let (nx, ny) = (xn >> l, yn >> l);
        let (cx, cy) = (xc >> l, yc >> l);
        if nx == cx && ny == cy {
            // Same CTB: same slice and tile by construction; compare Morton Z-scan order within
            // the CTB instead of indexing a picture-wide table. Any bits at or above `l - 2` are
            // already equal because `nx == cx` and `ny == cy`, so masking to 4 bits works for every
            // valid CTB size (16, 32, 64) with no bounds check on `SPREAD`.
            const SPREAD: [u8; 16] = [0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55];
            let zn = SPREAD[(xn >> 2) & 15] | (SPREAD[(yn >> 2) & 15] << 1);
            let zc = SPREAD[(xc >> 2) & 15] | (SPREAD[(yc >> 2) & 15] << 1);
            return zn <= zc;
        }
        let nrs = ny * sps.ctb_w + nx;
        if ctb_slice_addr[nrs] != slice_addr {
            return false;
        }
        let nts = self.rs_to_ts[nrs];
        let cts = self.rs_to_ts[cy * sps.ctb_w + cx];
        nts < cts && self.tile_id[nts] == self.tile_id[cts]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{enc::syntax, ps::parse_sps};

    #[test]
    fn recycled_picture_resets_metadata_for_a_new_ctb_grid() {
        let mut sps = parse_sps(&syntax::sps(128, 96, [0; 4], 93, 0)).unwrap();
        let mut pic = CurPic::new(&sps, 0, 0);
        let pred_buffer = pic.pred_mode.as_ptr();
        pic.pred_mode.fill(PRED_INTER);
        pic.skip.fill(1);
        pic.ct_depth.fill(1);
        pic.ipm.fill(12);
        pic.qp.fill(20);
        pic.nz.fill(1);
        pic.edges.fill(EDGE_TU_V);
        pic.nofilter.fill(1);
        pic.ctb_slice_addr.fill(3);
        pic.ctb_slice_idx.fill(2);
        pic.sao.fill(Sao { kind: [1; 3], ..Sao::default() });
        pic.slices.push(SliceInfo {
            deblocking_disabled: true,
            beta_offset_div2: 1,
            tc_offset_div2: 1,
            loop_filter_across_slices: false,
            cb_qp_offset: 1,
            cr_qp_offset: 1,
        });
        pic.ctbs_done = 3;
        pic.frame.mv.fill(MvField { pred: 1, ..MvField::default() });
        for plane in &mut pic.frame.planes {
            plane.fill(32);
        }

        sps.log2_ctb -= 1;
        let ctb = 1 << sps.log2_ctb;
        sps.ctb_w = sps.width.div_ceil(ctb);
        sps.ctb_h = sps.height.div_ceil(ctb);
        sps.crop = [0, 2, 0, 0];
        let fresh = CurPic::new(&sps, 19, 8);
        let recycled = CurPic::reusing(&sps, 19, 8, Some(pic));

        assert_eq!(recycled.pred_mode.as_ptr(), pred_buffer);
        assert_eq!(recycled.pred_mode, fresh.pred_mode);
        assert_eq!(recycled.skip, fresh.skip);
        assert_eq!(recycled.ct_depth, fresh.ct_depth);
        assert_eq!(recycled.ipm, fresh.ipm);
        assert_eq!(recycled.qp, fresh.qp);
        assert_eq!(recycled.nz, fresh.nz);
        assert_eq!(recycled.edges, fresh.edges);
        assert_eq!(recycled.nofilter, fresh.nofilter);
        assert_eq!(recycled.ctb_slice_addr, fresh.ctb_slice_addr);
        assert_eq!(recycled.ctb_slice_idx, fresh.ctb_slice_idx);
        assert_eq!(recycled.sao, fresh.sao);
        assert!(recycled.slices.is_empty());
        assert_eq!(recycled.ctbs_done, fresh.ctbs_done);
        // `frame.mv` retains the previous picture's entries until inter PUs overwrite them;
        // `pred_mode` is reset to `PRED_NONE` so stale entries are never read.
        assert!(recycled.frame.mv.iter().all(|m| m.pred == 1));
        assert_eq!((recycled.frame.pts, recycled.frame.poc, recycled.frame.crop), (19, 8, sps.crop));

        // the samples are greyed CTB by CTB: decoded ones as they start, the rest before filtering
        let mut recycled = recycled;
        assert!(recycled.frame.planes[0].contains(&32));
        recycled.grey_ctb(&sps, 0);
        recycled.ctb_slice_addr[0] = 0;
        recycled.grey_missing(&sps);
        assert_eq!(recycled.frame.planes, fresh.frame.planes);
    }

    #[test]
    fn ring_mv_resizes_across_ctb_and_filter_mode_changes() {
        let mut sps = parse_sps(&syntax::sps(192, 192, [0; 4], 93, 0)).unwrap();
        let follow = CurPic::reusing_with_planes(&sps, 0, 0, None, false);
        let ring = 2usize << (sps.log2_ctb - 2);
        assert_eq!(follow.mv_row_mask, ring - 1);
        assert_eq!(follow.frame.mv.len(), ring * follow.w4);
        assert!(follow.frame.planes[0].is_empty());

        // Switching to a smaller CTB size shrinks the ring and updates the mask.
        sps.log2_ctb -= 1;
        let small = CurPic::reusing_with_planes(&sps, 1, 1, Some(follow), false);
        let small_ring = 2usize << (sps.log2_ctb - 2);
        assert_eq!(small.mv_row_mask, small_ring - 1);
        assert_eq!(small.frame.mv.len(), small_ring * small.w4);

        // Switching to whole-picture filtering expands `frame.mv` back to the full grid.
        let whole = CurPic::reusing_with_planes(&sps, 2, 2, Some(small), true);
        assert_eq!(whole.mv_row_mask, usize::MAX);
        assert_eq!(whole.frame.mv.len(), whole.w4 * whole.h4);
        assert_eq!(whole.frame.planes[0].len(), sps.width * sps.height);
    }

    #[test]
    fn grey_ctb_covers_its_clipped_area_in_every_chroma_format() {
        for (chroma, width, height) in [(0, 72, 40), (1, 72, 40), (2, 72, 40), (3, 72, 40)] {
            let mut sps = parse_sps(&syntax::sps(width, height, [0; 4], 93, 0)).unwrap();
            sps.chroma_format_idc = chroma;
            let (cw, ch) = match chroma {
                0 => (0, 0),
                1 => (width / 2, height / 2),
                2 => (width / 2, height),
                _ => (width, height),
            };
            let mut planes = [vec![7u16; width * height], vec![7u16; cw * ch], vec![7u16; cw * ch]];
            let [y, cb, cr] = &mut planes;
            for rs in 0..sps.ctb_w * sps.ctb_h {
                grey_ctb(&sps, rs, [y, cb, cr], [0; 3]);
            }
            let mid = |bd: u32| 1u16 << (bd - 1);
            assert!(planes[0].iter().all(|&s| s == mid(sps.bit_depth_luma)), "luma, chroma format {chroma}");
            assert!(planes[1..].iter().flatten().all(|&s| s == mid(sps.bit_depth_chroma)), "chroma, format {chroma}");
        }
    }

    #[test]
    fn morton_avail_matches_z_scan_table_across_ctb_sizes_and_tiles() {
        for log2_ctb in 4..=6u32 {
            let mut sps = parse_sps(&syntax::sps(128, 128, [0; 4], 93, 0)).unwrap();
            sps.log2_ctb = log2_ctb;
            let ctb = 1usize << log2_ctb;
            sps.ctb_w = sps.width.div_ceil(ctb);
            sps.ctb_h = sps.height.div_ceil(ctb);
            let mut pps = super::super::ps::parse_pps(&syntax::pps()).unwrap();
            if sps.ctb_w >= 2 && sps.ctb_h >= 2 {
                pps.tiles = true;
                pps.num_tile_cols = 2;
                pps.num_tile_rows = 2;
                pps.uniform_spacing = true;
            }
            let geo = Geometry::new(&sps, &pps);
            let per = 1usize << (log2_ctb - 2);
            let (w4, h4) = (sps.width / 4, sps.height / 4);
            let mut zs = vec![0u32; w4 * h4];
            for y in 0..h4 {
                for x in 0..w4 {
                    let rs = (y / per) * sps.ctb_w + x / per;
                    let mut z = 0u32;
                    let (lx, ly) = (x % per, y % per);
                    for b in 0..log2_ctb - 2 {
                        z |= (((lx >> b) & 1) as u32) << (2 * b);
                        z |= (((ly >> b) & 1) as u32) << (2 * b + 1);
                    }
                    zs[y * w4 + x] = ((geo.rs_to_ts[rs] as u32) << (2 * (log2_ctb - 2))) + z;
                }
            }
            let slice_addr = vec![0i32; sps.ctb_w * sps.ctb_h];
            for yc in (0..sps.height).step_by(4) {
                for xc in (0..sps.width).step_by(4) {
                    for &(dx, dy) in &[(-4i32, 0), (0, -4), (4, -4), (-4, 4), (4, 0), (0, 4), (-4, -4), (ctb as i32, -(ctb as i32))] {
                        let (xn, yn) = (xc as i32 + dx, yc as i32 + dy);
                        let want = if xn < 0 || yn < 0 || xn as usize >= sps.width || yn as usize >= sps.height {
                            false
                        } else {
                            let (xnu, ynu) = (xn as usize, yn as usize);
                            let nrs = (ynu >> log2_ctb) * sps.ctb_w + (xnu >> log2_ctb);
                            let crs = (yc >> log2_ctb) * sps.ctb_w + (xc >> log2_ctb);
                            zs[(ynu >> 2) * w4 + (xnu >> 2)] <= zs[(yc >> 2) * w4 + (xc >> 2)]
                                && geo.tile_id[geo.rs_to_ts[nrs]] == geo.tile_id[geo.rs_to_ts[crs]]
                        };
                        assert_eq!(geo.avail(&sps, &slice_addr, 0, (xc, yc), (xn, yn)), want, "log2_ctb={log2_ctb} cur=({xc},{yc}) nbr=({xn},{yn})");
                    }
                }
            }
        }
    }
}
