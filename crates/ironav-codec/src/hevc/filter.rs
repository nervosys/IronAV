//! In-loop filters: the deblocking filter (ITU-T H.265 8.7.2) and sample adaptive offset (8.7.3).

use super::frame::*;
use super::ps::{Pps, Sps};
use super::shared::Publisher;
use super::tables::{BETA_TABLE, QP_C_TABLE, TC_TABLE};

/// Runs the loop filters over a whole decoded picture, in place.
pub(super) fn run(pic: &mut CurPic, sps: &Sps, pps: &Pps, geo: &Geometry) {
    if pic.slices.iter().any(|s| !s.deblocking_disabled) {
        deblock(pic, sps, pps, geo);
    }
    if sps.sao && pic.sao.iter().any(|s| s.kind != [0; 3]) {
        sao(pic, sps, pps, geo);
    }
}

/// Whether the loop filters can follow the decoding row by row: the CTBs must be decoded in raster order
/// (one tile column) and no sample may be exempt from the filters (those pictures are filtered whole).
pub(super) fn can_follow(sps: &Sps, pps: &Pps) -> bool {
    pps.num_tile_cols == 1 && !(sps.pcm && sps.pcm_loop_filter_disabled) && !pps.transquant_bypass
}

/// The loop filters run a CTB row behind the decoding, in place on the published picture's
/// unpublished rows, publishing each row as it becomes final.
///
/// Slice decoding writes CTB row `r` directly into the published picture's unpublished rows. When
/// CTB row `r` finishes, any unreached CTBs are greyed, the single unfiltered bottom sample row of
/// row `r` is saved into `above` (so intra prediction at the top edge of row `r + 1` still reads
/// unfiltered samples), and then row `r`'s vertical and horizontal edges are deblocked in place.
/// SAO of row `r - 1` follows, reading the deblocked rows around it from a CTB-height `snap` with
/// one sample row above and below, and writing its own rows in place before they are published.
pub(super) struct RowFilter {
    out: Publisher,
    /// CTB rows decoded and deblocked so far.
    decoded: usize,
    snap: [Vec<u16>; 3],
    snap8: [Vec<u8>; 3],
    /// The unfiltered bottom sample row of CTB row `decoded - 1`, for intra prediction at the top
    /// edge of CTB row `decoded`.
    above: [Vec<u16>; 3],
    above8: [Vec<u8>; 3],
    /// Whether this picture will be emitted as an output frame.
    want_output: bool,
    /// Output plane buffers filled row by row as each CTB row finishes loop filtering, while its
    /// samples are still hot in L2 cache.
    out_planes: Option<Vec<Vec<u8>>>,
    /// The output frame takes the picture's own planes (`Publisher::hand_over_planes`) rather than
    /// copies, which is possible for an unreferenced picture with chroma and without cropping, whose
    /// samples are 8-bit or, on a little-endian target, little-endian 16-bit, as output planes are.
    handover: bool,
    has_avx2: bool,
}

impl RowFilter {
    pub(super) fn new(out: Publisher, want_output: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;
        RowFilter {
            out,
            decoded: 0,
            snap: Default::default(),
            snap8: Default::default(),
            above: Default::default(),
            above8: Default::default(),
            want_output,
            out_planes: None,
            handover: false,
            has_avx2,
        }
    }

    #[inline(always)]
    pub(super) fn is_u8(&self) -> bool {
        self.out.pic().is_u8()
    }

    /// Takes pooled output buffers on the worker thread before slice decoding starts.
    pub(super) fn prepare_output(&mut self) {
        if !self.want_output {
            return;
        }
        let f = self.out.pic();
        if f.unreferenced && (f.is_u8() || cfg!(target_endian = "little")) && f.chroma_format != 0 && f.crop == [0; 4] {
            self.handover = true;
            return;
        }
        if f.lends_planes() {
            // the output frame lends the picture's planes; it is made when the picture is output
            return;
        }
        let [cl, cr, ct, cb] = f.crop;
        let (w, h) = (f.width - cl - cr, f.height - ct - cb);
        let wide = f.bit_depth > 8;
        let (sx, sy) = match f.chroma_format {
            1 => (1, 1),
            2 => (1, 0),
            _ => (0, 0),
        };
        let mut planes = Vec::with_capacity(3);
        planes.push(f.plane_pool().take((w * h) << usize::from(wide)));
        if f.chroma_format != 0 {
            let (cw, ch) = (w >> sx, h >> sy);
            let cbytes = (cw * ch) << usize::from(wide);
            planes.push(f.plane_pool().take(cbytes));
            planes.push(f.plane_pool().take(cbytes));
        }
        self.out_planes = Some(planes);
    }

    /// Packs newly finalized luma rows `from..to` (and their corresponding chroma rows) into the
    /// output frame planes right after loop filtering, while those rows are still hot in cache.
    fn pack_rows(&mut self, from: usize, to: usize) {
        let Some(planes) = self.out_planes.as_mut() else {
            return;
        };
        if to <= from {
            return;
        }
        let f = self.out.pic();
        let [cl, cr, ct, cb] = f.crop;
        let (w, h) = (f.width - cl - cr, f.height - ct - cb);
        let wide = f.bit_depth > 8;
        let is_u8 = f.is_u8();
        let y0 = from.max(ct);
        let y1 = to.min(ct + h);
        if y0 < y1 {
            if is_u8 {
                crate::plane_copy::append_u8_window(&mut planes[0], self.out.published_plane8(0), f.width, (cl, y0), (w, y1 - y0));
            } else {
                crate::plane_copy::append_u16_window(&mut planes[0], self.out.published_plane(0), f.width, (cl, y0), (w, y1 - y0), wide);
            }
        }
        if f.chroma_format != 0 {
            let (sx, sy) = match f.chroma_format {
                1 => (1, 1),
                2 => (1, 0),
                _ => (0, 0),
            };
            let (cw, ch) = (w >> sx, h >> sy);
            let c_ct = ct >> sy;
            let cy0 = self.out.plane_rows(1, from).max(c_ct);
            let cy1 = self.out.plane_rows(1, to).min(c_ct + ch);
            if cy0 < cy1 {
                for pl in 1..3 {
                    if is_u8 {
                        crate::plane_copy::append_u8_window(&mut planes[pl], self.out.published_plane8(pl), f.cwidth, (cl >> sx, cy0), (cw, cy1 - cy0));
                    } else {
                        crate::plane_copy::append_u16_window(&mut planes[pl], self.out.published_plane(pl), f.cwidth, (cl >> sx, cy0), (cw, cy1 - cy0), wide);
                    }
                }
            }
        }
    }

    /// Builds the finished output frame from the row-by-row packed planes, when output was requested.
    pub(super) fn take_output_frame(&mut self) -> Option<ironav_core::VideoFrame> {
        let mut planes = self.out_planes.take()?;
        let f = self.out.pic();
        let [cl, cr, ct, cb] = f.crop;
        let (w, h) = (f.width - cl - cr, f.height - ct - cb);
        let wide = f.bit_depth > 8;
        let gray = f.chroma_format == 0 && !wide;
        if f.chroma_format == 0 && !gray {
            // monochrome deeper than 8 bits goes out as 4:2:0 with flat chroma
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            let flat = (1u16 << (f.bit_depth - 1)).to_le_bytes();
            for _ in 0..2 {
                planes.push(flat.repeat(cw * ch));
            }
        }
        let layout = match f.chroma_format {
            0 | 1 => ironav_core::PixelFormat::Yuv420p,
            2 => ironav_core::PixelFormat::Yuv422p,
            _ => ironav_core::PixelFormat::Yuv444p,
        };
        let pix_fmt = if gray { ironav_core::PixelFormat::Gray8 } else { layout.with_depth(f.bit_depth as u8).expect("8, 10 or 12 bits") };
        Some(ironav_core::VideoFrame { width: w as u32, height: h as u32, pix_fmt, pts: f.pts, planes })
    }

    pub(super) fn reuse_snap(&mut self, snap: [Vec<u16>; 3], snap8: [Vec<u8>; 3]) {
        self.snap = snap;
        self.snap8 = snap8;
    }

    pub(super) fn into_snap(self) -> ([Vec<u16>; 3], [Vec<u8>; 3]) {
        (self.snap, self.snap8)
    }

    pub(super) fn out(&self) -> &Publisher {
        &self.out
    }

    #[inline(always)]
    pub(super) fn decoded_rows(&self) -> usize {
        self.decoded
    }

    /// Mutable access to the unpublished rows of component `c`, its stride, and starting sample row.
    #[inline(always)]
    pub(super) fn plane_tail(&mut self, c: usize) -> (&mut [u16], usize, usize) {
        self.out.plane_tail(c)
    }

    /// Like [`plane_tail`](Self::plane_tail), also returning the saved unfiltered bottom sample row
    /// of the preceding CTB row.
    #[inline(always)]
    pub(super) fn plane_tail_and_above(&mut self, c: usize) -> (&mut [u16], usize, usize, &[u16]) {
        let (plane, stride, row0) = self.out.plane_tail(c);
        (plane, stride, row0, &self.above[c])
    }

    /// Mutable access to the unpublished rows of 8-bit component `c`, its stride, and starting sample row.
    #[inline(always)]
    pub(super) fn plane8_tail(&mut self, c: usize) -> (&mut [u8], usize, usize) {
        self.out.plane8_tail(c)
    }

    /// Like [`plane8_tail`](Self::plane8_tail), also returning the saved unfiltered bottom sample row
    /// of the preceding CTB row.
    #[inline(always)]
    pub(super) fn plane8_tail_and_above(&mut self, c: usize) -> (&mut [u8], usize, usize, &[u8]) {
        let (plane, stride, row0) = self.out.plane8_tail(c);
        (plane, stride, row0, &self.above8[c])
    }

    /// Greys a failed CTB directly in the unpublished rows of the shared picture.
    pub(super) fn grey_ctb(&mut self, sps: &Sps, rs: usize) {
        let d = self.out.rows();
        let (_, sy) = sps.chroma_shift();
        if self.is_u8() {
            let mut tails = self.out.tails8();
            let [ty, tcb, tcr] = &mut tails;
            super::frame::grey_ctb_u8(sps, rs, [ty, tcb, tcr], [d, d >> sy, d >> sy]);
        } else {
            let mut tails = self.out.tails();
            let [ty, tcb, tcr] = &mut tails;
            super::frame::grey_ctb(sps, rs, [ty, tcb, tcr], [d, d >> sy, d >> sy]);
        }
    }

    /// The first `rows` CTB rows of `pic` are decoded.
    pub(super) fn rows_decoded(&mut self, pic: &mut CurPic, sps: &Sps, pps: &Pps, geo: &Geometry, rows: usize) {
        while self.decoded < rows.min(sps.ctb_h) {
            self.step(pic, sps, pps, geo, self.decoded);
            self.decoded += 1;
        }
    }

    /// All of `pic` is decoded: filters what is left and publishes it all.
    pub(super) fn finish(&mut self, pic: &mut CurPic, sps: &Sps, pps: &Pps, geo: &Geometry) {
        self.rows_decoded(pic, sps, pps, geo, sps.ctb_h);
        if sps.sao && sps.ctb_h != 0 {
            let last = sps.ctb_h - 1;
            if self.is_u8() {
                Self::sao_row_u8(&mut self.snap8, pic, sps, pps, geo, &mut self.out.tails8(), last, self.has_avx2);
            } else {
                Self::sao_row(&mut self.snap, pic, sps, pps, geo, &mut self.out.tails(), last, self.has_avx2);
            }
        }
        let prev = self.out.rows();
        if self.handover && prev < sps.height {
            let planes = self.out.hand_over_planes().into();
            let f = self.out.pic();
            let layout = match f.chroma_format {
                1 => ironav_core::PixelFormat::Yuv420p,
                2 => ironav_core::PixelFormat::Yuv422p,
                _ => ironav_core::PixelFormat::Yuv444p,
            };
            let pix_fmt = layout.with_depth(f.bit_depth as u8).expect("8, 10 or 12 bits");
            let frame = ironav_core::VideoFrame { width: f.width as u32, height: f.height as u32, pix_fmt, pts: f.pts, planes };
            self.out.set_output(frame);
        }
        self.out.advance(sps.height, &pic.frame.mv, pic.mv_row_mask, &pic.pred_mode, pic.w4);
        self.pack_rows(prev, self.out.rows());
    }

    fn step(&mut self, pic: &mut CurPic, sps: &Sps, pps: &Pps, geo: &Geometry, r: usize) {
        let c = 1usize << sps.log2_ctb;
        let (y0, y1) = (r * c, ((r + 1) * c).min(sps.height));
        let d = self.out.rows();
        let (_, sy) = sps.chroma_shift();
        let ncomp = if sps.chroma_format_idc == 0 { 1 } else { 3 };
        let avx2 = self.has_avx2;
        if self.is_u8() {
            let mut tails = self.out.tails8();
            for rs in r * sps.ctb_w..(r + 1) * sps.ctb_w {
                if pic.ctb_slice_addr[rs] < 0 {
                    pic.clear_ctb_meta(sps, rs);
                    let [ty, tcb, tcr] = &mut tails;
                    super::frame::grey_ctb_u8(sps, rs, [ty, tcb, tcr], [d, d >> sy, d >> sy]);
                }
            }
            if r + 1 < sps.ctb_h {
                for k in 0..ncomp {
                    let (s, ph, pw) = plane_dims(pic, sps, k);
                    let b = if y1 == sps.height { ph } else { y1 >> s };
                    let d_k = if k == 0 { d } else { d >> sy };
                    let last_row = b - 1 - d_k;
                    self.above8[k].resize(pw, 0);
                    self.above8[k].copy_from_slice(&tails[k][last_row * pw..(last_row + 1) * pw]);
                }
            }
            if pic.slices.iter().any(|s| !s.deblocking_disabled) {
                let CurPic { frame, edges, pred_mode, nz, nofilter, nofilter_dirty, qp, slices, ctb_slice_idx, ctb_slice_addr, w4, mv_row_mask, .. } = &*pic;
                let db = Deblock { sps, pps, geo, edges, pred_mode, nz, nofilter, has_nofilter: *nofilter_dirty, has_avx2: avx2, qp, mv: &frame.mv, mv_row_mask: *mv_row_mask, slices, ctb_slice_idx, ctb_slice_addr, w4: *w4, width: frame.width, cwidth: frame.cwidth };
                let [ty, tcb, tcr] = &mut tails;
                let planes = &mut [&mut **ty, &mut **tcb, &mut **tcr];
                db.pass_u8::<true>(y0 / 4..y1 / 4, planes, d, d >> sy);
                db.pass_u8::<false>(y0 / 4..y1 / 4, planes, d, d >> sy);
            }
            if sps.sao && r >= 1 {
                Self::sao_row_u8(&mut self.snap8, pic, sps, pps, geo, &mut tails, r - 1, avx2);
            }
        } else {
            let mut tails = self.out.tails();
            for rs in r * sps.ctb_w..(r + 1) * sps.ctb_w {
                if pic.ctb_slice_addr[rs] < 0 {
                    pic.clear_ctb_meta(sps, rs);
                    let [ty, tcb, tcr] = &mut tails;
                    super::frame::grey_ctb(sps, rs, [ty, tcb, tcr], [d, d >> sy, d >> sy]);
                }
            }
            if r + 1 < sps.ctb_h {
                for k in 0..ncomp {
                    let (s, ph, pw) = plane_dims(pic, sps, k);
                    let b = if y1 == sps.height { ph } else { y1 >> s };
                    let d_k = if k == 0 { d } else { d >> sy };
                    let last_row = b - 1 - d_k;
                    self.above[k].resize(pw, 0);
                    self.above[k].copy_from_slice(&tails[k][last_row * pw..(last_row + 1) * pw]);
                }
            }
            if pic.slices.iter().any(|s| !s.deblocking_disabled) {
                let CurPic { frame, edges, pred_mode, nz, nofilter, nofilter_dirty, qp, slices, ctb_slice_idx, ctb_slice_addr, w4, mv_row_mask, .. } = &*pic;
                let db = Deblock { sps, pps, geo, edges, pred_mode, nz, nofilter, has_nofilter: *nofilter_dirty, has_avx2: avx2, qp, mv: &frame.mv, mv_row_mask: *mv_row_mask, slices, ctb_slice_idx, ctb_slice_addr, w4: *w4, width: frame.width, cwidth: frame.cwidth };
                let [ty, tcb, tcr] = &mut tails;
                let planes = &mut [&mut **ty, &mut **tcb, &mut **tcr];
                db.pass::<true>(y0 / 4..y1 / 4, planes, d, d >> sy);
                db.pass::<false>(y0 / 4..y1 / 4, planes, d, d >> sy);
            }
            if sps.sao && r >= 1 {
                Self::sao_row(&mut self.snap, pic, sps, pps, geo, &mut tails, r - 1, avx2);
            }
        }
        // what is final: with SAO the rows above this CTB row; without, the rows of this one less the
        // few that the next row's top edge may change
        let done = if sps.sao { y0 } else { y1 - 4 };
        let prev = self.out.rows();
        self.out.advance(done, &pic.frame.mv, pic.mv_row_mask, &pic.pred_mode, pic.w4);
        self.pack_rows(prev, self.out.rows());
    }

    /// SAO of CTB row `ry`, at the start of the unpublished rows in `tails`.
    #[allow(clippy::too_many_arguments)]
    fn sao_row(snap: &mut [Vec<u16>; 3], pic: &CurPic, sps: &Sps, pps: &Pps, geo: &Geometry, tails: &mut [&mut [u16]; 3], ry: usize, avx2: bool) {
        let ncomp = if sps.chroma_format_idc == 0 { 1 } else { 3 };
        let CurPic { sao, slices, ctb_slice_addr, ctb_slice_idx, .. } = pic;
        let meta = SaoMeta { sao, slices, ctb_slice_addr, ctb_slice_idx };
        let ctbs = &sao[ry * sps.ctb_w..(ry + 1) * sps.ctb_w];
        let has_next = ry + 1 < sps.ctb_h;
        for c in 0..ncomp {
            let (sx, sy) = if c == 0 { (0, 0) } else { sps.chroma_shift() };
            let (pw, ph) = if c == 0 { (pic.frame.width, pic.frame.height) } else { (pic.frame.cwidth, pic.frame.cheight) };
            let bd = if c == 0 { sps.bit_depth_luma } else { sps.bit_depth_chroma };
            let maxv = (1i32 << bd) - 1;
            let ch_ctb = (1usize << sps.log2_ctb) >> sy;
            let cw_ctb = (1usize << sps.log2_ctb) >> sx;
            let y0 = ry * ch_ctb;
            let y1 = (y0 + ch_ctb).min(ph);
            let rows = y1 - y0;
            let scratch = &mut snap[c];
            if ctbs.iter().all(|s| s.kind[c] == 0) {
                if has_next {
                    scratch.resize(scratch.len().max(pw), 0);
                    scratch[..pw].copy_from_slice(&tails[c][(rows - 1) * pw..rows * pw]);
                }
                continue;
            }
            // When no CTB in this row uses edge offset (kind == 2), band offset reads only each
            // pixel in place, so avoid copying the whole CTB row into `snap`.
            if ctbs.iter().all(|s| s.kind[c] != 2) {
                if has_next {
                    scratch.resize(scratch.len().max(pw), 0);
                    scratch[..pw].copy_from_slice(&tails[c][(rows - 1) * pw..rows * pw]);
                }
                let shift = bd - 5;
                for (rx, &s) in ctbs.iter().enumerate() {
                    if s.kind[c] == 1 {
                        let x0 = rx * cw_ctb;
                        let x1 = (x0 + cw_ctb).min(pw);
                        let offs: [i32; 4] = std::array::from_fn(|i| s.offset[c][i] as i32);
                        for y in 0..rows {
                            band_row_in_place(&mut tails[c][y * pw + x0..y * pw + x1], offs, s.band_pos[c] as i32, shift, maxv, avx2);
                        }
                    }
                }
                continue;
            }
            // Slot zero holds the preceding CTB row's last sample row before SAO.
            // Copy this row and at most one deblocked sample row below it.
            scratch.resize((ch_ctb + 2) * pw, 0);
            let copy = (rows + usize::from(has_next)) * pw;
            let end = pw + copy;
            scratch[pw..end].copy_from_slice(&tails[c][..copy]);
            let source = if y0 == 0 { (&scratch[pw..end], 0) } else { (&scratch[..end], y0 - 1) };
            for (rx, &s) in ctbs.iter().enumerate() {
                if s.kind[c] == 0 {
                    continue;
                }
                let x0 = rx * cw_ctb;
                let x1 = (x0 + cw_ctb).min(pw);
                // log2_sao_offset_scale is 0: the range extension that sets it is refused
                let offs: [i32; 4] = std::array::from_fn(|i| s.offset[c][i] as i32);
                sao_ctb(&meta, sps, pps, geo, c, rx, ry, (x0, y0, x1, y1), pw, source, tails[c], y0, offs, maxv, bd, avx2);
            }
            if has_next {
                scratch.copy_within(rows * pw..(rows + 1) * pw, 0);
            }
        }
    }

    /// Native 8-bit SAO of CTB row `ry` (32-wide AVX2 `u8` kernels).
    #[allow(clippy::too_many_arguments)]
    fn sao_row_u8(snap: &mut [Vec<u8>; 3], pic: &CurPic, sps: &Sps, pps: &Pps, geo: &Geometry, tails: &mut [&mut [u8]; 3], ry: usize, avx2: bool) {
        let ncomp = if sps.chroma_format_idc == 0 { 1 } else { 3 };
        let CurPic { sao, slices, ctb_slice_addr, ctb_slice_idx, .. } = pic;
        let meta = SaoMeta { sao, slices, ctb_slice_addr, ctb_slice_idx };
        let ctbs = &sao[ry * sps.ctb_w..(ry + 1) * sps.ctb_w];
        let has_next = ry + 1 < sps.ctb_h;
        for c in 0..ncomp {
            let (sx, sy) = if c == 0 { (0, 0) } else { sps.chroma_shift() };
            let (pw, ph) = if c == 0 { (pic.frame.width, pic.frame.height) } else { (pic.frame.cwidth, pic.frame.cheight) };
            let ch_ctb = (1usize << sps.log2_ctb) >> sy;
            let cw_ctb = (1usize << sps.log2_ctb) >> sx;
            let y0 = ry * ch_ctb;
            let y1 = (y0 + ch_ctb).min(ph);
            let rows = y1 - y0;
            let scratch = &mut snap[c];
            if ctbs.iter().all(|s| s.kind[c] == 0) {
                if has_next {
                    scratch.resize(scratch.len().max(pw), 0);
                    scratch[..pw].copy_from_slice(&tails[c][(rows - 1) * pw..rows * pw]);
                }
                continue;
            }
            if ctbs.iter().all(|s| s.kind[c] != 2) {
                if has_next {
                    scratch.resize(scratch.len().max(pw), 0);
                    scratch[..pw].copy_from_slice(&tails[c][(rows - 1) * pw..rows * pw]);
                }
                for (rx, &s) in ctbs.iter().enumerate() {
                    if s.kind[c] == 1 {
                        let x0 = rx * cw_ctb;
                        let x1 = (x0 + cw_ctb).min(pw);
                        let offs: [i32; 4] = std::array::from_fn(|i| s.offset[c][i] as i32);
                        for y in 0..rows {
                            band_row_in_place_u8(&mut tails[c][y * pw + x0..y * pw + x1], offs, s.band_pos[c] as i32, avx2);
                        }
                    }
                }
                continue;
            }
            scratch.resize((ch_ctb + 2) * pw, 0);
            let copy = (rows + usize::from(has_next)) * pw;
            let end = pw + copy;
            scratch[pw..end].copy_from_slice(&tails[c][..copy]);
            let source = if y0 == 0 { (&scratch[pw..end], 0) } else { (&scratch[..end], y0 - 1) };
            for (rx, &s) in ctbs.iter().enumerate() {
                if s.kind[c] == 0 {
                    continue;
                }
                let x0 = rx * cw_ctb;
                let x1 = (x0 + cw_ctb).min(pw);
                let offs: [i32; 4] = std::array::from_fn(|i| s.offset[c][i] as i32);
                sao_ctb_u8(&meta, sps, pps, geo, c, rx, ry, (x0, y0, x1, y1), pw, source, tails[c], y0, offs, avx2);
            }
            if has_next {
                scratch.copy_within(rows * pw..(rows + 1) * pw, 0);
            }
        }
    }
}

/// The vertical shift, height and width of component `c` of `pic`.
fn plane_dims(pic: &CurPic, sps: &Sps, c: usize) -> (usize, usize, usize) {
    if c == 0 {
        (0, pic.frame.height, pic.frame.width)
    } else {
        (sps.chroma_shift().1, pic.frame.cheight, pic.frame.cwidth)
    }
}

fn mv_far(a: [i16; 2], b: [i16; 2]) -> bool {
    (a[0] as i32 - b[0] as i32).abs() >= 4 || (a[1] as i32 - b[1] as i32).abs() >= 4
}

/// Whether the motion on the two sides of an edge calls for filtering (8.7.2.4).
fn motion_differs(a: &MvField, b: &MvField) -> bool {
    let (na, nb) = ((a.pred & 3).count_ones(), (b.pred & 3).count_ones());
    if na != nb {
        return true;
    }
    if na == 1 {
        let (la, lb) = (if a.uses(0) { 0 } else { 1 }, if b.uses(0) { 0 } else { 1 });
        return a.ref_poc[la] != b.ref_poc[lb] || mv_far(a.mv[la], b.mv[lb]);
    }
    if na == 0 {
        return false;
    }
    let (a0, a1, b0, b1) = (a.ref_poc[0], a.ref_poc[1], b.ref_poc[0], b.ref_poc[1]);
    if !((a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0)) {
        return true;
    }
    if a0 != a1 {
        if a0 == b0 {
            mv_far(a.mv[0], b.mv[0]) || mv_far(a.mv[1], b.mv[1])
        } else {
            mv_far(a.mv[0], b.mv[1]) || mv_far(a.mv[1], b.mv[0])
        }
    } else {
        (mv_far(a.mv[0], b.mv[0]) || mv_far(a.mv[1], b.mv[1])) && (mv_far(a.mv[0], b.mv[1]) || mv_far(a.mv[1], b.mv[0]))
    }
}

fn chroma_qp(qpi: i32, chroma_format: u32) -> i32 {
    if chroma_format == 1 {
        if qpi < 30 {
            qpi
        } else if qpi >= 44 {
            qpi - 6
        } else {
            QP_C_TABLE[(qpi - 30) as usize] as i32
        }
    } else {
        qpi.min(51)
    }
}

/// Filters one 4-line luma edge segment. `pos` is the index of the first q0 sample.
#[allow(clippy::too_many_arguments)]
fn luma_segment<const VERTICAL: bool>(p: &mut [u16], pos: usize, width: usize, bs: u8, qpl: i32, beta_off: i32, tc_off: i32, bd: u32, no_p: bool, no_q: bool) {
    let q = (qpl + (beta_off << 1)).clamp(0, 51);
    let beta = (BETA_TABLE[q as usize] as i32) << (bd - 8);
    let q = (qpl + 2 * (bs as i32 - 1) + (tc_off << 1)).clamp(0, 53);
    let tc = (TC_TABLE[q as usize] as i32) << (bd - 8);
    if beta == 0 || tc == 0 {
        return;
    }
    // Load only lines 0 and 3 first so edges that fail the beta threshold skip lines 1 and 2.
    let (win, mut s0, mut s3) = if VERTICAL {
        let win = &mut p[pos - 4..pos + 3 * width + 4];
        let load = |r: usize| -> [i32; 8] {
            let row = &win[r..r + 8];
            [row[0] as i32, row[1] as i32, row[2] as i32, row[3] as i32, row[4] as i32, row[5] as i32, row[6] as i32, row[7] as i32]
        };
        let (l0, l3) = (load(0), load(3 * width));
        (win, l0, l3)
    } else {
        let base = pos - 4 * width;
        let win = &mut p[base..base + 7 * width + 4];
        let mut l0 = [0i32; 8];
        let mut l3 = [0i32; 8];
        for k in 1..7 {
            let row = &win[k * width..k * width + 4];
            l0[k] = row[0] as i32;
            l3[k] = row[3] as i32;
        }
        (win, l0, l3)
    };
    let dp0 = (s0[1] - 2 * s0[2] + s0[3]).abs();
    let dq0 = (s0[6] - 2 * s0[5] + s0[4]).abs();
    let dp3 = (s3[1] - 2 * s3[2] + s3[3]).abs();
    let dq3 = (s3[6] - 2 * s3[5] + s3[4]).abs();
    let (dpq0, dpq3) = (dp0 + dq0, dp3 + dq3);
    if dpq0 + dpq3 >= beta {
        return;
    }
    let (s1, s2) = if VERTICAL {
        let load = |r: usize| -> [i32; 8] {
            let row = &win[r..r + 8];
            [row[0] as i32, row[1] as i32, row[2] as i32, row[3] as i32, row[4] as i32, row[5] as i32, row[6] as i32, row[7] as i32]
        };
        (load(width), load(2 * width))
    } else {
        let r0 = &win[0..4];
        let r7 = &win[7 * width..7 * width + 4];
        s0[0] = r0[0] as i32;
        s0[7] = r7[0] as i32;
        s3[0] = r0[3] as i32;
        s3[7] = r7[3] as i32;
        let mut l1 = [0i32; 8];
        let mut l2 = [0i32; 8];
        l1[0] = r0[1] as i32;
        l2[0] = r0[2] as i32;
        for k in 1..7 {
            let row = &win[k * width..k * width + 4];
            l1[k] = row[1] as i32;
            l2[k] = row[2] as i32;
        }
        l1[7] = r7[1] as i32;
        l2[7] = r7[2] as i32;
        (l1, l2)
    };
    let s = [s0, s1, s2, s3];
    let strong_line = |l: &[i32; 8], dpq: i32| -> bool { 2 * dpq < (beta >> 2) && (l[0] - l[3]).abs() + (l[4] - l[7]).abs() < (beta >> 3) && (l[3] - l[4]).abs() < ((5 * tc + 1) >> 1) };
    let strong = strong_line(&s[0], dpq0) && strong_line(&s[3], dpq3);
    let side = (beta + (beta >> 1)) >> 3;
    let (de_p, de_q) = (dp0 + dp3 < side, dq0 + dq3 < side);
    let maxv = (1i32 << bd) - 1;
    let tc2 = 2 * tc;
    let tc_half = tc >> 1;
    for (l, &[p3, p2, p1, p0, q0, q1, q2, q3]) in s.iter().enumerate() {
        let mut put = |k: usize, v: i32| {
            if VERTICAL {
                win[l * width + k] = v as u16;
            } else {
                win[k * width + l] = v as u16;
            }
        };
        if strong {
            if !no_p {
                put(3, ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3).clamp(p0 - tc2, p0 + tc2));
                put(2, ((p2 + p1 + p0 + q0 + 2) >> 2).clamp(p1 - tc2, p1 + tc2));
                put(1, ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3).clamp(p2 - tc2, p2 + tc2));
            }
            if !no_q {
                put(4, ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3).clamp(q0 - tc2, q0 + tc2));
                put(5, ((p0 + q0 + q1 + q2 + 2) >> 2).clamp(q1 - tc2, q1 + tc2));
                put(6, ((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3).clamp(q2 - tc2, q2 + tc2));
            }
        } else {
            let mut delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() >= tc * 10 {
                continue;
            }
            delta = delta.clamp(-tc, tc);
            if !no_p {
                put(3, (p0 + delta).clamp(0, maxv));
                if de_p {
                    let dp = ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-tc_half, tc_half);
                    put(2, (p1 + dp).clamp(0, maxv));
                }
            }
            if !no_q {
                put(4, (q0 - delta).clamp(0, maxv));
                if de_q {
                    let dq = ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-tc_half, tc_half);
                    put(5, (q1 + dq).clamp(0, maxv));
                }
            }
        }
    }
}

/// `luma_segment`, by NEON where the samples fit its 16-bit lanes.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn luma_segment_dispatch<const VERTICAL: bool>(p: &mut [u16], pos: usize, width: usize, bs: u8, qpl: i32, beta_off: i32, tc_off: i32, bd: u32, no_p: bool, no_q: bool) {
    #[cfg(target_arch = "aarch64")]
    if bd <= 10 {
        return luma_segment_neon::<VERTICAL, u16>(p, pos, width, bs, qpl, beta_off, tc_off, bd, no_p, no_q);
    }
    luma_segment::<VERTICAL>(p, pos, width, bs, qpl, beta_off, tc_off, bd, no_p, no_q);
}

/// `luma_segment_u8`, by NEON where there is one.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn luma_segment_u8_dispatch<const VERTICAL: bool>(p: &mut [u8], pos: usize, width: usize, bs: u8, qpl: i32, beta_off: i32, tc_off: i32, no_p: bool, no_q: bool) {
    #[cfg(target_arch = "aarch64")]
    luma_segment_neon::<VERTICAL, u8>(p, pos, width, bs, qpl, beta_off, tc_off, 8, no_p, no_q);
    #[cfg(not(target_arch = "aarch64"))]
    luma_segment_u8::<VERTICAL>(p, pos, width, bs, qpl, beta_off, tc_off, no_p, no_q);
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn luma_segment_neon<const VERTICAL: bool, P: super::neon::Pixel>(p: &mut [P], pos: usize, width: usize, bs: u8, qpl: i32, beta_off: i32, tc_off: i32, bd: u32, no_p: bool, no_q: bool) {
    let q = (qpl + (beta_off << 1)).clamp(0, 51);
    let beta = (BETA_TABLE[q as usize] as i32) << (bd - 8);
    let q = (qpl + 2 * (bs as i32 - 1) + (tc_off << 1)).clamp(0, 53);
    let tc = (TC_TABLE[q as usize] as i32) << (bd - 8);
    if beta != 0 && tc != 0 {
        super::neon::luma_edge::<VERTICAL, P>(p, pos, width, beta, tc, (1 << bd) - 1, no_p, no_q);
    }
}

#[allow(clippy::too_many_arguments)]
fn chroma_segment(p: &mut [u16], pos: usize, across: isize, along: isize, lines: isize, qpc: i32, tc_off: i32, bd: u32, no_p: bool, no_q: bool) {
    let q = (qpc + 2 + (tc_off << 1)).clamp(0, 53);
    let tc = (TC_TABLE[q as usize] as i32) << (bd - 8);
    if tc == 0 || (no_p && no_q) {
        return;
    }
    let maxv = (1i32 << bd) - 1;
    // Fast unrolled path for 2-line 4:2:0 horizontal (`along == 1`) or vertical (`across == 1`) edges.
    if lines == 2 && along == 1 {
        let s = across;
        let ptr = p.as_mut_ptr();
        // SAFETY: caller guarantees `[pos - 2*s .. pos + s + 1]` is in-bounds.
        unsafe {
            for l in 0..2isize {
                let b = ptr.offset(pos as isize + l);
                let p1 = *b.offset(-2 * s) as i32;
                let p0 = *b.offset(-s) as i32;
                let q0 = *b as i32;
                let q1 = *b.offset(s) as i32;
                let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
                if !no_p {
                    *b.offset(-s) = (p0 + delta).clamp(0, maxv) as u16;
                }
                if !no_q {
                    *b = (q0 - delta).clamp(0, maxv) as u16;
                }
            }
        }
        return;
    }
    if lines == 2 && across == 1 {
        let s = along;
        let ptr = p.as_mut_ptr();
        // SAFETY: caller guarantees `[pos - 2 .. pos + s + 2]` is in-bounds.
        unsafe {
            for l in 0..2isize {
                let b = ptr.offset(pos as isize + l * s);
                let p1 = *b.offset(-2) as i32;
                let p0 = *b.offset(-1) as i32;
                let q0 = *b as i32;
                let q1 = *b.offset(1) as i32;
                let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
                if !no_p {
                    *b.offset(-1) = (p0 + delta).clamp(0, maxv) as u16;
                }
                if !no_q {
                    *b = (q0 - delta).clamp(0, maxv) as u16;
                }
            }
        }
        return;
    }
    for l in 0..lines {
        let base = pos as isize + l * along;
        let ix = |k: isize| (base + k * across) as usize;
        let (p0, p1, q0, q1) = (p[ix(-1)] as i32, p[ix(-2)] as i32, p[ix(0)] as i32, p[ix(1)] as i32);
        let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if !no_p {
            p[ix(-1)] = (p0 + delta).clamp(0, maxv) as u16;
        }
        if !no_q {
            p[ix(0)] = (q0 - delta).clamp(0, maxv) as u16;
        }
    }
}

/// Scalar 8-bit `u8` 4-line luma edge segment filter.
#[allow(clippy::too_many_arguments)]
fn luma_segment_u8<const VERTICAL: bool>(p: &mut [u8], pos: usize, width: usize, bs: u8, qpl: i32, beta_off: i32, tc_off: i32, no_p: bool, no_q: bool) {
    let q = (qpl + (beta_off << 1)).clamp(0, 51);
    let beta = BETA_TABLE[q as usize] as i32;
    let q = (qpl + 2 * (bs as i32 - 1) + (tc_off << 1)).clamp(0, 53);
    let tc = TC_TABLE[q as usize] as i32;
    if beta == 0 || tc == 0 {
        return;
    }
    let (win, mut s0, mut s3) = if VERTICAL {
        let win = &mut p[pos - 4..pos + 3 * width + 4];
        let load = |r: usize| -> [i32; 8] {
            let row = &win[r..r + 8];
            [row[0] as i32, row[1] as i32, row[2] as i32, row[3] as i32, row[4] as i32, row[5] as i32, row[6] as i32, row[7] as i32]
        };
        let (l0, l3) = (load(0), load(3 * width));
        (win, l0, l3)
    } else {
        let base = pos - 4 * width;
        let win = &mut p[base..base + 7 * width + 4];
        let mut l0 = [0i32; 8];
        let mut l3 = [0i32; 8];
        for k in 1..7 {
            let row = &win[k * width..k * width + 4];
            l0[k] = row[0] as i32;
            l3[k] = row[3] as i32;
        }
        (win, l0, l3)
    };
    let dp0 = (s0[1] - 2 * s0[2] + s0[3]).abs();
    let dq0 = (s0[6] - 2 * s0[5] + s0[4]).abs();
    let dp3 = (s3[1] - 2 * s3[2] + s3[3]).abs();
    let dq3 = (s3[6] - 2 * s3[5] + s3[4]).abs();
    let (dpq0, dpq3) = (dp0 + dq0, dp3 + dq3);
    if dpq0 + dpq3 >= beta {
        return;
    }
    let (s1, s2) = if VERTICAL {
        let load = |r: usize| -> [i32; 8] {
            let row = &win[r..r + 8];
            [row[0] as i32, row[1] as i32, row[2] as i32, row[3] as i32, row[4] as i32, row[5] as i32, row[6] as i32, row[7] as i32]
        };
        (load(width), load(2 * width))
    } else {
        let r0 = &win[0..4];
        let r7 = &win[7 * width..7 * width + 4];
        s0[0] = r0[0] as i32;
        s0[7] = r7[0] as i32;
        s3[0] = r0[3] as i32;
        s3[7] = r7[3] as i32;
        let mut l1 = [0i32; 8];
        let mut l2 = [0i32; 8];
        l1[0] = r0[1] as i32;
        l2[0] = r0[2] as i32;
        for k in 1..7 {
            let row = &win[k * width..k * width + 4];
            l1[k] = row[1] as i32;
            l2[k] = row[2] as i32;
        }
        l1[7] = r7[1] as i32;
        l2[7] = r7[2] as i32;
        (l1, l2)
    };
    let s = [s0, s1, s2, s3];
    let strong_line = |l: &[i32; 8], dpq: i32| -> bool { 2 * dpq < (beta >> 2) && (l[0] - l[3]).abs() + (l[4] - l[7]).abs() < (beta >> 3) && (l[3] - l[4]).abs() < ((5 * tc + 1) >> 1) };
    let strong = strong_line(&s[0], dpq0) && strong_line(&s[3], dpq3);
    let side = (beta + (beta >> 1)) >> 3;
    let (de_p, de_q) = (dp0 + dp3 < side, dq0 + dq3 < side);
    let tc2 = 2 * tc;
    let tc_half = tc >> 1;
    for (l, &[p3, p2, p1, p0, q0, q1, q2, q3]) in s.iter().enumerate() {
        let mut put = |k: usize, v: i32| {
            if VERTICAL {
                win[l * width + k] = v as u8;
            } else {
                win[k * width + l] = v as u8;
            }
        };
        if strong {
            if !no_p {
                put(3, ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3).clamp(p0 - tc2, p0 + tc2));
                put(2, ((p2 + p1 + p0 + q0 + 2) >> 2).clamp(p1 - tc2, p1 + tc2));
                put(1, ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3).clamp(p2 - tc2, p2 + tc2));
            }
            if !no_q {
                put(4, ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3).clamp(q0 - tc2, q0 + tc2));
                put(5, ((p0 + q0 + q1 + q2 + 2) >> 2).clamp(q1 - tc2, q1 + tc2));
                put(6, ((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3).clamp(q2 - tc2, q2 + tc2));
            }
        } else {
            let mut delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() >= tc * 10 {
                continue;
            }
            delta = delta.clamp(-tc, tc);
            if !no_p {
                put(3, (p0 + delta).clamp(0, 255));
                if de_p {
                    let dp = ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-tc_half, tc_half);
                    put(2, (p1 + dp).clamp(0, 255));
                }
            }
            if !no_q {
                put(4, (q0 - delta).clamp(0, 255));
                if de_q {
                    let dq = ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-tc_half, tc_half);
                    put(5, (q1 + dq).clamp(0, 255));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn chroma_segment_u8(p: &mut [u8], pos: usize, across: isize, along: isize, lines: isize, qpc: i32, tc_off: i32, no_p: bool, no_q: bool) {
    let q = (qpc + 2 + (tc_off << 1)).clamp(0, 53);
    let tc = TC_TABLE[q as usize] as i32;
    if tc == 0 || (no_p && no_q) {
        return;
    }
    if lines == 2 && along == 1 {
        let s = across;
        let ptr = p.as_mut_ptr();
        // SAFETY: caller guarantees `[pos - 2*s .. pos + s + 1]` is in-bounds.
        unsafe {
            for l in 0..2isize {
                let b = ptr.offset(pos as isize + l);
                let p1 = *b.offset(-2 * s) as i32;
                let p0 = *b.offset(-s) as i32;
                let q0 = *b as i32;
                let q1 = *b.offset(s) as i32;
                let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
                if !no_p {
                    *b.offset(-s) = (p0 + delta).clamp(0, 255) as u8;
                }
                if !no_q {
                    *b = (q0 - delta).clamp(0, 255) as u8;
                }
            }
        }
        return;
    }
    if lines == 2 && across == 1 {
        let s = along;
        let ptr = p.as_mut_ptr();
        // SAFETY: caller guarantees `[pos - 2 .. pos + s + 2]` is in-bounds.
        unsafe {
            for l in 0..2isize {
                let b = ptr.offset(pos as isize + l * s);
                let p1 = *b.offset(-2) as i32;
                let p0 = *b.offset(-1) as i32;
                let q0 = *b as i32;
                let q1 = *b.offset(1) as i32;
                let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
                if !no_p {
                    *b.offset(-1) = (p0 + delta).clamp(0, 255) as u8;
                }
                if !no_q {
                    *b = (q0 - delta).clamp(0, 255) as u8;
                }
            }
        }
        return;
    }
    for l in 0..lines {
        let base = pos as isize + l * along;
        let ix = |k: isize| (base + k * across) as usize;
        let (p0, p1, q0, q1) = (p[ix(-1)] as i32, p[ix(-2)] as i32, p[ix(0)] as i32, p[ix(1)] as i32);
        let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if !no_p {
            p[ix(-1)] = (p0 + delta).clamp(0, 255) as u8;
        }
        if !no_q {
            p[ix(0)] = (q0 - delta).clamp(0, 255) as u8;
        }
    }
}

/// What the deblocking filter reads about a picture besides its samples.
struct Deblock<'a> {
    sps: &'a Sps,
    pps: &'a Pps,
    geo: &'a Geometry,
    edges: &'a [u8],
    pred_mode: &'a [u8],
    nz: &'a [u8],
    nofilter: &'a [u8],
    has_nofilter: bool,
    has_avx2: bool,
    qp: &'a [i8],
    mv: &'a [MvField],
    mv_row_mask: usize,
    slices: &'a [SliceInfo],
    ctb_slice_idx: &'a [u16],
    ctb_slice_addr: &'a [i32],
    w4: usize,
    width: usize,
    cwidth: usize,
}

impl Deblock<'_> {
    /// Filters the edges of one direction whose second block lies in rows `y4s` of the 4x4 grid. `planes`
    /// hold the samples from luma row `row0` and chroma row `crow0` on.
    fn pass<const VERTICAL: bool>(&self, y4s: std::ops::Range<usize>, planes: &mut [&mut [u16]; 3], row0: usize, crow0: usize) {
        #[cfg(target_arch = "x86_64")]
        if self.sps.bit_depth_luma <= 10 && self.has_avx2 {
            // SAFETY: caller verified AVX2; `bd_y <= 10` fits `i16`.
            return unsafe { self.pass_avx2::<VERTICAL>(y4s, planes, row0, crow0) };
        }
        self.pass_impl::<VERTICAL, false>(y4s, planes, row0, crow0);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn pass_avx2<const VERTICAL: bool>(&self, y4s: std::ops::Range<usize>, planes: &mut [&mut [u16]; 3], row0: usize, crow0: usize) {
        self.pass_impl::<VERTICAL, true>(y4s, planes, row0, crow0);
    }

    fn pass_u8<const VERTICAL: bool>(&self, y4s: std::ops::Range<usize>, planes: &mut [&mut [u8]; 3], row0: usize, crow0: usize) {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2 {
            // SAFETY: caller verified AVX2.
            return unsafe { self.pass_u8_avx2::<VERTICAL>(y4s, planes, row0, crow0) };
        }
        self.pass_u8_impl::<VERTICAL, false>(y4s, planes, row0, crow0);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn pass_u8_avx2<const VERTICAL: bool>(&self, y4s: std::ops::Range<usize>, planes: &mut [&mut [u8]; 3], row0: usize, crow0: usize) {
        self.pass_u8_impl::<VERTICAL, true>(y4s, planes, row0, crow0);
    }

    #[inline(always)]
    fn pass_u8_impl<const VERTICAL: bool, const SIMD: bool>(&self, y4s: std::ops::Range<usize>, planes: &mut [&mut [u8]; 3], row0: usize, crow0: usize) {
        let single_slice = self.slices.len() == 1;
        if single_slice && self.slices[0].deblocking_disabled {
            return;
        }
        let (sps, pps, geo) = (self.sps, self.pps, self.geo);
        let (w4, l) = (self.w4, sps.log2_ctb);
        let chroma = sps.chroma_format_idc != 0;
        let (sx, sy) = sps.chroma_shift();
        let (width, cwidth) = (self.width, self.cwidth);
        let check_tiles = !pps.loop_filter_across_tiles;
        let (first_x, step_x, first_y, step_y) = if VERTICAL {
            (2, 2, y4s.start, 1)
        } else {
            (0, 1, y4s.start.max(2).next_multiple_of(2), 2)
        };
        let (tu_flag, pu_flag, neighbour) = if VERTICAL { (EDGE_TU_V, EDGE_PU_V, 1) } else { (EDGE_TU_H, EDGE_PU_H, w4) };
        let (chroma_across, chroma_along) = if VERTICAL { (1isize, cwidth as isize) } else { (cwidth as isize, 1isize) };
        for y4 in (first_y..y4s.end).step_by(step_y) {
            let y = y4 * 4;
            let q_ctb_row = (y >> l) * sps.ctb_w;
            let p_ctb_row = if VERTICAL { q_ctb_row } else { ((y - 1) >> l) * sps.ctb_w };
            let mv_row_q = (y4 & self.mv_row_mask) * w4;
            let mv_row_p = if VERTICAL { mv_row_q } else { ((y4 - 1) & self.mv_row_mask) * w4 };
            let row_iq = y4 * w4;
            for x4 in (first_x..w4).step_by(step_x) {
                let iq = row_iq + x4;
                let flags = self.edges[iq];
                if flags & (tu_flag | pu_flag) == 0 {
                    continue;
                }
                let x = x4 * 4;
                let ip = iq - neighbour;
                let sq = if single_slice {
                    if check_tiles {
                        let xp = if VERTICAL { x - 1 } else { x };
                        let crs_q = q_ctb_row + (x >> l);
                        let crs_p = p_ctb_row + (xp >> l);
                        if crs_p != crs_q && geo.tile_id[geo.rs_to_ts[crs_p]] != geo.tile_id[geo.rs_to_ts[crs_q]] {
                            continue;
                        }
                    }
                    &self.slices[0]
                } else {
                    let xp = if VERTICAL { x - 1 } else { x };
                    let crs_q = q_ctb_row + (x >> l);
                    let crs_p = p_ctb_row + (xp >> l);
                    let sq = &self.slices[self.ctb_slice_idx[crs_q] as usize];
                    if sq.deblocking_disabled {
                        continue;
                    }
                    if crs_p != crs_q {
                        if self.ctb_slice_addr[crs_p] != self.ctb_slice_addr[crs_q] && !sq.loop_filter_across_slices {
                            continue;
                        }
                        if check_tiles && geo.tile_id[geo.rs_to_ts[crs_p]] != geo.tile_id[geo.rs_to_ts[crs_q]] {
                            continue;
                        }
                    }
                    sq
                };
                let (pm_p, pm_q) = (self.pred_mode[ip], self.pred_mode[iq]);
                let bs = if pm_p == PRED_INTRA || pm_q == PRED_INTRA {
                    2
                } else if (flags & tu_flag != 0 && (self.nz[ip] != 0 || self.nz[iq] != 0))
                    || pm_p != pm_q
                    || (pm_p == PRED_INTER && {
                        let (ip_mv, iq_mv) = if VERTICAL { (mv_row_q + x4 - 1, mv_row_q + x4) } else { (mv_row_p + x4, mv_row_q + x4) };
                        motion_differs(&self.mv[ip_mv], &self.mv[iq_mv])
                    })
                {
                    1
                } else {
                    0
                };
                if bs == 0 {
                    continue;
                }
                let (no_p, no_q) = if self.has_nofilter { (self.nofilter[ip] != 0, self.nofilter[iq] != 0) } else { (false, false) };
                let qpl = (self.qp[ip] as i32 + self.qp[iq] as i32 + 1) >> 1;
                #[cfg(target_arch = "x86_64")]
                if SIMD {
                    unsafe { x86::luma_segment_simd_u8::<VERTICAL>(planes[0], (y - row0) * width + x, width, bs, qpl, sq.beta_offset_div2, sq.tc_offset_div2, no_p, no_q) };
                } else {
                    luma_segment_u8::<VERTICAL>(planes[0], (y - row0) * width + x, width, bs, qpl, sq.beta_offset_div2, sq.tc_offset_div2, no_p, no_q);
                }
                #[cfg(not(target_arch = "x86_64"))]
                luma_segment_u8_dispatch::<VERTICAL>(planes[0], (y - row0) * width + x, width, bs, qpl, sq.beta_offset_div2, sq.tc_offset_div2, no_p, no_q);
                if bs == 2 && chroma {
                    let on_chroma_grid = if VERTICAL { x % (8 << sx) == 0 } else { y % (8 << sy) == 0 };
                    if on_chroma_grid {
                        let lines = 4 >> if VERTICAL { sy } else { sx };
                        for c in 1..3 {
                            let off = if c == 1 { pps.cb_qp_offset } else { pps.cr_qp_offset };
                            let qpc = chroma_qp(qpl + off, sps.chroma_format_idc);
                            chroma_segment_u8(planes[c], ((y >> sy) - crow0) * cwidth + (x >> sx), chroma_across, chroma_along, lines, qpc, sq.tc_offset_div2, no_p, no_q);
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn pass_impl<const VERTICAL: bool, const SIMD: bool>(&self, y4s: std::ops::Range<usize>, planes: &mut [&mut [u16]; 3], row0: usize, crow0: usize) {
        let single_slice = self.slices.len() == 1;
        if single_slice && self.slices[0].deblocking_disabled {
            return;
        }
        let (sps, pps, geo) = (self.sps, self.pps, self.geo);
        let (w4, l) = (self.w4, sps.log2_ctb);
        let (bd_y, bd_c) = (sps.bit_depth_luma, sps.bit_depth_chroma);
        let chroma = sps.chroma_format_idc != 0;
        let (sx, sy) = sps.chroma_shift();
        let (width, cwidth) = (self.width, self.cwidth);
        let check_tiles = !pps.loop_filter_across_tiles;
        let (first_x, step_x, first_y, step_y) = if VERTICAL {
            (2, 2, y4s.start, 1)
        } else {
            (0, 1, y4s.start.max(2).next_multiple_of(2), 2)
        };
        let (tu_flag, pu_flag, neighbour) = if VERTICAL { (EDGE_TU_V, EDGE_PU_V, 1) } else { (EDGE_TU_H, EDGE_PU_H, w4) };
        let (chroma_across, chroma_along) = if VERTICAL { (1isize, cwidth as isize) } else { (cwidth as isize, 1isize) };
        for y4 in (first_y..y4s.end).step_by(step_y) {
            let y = y4 * 4;
            let q_ctb_row = (y >> l) * sps.ctb_w;
            let p_ctb_row = if VERTICAL { q_ctb_row } else { ((y - 1) >> l) * sps.ctb_w };
            let mv_row_q = (y4 & self.mv_row_mask) * w4;
            let mv_row_p = if VERTICAL { mv_row_q } else { ((y4 - 1) & self.mv_row_mask) * w4 };
            let row_iq = y4 * w4;
            for x4 in (first_x..w4).step_by(step_x) {
                let iq = row_iq + x4;
                let flags = self.edges[iq];
                if flags & (tu_flag | pu_flag) == 0 {
                    continue;
                }
                let x = x4 * 4;
                let ip = iq - neighbour;
                let sq = if single_slice {
                    if check_tiles {
                        let xp = if VERTICAL { x - 1 } else { x };
                        let crs_q = q_ctb_row + (x >> l);
                        let crs_p = p_ctb_row + (xp >> l);
                        if crs_p != crs_q && geo.tile_id[geo.rs_to_ts[crs_p]] != geo.tile_id[geo.rs_to_ts[crs_q]] {
                            continue;
                        }
                    }
                    &self.slices[0]
                } else {
                    let xp = if VERTICAL { x - 1 } else { x };
                    let crs_q = q_ctb_row + (x >> l);
                    let crs_p = p_ctb_row + (xp >> l);
                    let sq = &self.slices[self.ctb_slice_idx[crs_q] as usize];
                    if sq.deblocking_disabled {
                        continue;
                    }
                    if crs_p != crs_q {
                        if self.ctb_slice_addr[crs_p] != self.ctb_slice_addr[crs_q] && !sq.loop_filter_across_slices {
                            continue;
                        }
                        if check_tiles && geo.tile_id[geo.rs_to_ts[crs_p]] != geo.tile_id[geo.rs_to_ts[crs_q]] {
                            continue;
                        }
                    }
                    sq
                };
                let (pm_p, pm_q) = (self.pred_mode[ip], self.pred_mode[iq]);
                let bs = if pm_p == PRED_INTRA || pm_q == PRED_INTRA {
                    2
                } else if (flags & tu_flag != 0 && (self.nz[ip] != 0 || self.nz[iq] != 0))
                    || pm_p != pm_q
                    || (pm_p == PRED_INTER && {
                        let (ip_mv, iq_mv) = if VERTICAL { (mv_row_q + x4 - 1, mv_row_q + x4) } else { (mv_row_p + x4, mv_row_q + x4) };
                        motion_differs(&self.mv[ip_mv], &self.mv[iq_mv])
                    })
                {
                    1
                } else {
                    0
                };
                if bs == 0 {
                    continue;
                }
                let (no_p, no_q) = if self.has_nofilter { (self.nofilter[ip] != 0, self.nofilter[iq] != 0) } else { (false, false) };
                let qpl = (self.qp[ip] as i32 + self.qp[iq] as i32 + 1) >> 1;
                #[cfg(target_arch = "x86_64")]
                if SIMD {
                    // SAFETY: `pass_avx2` only sets `SIMD = true` when AVX2 is enabled and `bd_y <= 10`.
                    unsafe { x86::luma_segment_simd::<VERTICAL>(planes[0], (y - row0) * width + x, width, bs, qpl, sq.beta_offset_div2, sq.tc_offset_div2, bd_y, no_p, no_q) };
                } else {
                    luma_segment::<VERTICAL>(planes[0], (y - row0) * width + x, width, bs, qpl, sq.beta_offset_div2, sq.tc_offset_div2, bd_y, no_p, no_q);
                }
                #[cfg(not(target_arch = "x86_64"))]
                luma_segment_dispatch::<VERTICAL>(planes[0], (y - row0) * width + x, width, bs, qpl, sq.beta_offset_div2, sq.tc_offset_div2, bd_y, no_p, no_q);
                if bs == 2 && chroma {
                    // chroma edges lie on an 8-sample chroma grid; this luma segment covers 4 luma lines of it
                    let on_chroma_grid = if VERTICAL { x % (8 << sx) == 0 } else { y % (8 << sy) == 0 };
                    if on_chroma_grid {
                        let lines = 4 >> if VERTICAL { sy } else { sx };
                        for c in 1..3 {
                            let off = if c == 1 { pps.cb_qp_offset } else { pps.cr_qp_offset };
                            let qpc = chroma_qp(qpl + off, sps.chroma_format_idc);
                            chroma_segment(planes[c], ((y >> sy) - crow0) * cwidth + (x >> sx), chroma_across, chroma_along, lines, qpc, sq.tc_offset_div2, bd_c, no_p, no_q);
                        }
                    }
                }
            }
        }
    }
}

/// Deblocks a whole picture in place.
pub(super) fn deblock(pic: &mut CurPic, sps: &Sps, pps: &Pps, geo: &Geometry) {
    let h4 = pic.h4;
    let w4 = pic.w4;
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    let CurPic { frame, edges, pred_mode, nz, nofilter, nofilter_dirty, qp, slices, ctb_slice_idx, ctb_slice_addr, mv_row_mask, .. } = pic;
    let [pl_y, pl_cb, pl_cr] = &mut frame.planes;
    let (width, cwidth) = (frame.width, frame.cwidth);
    let db = Deblock { sps, pps, geo, edges, pred_mode, nz, nofilter, has_nofilter: *nofilter_dirty, has_avx2, qp, mv: &frame.mv, mv_row_mask: *mv_row_mask, slices, ctb_slice_idx, ctb_slice_addr, w4, width, cwidth };
    let planes = &mut [&mut pl_y[..], &mut pl_cb[..], &mut pl_cr[..]];
    db.pass::<true>(0..h4, planes, 0, 0);
    db.pass::<false>(0..h4, planes, 0, 0);
}

/// Sample adaptive offset over a whole picture, in place.
pub(super) fn sao(pic: &mut CurPic, sps: &Sps, pps: &Pps, geo: &Geometry) {
    let ncomp = if sps.chroma_format_idc == 0 { 1 } else { 3 };
    let l = sps.log2_ctb;
    for c in 0..ncomp {
        if pic.sao.iter().all(|s| s.kind[c] == 0) {
            continue;
        }
        let (sx, sy) = if c == 0 { (0, 0) } else { sps.chroma_shift() };
        let (pw, ph) = if c == 0 { (pic.frame.width, pic.frame.height) } else { (pic.frame.cwidth, pic.frame.cheight) };
        let bd = if c == 0 { sps.bit_depth_luma } else { sps.bit_depth_chroma };
        // the plane before SAO, in a buffer kept between pictures (a fresh 4 MB allocation costs page faults)
        let mut src = std::mem::take(&mut pic.frame.snap[c]);
        src.clear();
        src.extend_from_slice(&pic.frame.planes[c]);
        // without PCM or transquant bypass blocks no sample is exempt, and whole rows can be filtered at once
        let no_bypass = !pic.nofilter.iter().any(|&v| v != 0);
        let maxv = (1i32 << bd) - 1;
        if no_bypass {
            sao_plane(pic, sps, pps, geo, c, &src);
            pic.frame.snap[c] = src;
            continue;
        }
        // log2_sao_offset_scale: 0 unless the PPS range extension sets it, which is refused. (The first
        // edition's `bitDepth - Min(bitDepth, 10)` predates the profiles that allow 12 bits.)
        let scale = 0;
        let (cw_ctb, ch_ctb) = ((1usize << l) >> sx, (1usize << l) >> sy);
        for ry in 0..sps.ctb_h {
            for rx in 0..sps.ctb_w {
                let rs = ry * sps.ctb_w + rx;
                let s = pic.sao[rs];
                if s.kind[c] == 0 {
                    continue;
                }
                let (x0, y0) = (rx * cw_ctb, ry * ch_ctb);
                let (x1, y1) = ((x0 + cw_ctb).min(pw), (y0 + ch_ctb).min(ph));
                let offs: [i32; 4] = std::array::from_fn(|i| (s.offset[c][i] as i32) << scale);
                if s.kind[c] == 1 {
                    let mut table = [0i32; 32];
                    for k in 0..4 {
                        table[(k + s.band_pos[c] as usize) & 31] = offs[k];
                    }
                    let shift = bd - 5;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            if pic.nofilter[((y << sy) >> 2) * pic.w4 + ((x << sx) >> 2)] != 0 {
                                continue;
                            }
                            let v = src[y * pw + x] as i32;
                            pic.frame.planes[c][y * pw + x] = (v + table[(v >> shift) as usize]).clamp(0, maxv) as u16;
                        }
                    }
                } else {
                    let (dx, dy): ((isize, isize), (isize, isize)) = match s.eo_class[c] {
                        0 => ((-1, 0), (1, 0)),
                        1 => ((0, -1), (0, 1)),
                        2 => ((-1, -1), (1, 1)),
                        _ => ((1, -1), (-1, 1)),
                    };
                    let cur_ts = geo.rs_to_ts[rs];
                    let cur_slice = pic.ctb_slice_addr[rs];
                    let cur_across = pic.slices[pic.ctb_slice_idx[rs] as usize].loop_filter_across_slices;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            if pic.nofilter[((y << sy) >> 2) * pic.w4 + ((x << sx) >> 2)] != 0 {
                                continue;
                            }
                            let v = src[y * pw + x] as i32;
                            let mut sum = 2;
                            let mut ok = true;
                            for (ox, oy) in [dx, dy] {
                                let (nx, ny) = (x as isize + ox, y as isize + oy);
                                if nx < 0 || ny < 0 || nx as usize >= pw || ny as usize >= ph {
                                    ok = false;
                                    break;
                                }
                                let (nx, ny) = (nx as usize, ny as usize);
                                let nrs = (((ny << sy) >> l) * sps.ctb_w) + ((nx << sx) >> l);
                                if nrs != rs {
                                    let n_ts = geo.rs_to_ts[nrs];
                                    if pic.ctb_slice_addr[nrs] != cur_slice {
                                        let n_across = pic.slices[pic.ctb_slice_idx[nrs] as usize].loop_filter_across_slices;
                                        if (n_ts < cur_ts && !cur_across) || (cur_ts < n_ts && !n_across) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if !pps.loop_filter_across_tiles && geo.tile_id[n_ts] != geo.tile_id[cur_ts] {
                                        ok = false;
                                        break;
                                    }
                                }
                                let nv = src[ny * pw + nx] as i32;
                                sum += (v - nv).signum();
                            }
                            if !ok {
                                continue;
                            }
                            let o = match sum {
                                0 => offs[0],
                                1 => offs[1],
                                3 => offs[2],
                                4 => offs[3],
                                _ => 0,
                            };
                            pic.frame.planes[c][y * pw + x] = (v + o).clamp(0, maxv) as u16;
                        }
                    }
                }
            }
        }
        pic.frame.snap[c] = src;
    }
}

/// Applies the band offset to a row of samples: `dst[i]` is `cur[i]` plus the offset of its band.
#[inline(always)]
fn sao_band_row(dst: &mut [u16], cur: &[u16], offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32) {
    for (d, &c) in dst.iter_mut().zip(cur) {
        let v = c as i32;
        let k = ((v >> shift) - band_pos) & 31;
        // at most one of the masks is set, so the or picks that band's offset
        let o = (-((k == 0) as i32) & offs[0]) | (-((k == 1) as i32) & offs[1]) | (-((k == 2) as i32) & offs[2]) | (-((k == 3) as i32) & offs[3]);
        *d = (v + o).clamp(0, maxv) as u16;
    }
}

/// Applies the edge offset to a row of samples, comparing each with its neighbours `a` and `b`.
#[inline(always)]
fn sao_edge_row(dst: &mut [u16], cur: &[u16], a: &[u16], b: &[u16], offs: [i32; 4], maxv: i32) {
    for (((d, &c), &p), &q) in dst.iter_mut().zip(cur).zip(a).zip(b) {
        let v = c as i32;
        let sum = (v - p as i32).signum() + (v - q as i32).signum();
        let o = (-((sum == -2) as i32) & offs[0]) | (-((sum == -1) as i32) & offs[1]) | (-((sum == 1) as i32) & offs[2]) | (-((sum == 2) as i32) & offs[3]);
        *d = (v + o).clamp(0, maxv) as u16;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{BETA_TABLE, TC_TABLE};
    use std::arch::x86_64::*;

    /// Vectorized 4-line HEVC luma deblocking in 16-bit signed lanes (exact for 8- and 10-bit).
    ///
    /// SAFETY: caller guarantees AVX2 (which implies SSE4.1/SSSE3) and `bd <= 10`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma_segment_simd<const VERTICAL: bool>(
        p: &mut [u16],
        pos: usize,
        width: usize,
        bs: u8,
        qpl: i32,
        beta_off: i32,
        tc_off: i32,
        bd: u32,
        no_p: bool,
        no_q: bool,
    ) {
        let q = (qpl + (beta_off << 1)).clamp(0, 51);
        let beta = (BETA_TABLE[q as usize] as i32) << (bd - 8);
        let q = (qpl + 2 * (bs as i32 - 1) + (tc_off << 1)).clamp(0, 53);
        let tc = (TC_TABLE[q as usize] as i32) << (bd - 8);
        if beta == 0 || tc == 0 {
            return;
        }
        let maxv = (1i32 << bd) - 1;
        let tc_thr = (5 * tc + 1) >> 1;

        let (win, dp0, dq0, dp3, dq3, strong, p3, p2, p1, p0, q0, q1, q2, q3) = if VERTICAL {
            let win = &mut p[pos - 4..pos + 3 * width + 4];
            let l0 = &win[0..8];
            let l3 = &win[3 * width..3 * width + 8];
            let dp0 = (l0[1] as i32 - 2 * l0[2] as i32 + l0[3] as i32).abs();
            let dq0 = (l0[6] as i32 - 2 * l0[5] as i32 + l0[4] as i32).abs();
            let dp3 = (l3[1] as i32 - 2 * l3[2] as i32 + l3[3] as i32).abs();
            let dq3 = (l3[6] as i32 - 2 * l3[5] as i32 + l3[4] as i32).abs();
            let (dpq0, dpq3) = (dp0 + dq0, dp3 + dq3);
            if dpq0 + dpq3 >= beta {
                return;
            }
            let strong0 = 2 * dpq0 < (beta >> 2)
                && (l0[0] as i32 - l0[3] as i32).abs() + (l0[4] as i32 - l0[7] as i32).abs() < (beta >> 3)
                && (l0[3] as i32 - l0[4] as i32).abs() < tc_thr;
            let strong = strong0
                && 2 * dpq3 < (beta >> 2)
                && (l3[0] as i32 - l3[3] as i32).abs() + (l3[4] as i32 - l3[7] as i32).abs() < (beta >> 3)
                && (l3[3] as i32 - l3[4] as i32).abs() < tc_thr;
            let wp = win.as_ptr();
            let r0 = _mm_loadu_si128(wp.cast());
            let r1 = _mm_loadu_si128(wp.add(width).cast());
            let r2 = _mm_loadu_si128(wp.add(2 * width).cast());
            let r3 = _mm_loadu_si128(wp.add(3 * width).cast());
            let t0 = _mm_unpacklo_epi16(r0, r1);
            let t1 = _mm_unpacklo_epi16(r2, r3);
            let t2 = _mm_unpackhi_epi16(r0, r1);
            let t3 = _mm_unpackhi_epi16(r2, r3);
            let p32 = _mm_unpacklo_epi32(t0, t1);
            let p10 = _mm_unpackhi_epi32(t0, t1);
            let q01 = _mm_unpacklo_epi32(t2, t3);
            let q23 = _mm_unpackhi_epi32(t2, t3);
            (
                win,
                dp0,
                dq0,
                dp3,
                dq3,
                strong,
                p32,
                _mm_srli_si128::<8>(p32),
                p10,
                _mm_srli_si128::<8>(p10),
                q01,
                _mm_srli_si128::<8>(q01),
                q23,
                _mm_srli_si128::<8>(q23),
            )
        } else {
            let base = pos - 4 * width;
            let win = &mut p[base..base + 7 * width + 4];
            let r1 = &win[width..width + 4];
            let r2 = &win[2 * width..2 * width + 4];
            let r3 = &win[3 * width..3 * width + 4];
            let r4 = &win[4 * width..4 * width + 4];
            let r5 = &win[5 * width..5 * width + 4];
            let r6 = &win[6 * width..6 * width + 4];
            let dp0 = (r1[0] as i32 - 2 * r2[0] as i32 + r3[0] as i32).abs();
            let dq0 = (r6[0] as i32 - 2 * r5[0] as i32 + r4[0] as i32).abs();
            let dp3 = (r1[3] as i32 - 2 * r2[3] as i32 + r3[3] as i32).abs();
            let dq3 = (r6[3] as i32 - 2 * r5[3] as i32 + r4[3] as i32).abs();
            let (dpq0, dpq3) = (dp0 + dq0, dp3 + dq3);
            if dpq0 + dpq3 >= beta {
                return;
            }
            let r0 = &win[0..4];
            let r7 = &win[7 * width..7 * width + 4];
            let strong0 = 2 * dpq0 < (beta >> 2)
                && (r0[0] as i32 - r3[0] as i32).abs() + (r4[0] as i32 - r7[0] as i32).abs() < (beta >> 3)
                && (r3[0] as i32 - r4[0] as i32).abs() < tc_thr;
            let strong = strong0
                && 2 * dpq3 < (beta >> 2)
                && (r0[3] as i32 - r3[3] as i32).abs() + (r4[3] as i32 - r7[3] as i32).abs() < (beta >> 3)
                && (r3[3] as i32 - r4[3] as i32).abs() < tc_thr;
            let wp = win.as_ptr();
            let p3 = if strong { _mm_loadl_epi64(wp.cast()) } else { _mm_setzero_si128() };
            let p2 = _mm_loadl_epi64(wp.add(width).cast());
            let p1 = _mm_loadl_epi64(wp.add(2 * width).cast());
            let p0 = _mm_loadl_epi64(wp.add(3 * width).cast());
            let q0 = _mm_loadl_epi64(wp.add(4 * width).cast());
            let q1 = _mm_loadl_epi64(wp.add(5 * width).cast());
            let q2 = _mm_loadl_epi64(wp.add(6 * width).cast());
            let q3 = if strong { _mm_loadl_epi64(wp.add(7 * width).cast()) } else { _mm_setzero_si128() };
            (win, dp0, dq0, dp3, dq3, strong, p3, p2, p1, p0, q0, q1, q2, q3)
        };

        let wp = win.as_mut_ptr();
        if strong {
            let vtc2 = _mm_set1_epi16((2 * tc) as i16);
            let v2 = _mm_set1_epi16(2);
            let v4 = _mm_set1_epi16(4);
            let clamp_tc2 = |val: __m128i, base: __m128i| {
                _mm_min_epi16(_mm_max_epi16(val, _mm_sub_epi16(base, vtc2)), _mm_add_epi16(base, vtc2))
            };
            let p1_p0_q0 = _mm_add_epi16(_mm_add_epi16(p1, p0), q0);
            let p2_p1_p0_q0 = _mm_add_epi16(p2, p1_p0_q0);
            let p0_q0_q1 = _mm_add_epi16(_mm_add_epi16(p0, q0), q1);
            let p0_q0_q1_q2 = _mm_add_epi16(p0_q0_q1, q2);
            let (np2, np1, np0) = if !no_p {
                let np0 = clamp_tc2(_mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(p2_p1_p0_q0, p0_q0_q1), _mm_add_epi16(p1, v4))), p0);
                let np1 = clamp_tc2(_mm_srai_epi16::<2>(_mm_add_epi16(p2_p1_p0_q0, v2)), p1);
                let np2 = clamp_tc2(_mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(p2_p1_p0_q0, _mm_slli_epi16::<1>(_mm_add_epi16(p3, p2))), v4)), p2);
                (np2, np1, np0)
            } else {
                (p2, p1, p0)
            };
            let (nq0, nq1, nq2) = if !no_q {
                let nq0 = clamp_tc2(_mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(p0_q0_q1_q2, p1_p0_q0), _mm_add_epi16(q1, v4))), q0);
                let nq1 = clamp_tc2(_mm_srai_epi16::<2>(_mm_add_epi16(p0_q0_q1_q2, v2)), q1);
                let nq2 = clamp_tc2(_mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(p0_q0_q1_q2, _mm_slli_epi16::<1>(_mm_add_epi16(q2, q3))), v4)), q2);
                (nq0, nq1, nq2)
            } else {
                (q0, q1, q2)
            };
            if VERTICAL {
                let u0 = _mm_unpacklo_epi16(p3, np2);
                let u1 = _mm_unpacklo_epi16(np1, np0);
                let u2 = _mm_unpacklo_epi16(nq0, nq1);
                let u3 = _mm_unpacklo_epi16(nq2, q3);
                let p01 = _mm_unpacklo_epi32(u0, u1);
                let p23 = _mm_unpackhi_epi32(u0, u1);
                let q01 = _mm_unpacklo_epi32(u2, u3);
                let q23 = _mm_unpackhi_epi32(u2, u3);
                _mm_storeu_si128(wp.cast(), _mm_unpacklo_epi64(p01, q01));
                _mm_storeu_si128(wp.add(width).cast(), _mm_unpackhi_epi64(p01, q01));
                _mm_storeu_si128(wp.add(2 * width).cast(), _mm_unpacklo_epi64(p23, q23));
                _mm_storeu_si128(wp.add(3 * width).cast(), _mm_unpackhi_epi64(p23, q23));
            } else {
                if !no_p {
                    _mm_storel_epi64(wp.add(width).cast(), np2);
                    _mm_storel_epi64(wp.add(2 * width).cast(), np1);
                    _mm_storel_epi64(wp.add(3 * width).cast(), np0);
                }
                if !no_q {
                    _mm_storel_epi64(wp.add(4 * width).cast(), nq0);
                    _mm_storel_epi64(wp.add(5 * width).cast(), nq1);
                    _mm_storel_epi64(wp.add(6 * width).cast(), nq2);
                }
            }
        } else {
            let side = (beta + (beta >> 1)) >> 3;
            let (de_p, de_q) = (dp0 + dp3 < side, dq0 + dq3 < side);
            let diff0 = _mm_sub_epi16(q0, p0);
            let diff1 = _mm_sub_epi16(q1, p1);
            let d0_9 = _mm_add_epi16(_mm_slli_epi16::<3>(diff0), diff0);
            let d1_3 = _mm_add_epi16(_mm_slli_epi16::<1>(diff1), diff1);
            let delta = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_sub_epi16(d0_9, d1_3), _mm_set1_epi16(8)));
            let active = _mm_cmpgt_epi16(_mm_set1_epi16((tc * 10) as i16), _mm_abs_epi16(delta));
            if (_mm_movemask_epi8(active) & 0xFF) == 0 {
                return;
            }
            let zero = _mm_setzero_si128();
            let vmaxv = _mm_set1_epi16(maxv as i16);
            let vtc = _mm_set1_epi16(tc as i16);
            let vntc = _mm_set1_epi16(-tc as i16);
            let delta_c = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(delta, vntc), vtc), active);
            let tc_half = (tc >> 1) as i16;
            let vtch = _mm_set1_epi16(tc_half);
            let vntch = _mm_set1_epi16(-tc_half);

            let (np0, np1) = if !no_p {
                let np0 = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(p0, delta_c), zero), vmaxv);
                let np1 = if de_p {
                    let dp = _mm_srai_epi16::<1>(_mm_add_epi16(_mm_sub_epi16(_mm_avg_epu16(p2, p0), p1), delta_c));
                    let dp = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(dp, vntch), vtch), active);
                    _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(p1, dp), zero), vmaxv)
                } else {
                    p1
                };
                (np0, np1)
            } else {
                (p0, p1)
            };
            let (nq0, nq1) = if !no_q {
                let nq0 = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(q0, delta_c), zero), vmaxv);
                let nq1 = if de_q {
                    let dq = _mm_srai_epi16::<1>(_mm_sub_epi16(_mm_sub_epi16(_mm_avg_epu16(q2, q0), q1), delta_c));
                    let dq = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(dq, vntch), vtch), active);
                    _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(q1, dq), zero), vmaxv)
                } else {
                    q1
                };
                (nq0, nq1)
            } else {
                (q0, q1)
            };
            if VERTICAL {
                let u0 = _mm_unpacklo_epi16(np1, np0);
                let u1 = _mm_unpacklo_epi16(nq0, nq1);
                let out01 = _mm_unpacklo_epi32(u0, u1);
                let out23 = _mm_unpackhi_epi32(u0, u1);
                _mm_storel_epi64(wp.add(2).cast(), out01);
                _mm_storel_epi64(wp.add(width + 2).cast(), _mm_srli_si128::<8>(out01));
                _mm_storel_epi64(wp.add(2 * width + 2).cast(), out23);
                _mm_storel_epi64(wp.add(3 * width + 2).cast(), _mm_srli_si128::<8>(out23));
            } else {
                if !no_p {
                    if de_p {
                        _mm_storel_epi64(wp.add(2 * width).cast(), np1);
                    }
                    _mm_storel_epi64(wp.add(3 * width).cast(), np0);
                }
                if !no_q {
                    _mm_storel_epi64(wp.add(4 * width).cast(), nq0);
                    if de_q {
                        _mm_storel_epi64(wp.add(5 * width).cast(), nq1);
                    }
                }
            }
        }
    }

    /// Explicit 16-wide `i16` AVX2 band offset row filter (plus 8-wide SSE tail).
    ///
    /// SAFETY: caller checks AVX2 is available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn band_row(dst: &mut [u16], cur: &[u16], offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32) {
        let n = dst.len().min(cur.len());
        if n < 8 || !offs.iter().all(|&o| (-128..=127).contains(&o)) {
            super::sao_band_row(dst, cur, offs, band_pos, shift, maxv);
            return;
        }
        let dp = dst.as_mut_ptr();
        let sp = cur.as_ptr();
        let (o0, o1, o2, o3) = (offs[0] as i8, offs[1] as i8, offs[2] as i8, offs[3] as i8);
        let lut256 = _mm256_setr_epi8(
            o0, o1, o2, o3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            o0, o1, o2, o3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let vsh = _mm_cvtsi32_si128(shift as i32);
        let vbp256 = _mm256_set1_epi16(band_pos as i16);
        let v31_256 = _mm256_set1_epi16(31);
        let v4_256 = _mm256_set1_epi16(4);
        let zero256 = _mm256_setzero_si256();
        let vmax256 = _mm256_set1_epi16(maxv as i16);
        let mut i = 0usize;
        while i + 16 <= n {
            let vc = _mm256_loadu_si256(sp.add(i).cast());
            let k = _mm256_and_si256(_mm256_sub_epi16(_mm256_srl_epi16(vc, vsh), vbp256), v31_256);
            let idx = _mm256_min_epi16(k, v4_256);
            let raw = _mm256_shuffle_epi8(lut256, idx);
            let off = _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(raw));
            let res = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(vc, off), zero256), vmax256);
            _mm256_storeu_si256(dp.add(i).cast(), res);
            i += 16;
        }
        if i + 8 <= n {
            let lut128 = _mm256_castsi256_si128(lut256);
            let vc = _mm_loadu_si128(sp.add(i).cast());
            let k = _mm_and_si128(_mm_sub_epi16(_mm_srl_epi16(vc, vsh), _mm256_castsi256_si128(vbp256)), _mm256_castsi256_si128(v31_256));
            let idx = _mm_min_epi16(k, _mm256_castsi256_si128(v4_256));
            let raw = _mm_shuffle_epi8(lut128, idx);
            let off = _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(raw));
            let res = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(vc, off), _mm256_castsi256_si128(zero256)), _mm256_castsi256_si128(vmax256));
            _mm_storeu_si128(dp.add(i).cast(), res);
            i += 8;
        }
        if i < n {
            super::sao_band_row(&mut dst[i..n], &cur[i..n], offs, band_pos, shift, maxv);
        }
    }

    /// Explicit 16-wide `i16` AVX2 in-place band offset row filter (avoids `snap` memcpy on band-only rows).
    ///
    /// SAFETY: caller checks AVX2 is available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn band_row_in_place(dst: &mut [u16], offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32) {
        let n = dst.len();
        if n < 8 || !offs.iter().all(|&o| (-128..=127).contains(&o)) {
            super::sao_band_row_in_place(dst, offs, band_pos, shift, maxv);
            return;
        }
        let dp = dst.as_mut_ptr();
        let (o0, o1, o2, o3) = (offs[0] as i8, offs[1] as i8, offs[2] as i8, offs[3] as i8);
        let lut256 = _mm256_setr_epi8(
            o0, o1, o2, o3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            o0, o1, o2, o3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let vsh = _mm_cvtsi32_si128(shift as i32);
        let vbp256 = _mm256_set1_epi16(band_pos as i16);
        let v31_256 = _mm256_set1_epi16(31);
        let v4_256 = _mm256_set1_epi16(4);
        let zero256 = _mm256_setzero_si256();
        let vmax256 = _mm256_set1_epi16(maxv as i16);
        let mut i = 0usize;
        while i + 16 <= n {
            let vc = _mm256_loadu_si256(dp.add(i).cast());
            let k = _mm256_and_si256(_mm256_sub_epi16(_mm256_srl_epi16(vc, vsh), vbp256), v31_256);
            let idx = _mm256_min_epi16(k, v4_256);
            let raw = _mm256_shuffle_epi8(lut256, idx);
            let off = _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(raw));
            let res = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(vc, off), zero256), vmax256);
            _mm256_storeu_si256(dp.add(i).cast(), res);
            i += 16;
        }
        if i + 8 <= n {
            let lut128 = _mm256_castsi256_si128(lut256);
            let vc = _mm_loadu_si128(dp.add(i).cast());
            let k = _mm_and_si128(_mm_sub_epi16(_mm_srl_epi16(vc, vsh), _mm256_castsi256_si128(vbp256)), _mm256_castsi256_si128(v31_256));
            let idx = _mm_min_epi16(k, _mm256_castsi256_si128(v4_256));
            let raw = _mm_shuffle_epi8(lut128, idx);
            let off = _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(raw));
            let res = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(vc, off), _mm256_castsi256_si128(zero256)), _mm256_castsi256_si128(vmax256));
            _mm_storeu_si128(dp.add(i).cast(), res);
            i += 8;
        }
        if i < n {
            super::sao_band_row_in_place(&mut dst[i..n], offs, band_pos, shift, maxv);
        }
    }

    /// Explicit 16-wide `i16` AVX2 edge offset row filter (`cmpgt_epi16` + `vpshufb`).
    ///
    /// SAFETY: caller checks AVX2 is available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn edge_row(dst: &mut [u16], cur: &[u16], a: &[u16], b: &[u16], offs: [i32; 4], maxv: i32) {
        let n = dst.len().min(cur.len()).min(a.len()).min(b.len());
        if n < 8 || !offs.iter().all(|&o| (-128..=127).contains(&o)) {
            super::sao_edge_row(dst, cur, a, b, offs, maxv);
            return;
        }
        let dp = dst.as_mut_ptr();
        let cp = cur.as_ptr();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let (o0, o1, o2, o3) = (offs[0] as i8, offs[1] as i8, offs[2] as i8, offs[3] as i8);
        let lut256 = _mm256_setr_epi8(
            o0, o1, 0, o2, o3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            o0, o1, 0, o2, o3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let v2_256 = _mm256_set1_epi16(2);
        let zero256 = _mm256_setzero_si256();
        let vmax256 = _mm256_set1_epi16(maxv as i16);
        let mut i = 0usize;
        while i + 16 <= n {
            let vc = _mm256_loadu_si256(cp.add(i).cast());
            let va = _mm256_loadu_si256(ap.add(i).cast());
            let vb = _mm256_loadu_si256(bp.add(i).cast());
            let sa = _mm256_sub_epi16(_mm256_cmpgt_epi16(va, vc), _mm256_cmpgt_epi16(vc, va));
            let sb = _mm256_sub_epi16(_mm256_cmpgt_epi16(vb, vc), _mm256_cmpgt_epi16(vc, vb));
            let idx = _mm256_add_epi16(_mm256_add_epi16(sa, sb), v2_256);
            let raw = _mm256_shuffle_epi8(lut256, idx);
            let off = _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(raw));
            let res = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(vc, off), zero256), vmax256);
            _mm256_storeu_si256(dp.add(i).cast(), res);
            i += 16;
        }
        if i + 8 <= n {
            let lut128 = _mm256_castsi256_si128(lut256);
            let vc = _mm_loadu_si128(cp.add(i).cast());
            let va = _mm_loadu_si128(ap.add(i).cast());
            let vb = _mm_loadu_si128(bp.add(i).cast());
            let sa = _mm_sub_epi16(_mm_cmpgt_epi16(va, vc), _mm_cmpgt_epi16(vc, va));
            let sb = _mm_sub_epi16(_mm_cmpgt_epi16(vb, vc), _mm_cmpgt_epi16(vc, vb));
            let idx = _mm_add_epi16(_mm_add_epi16(sa, sb), _mm256_castsi256_si128(v2_256));
            let raw = _mm_shuffle_epi8(lut128, idx);
            let off = _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(raw));
            let res = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(vc, off), _mm256_castsi256_si128(zero256)), _mm256_castsi256_si128(vmax256));
            _mm_storeu_si128(dp.add(i).cast(), res);
            i += 8;
        }
        if i < n {
            super::sao_edge_row(&mut dst[i..n], &cur[i..n], &a[i..n], &b[i..n], offs, maxv);
        }
    }

    /// Vectorized 4-line 8-bit `u8` HEVC luma deblocking (`bd == 8`).
    ///
    /// SAFETY: caller verified AVX2.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma_segment_simd_u8<const VERTICAL: bool>(
        p: &mut [u8],
        pos: usize,
        width: usize,
        bs: u8,
        qpl: i32,
        beta_off: i32,
        tc_off: i32,
        no_p: bool,
        no_q: bool,
    ) {
        let q = (qpl + (beta_off << 1)).clamp(0, 51);
        let beta = BETA_TABLE[q as usize] as i32;
        let q = (qpl + 2 * (bs as i32 - 1) + (tc_off << 1)).clamp(0, 53);
        let tc = TC_TABLE[q as usize] as i32;
        if beta == 0 || tc == 0 {
            return;
        }
        let tc_thr = (5 * tc + 1) >> 1;

        let (win, dp0, dq0, dp3, dq3, strong, p3, p2, p1, p0, q0, q1, q2, q3) = if VERTICAL {
            let win = &mut p[pos - 4..pos + 3 * width + 4];
            let l0 = &win[0..8];
            let l3 = &win[3 * width..3 * width + 8];
            let dp0 = (l0[1] as i32 - 2 * l0[2] as i32 + l0[3] as i32).abs();
            let dq0 = (l0[6] as i32 - 2 * l0[5] as i32 + l0[4] as i32).abs();
            let dp3 = (l3[1] as i32 - 2 * l3[2] as i32 + l3[3] as i32).abs();
            let dq3 = (l3[6] as i32 - 2 * l3[5] as i32 + l3[4] as i32).abs();
            let (dpq0, dpq3) = (dp0 + dq0, dp3 + dq3);
            if dpq0 + dpq3 >= beta {
                return;
            }
            let strong0 = 2 * dpq0 < (beta >> 2)
                && (l0[0] as i32 - l0[3] as i32).abs() + (l0[4] as i32 - l0[7] as i32).abs() < (beta >> 3)
                && (l0[3] as i32 - l0[4] as i32).abs() < tc_thr;
            let strong = strong0
                && 2 * dpq3 < (beta >> 2)
                && (l3[0] as i32 - l3[3] as i32).abs() + (l3[4] as i32 - l3[7] as i32).abs() < (beta >> 3)
                && (l3[3] as i32 - l3[4] as i32).abs() < tc_thr;
            let wp = win.as_ptr();
            let r0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wp.cast()));
            let r1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wp.add(width).cast()));
            let r2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wp.add(2 * width).cast()));
            let r3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wp.add(3 * width).cast()));
            let t0 = _mm_unpacklo_epi16(r0, r1);
            let t1 = _mm_unpacklo_epi16(r2, r3);
            let t2 = _mm_unpackhi_epi16(r0, r1);
            let t3 = _mm_unpackhi_epi16(r2, r3);
            let p32 = _mm_unpacklo_epi32(t0, t1);
            let p10 = _mm_unpackhi_epi32(t0, t1);
            let q01 = _mm_unpacklo_epi32(t2, t3);
            let q23 = _mm_unpackhi_epi32(t2, t3);
            (
                win, dp0, dq0, dp3, dq3, strong,
                p32, _mm_srli_si128::<8>(p32),
                p10, _mm_srli_si128::<8>(p10),
                q01, _mm_srli_si128::<8>(q01),
                q23, _mm_srli_si128::<8>(q23),
            )
        } else {
            let base = pos - 4 * width;
            let win = &mut p[base..base + 7 * width + 4];
            let r1 = &win[width..width + 4];
            let r2 = &win[2 * width..2 * width + 4];
            let r3 = &win[3 * width..3 * width + 4];
            let r4 = &win[4 * width..4 * width + 4];
            let r5 = &win[5 * width..5 * width + 4];
            let r6 = &win[6 * width..6 * width + 4];
            let dp0 = (r1[0] as i32 - 2 * r2[0] as i32 + r3[0] as i32).abs();
            let dq0 = (r6[0] as i32 - 2 * r5[0] as i32 + r4[0] as i32).abs();
            let dp3 = (r1[3] as i32 - 2 * r2[3] as i32 + r3[3] as i32).abs();
            let dq3 = (r6[3] as i32 - 2 * r5[3] as i32 + r4[3] as i32).abs();
            let (dpq0, dpq3) = (dp0 + dq0, dp3 + dq3);
            if dpq0 + dpq3 >= beta {
                return;
            }
            let r0 = &win[0..4];
            let r7 = &win[7 * width..7 * width + 4];
            let strong0 = 2 * dpq0 < (beta >> 2)
                && (r0[0] as i32 - r3[0] as i32).abs() + (r4[0] as i32 - r7[0] as i32).abs() < (beta >> 3)
                && (r3[0] as i32 - r4[0] as i32).abs() < tc_thr;
            let strong = strong0
                && 2 * dpq3 < (beta >> 2)
                && (r0[3] as i32 - r3[3] as i32).abs() + (r4[3] as i32 - r7[3] as i32).abs() < (beta >> 3)
                && (r3[3] as i32 - r4[3] as i32).abs() < tc_thr;
            let wp = win.as_ptr();
            let ld4 = |off: usize| _mm_cvtepu8_epi16(_mm_cvtsi32_si128(wp.add(off).cast::<i32>().read_unaligned()));
            let p3 = if strong { ld4(0) } else { _mm_setzero_si128() };
            let p2 = ld4(width);
            let p1 = ld4(2 * width);
            let p0 = ld4(3 * width);
            let q0 = ld4(4 * width);
            let q1 = ld4(5 * width);
            let q2 = ld4(6 * width);
            let q3 = if strong { ld4(7 * width) } else { _mm_setzero_si128() };
            (win, dp0, dq0, dp3, dq3, strong, p3, p2, p1, p0, q0, q1, q2, q3)
        };

        let wp = win.as_mut_ptr();
        if strong {
            let vtc2 = _mm_set1_epi16((2 * tc) as i16);
            let v2 = _mm_set1_epi16(2);
            let v4 = _mm_set1_epi16(4);
            let clamp_tc2 = |val: __m128i, base: __m128i| {
                _mm_min_epi16(_mm_max_epi16(val, _mm_sub_epi16(base, vtc2)), _mm_add_epi16(base, vtc2))
            };
            let p1_p0_q0 = _mm_add_epi16(_mm_add_epi16(p1, p0), q0);
            let p2_p1_p0_q0 = _mm_add_epi16(p2, p1_p0_q0);
            let p0_q0_q1 = _mm_add_epi16(_mm_add_epi16(p0, q0), q1);
            let p0_q0_q1_q2 = _mm_add_epi16(p0_q0_q1, q2);
            let (np2, np1, np0) = if !no_p {
                let np0 = clamp_tc2(_mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(p2_p1_p0_q0, p0_q0_q1), _mm_add_epi16(p1, v4))), p0);
                let np1 = clamp_tc2(_mm_srai_epi16::<2>(_mm_add_epi16(p2_p1_p0_q0, v2)), p1);
                let np2 = clamp_tc2(_mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(p2_p1_p0_q0, _mm_slli_epi16::<1>(_mm_add_epi16(p3, p2))), v4)), p2);
                (np2, np1, np0)
            } else {
                (p2, p1, p0)
            };
            let (nq0, nq1, nq2) = if !no_q {
                let nq0 = clamp_tc2(_mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(p0_q0_q1_q2, p1_p0_q0), _mm_add_epi16(q1, v4))), q0);
                let nq1 = clamp_tc2(_mm_srai_epi16::<2>(_mm_add_epi16(p0_q0_q1_q2, v2)), q1);
                let nq2 = clamp_tc2(_mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(p0_q0_q1_q2, _mm_slli_epi16::<1>(_mm_add_epi16(q2, q3))), v4)), q2);
                (nq0, nq1, nq2)
            } else {
                (q0, q1, q2)
            };
            if VERTICAL {
                let u0 = _mm_unpacklo_epi16(p3, np2);
                let u1 = _mm_unpacklo_epi16(np1, np0);
                let u2 = _mm_unpacklo_epi16(nq0, nq1);
                let u3 = _mm_unpacklo_epi16(nq2, q3);
                let p01 = _mm_unpacklo_epi32(u0, u1);
                let p23 = _mm_unpackhi_epi32(u0, u1);
                let q01 = _mm_unpacklo_epi32(u2, u3);
                let q23 = _mm_unpackhi_epi32(u2, u3);
                let r01 = _mm_packus_epi16(_mm_unpacklo_epi64(p01, q01), _mm_unpackhi_epi64(p01, q01));
                let r23 = _mm_packus_epi16(_mm_unpacklo_epi64(p23, q23), _mm_unpackhi_epi64(p23, q23));
                _mm_storel_epi64(wp.cast(), r01);
                _mm_storel_epi64(wp.add(width).cast(), _mm_srli_si128::<8>(r01));
                _mm_storel_epi64(wp.add(2 * width).cast(), r23);
                _mm_storel_epi64(wp.add(3 * width).cast(), _mm_srli_si128::<8>(r23));
            } else {
                if !no_p {
                    wp.add(width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(np2, np2)));
                    wp.add(2 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(np1, np1)));
                    wp.add(3 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(np0, np0)));
                }
                if !no_q {
                    wp.add(4 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(nq0, nq0)));
                    wp.add(5 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(nq1, nq1)));
                    wp.add(6 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(nq2, nq2)));
                }
            }
        } else {
            let side = (beta + (beta >> 1)) >> 3;
            let (de_p, de_q) = (dp0 + dp3 < side, dq0 + dq3 < side);
            let diff0 = _mm_sub_epi16(q0, p0);
            let diff1 = _mm_sub_epi16(q1, p1);
            let d0_9 = _mm_add_epi16(_mm_slli_epi16::<3>(diff0), diff0);
            let d1_3 = _mm_add_epi16(_mm_slli_epi16::<1>(diff1), diff1);
            let delta = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_sub_epi16(d0_9, d1_3), _mm_set1_epi16(8)));
            let active = _mm_cmpgt_epi16(_mm_set1_epi16((tc * 10) as i16), _mm_abs_epi16(delta));
            if (_mm_movemask_epi8(active) & 0xFF) == 0 {
                return;
            }
            let vtc = _mm_set1_epi16(tc as i16);
            let vntc = _mm_set1_epi16(-tc as i16);
            let delta_c = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(delta, vntc), vtc), active);
            let tc_half = (tc >> 1) as i16;
            let vtch = _mm_set1_epi16(tc_half);
            let vntch = _mm_set1_epi16(-tc_half);

            let (np0, np1) = if !no_p {
                let np0 = _mm_add_epi16(p0, delta_c);
                let np1 = if de_p {
                    let dp = _mm_srai_epi16::<1>(_mm_add_epi16(_mm_sub_epi16(_mm_avg_epu16(p2, p0), p1), delta_c));
                    let dp = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(dp, vntch), vtch), active);
                    _mm_add_epi16(p1, dp)
                } else {
                    p1
                };
                (np0, np1)
            } else {
                (p0, p1)
            };
            let (nq0, nq1) = if !no_q {
                let nq0 = _mm_sub_epi16(q0, delta_c);
                let nq1 = if de_q {
                    let dq = _mm_srai_epi16::<1>(_mm_sub_epi16(_mm_sub_epi16(_mm_avg_epu16(q2, q0), q1), delta_c));
                    let dq = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(dq, vntch), vtch), active);
                    _mm_add_epi16(q1, dq)
                } else {
                    q1
                };
                (nq0, nq1)
            } else {
                (q0, q1)
            };
            if VERTICAL {
                let u0 = _mm_unpacklo_epi16(np1, np0);
                let u1 = _mm_unpacklo_epi16(nq0, nq1);
                let p01 = _mm_packus_epi16(_mm_unpacklo_epi32(u0, u1), _mm_unpackhi_epi32(u0, u1));
                wp.add(2).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(p01));
                wp.add(width + 2).cast::<i32>().write_unaligned(_mm_extract_epi32::<1>(p01));
                wp.add(2 * width + 2).cast::<i32>().write_unaligned(_mm_extract_epi32::<2>(p01));
                wp.add(3 * width + 2).cast::<i32>().write_unaligned(_mm_extract_epi32::<3>(p01));
            } else {
                if !no_p {
                    if de_p {
                        wp.add(2 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(np1, np1)));
                    }
                    wp.add(3 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(np0, np0)));
                }
                if !no_q {
                    wp.add(4 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(nq0, nq0)));
                    if de_q {
                        wp.add(5 * width).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(nq1, nq1)));
                    }
                }
            }
        }
    }

    /// 32-wide AVX2 `u8` band offset (`vpshufb` + `vpaddusb`/`vpsubusb`, zero widening!).
    #[target_feature(enable = "avx2")]
    pub unsafe fn band_row_u8(dst: &mut [u8], cur: &[u8], offs: [i32; 4], band_pos: i32) {
        let n = dst.len().min(cur.len());
        if n < 16 || !offs.iter().all(|&o| (-255..=255).contains(&o)) {
            super::sao_band_row_u8(dst, cur, offs, band_pos);
            return;
        }
        let (p0, p1, p2, p3) = (offs[0].max(0) as u8 as i8, offs[1].max(0) as u8 as i8, offs[2].max(0) as u8 as i8, offs[3].max(0) as u8 as i8);
        let (n0, n1, n2, n3) = ((-offs[0]).max(0) as u8 as i8, (-offs[1]).max(0) as u8 as i8, (-offs[2]).max(0) as u8 as i8, (-offs[3]).max(0) as u8 as i8);
        let lut_pos = _mm256_setr_epi8(
            p0, p1, p2, p3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            p0, p1, p2, p3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let lut_neg = _mm256_setr_epi8(
            n0, n1, n2, n3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            n0, n1, n2, n3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let m1f = _mm256_set1_epi8(0x1f);
        let vbp = _mm256_set1_epi8(band_pos as i8);
        let v4 = _mm256_set1_epi8(4);
        let (dp, sp) = (dst.as_mut_ptr(), cur.as_ptr());
        let mut i = 0usize;
        while i + 32 <= n {
            let vc = _mm256_loadu_si256(sp.add(i).cast());
            let band = _mm256_and_si256(_mm256_srli_epi16::<3>(vc), m1f);
            let k = _mm256_and_si256(_mm256_sub_epi8(band, vbp), m1f);
            let idx = _mm256_min_epu8(k, v4);
            let res = _mm256_subs_epu8(_mm256_adds_epu8(vc, _mm256_shuffle_epi8(lut_pos, idx)), _mm256_shuffle_epi8(lut_neg, idx));
            _mm256_storeu_si256(dp.add(i).cast(), res);
            i += 32;
        }
        if i + 16 <= n {
            let vc = _mm_loadu_si128(sp.add(i).cast());
            let band = _mm_and_si128(_mm_srli_epi16::<3>(vc), _mm256_castsi256_si128(m1f));
            let k = _mm_and_si128(_mm_sub_epi8(band, _mm256_castsi256_si128(vbp)), _mm256_castsi256_si128(m1f));
            let idx = _mm_min_epu8(k, _mm256_castsi256_si128(v4));
            let res = _mm_subs_epu8(_mm_adds_epu8(vc, _mm_shuffle_epi8(_mm256_castsi256_si128(lut_pos), idx)), _mm_shuffle_epi8(_mm256_castsi256_si128(lut_neg), idx));
            _mm_storeu_si128(dp.add(i).cast(), res);
            i += 16;
        }
        if i < n {
            super::sao_band_row_u8(&mut dst[i..n], &cur[i..n], offs, band_pos);
        }
    }

    /// 32-wide AVX2 in-place `u8` band offset.
    #[target_feature(enable = "avx2")]
    pub unsafe fn band_row_in_place_u8(dst: &mut [u8], offs: [i32; 4], band_pos: i32) {
        let n = dst.len();
        if n < 16 || !offs.iter().all(|&o| (-255..=255).contains(&o)) {
            super::sao_band_row_in_place_u8(dst, offs, band_pos);
            return;
        }
        let (p0, p1, p2, p3) = (offs[0].max(0) as u8 as i8, offs[1].max(0) as u8 as i8, offs[2].max(0) as u8 as i8, offs[3].max(0) as u8 as i8);
        let (n0, n1, n2, n3) = ((-offs[0]).max(0) as u8 as i8, (-offs[1]).max(0) as u8 as i8, (-offs[2]).max(0) as u8 as i8, (-offs[3]).max(0) as u8 as i8);
        let lut_pos = _mm256_setr_epi8(
            p0, p1, p2, p3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            p0, p1, p2, p3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let lut_neg = _mm256_setr_epi8(
            n0, n1, n2, n3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            n0, n1, n2, n3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let m1f = _mm256_set1_epi8(0x1f);
        let vbp = _mm256_set1_epi8(band_pos as i8);
        let v4 = _mm256_set1_epi8(4);
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let vc = _mm256_loadu_si256(dp.add(i).cast());
            let band = _mm256_and_si256(_mm256_srli_epi16::<3>(vc), m1f);
            let k = _mm256_and_si256(_mm256_sub_epi8(band, vbp), m1f);
            let idx = _mm256_min_epu8(k, v4);
            let res = _mm256_subs_epu8(_mm256_adds_epu8(vc, _mm256_shuffle_epi8(lut_pos, idx)), _mm256_shuffle_epi8(lut_neg, idx));
            _mm256_storeu_si256(dp.add(i).cast(), res);
            i += 32;
        }
        if i + 16 <= n {
            let vc = _mm_loadu_si128(dp.add(i).cast());
            let band = _mm_and_si128(_mm_srli_epi16::<3>(vc), _mm256_castsi256_si128(m1f));
            let k = _mm_and_si128(_mm_sub_epi8(band, _mm256_castsi256_si128(vbp)), _mm256_castsi256_si128(m1f));
            let idx = _mm_min_epu8(k, _mm256_castsi256_si128(v4));
            let res = _mm_subs_epu8(_mm_adds_epu8(vc, _mm_shuffle_epi8(_mm256_castsi256_si128(lut_pos), idx)), _mm_shuffle_epi8(_mm256_castsi256_si128(lut_neg), idx));
            _mm_storeu_si128(dp.add(i).cast(), res);
            i += 16;
        }
        if i < n {
            super::sao_band_row_in_place_u8(&mut dst[i..n], offs, band_pos);
        }
    }

    /// 32-wide AVX2 `u8` edge offset (`xor 0x80` + `vpcmpgtb` + `vpshufb` + `vpaddusb`/`vpsubusb`, zero widening!).
    #[target_feature(enable = "avx2")]
    pub unsafe fn edge_row_u8(dst: &mut [u8], cur: &[u8], a: &[u8], b: &[u8], offs: [i32; 4]) {
        let n = dst.len().min(cur.len()).min(a.len()).min(b.len());
        if n < 16 || !offs.iter().all(|&o| (-255..=255).contains(&o)) {
            super::sao_edge_row_u8(dst, cur, a, b, offs);
            return;
        }
        let (p0, p1, p2, p3) = (offs[0].max(0) as u8 as i8, offs[1].max(0) as u8 as i8, offs[2].max(0) as u8 as i8, offs[3].max(0) as u8 as i8);
        let (n0, n1, n2, n3) = ((-offs[0]).max(0) as u8 as i8, (-offs[1]).max(0) as u8 as i8, (-offs[2]).max(0) as u8 as i8, (-offs[3]).max(0) as u8 as i8);
        let lut_pos = _mm256_setr_epi8(
            p0, p1, 0, p2, p3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            p0, p1, 0, p2, p3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let lut_neg = _mm256_setr_epi8(
            n0, n1, 0, n2, n3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            n0, n1, 0, n2, n3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let sign_bit = _mm256_set1_epi8(-128i8);
        let v2 = _mm256_set1_epi8(2);
        let (dp, cp, ap, bp) = (dst.as_mut_ptr(), cur.as_ptr(), a.as_ptr(), b.as_ptr());
        let mut i = 0usize;
        while i + 32 <= n {
            let vc = _mm256_loadu_si256(cp.add(i).cast());
            let va = _mm256_loadu_si256(ap.add(i).cast());
            let vb = _mm256_loadu_si256(bp.add(i).cast());
            let vcs = _mm256_xor_si256(vc, sign_bit);
            let vas = _mm256_xor_si256(va, sign_bit);
            let vbs = _mm256_xor_si256(vb, sign_bit);
            let sa = _mm256_sub_epi8(_mm256_cmpgt_epi8(vas, vcs), _mm256_cmpgt_epi8(vcs, vas));
            let sb = _mm256_sub_epi8(_mm256_cmpgt_epi8(vbs, vcs), _mm256_cmpgt_epi8(vcs, vbs));
            let idx = _mm256_add_epi8(_mm256_add_epi8(sa, sb), v2);
            let res = _mm256_subs_epu8(_mm256_adds_epu8(vc, _mm256_shuffle_epi8(lut_pos, idx)), _mm256_shuffle_epi8(lut_neg, idx));
            _mm256_storeu_si256(dp.add(i).cast(), res);
            i += 32;
        }
        if i + 16 <= n {
            let sb128 = _mm256_castsi256_si128(sign_bit);
            let vc = _mm_loadu_si128(cp.add(i).cast());
            let va = _mm_loadu_si128(ap.add(i).cast());
            let vb = _mm_loadu_si128(bp.add(i).cast());
            let vcs = _mm_xor_si128(vc, sb128);
            let vas = _mm_xor_si128(va, sb128);
            let vbs = _mm_xor_si128(vb, sb128);
            let sa = _mm_sub_epi8(_mm_cmpgt_epi8(vas, vcs), _mm_cmpgt_epi8(vcs, vas));
            let sb = _mm_sub_epi8(_mm_cmpgt_epi8(vbs, vcs), _mm_cmpgt_epi8(vcs, vbs));
            let idx = _mm_add_epi8(_mm_add_epi8(sa, sb), _mm256_castsi256_si128(v2));
            let res = _mm_subs_epu8(_mm_adds_epu8(vc, _mm_shuffle_epi8(_mm256_castsi256_si128(lut_pos), idx)), _mm_shuffle_epi8(_mm256_castsi256_si128(lut_neg), idx));
            _mm_storeu_si128(dp.add(i).cast(), res);
            i += 16;
        }
        if i < n {
            super::sao_edge_row_u8(&mut dst[i..n], &cur[i..n], &a[i..n], &b[i..n], offs);
        }
    }
}

#[inline(always)]
fn sao_band_row_in_place(dst: &mut [u16], offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32) {
    for d in dst.iter_mut() {
        let v = *d as i32;
        let k = ((v >> shift) - band_pos) & 31;
        let o = (-((k == 0) as i32) & offs[0]) | (-((k == 1) as i32) & offs[1]) | (-((k == 2) as i32) & offs[2]) | (-((k == 3) as i32) & offs[3]);
        *d = (v + o).clamp(0, maxv) as u16;
    }
}

#[inline(always)]
fn band_row_in_place(dst: &mut [u16], offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32, avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` checked by caller.
        return unsafe { x86::band_row_in_place(dst, offs, band_pos, shift, maxv) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    #[cfg(target_arch = "aarch64")]
    if maxv <= 4095 {
        return super::neon::band_row_in_place(dst, offs, band_pos, shift, maxv);
    }
    sao_band_row_in_place(dst, offs, band_pos, shift, maxv);
}

#[inline(always)]
fn band_row(dst: &mut [u16], cur: &[u16], offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32, avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` checked by caller.
        return unsafe { x86::band_row(dst, cur, offs, band_pos, shift, maxv) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    #[cfg(target_arch = "aarch64")]
    if maxv <= 4095 {
        return super::neon::band_row(dst, cur, offs, band_pos, shift, maxv);
    }
    sao_band_row(dst, cur, offs, band_pos, shift, maxv);
}

#[inline(always)]
fn edge_row(dst: &mut [u16], cur: &[u16], a: &[u16], b: &[u16], offs: [i32; 4], maxv: i32, avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` checked by caller.
        return unsafe { x86::edge_row(dst, cur, a, b, offs, maxv) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    #[cfg(target_arch = "aarch64")]
    if maxv <= 4095 {
        return super::neon::edge_row(dst, cur, a, b, offs, maxv);
    }
    sao_edge_row(dst, cur, a, b, offs, maxv);
}

#[inline(always)]
fn sao_band_row_u8(dst: &mut [u8], cur: &[u8], offs: [i32; 4], band_pos: i32) {
    for (d, &c) in dst.iter_mut().zip(cur) {
        let v = c as i32;
        let k = ((v >> 3) - band_pos) & 31;
        let o = (-((k == 0) as i32) & offs[0]) | (-((k == 1) as i32) & offs[1]) | (-((k == 2) as i32) & offs[2]) | (-((k == 3) as i32) & offs[3]);
        *d = (v + o).clamp(0, 255) as u8;
    }
}

#[inline(always)]
fn sao_band_row_in_place_u8(dst: &mut [u8], offs: [i32; 4], band_pos: i32) {
    for d in dst.iter_mut() {
        let v = *d as i32;
        let k = ((v >> 3) - band_pos) & 31;
        let o = (-((k == 0) as i32) & offs[0]) | (-((k == 1) as i32) & offs[1]) | (-((k == 2) as i32) & offs[2]) | (-((k == 3) as i32) & offs[3]);
        *d = (v + o).clamp(0, 255) as u8;
    }
}

#[inline(always)]
fn sao_edge_row_u8(dst: &mut [u8], cur: &[u8], a: &[u8], b: &[u8], offs: [i32; 4]) {
    for (((d, &c), &p), &q) in dst.iter_mut().zip(cur).zip(a).zip(b) {
        let v = c as i32;
        let sum = (v - p as i32).signum() + (v - q as i32).signum();
        let o = (-((sum == -2) as i32) & offs[0]) | (-((sum == -1) as i32) & offs[1]) | (-((sum == 1) as i32) & offs[2]) | (-((sum == 2) as i32) & offs[3]);
        *d = (v + o).clamp(0, 255) as u8;
    }
}

#[inline(always)]
fn band_row_in_place_u8(dst: &mut [u8], offs: [i32; 4], band_pos: i32, avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        return unsafe { x86::band_row_in_place_u8(dst, offs, band_pos) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    #[cfg(target_arch = "aarch64")]
    super::neon::band_row_in_place(dst, offs, band_pos, 3, 255);
    #[cfg(not(target_arch = "aarch64"))]
    sao_band_row_in_place_u8(dst, offs, band_pos);
}

#[inline(always)]
fn band_row_u8(dst: &mut [u8], cur: &[u8], offs: [i32; 4], band_pos: i32, avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        return unsafe { x86::band_row_u8(dst, cur, offs, band_pos) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    #[cfg(target_arch = "aarch64")]
    super::neon::band_row(dst, cur, offs, band_pos, 3, 255);
    #[cfg(not(target_arch = "aarch64"))]
    sao_band_row_u8(dst, cur, offs, band_pos);
}

#[inline(always)]
fn edge_row_u8(dst: &mut [u8], cur: &[u8], a: &[u8], b: &[u8], offs: [i32; 4], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        return unsafe { x86::edge_row_u8(dst, cur, a, b, offs) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    #[cfg(target_arch = "aarch64")]
    super::neon::edge_row(dst, cur, a, b, offs, 255);
    #[cfg(not(target_arch = "aarch64"))]
    sao_edge_row_u8(dst, cur, a, b, offs);
}

/// What SAO reads about a picture's CTBs besides the samples.
struct SaoMeta<'a> {
    sao: &'a [Sao],
    slices: &'a [SliceInfo],
    ctb_slice_addr: &'a [i32],
    ctb_slice_idx: &'a [u16],
}

/// SAO of one component for a picture with no exempt samples. `src` is the plane before SAO.
fn sao_plane(pic: &mut CurPic, sps: &Sps, pps: &Pps, geo: &Geometry, c: usize, src: &[u16]) {
    let (sx, sy) = if c == 0 { (0, 0) } else { sps.chroma_shift() };
    let (pw, ph) = if c == 0 { (pic.frame.width, pic.frame.height) } else { (pic.frame.cwidth, pic.frame.cheight) };
    let bd = if c == 0 { sps.bit_depth_luma } else { sps.bit_depth_chroma };
    let maxv = (1i32 << bd) - 1;
    let ch_ctb = (1usize << sps.log2_ctb) >> sy;
    let CurPic { frame, sao, slices, ctb_slice_addr, ctb_slice_idx, .. } = pic;
    let meta = SaoMeta { sao, slices, ctb_slice_addr, ctb_slice_idx };
    let dst = &mut frame.planes[c][..];
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    for ry in 0..sps.ctb_h {
        for rx in 0..sps.ctb_w {
            let s = meta.sao[ry * sps.ctb_w + rx];
            if s.kind[c] == 0 {
                continue;
            }
            let cw_ctb = (1usize << sps.log2_ctb) >> sx;
            let (x0, y0) = (rx * cw_ctb, ry * ch_ctb);
            let (x1, y1) = ((x0 + cw_ctb).min(pw), (y0 + ch_ctb).min(ph));
            // log2_sao_offset_scale is 0: the range extension that sets it is refused
            let offs: [i32; 4] = std::array::from_fn(|i| s.offset[c][i] as i32);
            sao_ctb(&meta, sps, pps, geo, c, rx, ry, (x0, y0, x1, y1), pw, (src, 0), dst, 0, offs, maxv, bd, avx2);
        }
    }
}

/// Sample adaptive offset of one CTB of component `c`, for a picture with no exempt samples. `region` is
/// the CTB's (x0, y0, x1, y1) in samples of the plane. `source` holds the pre-SAO samples
/// and the plane row corresponding to the first row of that slice.
#[allow(clippy::too_many_arguments)]
fn sao_ctb(m: &SaoMeta, sps: &Sps, pps: &Pps, geo: &Geometry, c: usize, rx: usize, ry: usize, region: (usize, usize, usize, usize), pw: usize, source: (&[u16], usize), dst: &mut [u16], row0: usize, offs: [i32; 4], maxv: i32, bd: u32, avx2: bool) {
    let (x0, y0, x1, y1) = region;
    let (src, src_row0) = source;
    let rs = ry * sps.ctb_w + rx;
    let s = m.sao[rs];
    if s.kind[c] == 1 {
        let shift = bd - 5;
        for y in y0..y1 {
            let srow = (y - src_row0) * pw;
            band_row(&mut dst[(y - row0) * pw + x0..(y - row0) * pw + x1], &src[srow + x0..srow + x1], offs, s.band_pos[c] as i32, shift, maxv, avx2);
        }
        return;
    }
    // the two neighbours of a sample, as (dx, dy) offsets
    let (na, nb): ((isize, isize), (isize, isize)) = match s.eo_class[c] {
        0 => ((-1, 0), (1, 0)),
        1 => ((0, -1), (0, 1)),
        2 => ((-1, -1), (1, 1)),
        _ => ((1, -1), (-1, 1)),
    };
    // whether the CTBs around this one (and the picture) let its samples use them: avail[row][column]
    let l = sps.log2_ctb;
    let (sx, sy) = if c == 0 { (0, 0) } else { sps.chroma_shift() };
    let (cw_ctb, ch_ctb) = ((1usize << l) >> sx, (1usize << l) >> sy);
    let cur_ts = geo.rs_to_ts[rs];
    let cur_slice = m.ctb_slice_addr[rs];
    let cur_across = m.slices[m.ctb_slice_idx[rs] as usize].loop_filter_across_slices;
    let mut avail = [[false; 3]; 3];
    let simple_avail = m.slices.len() == 1 && (pps.loop_filter_across_tiles || !pps.tiles);
    for (j, row) in avail.iter_mut().enumerate() {
        for (i, a) in row.iter_mut().enumerate() {
            let (nx, ny) = (rx as isize + i as isize - 1, ry as isize + j as isize - 1);
            if nx < 0 || ny < 0 || nx as usize >= sps.ctb_w || ny as usize >= sps.ctb_h {
                continue;
            }
            // a CTB cut short by the picture edge has no neighbour to its right or below
            if (i == 2 && x1 != x0 + cw_ctb) || (j == 2 && y1 != y0 + ch_ctb) {
                continue;
            }
            if simple_avail {
                *a = true;
                continue;
            }
            let nrs = ny as usize * sps.ctb_w + nx as usize;
            let mut ok = true;
            if nrs != rs {
                let n_ts = geo.rs_to_ts[nrs];
                if m.ctb_slice_addr[nrs] != cur_slice {
                    let n_across = m.slices[m.ctb_slice_idx[nrs] as usize].loop_filter_across_slices;
                    if (n_ts < cur_ts && !cur_across) || (cur_ts < n_ts && !n_across) {
                        ok = false;
                    }
                }
                if !pps.loop_filter_across_tiles && geo.tile_id[n_ts] != geo.tile_id[cur_ts] {
                    ok = false;
                }
            }
            *a = ok;
        }
    }
    // 0 before the CTB, 1 inside, 2 after
    let cat = |v: isize, lo: usize, hi: usize| -> usize {
        if v < lo as isize {
            0
        } else if v >= hi as isize {
            2
        } else {
            1
        }
    };
    let off_of = |sum: i32| -> i32 {
        match sum {
            -2 => offs[0],
            -1 => offs[1],
            1 => offs[2],
            2 => offs[3],
            _ => 0,
        }
    };
    for y in y0..y1 {
        let (ay, by) = (y as isize + na.1, y as isize + nb.1);
        let (cya, cyb) = (cat(ay, y0, y1), cat(by, y0, y1));
        let srow = (y - src_row0) * pw;
        let arow = (ay - src_row0 as isize) * pw as isize;
        let brow = (by - src_row0 as isize) * pw as isize;
        let one = |x: usize, dst: &mut [u16]| {
            let (ax, bx) = (x as isize + na.0, x as isize + nb.0);
            if avail[cya][cat(ax, x0, x1)] && avail[cyb][cat(bx, x0, x1)] {
                let v = src[srow + x] as i32;
                let sum = (v - src[(arow + ax) as usize] as i32).signum() + (v - src[(brow + bx) as usize] as i32).signum();
                dst[(y - row0) * pw + x] = (v + off_of(sum)).clamp(0, maxv) as u16;
            }
        };
        // when no column needs a CTB that is out of bounds, the whole row goes at once
        let usable = |x: usize| avail[cya][cat(x as isize + na.0, x0, x1)] && avail[cyb][cat(x as isize + nb.0, x0, x1)];
        if usable(x0) && usable(x1 - 1) && avail[cya][1] && avail[cyb][1] {
            let n = x1 - x0;
            let a0 = (arow + na.0 + x0 as isize) as usize;
            let b0 = (brow + nb.0 + x0 as isize) as usize;
            edge_row(&mut dst[(y - row0) * pw + x0..(y - row0) * pw + x1], &src[srow + x0..srow + x1], &src[a0..a0 + n], &src[b0..b0 + n], offs, maxv, avx2);
            continue;
        }
        // the first and last columns may reach into the CTBs beside this one; the columns between cannot
        let (mx0, mx1) = if x1 - x0 > 2 { (x0 + 1, x1 - 1) } else { (x1, x1) };
        for x in x0..mx0.min(x1) {
            one(x, dst);
        }
        if mx0 < mx1 {
            if avail[cya][1] && avail[cyb][1] {
                let n = mx1 - mx0;
                let a0 = (arow + na.0 + mx0 as isize) as usize;
                let b0 = (brow + nb.0 + mx0 as isize) as usize;
                edge_row(&mut dst[(y - row0) * pw + mx0..(y - row0) * pw + mx1], &src[srow + mx0..srow + mx1], &src[a0..a0 + n], &src[b0..b0 + n], offs, maxv, avx2);
            }
            for x in mx1..x1 {
                one(x, dst);
            }
        }
    }
}

/// 8-bit `u8` SAO of one CTB of component `c` (for row-following pictures with no exempt samples).
#[allow(clippy::too_many_arguments)]
fn sao_ctb_u8(m: &SaoMeta, sps: &Sps, pps: &Pps, geo: &Geometry, c: usize, rx: usize, ry: usize, region: (usize, usize, usize, usize), pw: usize, source: (&[u8], usize), dst: &mut [u8], row0: usize, offs: [i32; 4], avx2: bool) {
    let (x0, y0, x1, y1) = region;
    let (src, src_row0) = source;
    let rs = ry * sps.ctb_w + rx;
    let s = m.sao[rs];
    if s.kind[c] == 1 {
        for y in y0..y1 {
            let srow = (y - src_row0) * pw;
            band_row_u8(&mut dst[(y - row0) * pw + x0..(y - row0) * pw + x1], &src[srow + x0..srow + x1], offs, s.band_pos[c] as i32, avx2);
        }
        return;
    }
    let (na, nb): ((isize, isize), (isize, isize)) = match s.eo_class[c] {
        0 => ((-1, 0), (1, 0)),
        1 => ((0, -1), (0, 1)),
        2 => ((-1, -1), (1, 1)),
        _ => ((1, -1), (-1, 1)),
    };
    let l = sps.log2_ctb;
    let (sx, sy) = if c == 0 { (0, 0) } else { sps.chroma_shift() };
    let (cw_ctb, ch_ctb) = ((1usize << l) >> sx, (1usize << l) >> sy);
    let cur_ts = geo.rs_to_ts[rs];
    let cur_slice = m.ctb_slice_addr[rs];
    let cur_across = m.slices[m.ctb_slice_idx[rs] as usize].loop_filter_across_slices;
    let mut avail = [[false; 3]; 3];
    let simple_avail = m.slices.len() == 1 && (pps.loop_filter_across_tiles || !pps.tiles);
    for (j, row) in avail.iter_mut().enumerate() {
        for (i, a) in row.iter_mut().enumerate() {
            let (nx, ny) = (rx as isize + i as isize - 1, ry as isize + j as isize - 1);
            if nx < 0 || ny < 0 || nx as usize >= sps.ctb_w || ny as usize >= sps.ctb_h {
                continue;
            }
            if (i == 2 && x1 != x0 + cw_ctb) || (j == 2 && y1 != y0 + ch_ctb) {
                continue;
            }
            if simple_avail {
                *a = true;
                continue;
            }
            let nrs = ny as usize * sps.ctb_w + nx as usize;
            let mut ok = true;
            if nrs != rs {
                let n_ts = geo.rs_to_ts[nrs];
                if m.ctb_slice_addr[nrs] != cur_slice {
                    let n_across = m.slices[m.ctb_slice_idx[nrs] as usize].loop_filter_across_slices;
                    if (n_ts < cur_ts && !cur_across) || (cur_ts < n_ts && !n_across) {
                        ok = false;
                    }
                }
                if !pps.loop_filter_across_tiles && geo.tile_id[n_ts] != geo.tile_id[cur_ts] {
                    ok = false;
                }
            }
            *a = ok;
        }
    }
    let cat = |v: isize, lo: usize, hi: usize| -> usize {
        if v < lo as isize { 0 } else if v >= hi as isize { 2 } else { 1 }
    };
    let off_of = |sum: i32| -> i32 {
        match sum { -2 => offs[0], -1 => offs[1], 1 => offs[2], 2 => offs[3], _ => 0 }
    };
    for y in y0..y1 {
        let (ay, by) = (y as isize + na.1, y as isize + nb.1);
        let (cya, cyb) = (cat(ay, y0, y1), cat(by, y0, y1));
        let srow = (y - src_row0) * pw;
        let arow = (ay - src_row0 as isize) * pw as isize;
        let brow = (by - src_row0 as isize) * pw as isize;
        let one = |x: usize, dst: &mut [u8]| {
            let (ax, bx) = (x as isize + na.0, x as isize + nb.0);
            if avail[cya][cat(ax, x0, x1)] && avail[cyb][cat(bx, x0, x1)] {
                let v = src[srow + x] as i32;
                let sum = (v - src[(arow + ax) as usize] as i32).signum() + (v - src[(brow + bx) as usize] as i32).signum();
                dst[(y - row0) * pw + x] = (v + off_of(sum)).clamp(0, 255) as u8;
            }
        };
        let usable = |x: usize| avail[cya][cat(x as isize + na.0, x0, x1)] && avail[cyb][cat(x as isize + nb.0, x0, x1)];
        if usable(x0) && usable(x1 - 1) && avail[cya][1] && avail[cyb][1] {
            let n = x1 - x0;
            let a0 = (arow + na.0 + x0 as isize) as usize;
            let b0 = (brow + nb.0 + x0 as isize) as usize;
            edge_row_u8(&mut dst[(y - row0) * pw + x0..(y - row0) * pw + x1], &src[srow + x0..srow + x1], &src[a0..a0 + n], &src[b0..b0 + n], offs, avx2);
            continue;
        }
        let (mx0, mx1) = if x1 - x0 > 2 { (x0 + 1, x1 - 1) } else { (x1, x1) };
        for x in x0..mx0.min(x1) {
            one(x, dst);
        }
        if mx0 < mx1 {
            if avail[cya][1] && avail[cyb][1] {
                let n = mx1 - mx0;
                let a0 = (arow + na.0 + mx0 as isize) as usize;
                let b0 = (brow + nb.0 + mx0 as isize) as usize;
                edge_row_u8(&mut dst[(y - row0) * pw + mx0..(y - row0) * pw + mx1], &src[srow + mx0..srow + mx1], &src[a0..a0 + n], &src[b0..b0 + n], offs, avx2);
            }
            for x in mx1..x1 {
                one(x, dst);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dispatching row kernels (AVX2 where the processor has it) against the portable ones.
    #[test]
    fn sao_rows_match_the_scalar_code() {
        let mut seed = 7u32;
        let mut rng = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for bd in [8u32, 10, 12] {
            let maxv = (1i32 << bd) - 1;
            for n in [1usize, 3, 8, 15, 16, 17, 31, 62, 64] {
                for _ in 0..50 {
                    // flat areas make equal neighbours likely, wide ranges make the extremes
                    let m = if rng() % 2 == 0 { 4 } else { 1 << bd };
                    let mut px = || -> Vec<u16> { (0..n).map(|_| (rng() % m) as u16).collect() };
                    let (cur, a, b) = (px(), px(), px());
                    let offs = [(rng() % 8) as i32, (rng() % 8) as i32, -((rng() % 8) as i32), -((rng() % 8) as i32)];
                    let (mut d1, mut d2) = (vec![0u16; n], vec![0u16; n]);
                    #[cfg(target_arch = "x86_64")]
                    let avx2 = is_x86_feature_detected!("avx2");
                    #[cfg(not(target_arch = "x86_64"))]
                    let avx2 = false;
                    edge_row(&mut d1, &cur, &a, &b, offs, maxv, avx2);
                    sao_edge_row(&mut d2, &cur, &a, &b, offs, maxv);
                    assert_eq!(d1, d2, "edge, {n} samples, {bd} bits");
                    let (band_pos, shift) = ((rng() % 32) as i32, bd - 5);
                    band_row(&mut d1, &cur, offs, band_pos, shift, maxv, avx2);
                    sao_band_row(&mut d2, &cur, offs, band_pos, shift, maxv);
                    assert_eq!(d1, d2, "band, {n} samples, {bd} bits");
                    let mut d3 = cur.clone();
                    band_row_in_place(&mut d3, offs, band_pos, shift, maxv, avx2);
                    assert_eq!(d3, d2, "band_in_place, {n} samples, {bd} bits");
                    if bd == 8 {
                        let cur8: Vec<u8> = cur.iter().map(|&v| v as u8).collect();
                        let a8: Vec<u8> = a.iter().map(|&v| v as u8).collect();
                        let b8: Vec<u8> = b.iter().map(|&v| v as u8).collect();
                        let mut g1 = vec![0u8; n];
                        edge_row_u8(&mut g1, &cur8, &a8, &b8, offs, avx2);
                        let mut e1 = vec![0u8; n];
                        sao_edge_row_u8(&mut e1, &cur8, &a8, &b8, offs);
                        assert_eq!(g1, e1, "edge_u8, {n} samples");
                        band_row_u8(&mut g1, &cur8, offs, band_pos, avx2);
                        let expected_band: Vec<u8> = d2.iter().map(|&v| v as u8).collect();
                        assert_eq!(g1, expected_band, "band_u8, {n} samples");
                        let mut g3 = cur8.clone();
                        band_row_in_place_u8(&mut g3, offs, band_pos, avx2);
                        assert_eq!(g3, expected_band, "band_in_place_u8, {n} samples");
                    }
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    #[cfg_attr(target_arch = "aarch64", allow(unused_unsafe))]
    fn luma_deblock_simd_matches_scalar() {
        #[cfg(target_arch = "aarch64")]
        use {super::luma_segment_dispatch as simd, super::luma_segment_u8_dispatch as simd_u8};
        #[cfg(target_arch = "x86_64")]
        use {x86::luma_segment_simd as simd, x86::luma_segment_simd_u8 as simd_u8};
        #[cfg(target_arch = "x86_64")]
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 12345u32;
        let mut rng = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let stride = 16usize;
        for bd in [8u32, 10] {
            let maxv = (1u32 << bd) - 1;
            for trial in 0..400 {
                let smooth = trial % 3 == 0;
                let base = (rng() % (maxv + 1)) as i32;
                let mut plane = vec![0u16; stride * 16];
                for v in &mut plane {
                    *v = if smooth {
                        (base + (rng() % 7) as i32 - 3).clamp(0, maxv as i32) as u16
                    } else {
                        (rng() % (maxv + 1)) as u16
                    };
                }
                let bs = (rng() % 2 + 1) as u8;
                let qpl = (rng() % 52) as i32;
                let beta_off = (rng() % 13) as i32 - 6;
                let tc_off = (rng() % 13) as i32 - 6;
                let no_p = rng() % 8 == 0;
                let no_q = rng() % 8 == 0;

                // Vertical edge
                let mut p_scalar = plane.clone();
                let mut p_simd = plane.clone();
                let pos_v = 4 * stride + 6;
                luma_segment::<true>(&mut p_scalar, pos_v, stride, bs, qpl, beta_off, tc_off, bd, no_p, no_q);
                unsafe { simd::<true>(&mut p_simd, pos_v, stride, bs, qpl, beta_off, tc_off, bd, no_p, no_q) };
                assert_eq!(p_simd, p_scalar, "vertical bd={bd} trial={trial}");

                // Horizontal edge
                let mut p_scalar = plane.clone();
                let mut p_simd = plane.clone();
                let pos_h = 6 * stride + 4;
                luma_segment::<false>(&mut p_scalar, pos_h, stride, bs, qpl, beta_off, tc_off, bd, no_p, no_q);
                unsafe { simd::<false>(&mut p_simd, pos_h, stride, bs, qpl, beta_off, tc_off, bd, no_p, no_q) };
                assert_eq!(p_simd, p_scalar, "horizontal bd={bd} trial={trial}");

                if bd == 8 {
                    let plane8: Vec<u8> = plane.iter().map(|&v| v as u8).collect();
                    let mut p8_sc = plane8.clone();
                    let mut p8_si = plane8.clone();
                    luma_segment_u8::<true>(&mut p8_sc, pos_v, stride, bs, qpl, beta_off, tc_off, no_p, no_q);
                    unsafe { simd_u8::<true>(&mut p8_si, pos_v, stride, bs, qpl, beta_off, tc_off, no_p, no_q) };
                    assert_eq!(p8_si, p8_sc, "vertical u8 trial={trial}");

                    let mut p8_sc = plane8.clone();
                    let mut p8_si = plane8;
                    luma_segment_u8::<false>(&mut p8_sc, pos_h, stride, bs, qpl, beta_off, tc_off, no_p, no_q);
                    unsafe { simd_u8::<false>(&mut p8_si, pos_h, stride, bs, qpl, beta_off, tc_off, no_p, no_q) };
                    assert_eq!(p8_si, p8_sc, "horizontal u8 trial={trial}");
                }
            }
        }
    }
}
