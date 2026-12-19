//! Prediction and residual reconstruction of one block.

use super::dec::*;
use super::intrapred;
use super::itx;
use super::tables::*;

const VERT_PRED: u8 = 0;
const HOR_PRED: u8 = 1;
const DC_PRED_: u8 = 2;
const DIAG_DOWN_LEFT_PRED: u8 = 3;
const DIAG_DOWN_RIGHT_PRED: u8 = 4;
const VERT_RIGHT_PRED: u8 = 5;
const HOR_DOWN_PRED: u8 = 6;
const VERT_LEFT_PRED: u8 = 7;
const HOR_UP_PRED: u8 = 8;
const TM_VP8_PRED: u8 = 9;
const LEFT_DC_PRED: u8 = 10;
const TOP_DC_PRED: u8 = 11;

/// (needs_left, needs_top, needs_topleft, needs_topright) per prediction mode (0..=14).
fn edge_needs(mode: u8) -> (bool, bool, bool, bool) {
    match mode {
        VERT_PRED => (false, true, false, false),
        HOR_PRED => (true, false, false, false),
        DC_PRED_ => (true, true, false, false),
        DIAG_DOWN_LEFT_PRED => (false, true, false, true),
        DIAG_DOWN_RIGHT_PRED | VERT_RIGHT_PRED | HOR_DOWN_PRED | TM_VP8_PRED => (true, true, true, false),
        VERT_LEFT_PRED => (false, true, false, true),
        HOR_UP_PRED => (true, false, false, false),
        LEFT_DC_PRED => (true, false, false, false),
        TOP_DC_PRED => (false, true, false, false),
        _ => (false, false, false, false),
    }
}

fn rdiv(a: i32, b: i32) -> i32 {
    (if a >= 0 { a + (b >> 1) } else { a - (b >> 1) }) / b
}

fn mv2(a: Mv, b: Mv) -> Mv {
    Mv { x: rdiv(a.x as i32 + b.x as i32, 2) as i16, y: rdiv(a.y as i32 + b.y as i32, 2) as i16 }
}

fn mv4(a: Mv, b: Mv, c: Mv, d: Mv) -> Mv {
    Mv {
        x: rdiv(a.x as i32 + b.x as i32 + c.x as i32 + d.x as i32, 4) as i16,
        y: rdiv(a.y as i32 + b.y as i32 + c.y as i32 + d.y as i32, 4) as i16,
    }
}

impl Dec {
    /// Builds the prediction edges for a transform block at 4x4 unit (x4, y4) of the block and
    /// returns the mode to use after fallbacks for missing neighbours.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn intra_edges(&self, pl: usize, mode: u8, px: usize, py: usize, tx: usize, x4: usize, y4: usize, w4: usize, top: &mut [u16; 65], left: &mut [u16; 32]) -> u8 {
        let (ss_h, ss_v) = if pl == 0 { (0, 0) } else { (self.ss_h, self.ss_v) };
        let have_top = self.row > 0 || y4 > 0;
        let have_left = self.col > self.tile_col_start || x4 > 0;
        let have_right = x4 + 1 < w4;
        let bpp = self.bpp;
        let mode = MODE_CONV[mode as usize][have_left as usize][have_top as usize];
        let (needs_left, needs_top, needs_topleft, needs_topright) = edge_needs(mode);
        let n = 4usize << tx;
        let (plane, row0) = self.cur_plane_ref(pl);
        let stride = self.cur_stride[pl];
        let py_rel = py - row0;
        let base = 128u16 << (bpp - 8);

        if needs_top {
            let n_have = (((self.cols - self.col) << (1 - ss_h)) - x4) * 4;
            let need_tr = if tx == 0 && needs_topright && have_right { 4 } else { 0 };
            if have_top {
                let o = (py_rel - 1) * stride + px;
                if n <= n_have {
                    top[1..=n].copy_from_slice(&plane[o..o + n]);
                } else {
                    top[1..=n_have].copy_from_slice(&plane[o..o + n_have]);
                    let v = plane[o + n_have - 1];
                    for t in &mut top[n_have + 1..=n] {
                        *t = v;
                    }
                }
            } else {
                for t in &mut top[1..=n] {
                    *t = base - 1;
                }
            }
            if needs_topleft {
                top[0] = if have_left && have_top { plane[(py_rel - 1) * stride + px - 1] } else if have_top { base + 1 } else { base - 1 };
            }
            if tx == 0 && needs_topright {
                if have_top && have_right && n + need_tr <= n_have {
                    let o = (py_rel - 1) * stride + px;
                    top[5..9].copy_from_slice(&plane[o + 4..o + 8]);
                } else {
                    let v = top[4];
                    for t in &mut top[5..9] {
                        *t = v;
                    }
                }
            } else if needs_topright {
                let v = top[n];
                for t in &mut top[n + 1..=2 * n] {
                    *t = v;
                }
            }
        }
        if needs_left {
            if have_left {
                let n_have = (((self.rows - self.row) << (1 - ss_v)) - y4) * 4;
                let cnt = n.min(n_have);
                for i in 0..cnt {
                    left[i] = plane[(py_rel + i) * stride + px - 1];
                }
                let v = left[cnt - 1];
                for l in &mut left[cnt..n] {
                    *l = v;
                }
            } else {
                for l in &mut left[..n] {
                    *l = base + 1;
                }
            }
        }
        mode
    }

    /// Native 8-bit intra edges directly from `cur_plane8_ref`.
    #[allow(clippy::too_many_arguments)]
    fn intra_edges_u8(
        &self,
        pl: usize,
        mode: u8,
        px: usize,
        py: usize,
        tx: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        top: &mut [u8; 65],
        left: &mut [u8; 32],
    ) -> u8 {
        let (ss_h, ss_v) = if pl == 0 { (0, 0) } else { (self.ss_h, self.ss_v) };
        let have_top = self.row > 0 || y4 > 0;
        let have_left = self.col > self.tile_col_start || x4 > 0;
        let have_right = x4 + 1 < w4;
        let mode = MODE_CONV[mode as usize][have_left as usize][have_top as usize];
        let (needs_left, needs_top, needs_topleft, needs_topright) = edge_needs(mode);
        let n = 4usize << tx;
        let (plane, row0) = self.cur_plane8_ref(pl);
        let stride = self.cur_stride[pl];
        let py_rel = py - row0;

        if needs_top {
            let n_have = (((self.cols - self.col) << (1 - ss_h)) - x4) * 4;
            let need_tr = if tx == 0 && needs_topright && have_right { 4 } else { 0 };
            if have_top {
                let o = (py_rel - 1) * stride + px;
                if n <= n_have {
                    top[1..=n].copy_from_slice(&plane[o..o + n]);
                } else {
                    top[1..=n_have].copy_from_slice(&plane[o..o + n_have]);
                    top[n_have + 1..=n].fill(plane[o + n_have - 1]);
                }
            } else {
                top[1..=n].fill(127);
            }
            if needs_topleft {
                top[0] = if have_left && have_top {
                    plane[(py_rel - 1) * stride + px - 1]
                } else if have_top {
                    129
                } else {
                    127
                };
            }
            if tx == 0 && needs_topright {
                if have_top && have_right && n + need_tr <= n_have {
                    let o = (py_rel - 1) * stride + px;
                    top[5..9].copy_from_slice(&plane[o + 4..o + 8]);
                } else {
                    let v = top[4];
                    top[5..9].fill(v);
                }
            } else if needs_topright {
                let v = top[n];
                top[n + 1..=2 * n].fill(v);
            }
        }
        if needs_left {
            if have_left {
                let n_have = (((self.rows - self.row) << (1 - ss_v)) - y4) * 4;
                let cnt = n.min(n_have);
                for i in 0..cnt {
                    left[i] = plane[(py_rel + i) * stride + px - 1];
                }
                let v = left[cnt - 1];
                left[cnt..n].fill(v);
            } else {
                left[..n].fill(129);
            }
        }
        mode
    }

    fn add_residual_u8(&mut self, pl: usize, tx: usize, txtp: usize, n: usize, eob: usize, px: usize, py: usize) {
        let stride = self.cur_stride[pl];
        let lossless = self.h.lossless;
        let has_avx2 = self.has_avx2;
        let coefs = if pl == 0 { &mut self.block[16 * n..] } else { &mut self.uvblock[pl - 1][16 * n..] };
        let (dst_plane, row0) = if let Some(p) = &mut self.publ {
            p.plane8_tail_mut(pl)
        } else {
            (&mut self.cur.planes8[pl][..], self.cur_plane_row0[pl])
        };
        let off = (py - row0) * stride + px;
        let dst = &mut dst_plane[off..];
        if lossless {
            itx::iwht_add_u8(coefs, dst, stride, eob);
        } else {
            itx::inverse_add_u8_with(tx, txtp, coefs, dst, stride, eob, has_avx2);
        }
    }

    fn intra_recon_u8(&mut self) {
        let (row, col) = (self.row, self.col);
        let b = self.b;
        let bs = b.bs;
        let mut w4 = (BWH_TAB[1][bs][0] as usize) << 1;
        let h4 = (BWH_TAB[1][bs][1] as usize) << 1;
        let step1d = 1usize << b.tx;
        let step = 1usize << (b.tx * 2);
        let mut end_x = (2 * (self.cols - col)).min(w4);
        let mut end_y = (2 * (self.rows - row)).min(h4);
        let mut top = [0u8; 65];
        let mut left = [0u8; 32];

        let mut n = 0;
        let mut y = 0;
        while y < end_y {
            let mut x = 0;
            while x < end_x {
                let mode0 = b.mode[if bs > BS_8X8 && b.tx == 0 { y * 2 + x } else { 0 }];
                let txtp = INTRA_TXFM_TYPE[mode0 as usize] as usize;
                let eob = if b.skip { 0 } else { self.eob[n] as usize };
                let (px, py) = (col * 8 + x * 4, row * 8 + y * 4);
                let mode = self.intra_edges_u8(0, mode0, px, py, b.tx, x, y, w4, &mut top, &mut left);
                let stride = self.cur_stride[0];
                let has_avx2 = self.has_avx2;
                let (plane, row0) = self.cur_plane8_mut(0);
                intrapred::predict_u8_with(mode, b.tx, &mut plane[(py - row0) * stride + px..], stride, &top, &left, has_avx2);
                if eob > 0 {
                    self.add_residual_u8(0, b.tx, txtp, n, eob, px, py);
                }
                x += step1d;
                n += step;
            }
            y += step1d;
        }

        w4 >>= self.ss_h;
        end_x >>= self.ss_h;
        end_y >>= self.ss_v;
        let uvstep1d = 1usize << b.uvtx;
        let step = 1usize << (b.uvtx * 2);
        for p in 0..2 {
            let mut n = 0;
            let mut y = 0;
            while y < end_y {
                let mut x = 0;
                while x < end_x {
                    let eob = if b.skip { 0 } else { self.uveob[p][n] as usize };
                    let px = ((col * 8) >> self.ss_h) + x * 4;
                    let py = ((row * 8) >> self.ss_v) + y * 4;
                    let mode = self.intra_edges_u8(1 + p, b.uvmode, px, py, b.uvtx, x, y, w4, &mut top, &mut left);
                    let stride = self.cur_stride[1 + p];
                    let has_avx2 = self.has_avx2;
                    let (plane, row0) = self.cur_plane8_mut(1 + p);
                    intrapred::predict_u8_with(mode, b.uvtx, &mut plane[(py - row0) * stride + px..], stride, &top, &left, has_avx2);
                    if eob > 0 {
                        self.add_residual_u8(1 + p, b.uvtx, 0, n, eob, px, py);
                    }
                    x += uvstep1d;
                    n += step;
                }
                y += uvstep1d;
            }
        }
    }

    fn add_residual(&mut self, pl: usize, tx: usize, txtp: usize, n: usize, eob: usize, px: usize, py: usize) {
        if self.use_u8 {
            self.add_residual_u8(pl, tx, txtp, n, eob, px, py);
            return;
        }
        let stride = self.cur_stride[pl];
        let lossless = self.h.lossless;
        let bpp = self.bpp;
        let has_avx2 = self.has_avx2;
        let coefs = if pl == 0 { &mut self.block[16 * n..] } else { &mut self.uvblock[pl - 1][16 * n..] };
        let (dst_plane, row0) = if let Some(p) = &mut self.publ { p.plane_tail_mut(pl) } else { (&mut self.cur.planes[pl][..], self.cur_plane_row0[pl]) };
        let off = (py - row0) * stride + px;
        let dst = &mut dst_plane[off..];
        if lossless {
            itx::iwht_add(coefs, dst, stride, eob, bpp);
        } else {
            itx::inverse_add_with(tx, txtp, coefs, dst, stride, eob, bpp, has_avx2);
        }
    }

    pub fn intra_recon(&mut self) {
        if self.use_u8 {
            self.intra_recon_u8();
            return;
        }
        let (row, col) = (self.row, self.col);
        let b = self.b;
        let bs = b.bs;
        let mut w4 = (BWH_TAB[1][bs][0] as usize) << 1;
        let h4 = (BWH_TAB[1][bs][1] as usize) << 1;
        let step1d = 1usize << b.tx;
        let step = 1usize << (b.tx * 2);
        let mut end_x = (2 * (self.cols - col)).min(w4);
        let mut end_y = (2 * (self.rows - row)).min(h4);
        let mut top = [0u16; 65];
        let mut left = [0u16; 32];

        let mut n = 0;
        let mut y = 0;
        while y < end_y {
            let mut x = 0;
            while x < end_x {
                let mode0 = b.mode[if bs > BS_8X8 && b.tx == 0 { y * 2 + x } else { 0 }];
                let txtp = INTRA_TXFM_TYPE[mode0 as usize] as usize;
                let eob = if b.skip { 0 } else { self.eob[n] as usize };
                let (px, py) = (col * 8 + x * 4, row * 8 + y * 4);
                let mode = self.intra_edges(0, mode0, px, py, b.tx, x, y, w4, &mut top, &mut left);
                let stride = self.cur_stride[0];
                let bpp = self.bpp;
                let has_avx2 = self.has_avx2;
                let (plane, row0) = self.cur_plane_mut(0);
                intrapred::predict_with(mode, b.tx, &mut plane[(py - row0) * stride + px..], stride, &top, &left, bpp, has_avx2);
                if eob > 0 {
                    self.add_residual(0, b.tx, txtp, n, eob, px, py);
                }
                x += step1d;
                n += step;
            }
            y += step1d;
        }

        w4 >>= self.ss_h;
        end_x >>= self.ss_h;
        end_y >>= self.ss_v;
        let uvstep1d = 1usize << b.uvtx;
        let step = 1usize << (b.uvtx * 2);
        for p in 0..2 {
            let mut n = 0;
            let mut y = 0;
            while y < end_y {
                let mut x = 0;
                while x < end_x {
                    let eob = if b.skip { 0 } else { self.uveob[p][n] as usize };
                    let px = ((col * 8) >> self.ss_h) + x * 4;
                    let py = ((row * 8) >> self.ss_v) + y * 4;
                    let mode = self.intra_edges(1 + p, b.uvmode, px, py, b.uvtx, x, y, w4, &mut top, &mut left);
                    let stride = self.cur_stride[1 + p];
                    let bpp = self.bpp;
                    let has_avx2 = self.has_avx2;
                    let (plane, row0) = self.cur_plane_mut(1 + p);
                    intrapred::predict_with(mode, b.uvtx, &mut plane[(py - row0) * stride + px..], stride, &top, &left, bpp, has_avx2);
                    if eob > 0 {
                        self.add_residual(1 + p, b.uvtx, 0, n, eob, px, py);
                    }
                    x += uvstep1d;
                    n += step;
                }
                y += uvstep1d;
            }
        }
    }

    /// Motion compensated prediction of a bw x bh block at (x, y) of plane `pl`, with the motion
    /// vector given in 1/16 sample units of that plane. `w`/`h` are the reference plane's size.
    #[allow(clippy::too_many_arguments)]
    fn mc_block(&mut self, pl: usize, ref_slot: usize, x: usize, y: usize, mvx: i32, mvy: i32, bw: usize, bh: usize, w: i32, h: i32, filt: usize, avg: bool) {
        let fx = x as i32 * 16 + mvx;
        let fy = y as i32 * 16 + mvy;
        let (ix, iy) = (fx >> 4, fy >> 4);
        let (mx, my) = ((fx & 15) as usize, (fy & 15) as usize);
        let r = self.refs[ref_slot].as_deref().unwrap();
        let last_row = (iy + bh as i32 + if my != 0 { 4 } else { 0 }).clamp(0, h - 1) as usize + 1;
        let need_y = if pl == 0 { last_row } else { (last_row << self.ss_v).min(r.h) };
        let ss = r.stride[pl];
        let stride = self.cur_stride[pl];
        let (dst, row0) = if let Some(p) = &mut self.publ { p.plane_tail_mut(pl) } else { (&mut self.cur.planes[pl][..], self.cur_plane_row0[pl]) };
        let y = y - row0;

        // Fallback when a synchronous `u16` frame references a parallel-decoded `u8` `SharedPic`.
        if !r.has_u16() && r.is_u8() {
            let src8 = r.plane8_cached(pl, need_y, &mut self.ref_pix_done[ref_slot]);
            if mx == 0 && my == 0 {
                for j in 0..bh {
                    let yy = (iy + j as i32).clamp(0, h - 1) as usize;
                    let srow = &src8[yy * ss..];
                    let do_ = (y + j) * stride + x;
                    if !avg {
                        for i in 0..bw {
                            dst[do_ + i] = srow[(ix + i as i32).clamp(0, w - 1) as usize] as u16;
                        }
                    } else {
                        for i in 0..bw {
                            let v = srow[(ix + i as i32).clamp(0, w - 1) as usize] as i32;
                            let d = &mut dst[do_ + i];
                            *d = ((*d as i32 + v + 1) >> 1) as u16;
                        }
                    }
                }
                return;
            }
            let tw = bw + 7;
            let th = bh + 7;
            let (r0, r1) = if my != 0 { (0, th) } else { (3, 3 + bh) };
            let tmp = &mut *self.mc_tmp;
            for j in r0..r1 {
                let yy = (iy - 3 + j as i32).clamp(0, h - 1) as usize;
                let row = &src8[yy * ss..];
                let t = &mut tmp[j * tw..j * tw + tw];
                for (i, v) in t.iter_mut().enumerate() {
                    *v = row[(ix - 3 + i as i32).clamp(0, w - 1) as usize] as u16;
                }
            }
            let maxv = (1i32 << self.bpp) - 1;
            let taps = |m: usize| -> [i32; 8] {
                if filt == 3 {
                    let mut t = [0i32; 8];
                    t[3] = 128 - 8 * m as i32;
                    t[4] = 8 * m as i32;
                    t
                } else {
                    let mut t = [0i32; 8];
                    for k in 0..8 {
                        t[k] = SUBPEL_FILTERS[filt][m][k] as i32;
                    }
                    t
                }
            };
            let mid = &mut *self.mc_mid;
            if my == 0 {
                let f = taps(mx);
                for j in 0..bh {
                    let ro = (j + 3) * tw;
                    let drow = &mut dst[(y + j) * stride + x..(y + j) * stride + x + bw];
                    for i in 0..bw {
                        let s: i32 = 64 + (0..8).map(|k| f[k] * tmp[ro + i + k] as i32).sum::<i32>();
                        let v = (s >> 7).clamp(0, maxv);
                        drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                    }
                }
                return;
            }
            if mx == 0 {
                let f = taps(my);
                for j in 0..bh {
                    let drow = &mut dst[(y + j) * stride + x..(y + j) * stride + x + bw];
                    for i in 0..bw {
                        let s: i32 = 64 + (0..8).map(|k| f[k] * tmp[(j + k) * tw + 3 + i] as i32).sum::<i32>();
                        let v = (s >> 7).clamp(0, maxv);
                        drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                    }
                }
                return;
            }
            let fh = taps(mx);
            let fv = taps(my);
            for j in r0..r1 {
                let ro = j * tw;
                let dst_row = &mut mid[j * 64..j * 64 + bw];
                for i in 0..bw {
                    let s: i32 = 64 + (0..8).map(|k| fh[k] * tmp[ro + i + k] as i32).sum::<i32>();
                    dst_row[i] = (s >> 7).clamp(0, maxv) as u16;
                }
            }
            for j in 0..bh {
                let drow = &mut dst[(y + j) * stride + x..(y + j) * stride + x + bw];
                for i in 0..bw {
                    let s: i32 = 64 + (0..8).map(|k| fv[k] * mid[(j + k) * 64 + i] as i32).sum::<i32>();
                    let v = (s >> 7).clamp(0, maxv);
                    drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                }
            }
            return;
        }
        let src = r.plane_cached(pl, need_y, &mut self.ref_pix_done[ref_slot]);

        // Fast path for integer motion vectors: zero temporary buffers, direct row copy/average.
        if mx == 0 && my == 0 {
            let inside = ix >= 0 && iy >= 0 && ix + bw as i32 <= w && iy + bh as i32 <= h;
            if inside {
                let (ux, uy) = (ix as usize, iy as usize);
                if !avg {
                    for j in 0..bh {
                        let so = (uy + j) * ss + ux;
                        let do_ = (y + j) * stride + x;
                        dst[do_..do_ + bw].copy_from_slice(&src[so..so + bw]);
                    }
                } else {
                    for j in 0..bh {
                        let so = (uy + j) * ss + ux;
                        let do_ = (y + j) * stride + x;
                        vp9_avg_row(&mut dst[do_..do_ + bw], &src[so..so + bw], self.has_avx2);
                    }
                }
            } else {
                for j in 0..bh {
                    let yy = (iy + j as i32).clamp(0, h - 1) as usize;
                    let srow = &src[yy * ss..];
                    let do_ = (y + j) * stride + x;
                    if !avg {
                        for i in 0..bw {
                            dst[do_ + i] = srow[(ix + i as i32).clamp(0, w - 1) as usize];
                        }
                    } else {
                        for i in 0..bw {
                            let v = srow[(ix + i as i32).clamp(0, w - 1) as usize] as i32;
                            let d = &mut dst[do_ + i];
                            *d = ((*d as i32 + v + 1) >> 1) as u16;
                        }
                    }
                }
            }
            return;
        }

        let tw = bw + 7;
        let th = bh + 7;
        let maxv = (1i32 << self.bpp) - 1;
        let taps = |m: usize| -> [i32; 8] {
            if filt == 3 {
                let mut t = [0i32; 8];
                t[3] = 128 - 8 * m as i32;
                t[4] = 8 * m as i32;
                t
            } else {
                let mut t = [0i32; 8];
                for k in 0..8 {
                    t[k] = SUBPEL_FILTERS[filt][m][k] as i32;
                }
                t
            }
        };

        let tmp = &mut *self.mc_tmp;
        let mid = &mut *self.mc_mid;
        let (r0, r1) = if my != 0 { (0, th) } else { (3, 3 + bh) };
        let inside = ix >= 3 && iy >= 3 && ix + bw as i32 + 4 <= w && iy + bh as i32 + 4 <= h;
        let (src_buf, src_stride, src_base): (&[u16], usize, usize) = if inside {
            (src, ss, (iy - 3) as usize * ss + (ix - 3) as usize)
        } else {
            for j in r0..r1 {
                let yy = (iy - 3 + j as i32).clamp(0, h - 1) as usize;
                let row = &src[yy * ss..];
                let t = &mut tmp[j * tw..j * tw + tw];
                for (i, v) in t.iter_mut().enumerate() {
                    *v = row[(ix - 3 + i as i32).clamp(0, w - 1) as usize];
                }
            }
            (&tmp[..], tw, 0)
        };

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = bw >= 4 && self.has_avx2;
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        // Direct 1D horizontal pass into dst when my == 0 (skips mid buffer copy).
        if my == 0 {
            let f = taps(mx);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2 checked above; src_base + (3 + bh - 1) * src_stride + bw + 7 <= src_buf.len().
                unsafe {
                    vp9_horiz_block_avx2(
                        &src_buf[src_base + 3 * src_stride..],
                        src_stride,
                        &mut dst[y * stride + x..],
                        stride,
                        bw,
                        bh,
                        &f,
                        maxv,
                        avg,
                        filt == 3,
                    );
                }
                return;
            }
            for j in 0..bh {
                let row_off = src_base + (j + 3) * src_stride;
                let drow = &mut dst[(y + j) * stride + x..(y + j) * stride + x + bw];
                for i in 0..bw {
                    let t = &src_buf[row_off + i..row_off + i + 8];
                    let s = 64
                        + f[0] * t[0] as i32
                        + f[1] * t[1] as i32
                        + f[2] * t[2] as i32
                        + f[3] * t[3] as i32
                        + f[4] * t[4] as i32
                        + f[5] * t[5] as i32
                        + f[6] * t[6] as i32
                        + f[7] * t[7] as i32;
                    let v = (s >> 7).clamp(0, maxv);
                    drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                }
            }
            return;
        }

        // Direct 1D vertical pass from src_buf when mx == 0 (skips mid buffer copy).
        if mx == 0 {
            let f = taps(my);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2 checked above; `(bh + 6) * src_stride + 3 + bw <= src_buf.len()`.
                unsafe {
                    vp9_vert_block_avx2(
                        &src_buf[src_base + 3..],
                        src_stride,
                        &mut dst[y * stride + x..],
                        stride,
                        bw,
                        bh,
                        &f,
                        maxv,
                        avg,
                        filt == 3,
                    );
                }
                return;
            }
            for j in 0..bh {
                let drow = &mut dst[(y + j) * stride + x..(y + j) * stride + x + bw];
                for i in 0..bw {
                    let o = src_base + 3 + i;
                    let s = 64
                        + f[0] * src_buf[o + j * src_stride] as i32
                        + f[1] * src_buf[o + (j + 1) * src_stride] as i32
                        + f[2] * src_buf[o + (j + 2) * src_stride] as i32
                        + f[3] * src_buf[o + (j + 3) * src_stride] as i32
                        + f[4] * src_buf[o + (j + 4) * src_stride] as i32
                        + f[5] * src_buf[o + (j + 5) * src_stride] as i32
                        + f[6] * src_buf[o + (j + 6) * src_stride] as i32
                        + f[7] * src_buf[o + (j + 7) * src_stride] as i32;
                    let v = (s >> 7).clamp(0, maxv);
                    drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                }
            }
            return;
        }

        // Full 2D separable subpel pass (mx != 0 && my != 0).
        let fh = taps(mx);
        let fv = taps(my);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: AVX2 checked above; bounds guaranteed by `th = bh + 7` and `mid` stride 64.
            unsafe {
                vp9_horiz_block_avx2(&src_buf[src_base..], src_stride, &mut mid[..], 64, bw, th, &fh, maxv, false, filt == 3);
                vp9_vert_block_avx2(&mid[..], 64, &mut dst[y * stride + x..], stride, bw, bh, &fv, maxv, avg, filt == 3);
            }
            return;
        }
        for j in r0..r1 {
            let row_off = src_base + j * src_stride;
            let dst_row = &mut mid[j * 64..j * 64 + bw];
            for i in 0..bw {
                let t = &src_buf[row_off + i..row_off + i + 8];
                let s = 64
                    + fh[0] * t[0] as i32
                    + fh[1] * t[1] as i32
                    + fh[2] * t[2] as i32
                    + fh[3] * t[3] as i32
                    + fh[4] * t[4] as i32
                    + fh[5] * t[5] as i32
                    + fh[6] * t[6] as i32
                    + fh[7] * t[7] as i32;
                dst_row[i] = (s >> 7).clamp(0, maxv) as u16;
            }
        }
        for j in 0..bh {
            let do_ = (y + j) * stride + x;
            let drow = &mut dst[do_..do_ + bw];
            for i in 0..bw {
                let s = 64
                    + fv[0] * mid[j * 64 + i] as i32
                    + fv[1] * mid[(j + 1) * 64 + i] as i32
                    + fv[2] * mid[(j + 2) * 64 + i] as i32
                    + fv[3] * mid[(j + 3) * 64 + i] as i32
                    + fv[4] * mid[(j + 4) * 64 + i] as i32
                    + fv[5] * mid[(j + 5) * 64 + i] as i32
                    + fv[6] * mid[(j + 6) * 64 + i] as i32
                    + fv[7] * mid[(j + 7) * 64 + i] as i32;
                let v = (s >> 7).clamp(0, maxv);
                drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
            }
        }
    }

    /// Native 8-bit motion-compensated prediction with 32-wide AVX2 `vpmaddubsw` filters.
    #[allow(clippy::too_many_arguments)]
    fn mc_block_u8(
        &mut self,
        pl: usize,
        ref_slot: usize,
        x: usize,
        y: usize,
        mvx: i32,
        mvy: i32,
        bw: usize,
        bh: usize,
        w: i32,
        h: i32,
        filt: usize,
        avg: bool,
    ) {
        let fx = x as i32 * 16 + mvx;
        let fy = y as i32 * 16 + mvy;
        let (ix, iy) = (fx >> 4, fy >> 4);
        let (mx, my) = ((fx & 15) as usize, (fy & 15) as usize);
        let r = self.refs[ref_slot].as_deref().unwrap();
        let last_row = (iy + bh as i32 + if my != 0 { 4 } else { 0 }).clamp(0, h - 1) as usize + 1;
        let need_y = if pl == 0 { last_row } else { (last_row << self.ss_v).min(r.h) };
        let src = r.plane8_cached(pl, need_y, &mut self.ref_pix_done[ref_slot]);
        let ss = r.stride[pl];
        let stride = self.cur_stride[pl];
        let (dst, row0) = if let Some(p) = &mut self.publ {
            p.plane8_tail_mut(pl)
        } else {
            (&mut self.cur.planes8[pl][..], self.cur_plane_row0[pl])
        };
        let y = y - row0;

        if mx == 0 && my == 0 {
            let inside = ix >= 0 && iy >= 0 && ix + bw as i32 <= w && iy + bh as i32 <= h;
            if inside {
                let (ux, uy) = (ix as usize, iy as usize);
                if !avg {
                    for j in 0..bh {
                        let so = (uy + j) * ss + ux;
                        let do_ = (y + j) * stride + x;
                        dst[do_..do_ + bw].copy_from_slice(&src[so..so + bw]);
                    }
                } else {
                    for j in 0..bh {
                        let so = (uy + j) * ss + ux;
                        let do_ = (y + j) * stride + x;
                        vp9_avg_row_u8(&mut dst[do_..do_ + bw], &src[so..so + bw], self.has_avx2);
                    }
                }
            } else {
                for j in 0..bh {
                    let yy = (iy + j as i32).clamp(0, h - 1) as usize;
                    let srow = &src[yy * ss..];
                    let do_ = (y + j) * stride + x;
                    if !avg {
                        for i in 0..bw {
                            dst[do_ + i] = srow[(ix + i as i32).clamp(0, w - 1) as usize];
                        }
                    } else {
                        for i in 0..bw {
                            let v = srow[(ix + i as i32).clamp(0, w - 1) as usize] as i32;
                            let d = &mut dst[do_ + i];
                            *d = ((*d as i32 + v + 1) >> 1) as u8;
                        }
                    }
                }
            }
            return;
        }

        let tw = bw + 7;
        let th = bh + 7;
        let taps = |m: usize| -> [i32; 8] {
            if filt == 3 {
                let mut t = [0i32; 8];
                t[3] = 128 - 8 * m as i32;
                t[4] = 8 * m as i32;
                t
            } else {
                let mut t = [0i32; 8];
                for k in 0..8 {
                    t[k] = SUBPEL_FILTERS[filt][m][k] as i32;
                }
                t
            }
        };

        let tmp = &mut *self.mc_tmp8;
        let mid = &mut *self.mc_mid8;
        let (r0, r1) = if my != 0 { (0, th) } else { (3, 3 + bh) };
        let inside = ix >= 3 && iy >= 3 && ix + bw as i32 + 4 <= w && iy + bh as i32 + 4 <= h;
        let (src_buf, src_stride, src_base): (&[u8], usize, usize) = if inside {
            (src, ss, (iy - 3) as usize * ss + (ix - 3) as usize)
        } else {
            for j in r0..r1 {
                let yy = (iy - 3 + j as i32).clamp(0, h - 1) as usize;
                let row = &src[yy * ss..];
                let t = &mut tmp[j * tw..j * tw + tw];
                for (i, v) in t.iter_mut().enumerate() {
                    *v = row[(ix - 3 + i as i32).clamp(0, w - 1) as usize];
                }
            }
            (&tmp[..], tw, 0)
        };

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = bw >= 4 && self.has_avx2;
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        if my == 0 {
            let f = taps(mx);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2 checked above; bounds guaranteed by `inside` or `tmp`.
                unsafe {
                    vp9_horiz_u8_avx2(
                        &src_buf[src_base + 3 * src_stride..],
                        src_stride,
                        &mut dst[y * stride + x..],
                        stride,
                        bw,
                        bh,
                        &f,
                        avg,
                        filt == 3,
                    );
                }
                return;
            }
            for j in 0..bh {
                let row_off = src_base + (j + 3) * src_stride;
                let drow = &mut dst[(y + j) * stride + x..(y + j) * stride + x + bw];
                for i in 0..bw {
                    let t = &src_buf[row_off + i..row_off + i + 8];
                    let s = 64
                        + f[0] * t[0] as i32
                        + f[1] * t[1] as i32
                        + f[2] * t[2] as i32
                        + f[3] * t[3] as i32
                        + f[4] * t[4] as i32
                        + f[5] * t[5] as i32
                        + f[6] * t[6] as i32
                        + f[7] * t[7] as i32;
                    let v = (s >> 7).clamp(0, 255);
                    drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u8 } else { v as u8 };
                }
            }
            return;
        }

        if mx == 0 {
            let f = taps(my);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2 checked above; `(bh + 6) * src_stride + 3 + bw <= src_buf.len()`.
                unsafe {
                    vp9_vert_u8_avx2(
                        &src_buf[src_base + 3..],
                        src_stride,
                        &mut dst[y * stride + x..],
                        stride,
                        bw,
                        bh,
                        &f,
                        avg,
                        filt == 3,
                    );
                }
                return;
            }
            for j in 0..bh {
                let drow = &mut dst[(y + j) * stride + x..(y + j) * stride + x + bw];
                for i in 0..bw {
                    let o = src_base + 3 + i;
                    let s = 64
                        + f[0] * src_buf[o + j * src_stride] as i32
                        + f[1] * src_buf[o + (j + 1) * src_stride] as i32
                        + f[2] * src_buf[o + (j + 2) * src_stride] as i32
                        + f[3] * src_buf[o + (j + 3) * src_stride] as i32
                        + f[4] * src_buf[o + (j + 4) * src_stride] as i32
                        + f[5] * src_buf[o + (j + 5) * src_stride] as i32
                        + f[6] * src_buf[o + (j + 6) * src_stride] as i32
                        + f[7] * src_buf[o + (j + 7) * src_stride] as i32;
                    let v = (s >> 7).clamp(0, 255);
                    drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u8 } else { v as u8 };
                }
            }
            return;
        }

        let fh = taps(mx);
        let fv = taps(my);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: AVX2 checked above; `th = bh + 7 <= 71` and `mid` stride 64.
            unsafe {
                vp9_horiz_u8_avx2(&src_buf[src_base..], src_stride, &mut mid[..], 64, bw, th, &fh, false, filt == 3);
                vp9_vert_u8_avx2(&mid[..], 64, &mut dst[y * stride + x..], stride, bw, bh, &fv, avg, filt == 3);
            }
            return;
        }
        for j in r0..r1 {
            let row_off = src_base + j * src_stride;
            let dst_row = &mut mid[j * 64..j * 64 + bw];
            for i in 0..bw {
                let t = &src_buf[row_off + i..row_off + i + 8];
                let s = 64
                    + fh[0] * t[0] as i32
                    + fh[1] * t[1] as i32
                    + fh[2] * t[2] as i32
                    + fh[3] * t[3] as i32
                    + fh[4] * t[4] as i32
                    + fh[5] * t[5] as i32
                    + fh[6] * t[6] as i32
                    + fh[7] * t[7] as i32;
                dst_row[i] = (s >> 7).clamp(0, 255) as u8;
            }
        }
        for j in 0..bh {
            let drow = &mut dst[(y + j) * stride + x..(y + j) * stride + x + bw];
            for i in 0..bw {
                let s = 64
                    + fv[0] * mid[j * 64 + i] as i32
                    + fv[1] * mid[(j + 1) * 64 + i] as i32
                    + fv[2] * mid[(j + 2) * 64 + i] as i32
                    + fv[3] * mid[(j + 3) * 64 + i] as i32
                    + fv[4] * mid[(j + 4) * 64 + i] as i32
                    + fv[5] * mid[(j + 5) * 64 + i] as i32
                    + fv[6] * mid[(j + 6) * 64 + i] as i32
                    + fv[7] * mid[(j + 7) * 64 + i] as i32;
                let v = (s >> 7).clamp(0, 255);
                drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u8 } else { v as u8 };
            }
        }
    }

    pub(super) fn mc_l(&mut self, ref_slot: usize, avg: bool, x: usize, y: usize, mv: Mv, bw: usize, bh: usize) {
        let f = self.b.filter as usize;
        let (w, h) = {
            let r = self.refs[ref_slot].as_deref().unwrap();
            (r.w as i32, r.h as i32)
        };
        if self.use_u8 {
            self.mc_block_u8(0, ref_slot, x, y, mv.x as i32 * 2, mv.y as i32 * 2, bw, bh, w, h, f, avg);
        } else {
            self.mc_block(0, ref_slot, x, y, mv.x as i32 * 2, mv.y as i32 * 2, bw, bh, w, h, f, avg);
        }
    }

    fn mc_c(&mut self, ref_slot: usize, avg: bool, x: usize, y: usize, mv: Mv, bw: usize, bh: usize) {
        let f = self.b.filter as usize;
        let (sh, sv) = (self.ss_h, self.ss_v);
        let (w, h) = {
            let r = self.refs[ref_slot].as_deref().unwrap();
            (((r.w + sh) >> sh) as i32, ((r.h + sv) >> sv) as i32)
        };
        let mx = (mv.x as i32) << (1 - sh);
        let my = (mv.y as i32) << (1 - sv);
        if self.use_u8 {
            for pl in 1..3 {
                self.mc_block_u8(pl, ref_slot, x, y, mx, my, bw, bh, w, h, f, avg);
            }
        } else {
            for pl in 1..3 {
                self.mc_block(pl, ref_slot, x, y, mx, my, bw, bh, w, h, f, avg);
            }
        }
    }

    pub(super) fn inter_pred(&mut self) {
        let (row, col) = (self.row, self.col);
        let b = self.b;
        let bs = b.bs;
        let (sh, sv) = (self.ss_h, self.ss_v);
        let nref = if b.comp { 2 } else { 1 };
        for k in 0..nref {
            let r = b.refs[k];
            let avg = k == 1;
            let mv = |i: usize| b.mv[i][k];
            let (lx, ly) = (col * 8, row * 8);
            if bs > BS_8X8 {
                if bs == BS_8X4 {
                    self.mc_l(r, avg, lx, ly, mv(0), 8, 4);
                    self.mc_l(r, avg, lx, ly + 4, mv(2), 8, 4);
                    let (cx, cw) = (lx >> sh, 8 >> sh);
                    if sv != 0 {
                        self.mc_c(r, avg, cx, row << 2, mv2(mv(0), mv(2)), cw, 4);
                    } else {
                        self.mc_c(r, avg, cx, ly, mv(0), cw, 4);
                        let m = if sh == 0 { mv(2) } else { mv2(mv(0), mv(2)) };
                        self.mc_c(r, avg, cx, ly + 4, m, cw, 4);
                    }
                } else if bs == BS_4X8 {
                    self.mc_l(r, avg, lx, ly, mv(0), 4, 8);
                    self.mc_l(r, avg, lx + 4, ly, mv(1), 4, 8);
                    let (cy, ch) = (ly >> sv, 8 >> sv);
                    if sh != 0 {
                        self.mc_c(r, avg, col << 2, cy, mv2(mv(0), mv(1)), 4, ch);
                    } else {
                        self.mc_c(r, avg, lx, cy, mv(0), 4, ch);
                        self.mc_c(r, avg, lx + 4, cy, mv(1), 4, ch);
                    }
                } else {
                    self.mc_l(r, avg, lx, ly, mv(0), 4, 4);
                    self.mc_l(r, avg, lx + 4, ly, mv(1), 4, 4);
                    self.mc_l(r, avg, lx, ly + 4, mv(2), 4, 4);
                    self.mc_l(r, avg, lx + 4, ly + 4, mv(3), 4, 4);
                    if sv != 0 {
                        if sh != 0 {
                            self.mc_c(r, avg, col << 2, row << 2, mv4(mv(0), mv(1), mv(2), mv(3)), 4, 4);
                        } else {
                            self.mc_c(r, avg, lx, row << 2, mv2(mv(0), mv(2)), 4, 4);
                            self.mc_c(r, avg, lx + 4, row << 2, mv2(mv(1), mv(3)), 4, 4);
                        }
                    } else if sh != 0 {
                        self.mc_c(r, avg, col << 2, ly, mv2(mv(0), mv(1)), 4, 4);
                        self.mc_c(r, avg, col << 2, ly + 4, mv2(mv(1), mv(2)), 4, 4);
                    } else {
                        self.mc_c(r, avg, lx, ly, mv(0), 4, 4);
                        self.mc_c(r, avg, lx + 4, ly, mv(1), 4, 4);
                        self.mc_c(r, avg, lx, ly + 4, mv(2), 4, 4);
                        self.mc_c(r, avg, lx + 4, ly + 4, mv(3), 4, 4);
                    }
                }
            } else {
                let bw = BWH_TAB[0][bs][0] as usize * 4;
                let bh = BWH_TAB[0][bs][1] as usize * 4;
                let uvbw = BWH_TAB[sh][bs][0] as usize * 4;
                let uvbh = BWH_TAB[sv][bs][1] as usize * 4;
                self.mc_l(r, avg, lx, ly, mv(0), bw, bh);
                self.mc_c(r, avg, lx >> sh, ly >> sv, mv(0), uvbw, uvbh);
            }
        }
    }

    pub fn inter_recon(&mut self) -> Result<(), &'static str> {
        let b = self.b;
        for k in 0..(1 + b.comp as usize) {
            match &self.refs[b.refs[k]] {
                Some(r) if r.w == self.h.width && r.h == self.h.height => {}
                Some(_) => return Err("scaled reference frames are not supported"),
                None => return Err("missing reference frame"),
            }
        }
        self.inter_pred();

        if !b.skip {
            let (row, col) = (self.row, self.col);
            let bs = b.bs;
            let w4 = (BWH_TAB[1][bs][0] as usize) << 1;
            let h4 = (BWH_TAB[1][bs][1] as usize) << 1;
            let step1d = 1usize << b.tx;
            let step = 1usize << (b.tx * 2);
            let end_x = (2 * (self.cols - col)).min(w4);
            let end_y = (2 * (self.rows - row)).min(h4);
            let mut n = 0;
            let mut y = 0;
            while y < end_y {
                let mut x = 0;
                while x < end_x {
                    let eob = self.eob[n] as usize;
                    if eob > 0 {
                        self.add_residual(0, b.tx, 0, n, eob, col * 8 + x * 4, row * 8 + y * 4);
                    }
                    x += step1d;
                    n += step;
                }
                y += step1d;
            }
            let end_x = end_x >> self.ss_h;
            let end_y = end_y >> self.ss_v;
            let uvstep1d = 1usize << b.uvtx;
            let step = 1usize << (b.uvtx * 2);
            for p in 0..2 {
                let mut n = 0;
                let mut y = 0;
                while y < end_y {
                    let mut x = 0;
                    while x < end_x {
                        let eob = self.uveob[p][n] as usize;
                        if eob > 0 {
                            let px = ((col * 8) >> self.ss_h) + x * 4;
                            let py = ((row * 8) >> self.ss_v) + y * 4;
                            self.add_residual(1 + p, b.uvtx, 0, n, eob, px, py);
                        }
                        x += uvstep1d;
                        n += step;
                    }
                    y += uvstep1d;
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn vp9_avg_row_u8(dst: &mut [u8], src: &[u8], has_avx2: bool) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 32 && has_avx2 {
            // SAFETY: AVX2 verified above; `i + 32 <= n`.
            unsafe {
                use std::arch::x86_64::*;
                while i + 32 <= n {
                    let a = _mm256_loadu_si256(dst.as_ptr().add(i).cast());
                    let b = _mm256_loadu_si256(src.as_ptr().add(i).cast());
                    _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), _mm256_avg_epu8(a, b));
                    i += 32;
                }
            }
        }
        if i + 16 <= n {
            // SAFETY: SSE2 is baseline on x86_64; `i + 16 <= n`.
            unsafe {
                use std::arch::x86_64::*;
                while i + 16 <= n {
                    let a = _mm_loadu_si128(dst.as_ptr().add(i).cast());
                    let b = _mm_loadu_si128(src.as_ptr().add(i).cast());
                    _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), _mm_avg_epu8(a, b));
                    i += 16;
                }
            }
        }
        if i + 8 <= n {
            // SAFETY: SSE2 is baseline on x86_64; `i + 8 <= n`.
            unsafe {
                use std::arch::x86_64::*;
                let a = _mm_loadl_epi64(dst.as_ptr().add(i).cast());
                let b = _mm_loadl_epi64(src.as_ptr().add(i).cast());
                _mm_storel_epi64(dst.as_mut_ptr().add(i).cast(), _mm_avg_epu8(a, b));
                i += 8;
            }
        }
        if i + 4 <= n {
            // SAFETY: SSE2 is baseline on x86_64; `i + 4 <= n`.
            unsafe {
                use std::arch::x86_64::*;
                let a = _mm_cvtsi32_si128((dst.as_ptr().add(i) as *const i32).read_unaligned());
                let b = _mm_cvtsi32_si128((src.as_ptr().add(i) as *const i32).read_unaligned());
                (dst.as_mut_ptr().add(i) as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm_avg_epu8(a, b)));
                i += 4;
            }
        }
    }
    let _ = has_avx2;
    while i < n {
        dst[i] = ((dst[i] as i32 + src[i] as i32 + 1) >> 1) as u8;
        i += 1;
    }
}

/// Exact overflow-free 32-wide AVX2 `vpmaddubsw` horizontal 8-tap / bilinear filter for 8-bit VP9.
///
/// Subtracts 128 from the dominant center tap (`f[3]` or `f[4]`) so all pairwise `u8 * i8`
/// products and their 8-tap sum stay strictly inside `[-26,010, +26,074] ⊂ i16`, then adds
/// `s[center]` after `>> 7` before saturating pack to `u8` with zero cross-lane permutes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn vp9_horiz_u8_avx2(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    bw: usize,
    bh: usize,
    f: &[i32; 8],
    avg: bool,
    bilinear: bool,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn pair_i8(a: i32, b: i32) -> i16 {
        ((a as i8 as u8 as u16) | ((b as i8 as u8 as u16) << 8)) as i16
    }

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let center3 = f[3] >= f[4];
    let mut tb = *f;
    if center3 {
        tb[3] -= 128;
    } else {
        tb[4] -= 128;
    }

    let k01 = _mm256_set1_epi16(pair_i8(tb[0], tb[1]));
    let k23 = _mm256_set1_epi16(pair_i8(tb[2], tb[3]));
    let k45 = _mm256_set1_epi16(pair_i8(tb[4], tb[5]));
    let k67 = _mm256_set1_epi16(pair_i8(tb[6], tb[7]));
    let k34_bi = _mm256_set1_epi16(pair_i8(f[3], f[4]));
    let bias = _mm256_set1_epi16(64);
    let mask_ff = _mm256_set1_epi16(0x00ff);

    let k01_128 = _mm256_castsi256_si128(k01);
    let k23_128 = _mm256_castsi256_si128(k23);
    let k45_128 = _mm256_castsi256_si128(k45);
    let k67_128 = _mm256_castsi256_si128(k67);
    let k34_bi_128 = _mm256_castsi256_si128(k34_bi);
    let bias_128 = _mm256_castsi256_si128(bias);
    let mask_ff_128 = _mm256_castsi256_si128(mask_ff);

    if bw == 4 {
        for j in 0..bh {
            let sr = sp.add(j * src_stride);
            let dr = dp.add(j * dst_stride);
            let (ev, od) = if bilinear {
                let v3 = _mm_loadl_epi64(sr.add(3).cast());
                let v4 = _mm_srli_si128::<1>(v3);
                (
                    _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(v3, k34_bi_128), bias_128)),
                    _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(v4, k34_bi_128), bias_128)),
                )
            } else {
                let lo = _mm_loadl_epi64(sr.cast());
                let hi = _mm_cvtsi32_si128((sr.add(7) as *const i32).read_unaligned());
                let r16 = _mm_unpacklo_epi64(lo, _mm_srli_si128::<1>(hi));
                let v2 = _mm_srli_si128::<2>(r16);
                let v3 = _mm_srli_si128::<3>(r16);
                let v4 = _mm_srli_si128::<4>(r16);
                let v5 = _mm_srli_si128::<5>(r16);
                let e01 = _mm_maddubs_epi16(r16, k01_128);
                let e23 = _mm_maddubs_epi16(v2, k23_128);
                let e45 = _mm_maddubs_epi16(v4, k45_128);
                let e67 = _mm_maddubs_epi16(_mm_srli_si128::<6>(r16), k67_128);
                let es = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(e01, e23), _mm_add_epi16(e45, e67)), bias_128));

                let o01 = _mm_maddubs_epi16(_mm_srli_si128::<1>(r16), k01_128);
                let o23 = _mm_maddubs_epi16(v3, k23_128);
                let o45 = _mm_maddubs_epi16(v5, k45_128);
                let o67 = _mm_maddubs_epi16(_mm_srli_si128::<7>(r16), k67_128);
                let os = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(o01, o23), _mm_add_epi16(o45, o67)), bias_128));

                if center3 {
                    (_mm_add_epi16(es, _mm_srli_epi16::<8>(v2)), _mm_add_epi16(os, _mm_srli_epi16::<8>(v3)))
                } else {
                    (_mm_add_epi16(es, _mm_and_si128(v4, mask_ff_128)), _mm_add_epi16(os, _mm_and_si128(v5, mask_ff_128)))
                }
            };
            let inter = _mm_unpacklo_epi16(ev, od);
            let mut out = _mm_packus_epi16(inter, inter);
            if avg {
                let prev = _mm_cvtsi32_si128((dr as *const i32).read_unaligned());
                out = _mm_avg_epu8(prev, out);
            }
            (dr as *mut i32).write_unaligned(_mm_cvtsi128_si32(out));
        }
        return;
    }

    for j in 0..bh {
        let sr = sp.add(j * src_stride);
        let dr = dp.add(j * dst_stride);
        let mut i = 0usize;

        while i + 32 <= bw {
            let (ev, od) = if bilinear {
                let s3 = _mm256_loadu_si256(sr.add(i + 3).cast());
                let s4 = _mm256_loadu_si256(sr.add(i + 4).cast());
                (
                    _mm256_srai_epi16::<7>(_mm256_add_epi16(_mm256_maddubs_epi16(s3, k34_bi), bias)),
                    _mm256_srai_epi16::<7>(_mm256_add_epi16(_mm256_maddubs_epi16(s4, k34_bi), bias)),
                )
            } else {
                let v0 = _mm256_loadu_si256(sr.add(i).cast());
                let v2 = _mm256_loadu_si256(sr.add(i + 2).cast());
                let v4 = _mm256_loadu_si256(sr.add(i + 4).cast());
                let v6 = _mm256_loadu_si256(sr.add(i + 6).cast());
                let e01 = _mm256_maddubs_epi16(v0, k01);
                let e23 = _mm256_maddubs_epi16(v2, k23);
                let e45 = _mm256_maddubs_epi16(v4, k45);
                let e67 = _mm256_maddubs_epi16(v6, k67);
                let es = _mm256_srai_epi16::<7>(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(e01, e23), _mm256_add_epi16(e45, e67)), bias));

                let v1 = _mm256_loadu_si256(sr.add(i + 1).cast());
                let v3 = _mm256_loadu_si256(sr.add(i + 3).cast());
                let v5 = _mm256_loadu_si256(sr.add(i + 5).cast());
                let v7 = _mm256_loadu_si256(sr.add(i + 7).cast());
                let o01 = _mm256_maddubs_epi16(v1, k01);
                let o23 = _mm256_maddubs_epi16(v3, k23);
                let o45 = _mm256_maddubs_epi16(v5, k45);
                let o67 = _mm256_maddubs_epi16(v7, k67);
                let os = _mm256_srai_epi16::<7>(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(o01, o23), _mm256_add_epi16(o45, o67)), bias));

                if center3 {
                    (_mm256_add_epi16(es, _mm256_srli_epi16::<8>(v2)), _mm256_add_epi16(os, _mm256_srli_epi16::<8>(v3)))
                } else {
                    (_mm256_add_epi16(es, _mm256_and_si256(v4, mask_ff)), _mm256_add_epi16(os, _mm256_and_si256(v5, mask_ff)))
                }
            };
            let lo = _mm256_unpacklo_epi16(ev, od);
            let hi = _mm256_unpackhi_epi16(ev, od);
            let mut out = _mm256_packus_epi16(lo, hi);
            if avg {
                out = _mm256_avg_epu8(_mm256_loadu_si256(dr.add(i).cast()), out);
            }
            _mm256_storeu_si256(dr.add(i).cast(), out);
            i += 32;
        }

        while i + 16 <= bw {
            let (ev, od) = if bilinear {
                let s3 = _mm_loadu_si128(sr.add(i + 3).cast());
                let s4 = _mm_loadu_si128(sr.add(i + 4).cast());
                (
                    _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(s3, k34_bi_128), bias_128)),
                    _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(s4, k34_bi_128), bias_128)),
                )
            } else {
                let v0 = _mm_loadu_si128(sr.add(i).cast());
                let v2 = _mm_loadu_si128(sr.add(i + 2).cast());
                let v4 = _mm_loadu_si128(sr.add(i + 4).cast());
                let v6 = _mm_loadu_si128(sr.add(i + 6).cast());
                let e01 = _mm_maddubs_epi16(v0, k01_128);
                let e23 = _mm_maddubs_epi16(v2, k23_128);
                let e45 = _mm_maddubs_epi16(v4, k45_128);
                let e67 = _mm_maddubs_epi16(v6, k67_128);
                let es = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(e01, e23), _mm_add_epi16(e45, e67)), bias_128));

                let v1 = _mm_loadu_si128(sr.add(i + 1).cast());
                let v3 = _mm_loadu_si128(sr.add(i + 3).cast());
                let v5 = _mm_loadu_si128(sr.add(i + 5).cast());
                let v7 = _mm_loadu_si128(sr.add(i + 7).cast());
                let o01 = _mm_maddubs_epi16(v1, k01_128);
                let o23 = _mm_maddubs_epi16(v3, k23_128);
                let o45 = _mm_maddubs_epi16(v5, k45_128);
                let o67 = _mm_maddubs_epi16(v7, k67_128);
                let os = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(o01, o23), _mm_add_epi16(o45, o67)), bias_128));

                if center3 {
                    (_mm_add_epi16(es, _mm_srli_epi16::<8>(v2)), _mm_add_epi16(os, _mm_srli_epi16::<8>(v3)))
                } else {
                    (_mm_add_epi16(es, _mm_and_si128(v4, mask_ff_128)), _mm_add_epi16(os, _mm_and_si128(v5, mask_ff_128)))
                }
            };
            let lo = _mm_unpacklo_epi16(ev, od);
            let hi = _mm_unpackhi_epi16(ev, od);
            let mut out = _mm_packus_epi16(lo, hi);
            if avg {
                out = _mm_avg_epu8(_mm_loadu_si128(dr.add(i).cast()), out);
            }
            _mm_storeu_si128(dr.add(i).cast(), out);
            i += 16;
        }

        while i + 8 <= bw {
            let (ev, od) = if bilinear {
                let s3 = _mm_loadl_epi64(sr.add(i + 3).cast());
                let s4 = _mm_loadl_epi64(sr.add(i + 4).cast());
                // `loadl` of 8 bytes covers `[i+3..i+11]` and `[i+4..i+12]`, strictly <= `i+15 = bw+7`.
                (
                    _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(s3, k34_bi_128), bias_128)),
                    _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(s4, k34_bi_128), bias_128)),
                )
            } else {
                let lo = _mm_loadl_epi64(sr.add(i).cast());
                let hi = _mm_loadl_epi64(sr.add(i + 7).cast());
                let r16 = _mm_unpacklo_epi64(lo, _mm_srli_si128::<1>(hi));
                let v2 = _mm_srli_si128::<2>(r16);
                let v3 = _mm_srli_si128::<3>(r16);
                let v4 = _mm_srli_si128::<4>(r16);
                let v5 = _mm_srli_si128::<5>(r16);
                let e01 = _mm_maddubs_epi16(r16, k01_128);
                let e23 = _mm_maddubs_epi16(v2, k23_128);
                let e45 = _mm_maddubs_epi16(v4, k45_128);
                let e67 = _mm_maddubs_epi16(_mm_srli_si128::<6>(r16), k67_128);
                let es = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(e01, e23), _mm_add_epi16(e45, e67)), bias_128));

                let o01 = _mm_maddubs_epi16(_mm_srli_si128::<1>(r16), k01_128);
                let o23 = _mm_maddubs_epi16(v3, k23_128);
                let o45 = _mm_maddubs_epi16(v5, k45_128);
                let o67 = _mm_maddubs_epi16(_mm_srli_si128::<7>(r16), k67_128);
                let os = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(o01, o23), _mm_add_epi16(o45, o67)), bias_128));

                if center3 {
                    (_mm_add_epi16(es, _mm_srli_epi16::<8>(v2)), _mm_add_epi16(os, _mm_srli_epi16::<8>(v3)))
                } else {
                    (_mm_add_epi16(es, _mm_and_si128(v4, mask_ff_128)), _mm_add_epi16(os, _mm_and_si128(v5, mask_ff_128)))
                }
            };
            let inter = _mm_unpacklo_epi16(ev, od);
            let mut out = _mm_packus_epi16(inter, inter);
            if avg {
                out = _mm_avg_epu8(_mm_loadl_epi64(dr.add(i).cast()), out);
            }
            _mm_storel_epi64(dr.add(i).cast(), out);
            i += 8;
        }

        while i < bw {
            let mut s = 64i32;
            for k in 0..8 {
                s += f[k] * *sr.add(i + k) as i32;
            }
            let v = (s >> 7).clamp(0, 255);
            *dr.add(i) = if avg { ((*dr.add(i) as i32 + v + 1) >> 1) as u8 } else { v as u8 };
            i += 1;
        }
    }
}

/// Exact overflow-free 32-wide AVX2 `vpmaddubsw` vertical 8-tap / bilinear filter for 8-bit VP9.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn vp9_vert_u8_avx2(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    bw: usize,
    bh: usize,
    f: &[i32; 8],
    avg: bool,
    bilinear: bool,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn pair_i8(a: i32, b: i32) -> i16 {
        ((a as i8 as u8 as u16) | ((b as i8 as u8 as u16) << 8)) as i16
    }

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let center3 = f[3] >= f[4];
    let mut tb = *f;
    if center3 {
        tb[3] -= 128;
    } else {
        tb[4] -= 128;
    }

    let k01 = _mm256_set1_epi16(pair_i8(tb[0], tb[1]));
    let k23 = _mm256_set1_epi16(pair_i8(tb[2], tb[3]));
    let k45 = _mm256_set1_epi16(pair_i8(tb[4], tb[5]));
    let k67 = _mm256_set1_epi16(pair_i8(tb[6], tb[7]));
    let k34_bi = _mm256_set1_epi16(pair_i8(f[3], f[4]));
    let bias = _mm256_set1_epi16(64);
    let zero = _mm256_setzero_si256();

    let k01_128 = _mm256_castsi256_si128(k01);
    let k23_128 = _mm256_castsi256_si128(k23);
    let k45_128 = _mm256_castsi256_si128(k45);
    let k67_128 = _mm256_castsi256_si128(k67);
    let k34_bi_128 = _mm256_castsi256_si128(k34_bi);
    let bias_128 = _mm256_castsi256_si128(bias);
    let zero_128 = _mm_setzero_si128();

    if bw == 4 {
        if bilinear {
            let mut r3 = _mm_cvtsi32_si128((sp.add(3 * src_stride) as *const i32).read_unaligned());
            for j in 0..bh {
                let r4 = _mm_cvtsi32_si128((sp.add((j + 4) * src_stride) as *const i32).read_unaligned());
                let res = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(r3, r4), k34_bi_128), bias_128));
                let mut out = _mm_packus_epi16(res, res);
                let dr = dp.add(j * dst_stride);
                if avg {
                    let prev = _mm_cvtsi32_si128((dr as *const i32).read_unaligned());
                    out = _mm_avg_epu8(prev, out);
                }
                (dr as *mut i32).write_unaligned(_mm_cvtsi128_si32(out));
                r3 = r4;
            }
            return;
        }
        let mut r0 = _mm_cvtsi32_si128((sp as *const i32).read_unaligned());
        let mut r1 = _mm_cvtsi32_si128((sp.add(src_stride) as *const i32).read_unaligned());
        let mut r2 = _mm_cvtsi32_si128((sp.add(2 * src_stride) as *const i32).read_unaligned());
        let mut r3 = _mm_cvtsi32_si128((sp.add(3 * src_stride) as *const i32).read_unaligned());
        let mut r4 = _mm_cvtsi32_si128((sp.add(4 * src_stride) as *const i32).read_unaligned());
        let mut r5 = _mm_cvtsi32_si128((sp.add(5 * src_stride) as *const i32).read_unaligned());
        let mut r6 = _mm_cvtsi32_si128((sp.add(6 * src_stride) as *const i32).read_unaligned());
        for j in 0..bh {
            let r7 = _mm_cvtsi32_si128((sp.add((j + 7) * src_stride) as *const i32).read_unaligned());
            let a01 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), k01_128);
            let a23 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), k23_128);
            let a45 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), k45_128);
            let a67 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), k67_128);
            let sum = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(a01, a23), _mm_add_epi16(a45, a67)), bias_128));
            let rc = if center3 { r3 } else { r4 };
            let res = _mm_add_epi16(sum, _mm_unpacklo_epi8(rc, zero_128));
            let mut out = _mm_packus_epi16(res, res);
            let dr = dp.add(j * dst_stride);
            if avg {
                let prev = _mm_cvtsi32_si128((dr as *const i32).read_unaligned());
                out = _mm_avg_epu8(prev, out);
            }
            (dr as *mut i32).write_unaligned(_mm_cvtsi128_si32(out));
            r0 = r1;
            r1 = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = r6;
            r6 = r7;
        }
        return;
    }

    let mut i = 0usize;
    while i + 32 <= bw {
        let sc = sp.add(i);
        let dc = dp.add(i);
        if bilinear {
            let mut r3 = _mm256_loadu_si256(sc.add(3 * src_stride).cast());
            for j in 0..bh {
                let r4 = _mm256_loadu_si256(sc.add((j + 4) * src_stride).cast());
                let lo = _mm256_srai_epi16::<7>(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(r3, r4), k34_bi), bias));
                let hi = _mm256_srai_epi16::<7>(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(r3, r4), k34_bi), bias));
                let mut out = _mm256_packus_epi16(lo, hi);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm256_avg_epu8(_mm256_loadu_si256(dr.cast()), out);
                }
                _mm256_storeu_si256(dr.cast(), out);
                r3 = r4;
            }
        } else {
            let mut r0 = _mm256_loadu_si256(sc.cast());
            let mut r1 = _mm256_loadu_si256(sc.add(src_stride).cast());
            let mut r2 = _mm256_loadu_si256(sc.add(2 * src_stride).cast());
            let mut r3 = _mm256_loadu_si256(sc.add(3 * src_stride).cast());
            let mut r4 = _mm256_loadu_si256(sc.add(4 * src_stride).cast());
            let mut r5 = _mm256_loadu_si256(sc.add(5 * src_stride).cast());
            let mut r6 = _mm256_loadu_si256(sc.add(6 * src_stride).cast());
            for j in 0..bh {
                let r7 = _mm256_loadu_si256(sc.add((j + 7) * src_stride).cast());
                let l01 = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r0, r1), k01);
                let h01 = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r0, r1), k01);
                let l23 = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r2, r3), k23);
                let h23 = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r2, r3), k23);
                let l45 = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r4, r5), k45);
                let h45 = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r4, r5), k45);
                let l67 = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r6, r7), k67);
                let h67 = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r6, r7), k67);
                let slo = _mm256_srai_epi16::<7>(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(l01, l23), _mm256_add_epi16(l45, l67)), bias));
                let shi = _mm256_srai_epi16::<7>(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(h01, h23), _mm256_add_epi16(h45, h67)), bias));
                let rc = if center3 { r3 } else { r4 };
                let rlo = _mm256_add_epi16(slo, _mm256_unpacklo_epi8(rc, zero));
                let rhi = _mm256_add_epi16(shi, _mm256_unpackhi_epi8(rc, zero));
                let mut out = _mm256_packus_epi16(rlo, rhi);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm256_avg_epu8(_mm256_loadu_si256(dr.cast()), out);
                }
                _mm256_storeu_si256(dr.cast(), out);
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
                r5 = r6;
                r6 = r7;
            }
        }
        i += 32;
    }

    while i + 16 <= bw {
        let sc = sp.add(i);
        let dc = dp.add(i);
        if bilinear {
            let mut r3 = _mm_loadu_si128(sc.add(3 * src_stride).cast());
            for j in 0..bh {
                let r4 = _mm_loadu_si128(sc.add((j + 4) * src_stride).cast());
                let lo = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(r3, r4), k34_bi_128), bias_128));
                let hi = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi8(r3, r4), k34_bi_128), bias_128));
                let mut out = _mm_packus_epi16(lo, hi);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm_avg_epu8(_mm_loadu_si128(dr.cast()), out);
                }
                _mm_storeu_si128(dr.cast(), out);
                r3 = r4;
            }
        } else {
            let mut r0 = _mm_loadu_si128(sc.cast());
            let mut r1 = _mm_loadu_si128(sc.add(src_stride).cast());
            let mut r2 = _mm_loadu_si128(sc.add(2 * src_stride).cast());
            let mut r3 = _mm_loadu_si128(sc.add(3 * src_stride).cast());
            let mut r4 = _mm_loadu_si128(sc.add(4 * src_stride).cast());
            let mut r5 = _mm_loadu_si128(sc.add(5 * src_stride).cast());
            let mut r6 = _mm_loadu_si128(sc.add(6 * src_stride).cast());
            for j in 0..bh {
                let r7 = _mm_loadu_si128(sc.add((j + 7) * src_stride).cast());
                let l01 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), k01_128);
                let h01 = _mm_maddubs_epi16(_mm_unpackhi_epi8(r0, r1), k01_128);
                let l23 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), k23_128);
                let h23 = _mm_maddubs_epi16(_mm_unpackhi_epi8(r2, r3), k23_128);
                let l45 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), k45_128);
                let h45 = _mm_maddubs_epi16(_mm_unpackhi_epi8(r4, r5), k45_128);
                let l67 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), k67_128);
                let h67 = _mm_maddubs_epi16(_mm_unpackhi_epi8(r6, r7), k67_128);
                let slo = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(l01, l23), _mm_add_epi16(l45, l67)), bias_128));
                let shi = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(h01, h23), _mm_add_epi16(h45, h67)), bias_128));
                let rc = if center3 { r3 } else { r4 };
                let rlo = _mm_add_epi16(slo, _mm_unpacklo_epi8(rc, zero_128));
                let rhi = _mm_add_epi16(shi, _mm_unpackhi_epi8(rc, zero_128));
                let mut out = _mm_packus_epi16(rlo, rhi);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm_avg_epu8(_mm_loadu_si128(dr.cast()), out);
                }
                _mm_storeu_si128(dr.cast(), out);
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
                r5 = r6;
                r6 = r7;
            }
        }
        i += 16;
    }

    while i + 8 <= bw {
        let sc = sp.add(i);
        let dc = dp.add(i);
        if bilinear {
            let mut r3 = _mm_loadl_epi64(sc.add(3 * src_stride).cast());
            for j in 0..bh {
                let r4 = _mm_loadl_epi64(sc.add((j + 4) * src_stride).cast());
                let res = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(r3, r4), k34_bi_128), bias_128));
                let mut out = _mm_packus_epi16(res, res);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm_avg_epu8(_mm_loadl_epi64(dr.cast()), out);
                }
                _mm_storel_epi64(dr.cast(), out);
                r3 = r4;
            }
        } else {
            let mut r0 = _mm_loadl_epi64(sc.cast());
            let mut r1 = _mm_loadl_epi64(sc.add(src_stride).cast());
            let mut r2 = _mm_loadl_epi64(sc.add(2 * src_stride).cast());
            let mut r3 = _mm_loadl_epi64(sc.add(3 * src_stride).cast());
            let mut r4 = _mm_loadl_epi64(sc.add(4 * src_stride).cast());
            let mut r5 = _mm_loadl_epi64(sc.add(5 * src_stride).cast());
            let mut r6 = _mm_loadl_epi64(sc.add(6 * src_stride).cast());
            for j in 0..bh {
                let r7 = _mm_loadl_epi64(sc.add((j + 7) * src_stride).cast());
                let a01 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), k01_128);
                let a23 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), k23_128);
                let a45 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), k45_128);
                let a67 = _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), k67_128);
                let sum = _mm_srai_epi16::<7>(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(a01, a23), _mm_add_epi16(a45, a67)), bias_128));
                let rc = if center3 { r3 } else { r4 };
                let res = _mm_add_epi16(sum, _mm_unpacklo_epi8(rc, zero_128));
                let mut out = _mm_packus_epi16(res, res);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm_avg_epu8(_mm_loadl_epi64(dr.cast()), out);
                }
                _mm_storel_epi64(dr.cast(), out);
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
                r5 = r6;
                r6 = r7;
            }
        }
        i += 8;
    }

    while i < bw {
        for j in 0..bh {
            let mut s = 64i32;
            for k in 0..8 {
                s += f[k] * *sp.add((j + k) * src_stride + i) as i32;
            }
            let v = (s >> 7).clamp(0, 255);
            let dr = dp.add(j * dst_stride + i);
            *dr = if avg { ((*dr as i32 + v + 1) >> 1) as u8 } else { v as u8 };
        }
        i += 1;
    }
}

#[inline]
fn vp9_avg_row(dst: &mut [u16], src: &[u16], has_avx2: bool) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && has_avx2 {
            // SAFETY: AVX2 verified above; `i + 16 <= n <= dst.len(), src.len()`.
            unsafe {
                use std::arch::x86_64::*;
                while i + 16 <= n {
                    let a = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
                    let b = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
                    _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, _mm256_avg_epu16(a, b));
                    i += 16;
                }
            }
        }
        if i + 8 <= n {
            // SAFETY: SSE2 is baseline on x86_64; `i + 8 <= n`.
            unsafe {
                use std::arch::x86_64::*;
                while i + 8 <= n {
                    let a = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
                    let b = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                    _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, _mm_avg_epu16(a, b));
                    i += 8;
                }
            }
        }
    }
    let _ = has_avx2;
    while i < n {
        dst[i] = ((dst[i] as i32 + src[i] as i32 + 1) >> 1) as u16;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn vp9_horiz_block_avx2(
    src: &[u16],
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    bw: usize,
    bh: usize,
    f: &[i32; 8],
    maxv: i32,
    avg: bool,
    bilinear: bool,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn pack_pair(a: i32, b: i32) -> i32 {
        ((a as i16 as u16 as u32) | ((b as i16 as u16 as u32) << 16)) as i32
    }

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();

    if bw == 4 {
        let k01 = _mm_set1_epi32(pack_pair(f[0], f[1]));
        let k23 = _mm_set1_epi32(pack_pair(f[2], f[3]));
        let k45 = _mm_set1_epi32(pack_pair(f[4], f[5]));
        let k67 = _mm_set1_epi32(pack_pair(f[6], f[7]));
        let k34 = _mm_set1_epi32(pack_pair(f[3], f[4]));
        let bias = _mm_set1_epi32(64);
        let zero = _mm_setzero_si128();
        let vmax = _mm_set1_epi32(maxv);
        for j in 0..bh {
            let sr = sp.add(j * src_stride);
            let dr = dp.add(j * dst_stride);
            let acc = if bilinear {
                let s3 = _mm_loadl_epi64(sr.add(3).cast());
                let s4 = _mm_loadl_epi64(sr.add(4).cast());
                _mm_add_epi32(bias, _mm_madd_epi16(_mm_unpacklo_epi16(s3, s4), k34))
            } else {
                // 2 in-bounds 16-byte loads cover src[0..11] (= bw + 7 = 11 samples).
                let v0 = _mm_loadu_si128(sr.cast());
                let v3 = _mm_loadu_si128(sr.add(3).cast());
                let s0 = v0;
                let s1 = _mm_srli_si128(v0, 2);
                let s2 = _mm_srli_si128(v0, 4);
                let s3 = v3;
                let s4 = _mm_srli_si128(v3, 2);
                let s5 = _mm_srli_si128(v3, 4);
                let s6 = _mm_srli_si128(v3, 6);
                let s7 = _mm_srli_si128(v3, 8);
                let mut a = _mm_add_epi32(bias, _mm_madd_epi16(_mm_unpacklo_epi16(s0, s1), k01));
                a = _mm_add_epi32(a, _mm_madd_epi16(_mm_unpacklo_epi16(s2, s3), k23));
                a = _mm_add_epi32(a, _mm_madd_epi16(_mm_unpacklo_epi16(s4, s5), k45));
                _mm_add_epi32(a, _mm_madd_epi16(_mm_unpacklo_epi16(s6, s7), k67))
            };
            let clamped = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32(acc, 7), zero), vmax);
            let mut out = _mm_packus_epi32(clamped, clamped);
            if avg {
                out = _mm_avg_epu16(_mm_loadl_epi64(dr.cast()), out);
            }
            _mm_storel_epi64(dr.cast(), out);
        }
        return;
    }

    let k01 = _mm256_set1_epi32(pack_pair(f[0], f[1]));
    let k23 = _mm256_set1_epi32(pack_pair(f[2], f[3]));
    let k45 = _mm256_set1_epi32(pack_pair(f[4], f[5]));
    let k67 = _mm256_set1_epi32(pack_pair(f[6], f[7]));
    let k34 = _mm256_set1_epi32(pack_pair(f[3], f[4]));
    let bias = _mm256_set1_epi32(64);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(maxv);

    let k01_128 = _mm256_castsi256_si128(k01);
    let k23_128 = _mm256_castsi256_si128(k23);
    let k45_128 = _mm256_castsi256_si128(k45);
    let k67_128 = _mm256_castsi256_si128(k67);
    let k34_128 = _mm256_castsi256_si128(k34);
    let bias_128 = _mm256_castsi256_si128(bias);
    let zero_128 = _mm_setzero_si128();
    let vmax_128 = _mm256_castsi256_si128(vmax);

    for j in 0..bh {
        let sr = sp.add(j * src_stride);
        let dr = dp.add(j * dst_stride);
        let mut i = 0usize;
        // 16-wide direct even/odd vpmaddwd: zero alignr, zero unpack, zero vpermq.
        while i + 16 <= bw {
            let (ev, od) = if bilinear {
                let s3 = _mm256_loadu_si256(sr.add(i + 3).cast());
                let s4 = _mm256_loadu_si256(sr.add(i + 4).cast());
                (
                    _mm256_add_epi32(bias, _mm256_madd_epi16(s3, k34)),
                    _mm256_add_epi32(bias, _mm256_madd_epi16(s4, k34)),
                )
            } else {
                let mut e = _mm256_add_epi32(bias, _mm256_madd_epi16(_mm256_loadu_si256(sr.add(i).cast()), k01));
                e = _mm256_add_epi32(e, _mm256_madd_epi16(_mm256_loadu_si256(sr.add(i + 2).cast()), k23));
                e = _mm256_add_epi32(e, _mm256_madd_epi16(_mm256_loadu_si256(sr.add(i + 4).cast()), k45));
                e = _mm256_add_epi32(e, _mm256_madd_epi16(_mm256_loadu_si256(sr.add(i + 6).cast()), k67));

                let mut o = _mm256_add_epi32(bias, _mm256_madd_epi16(_mm256_loadu_si256(sr.add(i + 1).cast()), k01));
                o = _mm256_add_epi32(o, _mm256_madd_epi16(_mm256_loadu_si256(sr.add(i + 3).cast()), k23));
                o = _mm256_add_epi32(o, _mm256_madd_epi16(_mm256_loadu_si256(sr.add(i + 5).cast()), k45));
                o = _mm256_add_epi32(o, _mm256_madd_epi16(_mm256_loadu_si256(sr.add(i + 7).cast()), k67));
                (e, o)
            };
            let ev_c = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<7>(ev), zero), vmax);
            let od_c = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<7>(od), zero), vmax);
            let lo = _mm256_unpacklo_epi32(ev_c, od_c);
            let hi = _mm256_unpackhi_epi32(ev_c, od_c);
            let mut out = _mm256_packus_epi32(lo, hi);
            if avg {
                out = _mm256_avg_epu16(_mm256_loadu_si256(dr.add(i).cast()), out);
            }
            _mm256_storeu_si256(dr.add(i).cast(), out);
            i += 16;
        }
        // 8-wide direct even/odd vpmaddwd (no alignr, no vpermq).
        while i + 8 <= bw {
            let (ev, od) = if bilinear {
                let s3 = _mm_loadu_si128(sr.add(i + 3).cast());
                let s4 = _mm_loadu_si128(sr.add(i + 4).cast());
                (
                    _mm_add_epi32(bias_128, _mm_madd_epi16(s3, k34_128)),
                    _mm_add_epi32(bias_128, _mm_madd_epi16(s4, k34_128)),
                )
            } else {
                let mut e = _mm_add_epi32(bias_128, _mm_madd_epi16(_mm_loadu_si128(sr.add(i).cast()), k01_128));
                e = _mm_add_epi32(e, _mm_madd_epi16(_mm_loadu_si128(sr.add(i + 2).cast()), k23_128));
                e = _mm_add_epi32(e, _mm_madd_epi16(_mm_loadu_si128(sr.add(i + 4).cast()), k45_128));
                e = _mm_add_epi32(e, _mm_madd_epi16(_mm_loadu_si128(sr.add(i + 6).cast()), k67_128));

                let mut o = _mm_add_epi32(bias_128, _mm_madd_epi16(_mm_loadu_si128(sr.add(i + 1).cast()), k01_128));
                o = _mm_add_epi32(o, _mm_madd_epi16(_mm_loadu_si128(sr.add(i + 3).cast()), k23_128));
                o = _mm_add_epi32(o, _mm_madd_epi16(_mm_loadu_si128(sr.add(i + 5).cast()), k45_128));
                o = _mm_add_epi32(o, _mm_madd_epi16(_mm_loadu_si128(sr.add(i + 7).cast()), k67_128));
                (e, o)
            };
            let ev_c = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<7>(ev), zero_128), vmax_128);
            let od_c = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<7>(od), zero_128), vmax_128);
            let lo = _mm_unpacklo_epi32(ev_c, od_c);
            let hi = _mm_unpackhi_epi32(ev_c, od_c);
            let mut out = _mm_packus_epi32(lo, hi);
            if avg {
                out = _mm_avg_epu16(_mm_loadu_si128(dr.add(i).cast()), out);
            }
            _mm_storeu_si128(dr.add(i).cast(), out);
            i += 8;
        }
        while i < bw {
            let mut s = 64i32;
            for k in 0..8 {
                s += f[k] * *sr.add(i + k) as i32;
            }
            let v = (s >> 7).clamp(0, maxv);
            *dr.add(i) = if avg { ((*dr.add(i) as i32 + v + 1) >> 1) as u16 } else { v as u16 };
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn vp9_vert_block_avx2(
    src: &[u16],
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    bw: usize,
    bh: usize,
    f: &[i32; 8],
    maxv: i32,
    avg: bool,
    bilinear: bool,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn pack_pair(a: i32, b: i32) -> i32 {
        ((a as i16 as u16 as u32) | ((b as i16 as u16 as u32) << 16)) as i32
    }

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();

    if bw == 4 {
        let k01 = _mm_set1_epi32(pack_pair(f[0], f[1]));
        let k23 = _mm_set1_epi32(pack_pair(f[2], f[3]));
        let k45 = _mm_set1_epi32(pack_pair(f[4], f[5]));
        let k67 = _mm_set1_epi32(pack_pair(f[6], f[7]));
        let k34 = _mm_set1_epi32(pack_pair(f[3], f[4]));
        let bias = _mm_set1_epi32(64);
        let zero = _mm_setzero_si128();
        let vmax = _mm_set1_epi32(maxv);
        if bilinear {
            let mut r3 = _mm_loadl_epi64(sp.add(3 * src_stride).cast());
            for j in 0..bh {
                let r4 = _mm_loadl_epi64(sp.add((j + 4) * src_stride).cast());
                let acc = _mm_add_epi32(bias, _mm_madd_epi16(_mm_unpacklo_epi16(r3, r4), k34));
                let clamped = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32(acc, 7), zero), vmax);
                let mut out = _mm_packus_epi32(clamped, clamped);
                let dr = dp.add(j * dst_stride);
                if avg {
                    out = _mm_avg_epu16(_mm_loadl_epi64(dr.cast()), out);
                }
                _mm_storel_epi64(dr.cast(), out);
                r3 = r4;
            }
            return;
        }
        let mut r0 = _mm_loadl_epi64(sp.cast());
        let mut r1 = _mm_loadl_epi64(sp.add(src_stride).cast());
        let mut r2 = _mm_loadl_epi64(sp.add(2 * src_stride).cast());
        let mut r3 = _mm_loadl_epi64(sp.add(3 * src_stride).cast());
        let mut r4 = _mm_loadl_epi64(sp.add(4 * src_stride).cast());
        let mut r5 = _mm_loadl_epi64(sp.add(5 * src_stride).cast());
        let mut r6 = _mm_loadl_epi64(sp.add(6 * src_stride).cast());
        for j in 0..bh {
            let r7 = _mm_loadl_epi64(sp.add((j + 7) * src_stride).cast());
            let mut acc = _mm_add_epi32(bias, _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), k01));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), k23));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), k45));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), k67));
            let clamped = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32(acc, 7), zero), vmax);
            let mut out = _mm_packus_epi32(clamped, clamped);
            let dr = dp.add(j * dst_stride);
            if avg {
                out = _mm_avg_epu16(_mm_loadl_epi64(dr.cast()), out);
            }
            _mm_storel_epi64(dr.cast(), out);
            r0 = r1;
            r1 = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = r6;
            r6 = r7;
        }
        return;
    }

    let k01 = _mm256_set1_epi32(pack_pair(f[0], f[1]));
    let k23 = _mm256_set1_epi32(pack_pair(f[2], f[3]));
    let k45 = _mm256_set1_epi32(pack_pair(f[4], f[5]));
    let k67 = _mm256_set1_epi32(pack_pair(f[6], f[7]));
    let k34 = _mm256_set1_epi32(pack_pair(f[3], f[4]));
    let bias = _mm256_set1_epi32(64);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(maxv);

    // 16-column vertical stripes with 256-bit sliding window + zero-vpermq unpack/packus.
    let mut i = 0usize;
    while i + 16 <= bw {
        let sc = sp.add(i);
        let dc = dp.add(i);
        if bilinear {
            let mut r3 = _mm256_loadu_si256(sc.add(3 * src_stride).cast());
            for j in 0..bh {
                let r4 = _mm256_loadu_si256(sc.add((j + 4) * src_stride).cast());
                let acc_lo = _mm256_add_epi32(bias, _mm256_madd_epi16(_mm256_unpacklo_epi16(r3, r4), k34));
                let acc_hi = _mm256_add_epi32(bias, _mm256_madd_epi16(_mm256_unpackhi_epi16(r3, r4), k34));
                let c_lo = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<7>(acc_lo), zero), vmax);
                let c_hi = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<7>(acc_hi), zero), vmax);
                let mut out = _mm256_packus_epi32(c_lo, c_hi);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm256_avg_epu16(_mm256_loadu_si256(dr.cast()), out);
                }
                _mm256_storeu_si256(dr.cast(), out);
                r3 = r4;
            }
        } else {
            let mut r0 = _mm256_loadu_si256(sc.cast());
            let mut r1 = _mm256_loadu_si256(sc.add(src_stride).cast());
            let mut r2 = _mm256_loadu_si256(sc.add(2 * src_stride).cast());
            let mut r3 = _mm256_loadu_si256(sc.add(3 * src_stride).cast());
            let mut r4 = _mm256_loadu_si256(sc.add(4 * src_stride).cast());
            let mut r5 = _mm256_loadu_si256(sc.add(5 * src_stride).cast());
            let mut r6 = _mm256_loadu_si256(sc.add(6 * src_stride).cast());
            for j in 0..bh {
                let r7 = _mm256_loadu_si256(sc.add((j + 7) * src_stride).cast());
                let mut acc_lo = _mm256_add_epi32(bias, _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), k01));
                let mut acc_hi = _mm256_add_epi32(bias, _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), k01));
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), k23));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), k23));
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r4, r5), k45));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r4, r5), k45));
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r6, r7), k67));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r6, r7), k67));

                let c_lo = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<7>(acc_lo), zero), vmax);
                let c_hi = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<7>(acc_hi), zero), vmax);
                let mut out = _mm256_packus_epi32(c_lo, c_hi);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm256_avg_epu16(_mm256_loadu_si256(dr.cast()), out);
                }
                _mm256_storeu_si256(dr.cast(), out);
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
                r5 = r6;
                r6 = r7;
            }
        }
        i += 16;
    }

    // 8-column tail (zero set_m128i, zero vpermq).
    let k01_128 = _mm256_castsi256_si128(k01);
    let k23_128 = _mm256_castsi256_si128(k23);
    let k45_128 = _mm256_castsi256_si128(k45);
    let k67_128 = _mm256_castsi256_si128(k67);
    let k34_128 = _mm256_castsi256_si128(k34);
    let bias_128 = _mm256_castsi256_si128(bias);
    let zero_128 = _mm_setzero_si128();
    let vmax_128 = _mm256_castsi256_si128(vmax);
    while i + 8 <= bw {
        let sc = sp.add(i);
        let dc = dp.add(i);
        if bilinear {
            let mut r3 = _mm_loadu_si128(sc.add(3 * src_stride).cast());
            for j in 0..bh {
                let r4 = _mm_loadu_si128(sc.add((j + 4) * src_stride).cast());
                let acc_lo = _mm_add_epi32(bias_128, _mm_madd_epi16(_mm_unpacklo_epi16(r3, r4), k34_128));
                let acc_hi = _mm_add_epi32(bias_128, _mm_madd_epi16(_mm_unpackhi_epi16(r3, r4), k34_128));
                let c_lo = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<7>(acc_lo), zero_128), vmax_128);
                let c_hi = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<7>(acc_hi), zero_128), vmax_128);
                let mut out = _mm_packus_epi32(c_lo, c_hi);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm_avg_epu16(_mm_loadu_si128(dr.cast()), out);
                }
                _mm_storeu_si128(dr.cast(), out);
                r3 = r4;
            }
        } else {
            let mut r0 = _mm_loadu_si128(sc.cast());
            let mut r1 = _mm_loadu_si128(sc.add(src_stride).cast());
            let mut r2 = _mm_loadu_si128(sc.add(2 * src_stride).cast());
            let mut r3 = _mm_loadu_si128(sc.add(3 * src_stride).cast());
            let mut r4 = _mm_loadu_si128(sc.add(4 * src_stride).cast());
            let mut r5 = _mm_loadu_si128(sc.add(5 * src_stride).cast());
            let mut r6 = _mm_loadu_si128(sc.add(6 * src_stride).cast());
            for j in 0..bh {
                let r7 = _mm_loadu_si128(sc.add((j + 7) * src_stride).cast());
                let mut acc_lo = _mm_add_epi32(bias_128, _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), k01_128));
                let mut acc_hi = _mm_add_epi32(bias_128, _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), k01_128));
                acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), k23_128));
                acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), k23_128));
                acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), k45_128));
                acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(_mm_unpackhi_epi16(r4, r5), k45_128));
                acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), k67_128));
                acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(_mm_unpackhi_epi16(r6, r7), k67_128));

                let c_lo = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<7>(acc_lo), zero_128), vmax_128);
                let c_hi = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<7>(acc_hi), zero_128), vmax_128);
                let mut out = _mm_packus_epi32(c_lo, c_hi);
                let dr = dc.add(j * dst_stride);
                if avg {
                    out = _mm_avg_epu16(_mm_loadu_si128(dr.cast()), out);
                }
                _mm_storeu_si128(dr.cast(), out);
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = r4;
                r4 = r5;
                r5 = r6;
                r6 = r7;
            }
        }
        i += 8;
    }
    while i < bw {
        for j in 0..bh {
            let mut s = 64i32;
            for k in 0..8 {
                s += f[k] * *sp.add((j + k) * src_stride + i) as i32;
            }
            let v = (s >> 7).clamp(0, maxv);
            let dr = dp.add(j * dst_stride + i);
            *dr = if avg { ((*dr as i32 + v + 1) >> 1) as u16 } else { v as u16 };
        }
        i += 1;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod simd_tests {
    use super::*;

    #[test]
    fn vp9_subpel_avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for bpp in [8u8, 10, 12] {
            let maxv = (1i32 << bpp) - 1;
            let mut src = [0u16; 71 * 64];
            let mut state = 0x1234_5678u32 ^ (bpp as u32);
            for s in &mut src {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *s = ((state >> 16) as i32 & maxv) as u16;
            }
            for filt in 0..4 {
                for m in 1..16 {
                    let mut f = [0i32; 8];
                    if filt == 3 {
                        f[3] = 128 - 8 * m as i32;
                        f[4] = 8 * m as i32;
                    } else {
                        for k in 0..8 {
                            f[k] = SUBPEL_FILTERS[filt][m][k] as i32;
                        }
                    }
                    for &bw in &[4usize, 8, 16, 32, 64] {
                        let bh = 8usize;
                        for avg in [false, true] {
                            let mut h_avx = src[..bh * bw].to_vec();
                            let mut h_ref = h_avx.clone();
                            unsafe { vp9_horiz_block_avx2(&src, 64, &mut h_avx, bw, bw, bh, &f, maxv, avg, filt == 3) };
                            for j in 0..bh {
                                for i in 0..bw {
                                    let s: i32 = 64 + (0..8).map(|k| f[k] * src[j * 64 + i + k] as i32).sum::<i32>();
                                    let v = (s >> 7).clamp(0, maxv);
                                    let d = &mut h_ref[j * bw + i];
                                    *d = if avg { ((*d as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                                }
                            }
                            assert_eq!(h_avx, h_ref, "horiz mismatch bpp={bpp} filt={filt} m={m} bw={bw} avg={avg}");

                            let mut v_avx = src[..bh * bw].to_vec();
                            let mut v_ref = v_avx.clone();
                            unsafe { vp9_vert_block_avx2(&src, 64, &mut v_avx, bw, bw, bh, &f, maxv, avg, filt == 3) };
                            for j in 0..bh {
                                for i in 0..bw {
                                    let s: i32 = 64 + (0..8).map(|k| f[k] * src[(j + k) * 64 + i] as i32).sum::<i32>();
                                    let v = (s >> 7).clamp(0, maxv);
                                    let d = &mut v_ref[j * bw + i];
                                    *d = if avg { ((*d as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                                }
                            }
                            assert_eq!(v_avx, v_ref, "vert mismatch bpp={bpp} filt={filt} m={m} bw={bw} avg={avg}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vp9_subpel_u8_avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for extreme in [false, true] {
            let mut src = [0u8; 71 * 71];
            let mut state = 0x8765_4321u32 ^ u32::from(extreme);
            for (idx, s) in src.iter_mut().enumerate() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *s = if extreme {
                    if ((state >> 16) ^ idx as u32) & 1 == 0 { 0 } else { 255 }
                } else {
                    (state >> 24) as u8
                };
            }
            for filt in 0..4 {
                for m in 1..16 {
                    let mut f = [0i32; 8];
                    if filt == 3 {
                        f[3] = 128 - 8 * m as i32;
                        f[4] = 8 * m as i32;
                    } else {
                        for k in 0..8 {
                            f[k] = SUBPEL_FILTERS[filt][m][k] as i32;
                        }
                    }
                    for &bw in &[4usize, 8, 16, 32, 64] {
                        let bh = 8usize;
                        let tw = bw + 7;
                        let src_tight = &src[..bh * tw];
                        for avg in [false, true] {
                            let mut h_avx = src[..bh * bw].to_vec();
                            let mut h_ref = h_avx.clone();
                            unsafe { vp9_horiz_u8_avx2(src_tight, tw, &mut h_avx, bw, bw, bh, &f, avg, filt == 3) };
                            for j in 0..bh {
                                for i in 0..bw {
                                    let s: i32 = 64 + (0..8).map(|k| f[k] * src_tight[j * tw + i + k] as i32).sum::<i32>();
                                    let v = (s >> 7).clamp(0, 255);
                                    let d = &mut h_ref[j * bw + i];
                                    *d = if avg { ((*d as i32 + v + 1) >> 1) as u8 } else { v as u8 };
                                }
                            }
                            assert_eq!(h_avx, h_ref, "u8 horiz mismatch extreme={extreme} filt={filt} m={m} bw={bw} avg={avg}");

                            let mut v_avx = src[..bh * bw].to_vec();
                            let mut v_ref = v_avx.clone();
                            unsafe { vp9_vert_u8_avx2(&src, 64, &mut v_avx, bw, bw, bh, &f, avg, filt == 3) };
                            for j in 0..bh {
                                for i in 0..bw {
                                    let s: i32 = 64 + (0..8).map(|k| f[k] * src[(j + k) * 64 + i] as i32).sum::<i32>();
                                    let v = (s >> 7).clamp(0, 255);
                                    let d = &mut v_ref[j * bw + i];
                                    *d = if avg { ((*d as i32 + v + 1) >> 1) as u8 } else { v as u8 };
                                }
                            }
                            assert_eq!(v_avx, v_ref, "u8 vert mismatch extreme={extreme} filt={filt} m={m} bw={bw} avg={avg}");
                        }
                    }
                }
            }
        }
    }
}
