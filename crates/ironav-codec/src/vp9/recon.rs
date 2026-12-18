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

    fn add_residual(&mut self, pl: usize, tx: usize, txtp: usize, n: usize, eob: usize, px: usize, py: usize) {
        let stride = self.cur_stride[pl];
        let lossless = self.h.lossless;
        let bpp = self.bpp;
        let coefs = if pl == 0 { &mut self.block[16 * n..] } else { &mut self.uvblock[pl - 1][16 * n..] };
        let (dst_plane, row0) = if let Some(p) = &mut self.publ { p.plane_tail_mut(pl) } else { (&mut self.cur.planes[pl][..], 0) };
        let off = (py - row0) * stride + px;
        let dst = &mut dst_plane[off..];
        if lossless {
            itx::iwht_add(coefs, dst, stride, eob, bpp);
        } else {
            itx::inverse_add(tx, txtp, coefs, dst, stride, eob, bpp);
        }
    }

    pub fn intra_recon(&mut self) {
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
                let (plane, row0) = self.cur_plane_mut(0);
                intrapred::predict(mode, b.tx, &mut plane[(py - row0) * stride + px..], stride, &top, &left, bpp);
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
                    let (plane, row0) = self.cur_plane_mut(1 + p);
                    intrapred::predict(mode, b.uvtx, &mut plane[(py - row0) * stride + px..], stride, &top, &left, bpp);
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
        let src = r.plane_cached(pl, need_y, &mut self.ref_pix_done[ref_slot]);
        let ss = r.stride[pl];
        let stride = self.cur_stride[pl];
        let (dst, row0) = if let Some(p) = &mut self.publ { p.plane_tail_mut(pl) } else { (&mut self.cur.planes[pl][..], 0) };
        let y = y - row0;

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
                        vp9_avg_row(&mut dst[do_..do_ + bw], &src[so..so + bw]);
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

        // Thread-local scratch avoids zero-initializing 19 KiB on the stack for every subpel block.
        std::thread_local! {
            static SCRATCH: std::cell::RefCell<([u16; 71 * 71], [u16; 71 * 64])> =
                const { std::cell::RefCell::new(([0u16; 71 * 71], [0u16; 71 * 64])) };
        }
        SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (tmp, mid) = &mut *guard;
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
            let use_avx2 = bw >= 4 && std::is_x86_feature_detected!("avx2");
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
        });
    }

    pub(super) fn mc_l(&mut self, ref_slot: usize, avg: bool, x: usize, y: usize, mv: Mv, bw: usize, bh: usize) {
        let f = self.b.filter as usize;
        let (w, h) = {
            let r = self.refs[ref_slot].as_deref().unwrap();
            (r.w as i32, r.h as i32)
        };
        self.mc_block(0, ref_slot, x, y, mv.x as i32 * 2, mv.y as i32 * 2, bw, bh, w, h, f, avg);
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
        for pl in 1..3 {
            self.mc_block(pl, ref_slot, x, y, mx, my, bw, bh, w, h, f, avg);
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
fn vp9_avg_row(dst: &mut [u16], src: &[u16]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && std::is_x86_feature_detected!("avx2") {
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

    for j in 0..bh {
        let sr = sp.add(j * src_stride);
        let dr = dp.add(j * dst_stride);
        let mut i = 0usize;
        while i + 8 <= bw {
            let acc = if bilinear {
                let s3 = _mm_loadu_si128(sr.add(i + 3).cast());
                let s4 = _mm_loadu_si128(sr.add(i + 4).cast());
                let p34 = _mm256_set_m128i(_mm_unpackhi_epi16(s3, s4), _mm_unpacklo_epi16(s3, s4));
                _mm256_add_epi32(bias, _mm256_madd_epi16(p34, k34))
            } else {
                let v0 = _mm_loadu_si128(sr.add(i).cast());
                let v7 = _mm_loadu_si128(sr.add(i + 7).cast());
                let v8 = _mm_srli_si128(v7, 2);
                let s0 = v0;
                let s1 = _mm_alignr_epi8(v8, v0, 2);
                let s2 = _mm_alignr_epi8(v8, v0, 4);
                let s3 = _mm_alignr_epi8(v8, v0, 6);
                let s4 = _mm_alignr_epi8(v8, v0, 8);
                let s5 = _mm_alignr_epi8(v8, v0, 10);
                let s6 = _mm_alignr_epi8(v8, v0, 12);
                let s7 = v7;

                let p01 = _mm256_set_m128i(_mm_unpackhi_epi16(s0, s1), _mm_unpacklo_epi16(s0, s1));
                let p23 = _mm256_set_m128i(_mm_unpackhi_epi16(s2, s3), _mm_unpacklo_epi16(s2, s3));
                let p45 = _mm256_set_m128i(_mm_unpackhi_epi16(s4, s5), _mm_unpacklo_epi16(s4, s5));
                let p67 = _mm256_set_m128i(_mm_unpackhi_epi16(s6, s7), _mm_unpacklo_epi16(s6, s7));

                let mut a = _mm256_add_epi32(bias, _mm256_madd_epi16(p01, k01));
                a = _mm256_add_epi32(a, _mm256_madd_epi16(p23, k23));
                a = _mm256_add_epi32(a, _mm256_madd_epi16(p45, k45));
                _mm256_add_epi32(a, _mm256_madd_epi16(p67, k67))
            };
            let clamped = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc, 7), zero), vmax);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(clamped, clamped), 0xD8);
            let mut out = _mm256_castsi256_si128(packed);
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

    // Process 8-column vertical stripes with a 7-row sliding window (1 load/row instead of 8).
    let mut i = 0usize;
    while i + 8 <= bw {
        let sc = sp.add(i);
        let dc = dp.add(i);
        if bilinear {
            let mut r3 = _mm_loadu_si128(sc.add(3 * src_stride).cast());
            for j in 0..bh {
                let r4 = _mm_loadu_si128(sc.add((j + 4) * src_stride).cast());
                let p34 = _mm256_set_m128i(_mm_unpackhi_epi16(r3, r4), _mm_unpacklo_epi16(r3, r4));
                let acc = _mm256_add_epi32(bias, _mm256_madd_epi16(p34, k34));
                let clamped = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc, 7), zero), vmax);
                let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(clamped, clamped), 0xD8);
                let mut out = _mm256_castsi256_si128(packed);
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
                let p01 = _mm256_set_m128i(_mm_unpackhi_epi16(r0, r1), _mm_unpacklo_epi16(r0, r1));
                let p23 = _mm256_set_m128i(_mm_unpackhi_epi16(r2, r3), _mm_unpacklo_epi16(r2, r3));
                let p45 = _mm256_set_m128i(_mm_unpackhi_epi16(r4, r5), _mm_unpacklo_epi16(r4, r5));
                let p67 = _mm256_set_m128i(_mm_unpackhi_epi16(r6, r7), _mm_unpacklo_epi16(r6, r7));

                let mut acc = _mm256_add_epi32(bias, _mm256_madd_epi16(p01, k01));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p23, k23));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p45, k45));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p67, k67));

                let clamped = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc, 7), zero), vmax);
                let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(clamped, clamped), 0xD8);
                let mut out = _mm256_castsi256_si128(packed);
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
}
