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
        let plane = &self.cur.planes[pl];
        let stride = self.cur.stride[pl];
        let base = 128u16 << (bpp - 8);

        if needs_top {
            let n_have = (((self.cols - self.col) << (1 - ss_h)) - x4) * 4;
            let need_tr = if tx == 0 && needs_topright && have_right { 4 } else { 0 };
            if have_top {
                let o = (py - 1) * stride + px;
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
                top[0] = if have_left && have_top { plane[(py - 1) * stride + px - 1] } else if have_top { base + 1 } else { base - 1 };
            }
            if tx == 0 && needs_topright {
                if have_top && have_right && n + need_tr <= n_have {
                    let o = (py - 1) * stride + px;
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
                    left[i] = plane[(py + i) * stride + px - 1];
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
        let stride = self.cur.stride[pl];
        let off = py * stride + px;
        let lossless = self.h.lossless;
        let bpp = self.bpp;
        let coefs = if pl == 0 { &mut self.block[16 * n..] } else { &mut self.uvblock[pl - 1][16 * n..] };
        let dst = &mut self.cur.planes[pl][off..];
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
                let stride = self.cur.stride[0];
                let bpp = self.bpp;
                intrapred::predict(mode, b.tx, &mut self.cur.planes[0][py * stride + px..], stride, &top, &left, bpp);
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
                    let stride = self.cur.stride[1 + p];
                    let bpp = self.bpp;
                    intrapred::predict(mode, b.uvtx, &mut self.cur.planes[1 + p][py * stride + px..], stride, &top, &left, bpp);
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
    fn mc_block(&mut self, pl: usize, r: &Pic, x: usize, y: usize, mvx: i32, mvy: i32, bw: usize, bh: usize, w: i32, h: i32, filt: usize, avg: bool) {
        let fx = x as i32 * 16 + mvx;
        let fy = y as i32 * 16 + mvy;
        let (ix, iy) = (fx >> 4, fy >> 4);
        let (mx, my) = ((fx & 15) as usize, (fy & 15) as usize);
        let src = &r.planes[pl];
        let ss = r.stride[pl];
        let stride = self.cur.stride[pl];
        let dst = &mut self.cur.planes[pl];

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
            let use_avx2 = bw >= 8 && std::is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2 = false;

            // Horizontal pass (or direct vertical when mx == 0)
            if mx != 0 {
                let f = taps(mx);
                for j in r0..r1 {
                    let row_off = src_base + j * src_stride;
                    let dst_row = &mut mid[j * 64..j * 64 + bw];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: AVX2 checked above and `row_off + bw + 7 <= src_buf.len()`.
                        unsafe { vp9_horiz_avx2(&src_buf[row_off..], dst_row, &f, maxv) };
                        continue;
                    }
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
                        dst_row[i] = (s >> 7).clamp(0, maxv) as u16;
                    }
                }
            } else {
                for j in r0..r1 {
                    let row_off = src_base + j * src_stride + 3;
                    mid[j * 64..j * 64 + bw].copy_from_slice(&src_buf[row_off..row_off + bw]);
                }
            }

            // Vertical pass
            if my != 0 {
                let f = taps(my);
                for j in 0..bh {
                    let do_ = (y + j) * stride + x;
                    let drow = &mut dst[do_..do_ + bw];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: AVX2 checked above and `(j + 7) * 64 + bw <= mid.len()`.
                        unsafe { vp9_vert_avx2(&mid[j * 64..], drow, &f, maxv, avg) };
                        continue;
                    }
                    for i in 0..bw {
                        let s = 64
                            + f[0] * mid[j * 64 + i] as i32
                            + f[1] * mid[(j + 1) * 64 + i] as i32
                            + f[2] * mid[(j + 2) * 64 + i] as i32
                            + f[3] * mid[(j + 3) * 64 + i] as i32
                            + f[4] * mid[(j + 4) * 64 + i] as i32
                            + f[5] * mid[(j + 5) * 64 + i] as i32
                            + f[6] * mid[(j + 6) * 64 + i] as i32
                            + f[7] * mid[(j + 7) * 64 + i] as i32;
                        let v = (s >> 7).clamp(0, maxv);
                        drow[i] = if avg { ((drow[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                    }
                }
            } else if !avg {
                for j in 0..bh {
                    let do_ = (y + j) * stride + x;
                    dst[do_..do_ + bw].copy_from_slice(&mid[(j + 3) * 64..(j + 3) * 64 + bw]);
                }
            } else {
                for j in 0..bh {
                    let do_ = (y + j) * stride + x;
                    vp9_avg_row(&mut dst[do_..do_ + bw], &mid[(j + 3) * 64..(j + 3) * 64 + bw]);
                }
            }
        });
    }

    pub(super) fn mc_l(&mut self, r: &Pic, avg: bool, x: usize, y: usize, mv: Mv, bw: usize, bh: usize) {
        let f = self.b.filter as usize;
        self.mc_block(0, r, x, y, mv.x as i32 * 2, mv.y as i32 * 2, bw, bh, r.w as i32, r.h as i32, f, avg);
    }

    fn mc_c(&mut self, r: &Pic, avg: bool, x: usize, y: usize, mv: Mv, bw: usize, bh: usize) {
        let f = self.b.filter as usize;
        let (sh, sv) = (self.ss_h, self.ss_v);
        let w = ((r.w + sh) >> sh) as i32;
        let h = ((r.h + sv) >> sv) as i32;
        let mx = (mv.x as i32) << (1 - sh);
        let my = (mv.y as i32) << (1 - sv);
        for pl in 1..3 {
            self.mc_block(pl, r, x, y, mx, my, bw, bh, w, h, f, avg);
        }
    }

    pub(super) fn inter_pred(&mut self) {
        let (row, col) = (self.row, self.col);
        let b = self.b;
        let bs = b.bs;
        let (sh, sv) = (self.ss_h, self.ss_v);
        let nref = if b.comp { 2 } else { 1 };
        for k in 0..nref {
            let r = self.refs[b.refs[k]].clone().unwrap();
            let r = &*r;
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
unsafe fn vp9_horiz_avx2(src: &[u16], dst: &mut [u16], f: &[i32; 8], maxv: i32) {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn pack_pair(a: i32, b: i32) -> i32 {
        ((a as i16 as u16 as u32) | ((b as i16 as u16 as u32) << 16)) as i32
    }

    let k01 = _mm256_set1_epi32(pack_pair(f[0], f[1]));
    let k23 = _mm256_set1_epi32(pack_pair(f[2], f[3]));
    let k45 = _mm256_set1_epi32(pack_pair(f[4], f[5]));
    let k67 = _mm256_set1_epi32(pack_pair(f[6], f[7]));
    let bias = _mm256_set1_epi32(64);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(maxv);

    let bw = dst.len();
    debug_assert!(src.len() >= bw + 7);
    let mut i = 0usize;
    while i + 8 <= bw {
        // Load 15 consecutive u16 samples [i .. i+15] with 2 in-bounds loads (bw + 7 total).
        let v0 = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        let v7 = _mm_loadu_si128(src.as_ptr().add(i + 7) as *const __m128i);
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

        let mut acc = _mm256_add_epi32(bias, _mm256_madd_epi16(p01, k01));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p23, k23));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p45, k45));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p67, k67));

        let shifted = _mm256_srai_epi32(acc, 7);
        let clamped = _mm256_min_epi32(_mm256_max_epi32(shifted, zero), vmax);
        let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(clamped, clamped), 0xD8);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, _mm256_castsi256_si128(packed));
        i += 8;
    }
    while i < bw {
        let t = &src[i..i + 8];
        let s = 64
            + f[0] * t[0] as i32
            + f[1] * t[1] as i32
            + f[2] * t[2] as i32
            + f[3] * t[3] as i32
            + f[4] * t[4] as i32
            + f[5] * t[5] as i32
            + f[6] * t[6] as i32
            + f[7] * t[7] as i32;
        dst[i] = (s >> 7).clamp(0, maxv) as u16;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vp9_vert_avx2(mid: &[u16], dst: &mut [u16], f: &[i32; 8], maxv: i32, avg: bool) {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn pack_pair(a: i32, b: i32) -> i32 {
        ((a as i16 as u16 as u32) | ((b as i16 as u16 as u32) << 16)) as i32
    }

    let k01 = _mm256_set1_epi32(pack_pair(f[0], f[1]));
    let k23 = _mm256_set1_epi32(pack_pair(f[2], f[3]));
    let k45 = _mm256_set1_epi32(pack_pair(f[4], f[5]));
    let k67 = _mm256_set1_epi32(pack_pair(f[6], f[7]));
    let bias = _mm256_set1_epi32(64);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(maxv);

    let bw = dst.len();
    let base = mid.as_ptr();
    let mut i = 0usize;
    while i + 8 <= bw {
        let r0 = _mm_loadu_si128(base.add(i) as *const __m128i);
        let r1 = _mm_loadu_si128(base.add(64 + i) as *const __m128i);
        let r2 = _mm_loadu_si128(base.add(128 + i) as *const __m128i);
        let r3 = _mm_loadu_si128(base.add(192 + i) as *const __m128i);
        let r4 = _mm_loadu_si128(base.add(256 + i) as *const __m128i);
        let r5 = _mm_loadu_si128(base.add(320 + i) as *const __m128i);
        let r6 = _mm_loadu_si128(base.add(384 + i) as *const __m128i);
        let r7 = _mm_loadu_si128(base.add(448 + i) as *const __m128i);

        let p01 = _mm256_set_m128i(_mm_unpackhi_epi16(r0, r1), _mm_unpacklo_epi16(r0, r1));
        let p23 = _mm256_set_m128i(_mm_unpackhi_epi16(r2, r3), _mm_unpacklo_epi16(r2, r3));
        let p45 = _mm256_set_m128i(_mm_unpackhi_epi16(r4, r5), _mm_unpacklo_epi16(r4, r5));
        let p67 = _mm256_set_m128i(_mm_unpackhi_epi16(r6, r7), _mm_unpacklo_epi16(r6, r7));

        let mut acc = _mm256_add_epi32(bias, _mm256_madd_epi16(p01, k01));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p23, k23));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p45, k45));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p67, k67));

        let shifted = _mm256_srai_epi32(acc, 7);
        let clamped = _mm256_min_epi32(_mm256_max_epi32(shifted, zero), vmax);
        let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(clamped, clamped), 0xD8);
        let mut out = _mm256_castsi256_si128(packed);
        if avg {
            let cur = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
            out = _mm_avg_epu16(cur, out);
        }
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, out);
        i += 8;
    }
    while i < bw {
        let s = 64
            + f[0] * mid[i] as i32
            + f[1] * mid[64 + i] as i32
            + f[2] * mid[128 + i] as i32
            + f[3] * mid[192 + i] as i32
            + f[4] * mid[256 + i] as i32
            + f[5] * mid[320 + i] as i32
            + f[6] * mid[384 + i] as i32
            + f[7] * mid[448 + i] as i32;
        let v = (s >> 7).clamp(0, maxv);
        dst[i] = if avg { ((dst[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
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
            for filt in 0..3 {
                for m in 1..16 {
                    let mut f = [0i32; 8];
                    for k in 0..8 {
                        f[k] = SUBPEL_FILTERS[filt][m][k] as i32;
                    }
                    for &bw in &[8usize, 16, 32, 64] {
                        let mut h_avx = vec![0u16; bw];
                        let mut h_ref = vec![0u16; bw];
                        unsafe { vp9_horiz_avx2(&src, &mut h_avx, &f, maxv) };
                        for i in 0..bw {
                            let s: i32 = 64 + (0..8).map(|k| f[k] * src[i + k] as i32).sum::<i32>();
                            h_ref[i] = (s >> 7).clamp(0, maxv) as u16;
                        }
                        assert_eq!(h_avx, h_ref, "horiz mismatch bpp={bpp} filt={filt} m={m} bw={bw}");

                        for avg in [false, true] {
                            let mut v_avx = src[..bw].to_vec();
                            let mut v_ref = v_avx.clone();
                            unsafe { vp9_vert_avx2(&src, &mut v_avx, &f, maxv, avg) };
                            for i in 0..bw {
                                let s: i32 = 64 + (0..8).map(|k| f[k] * src[k * 64 + i] as i32).sum::<i32>();
                                let v = (s >> 7).clamp(0, maxv);
                                v_ref[i] = if avg { ((v_ref[i] as i32 + v + 1) >> 1) as u16 } else { v as u16 };
                            }
                            assert_eq!(v_avx, v_ref, "vert mismatch bpp={bpp} filt={filt} m={m} bw={bw} avg={avg}");
                        }
                    }
                }
            }
        }
    }
}
