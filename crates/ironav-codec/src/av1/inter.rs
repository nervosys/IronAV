//! Inter prediction (spec 7.11.3, with libaom's warp filter rounding): sub-sample motion
//! compensation with reference scaling, warped and global motion, compound averaging, distance
//! weights, wedge and difference masks, inter-intra and overlapped block motion compensation.

use std::sync::OnceLock;

use super::block::*;
use super::inter_tables::*;
use super::ipred::{predict_intra, predict_intra_u8, Edges, Plane, Plane8};
use super::mvpred::*;
use super::obu::{rel_dist, GM_TRANSLATION};
use super::tables::*;

/// Half of each `SUBPEL_FILTERS` tap as `i8` (`h_k = t_k / 2`). Every non-zero-phase tap across all
/// 6 AV1 subpel filter tables is strictly even and in `[-24, +126]`, so `h_k in [-12, +63]` and
/// `sum(u8 * h_k) in [-7140, +23460]` fits in signed `i16` without overflow under `vpmaddubsw`!
const HALF_SUBPEL_I8: [[[i8; 8]; 16]; 6] = {
    let mut out = [[[0i8; 8]; 16]; 6];
    let mut f = 0;
    while f < 6 {
        let mut p = 1;
        while p < 16 {
            let mut k = 0;
            while k < 8 {
                let t = SUBPEL_FILTERS[f][p][k];
                assert!(t % 2 == 0, "AV1 subpel tap must be even");
                out[f][p][k] = (t / 2) as i8;
                k += 1;
            }
            p += 1;
        }
        f += 1;
    }
    out
};

#[inline]
fn round2(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

fn round2s(x: i64, n: u32) -> i64 {
    if n == 0 {
        x
    } else if x >= 0 {
        (x + (1 << (n - 1))) >> n
    } else {
        -((-x + (1 << (n - 1))) >> n)
    }
}

/// resolve_divisor: the shift and the multiplier that divide by `d`.
fn resolve_divisor(d: u64) -> (u32, i32) {
    let n = 63 - d.leading_zeros();
    let e = d - (1 << n);
    let f = if n > 8 { (e + (1 << (n - 9))) >> (n - 8) } else { e << (8 - n) };
    (n + 14, DIV_LUT[f as usize] as i32)
}

/// setupShear (libaom's av1_get_shear_params): alpha, beta, gamma and delta, if the model can
/// warp.
pub fn setup_shear(p: &[i32; 6]) -> Option<[i32; 4]> {
    if p[2] <= 0 {
        return None;
    }
    let c = |v: i64| v.clamp(-32768, 32767);
    let alpha = c(p[2] as i64 - (1 << 16));
    let beta = c(p[3] as i64);
    let (shift, f) = resolve_divisor(p[2] as u64);
    let gamma = c(round2s(((p[4] as i64) << 16) * f as i64, shift));
    let delta = c(p[5] as i64 - round2s(p[3] as i64 * p[4] as i64 * f as i64, shift) - (1 << 16));
    let r = |v: i64| (round2s(v, 6) << 6) as i32;
    let s = [r(alpha), r(beta), r(gamma), r(delta)];
    if 4 * s[0].abs() + 7 * s[1].abs() >= 1 << 16 || 4 * s[2].abs() + 4 * s[3].abs() >= 1 << 16 {
        return None;
    }
    Some(s)
}

/// The warp filter (7.11.3.5) for one 8x8 block. `rows` are the 15 reference rows around it, 15
/// samples each from 7 left of the block's centre; `at` is the position's fraction at its first
/// sample, `shear` alpha, beta, gamma and delta, `round` the shifts of the two passes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn warp_8x8_avx2(rows: &[&[u8; 15]; 15], at: (i32, i32), shear: &[i32; 4], round: (u32, u32), out: &mut [i16], stride: usize) {
    use std::arch::x86_64::*;
    /// Eight sums of eight products, each with its own filter, from `pos` on in steps of `step`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sums(src: [__m128i; 8], pos: i32, step: i32, round: __m256i, shift: __m128i) -> __m128i {
        let m = |i: usize| {
            let f = &WARPED_FILTERS[(((pos + step * i as i32 + 512) >> 10) + 64) as usize];
            // SAFETY: a filter is 8 `i16`.
            _mm_madd_epi16(src[i], unsafe { _mm_loadu_si128(f.as_ptr().cast()) })
        };
        let pair = |i: usize| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(m(i)), m(i + 4));
        let v = _mm256_hadd_epi32(_mm256_hadd_epi32(pair(0), pair(1)), _mm256_hadd_epi32(pair(2), pair(3)));
        let v = _mm256_sra_epi32(_mm256_add_epi32(v, round), shift);
        _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
    }
    let [alpha, beta, gamma, delta] = *shear;
    let consts = |bits: u32| (_mm256_set1_epi32((1 << bits) >> 1), _mm_cvtsi32_si128(bits as i32));
    let (round0, shift0) = consts(round.0);
    let mut tmp = [_mm_setzero_si128(); 16];
    for (k, row) in rows.iter().enumerate() {
        // Sample `i` of the row reads the 8 from `i` on: two overlapping loads cover all 15.
        // SAFETY: both loads are 8 bytes inside the row's 15.
        let (lo, hi) = unsafe { (_mm_loadl_epi64(row.as_ptr().cast()), _mm_loadl_epi64(row.as_ptr().add(7).cast())) };
        let v = _mm_or_si128(lo, _mm_slli_si128::<7>(hi));
        let (lo, hi) = (_mm_cvtepu8_epi16(v), _mm_cvtepu8_epi16(_mm_srli_si128::<8>(v)));
        let src = [
            lo,
            _mm_alignr_epi8::<2>(hi, lo),
            _mm_alignr_epi8::<4>(hi, lo),
            _mm_alignr_epi8::<6>(hi, lo),
            _mm_alignr_epi8::<8>(hi, lo),
            _mm_alignr_epi8::<10>(hi, lo),
            _mm_alignr_epi8::<12>(hi, lo),
            _mm_alignr_epi8::<14>(hi, lo),
        ];
        tmp[k] = sums(src, at.0 + beta * (k as i32 - 3), alpha, round0, shift0);
    }
    // Columns as rows, so that the second pass is the first one again.
    let turn = |r: &[__m128i]| -> [__m128i; 8] {
        let a: [__m128i; 8] = [
            _mm_unpacklo_epi16(r[0], r[1]),
            _mm_unpackhi_epi16(r[0], r[1]),
            _mm_unpacklo_epi16(r[2], r[3]),
            _mm_unpackhi_epi16(r[2], r[3]),
            _mm_unpacklo_epi16(r[4], r[5]),
            _mm_unpackhi_epi16(r[4], r[5]),
            _mm_unpacklo_epi16(r[6], r[7]),
            _mm_unpackhi_epi16(r[6], r[7]),
        ];
        let b = [
            _mm_unpacklo_epi32(a[0], a[2]),
            _mm_unpackhi_epi32(a[0], a[2]),
            _mm_unpacklo_epi32(a[1], a[3]),
            _mm_unpackhi_epi32(a[1], a[3]),
            _mm_unpacklo_epi32(a[4], a[6]),
            _mm_unpackhi_epi32(a[4], a[6]),
            _mm_unpacklo_epi32(a[5], a[7]),
            _mm_unpackhi_epi32(a[5], a[7]),
        ];
        [
            _mm_unpacklo_epi64(b[0], b[4]),
            _mm_unpackhi_epi64(b[0], b[4]),
            _mm_unpacklo_epi64(b[1], b[5]),
            _mm_unpackhi_epi64(b[1], b[5]),
            _mm_unpacklo_epi64(b[2], b[6]),
            _mm_unpackhi_epi64(b[2], b[6]),
            _mm_unpacklo_epi64(b[3], b[7]),
            _mm_unpackhi_epi64(b[3], b[7]),
        ]
    };
    let (top, bottom) = (turn(&tmp[..8]), turn(&tmp[8..]));
    let mut cols = [[0i16; 16]; 8];
    for (c, (t, b)) in cols.iter_mut().zip(top.into_iter().zip(bottom)) {
        // SAFETY: a column is two vectors.
        unsafe {
            _mm_storeu_si128(c.as_mut_ptr().cast(), t);
            _mm_storeu_si128(c.as_mut_ptr().add(8).cast(), b);
        }
    }
    let (round1, shift1) = consts(round.1);
    for k in 0..8 {
        // SAFETY: `k + 8 <= 16`.
        let src = std::array::from_fn(|c| unsafe { _mm_loadu_si128(cols[c].as_ptr().add(k).cast()) });
        let v = sums(src, at.1 + delta * k as i32, gamma, round1, shift1);
        let d: &mut [i16; 8] = (&mut out[k * stride..k * stride + 8]).try_into().expect("8 samples");
        // SAFETY: `d` is 8 `i16`.
        unsafe { _mm_storeu_si128(d.as_mut_ptr().cast(), v) };
    }
}

/// warpEstimation (libaom's find_affine_int): the local warp model of a block from its samples.
pub fn warp_estimation(ws: &WarpSamples, mv: Mv, bs: usize, row: usize, col: usize) -> Option<[i32; 6]> {
    let (bw, bh) = (4i32 << MI_W_LOG2[bs], 4i32 << MI_H_LOG2[bs]);
    let mid_y = row as i32 * 4 + bh / 2 - 1;
    let mid_x = col as i32 * 4 + bw / 2 - 1;
    let (suy, sux) = (mid_y * 8, mid_x * 8);
    let (duy, dux) = (suy + mv[0], sux + mv[1]);
    let sq = |a: i32| (a * a * 4 + a * 4 * 8 + 128) >> 4;
    let p1 = |a: i32, b: i32| (a * b * 4 + (a + b) * 16 + 64) >> 4;
    let p2 = |a: i32, b: i32| (a * b * 4 + (a + b) * 16 + 128) >> 4;
    let (mut a, mut bx, mut by) = ([[0i32; 2]; 2], [0i32; 2], [0i32; 2]);
    for c in &ws.cand[..ws.num] {
        let (sy, sx, dy, dx) = (c[0] - suy, c[1] - sux, c[2] - duy, c[3] - dux);
        if (sx - dx).abs() < 256 && (sy - dy).abs() < 256 {
            a[0][0] += sq(sx);
            a[0][1] += p1(sx, sy);
            a[1][1] += sq(sy);
            bx[0] += p2(sx, dx);
            bx[1] += p1(sy, dx);
            by[0] += p1(sx, dy);
            by[1] += p2(sy, dy);
        }
    }
    let (a00, a01, a11) = (a[0][0] as i64, a[0][1] as i64, a[1][1] as i64);
    let det = a00 * a11 - a01 * a01;
    if det == 0 {
        return None;
    }
    let (shift, f) = resolve_divisor(det.unsigned_abs());
    // libaom keeps the inverse in 16 bits.
    let mut idet = (f * det.signum() as i32) as i16;
    let mut shift = shift as i32 - 16;
    if shift < 0 {
        idet = ((idet as i32) << -shift) as i16;
        shift = 0;
    }
    let idet = idet as i64;
    let px = [a11 * bx[0] as i64 - a01 * bx[1] as i64, -a01 * bx[0] as i64 + a00 * bx[1] as i64];
    let py = [a11 * by[0] as i64 - a01 * by[1] as i64, -a01 * by[0] as i64 + a00 * by[1] as i64];
    let nd = |v: i64| round2s(v * idet, shift as u32).clamp(-(1 << 13) + 1, (1 << 13) - 1) as i32;
    let dg = |v: i64| round2s(v * idet, shift as u32).clamp((1 << 16) - (1 << 13) + 1, (1 << 16) + (1 << 13) - 1) as i32;
    let mut p = [0, 0, dg(px[0]), nd(px[1]), nd(py[0]), dg(py[1])];
    let vx = mv[1] as i64 * (1 << 13) - (mid_x as i64 * (p[2] as i64 - (1 << 16)) + mid_y as i64 * p[3] as i64);
    let vy = mv[0] as i64 * (1 << 13) - (mid_x as i64 * p[4] as i64 + mid_y as i64 * (p[5] as i64 - (1 << 16)));
    p[0] = vx.clamp(-(1 << 23), (1 << 23) - 1) as i32;
    p[1] = vy.clamp(-(1 << 23), (1 << 23) - 1) as i32;
    Some(p)
}

/// The wedge master masks by direction (7.11.3.11).
fn masters() -> &'static [[[u8; 64]; 64]; 6] {
    static M: OnceLock<Box<[[[u8; 64]; 64]; 6]>> = OnceLock::new();
    M.get_or_init(|| {
        let mut m = Box::new([[[0u8; 64]; 64]; 6]);
        let (o63, v) = (WEDGE_OBLIQUE63 as usize, WEDGE_VERTICAL as usize);
        for j in 0..64 {
            let mut shift = 16i32;
            for i in (0..64).step_by(2) {
                m[o63][i][j] = WEDGE_MASTER_OBLIQUE_EVEN[(j as i32 - shift).clamp(0, 63) as usize];
                shift -= 1;
                m[o63][i + 1][j] = WEDGE_MASTER_OBLIQUE_ODD[(j as i32 - shift).clamp(0, 63) as usize];
                m[v][i][j] = WEDGE_MASTER_VERTICAL[j];
                m[v][i + 1][j] = WEDGE_MASTER_VERTICAL[j];
            }
        }
        for i in 0..64 {
            for j in 0..64 {
                let k = m[o63][i][j];
                m[WEDGE_OBLIQUE27 as usize][j][i] = k;
                m[WEDGE_OBLIQUE117 as usize][i][63 - j] = 64 - k;
                m[WEDGE_OBLIQUE153 as usize][63 - j][i] = 64 - k;
                m[WEDGE_HORIZONTAL as usize][j][i] = m[v][i][j];
            }
        }
        m
    })
}

/// The wedge mask of a block size, at its luma size, into `out`.
fn wedge_mask(bs: usize, sign: usize, idx: usize, out: &mut [u8]) {
    let (w, h) = (4usize << MI_W_LOG2[bs], 4usize << MI_H_LOG2[bs]);
    let cb = if h > w { 0 } else if h < w { 1 } else { 2 };
    let (dir, xo, yo) = WEDGE_CODEBOOK[cb][idx];
    let (xoff, yoff) = (32 - ((xo as usize * w) >> 3), 32 - ((yo as usize * h) >> 3));
    let m = &masters()[dir as usize];
    let sum: u32 = (0..w).map(|i| m[yoff][xoff + i] as u32).sum::<u32>() + (1..h).map(|i| m[yoff + i][xoff] as u32).sum::<u32>();
    let n = (w + h - 1) as u32;
    let flip = ((sum + (n - 1) / 2) / n < 32) as usize;
    let inv = sign ^ flip == 1;
    for i in 0..h {
        for j in 0..w {
            let v = m[yoff + i][xoff + j];
            out[i * w + j] = if inv { 64 - v } else { v };
        }
    }
}

/// The filter of a direction for a block dimension (4-tap for 4 and under).
fn filter_idx(f: u8, n: usize) -> usize {
    if n <= 4 {
        match f {
            0 | 2 => 4,
            1 => 5,
            f => f as usize,
        }
    } else {
        f as usize
    }
}

impl FrameDec {
    pub(crate) fn sub_of(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            (self.ss[0], self.ss[1])
        }
    }

    /// compute_prediction for an inter block.
    pub(crate) fn predict_inter_block(&mut self) {
        self.predict_inter_planes(0..1 + 2 * self.b.has_chroma as usize);
    }

    /// The prediction of the current block into the planes in `planes` (the encoder's motion search
    /// reads luma alone).
    pub(crate) fn predict_inter_planes(&mut self, planes: std::ops::Range<usize>) {
        let (row, col, bs) = (self.b.row, self.b.col, self.b.size);
        for plane in planes {
            let (ssx, ssy) = self.sub_of(plane);
            let psz = plane_block(bs, ssx, ssy);
            let (n4w, n4h) = (NUM_4X4_W[psz] as usize, NUM_4X4_H[psz] as usize);
            let (base_x, base_y) = ((col >> ssx) * 4, (row >> ssy) * 4);
            if self.b.interintra {
                let mode = [DC_PRED, 1, 2, SMOOTH_PRED][self.b.ii_mode as usize];
                let (x0, y0) = self.pix_org(plane);
                let e = Edges {
                    have_left: if plane == 0 { self.b.avail_l } else { self.b.avail_l_c },
                    have_above: if plane == 0 { self.b.avail_u } else { self.b.avail_u_c },
                    have_above_right: false,
                    have_below_left: false,
                    max_x: ((self.h.mi_cols * 4) >> ssx) as i32 - 1 - x0 as i32,
                    max_y: ((self.h.mi_rows * 4) >> ssy) as i32 - 1 - y0 as i32,
                };
                let (lw, lh) = (MI_W_LOG2[psz] as u32 + 2, MI_H_LOG2[psz] as u32 + 2);
                let ef = self.seq.enable_intra_edge_filter;
                if self.use_u8 {
                    predict_intra_u8(&mut self.planes8[plane], base_x - x0, base_y - y0, lw, lh, mode, 0, None, &e, false, ef);
                } else {
                    predict_intra(&mut self.planes[plane], base_x - x0, base_y - y0, lw, lh, mode, 0, None, &e, false, ef, self.bd);
                }
            }
            let (mut cr, mut cc) = ((row >> ssy) << ssy, (col >> ssx) << ssx);
            let (mut pw, mut ph) = ((4usize << MI_W_LOG2[bs]) >> ssx, (4usize << MI_H_LOG2[bs]) >> ssy);
            let sub8 = (self.b.bw4 == 1 && ssx == 1) || (self.b.bh4 == 1 && ssy == 1);
            let some_intra = !sub8 || (0..n4h << ssy).any(|r| (0..n4w << ssx).any(|c| self.mi_at(cr + r, cc + c).ref_frame[0] <= 0));
            if some_intra {
                (pw, ph, cr, cc) = (n4w * 4, n4h * 4, row, col);
            }
            for (ri, y) in (0..n4h * 4).step_by(ph).enumerate() {
                for (ci, x) in (0..n4w * 4).step_by(pw).enumerate() {
                    if self.use_u8 {
                        self.predict_inter_u8(plane, base_x + x, base_y + y, pw, ph, cr + ri, cc + ci);
                    } else {
                        self.predict_inter(plane, base_x + x, base_y + y, pw, ph, cr + ri, cc + ci);
                    }
                }
            }
        }
    }

    /// Waits for `refp` to have finalized up to plane row `max_row` (inclusive) and returns the
    /// number of finalized plane rows available for zero-aliasing prefix access.
    #[inline(always)]
    fn wait_ref_y(&mut self, rf: usize, refp: &Picture, plane: usize, max_row: usize) -> usize {
        let ssy = if plane == 0 { 0 } else { self.ss[1] };
        let need_y = ((max_row + 1) << ssy).min(refp.height);
        let mut done = self.ref_done_y[rf];
        if need_y > done {
            done = refp.wait_y(need_y);
            self.ref_done_y[rf] = done;
        }
        if done >= refp.height {
            refp.planes8[plane].rows()
        } else {
            done >> ssy
        }
    }

    /// Native 8-bit inter prediction into `self.planes8[plane]`: direct uni-pred (copy, 1D H, 1D V,
    /// and 2D) bypasses `pred16` completely; compound modes use compact `i16` `pred16`.
    #[allow(clippy::too_many_arguments)]
    fn predict_inter_u8(&mut self, plane: usize, x: usize, y: usize, w: usize, h: usize, cr: usize, cc: usize) {
        let m = self.mi_at(cr, cc);
        let compound = m.ref_frame[1] > 0;
        let mode = self.b.y_mode;
        let (x0, y0) = self.pix_org(plane);
        let (dx, dy) = (x - x0, y - y0);
        let ii = self.b.interintra;
        let intrabc = m.is_inter() && m.ref_frame[0] == 0;
        let has_avx2 = self.has_avx2;

        // Direct uni-pred fast path (copy, 1D H, 1D V, 2D) straight into `self.planes8[plane]`!
        if !compound && !ii && !intrabc && self.b.motion_mode != MOTION_LOCALWARP {
            let rf = m.ref_frame[0] as usize;
            let is_global_warp = (mode == GLOBALMV || mode == GLOBAL_GLOBALMV) && self.h.gm_type[rf] > GM_TRANSLATION && !self.is_scaled(rf as i8);
            if !is_global_warp {
                if let Some(refp_ptr) = self.refs[rf].as_deref().map(|r| r as *const Picture) {
                    // SAFETY: `self.refs[rf]` is an immutable `Arc<Picture>` kept alive in `self.refs`.
                    let refp = unsafe { &*refp_ptr };
                    if refp.is_u8() {
                        let (ssx, ssy) = self.sub_of(plane);
                        let unscaled = if refp.width == self.h.width as usize && refp.height == self.h.height as usize {
                            true
                        } else {
                            let (fw, fh) = (self.h.width as i64, self.h.height as i64);
                            let x_scale = (((refp.width as i64) << 14) + fw / 2) / fw;
                            let y_scale = (((refp.height as i64) << 14) + fh / 2) / fh;
                            x_scale == 1 << 14 && y_scale == 1 << 14
                        };
                        if unscaled {
                            let last_x = ((refp.width + ssx) >> ssx) as i32 - 1;
                            let last_y = ((refp.height + ssy) >> ssy) as i32 - 1;
                            let mv0 = m.mv(0);
                            let px = x as i32 * 16 + ((2 * mv0[1]) >> ssx);
                            let py = y as i32 * 16 + ((2 * mv0[0]) >> ssy);
                            let (ix, iy) = (px >> 4, py >> 4);
                            let (hx, hy) = ((px & 15) as usize, (py & 15) as usize);
                            let max_row = (iy + h as i32 - 1 + if hy == 0 { 0 } else { 4 }).clamp(0, last_y) as usize;
                            let ready_rows = self.wait_ref_y(rf, refp, plane, max_row);
                            // SAFETY: `wait_ref_y` synchronized all rows `<= max_row < ready_rows`.
                            let rdata = unsafe { refp.planes8[plane].prefix(ready_rows) };
                            let rstride = refp.planes8[plane].stride;
                            let dstride = self.planes8[plane].stride;
                            let dst = &mut self.planes8[plane].data[dy * dstride + dx..];
                            let tmp = &mut self.tmp;
                            av1_unscaled_u8_to_u8(
                                rdata,
                                rstride,
                                last_x,
                                last_y,
                                dst,
                                dstride,
                                tmp,
                                ix,
                                iy,
                                hx,
                                hy,
                                w,
                                h,
                                m.interp(),
                                has_avx2,
                            );
                            if self.b.motion_mode == MOTION_OBMC {
                                self.obmc_u8(plane, w, h);
                            }
                            return;
                        }
                    }
                }
            }
        }

        let (r0, r1) = self.rounding(compound);
        for l in 0..1 + compound as usize {
            if intrabc {
                debug_assert_eq!(self.org, [0, 0], "intra block copy in a tile worker");
                let cur = std::mem::replace(&mut self.planes8[plane], Plane8::new(0, 0));
                let (w_, h_) = (self.h.upscaled_width as usize, self.h.height as usize);
                self.block_inter_u8_slice(&cur.data, cur.stride, (w_, h_), l, plane, x, y, w, h, m.mv(l), m.interp(), r1);
                self.planes8[plane] = cur;
                continue;
            }
            let rf = m.ref_frame[l] as usize;
            let Some(refp_ptr) = self.refs[rf].as_deref().map(|r| r as *const Picture) else { continue };
            let warp = if w < 8 || h < 8 || self.h.force_integer_mv {
                None
            } else if self.b.motion_mode == MOTION_LOCALWARP && self.b.local_valid {
                setup_shear(&self.b.local_warp).map(|s| (self.b.local_warp, s))
            } else if (mode == GLOBALMV || mode == GLOBAL_GLOBALMV) && self.h.gm_type[rf] > GM_TRANSLATION && !self.is_scaled(rf as i8) {
                self.gm_shear[rf].map(|s| (self.h.gm_params[rf], s))
            } else {
                None
            };
            // SAFETY: `self.refs[rf]` is an immutable `Arc<Picture>` kept alive in `self.refs`.
            let refp = unsafe { &*refp_ptr };
            match warp {
                Some((p, s)) => self.block_warp_u8(rf, refp, l, plane, x, y, w, h, &p, &s, r0, r1),
                None => self.block_inter_u8(rf, refp, l, plane, x, y, w, h, m.mv(l), m.interp(), r0, r1),
            }
        }

        let (ssx, ssy) = self.sub_of(plane);
        let bs = self.b.size;
        let bw = 4usize << MI_W_LOG2[bs];
        let ct = self.b.compound_type;
        let post = if compound { 14 - r0 - r1 } else { 0 };
        let (fw, bw_) = if compound && ct == COMPOUND_DISTANCE { self.dist_weights(&m) } else { (0, 0) };
        if ct == COMPOUND_WEDGE && plane == 0 && (compound || ii) {
            wedge_mask(bs, self.b.wedge_sign, self.b.wedge_index, &mut self.mask);
        } else if ct == COMPOUND_DIFFWTD && plane == 0 && compound {
            let inv = self.b.mask_type == 1;
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w * h >= 16 {
                // SAFETY: AVX2 checked once per frame; slices have length `>= w * h`.
                unsafe { av1_diffwtd_mask_i16_avx2(&self.pred16[0], &self.pred16[1], &mut self.mask, w * h, post, inv) };
            } else {
                for i in 0..w * h {
                    let d = round2((self.pred16[0][i] as i32 - self.pred16[1][i] as i32).abs(), post);
                    let v = (38 + d / 16).clamp(0, 64) as u8;
                    self.mask[i] = if inv { 64 - v } else { v };
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            if cfg!(target_arch = "aarch64") && w * h >= 16 {
                #[cfg(target_arch = "aarch64")]
                super::neon::diff_mask(&self.pred16[0][..w * h], &self.pred16[1][..w * h], &mut self.mask[..w * h], post, inv);
            } else {
                for i in 0..w * h {
                    let d = round2((self.pred16[0][i] as i32 - self.pred16[1][i] as i32).abs(), post);
                    let v = (38 + d / 16).clamp(0, 64) as u8;
                    self.mask[i] = if inv { 64 - v } else { v };
                }
            }
        } else if ct == COMPOUND_INTRA && ii {
            let scale = 128 / w.max(h);
            let mode = self.b.ii_mode;
            for i in 0..h {
                for j in 0..w {
                    self.mask[i * w + j] = match mode {
                        1 => II_WEIGHTS_1D[i * scale],
                        2 => II_WEIGHTS_1D[j * scale],
                        3 => II_WEIGHTS_1D[i.min(j) * scale],
                        _ => 32,
                    };
                }
            }
        }

        let (p0, p1) = (&self.pred16[0], &self.pred16[1]);
        let dst = &mut self.planes8[plane];
        let stride = dst.stride;
        if !compound && !ii {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 8 {
                // SAFETY: AVX2 checked once per frame.
                unsafe { av1_store_clamp_i16_u8_avx2(p0, &mut dst.data[dy * stride + dx..], stride, w, h) };
            } else {
                for i in 0..h {
                    let d = &mut dst.data[(dy + i) * stride + dx..][..w];
                    for (o, &v) in d.iter_mut().zip(&p0[i * w..(i + 1) * w]) {
                        *o = v.clamp(0, 255) as u8;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for i in 0..h {
                let d = &mut dst.data[(dy + i) * stride + dx..][..w];
                for (o, &v) in d.iter_mut().zip(&p0[i * w..(i + 1) * w]) {
                    *o = v.clamp(0, 255) as u8;
                }
            }
        } else if compound && ct == COMPOUND_AVERAGE {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 4 {
                // SAFETY: AVX2 checked once per frame.
                unsafe { av1_compound_avg_i16_u8_avx2(p0, p1, &mut dst.data[dy * stride + dx..], stride, w, h, 1 + post) };
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let k = i * w + j;
                        dst.data[(dy + i) * stride + dx + j] = round2(p0[k] as i32 + p1[k] as i32, 1 + post).clamp(0, 255) as u8;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            if cfg!(target_arch = "aarch64") && w >= 4 {
                #[cfg(target_arch = "aarch64")]
                super::neon::average(p0, p1, &mut dst.data[dy * stride + dx..], stride, w, h, 1 + post);
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let k = i * w + j;
                        dst.data[(dy + i) * stride + dx + j] = round2(p0[k] as i32 + p1[k] as i32, 1 + post).clamp(0, 255) as u8;
                    }
                }
            }
        } else if compound && ct == COMPOUND_DISTANCE {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 4 {
                // SAFETY: AVX2 checked once per frame.
                unsafe { av1_compound_dist_i16_u8_avx2(p0, p1, &mut dst.data[dy * stride + dx..], stride, w, h, fw, bw_, 4 + post) };
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let k = i * w + j;
                        dst.data[(dy + i) * stride + dx + j] = round2(fw * p0[k] as i32 + bw_ * p1[k] as i32, 4 + post).clamp(0, 255) as u8;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            if cfg!(target_arch = "aarch64") && w >= 4 {
                #[cfg(target_arch = "aarch64")]
                super::neon::weighted_average(p0, p1, &mut dst.data[dy * stride + dx..], stride, w, h, (fw, bw_), 4 + post);
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let k = i * w + j;
                        dst.data[(dy + i) * stride + dx + j] = round2(fw * p0[k] as i32 + bw_ * p1[k] as i32, 4 + post).clamp(0, 255) as u8;
                    }
                }
            }
        } else {
            let full = (ssx == 0 && ssy == 0) || (ii && !self.b.wedge_ii);
            let ms = if ii && !self.b.wedge_ii { w } else { bw };
            let mk = &self.mask;
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && !ii && full && w >= 8 {
                // SAFETY: AVX2 checked once per frame.
                unsafe { av1_mask_blend_full_i16_u8_avx2(p0, p1, mk, ms, &mut dst.data[dy * stride + dx..], stride, w, h, 6 + post) };
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let mv = if full {
                            mk[i * ms + j] as i32
                        } else if ssy == 0 {
                            round2(mk[i * ms + 2 * j] as i32 + mk[i * ms + 2 * j + 1] as i32, 1)
                        } else if ssx == 0 {
                            round2(mk[2 * i * ms + j] as i32 + mk[(2 * i + 1) * ms + j] as i32, 1)
                        } else {
                            let (a, b) = (2 * i * ms + 2 * j, (2 * i + 1) * ms + 2 * j);
                            round2(mk[a] as i32 + mk[a + 1] as i32 + mk[b] as i32 + mk[b + 1] as i32, 2)
                        };
                        let k = i * w + j;
                        let o = &mut dst.data[(dy + i) * stride + dx + j];
                        *o = if ii {
                            round2(mv * *o as i32 + (64 - mv) * (p0[k] as i32).clamp(0, 255), 6) as u8
                        } else {
                            round2(mv * p0[k] as i32 + (64 - mv) * p1[k] as i32, 6 + post).clamp(0, 255) as u8
                        };
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            if cfg!(target_arch = "aarch64") && !ii && full && w >= 8 {
                #[cfg(target_arch = "aarch64")]
                super::neon::mask_blend(p0, p1, mk, ms, &mut dst.data[dy * stride + dx..], stride, w, h, 6 + post);
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let mv = if full {
                            mk[i * ms + j] as i32
                        } else if ssy == 0 {
                            round2(mk[i * ms + 2 * j] as i32 + mk[i * ms + 2 * j + 1] as i32, 1)
                        } else if ssx == 0 {
                            round2(mk[2 * i * ms + j] as i32 + mk[(2 * i + 1) * ms + j] as i32, 1)
                        } else {
                            let (a, b) = (2 * i * ms + 2 * j, (2 * i + 1) * ms + 2 * j);
                            round2(mk[a] as i32 + mk[a + 1] as i32 + mk[b] as i32 + mk[b + 1] as i32, 2)
                        };
                        let k = i * w + j;
                        let o = &mut dst.data[(dy + i) * stride + dx + j];
                        *o = if ii {
                            round2(mv * *o as i32 + (64 - mv) * (p0[k] as i32).clamp(0, 255), 6) as u8
                        } else {
                            round2(mv * p0[k] as i32 + (64 - mv) * p1[k] as i32, 6 + post).clamp(0, 255) as u8
                        };
                    }
                }
            }
        }
        if self.b.motion_mode == MOTION_OBMC {
            self.obmc_u8(plane, w, h);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn block_inter_u8(&mut self, rf: usize, refp: &Picture, l: usize, plane: usize, x: usize, y: usize, w: usize, h: usize, mv: Mv, filt: [u8; 2], r0: u32, r1: u32) {
        if !refp.is_u8() {
            // Mixed 8-bit superres reference -> decode from `refp.planes` (`u16`) into `pred16[l]`.
            let (ssx, ssy) = self.sub_of(plane);
            let rp = &refp.planes[plane];
            let last_x = ((refp.width + ssx) >> ssx) as i32 - 1;
            let last_y = ((refp.height + ssy) >> ssy) as i32 - 1;
            let (fw, fh) = (self.h.width as i64, self.h.height as i64);
            let x_scale = (((refp.width as i64) << 14) + fw / 2) / fw;
            let y_scale = (((refp.height as i64) << 14) + fh / 2) / fh;
            let fx = &SUBPEL_FILTERS[filter_idx(filt[1], w)];
            let fy = &SUBPEL_FILTERS[filter_idx(filt[0], h)];
            let ox = ((x as i64) << 4) + ((2 * mv[1]) >> ssx) as i64 + 8;
            let oy = ((y as i64) << 4) + ((2 * mv[0]) >> ssy) as i64 + 8;
            let sx = round2s(ox * x_scale - (8 << 14), 8) + 32;
            let sy = round2s(oy * y_scale - (8 << 14), 8) + 32;
            let (xs, ys) = (round2s(x_scale, 4), round2s(y_scale, 4));
            let ih = ((((h - 1) as i64 * ys + 1023) >> 10) + 8) as usize;
            let (tmp, out) = (&mut self.tmp, &mut self.pred16[l]);
            for r in 0..ih {
                let yy = ((sy >> 10) as i32 + r as i32 - 3).clamp(0, last_y) as usize;
                let src = &rp.data[yy * rp.stride..];
                for c in 0..w {
                    let p = sx + xs * c as i64;
                    let f = &fx[((p >> 6) & 15) as usize];
                    let base = (p >> 10) as i32 - 3;
                    let s: i32 = (0..8).map(|k| f[k] as i32 * src[(base + k as i32).clamp(0, last_x) as usize] as i32).sum();
                    tmp[r * w + c] = round2(s, r0) as i16;
                }
            }
            for r in 0..h {
                let p = (sy & 1023) + ys * r as i64;
                let f = &fy[((p >> 6) & 15) as usize];
                let base = (p >> 10) as usize;
                for c in 0..w {
                    let s: i32 = (0..8).map(|k| f[k] as i32 * tmp[(base + k) * w + c] as i32).sum();
                    out[r * w + c] = round2(s, r1) as i16;
                }
            }
            return;
        }
        let (_ssx, ssy) = self.sub_of(plane);
        let last_y = ((refp.height + ssy) >> ssy) as i32 - 1;
        let max_row = if refp.width == self.h.width as usize && refp.height == self.h.height as usize {
            let py = y as i32 * 16 + ((2 * mv[0]) >> ssy);
            let iy = py >> 4;
            (iy + h as i32 - 1 + if (py & 15) == 0 { 0 } else { 4 }).clamp(0, last_y) as usize
        } else {
            let (fw, fh) = (self.h.width as i64, self.h.height as i64);
            let x_scale = (((refp.width as i64) << 14) + fw / 2) / fw;
            let y_scale = (((refp.height as i64) << 14) + fh / 2) / fh;
            if x_scale == 1 << 14 && y_scale == 1 << 14 {
                let py = y as i32 * 16 + ((2 * mv[0]) >> ssy);
                let iy = py >> 4;
                (iy + h as i32 - 1 + if (py & 15) == 0 { 0 } else { 4 }).clamp(0, last_y) as usize
            } else {
                let oy = ((y as i64) << 4) + ((2 * mv[0]) >> ssy) as i64 + 8;
                let sy = round2s(oy * y_scale - (8 << 14), 8) + 32;
                let ys = round2s(y_scale, 4);
                let ih = ((((h - 1) as i64 * ys + 1023) >> 10) + 8) as usize;
                ((sy >> 10) as i32 + ih as i32 - 4).clamp(0, last_y) as usize
            }
        };
        let ready_rows = self.wait_ref_y(rf, refp, plane, max_row);
        // SAFETY: `wait_ref_y` synchronized all rows `<= max_row < ready_rows`.
        let rdata = unsafe { refp.planes8[plane].prefix(ready_rows) };
        let rstride = refp.planes8[plane].stride;
        self.block_inter_u8_slice(rdata, rstride, (refp.width, refp.height), l, plane, x, y, w, h, mv, filt, r1);
    }

    #[allow(clippy::too_many_arguments)]
    fn block_inter_u8_slice(&mut self, rdata: &[u8], rstride: usize, (ref_w, ref_h): (usize, usize), l: usize, plane: usize, x: usize, y: usize, w: usize, h: usize, mv: Mv, filt: [u8; 2], r1: u32) {
        let (ssx, ssy) = self.sub_of(plane);
        let last_x = ((ref_w + ssx) >> ssx) as i32 - 1;
        let last_y = ((ref_h + ssy) >> ssy) as i32 - 1;
        let has_avx2 = self.has_avx2;
        let (tmp, out) = (&mut self.tmp, &mut self.pred16[l]);
        if ref_w == self.h.width as usize && ref_h == self.h.height as usize {
            let px = x as i32 * 16 + ((2 * mv[1]) >> ssx);
            let py = y as i32 * 16 + ((2 * mv[0]) >> ssy);
            let (ix, iy) = (px >> 4, py >> 4);
            let (hx, hy) = ((px & 15) as usize, (py & 15) as usize);
            av1_unscaled_u8_to_i16(rdata, rstride, last_x, last_y, out, tmp, ix, iy, hx, hy, w, h, filt, r1, has_avx2);
            return;
        }
        let (fw, fh) = (self.h.width as i64, self.h.height as i64);
        let x_scale = (((ref_w as i64) << 14) + fw / 2) / fw;
        let y_scale = (((ref_h as i64) << 14) + fh / 2) / fh;
        if x_scale == 1 << 14 && y_scale == 1 << 14 {
            let px = x as i32 * 16 + ((2 * mv[1]) >> ssx);
            let py = y as i32 * 16 + ((2 * mv[0]) >> ssy);
            let (ix, iy) = (px >> 4, py >> 4);
            let (hx, hy) = ((px & 15) as usize, (py & 15) as usize);
            av1_unscaled_u8_to_i16(rdata, rstride, last_x, last_y, out, tmp, ix, iy, hx, hy, w, h, filt, r1, has_avx2);
            return;
        }
        let fx = &SUBPEL_FILTERS[filter_idx(filt[1], w)];
        let fy = &SUBPEL_FILTERS[filter_idx(filt[0], h)];
        let ox = ((x as i64) << 4) + ((2 * mv[1]) >> ssx) as i64 + 8;
        let oy = ((y as i64) << 4) + ((2 * mv[0]) >> ssy) as i64 + 8;
        let sx = round2s(ox * x_scale - (8 << 14), 8) + 32;
        let sy = round2s(oy * y_scale - (8 << 14), 8) + 32;
        let (xs, ys) = (round2s(x_scale, 4), round2s(y_scale, 4));
        let ih = ((((h - 1) as i64 * ys + 1023) >> 10) + 8) as usize;
        for r in 0..ih {
            let yy = ((sy >> 10) as i32 + r as i32 - 3).clamp(0, last_y) as usize;
            let src = &rdata[yy * rstride..];
            for c in 0..w {
                let p = sx + xs * c as i64;
                let f = &fx[((p >> 6) & 15) as usize];
                let base = (p >> 10) as i32 - 3;
                let s: i32 = (0..8).map(|k| f[k] as i32 * src[(base + k as i32).clamp(0, last_x) as usize] as i32).sum();
                tmp[r * w + c] = round2(s, 3) as i16;
            }
        }
        for r in 0..h {
            let p = (sy & 1023) + ys * r as i64;
            let f = &fy[((p >> 6) & 15) as usize];
            let base = (p >> 10) as usize;
            for c in 0..w {
                let s: i32 = (0..8).map(|k| f[k] as i32 * tmp[(base + k) * w + c] as i32).sum();
                out[r * w + c] = round2(s, r1) as i16;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn block_warp_u8(&mut self, rf: usize, refp: &Picture, l: usize, plane: usize, x: usize, y: usize, w: usize, h: usize, p: &[i32; 6], s: &[i32; 4], r0: u32, r1: u32) {
        let (ssx, ssy) = self.sub_of(plane);
        let last_x = ((refp.width + ssx) >> ssx) as i32 - 1;
        let last_y = ((refp.height + ssy) >> ssy) as i32 - 1;
        let [alpha, beta, gamma, delta] = *s;
        if !refp.is_u8() {
            let rp = &refp.planes[plane];
            let out = &mut self.pred16[l];
            let mut tmp = [0i32; 15 * 8];
            for i8 in 0..h.div_ceil(8) {
                for j8 in 0..w.div_ceil(8) {
                    let src_x = ((x + j8 * 8 + 4) << ssx) as i64;
                    let src_y = ((y + i8 * 8 + 4) << ssy) as i64;
                    let dst_x = p[2] as i64 * src_x + p[3] as i64 * src_y + p[0] as i64;
                    let dst_y = p[4] as i64 * src_x + p[5] as i64 * src_y + p[1] as i64;
                    let (x4, y4) = (dst_x >> ssx, dst_y >> ssy);
                    let (ix4, iy4) = ((x4 >> 16) as i32, (y4 >> 16) as i32);
                    let sx4 = (((x4 & 0xffff) as i32) - 4 * alpha - 4 * beta) & !63;
                    let sy4 = (((y4 & 0xffff) as i32) - 4 * gamma - 4 * delta) & !63;
                    for k in -7i32..8 {
                        let iy = (iy4 + k).clamp(0, last_y) as usize;
                        let src = &rp.data[iy * rp.stride..];
                        let mut sx = sx4 + beta * (k + 4);
                        for li in -4i32..4 {
                            let f = &WARPED_FILTERS[(((sx + 512) >> 10) + 64) as usize];
                            let ix = ix4 + li - 3;
                            let v: i32 = (0..8).map(|m| f[m] as i32 * src[(ix + m as i32).clamp(0, last_x) as usize] as i32).sum();
                            tmp[((k + 7) * 8 + li + 4) as usize] = round2(v, r0);
                            sx += alpha;
                        }
                    }
                    for k in -4i32..4.min(h as i32 - i8 as i32 * 8 - 4) {
                        let mut sy = sy4 + delta * (k + 4);
                        for li in -4i32..4.min(w as i32 - j8 as i32 * 8 - 4) {
                            let f = &WARPED_FILTERS[(((sy + 512) >> 10) + 64) as usize];
                            let v: i32 = (0..8).map(|m| f[m] as i32 * tmp[((k + m as i32 + 4) * 8 + li + 4) as usize]).sum();
                            out[(i8 * 8 + (k + 4) as usize) * w + j8 * 8 + (li + 4) as usize] = round2(v, r1) as i16;
                            sy += gamma;
                        }
                    }
                }
            }
            return;
        }
        // Compute max required row across the 8x8 warp subblocks once.
        let mut max_row = 0usize;
        for i8 in 0..h.div_ceil(8) {
            for j8 in 0..w.div_ceil(8) {
                let src_x = ((x + j8 * 8 + 4) << ssx) as i64;
                let src_y = ((y + i8 * 8 + 4) << ssy) as i64;
                let dst_y = p[4] as i64 * src_x + p[5] as i64 * src_y + p[1] as i64;
                let iy4 = ((dst_y >> ssy) >> 16) as i32;
                max_row = max_row.max((iy4 + 7).clamp(0, last_y) as usize);
            }
        }
        let ready_rows = self.wait_ref_y(rf, refp, plane, max_row);
        // SAFETY: `wait_ref_y` synchronized all rows `<= max_row < ready_rows`.
        let rdata = unsafe { refp.planes8[plane].prefix(ready_rows) };
        let rstride = refp.planes8[plane].stride;
        let out = &mut self.pred16[l];
        let mut tmp = [0i16; 15 * 8];
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = self.has_avx2;
        for i8 in 0..h.div_ceil(8) {
            for j8 in 0..w.div_ceil(8) {
                let src_x = ((x + j8 * 8 + 4) << ssx) as i64;
                let src_y = ((y + i8 * 8 + 4) << ssy) as i64;
                let dst_x = p[2] as i64 * src_x + p[3] as i64 * src_y + p[0] as i64;
                let dst_y = p[4] as i64 * src_x + p[5] as i64 * src_y + p[1] as i64;
                let (x4, y4) = (dst_x >> ssx, dst_y >> ssy);
                let (ix4, iy4) = ((x4 >> 16) as i32, (y4 >> 16) as i32);
                let sx4 = (((x4 & 0xffff) as i32) - 4 * alpha - 4 * beta) & !63;
                let sy4 = (((y4 & 0xffff) as i32) - 4 * gamma - 4 * delta) & !63;
                let inside_x = ix4 - 7 >= 0 && ix4 + 7 <= last_x;
                #[cfg(target_arch = "x86_64")]
                if has_avx2 && (i8 + 1) * 8 <= h && (j8 + 1) * 8 <= w {
                    let mut padded = [[0u8; 15]; 15];
                    let rows: [&[u8; 15]; 15] = if inside_x {
                        std::array::from_fn(|k| {
                            let at = (iy4 + k as i32 - 7).clamp(0, last_y) as usize * rstride + (ix4 - 7) as usize;
                            rdata[at..at + 15].try_into().expect("15 samples")
                        })
                    } else {
                        for (k, row) in padded.iter_mut().enumerate() {
                            let src = &rdata[(iy4 + k as i32 - 7).clamp(0, last_y) as usize * rstride..];
                            for (m, d) in row.iter_mut().enumerate() {
                                *d = src[(ix4 + m as i32 - 7).clamp(0, last_x) as usize];
                            }
                        }
                        std::array::from_fn(|k| &padded[k])
                    };
                    // SAFETY: AVX2 was detected.
                    unsafe { warp_8x8_avx2(&rows, (sx4, sy4), s, (r0, r1), &mut out[i8 * 8 * w + j8 * 8..], w) };
                    continue;
                }
                for k in -7i32..8 {
                    let iy = (iy4 + k).clamp(0, last_y) as usize;
                    let src = &rdata[iy * rstride..];
                    let mut sx = sx4 + beta * (k + 4);
                    let tbase = (k + 7) as usize * 8;
                    if inside_x {
                        for li in -4i32..4 {
                            let f = &WARPED_FILTERS[(((sx + 512) >> 10) + 64) as usize];
                            let ix = (ix4 + li - 3) as usize;
                            let v = f[0] as i32 * src[ix] as i32
                                + f[1] as i32 * src[ix + 1] as i32
                                + f[2] as i32 * src[ix + 2] as i32
                                + f[3] as i32 * src[ix + 3] as i32
                                + f[4] as i32 * src[ix + 4] as i32
                                + f[5] as i32 * src[ix + 5] as i32
                                + f[6] as i32 * src[ix + 6] as i32
                                + f[7] as i32 * src[ix + 7] as i32;
                            tmp[tbase + (li + 4) as usize] = round2(v, r0) as i16;
                            sx += alpha;
                        }
                    } else {
                        for li in -4i32..4 {
                            let f = &WARPED_FILTERS[(((sx + 512) >> 10) + 64) as usize];
                            let ix = ix4 + li - 3;
                            let v: i32 = (0..8).map(|m| f[m] as i32 * src[(ix + m as i32).clamp(0, last_x) as usize] as i32).sum();
                            tmp[tbase + (li + 4) as usize] = round2(v, r0) as i16;
                            sx += alpha;
                        }
                    }
                }
                let k_end = 4.min(h as i32 - i8 as i32 * 8 - 4);
                let l_end = 4.min(w as i32 - j8 as i32 * 8 - 4);
                for k in -4i32..k_end {
                    let mut sy = sy4 + delta * (k + 4);
                    let orow = (i8 * 8 + (k + 4) as usize) * w + j8 * 8;
                    for li in -4i32..l_end {
                        let f = &WARPED_FILTERS[(((sy + 512) >> 10) + 64) as usize];
                        let col = (li + 4) as usize;
                        let r0_idx = (k + 4) as usize;
                        let v = f[0] as i32 * tmp[r0_idx * 8 + col] as i32
                            + f[1] as i32 * tmp[(r0_idx + 1) * 8 + col] as i32
                            + f[2] as i32 * tmp[(r0_idx + 2) * 8 + col] as i32
                            + f[3] as i32 * tmp[(r0_idx + 3) * 8 + col] as i32
                            + f[4] as i32 * tmp[(r0_idx + 4) * 8 + col] as i32
                            + f[5] as i32 * tmp[(r0_idx + 5) * 8 + col] as i32
                            + f[6] as i32 * tmp[(r0_idx + 6) * 8 + col] as i32
                            + f[7] as i32 * tmp[(r0_idx + 7) * 8 + col] as i32;
                        out[orow + col] = round2(v, r1) as i16;
                        sy += gamma;
                    }
                }
            }
        }
    }

    fn obmc_u8(&mut self, plane: usize, w: usize, h: usize) {
        let (ssx, ssy) = self.sub_of(plane);
        let (row, col, bs) = (self.b.row, self.b.col, self.b.size);
        if self.b.avail_u && plane_block(bs, ssx, ssy) >= BLOCK_8X8 {
            let limit = (MI_W_LOG2[bs] as usize).min(4);
            let (mut n, mut x4) = (0, col);
            while n < limit && x4 < self.h.mi_cols.min(col + self.b.bw4) {
                let cm = self.mi_at(row - 1, x4 | 1);
                let step = (NUM_4X4_W[cm.size() as usize] as usize).clamp(2, 16);
                if cm.ref_frame[0] > 0 {
                    n += 1;
                    let (pw, ph) = (w.min((step * 4) >> ssx), (h >> 1).min(32 >> ssy));
                    self.predict_overlap_u8(plane, &cm, x4, row, pw, ph, false);
                }
                x4 += step;
            }
        }
        if self.b.avail_l {
            let limit = (MI_H_LOG2[bs] as usize).min(4);
            let (mut n, mut y4) = (0, row);
            while n < limit && y4 < self.h.mi_rows.min(row + self.b.bh4) {
                let cm = self.mi_at(y4 | 1, col - 1);
                let step = (NUM_4X4_H[cm.size() as usize] as usize).clamp(2, 16);
                if cm.ref_frame[0] > 0 {
                    n += 1;
                    let (pw, ph) = ((w >> 1).min(32 >> ssx), h.min((step * 4) >> ssy));
                    self.predict_overlap_u8(plane, &cm, col, y4, pw, ph, true);
                }
                y4 += step;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_overlap_u8(&mut self, plane: usize, cm: &Mi, x4: usize, y4: usize, pw: usize, ph: usize, left: bool) {
        let (ssx, ssy) = self.sub_of(plane);
        let (px, py) = ((x4 * 4) >> ssx, (y4 * 4) >> ssy);
        let rf = cm.ref_frame[0] as usize;
        let Some(refp_ptr) = self.refs[rf].as_deref().map(|r| r as *const Picture) else { return };
        let (r0, r1) = self.rounding(false);
        // SAFETY: `self.refs[rf]` is immutable during `block_inter_u8`.
        let refp = unsafe { &*refp_ptr };
        self.block_inter_u8(rf, refp, 0, plane, px, py, pw, ph, cm.mv(0), cm.interp(), r0, r1);
        let mask = obmc_mask(if left { pw } else { ph });
        let (x0, y0) = self.pix_org(plane);
        let (px, py) = (px - x0, py - y0);
        let dst = &mut self.planes8[plane];
        for i in 0..ph {
            let drow = &mut dst.data[(py + i) * dst.stride + px..];
            let prow = &self.pred16[0][i * pw..];
            if left {
                for j in 0..pw {
                    let o = (prow[j] as i32).clamp(0, 255);
                    let m = mask[j] as i32;
                    drow[j] = round2(m * drow[j] as i32 + (64 - m) * o, 6) as u8;
                }
            } else {
                let m = mask[i] as i32;
                let im = 64 - m;
                for j in 0..pw {
                    let o = (prow[j] as i32).clamp(0, 255);
                    drow[j] = round2(m * drow[j] as i32 + im * o, 6) as u8;
                }
            }
        }
    }

    fn rounding(&self, compound: bool) -> (u32, u32) {
        let r0 = if self.bd == 12 { 5 } else { 3 };
        let r1 = if compound {
            7
        } else if self.bd == 12 {
            9
        } else {
            11
        };
        (r0, r1)
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_inter(&mut self, plane: usize, x: usize, y: usize, w: usize, h: usize, cr: usize, cc: usize) {
        let m = self.mi_at(cr, cc);
        let compound = m.ref_frame[1] > 0;
        let (r0, r1) = self.rounding(compound);
        let mode = self.b.y_mode;
        let (x0, y0) = self.pix_org(plane);
        let (dx, dy) = (x - x0, y - y0);
        let ii = self.b.interintra;
        let intrabc = m.is_inter() && m.ref_frame[0] == 0;
        let has_avx2 = self.has_avx2;

        // Direct integer-MV uni-pred fast path: copy directly from reference plane to destination,
        // skipping `pred[0]` (64 KB) + clamp + store completely!
        if !compound && !ii && !intrabc && self.b.motion_mode != MOTION_LOCALWARP {
            let rf = m.ref_frame[0] as usize;
            let is_global_warp = (mode == GLOBALMV || mode == GLOBAL_GLOBALMV) && self.h.gm_type[rf] > GM_TRANSLATION && !self.is_scaled(rf as i8);
            if !is_global_warp {
                if let Some(refp) = self.refs[rf].as_deref() {
                    if !refp.is_u8() {
                        let (ssx, ssy) = self.sub_of(plane);
                        let (fw, fh) = (self.h.width as i64, self.h.height as i64);
                        let x_scale = (((refp.width as i64) << 14) + fw / 2) / fw;
                        let y_scale = (((refp.height as i64) << 14) + fh / 2) / fh;
                        if x_scale == 1 << 14 && y_scale == 1 << 14 {
                            let mv0 = m.mv(0);
                            let px = x as i32 * 16 + ((2 * mv0[1]) >> ssx);
                            let py = y as i32 * 16 + ((2 * mv0[0]) >> ssy);
                            if (px & 15) == 0 && (py & 15) == 0 && 14 == r0 + r1 {
                                let (ix, iy) = (px >> 4, py >> 4);
                                let last_x = ((refp.width + ssx) >> ssx) as i32 - 1;
                                let last_y = ((refp.height + ssy) >> ssy) as i32 - 1;
                                let rp = &refp.planes[plane];
                                let dst = &mut self.planes[plane];
                                let dstride = dst.stride;
                                if ix >= 0 && iy >= 0 && ix + w as i32 - 1 <= last_x && iy + h as i32 - 1 <= last_y {
                                    let (ux, uy) = (ix as usize, iy as usize);
                                    for r in 0..h {
                                        let srow = &rp.data[(uy + r) * rp.stride + ux..(uy + r) * rp.stride + ux + w];
                                        dst.data[(dy + r) * dstride + dx..(dy + r) * dstride + dx + w].copy_from_slice(srow);
                                    }
                                } else {
                                    for r in 0..h {
                                        let yy = (iy + r as i32).clamp(0, last_y) as usize;
                                        let srow = &rp.data[yy * rp.stride..];
                                        let drow = &mut dst.data[(dy + r) * dstride + dx..(dy + r) * dstride + dx + w];
                                        for c in 0..w {
                                            drow[c] = srow[(ix + c as i32).clamp(0, last_x) as usize];
                                        }
                                    }
                                }
                                if self.b.motion_mode == MOTION_OBMC {
                                    self.obmc(plane, w, h);
                                }
                                return;
                            }
                        }
                    }
                }
            }
        }

        // intra block copy (RefFrame INTRA_FRAME of an inter block): the current frame, which the
        // frame's filters never touch, so it is predicted from the plane being decoded
        for l in 0..1 + compound as usize {
            if intrabc {
                // frames with intra block copy decode their tiles into the frame itself
                debug_assert_eq!(self.org, [0, 0], "intra block copy in a tile worker");
                let cur = std::mem::replace(&mut self.planes[plane], Plane::new(0, 0));
                let (w_, h_) = (self.h.upscaled_width as usize, self.h.height as usize);
                self.block_inter(&cur, (w_, h_), l, plane, x, y, w, h, m.mv(l), m.interp(), r0, r1);
                self.planes[plane] = cur;
                continue;
            }
            let rf = m.ref_frame[l] as usize;
            let Some(refp_ptr) = self.refs[rf].as_deref().map(|r| r as *const Picture) else { continue };
            let warp = if w < 8 || h < 8 || self.h.force_integer_mv {
                None
            } else if self.b.motion_mode == MOTION_LOCALWARP && self.b.local_valid {
                setup_shear(&self.b.local_warp).map(|s| (self.b.local_warp, s))
            } else if (mode == GLOBALMV || mode == GLOBAL_GLOBALMV) && self.h.gm_type[rf] > GM_TRANSLATION && !self.is_scaled(rf as i8) {
                self.gm_shear[rf].map(|s| (self.h.gm_params[rf], s))
            } else {
                None
            };
            // SAFETY: `self.refs[rf]` is an immutable `Arc<Picture>` that is never mutated or dropped during `block_warp`/`block_inter`.
            let refp = unsafe { &*refp_ptr };
            if refp.is_u8() {
                // Rare mixed case: superres 8-bit frame referencing a non-superres `u8` picture.
                let wide = refp.to_u16_planes();
                match warp {
                    Some((p, s)) => self.block_warp_plane(&wide[plane], (refp.width, refp.height), l, plane, x, y, w, h, &p, &s, r0, r1),
                    None => self.block_inter(&wide[plane], (refp.width, refp.height), l, plane, x, y, w, h, m.mv(l), m.interp(), r0, r1),
                }
            } else {
                match warp {
                    Some((p, s)) => self.block_warp(refp, l, plane, x, y, w, h, &p, &s, r0, r1),
                    None => self.block_inter(&refp.planes[plane], (refp.width, refp.height), l, plane, x, y, w, h, m.mv(l), m.interp(), r0, r1),
                }
            }
        }
        let (ssx, ssy) = self.sub_of(plane);
        let bs = self.b.size;
        let bw = 4usize << MI_W_LOG2[bs];
        let ct = self.b.compound_type;
        let post = if compound { 14 - r0 - r1 } else { 0 };
        let max = (1i32 << self.bd) - 1;
        let (fw, bw_) = if compound && ct == COMPOUND_DISTANCE { self.dist_weights(&m) } else { (0, 0) };
        if ct == COMPOUND_WEDGE && plane == 0 && (compound || ii) {
            wedge_mask(bs, self.b.wedge_sign, self.b.wedge_index, &mut self.mask);
        } else if ct == COMPOUND_DIFFWTD && plane == 0 && compound {
            let sh = self.bd - 8 + post;
            let inv = self.b.mask_type == 1;
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w * h >= 8 {
                // SAFETY: AVX2 checked once per frame; slices have length `>= w * h`.
                unsafe { av1_diffwtd_mask_avx2(&self.pred[0], &self.pred[1], &mut self.mask, w * h, sh, inv) };
            } else {
                for i in 0..w * h {
                    let d = round2((self.pred[0][i] - self.pred[1][i]).abs(), sh);
                    let v = (38 + d / 16).clamp(0, 64) as u8;
                    self.mask[i] = if inv { 64 - v } else { v };
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for i in 0..w * h {
                let d = round2((self.pred[0][i] - self.pred[1][i]).abs(), sh);
                let v = (38 + d / 16).clamp(0, 64) as u8;
                self.mask[i] = if inv { 64 - v } else { v };
            }
        } else if ct == COMPOUND_INTRA && ii {
            let scale = 128 / w.max(h);
            let mode = self.b.ii_mode;
            for i in 0..h {
                for j in 0..w {
                    self.mask[i * w + j] = match mode {
                        1 => II_WEIGHTS_1D[i * scale],
                        2 => II_WEIGHTS_1D[j * scale],
                        3 => II_WEIGHTS_1D[i.min(j) * scale],
                        _ => 32,
                    };
                }
            }
        }
        let (p0, p1) = (&self.pred[0], &self.pred[1]);
        let (x, y) = (dx, dy);
        let dst = &mut self.planes[plane];
        let stride = dst.stride;
        if !compound && !ii {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 4 {
                // SAFETY: AVX2 checked once per frame; bounds guaranteed by frame allocation.
                unsafe { av1_store_clamp_avx2(p0, &mut dst.data[y * stride + x..], stride, w, h, max) };
            } else {
                for i in 0..h {
                    let d = &mut dst.data[(y + i) * stride + x..][..w];
                    for (o, &v) in d.iter_mut().zip(&p0[i * w..(i + 1) * w]) {
                        *o = v.clamp(0, max) as u16;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for i in 0..h {
                let d = &mut dst.data[(y + i) * stride + x..][..w];
                for (o, &v) in d.iter_mut().zip(&p0[i * w..(i + 1) * w]) {
                    *o = v.clamp(0, max) as u16;
                }
            }
        } else if compound && ct == COMPOUND_AVERAGE {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 4 {
                // SAFETY: AVX2 checked once per frame; bounds guaranteed.
                unsafe { av1_compound_avg_avx2(p0, p1, &mut dst.data[y * stride + x..], stride, w, h, 1 + post, max) };
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let k = i * w + j;
                        dst.data[(y + i) * stride + x + j] = round2(p0[k] + p1[k], 1 + post).clamp(0, max) as u16;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            if cfg!(target_arch = "aarch64") && w >= 4 {
                #[cfg(target_arch = "aarch64")]
                super::neon::weighted_average_wide(p0, p1, &mut dst.data[y * stride + x..], stride, w, h, (1, 1), 1 + post, max);
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let k = i * w + j;
                        dst.data[(y + i) * stride + x + j] = round2(p0[k] + p1[k], 1 + post).clamp(0, max) as u16;
                    }
                }
            }
        } else if compound && ct == COMPOUND_DISTANCE {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 4 {
                // SAFETY: AVX2 checked once per frame; bounds guaranteed.
                unsafe { av1_compound_dist_avx2(p0, p1, &mut dst.data[y * stride + x..], stride, w, h, fw, bw_, 4 + post, max) };
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let k = i * w + j;
                        dst.data[(y + i) * stride + x + j] = round2(fw * p0[k] + bw_ * p1[k], 4 + post).clamp(0, max) as u16;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            if cfg!(target_arch = "aarch64") && w >= 4 {
                #[cfg(target_arch = "aarch64")]
                super::neon::weighted_average_wide(p0, p1, &mut dst.data[y * stride + x..], stride, w, h, (fw, bw_), 4 + post, max);
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let k = i * w + j;
                        dst.data[(y + i) * stride + x + j] = round2(fw * p0[k] + bw_ * p1[k], 4 + post).clamp(0, max) as u16;
                    }
                }
            }
        } else {
            // mask_blend
            let full = (ssx == 0 && ssy == 0) || (ii && !self.b.wedge_ii);
            let ms = if ii && !self.b.wedge_ii { w } else { bw };
            let mk = &self.mask;
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && !ii && full && w >= 8 {
                // SAFETY: AVX2 checked once per frame; full-res compound mask blend.
                unsafe { av1_mask_blend_full_avx2(p0, p1, mk, ms, &mut dst.data[y * stride + x..], stride, w, h, 6 + post, max) };
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let mv = if full {
                            mk[i * ms + j] as i32
                        } else if ssy == 0 {
                            round2(mk[i * ms + 2 * j] as i32 + mk[i * ms + 2 * j + 1] as i32, 1)
                        } else if ssx == 0 {
                            round2(mk[2 * i * ms + j] as i32 + mk[(2 * i + 1) * ms + j] as i32, 1)
                        } else {
                            let (a, b) = (2 * i * ms + 2 * j, (2 * i + 1) * ms + 2 * j);
                            round2(mk[a] as i32 + mk[a + 1] as i32 + mk[b] as i32 + mk[b + 1] as i32, 2)
                        };
                        let k = i * w + j;
                        let o = &mut dst.data[(y + i) * stride + x + j];
                        *o = if ii {
                            round2(mv * *o as i32 + (64 - mv) * p0[k].clamp(0, max), 6) as u16
                        } else {
                            round2(mv * p0[k] + (64 - mv) * p1[k], 6 + post).clamp(0, max) as u16
                        };
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            if cfg!(target_arch = "aarch64") && !ii && full && w >= 8 {
                #[cfg(target_arch = "aarch64")]
                super::neon::mask_blend_wide(p0, p1, mk, ms, &mut dst.data[y * stride + x..], stride, w, h, 6 + post, max);
            } else {
                for i in 0..h {
                    for j in 0..w {
                        let mv = if full {
                            mk[i * ms + j] as i32
                        } else if ssy == 0 {
                            round2(mk[i * ms + 2 * j] as i32 + mk[i * ms + 2 * j + 1] as i32, 1)
                        } else if ssx == 0 {
                            round2(mk[2 * i * ms + j] as i32 + mk[(2 * i + 1) * ms + j] as i32, 1)
                        } else {
                            let (a, b) = (2 * i * ms + 2 * j, (2 * i + 1) * ms + 2 * j);
                            round2(mk[a] as i32 + mk[a + 1] as i32 + mk[b] as i32 + mk[b + 1] as i32, 2)
                        };
                        let k = i * w + j;
                        let o = &mut dst.data[(y + i) * stride + x + j];
                        *o = if ii {
                            round2(mv * *o as i32 + (64 - mv) * p0[k].clamp(0, max), 6) as u16
                        } else {
                            round2(mv * p0[k] + (64 - mv) * p1[k], 6 + post).clamp(0, max) as u16
                        };
                    }
                }
            }
        }
        if self.b.motion_mode == MOTION_OBMC {
            self.obmc(plane, w, h);
        }
    }

    /// distance_weights: FwdWeight and BckWeight.
    fn dist_weights(&self, m: &Mi) -> (i32, i32) {
        let d = |l: usize| rel_dist(&self.seq, self.h.order_hints[m.ref_frame[l] as usize], self.h.order_hint).abs().clamp(0, 31);
        let (d0, d1) = (d(1), d(0));
        let order = (d0 <= d1) as usize;
        if d0 == 0 || d1 == 0 {
            return (QUANT_DIST_LOOKUP[3][order], QUANT_DIST_LOOKUP[3][1 - order]);
        }
        let mut i = 0;
        while i < 3 {
            let (c0, c1) = (QUANT_DIST_WEIGHT[i][order], QUANT_DIST_WEIGHT[i][1 - order]);
            if (d0 > d1 && d0 * c0 < d1 * c1) || (d0 <= d1 && d0 * c0 > d1 * c1) {
                break;
            }
            i += 1;
        }
        (QUANT_DIST_LOOKUP[i][order], QUANT_DIST_LOOKUP[i][1 - order])
    }

    /// motion_vector_scaling and block_inter_prediction into `pred[l]` (stride `w`).
    #[allow(clippy::too_many_arguments)]
    fn block_inter(&mut self, rp: &Plane, (ref_w, ref_h): (usize, usize), l: usize, plane: usize, x: usize, y: usize, w: usize, h: usize, mv: Mv, filt: [u8; 2], r0: u32, r1: u32) {
        let (ssx, ssy) = self.sub_of(plane);
        let last_x = ((ref_w + ssx) >> ssx) as i32 - 1;
        let last_y = ((ref_h + ssy) >> ssy) as i32 - 1;
        let (fw, fh) = (self.h.width as i64, self.h.height as i64);
        let x_scale = (((ref_w as i64) << 14) + fw / 2) / fw;
        let y_scale = (((ref_h as i64) << 14) + fh / 2) / fh;
        let fx = &SUBPEL_FILTERS[filter_idx(filt[1], w)];
        let fy = &SUBPEL_FILTERS[filter_idx(filt[0], h)];
        let has_avx2 = self.has_avx2;
        let (tmp, out) = (&mut self.tmp, &mut self.pred[l]);
        if x_scale == 1 << 14 && y_scale == 1 << 14 {
            let px = x as i32 * 16 + ((2 * mv[1]) >> ssx);
            let py = y as i32 * 16 + ((2 * mv[0]) >> ssy);
            let (ix, iy) = (px >> 4, py >> 4);
            let (hf, vf) = (&fx[(px & 15) as usize], &fy[(py & 15) as usize]);
            let (hcopy, vcopy) = (px & 15 == 0, py & 15 == 0);

            // Fast path for integer motion vectors: direct u16 -> i32 shift without `line` or `tmp`.
            if hcopy && vcopy && 14 >= r0 + r1 {
                let sh = 14 - r0 - r1;
                let inside_cp = ix >= 0 && iy >= 0 && ix + w as i32 - 1 <= last_x && iy + h as i32 - 1 <= last_y;
                if inside_cp {
                    let (ux, uy) = (ix as usize, iy as usize);
                    #[cfg(target_arch = "x86_64")]
                    if w >= 8 && has_avx2 {
                        // SAFETY: AVX2 checked once per frame; `inside_cp` guarantees bounds in `rp.data`.
                        unsafe { av1_copy_shift_avx2(&rp.data[uy * rp.stride + ux..], rp.stride, out, w, h, sh) };
                        return;
                    }
                    for r in 0..h {
                        let srow = &rp.data[(uy + r) * rp.stride + ux..][..w];
                        for (o, &v) in out[r * w..r * w + w].iter_mut().zip(srow) {
                            *o = (v as i32) << sh;
                        }
                    }
                } else {
                    for r in 0..h {
                        let yy = (iy + r as i32).clamp(0, last_y) as usize;
                        let srow = &rp.data[yy * rp.stride..];
                        let drow = &mut out[r * w..r * w + w];
                        for c in 0..w {
                            drow[c] = (srow[(ix + c as i32).clamp(0, last_x) as usize] as i32) << sh;
                        }
                    }
                }
                return;
            }

            let inside = ix - 3 >= 0 && ix + w as i32 + 4 <= last_x;
            let (r_start, r_end) = if vcopy { (3, h + 3) } else { (0, h + 7) };
            let use_avx2 = w >= 4 && has_avx2;

            let mut line_u16 = [0u16; 128 + 7];
            for r in r_start..r_end {
                let yy = (iy + r as i32 - 3).clamp(0, last_y) as usize;
                let src_row = &rp.data[yy * rp.stride..];
                let s_u16: &[u16] = if inside {
                    &src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]
                } else {
                    for (c, v) in line_u16[..w + 7].iter_mut().enumerate() {
                        *v = src_row[(ix - 3 + c as i32).clamp(0, last_x) as usize];
                    }
                    &line_u16[..w + 7]
                };
                let t = &mut tmp[r * w..(r + 1) * w];
                if hcopy {
                    let sh = 7 - r0;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 && w >= 8 {
                        // SAFETY: AVX2 checked once per frame; `s_u16.len() >= w + 3` and `t.len() == w`.
                        unsafe { av1_hcopy_row_avx2(&s_u16[3..w + 3], t, sh) };
                        continue;
                    }
                    for (o, &v) in t.iter_mut().zip(&s_u16[3..w + 3]) {
                        *o = ((v as i32) << sh) as i16;
                    }
                } else {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: AVX2 checked once per frame; `s_u16.len() >= w + 7` and `t.len() == w`.
                        unsafe { av1_horiz_row_avx2(s_u16, t, hf, r0) };
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if w >= 4 {
                        super::neon::horiz_row_u16(s_u16, t, hf, taps(hf), r0);
                        continue;
                    }
                    for (c, o) in t.iter_mut().enumerate() {
                        let s = hf[0] as i32 * s_u16[c] as i32
                            + hf[1] as i32 * s_u16[c + 1] as i32
                            + hf[2] as i32 * s_u16[c + 2] as i32
                            + hf[3] as i32 * s_u16[c + 3] as i32
                            + hf[4] as i32 * s_u16[c + 4] as i32
                            + hf[5] as i32 * s_u16[c + 5] as i32
                            + hf[6] as i32 * s_u16[c + 6] as i32
                            + hf[7] as i32 * s_u16[c + 7] as i32;
                        *o = round2(s, r0) as i16;
                    }
                }
            }
            if vcopy {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && w * h >= 8 {
                    // SAFETY: AVX2 checked once per frame; slices have length `w * h`.
                    unsafe { av1_vcopy_avx2(&tmp[3 * w..(h + 3) * w], &mut out[..w * h], r1) };
                    return;
                }
                for (o, &v) in out[..w * h].iter_mut().zip(&tmp[3 * w..(h + 3) * w]) {
                    *o = round2((v as i32) << 7, r1);
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: AVX2 checked once per frame; `tmp` has `(h + 7) * w` and `out` has `h * w`.
                    unsafe { av1_vert_block_avx2(tmp, out, w, h, vf, r1) };
                    return;
                }
                #[cfg(target_arch = "aarch64")]
                if w >= 4 {
                    super::neon::vert_i16(&tmp[..], &mut out[..], w, w, h, vf, taps(vf), r1);
                    return;
                }
                for r in 0..h {
                    for c in 0..w {
                        let s = vf[0] as i32 * tmp[r * w + c] as i32
                            + vf[1] as i32 * tmp[(r + 1) * w + c] as i32
                            + vf[2] as i32 * tmp[(r + 2) * w + c] as i32
                            + vf[3] as i32 * tmp[(r + 3) * w + c] as i32
                            + vf[4] as i32 * tmp[(r + 4) * w + c] as i32
                            + vf[5] as i32 * tmp[(r + 5) * w + c] as i32
                            + vf[6] as i32 * tmp[(r + 6) * w + c] as i32
                            + vf[7] as i32 * tmp[(r + 7) * w + c] as i32;
                        out[r * w + c] = round2(s, r1);
                    }
                }
            }
            return;
        }
        let ox = ((x as i64) << 4) + ((2 * mv[1]) >> ssx) as i64 + 8;
        let oy = ((y as i64) << 4) + ((2 * mv[0]) >> ssy) as i64 + 8;
        let sx = round2s(ox * x_scale - (8 << 14), 8) + 32;
        let sy = round2s(oy * y_scale - (8 << 14), 8) + 32;
        let (xs, ys) = (round2s(x_scale, 4), round2s(y_scale, 4));
        let ih = ((((h - 1) as i64 * ys + 1023) >> 10) + 8) as usize;
        for r in 0..ih {
            let yy = ((sy >> 10) as i32 + r as i32 - 3).clamp(0, last_y) as usize;
            let src = &rp.data[yy * rp.stride..];
            for c in 0..w {
                let p = sx + xs * c as i64;
                let f = &fx[((p >> 6) & 15) as usize];
                let base = (p >> 10) as i32 - 3;
                let s: i32 = (0..8).map(|k| f[k] as i32 * src[(base + k as i32).clamp(0, last_x) as usize] as i32).sum();
                tmp[r * w + c] = round2(s, r0) as i16;
            }
        }
        for r in 0..h {
            let p = (sy & 1023) + ys * r as i64;
            let f = &fy[((p >> 6) & 15) as usize];
            let base = (p >> 10) as usize;
            for c in 0..w {
                let s: i32 = (0..8).map(|k| f[k] as i32 * tmp[(base + k) * w + c] as i32).sum();
                out[r * w + c] = round2(s, r1);
            }
        }
    }

    /// block_warp over the 8x8 blocks of a prediction, into `pred[l]`.
    #[allow(clippy::too_many_arguments)]
    fn block_warp(&mut self, refp: &Picture, l: usize, plane: usize, x: usize, y: usize, w: usize, h: usize, p: &[i32; 6], s: &[i32; 4], r0: u32, r1: u32) {
        self.block_warp_plane(&refp.planes[plane], (refp.width, refp.height), l, plane, x, y, w, h, p, s, r0, r1);
    }

    #[allow(clippy::too_many_arguments)]
    fn block_warp_plane(&mut self, rp: &Plane, (ref_w, ref_h): (usize, usize), l: usize, plane: usize, x: usize, y: usize, w: usize, h: usize, p: &[i32; 6], s: &[i32; 4], r0: u32, r1: u32) {
        let (ssx, ssy) = self.sub_of(plane);
        let last_x = ((ref_w + ssx) >> ssx) as i32 - 1;
        let last_y = ((ref_h + ssy) >> ssy) as i32 - 1;
        let [alpha, beta, gamma, delta] = *s;
        let out = &mut self.pred[l];
        let mut tmp = [0i32; 15 * 8];
        for i8 in 0..h.div_ceil(8) {
            for j8 in 0..w.div_ceil(8) {
                let src_x = ((x + j8 * 8 + 4) << ssx) as i64;
                let src_y = ((y + i8 * 8 + 4) << ssy) as i64;
                let dst_x = p[2] as i64 * src_x + p[3] as i64 * src_y + p[0] as i64;
                let dst_y = p[4] as i64 * src_x + p[5] as i64 * src_y + p[1] as i64;
                let (x4, y4) = (dst_x >> ssx, dst_y >> ssy);
                let (ix4, iy4) = ((x4 >> 16) as i32, (y4 >> 16) as i32);
                let sx4 = (((x4 & 0xffff) as i32) - 4 * alpha - 4 * beta) & !63;
                let sy4 = (((y4 & 0xffff) as i32) - 4 * gamma - 4 * delta) & !63;
                for k in -7i32..8 {
                    let iy = (iy4 + k).clamp(0, last_y) as usize;
                    let src = &rp.data[iy * rp.stride..];
                    let mut sx = sx4 + beta * (k + 4);
                    for li in -4i32..4 {
                        let f = &WARPED_FILTERS[(((sx + 512) >> 10) + 64) as usize];
                        let ix = ix4 + li - 3;
                        let v: i32 = (0..8).map(|m| f[m] as i32 * src[(ix + m as i32).clamp(0, last_x) as usize] as i32).sum();
                        tmp[((k + 7) * 8 + li + 4) as usize] = round2(v, r0);
                        sx += alpha;
                    }
                }
                for k in -4i32..4.min(h as i32 - i8 as i32 * 8 - 4) {
                    let mut sy = sy4 + delta * (k + 4);
                    for li in -4i32..4.min(w as i32 - j8 as i32 * 8 - 4) {
                        let f = &WARPED_FILTERS[(((sy + 512) >> 10) + 64) as usize];
                        let v: i32 = (0..8).map(|m| f[m] as i32 * tmp[((k + m as i32 + 4) * 8 + li + 4) as usize]).sum();
                        out[(i8 * 8 + (k + 4) as usize) * w + j8 * 8 + (li + 4) as usize] = round2(v, r1);
                        sy += gamma;
                    }
                }
            }
        }
    }

    /// overlapped_motion_compensation.
    fn obmc(&mut self, plane: usize, w: usize, h: usize) {
        let (ssx, ssy) = self.sub_of(plane);
        let (row, col, bs) = (self.b.row, self.b.col, self.b.size);
        if self.b.avail_u && plane_block(bs, ssx, ssy) >= BLOCK_8X8 {
            let limit = (MI_W_LOG2[bs] as usize).min(4);
            let (mut n, mut x4) = (0, col);
            while n < limit && x4 < self.h.mi_cols.min(col + self.b.bw4) {
                let cm = self.mi_at(row - 1, x4 | 1);
                let step = (NUM_4X4_W[cm.size() as usize] as usize).clamp(2, 16);
                if cm.ref_frame[0] > 0 {
                    n += 1;
                    let (pw, ph) = (w.min((step * 4) >> ssx), (h >> 1).min(32 >> ssy));
                    self.predict_overlap(plane, &cm, x4, row, pw, ph, false);
                }
                x4 += step;
            }
        }
        if self.b.avail_l {
            let limit = (MI_H_LOG2[bs] as usize).min(4);
            let (mut n, mut y4) = (0, row);
            while n < limit && y4 < self.h.mi_rows.min(row + self.b.bh4) {
                let cm = self.mi_at(y4 | 1, col - 1);
                let step = (NUM_4X4_H[cm.size() as usize] as usize).clamp(2, 16);
                if cm.ref_frame[0] > 0 {
                    n += 1;
                    let (pw, ph) = ((w >> 1).min(32 >> ssx), h.min((step * 4) >> ssy));
                    self.predict_overlap(plane, &cm, col, y4, pw, ph, true);
                }
                y4 += step;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_overlap(&mut self, plane: usize, cm: &Mi, x4: usize, y4: usize, pw: usize, ph: usize, left: bool) {
        let (ssx, ssy) = self.sub_of(plane);
        let (px, py) = ((x4 * 4) >> ssx, (y4 * 4) >> ssy);
        let Some(refp_ptr) = self.refs[cm.ref_frame[0] as usize].as_deref().map(|r| r as *const Picture) else { return };
        let (r0, r1) = self.rounding(false);
        // SAFETY: `self.refs[..]` is immutable during `block_inter`.
        let refp = unsafe { &*refp_ptr };
        if refp.is_u8() {
            let wide = refp.to_u16_planes();
            self.block_inter(&wide[plane], (refp.width, refp.height), 0, plane, px, py, pw, ph, cm.mv(0), cm.interp(), r0, r1);
        } else {
            self.block_inter(&refp.planes[plane], (refp.width, refp.height), 0, plane, px, py, pw, ph, cm.mv(0), cm.interp(), r0, r1);
        }
        let mask = obmc_mask(if left { pw } else { ph });
        let max = (1i32 << self.bd) - 1;
        let (x0, y0) = self.pix_org(plane);
        let (px, py) = (px - x0, py - y0);
        let dst = &mut self.planes[plane];
        for i in 0..ph {
            for j in 0..pw {
                let o = self.pred[0][i * pw + j].clamp(0, max);
                let m = mask[if left { j } else { i }] as i32;
                let d = &mut dst.data[(py + i) * dst.stride + px + j];
                *d = round2(m * *d as i32 + (64 - m) * o, 6) as u16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_copy_shift_avx2(src: &[u16], sstride: usize, dst: &mut [i32], w: usize, h: usize, sh: u32) {
    use std::arch::x86_64::*;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let vsh = _mm_cvtsi32_si128(sh as i32);
    for r in 0..h {
        let sr = sp.add(r * sstride);
        let dr = dp.add(r * w);
        let mut c = 0usize;
        while c + 8 <= w {
            let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(sr.add(c).cast()));
            _mm256_storeu_si256(dr.add(c).cast(), _mm256_sll_epi32(v, vsh));
            c += 8;
        }
        while c < w {
            *dr.add(c) = (*sr.add(c) as i32) << sh;
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_hcopy_row_avx2(src: &[u16], dst: &mut [i16], sh: u32) {
    use std::arch::x86_64::*;
    let w = dst.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let mut c = 0usize;
    while c + 16 <= w {
        _mm256_storeu_si256(dp.add(c).cast(), _mm256_sll_epi16(_mm256_loadu_si256(sp.add(c).cast()), vsh));
        c += 16;
    }
    if c + 8 <= w {
        _mm_storeu_si128(dp.add(c).cast(), _mm_sll_epi16(_mm_loadu_si128(sp.add(c).cast()), vsh));
        c += 8;
    }
    while c < w {
        *dp.add(c) = ((*sp.add(c) as i32) << sh) as i16;
        c += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_vcopy_avx2(src: &[i16], dst: &mut [i32], r1: u32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let rnd = if r1 == 0 { 0 } else { 1i32 << (r1 - 1) };
    let vrnd = _mm256_set1_epi32(rnd);
    let vr1 = _mm_cvtsi32_si128(r1 as i32);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_slli_epi32::<7>(_mm256_cvtepi16_epi32(_mm_loadu_si128(sp.add(i).cast())));
        _mm256_storeu_si256(dp.add(i).cast(), _mm256_sra_epi32(_mm256_add_epi32(v, vrnd), vr1));
        i += 8;
    }
    while i < n {
        *dp.add(i) = round2((*sp.add(i) as i32) << 7, r1);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_store_clamp_avx2(src: &[i32], dst: &mut [u16], stride: usize, w: usize, h: usize, max: i32) {
    use std::arch::x86_64::*;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(max);
    let zero128 = _mm_setzero_si128();
    let vmax128 = _mm_set1_epi32(max);
    for r in 0..h {
        let sr = sp.add(r * w);
        let dr = dp.add(r * stride);
        let mut c = 0usize;
        while c + 16 <= w {
            let a = _mm256_min_epi32(_mm256_max_epi32(_mm256_loadu_si256(sr.add(c).cast()), zero), vmax);
            let b = _mm256_min_epi32(_mm256_max_epi32(_mm256_loadu_si256(sr.add(c + 8).cast()), zero), vmax);
            let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a, b));
            _mm256_storeu_si256(dr.add(c).cast(), p);
            c += 16;
        }
        if c + 8 <= w {
            let a = _mm256_min_epi32(_mm256_max_epi32(_mm256_loadu_si256(sr.add(c).cast()), zero), vmax);
            let p = _mm_packus_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
            _mm_storeu_si128(dr.add(c).cast(), p);
            c += 8;
        }
        if c + 4 <= w {
            let a = _mm_min_epi32(_mm_max_epi32(_mm_loadu_si128(sr.add(c).cast()), zero128), vmax128);
            _mm_storel_epi64(dr.add(c).cast(), _mm_packus_epi32(a, a));
            c += 4;
        }
        while c < w {
            *dr.add(c) = (*sr.add(c)).clamp(0, max) as u16;
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn av1_compound_avg_avx2(p0: &[i32], p1: &[i32], dst: &mut [u16], stride: usize, w: usize, h: usize, sh: u32, max: i32) {
    use std::arch::x86_64::*;
    let s0 = p0.as_ptr();
    let s1 = p1.as_ptr();
    let dp = dst.as_mut_ptr();
    let rnd = if sh == 0 { 0 } else { 1i32 << (sh - 1) };
    let vrnd = _mm256_set1_epi32(rnd);
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(max);
    for r in 0..h {
        let a0 = s0.add(r * w);
        let a1 = s1.add(r * w);
        let dr = dp.add(r * stride);
        let mut c = 0usize;
        while c + 16 <= w {
            let v0 = _mm256_sra_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_loadu_si256(a0.add(c).cast()), _mm256_loadu_si256(a1.add(c).cast())), vrnd), vsh);
            let v1 = _mm256_sra_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_loadu_si256(a0.add(c + 8).cast()), _mm256_loadu_si256(a1.add(c + 8).cast())), vrnd), vsh);
            let c0 = _mm256_min_epi32(_mm256_max_epi32(v0, zero), vmax);
            let c1 = _mm256_min_epi32(_mm256_max_epi32(v1, zero), vmax);
            _mm256_storeu_si256(dr.add(c).cast(), _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(c0, c1)));
            c += 16;
        }
        if c + 8 <= w {
            let v0 = _mm256_sra_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_loadu_si256(a0.add(c).cast()), _mm256_loadu_si256(a1.add(c).cast())), vrnd), vsh);
            let c0 = _mm256_min_epi32(_mm256_max_epi32(v0, zero), vmax);
            _mm_storeu_si128(dr.add(c).cast(), _mm_packus_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256::<1>(c0)));
            c += 8;
        }
        if c + 4 <= w {
            let v0 = _mm_sra_epi32(_mm_add_epi32(_mm_add_epi32(_mm_loadu_si128(a0.add(c).cast()), _mm_loadu_si128(a1.add(c).cast())), _mm256_castsi256_si128(vrnd)), vsh);
            let c0 = _mm_min_epi32(_mm_max_epi32(v0, _mm256_castsi256_si128(zero)), _mm256_castsi256_si128(vmax));
            _mm_storel_epi64(dr.add(c).cast(), _mm_packus_epi32(c0, c0));
            c += 4;
        }
        while c < w {
            *dr.add(c) = round2(*a0.add(c) + *a1.add(c), sh).clamp(0, max) as u16;
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn av1_compound_dist_avx2(p0: &[i32], p1: &[i32], dst: &mut [u16], stride: usize, w: usize, h: usize, fw: i32, bw: i32, sh: u32, max: i32) {
    use std::arch::x86_64::*;
    let s0 = p0.as_ptr();
    let s1 = p1.as_ptr();
    let dp = dst.as_mut_ptr();
    let rnd = if sh == 0 { 0 } else { 1i32 << (sh - 1) };
    let vfw = _mm256_set1_epi32(fw);
    let vbw = _mm256_set1_epi32(bw);
    let vrnd = _mm256_set1_epi32(rnd);
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(max);
    for r in 0..h {
        let a0 = s0.add(r * w);
        let a1 = s1.add(r * w);
        let dr = dp.add(r * stride);
        let mut c = 0usize;
        while c + 8 <= w {
            let sum = _mm256_add_epi32(
                _mm256_mullo_epi32(_mm256_loadu_si256(a0.add(c).cast()), vfw),
                _mm256_mullo_epi32(_mm256_loadu_si256(a1.add(c).cast()), vbw),
            );
            let v0 = _mm256_sra_epi32(_mm256_add_epi32(sum, vrnd), vsh);
            let c0 = _mm256_min_epi32(_mm256_max_epi32(v0, zero), vmax);
            _mm_storeu_si128(dr.add(c).cast(), _mm_packus_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256::<1>(c0)));
            c += 8;
        }
        if c + 4 <= w {
            let sum = _mm_add_epi32(
                _mm_mullo_epi32(_mm_loadu_si128(a0.add(c).cast()), _mm256_castsi256_si128(vfw)),
                _mm_mullo_epi32(_mm_loadu_si128(a1.add(c).cast()), _mm256_castsi256_si128(vbw)),
            );
            let v0 = _mm_sra_epi32(_mm_add_epi32(sum, _mm256_castsi256_si128(vrnd)), vsh);
            let c0 = _mm_min_epi32(_mm_max_epi32(v0, _mm256_castsi256_si128(zero)), _mm256_castsi256_si128(vmax));
            _mm_storel_epi64(dr.add(c).cast(), _mm_packus_epi32(c0, c0));
            c += 4;
        }
        while c < w {
            *dr.add(c) = round2(fw * *a0.add(c) + bw * *a1.add(c), sh).clamp(0, max) as u16;
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_diffwtd_mask_avx2(p0: &[i32], p1: &[i32], mask: &mut [u8], n: usize, sh: u32, inv: bool) {
    use std::arch::x86_64::*;
    let s0 = p0.as_ptr();
    let s1 = p1.as_ptr();
    let mp = mask.as_mut_ptr();
    let rnd = if sh == 0 { 0 } else { 1i32 << (sh - 1) };
    let vrnd = _mm256_set1_epi32(rnd);
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let v38 = _mm256_set1_epi32(38);
    let v64 = _mm256_set1_epi32(64);
    let zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 8 <= n {
        let diff = _mm256_abs_epi32(_mm256_sub_epi32(_mm256_loadu_si256(s0.add(i).cast()), _mm256_loadu_si256(s1.add(i).cast())));
        let d = _mm256_sra_epi32(_mm256_add_epi32(diff, vrnd), vsh);
        // `d >= 0`, so `d / 16 == d >> 4`.
        let mut v = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(v38, _mm256_srai_epi32::<4>(d)), zero), v64);
        if inv {
            v = _mm256_sub_epi32(v64, v);
        }
        let p16 = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64(mp.add(i).cast(), p8);
        i += 8;
    }
    while i < n {
        let d = round2((*s0.add(i) - *s1.add(i)).abs(), sh);
        let v = (38 + d / 16).clamp(0, 64) as u8;
        *mp.add(i) = if inv { 64 - v } else { v };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn av1_mask_blend_full_avx2(p0: &[i32], p1: &[i32], mk: &[u8], ms: usize, dst: &mut [u16], stride: usize, w: usize, h: usize, sh: u32, max: i32) {
    use std::arch::x86_64::*;
    let s0 = p0.as_ptr();
    let s1 = p1.as_ptr();
    let mp = mk.as_ptr();
    let dp = dst.as_mut_ptr();
    let rnd = if sh == 0 { 0 } else { 1i32 << (sh - 1) };
    let vrnd = _mm256_set1_epi32(rnd);
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let v64 = _mm256_set1_epi32(64);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(max);
    for r in 0..h {
        let a0 = s0.add(r * w);
        let a1 = s1.add(r * w);
        let mr = mp.add(r * ms);
        let dr = dp.add(r * stride);
        let mut c = 0usize;
        while c + 8 <= w {
            let mv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(mr.add(c).cast()));
            let imv = _mm256_sub_epi32(v64, mv);
            let sum = _mm256_add_epi32(
                _mm256_mullo_epi32(mv, _mm256_loadu_si256(a0.add(c).cast())),
                _mm256_mullo_epi32(imv, _mm256_loadu_si256(a1.add(c).cast())),
            );
            let v0 = _mm256_sra_epi32(_mm256_add_epi32(sum, vrnd), vsh);
            let c0 = _mm256_min_epi32(_mm256_max_epi32(v0, zero), vmax);
            _mm_storeu_si128(dr.add(c).cast(), _mm_packus_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256::<1>(c0)));
            c += 8;
        }
        while c < w {
            let mv = *mr.add(c) as i32;
            *dr.add(c) = round2(mv * *a0.add(c) + (64 - mv) * *a1.add(c), sh).clamp(0, max) as u16;
            c += 1;
        }
    }
}

/// 16-wide even/odd `vpmaddwd` horizontal 8-tap AV1 filter storing directly to `i16` `tmp`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_horiz_row_avx2(src: &[u16], dst: &mut [i16], hf: &[i16; 8], r0: u32) {
    use std::arch::x86_64::*;
    #[inline(always)]
    fn pack_pair(a: i16, b: i16) -> i32 {
        ((a as u16 as u32) | ((b as u16 as u32) << 16)) as i32
    }

    let w = dst.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let rnd = if r0 == 0 { 0 } else { 1i32 << (r0 - 1) };
    let k01 = _mm256_set1_epi32(pack_pair(hf[0], hf[1]));
    let k23 = _mm256_set1_epi32(pack_pair(hf[2], hf[3]));
    let k45 = _mm256_set1_epi32(pack_pair(hf[4], hf[5]));
    let k67 = _mm256_set1_epi32(pack_pair(hf[6], hf[7]));
    let vrnd = _mm256_set1_epi32(rnd);
    let vr0 = _mm_cvtsi32_si128(r0 as i32);

    let mut c = 0usize;
    while c + 16 <= w {
        // Direct even/odd vpmaddwd: 0 shuffles in the tap loop, 16 pixels/iter!
        let mut even = _mm256_add_epi32(vrnd, _mm256_madd_epi16(_mm256_loadu_si256(sp.add(c).cast()), k01));
        let mut odd = _mm256_add_epi32(vrnd, _mm256_madd_epi16(_mm256_loadu_si256(sp.add(c + 1).cast()), k01));
        even = _mm256_add_epi32(even, _mm256_madd_epi16(_mm256_loadu_si256(sp.add(c + 2).cast()), k23));
        odd = _mm256_add_epi32(odd, _mm256_madd_epi16(_mm256_loadu_si256(sp.add(c + 3).cast()), k23));
        even = _mm256_add_epi32(even, _mm256_madd_epi16(_mm256_loadu_si256(sp.add(c + 4).cast()), k45));
        odd = _mm256_add_epi32(odd, _mm256_madd_epi16(_mm256_loadu_si256(sp.add(c + 5).cast()), k45));
        even = _mm256_add_epi32(even, _mm256_madd_epi16(_mm256_loadu_si256(sp.add(c + 6).cast()), k67));
        odd = _mm256_add_epi32(odd, _mm256_madd_epi16(_mm256_loadu_si256(sp.add(c + 7).cast()), k67));
        let es = _mm256_sra_epi32(even, vr0);
        let os = _mm256_sra_epi32(odd, vr0);
        let ep = _mm256_packs_epi32(es, es);
        let op = _mm256_packs_epi32(os, os);
        _mm256_storeu_si256(dp.add(c).cast(), _mm256_unpacklo_epi16(ep, op));
        c += 16;
    }
    if c + 8 <= w {
        let cq01 = _mm256_castsi256_si128(k01);
        let cq23 = _mm256_castsi256_si128(k23);
        let cq45 = _mm256_castsi256_si128(k45);
        let cq67 = _mm256_castsi256_si128(k67);
        let vrnd128 = _mm256_castsi256_si128(vrnd);
        let mut even = _mm_add_epi32(vrnd128, _mm_madd_epi16(_mm_loadu_si128(sp.add(c).cast()), cq01));
        let mut odd = _mm_add_epi32(vrnd128, _mm_madd_epi16(_mm_loadu_si128(sp.add(c + 1).cast()), cq01));
        even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadu_si128(sp.add(c + 2).cast()), cq23));
        odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadu_si128(sp.add(c + 3).cast()), cq23));
        even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadu_si128(sp.add(c + 4).cast()), cq45));
        odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadu_si128(sp.add(c + 5).cast()), cq45));
        even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadu_si128(sp.add(c + 6).cast()), cq67));
        odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadu_si128(sp.add(c + 7).cast()), cq67));
        let es = _mm_sra_epi32(even, vr0);
        let os = _mm_sra_epi32(odd, vr0);
        _mm_storeu_si128(dp.add(c).cast(), _mm_unpacklo_epi16(_mm_packs_epi32(es, es), _mm_packs_epi32(os, os)));
        c += 8;
    }
    if c + 4 <= w {
        let cq01 = _mm256_castsi256_si128(k01);
        let cq23 = _mm256_castsi256_si128(k23);
        let cq45 = _mm256_castsi256_si128(k45);
        let cq67 = _mm256_castsi256_si128(k67);
        let vrnd128 = _mm256_castsi256_si128(vrnd);
        let mut even = _mm_add_epi32(vrnd128, _mm_madd_epi16(_mm_loadl_epi64(sp.add(c).cast()), cq01));
        let mut odd = _mm_add_epi32(vrnd128, _mm_madd_epi16(_mm_loadl_epi64(sp.add(c + 1).cast()), cq01));
        even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadl_epi64(sp.add(c + 2).cast()), cq23));
        odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadl_epi64(sp.add(c + 3).cast()), cq23));
        even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadl_epi64(sp.add(c + 4).cast()), cq45));
        odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadl_epi64(sp.add(c + 5).cast()), cq45));
        even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadl_epi64(sp.add(c + 6).cast()), cq67));
        odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadl_epi64(sp.add(c + 7).cast()), cq67));
        let es = _mm_sra_epi32(even, vr0);
        let os = _mm_sra_epi32(odd, vr0);
        _mm_storel_epi64(dp.add(c).cast(), _mm_unpacklo_epi16(_mm_packs_epi32(es, es), _mm_packs_epi32(os, os)));
        c += 4;
    }
    while c < w {
        let mut s = 0i32;
        for k in 0..8 {
            s += hf[k] as i32 * *sp.add(c + k) as i32;
        }
        *dp.add(c) = round2(s, r0) as i16;
        c += 1;
    }
}

/// 16-wide `vpmaddwd` vertical 8-tap AV1 filter over `i16` `tmp` -> `i32` `out` (replaces 8x `vpmulld`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_vert_block_avx2(tmp: &[i16], out: &mut [i32], w: usize, h: usize, vf: &[i16; 8], r1: u32) {
    use std::arch::x86_64::*;
    #[inline(always)]
    fn pack_pair(a: i16, b: i16) -> i32 {
        ((a as u16 as u32) | ((b as u16 as u32) << 16)) as i32
    }

    let tp = tmp.as_ptr();
    let op = out.as_mut_ptr();
    let rnd = if r1 == 0 { 0 } else { 1i32 << (r1 - 1) };
    let k01 = _mm256_set1_epi32(pack_pair(vf[0], vf[1]));
    let k23 = _mm256_set1_epi32(pack_pair(vf[2], vf[3]));
    let k45 = _mm256_set1_epi32(pack_pair(vf[4], vf[5]));
    let k67 = _mm256_set1_epi32(pack_pair(vf[6], vf[7]));
    let vrnd = _mm256_set1_epi32(rnd);
    let vr1 = _mm_cvtsi32_si128(r1 as i32);

    let mut c = 0usize;
    while c + 16 <= w {
        let tc = tp.add(c);
        let oc = op.add(c);
        let mut r0 = _mm256_loadu_si256(tc.cast());
        let mut r1v = _mm256_loadu_si256(tc.add(w).cast());
        let mut r2 = _mm256_loadu_si256(tc.add(2 * w).cast());
        let mut r3 = _mm256_loadu_si256(tc.add(3 * w).cast());
        let mut r4 = _mm256_loadu_si256(tc.add(4 * w).cast());
        let mut r5 = _mm256_loadu_si256(tc.add(5 * w).cast());
        let mut r6 = _mm256_loadu_si256(tc.add(6 * w).cast());
        for j in 0..h {
            let mut lo = _mm256_add_epi32(vrnd, _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1v), k01));
            let mut hi = _mm256_add_epi32(vrnd, _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1v), k01));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), k23));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), k23));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r4, r5), k45));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r4, r5), k45));
            let r7 = _mm256_loadu_si256(tc.add((j + 7) * w).cast());
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r6, r7), k67));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r6, r7), k67));
            let s_lo = _mm256_sra_epi32(lo, vr1);
            let s_hi = _mm256_sra_epi32(hi, vr1);
            // `s_lo` has lanes [0..4 | 8..12], `s_hi` has lanes [4..8 | 12..16].
            let out0 = _mm256_permute2x128_si256::<0x20>(s_lo, s_hi);
            let out1 = _mm256_permute2x128_si256::<0x31>(s_lo, s_hi);
            _mm256_storeu_si256(oc.add(j * w).cast(), out0);
            _mm256_storeu_si256(oc.add(j * w + 8).cast(), out1);
            r0 = r1v;
            r1v = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = r6;
            r6 = r7;
        }
        c += 16;
    }
    if c + 8 <= w {
        let tc = tp.add(c);
        let oc = op.add(c);
        let mut r0 = _mm_loadu_si128(tc.cast());
        let mut r1v = _mm_loadu_si128(tc.add(w).cast());
        let mut r2 = _mm_loadu_si128(tc.add(2 * w).cast());
        let mut r3 = _mm_loadu_si128(tc.add(3 * w).cast());
        let mut r4 = _mm_loadu_si128(tc.add(4 * w).cast());
        let mut r5 = _mm_loadu_si128(tc.add(5 * w).cast());
        let mut r6 = _mm_loadu_si128(tc.add(6 * w).cast());
        for j in 0..h {
            let p01 = _mm256_set_m128i(_mm_unpackhi_epi16(r0, r1v), _mm_unpacklo_epi16(r0, r1v));
            let p23 = _mm256_set_m128i(_mm_unpackhi_epi16(r2, r3), _mm_unpacklo_epi16(r2, r3));
            let p45 = _mm256_set_m128i(_mm_unpackhi_epi16(r4, r5), _mm_unpacklo_epi16(r4, r5));
            let r7 = _mm_loadu_si128(tc.add((j + 7) * w).cast());
            let p67 = _mm256_set_m128i(_mm_unpackhi_epi16(r6, r7), _mm_unpacklo_epi16(r6, r7));
            let mut acc = _mm256_add_epi32(vrnd, _mm256_madd_epi16(p01, k01));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p23, k23));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p45, k45));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p67, k67));
            _mm256_storeu_si256(oc.add(j * w).cast(), _mm256_sra_epi32(acc, vr1));
            r0 = r1v;
            r1v = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = r6;
            r6 = r7;
        }
        c += 8;
    }
    if c + 4 <= w {
        let tc = tp.add(c);
        let oc = op.add(c);
        let cq01 = _mm256_castsi256_si128(k01);
        let cq23 = _mm256_castsi256_si128(k23);
        let cq45 = _mm256_castsi256_si128(k45);
        let cq67 = _mm256_castsi256_si128(k67);
        let vrnd128 = _mm256_castsi256_si128(vrnd);
        let mut r0 = _mm_loadl_epi64(tc.cast());
        let mut r1v = _mm_loadl_epi64(tc.add(w).cast());
        let mut r2 = _mm_loadl_epi64(tc.add(2 * w).cast());
        let mut r3 = _mm_loadl_epi64(tc.add(3 * w).cast());
        let mut r4 = _mm_loadl_epi64(tc.add(4 * w).cast());
        let mut r5 = _mm_loadl_epi64(tc.add(5 * w).cast());
        let mut r6 = _mm_loadl_epi64(tc.add(6 * w).cast());
        for j in 0..h {
            let mut acc = _mm_add_epi32(vrnd128, _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1v), cq01));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq23));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), cq45));
            let r7 = _mm_loadl_epi64(tc.add((j + 7) * w).cast());
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), cq67));
            _mm_storeu_si128(oc.add(j * w).cast(), _mm_sra_epi32(acc, vr1));
            r0 = r1v;
            r1v = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = r6;
            r6 = r7;
        }
        c += 4;
    }
    while c < w {
        for j in 0..h {
            let mut s = 0i32;
            for t in 0..8 {
                s += vf[t] as i32 * *tp.add((j + t) * w + c) as i32;
            }
            *op.add(j * w + c) = round2(s, r1);
        }
        c += 1;
    }
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod simd_tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn av1_subpel_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 0x8765_4321u32;
        let mut next = || -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for &bd in &[8u32, 10, 12] {
            let maxv = (1u32 << bd) - 1;
            let r0 = if bd == 12 { 5 } else { 3 };
            let r1 = 7u32;
            let src: Vec<u16> = (0..135).map(|_| ((next() >> 16) & maxv) as u16).collect();
            for filt in 0..SUBPEL_FILTERS.len() {
                for phase in 1..16 {
                    let hf = &SUBPEL_FILTERS[filt][phase];
                    for &w in &[4usize, 8, 16, 32] {
                        let mut a = vec![0i16; w];
                        let mut b = vec![0i16; w];
                        unsafe { av1_horiz_row_avx2(&src[..w + 7], &mut a, hf, r0) };
                        for c in 0..w {
                            let s: i32 = (0..8).map(|k| hf[k] as i32 * src[c + k] as i32).sum();
                            b[c] = round2(s, r0) as i16;
                        }
                        assert_eq!(a, b, "horiz bd={bd} filt={filt} phase={phase} w={w}");

                        let h = 8usize;
                        let tmp: Vec<i16> = (0..(h + 7) * w).map(|_| ((next() >> 17) as i16) / 2).collect();
                        let mut va = vec![0i32; w * h];
                        let mut vb = vec![0i32; w * h];
                        unsafe { av1_vert_block_avx2(&tmp, &mut va, w, h, hf, r1) };
                        for r in 0..h {
                            for c in 0..w {
                                let s: i32 = (0..8).map(|k| hf[k] as i32 * tmp[(r + k) * w + c] as i32).sum();
                                vb[r * w + c] = round2(s, r1);
                            }
                        }
                        assert_eq!(va, vb, "vert bd={bd} filt={filt} phase={phase} w={w}");
                    }
                }
            }
        }
    }

    /// The filters and blends for more than 8 bits, on samples and on the extremes of their range.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_wide_filters_match_scalar() {
        use super::super::neon;
        let mut state = 0x8765_4321u32;
        let mut next = || -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        for (bd, r0, r1) in [(10u32, 3u32, 7u32), (10, 3, 11), (12, 5, 7), (12, 5, 9)] {
            let max = (1i32 << bd) - 1;
            for (filt, phase) in (0..SUBPEL_FILTERS.len()).flat_map(|f| (1..16).map(move |p| (f, p))) {
                let f = &SUBPEL_FILTERS[filt][phase];
                for w in [4usize, 8, 16, 32] {
                    let extreme = phase % 2 == 0;
                    let h = 6usize;
                    let src: Vec<u16> = (0..(h + 7) * (w + 7)).map(|_| if extreme { (next() & 1) as i32 * max } else { next() as i32 & max } as u16).collect();
                    let mut tmp = vec![0i16; (h + 7) * w];
                    for (r, row) in tmp.chunks_mut(w).enumerate() {
                        let s = &src[r * (w + 7)..][..w + 7];
                        neon::horiz_row_u16(s, row, f, taps(f), r0);
                        let want: Vec<i16> = (0..w).map(|c| round2((0..8).map(|k| f[k] as i32 * s[c + k] as i32).sum(), r0) as i16).collect();
                        assert_eq!(row, want, "horizontal bd={bd} filter={filt} phase={phase} w={w}");
                    }
                    let mut out = vec![0i32; w * h];
                    neon::vert_i16(&tmp, &mut out, w, w, h, f, taps(f), r1);
                    let want: Vec<i32> = (0..w * h).map(|i| round2((0..8).map(|k| f[k] as i32 * tmp[i + k * w] as i32).sum(), r1)).collect();
                    assert_eq!(out, want, "vertical bd={bd} filter={filt} phase={phase} w={w}");
                }
            }
            if r1 != 7 {
                continue;
            }
            let post = 14 - r0 - r1;
            for w in [4usize, 8, 32] {
                let (h, stride) = (8usize, w + 5);
                let mut pred = || -> Vec<i32> { (0..w * h).map(|_| (next() as i32 % (max << post)) * 5 / 4 - (max << post) / 8).collect() };
                let (p0, p1) = (pred(), pred());
                let mask: Vec<u8> = (0..w * h).map(|_| (next() % 65) as u8).collect();
                let check = |name: &str, got: Vec<u16>, want: &dyn Fn(usize) -> i32| {
                    let mut b = vec![0u16; stride * h];
                    for i in 0..w * h {
                        b[i / w * stride + i % w] = want(i).clamp(0, max) as u16;
                    }
                    assert_eq!(got, b, "{name} bd={bd} w={w}");
                };
                let mut a = vec![0u16; stride * h];
                neon::weighted_average_wide(&p0, &p1, &mut a, stride, w, h, (1, 1), 1 + post, max);
                check("average", a, &|i| round2(p0[i] + p1[i], 1 + post));
                let mut a = vec![0u16; stride * h];
                neon::weighted_average_wide(&p0, &p1, &mut a, stride, w, h, (11, 5), 4 + post, max);
                check("weighted average", a, &|i| round2(11 * p0[i] + 5 * p1[i], 4 + post));
                let mut a = vec![0u16; stride * h];
                neon::mask_blend_wide(&p0, &p1, &mask, w, &mut a, stride, w, h, 6 + post, max);
                check("mask blend", a, &|i| round2(mask[i] as i32 * p0[i] + (64 - mask[i] as i32) * p1[i], 6 + post));
            }
        }
    }

    #[test]
    fn av1_u8_inter_matches_u16_all_modes_and_widths() {
        let mut state = 0xCAFE_1234u32;
        let mut next = || -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let rstride = 160usize;
        let rh = 160usize;
        let rdata8: Vec<u8> = (0..rstride * rh).map(|_| (next() >> 24) as u8).collect();
        let last_x = 150i32;
        let last_y = 150i32;
        let mut tmp = vec![0i16; 128 * 280];
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        for &(w, h) in &[(4usize, 4usize), (8, 8), (16, 8), (32, 16), (64, 16)] {
            for &(ix, iy) in &[(10i32, 12i32), (-2, 1), (last_x - w as i32 + 2, last_y - h as i32 + 2)] {
                for &(hx, hy) in &[(0usize, 0usize), (5, 0), (0, 8), (11, 7), (8, 8)] {
                    for &f in &[0u8, 1, 2, 3] {
                        let filt = [f, f];
                        let fx = &SUBPEL_FILTERS[filter_idx(filt[1], w)][hx];
                        let fy = &SUBPEL_FILTERS[filter_idx(filt[0], h)][hy];
                        // Scalar reference (exact 2D spec).
                        let mut ref_tmp = vec![0i16; (h + 7) * w];
                        for r in 0..h + 7 {
                            let yy = (iy + r as i32 - 3).clamp(0, last_y) as usize;
                            for c in 0..w {
                                let s: i32 = (0..8).map(|k| fx[k] as i32 * rdata8[yy * rstride + (ix + c as i32 + k as i32 - 3).clamp(0, last_x) as usize] as i32).sum();
                                ref_tmp[r * w + c] = round2(s, 3) as i16;
                            }
                        }
                        let mut ref_u8 = vec![0u8; w * h];
                        let mut ref_i16_r7 = vec![0i16; w * h];
                        let mut ref_i16_r11 = vec![0i16; w * h];
                        for r in 0..h {
                            for c in 0..w {
                                let s: i32 = (0..8).map(|k| fy[k] as i32 * ref_tmp[(r + k) * w + c] as i32).sum();
                                ref_u8[r * w + c] = round2(s, 11).clamp(0, 255) as u8;
                                ref_i16_r11[r * w + c] = round2(s, 11) as i16;
                                ref_i16_r7[r * w + c] = round2(s, 7) as i16;
                            }
                        }
                        // Test direct uni-pred u8 -> u8.
                        let dstride = w + 7;
                        let mut dst = vec![0u8; dstride * h];
                        av1_unscaled_u8_to_u8(&rdata8, rstride, last_x, last_y, &mut dst, dstride, &mut tmp, ix, iy, hx, hy, w, h, filt, has_avx2);
                        for r in 0..h {
                            assert_eq!(&dst[r * dstride..r * dstride + w], &ref_u8[r * w..r * w + w], "u8->u8 w={w} h={h} ix={ix} iy={iy} hx={hx} hy={hy} f={f} r={r}");
                        }
                        // Test u8 -> i16 (r1 = 7 compound and r1 = 11 interintra/obmc).
                        let mut out7 = vec![0i16; w * h];
                        av1_unscaled_u8_to_i16(&rdata8, rstride, last_x, last_y, &mut out7, &mut tmp, ix, iy, hx, hy, w, h, filt, 7, has_avx2);
                        assert_eq!(out7, ref_i16_r7, "u8->i16 r7 w={w} h={h} ix={ix} iy={iy} hx={hx} hy={hy} f={f}");

                        let mut out11 = vec![0i16; w * h];
                        av1_unscaled_u8_to_i16(&rdata8, rstride, last_x, last_y, &mut out11, &mut tmp, ix, iy, hx, hy, w, h, filt, 11, has_avx2);
                        assert_eq!(out11, ref_i16_r11, "u8->i16 r11 w={w} h={h} ix={ix} iy={iy} hx={hx} hy={hy} f={f}");
                    }
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        for &(w, h) in &[(4usize, 4usize), (4, 16), (8, 8), (16, 8), (32, 8), (64, 16)] {
            use super::super::neon;
            let p0: Vec<i16> = (0..w * h).map(|_| ((next() >> 18) as i16) - 2000).collect();
            let p1: Vec<i16> = (0..w * h).map(|_| ((next() >> 18) as i16) - 2000).collect();
            let mk: Vec<u8> = (0..w * h).map(|_| ((next() >> 24) % 65) as u8).collect();
            let stride = w + 5;
            let check = |name: &str, got: Vec<u8>, want: &dyn Fn(usize) -> i32| {
                let mut b = vec![0u8; stride * h];
                for i in 0..w * h {
                    b[i / w * stride + i % w] = want(i).clamp(0, 255) as u8;
                }
                assert_eq!(got, b, "{name} w={w} h={h}");
            };
            let (x, y) = (|i: usize| p0[i] as i32, |i: usize| p1[i] as i32);
            let mut a = vec![0u8; stride * h];
            neon::average(&p0, &p1, &mut a, stride, w, h, 5);
            check("average", a, &|i| round2(x(i) + y(i), 5));
            let mut a = vec![0u8; stride * h];
            neon::weighted_average(&p0, &p1, &mut a, stride, w, h, (11, 5), 8);
            check("weighted average", a, &|i| round2(11 * x(i) + 5 * y(i), 8));
            let mut a = vec![0u8; stride * h];
            neon::mask_blend(&p0, &p1, &mk, w, &mut a, stride, w, h, 10);
            check("mask blend", a, &|i| round2(mk[i] as i32 * x(i) + (64 - mk[i] as i32) * y(i), 10));
            for inv in [false, true] {
                let mut m = vec![0u8; w * h];
                neon::diff_mask(&p0, &p1, &mut m, 4, inv);
                for i in 0..w * h {
                    let v = (38 + round2((x(i) - y(i)).abs(), 4) / 16).clamp(0, 64);
                    assert_eq!(m[i] as i32, if inv { 64 - v } else { v }, "difference mask w={w} inv={inv}");
                }
            }
        }

        // Test compound i16 -> u8 kernels (avg, dist, diffwtd, mask_blend).
        #[cfg(target_arch = "x86_64")]
        if has_avx2 {
            for &(w, h) in &[(4usize, 4usize), (8, 8), (16, 8), (32, 8)] {
                let p0: Vec<i16> = (0..w * h).map(|_| ((next() >> 18) as i16) - 2000).collect();
                let p1: Vec<i16> = (0..w * h).map(|_| ((next() >> 18) as i16) - 2000).collect();
                let mk: Vec<u8> = (0..w * h).map(|_| ((next() >> 24) % 65) as u8).collect();
                let stride = w + 5;
                let mut a = vec![0u8; stride * h];
                let mut b = vec![0u8; stride * h];
                unsafe { av1_compound_avg_i16_u8_avx2(&p0, &p1, &mut a, stride, w, h, 5) };
                for r in 0..h {
                    for c in 0..w {
                        b[r * stride + c] = round2(p0[r * w + c] as i32 + p1[r * w + c] as i32, 5).clamp(0, 255) as u8;
                    }
                }
                assert_eq!(a, b, "avg i16->u8 w={w}");

                a.fill(0);
                b.fill(0);
                unsafe { av1_compound_dist_i16_u8_avx2(&p0, &p1, &mut a, stride, w, h, 11, 5, 8) };
                for r in 0..h {
                    for c in 0..w {
                        b[r * stride + c] = round2(11 * p0[r * w + c] as i32 + 5 * p1[r * w + c] as i32, 8).clamp(0, 255) as u8;
                    }
                }
                assert_eq!(a, b, "dist i16->u8 w={w}");

                if w >= 8 {
                    a.fill(0);
                    b.fill(0);
                    unsafe { av1_mask_blend_full_i16_u8_avx2(&p0, &p1, &mk, w, &mut a, stride, w, h, 10) };
                    for r in 0..h {
                        for c in 0..w {
                            let mv = mk[r * w + c] as i32;
                            b[r * stride + c] = round2(mv * p0[r * w + c] as i32 + (64 - mv) * p1[r * w + c] as i32, 10).clamp(0, 255) as u8;
                        }
                    }
                    assert_eq!(a, b, "mask_blend i16->u8 w={w}");
                }

                if w * h >= 16 {
                    for &inv in &[false, true] {
                        let mut ma = vec![0u8; w * h];
                        let mut mb = vec![0u8; w * h];
                        unsafe { av1_diffwtd_mask_i16_avx2(&p0, &p1, &mut ma, w * h, 4, inv) };
                        for i in 0..w * h {
                            let d = round2((p0[i] as i32 - p1[i] as i32).abs(), 4);
                            let v = (38 + d / 16).clamp(0, 64) as u8;
                            mb[i] = if inv { 64 - v } else { v };
                        }
                        assert_eq!(ma, mb, "diffwtd i16 w={w} inv={inv}");
                    }
                }
            }
        }
    }
}

/// Direct unscaled 8-bit uni-pred MC from `u8` reference into `u8` destination (`r0=3, r1=11`),
/// bypassing `pred16` completely for copy, 1D H, 1D V, and 2D!
#[allow(clippy::too_many_arguments)]
fn av1_unscaled_u8_to_u8(
    rdata: &[u8],
    rstride: usize,
    last_x: i32,
    last_y: i32,
    dst: &mut [u8],
    dstride: usize,
    tmp: &mut [i16],
    ix: i32,
    iy: i32,
    hx: usize,
    hy: usize,
    w: usize,
    h: usize,
    filt: [u8; 2],
    has_avx2: bool,
) {
    let (hcopy, vcopy) = (hx == 0, hy == 0);
    if hcopy && vcopy {
        if ix >= 0 && iy >= 0 && ix + w as i32 - 1 <= last_x && iy + h as i32 - 1 <= last_y {
            let (ux, uy) = (ix as usize, iy as usize);
            super::rows::copy_rows(dst, dstride, &rdata[uy * rstride + ux..], rstride, w, h);
        } else {
            for r in 0..h {
                let yy = (iy + r as i32).clamp(0, last_y) as usize;
                let srow = &rdata[yy * rstride..];
                let drow = &mut dst[r * dstride..r * dstride + w];
                for c in 0..w {
                    drow[c] = srow[(ix + c as i32).clamp(0, last_x) as usize];
                }
            }
        }
        return;
    }

    if vcopy {
        // 1D Horizontal only: direct `u8 -> u8` without `tmp`!
        let hf8 = &HALF_SUBPEL_I8[filter_idx(filt[1], w)][hx];
        let inside_x = ix - 3 >= 0 && ix + w as i32 + 4 <= last_x;
        let mut line = [0u8; 128 + 16];
        for r in 0..h {
            let yy = (iy + r as i32).clamp(0, last_y) as usize;
            let src_row = &rdata[yy * rstride..];
            let s: &[u8] = if inside_x && w >= 8 {
                &src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]
            } else if inside_x {
                line[..w + 7].copy_from_slice(&src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]);
                &line[..w + 7]
            } else {
                for c in 0..w + 7 {
                    line[c] = src_row[(ix - 3 + c as i32).clamp(0, last_x) as usize];
                }
                &line[..w + 7]
            };
            let drow = &mut dst[r * dstride..r * dstride + w];
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 4 {
                // SAFETY: AVX2 checked once per frame; for `w == 4`, `s` points into `line` (144 bytes).
                unsafe { av1_horiz_1d_u8_to_u8_avx2(s, drow, hf8) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if w >= 4 {
                super::neon::horiz_row(s, drow, hf8, taps(hf8), true);
                continue;
            }
            for c in 0..w {
                let hsum = hf8[0] as i32 * s[c] as i32
                    + hf8[1] as i32 * s[c + 1] as i32
                    + hf8[2] as i32 * s[c + 2] as i32
                    + hf8[3] as i32 * s[c + 3] as i32
                    + hf8[4] as i32 * s[c + 4] as i32
                    + hf8[5] as i32 * s[c + 5] as i32
                    + hf8[6] as i32 * s[c + 6] as i32
                    + hf8[7] as i32 * s[c + 7] as i32;
                let t = (hsum + 2) >> 2;
                drow[c] = ((t + 8) >> 4).clamp(0, 255) as u8;
            }
        }
        return;
    }

    if hcopy {
        // 1D Vertical only: direct `u8 -> u8` with `vpmaddubsw` without `tmp`!
        let vf8 = &HALF_SUBPEL_I8[filter_idx(filt[0], h)][hy];
        let inside_x = ix >= 0 && ix + w as i32 - 1 <= last_x;
        let mut rptrs = [std::ptr::null::<u8>(); 128 + 7];
        #[cfg(target_arch = "x86_64")]
        if inside_x && has_avx2 && w >= 4 {
            let ux = ix as usize;
            for (r, slot) in rptrs.iter_mut().enumerate().take(h + 7) {
                let yy = (iy + r as i32 - 3).clamp(0, last_y) as usize;
                // SAFETY: `inside_x` and `clamp(0, last_y)` guarantee `yy * rstride + ux + w <= rdata.len()`.
                *slot = unsafe { rdata.as_ptr().add(yy * rstride + ux) };
            }
            // SAFETY: AVX2 checked once per frame; all `h + 7` row pointers have `>= w` bytes.
            unsafe { av1_vert_1d_u8_to_u8_avx2(&rptrs[..h + 7], dst, dstride, w, h, vf8) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if inside_x && w >= 4 {
            for (r, slot) in rptrs.iter_mut().enumerate().take(h + 7) {
                let yy = (iy + r as i32 - 3).clamp(0, last_y) as usize;
                *slot = rdata[yy * rstride + ix as usize..][..w].as_ptr();
            }
            // SAFETY: each row has `w` samples (sliced above).
            unsafe { super::neon::vert_u8(&rptrs[..h + 7], dst, dstride, w, h, vf8, taps(vf8), 6) };
            return;
        }
        let _ = (has_avx2, &rptrs);
        for r in 0..h {
            let mut rows = [0usize; 8];
            for k in 0..8 {
                rows[k] = (iy + r as i32 + k as i32 - 3).clamp(0, last_y) as usize * rstride;
            }
            let drow = &mut dst[r * dstride..r * dstride + w];
            for c in 0..w {
                let xx = (ix + c as i32).clamp(0, last_x) as usize;
                let vsum = vf8[0] as i32 * rdata[rows[0] + xx] as i32
                    + vf8[1] as i32 * rdata[rows[1] + xx] as i32
                    + vf8[2] as i32 * rdata[rows[2] + xx] as i32
                    + vf8[3] as i32 * rdata[rows[3] + xx] as i32
                    + vf8[4] as i32 * rdata[rows[4] + xx] as i32
                    + vf8[5] as i32 * rdata[rows[5] + xx] as i32
                    + vf8[6] as i32 * rdata[rows[6] + xx] as i32
                    + vf8[7] as i32 * rdata[rows[7] + xx] as i32;
                drow[c] = ((vsum + 32) >> 6).clamp(0, 255) as u8;
            }
        }
        return;
    }

    // 2D separable: H pass (`u8 -> i16` via `vpmaddubsw`) + V pass (`i16 -> u8` via `vpmaddwd`).
    let hf8 = &HALF_SUBPEL_I8[filter_idx(filt[1], w)][hx];
    let vf16 = &SUBPEL_FILTERS[filter_idx(filt[0], h)][hy];
    let inside_x = ix - 3 >= 0 && ix + w as i32 + 4 <= last_x;
    let mut line = [0u8; 128 + 16];
    // the first and last rows are only for the outer taps
    let skip = (8 - taps(vf16)) / 2;
    let mut rows = skip..h + 7 - skip;
    #[cfg(target_arch = "x86_64")]
    if has_avx2 && w >= 4 {
        if let Some(src) = RefRows::new(rdata, rstride, (ix, last_x), (iy - 3, last_y), w) {
            // SAFETY: AVX2 checked once per frame.
            unsafe { horiz_block(&src, tmp, w, rows, hf8) };
            rows = 0..0;
        }
    }
    for r in rows {
        let yy = (iy + r as i32 - 3).clamp(0, last_y) as usize;
        let src_row = &rdata[yy * rstride..];
        let s: &[u8] = if inside_x && w >= 8 {
            &src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]
        } else if inside_x {
            line[..w + 7].copy_from_slice(&src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]);
            &line[..w + 7]
        } else {
            for c in 0..w + 7 {
                line[c] = src_row[(ix - 3 + c as i32).clamp(0, last_x) as usize];
            }
            &line[..w + 7]
        };
        let t = &mut tmp[r * w..(r + 1) * w];
        #[cfg(target_arch = "x86_64")]
        if has_avx2 && w >= 4 {
            // SAFETY: AVX2 checked once per frame; for `w == 4`, `s` points into `line`.
            unsafe { av1_horiz_u8_to_i16_avx2(s, t, hf8) };
            continue;
        }
        #[cfg(target_arch = "aarch64")]
        if w >= 4 {
            super::neon::horiz_row(s, t, hf8, taps(hf8), false);
            continue;
        }
        for c in 0..w {
            let hsum = hf8[0] as i32 * s[c] as i32
                + hf8[1] as i32 * s[c + 1] as i32
                + hf8[2] as i32 * s[c + 2] as i32
                + hf8[3] as i32 * s[c + 3] as i32
                + hf8[4] as i32 * s[c + 4] as i32
                + hf8[5] as i32 * s[c + 5] as i32
                + hf8[6] as i32 * s[c + 6] as i32
                + hf8[7] as i32 * s[c + 7] as i32;
            t[c] = ((hsum + 2) >> 2) as i16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2 && w >= 4 {
        // SAFETY: AVX2 checked once per frame; `tmp` has `(h + 7) * w`, `dst` covers `h` rows.
        unsafe { av1_vert_2d_i16_to_u8_avx2(tmp, dst, dstride, w, h, vf16) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if w >= 4 {
        super::neon::vert_i16(tmp, dst, dstride, w, h, vf16, taps(vf16), 11);
        return;
    }
    for r in 0..h {
        let drow = &mut dst[r * dstride..r * dstride + w];
        for c in 0..w {
            let s = vf16[0] as i32 * tmp[r * w + c] as i32
                + vf16[1] as i32 * tmp[(r + 1) * w + c] as i32
                + vf16[2] as i32 * tmp[(r + 2) * w + c] as i32
                + vf16[3] as i32 * tmp[(r + 3) * w + c] as i32
                + vf16[4] as i32 * tmp[(r + 4) * w + c] as i32
                + vf16[5] as i32 * tmp[(r + 5) * w + c] as i32
                + vf16[6] as i32 * tmp[(r + 6) * w + c] as i32
                + vf16[7] as i32 * tmp[(r + 7) * w + c] as i32;
            drow[c] = round2(s, 11).clamp(0, 255) as u8;
        }
    }
}

/// Unscaled 8-bit MC from `u8` reference into `i16` `pred16[l]` (for compound `r1=7`, or
/// interintra/OBMC/IntraBC `r1=11`).
#[allow(clippy::too_many_arguments)]
fn av1_unscaled_u8_to_i16(
    rdata: &[u8],
    rstride: usize,
    last_x: i32,
    last_y: i32,
    out: &mut [i16],
    tmp: &mut [i16],
    ix: i32,
    iy: i32,
    hx: usize,
    hy: usize,
    w: usize,
    h: usize,
    filt: [u8; 2],
    r1: u32,
    has_avx2: bool,
) {
    let (hcopy, vcopy) = (hx == 0, hy == 0);
    if hcopy && vcopy {
        let sh = 11 - r1; // 4 when r1=7 (compound), 0 when r1=11 (single)
        let inside = ix >= 0 && iy >= 0 && ix + w as i32 - 1 <= last_x && iy + h as i32 - 1 <= last_y;
        if inside {
            let (ux, uy) = (ix as usize, iy as usize);
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 8 {
                // SAFETY: AVX2 checked once per frame; `inside` guarantees bounds.
                unsafe { av1_copy_u8_shift_i16_avx2(&rdata[uy * rstride + ux..], rstride, out, w, h, sh) };
                return;
            }
            for r in 0..h {
                let srow = &rdata[(uy + r) * rstride + ux..];
                let drow = &mut out[r * w..r * w + w];
                for c in 0..w {
                    drow[c] = (srow[c] as i16) << sh;
                }
            }
        } else {
            for r in 0..h {
                let yy = (iy + r as i32).clamp(0, last_y) as usize;
                let srow = &rdata[yy * rstride..];
                let drow = &mut out[r * w..r * w + w];
                for c in 0..w {
                    drow[c] = (srow[(ix + c as i32).clamp(0, last_x) as usize] as i16) << sh;
                }
            }
        }
        return;
    }

    if vcopy {
        let hf8 = &HALF_SUBPEL_I8[filter_idx(filt[1], w)][hx];
        let inside_x = ix - 3 >= 0 && ix + w as i32 + 4 <= last_x;
        let mut line = [0u8; 128 + 16];
        let mut rows = 0..h;
        #[cfg(target_arch = "x86_64")]
        if has_avx2 && w >= 4 && r1 == 7 {
            if let Some(src) = RefRows::new(rdata, rstride, (ix, last_x), (iy, last_y), w) {
                // SAFETY: AVX2 checked once per frame; `round2(t << 7, 7) == t`.
                unsafe { horiz_block(&src, out, w, 0..h, hf8) };
                rows = 0..0;
            }
        }
        for r in rows {
            let yy = (iy + r as i32).clamp(0, last_y) as usize;
            let src_row = &rdata[yy * rstride..];
            let s: &[u8] = if inside_x && w >= 8 {
                &src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]
            } else if inside_x {
                line[..w + 7].copy_from_slice(&src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]);
                &line[..w + 7]
            } else {
                for c in 0..w + 7 {
                    line[c] = src_row[(ix - 3 + c as i32).clamp(0, last_x) as usize];
                }
                &line[..w + 7]
            };
            let drow = &mut out[r * w..(r + 1) * w];
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && w >= 4 {
                if r1 == 7 {
                    // SAFETY: AVX2 checked once per frame; `round2(t << 7, 7) == t`.
                    unsafe { av1_horiz_u8_to_i16_avx2(s, drow, hf8) };
                } else {
                    // SAFETY: AVX2 checked once per frame.
                    unsafe { av1_horiz_1d_u8_to_i16_r11_avx2(s, drow, hf8) };
                }
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if w >= 4 {
                super::neon::horiz_row(s, drow, hf8, taps(hf8), r1 != 7);
                continue;
            }
            for c in 0..w {
                let hsum = hf8[0] as i32 * s[c] as i32
                    + hf8[1] as i32 * s[c + 1] as i32
                    + hf8[2] as i32 * s[c + 2] as i32
                    + hf8[3] as i32 * s[c + 3] as i32
                    + hf8[4] as i32 * s[c + 4] as i32
                    + hf8[5] as i32 * s[c + 5] as i32
                    + hf8[6] as i32 * s[c + 6] as i32
                    + hf8[7] as i32 * s[c + 7] as i32;
                let t = (hsum + 2) >> 2;
                drow[c] = (if r1 == 7 { t } else { (t + 8) >> 4 }) as i16;
            }
        }
        return;
    }

    if hcopy {
        let vf8 = &HALF_SUBPEL_I8[filter_idx(filt[0], h)][hy];
        let inside_x = ix >= 0 && ix + w as i32 - 1 <= last_x;
        let mut rptrs = [std::ptr::null::<u8>(); 128 + 7];
        #[cfg(target_arch = "x86_64")]
        if inside_x && has_avx2 && w >= 4 {
            let ux = ix as usize;
            for (r, slot) in rptrs.iter_mut().enumerate().take(h + 7) {
                let yy = (iy + r as i32 - 3).clamp(0, last_y) as usize;
                *slot = unsafe { rdata.as_ptr().add(yy * rstride + ux) };
            }
            // SAFETY: AVX2 checked once per frame.
            unsafe { av1_vert_1d_u8_to_i16_avx2(&rptrs[..h + 7], out, w, h, vf8, r1) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if inside_x && w >= 4 {
            for (r, slot) in rptrs.iter_mut().enumerate().take(h + 7) {
                let yy = (iy + r as i32 - 3).clamp(0, last_y) as usize;
                *slot = rdata[yy * rstride + ix as usize..][..w].as_ptr();
            }
            // SAFETY: each row has `w` samples (sliced above).
            unsafe { super::neon::vert_u8(&rptrs[..h + 7], out, w, w, h, vf8, taps(vf8), if r1 == 7 { 2 } else { 6 }) };
            return;
        }
        let _ = (has_avx2, &rptrs);
        let (rnd, sh) = if r1 == 7 { (2, 2) } else { (32, 6) };
        for r in 0..h {
            let mut rows = [0usize; 8];
            for k in 0..8 {
                rows[k] = (iy + r as i32 + k as i32 - 3).clamp(0, last_y) as usize * rstride;
            }
            let drow = &mut out[r * w..r * w + w];
            for c in 0..w {
                let xx = (ix + c as i32).clamp(0, last_x) as usize;
                let vsum = vf8[0] as i32 * rdata[rows[0] + xx] as i32
                    + vf8[1] as i32 * rdata[rows[1] + xx] as i32
                    + vf8[2] as i32 * rdata[rows[2] + xx] as i32
                    + vf8[3] as i32 * rdata[rows[3] + xx] as i32
                    + vf8[4] as i32 * rdata[rows[4] + xx] as i32
                    + vf8[5] as i32 * rdata[rows[5] + xx] as i32
                    + vf8[6] as i32 * rdata[rows[6] + xx] as i32
                    + vf8[7] as i32 * rdata[rows[7] + xx] as i32;
                drow[c] = ((vsum + rnd) >> sh) as i16;
            }
        }
        return;
    }

    let hf8 = &HALF_SUBPEL_I8[filter_idx(filt[1], w)][hx];
    let vf16 = &SUBPEL_FILTERS[filter_idx(filt[0], h)][hy];
    let inside_x = ix - 3 >= 0 && ix + w as i32 + 4 <= last_x;
    let mut line = [0u8; 128 + 16];
    // the first and last rows are only for the outer taps
    let skip = (8 - taps(vf16)) / 2;
    let mut rows = skip..h + 7 - skip;
    #[cfg(target_arch = "x86_64")]
    if has_avx2 && w >= 4 {
        if let Some(src) = RefRows::new(rdata, rstride, (ix, last_x), (iy - 3, last_y), w) {
            // SAFETY: AVX2 checked once per frame.
            unsafe { horiz_block(&src, tmp, w, rows, hf8) };
            rows = 0..0;
        }
    }
    for r in rows {
        let yy = (iy + r as i32 - 3).clamp(0, last_y) as usize;
        let src_row = &rdata[yy * rstride..];
        let s: &[u8] = if inside_x && w >= 8 {
            &src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]
        } else if inside_x {
            line[..w + 7].copy_from_slice(&src_row[(ix - 3) as usize..(ix - 3) as usize + w + 7]);
            &line[..w + 7]
        } else {
            for c in 0..w + 7 {
                line[c] = src_row[(ix - 3 + c as i32).clamp(0, last_x) as usize];
            }
            &line[..w + 7]
        };
        let t = &mut tmp[r * w..(r + 1) * w];
        #[cfg(target_arch = "x86_64")]
        if has_avx2 && w >= 4 {
            // SAFETY: AVX2 checked once per frame.
            unsafe { av1_horiz_u8_to_i16_avx2(s, t, hf8) };
            continue;
        }
        #[cfg(target_arch = "aarch64")]
        if w >= 4 {
            super::neon::horiz_row(s, t, hf8, taps(hf8), false);
            continue;
        }
        for c in 0..w {
            let hsum = hf8[0] as i32 * s[c] as i32
                + hf8[1] as i32 * s[c + 1] as i32
                + hf8[2] as i32 * s[c + 2] as i32
                + hf8[3] as i32 * s[c + 3] as i32
                + hf8[4] as i32 * s[c + 4] as i32
                + hf8[5] as i32 * s[c + 5] as i32
                + hf8[6] as i32 * s[c + 6] as i32
                + hf8[7] as i32 * s[c + 7] as i32;
            t[c] = ((hsum + 2) >> 2) as i16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2 && w >= 4 {
        // SAFETY: AVX2 checked once per frame.
        unsafe { av1_vert_2d_i16_to_i16_avx2(tmp, out, w, h, vf16, r1) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if w >= 4 {
        super::neon::vert_i16(tmp, out, w, w, h, vf16, taps(vf16), r1);
        return;
    }
    for r in 0..h {
        for c in 0..w {
            let s = vf16[0] as i32 * tmp[r * w + c] as i32
                + vf16[1] as i32 * tmp[(r + 1) * w + c] as i32
                + vf16[2] as i32 * tmp[(r + 2) * w + c] as i32
                + vf16[3] as i32 * tmp[(r + 3) * w + c] as i32
                + vf16[4] as i32 * tmp[(r + 4) * w + c] as i32
                + vf16[5] as i32 * tmp[(r + 5) * w + c] as i32
                + vf16[6] as i32 * tmp[(r + 6) * w + c] as i32
                + vf16[7] as i32 * tmp[(r + 7) * w + c] as i32;
            out[r * w + c] = round2(s, r1) as i16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pack_i8_pair(a: i8, b: i8) -> i16 {
    ((a as u8 as u16) | ((b as u8 as u16) << 8)) as i16
}

/// How many of a filter's 8 taps do something, counted out from the middle: 4, 6 or 8. Only the
/// sharp filters have 8; the regular and smooth ones have 6, and those for narrow blocks 4.
#[inline]
fn taps<T: PartialEq + Default>(f: &[T; 8]) -> usize {
    let zero = |a: usize, b: usize| f[a] == T::default() && f[b] == T::default();
    match (zero(0, 7), zero(1, 6)) {
        (true, true) => 4,
        (true, false) => 6,
        _ => 8,
    }
}

/// The `N` middle taps of `hf` in pairs, for `vpmaddubsw`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn tap_pairs_i8<const N: usize>(hf: &[i8; 8]) -> [std::arch::x86_64::__m256i; 4] {
    std::array::from_fn(|i| {
        let t = (8 - N) / 2 + 2 * i;
        std::arch::x86_64::_mm256_set1_epi16(if 2 * i < N { pack_i8_pair(hf[t], hf[t + 1]) } else { 0 })
    })
}

/// `rnd` plus the `N`-tap sums at every second sample from `p` on.
///
/// # Safety
/// `p` must have 38 readable bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn h_sums_256<const N: usize>(p: *const u8, k: &[std::arch::x86_64::__m256i; 4], rnd: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let mut acc = rnd;
    for i in 0..N / 2 {
        acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_loadu_si256(p.add((8 - N) / 2 + 2 * i).cast()), k[i]));
    }
    acc
}

/// `h_sums_256` for 8 sums, or if not `FULL` for 4 of them.
///
/// # Safety
/// `p` must have 22 readable bytes, or 14 if not `FULL`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn h_sums_128<const N: usize, const FULL: bool>(p: *const u8, k: &[std::arch::x86_64::__m256i; 4], rnd: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let mut acc = rnd;
    for i in 0..N / 2 {
        let q = p.add((8 - N) / 2 + 2 * i);
        let v = if FULL { _mm_loadu_si128(q.cast()) } else { _mm_loadl_epi64(q.cast()) };
        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(v, _mm256_castsi256_si128(k[i])));
    }
    acc
}

/// Where the filters may read a block's rows straight from the reference.
#[cfg(target_arch = "x86_64")]
struct RefRows<'a> {
    data: &'a [u8],
    stride: usize,
    /// The first sample a filter reads in each row.
    x: usize,
    /// The first row, and the last that the reference has.
    y: i32,
    last_y: i32,
}

#[cfg(target_arch = "x86_64")]
impl<'a> RefRows<'a> {
    /// For rows of `w` from column `ix - 3` on, if they and what the filters read past them lie
    /// inside the reference; `last_x` is its last column.
    #[inline]
    fn new(data: &'a [u8], stride: usize, (ix, last_x): (i32, i32), (y, last_y): (i32, i32), w: usize) -> Option<Self> {
        // a block of 4 is read 8 samples at a time
        (ix >= 3 && ix + w.max(8) as i32 + 4 <= last_x).then(|| RefRows { data, stride, x: (ix - 3) as usize, y, last_y })
    }

    /// Row `r`'s first `w + 7` samples (15 for a `w` below 8).
    #[inline]
    fn row(&self, r: usize, w: usize) -> *const u8 {
        let at = (self.y + r as i32).clamp(0, self.last_y) as usize * self.stride + self.x;
        self.data[at..at + w.max(8) + 7].as_ptr()
    }
}

/// `av1_horiz_u8_to_i16_avx2` for the rows `rows` of a block, into the same rows of `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horiz_block(src: &RefRows, dst: &mut [i16], w: usize, rows: std::ops::Range<usize>, hf: &[i8; 8]) {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn run<const N: usize>(src: &RefRows, dst: &mut [i16], w: usize, rows: std::ops::Range<usize>, hf: &[i8; 8]) {
        let k = tap_pairs_i8::<N>(hf);
        for r in rows {
            horiz_row::<N>(src.row(r, w), &mut dst[r * w..][..w], &k);
        }
    }
    match taps(hf) {
        4 => run::<4>(src, dst, w, rows, hf),
        6 => run::<6>(src, dst, w, rows, hf),
        _ => run::<8>(src, dst, w, rows, hf),
    }
}

/// 32-wide `vpmaddubsw` horizontal filter `u8 -> i16` (`(H + 2) >> 2`, exact for all AV1 filters).
/// `src` starts 3 samples to the left and has 7 more than `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_horiz_u8_to_i16_avx2(src: &[u8], dst: &mut [i16], hf: &[i8; 8]) {
    match taps(hf) {
        4 => horiz_row::<4>(src.as_ptr(), dst, &tap_pairs_i8::<4>(hf)),
        6 => horiz_row::<6>(src.as_ptr(), dst, &tap_pairs_i8::<6>(hf)),
        _ => horiz_row::<8>(src.as_ptr(), dst, &tap_pairs_i8::<8>(hf)),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn horiz_row<const N: usize>(sp: *const u8, dst: &mut [i16], k: &[std::arch::x86_64::__m256i; 4]) {
    use std::arch::x86_64::*;
    let w = dst.len();
    let dp = dst.as_mut_ptr();
    let v2 = _mm256_set1_epi16(2);
    let mut c = 0usize;
    while c + 32 <= w {
        let even = _mm256_srai_epi16::<2>(h_sums_256::<N>(sp.add(c), k, v2));
        let odd = _mm256_srai_epi16::<2>(h_sums_256::<N>(sp.add(c + 1), k, v2));
        let lo = _mm256_unpacklo_epi16(even, odd);
        let hi = _mm256_unpackhi_epi16(even, odd);
        _mm256_storeu_si256(dp.add(c).cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
        _mm256_storeu_si256(dp.add(c + 16).cast(), _mm256_permute2x128_si256::<0x31>(lo, hi));
        c += 32;
    }
    let v2 = _mm256_castsi256_si128(v2);
    if c + 16 <= w {
        let even = _mm_srai_epi16::<2>(h_sums_128::<N, true>(sp.add(c), k, v2));
        let odd = _mm_srai_epi16::<2>(h_sums_128::<N, true>(sp.add(c + 1), k, v2));
        _mm_storeu_si128(dp.add(c).cast(), _mm_unpacklo_epi16(even, odd));
        _mm_storeu_si128(dp.add(c + 8).cast(), _mm_unpackhi_epi16(even, odd));
        c += 16;
    }
    while c + 4 <= w {
        let even = _mm_srai_epi16::<2>(h_sums_128::<N, false>(sp.add(c), k, v2));
        let odd = _mm_srai_epi16::<2>(h_sums_128::<N, false>(sp.add(c + 1), k, v2));
        let v = _mm_unpacklo_epi16(even, odd);
        if c + 8 <= w {
            _mm_storeu_si128(dp.add(c).cast(), v);
            c += 8;
        } else {
            _mm_storel_epi64(dp.add(c).cast(), v);
            c += 4;
        }
    }
}

/// 32-wide `vpmaddubsw` 1D horizontal uni-pred directly `u8 -> u8` (ZERO cross-lane permutes!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_horiz_1d_u8_to_u8_avx2(src: &[u8], dst: &mut [u8], hf: &[i8; 8]) {
    match taps(hf) {
        4 => horiz_1d_u8_to_u8::<4>(src, dst, hf),
        6 => horiz_1d_u8_to_u8::<6>(src, dst, hf),
        _ => horiz_1d_u8_to_u8::<8>(src, dst, hf),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horiz_1d_u8_to_u8<const N: usize>(src: &[u8], dst: &mut [u8], hf: &[i8; 8]) {
    use std::arch::x86_64::*;
    let w = dst.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let k = tap_pairs_i8::<N>(hf);
    // (((H + 2) >> 2) + 8) >> 4 is (H + 34) >> 6
    let rnd = _mm256_set1_epi16(34);
    let mut c = 0usize;
    while c + 32 <= w {
        let even = _mm256_srai_epi16::<6>(h_sums_256::<N>(sp.add(c), &k, rnd));
        let odd = _mm256_srai_epi16::<6>(h_sums_256::<N>(sp.add(c + 1), &k, rnd));
        let lo = _mm256_unpacklo_epi16(even, odd);
        let hi = _mm256_unpackhi_epi16(even, odd);
        // `lo`=[0..8|16..24], `hi`=[8..16|24..32] -> `packus_epi16(lo, hi)`=[0..32] linearly!
        _mm256_storeu_si256(dp.add(c).cast(), _mm256_packus_epi16(lo, hi));
        c += 32;
    }
    let rnd = _mm256_castsi256_si128(rnd);
    if c + 16 <= w {
        let even = _mm_srai_epi16::<6>(h_sums_128::<N, true>(sp.add(c), &k, rnd));
        let odd = _mm_srai_epi16::<6>(h_sums_128::<N, true>(sp.add(c + 1), &k, rnd));
        _mm_storeu_si128(dp.add(c).cast(), _mm_packus_epi16(_mm_unpacklo_epi16(even, odd), _mm_unpackhi_epi16(even, odd)));
        c += 16;
    }
    while c + 4 <= w {
        let even = _mm_srai_epi16::<6>(h_sums_128::<N, false>(sp.add(c), &k, rnd));
        let odd = _mm_srai_epi16::<6>(h_sums_128::<N, false>(sp.add(c + 1), &k, rnd));
        let v = _mm_unpacklo_epi16(even, odd);
        let v = _mm_packus_epi16(v, v);
        if c + 8 <= w {
            _mm_storel_epi64(dp.add(c).cast(), v);
            c += 8;
        } else {
            dp.add(c).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v));
            c += 4;
        }
    }
}

/// 32-wide `vpmaddubsw` 1D horizontal filter `u8 -> i16` with `r1 = 11` (for interintra/OBMC).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_horiz_1d_u8_to_i16_r11_avx2(src: &[u8], dst: &mut [i16], hf: &[i8; 8]) {
    use std::arch::x86_64::*;
    av1_horiz_u8_to_i16_avx2(src, dst, hf);
    let dp = dst.as_mut_ptr();
    let w = dst.len();
    let v8 = _mm256_set1_epi16(8);
    let mut c = 0usize;
    while c + 16 <= w {
        let x = _mm256_loadu_si256(dp.add(c).cast());
        _mm256_storeu_si256(dp.add(c).cast(), _mm256_srai_epi16::<4>(_mm256_add_epi16(x, v8)));
        c += 16;
    }
    while c < w {
        *dp.add(c) = (*dp.add(c) + 8) >> 4;
        c += 1;
    }
}

/// 32-wide `vpmaddubsw` 1D vertical uni-pred directly `u8 -> u8` (`(V_half + 32) >> 6`, ZERO permutes!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_vert_1d_u8_to_u8_avx2(rptrs: &[*const u8], dst: &mut [u8], dstride: usize, w: usize, h: usize, vf: &[i8; 8]) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let k01 = _mm256_set1_epi16(pack_i8_pair(vf[0], vf[1]));
    let k23 = _mm256_set1_epi16(pack_i8_pair(vf[2], vf[3]));
    let k45 = _mm256_set1_epi16(pack_i8_pair(vf[4], vf[5]));
    let k67 = _mm256_set1_epi16(pack_i8_pair(vf[6], vf[7]));
    let v32 = _mm256_set1_epi16(32);

    let mut c = 0usize;
    while c + 32 <= w {
        let mut r0 = _mm256_loadu_si256(rptrs[0].add(c).cast());
        let mut r1 = _mm256_loadu_si256(rptrs[1].add(c).cast());
        let mut r2 = _mm256_loadu_si256(rptrs[2].add(c).cast());
        let mut r3 = _mm256_loadu_si256(rptrs[3].add(c).cast());
        let mut r4 = _mm256_loadu_si256(rptrs[4].add(c).cast());
        let mut r5 = _mm256_loadu_si256(rptrs[5].add(c).cast());
        let mut r6 = _mm256_loadu_si256(rptrs[6].add(c).cast());
        for j in 0..h {
            let r7 = _mm256_loadu_si256(rptrs[j + 7].add(c).cast());
            let mut lo = _mm256_add_epi16(v32, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r0, r1), k01));
            let mut hi = _mm256_add_epi16(v32, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r0, r1), k01));
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r2, r3), k23));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r2, r3), k23));
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r4, r5), k45));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r4, r5), k45));
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r6, r7), k67));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r6, r7), k67));
            lo = _mm256_srai_epi16::<6>(lo);
            hi = _mm256_srai_epi16::<6>(hi);
            _mm256_storeu_si256(dp.add(j * dstride + c).cast(), _mm256_packus_epi16(lo, hi));
            r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
        c += 32;
    }
    let q01 = _mm256_castsi256_si128(k01);
    let q23 = _mm256_castsi256_si128(k23);
    let q45 = _mm256_castsi256_si128(k45);
    let q67 = _mm256_castsi256_si128(k67);
    let v32_128 = _mm256_castsi256_si128(v32);
    if c + 16 <= w {
        let mut r0 = _mm_loadu_si128(rptrs[0].add(c).cast());
        let mut r1 = _mm_loadu_si128(rptrs[1].add(c).cast());
        let mut r2 = _mm_loadu_si128(rptrs[2].add(c).cast());
        let mut r3 = _mm_loadu_si128(rptrs[3].add(c).cast());
        let mut r4 = _mm_loadu_si128(rptrs[4].add(c).cast());
        let mut r5 = _mm_loadu_si128(rptrs[5].add(c).cast());
        let mut r6 = _mm_loadu_si128(rptrs[6].add(c).cast());
        for j in 0..h {
            let r7 = _mm_loadu_si128(rptrs[j + 7].add(c).cast());
            let mut lo = _mm_add_epi16(v32_128, _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), q01));
            let mut hi = _mm_add_epi16(v32_128, _mm_maddubs_epi16(_mm_unpackhi_epi8(r0, r1), q01));
            lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), q23));
            hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r2, r3), q23));
            lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), q45));
            hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r4, r5), q45));
            lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), q67));
            hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r6, r7), q67));
            _mm_storeu_si128(dp.add(j * dstride + c).cast(), _mm_packus_epi16(_mm_srai_epi16::<6>(lo), _mm_srai_epi16::<6>(hi)));
            r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
        c += 16;
    }
    if c + 8 <= w {
        let mut r0 = _mm_loadl_epi64(rptrs[0].add(c).cast());
        let mut r1 = _mm_loadl_epi64(rptrs[1].add(c).cast());
        let mut r2 = _mm_loadl_epi64(rptrs[2].add(c).cast());
        let mut r3 = _mm_loadl_epi64(rptrs[3].add(c).cast());
        let mut r4 = _mm_loadl_epi64(rptrs[4].add(c).cast());
        let mut r5 = _mm_loadl_epi64(rptrs[5].add(c).cast());
        let mut r6 = _mm_loadl_epi64(rptrs[6].add(c).cast());
        for j in 0..h {
            let r7 = _mm_loadl_epi64(rptrs[j + 7].add(c).cast());
            let mut acc = _mm_add_epi16(v32_128, _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), q01));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), q23));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), q45));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), q67));
            let s = _mm_srai_epi16::<6>(acc);
            _mm_storel_epi64(dp.add(j * dstride + c).cast(), _mm_packus_epi16(s, s));
            r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
        c += 8;
    }
    if c + 4 <= w {
        let load4 = |p: *const u8| _mm_cvtsi32_si128((p as *const i32).read_unaligned());
        let mut r0 = load4(rptrs[0].add(c));
        let mut r1 = load4(rptrs[1].add(c));
        let mut r2 = load4(rptrs[2].add(c));
        let mut r3 = load4(rptrs[3].add(c));
        let mut r4 = load4(rptrs[4].add(c));
        let mut r5 = load4(rptrs[5].add(c));
        let mut r6 = load4(rptrs[6].add(c));
        for j in 0..h {
            let r7 = load4(rptrs[j + 7].add(c));
            let mut acc = _mm_add_epi16(v32_128, _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), q01));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), q23));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), q45));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), q67));
            let s = _mm_srai_epi16::<6>(acc);
            (dp.add(j * dstride + c) as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(s, s)));
            r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
    }
}

/// 32-wide `vpmaddubsw` 1D vertical filter `u8 -> i16` (`r1 = 7` compound or `r1 = 11` single).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_vert_1d_u8_to_i16_avx2(rptrs: &[*const u8], out: &mut [i16], w: usize, h: usize, vf: &[i8; 8], r1: u32) {
    use std::arch::x86_64::*;
    let op = out.as_mut_ptr();
    let k01 = _mm256_set1_epi16(pack_i8_pair(vf[0], vf[1]));
    let k23 = _mm256_set1_epi16(pack_i8_pair(vf[2], vf[3]));
    let k45 = _mm256_set1_epi16(pack_i8_pair(vf[4], vf[5]));
    let k67 = _mm256_set1_epi16(pack_i8_pair(vf[6], vf[7]));
    let vrnd = _mm256_set1_epi16(if r1 == 7 { 2 } else { 32 });
    let is_r7 = r1 == 7;

    let mut c = 0usize;
    while c + 32 <= w {
        let mut r0 = _mm256_loadu_si256(rptrs[0].add(c).cast());
        let mut r1v = _mm256_loadu_si256(rptrs[1].add(c).cast());
        let mut r2 = _mm256_loadu_si256(rptrs[2].add(c).cast());
        let mut r3 = _mm256_loadu_si256(rptrs[3].add(c).cast());
        let mut r4 = _mm256_loadu_si256(rptrs[4].add(c).cast());
        let mut r5 = _mm256_loadu_si256(rptrs[5].add(c).cast());
        let mut r6 = _mm256_loadu_si256(rptrs[6].add(c).cast());
        for j in 0..h {
            let r7 = _mm256_loadu_si256(rptrs[j + 7].add(c).cast());
            let mut lo = _mm256_add_epi16(vrnd, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r0, r1v), k01));
            let mut hi = _mm256_add_epi16(vrnd, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r0, r1v), k01));
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r2, r3), k23));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r2, r3), k23));
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r4, r5), k45));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r4, r5), k45));
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r6, r7), k67));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r6, r7), k67));
            let (sl, sh) = if is_r7 { (_mm256_srai_epi16::<2>(lo), _mm256_srai_epi16::<2>(hi)) } else { (_mm256_srai_epi16::<6>(lo), _mm256_srai_epi16::<6>(hi)) };
            _mm256_storeu_si256(op.add(j * w + c).cast(), _mm256_permute2x128_si256::<0x20>(sl, sh));
            _mm256_storeu_si256(op.add(j * w + c + 16).cast(), _mm256_permute2x128_si256::<0x31>(sl, sh));
            r0 = r1v; r1v = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
        c += 32;
    }
    let q01 = _mm256_castsi256_si128(k01);
    let q23 = _mm256_castsi256_si128(k23);
    let q45 = _mm256_castsi256_si128(k45);
    let q67 = _mm256_castsi256_si128(k67);
    let vrnd128 = _mm256_castsi256_si128(vrnd);
    if c + 16 <= w {
        let mut r0 = _mm_loadu_si128(rptrs[0].add(c).cast());
        let mut r1v = _mm_loadu_si128(rptrs[1].add(c).cast());
        let mut r2 = _mm_loadu_si128(rptrs[2].add(c).cast());
        let mut r3 = _mm_loadu_si128(rptrs[3].add(c).cast());
        let mut r4 = _mm_loadu_si128(rptrs[4].add(c).cast());
        let mut r5 = _mm_loadu_si128(rptrs[5].add(c).cast());
        let mut r6 = _mm_loadu_si128(rptrs[6].add(c).cast());
        for j in 0..h {
            let r7 = _mm_loadu_si128(rptrs[j + 7].add(c).cast());
            let mut lo = _mm_add_epi16(vrnd128, _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1v), q01));
            let mut hi = _mm_add_epi16(vrnd128, _mm_maddubs_epi16(_mm_unpackhi_epi8(r0, r1v), q01));
            lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), q23));
            hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r2, r3), q23));
            lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), q45));
            hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r4, r5), q45));
            lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), q67));
            hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r6, r7), q67));
            let (sl, sh) = if is_r7 { (_mm_srai_epi16::<2>(lo), _mm_srai_epi16::<2>(hi)) } else { (_mm_srai_epi16::<6>(lo), _mm_srai_epi16::<6>(hi)) };
            _mm_storeu_si128(op.add(j * w + c).cast(), sl);
            _mm_storeu_si128(op.add(j * w + c + 8).cast(), sh);
            r0 = r1v; r1v = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
        c += 16;
    }
    if c + 8 <= w {
        let mut r0 = _mm_loadl_epi64(rptrs[0].add(c).cast());
        let mut r1v = _mm_loadl_epi64(rptrs[1].add(c).cast());
        let mut r2 = _mm_loadl_epi64(rptrs[2].add(c).cast());
        let mut r3 = _mm_loadl_epi64(rptrs[3].add(c).cast());
        let mut r4 = _mm_loadl_epi64(rptrs[4].add(c).cast());
        let mut r5 = _mm_loadl_epi64(rptrs[5].add(c).cast());
        let mut r6 = _mm_loadl_epi64(rptrs[6].add(c).cast());
        for j in 0..h {
            let r7 = _mm_loadl_epi64(rptrs[j + 7].add(c).cast());
            let mut acc = _mm_add_epi16(vrnd128, _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1v), q01));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), q23));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), q45));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), q67));
            let s = if is_r7 { _mm_srai_epi16::<2>(acc) } else { _mm_srai_epi16::<6>(acc) };
            _mm_storeu_si128(op.add(j * w + c).cast(), s);
            r0 = r1v; r1v = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
        c += 8;
    }
    if c + 4 <= w {
        let load4 = |p: *const u8| _mm_cvtsi32_si128((p as *const i32).read_unaligned());
        let mut r0 = load4(rptrs[0].add(c));
        let mut r1v = load4(rptrs[1].add(c));
        let mut r2 = load4(rptrs[2].add(c));
        let mut r3 = load4(rptrs[3].add(c));
        let mut r4 = load4(rptrs[4].add(c));
        let mut r5 = load4(rptrs[5].add(c));
        let mut r6 = load4(rptrs[6].add(c));
        for j in 0..h {
            let r7 = load4(rptrs[j + 7].add(c));
            let mut acc = _mm_add_epi16(vrnd128, _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1v), q01));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), q23));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), q45));
            acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), q67));
            let s = if is_r7 { _mm_srai_epi16::<2>(acc) } else { _mm_srai_epi16::<6>(acc) };
            _mm_storel_epi64(op.add(j * w + c).cast(), s);
            r0 = r1v; r1v = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
    }
}

/// 2D vertical filter `i16 -> u8` (`r1 = 11`) straight into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_vert_2d_i16_to_u8_avx2(tmp: &[i16], dst: &mut [u8], dstride: usize, w: usize, h: usize, vf: &[i16; 8]) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    vert_2d(tmp, w, h, vf, 11, |j, c, n, v| {
        let v = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let d = dp.add(j * dstride + c);
        match n {
            16 => _mm_storeu_si128(d.cast(), v),
            8 => _mm_storel_epi64(d.cast(), v),
            _ => d.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v)),
        }
    });
}

/// 2D vertical filter `i16 -> i16` (`r1 = 7` compound or `r1 = 11` single).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_vert_2d_i16_to_i16_avx2(tmp: &[i16], out: &mut [i16], w: usize, h: usize, vf: &[i16; 8], r1: u32) {
    use std::arch::x86_64::*;
    let op = out.as_mut_ptr();
    vert_2d(tmp, w, h, vf, r1, |j, c, n, v| {
        let d = op.add(j * w + c);
        match n {
            16 => _mm256_storeu_si256(d.cast(), v),
            8 => _mm_storeu_si128(d.cast(), _mm256_castsi256_si128(v)),
            _ => _mm_storel_epi64(d.cast(), _mm256_castsi256_si128(v)),
        }
    });
}

/// The vertical pass over the `h + 7` rows of `w` in `tmp`, of which it reads only those that `vf`
/// has taps for. `store(row, column, n, v)` gets each `n` (16, 8 or 4) samples, rounded by `r1`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn vert_2d(tmp: &[i16], w: usize, h: usize, vf: &[i16; 8], r1: u32, store: impl Fn(usize, usize, usize, std::arch::x86_64::__m256i)) {
    match taps(vf) {
        4 => vert_2d_taps::<4, 3>(tmp, w, h, vf, r1, store),
        6 => vert_2d_taps::<6, 5>(tmp, w, h, vf, r1, store),
        _ => vert_2d_taps::<8, 7>(tmp, w, h, vf, r1, store),
    }
}

/// `vert_2d` with `N` taps; `M` is `N - 1`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn vert_2d_taps<const N: usize, const M: usize>(tmp: &[i16], w: usize, h: usize, vf: &[i16; 8], r1: u32, store: impl Fn(usize, usize, usize, std::arch::x86_64::__m256i)) {
    use std::arch::x86_64::*;
    let first = (8 - N) / 2;
    debug_assert!(tmp.len() >= (h + 7) * w);
    let tp = tmp.as_ptr().add(first * w);
    let k: [__m256i; 4] = std::array::from_fn(|i| {
        let pair = |t: usize| (vf[t] as u16 as u32 | (vf[t + 1] as u16 as u32) << 16) as i32;
        _mm256_set1_epi32(if 2 * i < N { pair(first + 2 * i) } else { 0 })
    });
    let rnd = _mm256_set1_epi32(1 << (r1 - 1));
    let sh = _mm_cvtsi32_si128(r1 as i32);
    let mut c = 0usize;
    while c + 4 <= w {
        let n = match w - c {
            16.. => 16,
            8.. => 8,
            _ => 4,
        };
        let load = |r: usize| {
            let p = tp.add(r * w + c);
            match n {
                16 => _mm256_loadu_si256(p.cast()),
                8 => _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
                _ => _mm256_castsi128_si256(_mm_loadl_epi64(p.cast())),
            }
        };
        let out = |lo: __m256i, hi: __m256i| _mm256_packs_epi32(_mm256_sra_epi32(lo, sh), _mm256_sra_epi32(hi, sh));
        if N == 8 {
            // the pairs below would not fit in the registers
            let mut rows: [__m256i; N] = std::array::from_fn(|i| load(i.saturating_sub(1)));
            for j in 0..h {
                for i in 1..N {
                    rows[i - 1] = rows[i];
                }
                rows[N - 1] = load(j + N - 1);
                let (mut lo, mut hi) = (rnd, rnd);
                for i in 0..N / 2 {
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(rows[2 * i], rows[2 * i + 1]), k[i]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(rows[2 * i], rows[2 * i + 1]), k[i]));
                }
                store(j, c, n, out(lo, hi));
            }
            c += n;
            continue;
        }
        // Rows `j + i` and `j + i + 1` interleaved, for each `i`: a row's pairs are those of the row
        // before moved up by one, and one new one.
        let mut last = load(0);
        let mut pairs = [(_mm256_setzero_si256(), _mm256_setzero_si256()); M];
        for (i, p) in pairs.iter_mut().enumerate().skip(1) {
            let next = load(i);
            *p = (_mm256_unpacklo_epi16(last, next), _mm256_unpackhi_epi16(last, next));
            last = next;
        }
        for j in 0..h {
            for i in 1..M {
                pairs[i - 1] = pairs[i];
            }
            let next = load(j + N - 1);
            pairs[M - 1] = (_mm256_unpacklo_epi16(last, next), _mm256_unpackhi_epi16(last, next));
            last = next;
            let (mut lo, mut hi) = (rnd, rnd);
            for i in 0..N / 2 {
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(pairs[2 * i].0, k[i]));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(pairs[2 * i].1, k[i]));
            }
            store(j, c, n, out(lo, hi));
        }
        c += n;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_copy_u8_shift_i16_avx2(src: &[u8], sstride: usize, dst: &mut [i16], w: usize, h: usize, sh: u32) {
    use std::arch::x86_64::*;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let vsh = _mm_cvtsi32_si128(sh as i32);
    for r in 0..h {
        let sr = sp.add(r * sstride);
        let dr = dp.add(r * w);
        let mut c = 0usize;
        while c + 16 <= w {
            let v = _mm256_cvtepu8_epi16(_mm_loadu_si128(sr.add(c).cast()));
            _mm256_storeu_si256(dr.add(c).cast(), _mm256_sll_epi16(v, vsh));
            c += 16;
        }
        if c + 8 <= w {
            let v = _mm_cvtepu8_epi16(_mm_loadl_epi64(sr.add(c).cast()));
            _mm_storeu_si128(dr.add(c).cast(), _mm_sll_epi16(v, vsh));
            c += 8;
        }
        while c < w {
            *dr.add(c) = (*sr.add(c) as i16) << sh;
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_store_clamp_i16_u8_avx2(src: &[i16], dst: &mut [u8], stride: usize, w: usize, h: usize) {
    use std::arch::x86_64::*;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    for r in 0..h {
        let sr = sp.add(r * w);
        let dr = dp.add(r * stride);
        let mut c = 0usize;
        while c + 32 <= w {
            let a = _mm256_loadu_si256(sr.add(c).cast());
            let b = _mm256_loadu_si256(sr.add(c + 16).cast());
            let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(a, b));
            _mm256_storeu_si256(dr.add(c).cast(), p);
            c += 32;
        }
        if c + 16 <= w {
            let a = _mm_loadu_si128(sr.add(c).cast());
            let b = _mm_loadu_si128(sr.add(c + 8).cast());
            _mm_storeu_si128(dr.add(c).cast(), _mm_packus_epi16(a, b));
            c += 16;
        }
        if c + 8 <= w {
            let a = _mm_loadu_si128(sr.add(c).cast());
            _mm_storel_epi64(dr.add(c).cast(), _mm_packus_epi16(a, a));
            c += 8;
        }
        while c < w {
            *dr.add(c) = (*sr.add(c)).clamp(0, 255) as u8;
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_compound_avg_i16_u8_avx2(p0: &[i16], p1: &[i16], dst: &mut [u8], stride: usize, w: usize, h: usize, sh: u32) {
    use std::arch::x86_64::*;
    let s0 = p0.as_ptr();
    let s1 = p1.as_ptr();
    let dp = dst.as_mut_ptr();
    let rnd = if sh == 0 { 0 } else { 1i16 << (sh - 1) };
    let vrnd = _mm256_set1_epi16(rnd);
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let vrnd128 = _mm256_castsi256_si128(vrnd);
    for r in 0..h {
        let a0 = s0.add(r * w);
        let a1 = s1.add(r * w);
        let dr = dp.add(r * stride);
        let mut c = 0usize;
        while c + 32 <= w {
            let v0 = _mm256_sra_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_loadu_si256(a0.add(c).cast()), _mm256_loadu_si256(a1.add(c).cast())), vrnd), vsh);
            let v1 = _mm256_sra_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_loadu_si256(a0.add(c + 16).cast()), _mm256_loadu_si256(a1.add(c + 16).cast())), vrnd), vsh);
            _mm256_storeu_si256(dr.add(c).cast(), _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(v0, v1)));
            c += 32;
        }
        if c + 16 <= w {
            let v = _mm256_sra_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_loadu_si256(a0.add(c).cast()), _mm256_loadu_si256(a1.add(c).cast())), vrnd), vsh);
            _mm_storeu_si128(dr.add(c).cast(), _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)));
            c += 16;
        }
        if c + 8 <= w {
            let v = _mm_sra_epi16(_mm_add_epi16(_mm_add_epi16(_mm_loadu_si128(a0.add(c).cast()), _mm_loadu_si128(a1.add(c).cast())), vrnd128), vsh);
            _mm_storel_epi64(dr.add(c).cast(), _mm_packus_epi16(v, v));
            c += 8;
        }
        if c + 4 <= w {
            let v = _mm_sra_epi16(_mm_add_epi16(_mm_add_epi16(_mm_loadl_epi64(a0.add(c).cast()), _mm_loadl_epi64(a1.add(c).cast())), vrnd128), vsh);
            (dr.add(c) as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(v, v)));
            c += 4;
        }
        while c < w {
            *dr.add(c) = round2(*a0.add(c) as i32 + *a1.add(c) as i32, sh).clamp(0, 255) as u8;
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn av1_compound_dist_i16_u8_avx2(p0: &[i16], p1: &[i16], dst: &mut [u8], stride: usize, w: usize, h: usize, fw: i32, bw: i32, sh: u32) {
    use std::arch::x86_64::*;
    let s0 = p0.as_ptr();
    let s1 = p1.as_ptr();
    let dp = dst.as_mut_ptr();
    let rnd = if sh == 0 { 0 } else { 1i32 << (sh - 1) };
    let k = _mm256_set1_epi32(((fw as u16 as u32) | ((bw as u16 as u32) << 16)) as i32);
    let vrnd = _mm256_set1_epi32(rnd);
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let k128 = _mm256_castsi256_si128(k);
    let vrnd128 = _mm256_castsi256_si128(vrnd);
    for r in 0..h {
        let a0 = s0.add(r * w);
        let a1 = s1.add(r * w);
        let dr = dp.add(r * stride);
        let mut c = 0usize;
        while c + 16 <= w {
            let x0 = _mm256_loadu_si256(a0.add(c).cast());
            let x1 = _mm256_loadu_si256(a1.add(c).cast());
            let lo = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(x0, x1), k), vrnd), vsh);
            let hi = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(x0, x1), k), vrnd), vsh);
            let p16 = _mm256_packs_epi32(lo, hi);
            _mm_storeu_si128(dr.add(c).cast(), _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16)));
            c += 16;
        }
        if c + 8 <= w {
            let x0 = _mm_loadu_si128(a0.add(c).cast());
            let x1 = _mm_loadu_si128(a1.add(c).cast());
            let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(x0, x1), k128), vrnd128), vsh);
            let hi = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(x0, x1), k128), vrnd128), vsh);
            let p16 = _mm_packs_epi32(lo, hi);
            _mm_storel_epi64(dr.add(c).cast(), _mm_packus_epi16(p16, p16));
            c += 8;
        }
        if c + 4 <= w {
            let x0 = _mm_loadl_epi64(a0.add(c).cast());
            let x1 = _mm_loadl_epi64(a1.add(c).cast());
            let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(x0, x1), k128), vrnd128), vsh);
            let p16 = _mm_packs_epi32(lo, lo);
            (dr.add(c) as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)));
            c += 4;
        }
        while c < w {
            *dr.add(c) = round2(fw * *a0.add(c) as i32 + bw * *a1.add(c) as i32, sh).clamp(0, 255) as u8;
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn av1_diffwtd_mask_i16_avx2(p0: &[i16], p1: &[i16], mask: &mut [u8], n: usize, sh: u32, inv: bool) {
    use std::arch::x86_64::*;
    let s0 = p0.as_ptr();
    let s1 = p1.as_ptr();
    let mp = mask.as_mut_ptr();
    let rnd = if sh == 0 { 0 } else { 1i16 << (sh - 1) };
    let vrnd = _mm256_set1_epi16(rnd);
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let v38 = _mm256_set1_epi16(38);
    let v64 = _mm256_set1_epi16(64);
    let mut i = 0usize;
    while i + 16 <= n {
        let diff = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_loadu_si256(s0.add(i).cast()), _mm256_loadu_si256(s1.add(i).cast())));
        let d = _mm256_sra_epi16(_mm256_add_epi16(diff, vrnd), vsh);
        let mut v = _mm256_min_epi16(_mm256_add_epi16(v38, _mm256_srai_epi16::<4>(d)), v64);
        if inv {
            v = _mm256_sub_epi16(v64, v);
        }
        _mm_storeu_si128(mp.add(i).cast(), _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)));
        i += 16;
    }
    while i < n {
        let d = round2((*s0.add(i) as i32 - *s1.add(i) as i32).abs(), sh);
        let v = (38 + d / 16).clamp(0, 64) as u8;
        *mp.add(i) = if inv { 64 - v } else { v };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn av1_mask_blend_full_i16_u8_avx2(p0: &[i16], p1: &[i16], mk: &[u8], ms: usize, dst: &mut [u8], stride: usize, w: usize, h: usize, sh: u32) {
    use std::arch::x86_64::*;
    let s0 = p0.as_ptr();
    let s1 = p1.as_ptr();
    let mp = mk.as_ptr();
    let dp = dst.as_mut_ptr();
    let rnd = if sh == 0 { 0 } else { 1i32 << (sh - 1) };
    let vrnd = _mm256_set1_epi32(rnd);
    let vsh = _mm_cvtsi32_si128(sh as i32);
    let v64 = _mm256_set1_epi16(64);
    let vrnd128 = _mm256_castsi256_si128(vrnd);
    let v64_128 = _mm256_castsi256_si128(v64);
    for r in 0..h {
        let a0 = s0.add(r * w);
        let a1 = s1.add(r * w);
        let mr = mp.add(r * ms);
        let dr = dp.add(r * stride);
        let mut c = 0usize;
        while c + 16 <= w {
            let mv = _mm256_cvtepu8_epi16(_mm_loadu_si128(mr.add(c).cast()));
            let imv = _mm256_sub_epi16(v64, mv);
            let x0 = _mm256_loadu_si256(a0.add(c).cast());
            let x1 = _mm256_loadu_si256(a1.add(c).cast());
            let lo = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(x0, x1), _mm256_unpacklo_epi16(mv, imv)), vrnd), vsh);
            let hi = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(x0, x1), _mm256_unpackhi_epi16(mv, imv)), vrnd), vsh);
            let p16 = _mm256_packs_epi32(lo, hi);
            _mm_storeu_si128(dr.add(c).cast(), _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16)));
            c += 16;
        }
        if c + 8 <= w {
            let mv = _mm_cvtepu8_epi16(_mm_loadl_epi64(mr.add(c).cast()));
            let imv = _mm_sub_epi16(v64_128, mv);
            let x0 = _mm_loadu_si128(a0.add(c).cast());
            let x1 = _mm_loadu_si128(a1.add(c).cast());
            let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(x0, x1), _mm_unpacklo_epi16(mv, imv)), vrnd128), vsh);
            let hi = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(x0, x1), _mm_unpackhi_epi16(mv, imv)), vrnd128), vsh);
            let p16 = _mm_packs_epi32(lo, hi);
            _mm_storel_epi64(dr.add(c).cast(), _mm_packus_epi16(p16, p16));
            c += 8;
        }
        while c < w {
            let mv = *mr.add(c) as i32;
            *dr.add(c) = round2(mv * *a0.add(c) as i32 + (64 - mv) * *a1.add(c) as i32, sh).clamp(0, 255) as u8;
            c += 1;
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn the_avx2_subpel_filters_match_the_plain_ones() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        const S: usize = 160;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u8
        };
        let noise: Vec<u8> = (0..S * S).map(|_| next()).collect();
        let extremes: Vec<u8> = noise.iter().map(|&v| if v < 128 { 0 } else { 255 }).collect();
        for (w, h) in [(2, 4), (4, 2), (4, 8), (8, 4), (8, 16), (16, 8), (32, 6), (64, 4), (128, 5)] {
            for filt in (0..9).map(|f| [f / 3, f % 3]).chain([[3, 3]]) {
                for phase in 0..256 {
                    let (hx, hy) = (phase % 16, phase / 16);
                    let src = if phase % 3 == 0 { &extremes } else { &noise };
                    let last = S as i32 - 1;
                    // inside the reference, and over each of its corners
                    let (ix, iy) = [(9, 11), (-3, -5), (last - 6, last - 2)][phase % 3];
                    let run8 = |fast: bool| {
                        let (mut out, mut tmp) = (vec![7u8; (w + 3) * h], vec![0x5555i16; (h + 7) * w]);
                        av1_unscaled_u8_to_u8(src, S, last, last, &mut out, w + 3, &mut tmp, ix, iy, hx, hy, w, h, filt, fast);
                        out
                    };
                    assert_eq!(run8(true), run8(false), "to u8, {w}x{h}, filters {filt:?}, phase {hx} {hy}");
                    for r1 in [7, 11] {
                        let run16 = |fast: bool| {
                            let (mut out, mut tmp) = (vec![7i16; w * h], vec![0x5555i16; (h + 7) * w]);
                            av1_unscaled_u8_to_i16(src, S, last, last, &mut out, &mut tmp, ix, iy, hx, hy, w, h, filt, r1, fast);
                            out
                        };
                        assert_eq!(run16(true), run16(false), "to i16 by {r1}, {w}x{h}, filters {filt:?}, phase {hx} {hy}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_avx2_warp_filter_matches_the_plain_one() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: i32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as i32
        };
        for case in 0..2000 {
            // the limits is_shear_valid sets: 4|alpha| + 7|beta| and 4|gamma| + 4|delta| below 2^16
            let shear = [next(10_000) - 5000, next(10_000) - 5000, next(12_000) - 6000, next(12_000) - 6000];
            let at = (next(1 << 16) - 4 * shear[0] - 4 * shear[1], next(1 << 16) - 4 * shear[2] - 4 * shear[3]);
            let round = (3, if case % 2 == 0 { 7 } else { 11 });
            // extremes in half of the cases
            let data: [[u8; 15]; 15] = std::array::from_fn(|_| std::array::from_fn(|_| if case % 4 < 2 { next(256) as u8 } else { (next(2) * 255) as u8 }));
            let filter = |pos: i32| &WARPED_FILTERS[(((pos + 512) >> 10) + 64) as usize];
            let mut tmp = [[0i32; 8]; 15];
            for (k, row) in tmp.iter_mut().enumerate() {
                for (i, d) in row.iter_mut().enumerate() {
                    let f = filter(at.0 + shear[1] * (k as i32 - 3) + shear[0] * i as i32);
                    *d = round2((0..8).map(|m| f[m] as i32 * data[k][i + m] as i32).sum(), round.0);
                }
            }
            let mut want = [-1i16; 8 * 10];
            for k in 0..8 {
                for i in 0..8 {
                    let f = filter(at.1 + shear[3] * k as i32 + shear[2] * i as i32);
                    want[k * 10 + i] = round2((0..8).map(|m| f[m] as i32 * tmp[k + m][i]).sum(), round.1) as i16;
                }
            }
            let mut got = [-1i16; 8 * 10];
            // SAFETY: AVX2 was detected.
            unsafe { warp_8x8_avx2(&std::array::from_fn(|k| &data[k]), at, &shear, round, &mut got, 10) };
            assert_eq!(got, want, "case {case}");
        }
    }
}
