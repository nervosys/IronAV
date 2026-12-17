//! Loop restoration (spec 7.17): the Wiener filter and the self-guided filter, applied after CDEF.
//! The filter arithmetic follows rav1e 0.8.1 (src/lrf.rs), Copyright (c) 2018-2023 the rav1e
//! contributors, BSD-2-Clause, which reproduces libaom's output. The stripe rules are the spec's:
//! each 64-row stripe (offset by 8 luma rows) reads CDEF output inside it and the deblocked rows
//! of the frame, at most two rows, above and below it.

use super::block::FrameDec;
use super::ipred::Plane;
use super::{for_each_par, Band};

pub const RESTORE_NONE: u8 = 0;
pub const RESTORE_WIENER: u8 = 1;
pub const RESTORE_SGRPROJ: u8 = 2;
pub const RESTORE_SWITCHABLE: u8 = 3;

pub const WIENER_TAPS_MIN: [i32; 3] = [-5, -23, -17];
pub const WIENER_TAPS_MAX: [i32; 3] = [10, 8, 46];
pub const WIENER_TAPS_K: [u32; 3] = [1, 2, 3];
pub const WIENER_TAPS_MID: [i32; 3] = [3, -7, 15];
pub const SGRPROJ_XQD_MIN: [i32; 2] = [-96, -32];
pub const SGRPROJ_XQD_MAX: [i32; 2] = [31, 95];
pub const SGRPROJ_XQD_MID: [i32; 2] = [-32, 31];
pub const SGRPROJ_PARAMS_BITS: u32 = 4;
pub const SGRPROJ_PRJ_SUBEXP_K: u32 = 4;

/// Sgr_Params by set: the radius and the epsilon of the radius-2 filter, then of the radius-1 one.
/// A radius of 0 turns that filter off.
pub const SGR_PARAMS: [[u32; 4]; 16] = [
    [2, 140, 1, 3236],
    [2, 112, 1, 2158],
    [2, 93, 1, 1618],
    [2, 80, 1, 1438],
    [2, 70, 1, 1295],
    [2, 58, 1, 1177],
    [2, 47, 1, 1079],
    [2, 37, 1, 996],
    [2, 30, 1, 925],
    [2, 25, 1, 863],
    [0, 0, 1, 2589],
    [0, 0, 1, 1618],
    [0, 0, 1, 1177],
    [0, 0, 1, 925],
    [2, 56, 0, 0],
    [2, 22, 0, 0],
];

/// The restoration of one unit: its type (RESTORE_NONE, _WIENER or _SGRPROJ), the Wiener taps
/// (pass 0 vertical, pass 1 horizontal) and the self-guided set and weights.
#[derive(Clone, Copy, Default)]
pub struct Unit {
    pub typ: u8,
    pub wiener: [[i32; 3]; 2],
    pub set: usize,
    pub xqd: [i32; 2],
}

/// The units of one plane, `cols` by `rows`, in raster order.
#[derive(Clone, Default)]
pub struct Units {
    pub cols: usize,
    pub rows: usize,
    pub u: Vec<Unit>,
}

/// count_units_in_frame: the number of restoration units of `unit` samples across `size` samples.
pub fn count_units(unit: usize, size: usize) -> usize {
    ((size + (unit >> 1)) / unit).max(1)
}

/// Where the filter reads a sample from: the CDEF output inside the current stripe, and the
/// deblocked frame (before CDEF) for at most two rows above and below it.
struct Source<'a> {
    cdef: &'a Plane,
    pre: &'a Plane,
    pw: isize,
    ph: isize,
    /// StripeStartY and StripeEndY of the current stripe, in plane rows.
    ss: isize,
    se: isize,
}

impl Source<'_> {
    /// The plane and the row that get_source_sample (spec 7.17.6) reads for sample row `y`.
    fn row_of(&self, y: isize) -> (&Plane, usize) {
        let y = y.clamp(0, self.ph - 1);
        if y < self.ss {
            (self.pre, y.max(self.ss - 2) as usize)
        } else if y > self.se {
            (self.pre, y.min(self.se + 2) as usize)
        } else {
            (self.cdef, y as usize)
        }
    }
}

/// A rectangle of one plane: `w` by `h` samples from (`x0`, `y0`).
#[derive(Clone, Copy)]
struct Rect {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

/// Exact compile-time lookup table for `z in 0..=255` in `box_ab`, replacing per-pixel 64-bit DIV.
const SGR_X_BY_X: [i64; 256] = {
    let mut t = [0i64; 256];
    t[0] = 1;
    let mut z = 1usize;
    while z < 255 {
        let zi = z as i64;
        t[z] = ((zi << 8) + zi / 2) / (zi + 1);
        z += 1;
    }
    t[255] = 256;
    t
};

#[derive(Default)]
struct LrScratch {
    win: Vec<i32>,
    mid: Vec<i32>,
    sum: Vec<i64>,
    ssq: Vec<i64>,
    a1: Vec<i64>,
    b1: Vec<i64>,
    a2: Vec<i64>,
    b2: Vec<i64>,
}

/// The source samples of a rectangle with a margin of 3 on every side, row-major, `w + 6` wide.
fn fill_window(src: &Source, r: Rect, v: &mut Vec<i32>) {
    let ww = r.w + 6;
    let total = ww * (r.h + 6);
    v.resize(total, 0);
    let last = src.pw - 1;
    let inside_x = r.x0 >= 3 && (r.x0 + r.w + 3) as isize <= src.pw;
    for (j, row) in v[..total].chunks_exact_mut(ww).enumerate() {
        let (plane, y) = src.row_of((r.y0 + j) as isize - 3);
        let line = &plane.data[y * plane.stride..];
        if inside_x {
            let s = &line[r.x0 - 3..r.x0 - 3 + ww];
            for (d, &p) in row.iter_mut().zip(s) {
                *d = p as i32;
            }
        } else {
            for (i, s) in row.iter_mut().enumerate() {
                let x = (r.x0 as isize + i as isize - 3).clamp(0, last) as usize;
                *s = line[x] as i32;
            }
        }
    }
}

#[inline(always)]
fn put(out: &mut Band, x: usize, y: usize, v: i32) {
    out.data[(y - out.row0) * out.stride + x] = v as u16;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn wiener_avx2(
    win: &[i32],
    mid: &mut [i32],
    r: Rect,
    vf: &[i32; 7],
    hf: &[i32; 7],
    round_h: u32,
    round_v: u32,
    offset: i32,
    limit: i32,
    maxv: i32,
    out: &mut Band,
) {
    use std::arch::x86_64::*;
    let ww = r.w + 6;
    let rw = r.w;
    let rh_add = 1i32 << (round_h - 1);
    let rv_add = 1i32 << (round_v - 1);
    let hi_bound = limit - offset;

    // Horizontal pass: symmetric 7-tap (only 4 multiplies per 8 pixels).
    let hc0 = _mm256_set1_epi32(hf[0]);
    let hc1 = _mm256_set1_epi32(hf[1]);
    let hc2 = _mm256_set1_epi32(hf[2]);
    let hc3 = _mm256_set1_epi32(hf[3]);
    let vrh = _mm256_set1_epi32(rh_add);
    let vmin_h = _mm256_set1_epi32(-offset);
    let vmax_h = _mm256_set1_epi32(hi_bound);
    let wp = win.as_ptr();
    let mp = mid.as_mut_ptr();
    for j in 0..r.h + 6 {
        let wr = wp.add(j * ww);
        let mr = mp.add(j * rw);
        let mut c = 0usize;
        while c + 8 <= rw {
            let s0 = _mm256_loadu_si256(wr.add(c).cast());
            let s1 = _mm256_loadu_si256(wr.add(c + 1).cast());
            let s2 = _mm256_loadu_si256(wr.add(c + 2).cast());
            let s3 = _mm256_loadu_si256(wr.add(c + 3).cast());
            let s4 = _mm256_loadu_si256(wr.add(c + 4).cast());
            let s5 = _mm256_loadu_si256(wr.add(c + 5).cast());
            let s6 = _mm256_loadu_si256(wr.add(c + 6).cast());
            let mut acc = _mm256_mullo_epi32(_mm256_add_epi32(s0, s6), hc0);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(_mm256_add_epi32(s1, s5), hc1));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(_mm256_add_epi32(s2, s4), hc2));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(s3, hc3));
            let shifted = if round_h == 3 {
                _mm256_srai_epi32(_mm256_add_epi32(acc, vrh), 3)
            } else {
                _mm256_srai_epi32(_mm256_add_epi32(acc, vrh), 5)
            };
            let clamped = _mm256_min_epi32(_mm256_max_epi32(shifted, vmin_h), vmax_h);
            _mm256_storeu_si256(mr.add(c).cast(), clamped);
            c += 8;
        }
        while c < rw {
            let acc = hf[0] * (*wr.add(c) + *wr.add(c + 6))
                + hf[1] * (*wr.add(c + 1) + *wr.add(c + 5))
                + hf[2] * (*wr.add(c + 2) + *wr.add(c + 4))
                + hf[3] * *wr.add(c + 3);
            *mr.add(c) = ((acc + rh_add) >> round_h).clamp(-offset, hi_bound);
            c += 1;
        }
    }

    // Vertical pass: 8-column stripes with a 6-row sliding window (1 load per row).
    let vc0 = _mm256_set1_epi32(vf[0]);
    let vc1 = _mm256_set1_epi32(vf[1]);
    let vc2 = _mm256_set1_epi32(vf[2]);
    let vc3 = _mm256_set1_epi32(vf[3]);
    let vrv = _mm256_set1_epi32(rv_add);
    let zero = _mm256_setzero_si256();
    let vmax_v = _mm256_set1_epi32(maxv);
    let dp = out.data.as_mut_ptr();
    let ostride = out.stride;
    let ybase = r.y0 - out.row0;

    let mut c = 0usize;
    while c + 8 <= rw {
        let mc = mp.add(c);
        let mut r0 = _mm256_loadu_si256(mc.cast());
        let mut r1 = _mm256_loadu_si256(mc.add(rw).cast());
        let mut r2 = _mm256_loadu_si256(mc.add(2 * rw).cast());
        let mut r3 = _mm256_loadu_si256(mc.add(3 * rw).cast());
        let mut r4 = _mm256_loadu_si256(mc.add(4 * rw).cast());
        let mut r5 = _mm256_loadu_si256(mc.add(5 * rw).cast());
        for j in 0..r.h {
            let r6 = _mm256_loadu_si256(mc.add((j + 6) * rw).cast());
            let mut acc = _mm256_mullo_epi32(_mm256_add_epi32(r0, r6), vc0);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(_mm256_add_epi32(r1, r5), vc1));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(_mm256_add_epi32(r2, r4), vc2));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(r3, vc3));
            let shifted = if round_v == 11 {
                _mm256_srai_epi32(_mm256_add_epi32(acc, vrv), 11)
            } else {
                _mm256_srai_epi32(_mm256_add_epi32(acc, vrv), 9)
            };
            let clamped = _mm256_min_epi32(_mm256_max_epi32(shifted, zero), vmax_v);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(clamped, clamped), 0xD8);
            _mm_storeu_si128(dp.add((ybase + j) * ostride + r.x0 + c).cast(), _mm256_castsi256_si128(packed));
            r0 = r1;
            r1 = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = r6;
        }
        c += 8;
    }
    while c < rw {
        for j in 0..r.h {
            let acc = vf[0] * (*mp.add(j * rw + c) + *mp.add((j + 6) * rw + c))
                + vf[1] * (*mp.add((j + 1) * rw + c) + *mp.add((j + 5) * rw + c))
                + vf[2] * (*mp.add((j + 2) * rw + c) + *mp.add((j + 4) * rw + c))
                + vf[3] * *mp.add((j + 3) * rw + c);
            *dp.add((ybase + j) * ostride + r.x0 + c) = ((acc + rv_add) >> round_v).clamp(0, maxv) as u16;
        }
        c += 1;
    }
}

/// The Wiener filter (spec 7.17.4) of one rectangle.
fn wiener(win: &[i32], mid: &mut Vec<i32>, r: Rect, coef: &[[i32; 3]; 2], bd: u32, out: &mut Band) {
    let (round_h, round_v) = if bd == 12 { (5, 9) } else { (3, 11) };
    let offset = 1i32 << (bd + 7 - round_h - 1);
    let limit = (1i32 << (bd + 1 + 7 - round_h)) - 1;
    let taps = |c: &[i32; 3]| [c[0], c[1], c[2], 128 - 2 * (c[0] + c[1] + c[2]), c[2], c[1], c[0]];
    let (vf, hf) = (taps(&coef[0]), taps(&coef[1]));
    let maxv = (1i32 << bd) - 1;
    let need = (r.h + 6) * r.w;
    mid.resize(need, 0);

    #[cfg(target_arch = "x86_64")]
    if r.w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; `win` has `(r.h+6)*(r.w+6)`, `mid` has `(r.h+6)*r.w`.
        unsafe { wiener_avx2(win, &mut mid[..need], r, &vf, &hf, round_h, round_v, offset, limit, maxv, out) };
        return;
    }

    let ww = r.w + 6;
    // Horizontal pass over every window row: row j is the sample row y0 + j - 3.
    for j in 0..r.h + 6 {
        for c in 0..r.w {
            let w0 = j * ww + c;
            let acc = hf[0] * (win[w0] + win[w0 + 6])
                + hf[1] * (win[w0 + 1] + win[w0 + 5])
                + hf[2] * (win[w0 + 2] + win[w0 + 4])
                + hf[3] * win[w0 + 3];
            mid[j * r.w + c] = ((acc + (1 << (round_h - 1))) >> round_h).clamp(-offset, limit - offset);
        }
    }
    // Vertical pass.
    for j in 0..r.h {
        for c in 0..r.w {
            let acc = vf[0] * (mid[j * r.w + c] + mid[(j + 6) * r.w + c])
                + vf[1] * (mid[(j + 1) * r.w + c] + mid[(j + 5) * r.w + c])
                + vf[2] * (mid[(j + 2) * r.w + c] + mid[(j + 4) * r.w + c])
                + vf[3] * mid[(j + 3) * r.w + c];
            put(out, r.x0 + c, r.y0 + j, ((acc + (1 << (round_v - 1))) >> round_v).clamp(0, maxv));
        }
    }
}

/// Fills summed-area tables of `win` and its squares into reusable `sum`/`ssq` buffers.
fn build_integral(win: &[i32], ww: usize, hh: usize, sum: &mut Vec<i64>, ssq: &mut Vec<i64>) -> usize {
    let w1 = ww + 1;
    let total = w1 * (hh + 1);
    sum.resize(total, 0);
    ssq.resize(total, 0);
    sum[..w1].fill(0);
    ssq[..w1].fill(0);
    for y in 0..hh {
        let (mut rs, mut rq) = (0i64, 0i64);
        let prev = y * w1;
        let cur = (y + 1) * w1;
        sum[cur] = 0;
        ssq[cur] = 0;
        let wrow = &win[y * ww..y * ww + ww];
        for x in 0..ww {
            let p = wrow[x] as i64;
            rs += p;
            rq += p * p;
            sum[cur + x + 1] = sum[prev + x + 1] + rs;
            ssq[cur + x + 1] = ssq[prev + x + 1] + rq;
        }
    }
    w1
}

/// The box sums of the self-guided filter (spec 7.17.3) into reusable `a`/`b` buffers.
#[allow(clippy::too_many_arguments)]
fn fill_box_ab(sum: &[i64], ssq: &[i64], w1: usize, r: Rect, rad: usize, s: u32, bd: u32, a: &mut Vec<i64>, b: &mut Vec<i64>) {
    let (aw, ah) = (r.w + 2, r.h + 2);
    let total = aw * ah;
    a.resize(total, 0);
    b.resize(total, 0);
    let d = 2 * rad + 1;
    let n = (d * d) as i64;
    let one_over_n: i64 = if rad == 1 { 455 } else { 164 };
    let bsh = bd - 8;
    let shift = 2 * bsh;
    let ssq_rnd = (1i64 << shift) >> 1;
    let sum_rnd = (1i64 << bsh) >> 1;
    let s64 = s as i64;
    for i in 0..ah {
        let y = r.y0 as isize + i as isize - 1;
        if rad == 2 && y.rem_euclid(2) == 0 {
            continue;
        }
        let yc0 = i + 2 - rad;
        let yc1 = i + 2 + rad;
        let rtop = yc0 * w1;
        let rbot = (yc1 + 1) * w1;
        let arow = &mut a[i * aw..i * aw + aw];
        let brow = &mut b[i * aw..i * aw + aw];
        for j in 0..aw {
            let x0 = j + 2 - rad;
            let x1 = j + 3 + rad;
            let sm = sum[rbot + x1] - sum[rtop + x1] - sum[rbot + x0] + sum[rtop + x0];
            let sq = ssq[rbot + x1] - ssq[rtop + x1] - ssq[rbot + x0] + ssq[rtop + x0];
            let scaled_ssq = (sq + ssq_rnd) >> shift;
            let scaled_sum = (sm + sum_rnd) >> bsh;
            let p = (scaled_ssq * n - scaled_sum * scaled_sum).max(0);
            let z = ((p * s64 + (1 << 19)) >> 20).min(255) as usize;
            let av = SGR_X_BY_X[z];
            let bv = ((256 - av) * sm * one_over_n + (1 << 11)) >> 12;
            arow[j] = av;
            brow[j] = bv;
        }
    }
}

/// The self-guided filter (spec 7.17.3) of one rectangle, with the weights of its unit.
fn self_guided(sc: &mut LrScratch, r: Rect, u: &Unit, bd: u32, out: &mut Band) {
    let set = SGR_PARAMS[u.set];
    let (r0, s0, r1, s1) = (set[0] as usize, set[1], set[2] as usize, set[3]);
    let aw = r.w + 2;
    let ww = r.w + 6;
    let w1 = build_integral(&sc.win, ww, r.h + 6, &mut sc.sum, &mut sc.ssq);
    if r1 != 0 {
        fill_box_ab(&sc.sum, &sc.ssq, w1, r, 1, s1, bd, &mut sc.a1, &mut sc.b1);
    }
    if r0 != 0 {
        fill_box_ab(&sc.sum, &sc.ssq, w1, r, 2, s0, bd, &mut sc.a2, &mut sc.b2);
    }
    // Weights of the two filtered outputs (xq0 for the radius-2 one, xq1 for the radius-1 one).
    let (xq0, xq1) = if r0 == 0 {
        (0i64, (1 << 7) - u.xqd[1] as i64)
    } else if r1 == 0 {
        (u.xqd[0] as i64, 0)
    } else {
        (u.xqd[0] as i64, (1 << 7) - u.xqd[0] as i64 - u.xqd[1] as i64)
    };
    let maxv = (1i64 << bd) - 1;
    let win = &sc.win;
    let a1 = &sc.a1;
    let b1 = &sc.b1;
    let a2 = &sc.a2;
    let b2 = &sc.b2;
    for j in 0..r.h {
        let yabs = r.y0 + j;
        let even = yabs.is_multiple_of(2);
        let wrow = &win[(j + 3) * ww + 3..];
        let drow = &mut out.data[(yabs - out.row0) * out.stride + r.x0..];
        let up_base = j * aw + 1;
        let ui_base = (j + 1) * aw + 1;
        let dn_base = (j + 2) * aw + 1;
        if r0 != 0 && r1 != 0 {
            if even {
                for c in 0..r.w {
                    let p = wrow[c] as i64;
                    let ur = p << 4;
                    let up = up_base + c;
                    let ui = ui_base + c;
                    let dn = dn_base + c;
                    let ac2 = 5 * (a2[up - 1] + a2[up + 1] + a2[dn - 1] + a2[dn + 1]) + 6 * (a2[up] + a2[dn]);
                    let bc2 = 5 * (b2[up - 1] + b2[up + 1] + b2[dn - 1] + b2[dn + 1]) + 6 * (b2[up] + b2[dn]);
                    let f0 = (ac2 * p + bc2 + (1 << 8)) >> 9;
                    let ac1 = 3 * (a1[up - 1] + a1[up + 1] + a1[dn - 1] + a1[dn + 1]) + 4 * (a1[up] + a1[dn] + a1[ui - 1] + a1[ui + 1] + a1[ui]);
                    let bc1 = 3 * (b1[up - 1] + b1[up + 1] + b1[dn - 1] + b1[dn + 1]) + 4 * (b1[up] + b1[dn] + b1[ui - 1] + b1[ui + 1] + b1[ui]);
                    let f1 = (ac1 * p + bc1 + (1 << 8)) >> 9;
                    let v = (p << 11) + xq0 * (f0 - ur) + xq1 * (f1 - ur);
                    drow[c] = ((v + (1 << 10)) >> 11).clamp(0, maxv) as u16;
                }
            } else {
                for c in 0..r.w {
                    let p = wrow[c] as i64;
                    let ur = p << 4;
                    let up = up_base + c;
                    let ui = ui_base + c;
                    let dn = dn_base + c;
                    let ac2 = 5 * (a2[ui - 1] + a2[ui + 1]) + 6 * a2[ui];
                    let bc2 = 5 * (b2[ui - 1] + b2[ui + 1]) + 6 * b2[ui];
                    let f0 = (ac2 * p + bc2 + (1 << 7)) >> 8;
                    let ac1 = 3 * (a1[up - 1] + a1[up + 1] + a1[dn - 1] + a1[dn + 1]) + 4 * (a1[up] + a1[dn] + a1[ui - 1] + a1[ui + 1] + a1[ui]);
                    let bc1 = 3 * (b1[up - 1] + b1[up + 1] + b1[dn - 1] + b1[dn + 1]) + 4 * (b1[up] + b1[dn] + b1[ui - 1] + b1[ui + 1] + b1[ui]);
                    let f1 = (ac1 * p + bc1 + (1 << 8)) >> 9;
                    let v = (p << 11) + xq0 * (f0 - ur) + xq1 * (f1 - ur);
                    drow[c] = ((v + (1 << 10)) >> 11).clamp(0, maxv) as u16;
                }
            }
        } else if r0 != 0 {
            if even {
                for c in 0..r.w {
                    let p = wrow[c] as i64;
                    let up = up_base + c;
                    let dn = dn_base + c;
                    let ac2 = 5 * (a2[up - 1] + a2[up + 1] + a2[dn - 1] + a2[dn + 1]) + 6 * (a2[up] + a2[dn]);
                    let bc2 = 5 * (b2[up - 1] + b2[up + 1] + b2[dn - 1] + b2[dn + 1]) + 6 * (b2[up] + b2[dn]);
                    let f0 = (ac2 * p + bc2 + (1 << 8)) >> 9;
                    let v = (p << 11) + xq0 * (f0 - (p << 4));
                    drow[c] = ((v + (1 << 10)) >> 11).clamp(0, maxv) as u16;
                }
            } else {
                for c in 0..r.w {
                    let p = wrow[c] as i64;
                    let ui = ui_base + c;
                    let ac2 = 5 * (a2[ui - 1] + a2[ui + 1]) + 6 * a2[ui];
                    let bc2 = 5 * (b2[ui - 1] + b2[ui + 1]) + 6 * b2[ui];
                    let f0 = (ac2 * p + bc2 + (1 << 7)) >> 8;
                    let v = (p << 11) + xq0 * (f0 - (p << 4));
                    drow[c] = ((v + (1 << 10)) >> 11).clamp(0, maxv) as u16;
                }
            }
        } else if r1 != 0 {
            for c in 0..r.w {
                let p = wrow[c] as i64;
                let up = up_base + c;
                let ui = ui_base + c;
                let dn = dn_base + c;
                let ac1 = 3 * (a1[up - 1] + a1[up + 1] + a1[dn - 1] + a1[dn + 1]) + 4 * (a1[up] + a1[dn] + a1[ui - 1] + a1[ui + 1] + a1[ui]);
                let bc1 = 3 * (b1[up - 1] + b1[up + 1] + b1[dn - 1] + b1[dn + 1]) + 4 * (b1[up] + b1[dn] + b1[ui - 1] + b1[ui + 1] + b1[ui]);
                let f1 = (ac1 * p + bc1 + (1 << 8)) >> 9;
                let v = (p << 11) + xq1 * (f1 - (p << 4));
                drow[c] = ((v + (1 << 10)) >> 11).clamp(0, maxv) as u16;
            }
        }
    }
}

/// Applies loop restoration to the planes of `f` (which hold the CDEF output); `pre` holds the
/// deblocked planes from before CDEF, which the stripe boundaries read. Each 64-row stripe of a
/// plane reads the input and writes its own rows of the output, so the stripes run in parallel.
pub fn loop_restore(f: &mut FrameDec, pre: &[Plane; 3], threads: usize) {
    let mut out = f.planes.clone();
    {
        let f: &FrameDec = f;
        let mut jobs = Vec::new();
        for (plane, pl) in out.iter_mut().enumerate().take(f.num_planes) {
            if f.h.lr_type[plane] == RESTORE_NONE {
                continue;
            }
            let sy = if plane == 0 { 0 } else { f.ss[1] };
            let ph = (f.h.height as usize + sy) >> sy;
            let stride = pl.stride;
            // Consecutive stripes cover consecutive rows, so each takes the next rows of the plane.
            let mut rest: &mut [u16] = &mut pl.data;
            for m in 0.. {
                let ss = (64 * m as isize - 8) >> sy;
                if ss >= ph as isize {
                    break;
                }
                let y0 = ss.max(0) as usize;
                let y1 = ((ss + (64 >> sy) as isize - 1).min(ph as isize - 1)) as usize;
                let (head, tail) = std::mem::take(&mut rest).split_at_mut((y1 + 1 - y0) * stride);
                rest = tail;
                jobs.push((plane, m, Band { data: head, stride, row0: y0 }));
            }
        }
        for_each_par(jobs, threads, |(plane, m, mut band)| lr_stripe(f, pre, plane, m, &mut band));
    }
    f.planes = out;
}

/// The restoration of stripe `m` of one plane, written to `out` (the rows of the stripe).
fn lr_stripe(f: &FrameDec, pre: &[Plane; 3], plane: usize, m: usize, out: &mut Band) {
    let bd = f.bd;
    let (sx, sy) = if plane == 0 { (0, 0) } else { (f.ss[0], f.ss[1]) };
    let pw = (f.h.upscaled_width as usize + sx) >> sx;
    let ph = (f.h.height as usize + sy) >> sy;
    let unit = f.h.lr_size[plane] as usize;
    let lr = &f.lr[plane];
    let mut src = Source { cdef: &f.planes[plane], pre: &pre[plane], pw: pw as isize, ph: ph as isize, ss: 0, se: 0 };
    // StripeStartY is 64 luma rows (offset by 8) per stripe; the first stripe starts above the frame.
    let ss = (64 * m as isize - 8) >> sy;
    src.ss = ss;
    src.se = ss + (64 >> sy) as isize - 1;
    let y0 = ss.max(0) as usize;
    let y1 = (src.se.min(ph as isize - 1)) as usize;
    // Stripes never straddle a unit row (unit rows are offset by 8 luma rows too).
    let ur = (lr.rows - 1).min((y0 + (8 >> sy)) / unit);
    std::thread_local! {
        static SCRATCH: std::cell::RefCell<LrScratch> = std::cell::RefCell::new(LrScratch::default());
    }
    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        for uc in 0..lr.cols {
            let x0 = uc * unit;
            let x1 = if uc + 1 == lr.cols { pw } else { (uc + 1) * unit };
            if x0 >= x1 {
                continue;
            }
            let u = lr.u[ur * lr.cols + uc];
            if u.typ == RESTORE_NONE {
                continue;
            }
            let r = Rect { x0, y0, w: x1 - x0, h: y1 + 1 - y0 };
            fill_window(&src, r, &mut sc.win);
            match u.typ {
                RESTORE_WIENER => {
                    let LrScratch { win, mid, .. } = &mut *sc;
                    wiener(win, mid, r, &u.wiener, bd, out);
                }
                _ => self_guided(&mut sc, r, &u, bd, out),
            }
        }
    });
}

#[cfg(all(test, target_arch = "x86_64"))]
mod simd_tests {
    use super::*;

    #[test]
    fn wiener_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 0xDEAD_BEEFu32;
        let mut next = |mask: u32| -> i32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) & mask) as i32
        };
        for &bd in &[8u32, 10, 12] {
            let mask = (1u32 << bd) - 1;
            let (round_h, round_v) = if bd == 12 { (5, 9) } else { (3, 11) };
            let offset = 1i32 << (bd + 7 - round_h - 1);
            let limit = (1i32 << (bd + 1 + 7 - round_h)) - 1;
            let maxv = (1i32 << bd) - 1;
            for &(w, h) in &[(13usize, 9usize), (16, 12), (25, 16)] {
                let r = Rect { x0: 4, y0: 4, w, h };
                let ww = w + 6;
                let win: Vec<i32> = (0..ww * (h + 6)).map(|_| next(mask)).collect();
                let coef = [[3, -7, 15], [-5, 8, 31]];
                let taps = |c: &[i32; 3]| [c[0], c[1], c[2], 128 - 2 * (c[0] + c[1] + c[2]), c[2], c[1], c[0]];
                let (vf, hf) = (taps(&coef[0]), taps(&coef[1]));
                let stride = 40usize;
                let mut a = vec![0u16; stride * 32];
                let mut b = vec![0u16; stride * 32];
                let mut mid = vec![0i32; (h + 6) * w];
                let mut band_a = Band { data: &mut a, stride, row0: 0 };
                unsafe { wiener_avx2(&win, &mut mid, r, &vf, &hf, round_h, round_v, offset, limit, maxv, &mut band_a) };

                // Scalar reference
                let mut mid_ref = vec![0i32; (h + 6) * w];
                for j in 0..h + 6 {
                    for c in 0..w {
                        let acc: i32 = (0..7).map(|t| hf[t] * win[j * ww + c + t]).sum();
                        mid_ref[j * w + c] = ((acc + (1 << (round_h - 1))) >> round_h).clamp(-offset, limit - offset);
                    }
                }
                for j in 0..h {
                    for c in 0..w {
                        let acc: i32 = (0..7).map(|t| vf[t] * mid_ref[(j + t) * w + c]).sum();
                        b[(r.y0 + j) * stride + r.x0 + c] = ((acc + (1 << (round_v - 1))) >> round_v).clamp(0, maxv) as u16;
                    }
                }
                assert_eq!(a, b, "bd={bd} w={w} h={h}");
            }
        }
    }
}
