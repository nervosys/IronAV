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
    cdef: &'a [u16],
    cdef_stride: usize,
    cdef_row0: usize,
    pre: &'a Plane,
    pw: isize,
    ph: isize,
    /// StripeStartY and StripeEndY of the current stripe, in plane rows.
    ss: isize,
    se: isize,
}

impl<'a> Source<'a> {
    /// The row slice that get_source_sample (spec 7.17.6) reads for sample row `y`.
    #[inline(always)]
    fn row_slice(&self, y: isize) -> &'a [u16] {
        let y = y.clamp(0, self.ph - 1);
        if y < self.ss {
            let ry = y.max(self.ss - 2) as usize;
            &self.pre.data[ry * self.pre.stride..]
        } else if y > self.se {
            let ry = y.min(self.se + 2) as usize;
            &self.pre.data[ry * self.pre.stride..]
        } else {
            let ry = y as usize - self.cdef_row0;
            &self.cdef[ry * self.cdef_stride..]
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

const SGR_X_BY_X_I32: [i32; 256] = {
    let mut t = [0i32; 256];
    let mut z = 0usize;
    while z < 256 {
        t[z] = SGR_X_BY_X[z] as i32;
        z += 1;
    }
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
    sum32: Vec<u32>,
    ssq32: Vec<u32>,
    a1_32: Vec<i32>,
    b1_32: Vec<i32>,
    a2_32: Vec<i32>,
    b2_32: Vec<i32>,
    stripe_out: Vec<u16>,
}

/// The source samples of a rectangle with a margin of 3 on every side, row-major, `w + 6` wide.
fn fill_window(src: &Source, r: Rect, v: &mut Vec<i32>) {
    let ww = r.w + 6;
    let total = ww * (r.h + 6);
    v.resize(total, 0);
    let last = src.pw - 1;
    let inside_x = r.x0 >= 3 && (r.x0 + r.w + 3) as isize <= src.pw;
    for (j, row) in v[..total].chunks_exact_mut(ww).enumerate() {
        let line = src.row_slice((r.y0 + j) as isize - 3);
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

/// Wrapping 32-bit summed-area tables of `win` and its squares. Because any 5x5 box sum of
/// squares for `bd <= 12` is at most `25 * 4095^2 = 419M < 2^29`, wrapping `u32` box differences
/// are mathematically identical to `i64` at half the cache footprint.
#[cfg(target_arch = "x86_64")]
fn build_integral_u32(win: &[i32], ww: usize, hh: usize, sum: &mut Vec<u32>, ssq: &mut Vec<u32>) -> usize {
    let w1 = ww + 1;
    let total = w1 * (hh + 1);
    sum.resize(total, 0);
    ssq.resize(total, 0);
    sum[..w1].fill(0);
    ssq[..w1].fill(0);
    for y in 0..hh {
        let (mut rs, mut rq) = (0u32, 0u32);
        let prev = y * w1;
        let cur = (y + 1) * w1;
        sum[cur] = 0;
        ssq[cur] = 0;
        let wrow = &win[y * ww..y * ww + ww];
        for x in 0..ww {
            let p = wrow[x] as u32;
            rs = rs.wrapping_add(p);
            rq = rq.wrapping_add(p.wrapping_mul(p));
            sum[cur + x + 1] = sum[prev + x + 1].wrapping_add(rs);
            ssq[cur + x + 1] = ssq[prev + x + 1].wrapping_add(rq);
        }
    }
    w1
}

/// AVX2 `fill_box_ab` in `i32` for `bd <= 10` (exact match with `i64` scalar).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_box_ab_avx2(
    sum: &[u32],
    ssq: &[u32],
    w1: usize,
    r: Rect,
    rad: usize,
    s: u32,
    bd: u32,
    a: &mut Vec<i32>,
    b: &mut Vec<i32>,
) {
    use std::arch::x86_64::*;
    let (aw, ah) = (r.w + 2, r.h + 2);
    let total = aw * ah;
    a.resize(total, 0);
    b.resize(total, 0);
    let d = 2 * rad + 1;
    let n = (d * d) as i32;
    let one_over_n = if rad == 1 { 455i32 } else { 164i32 };
    let bsh = bd - 8;
    let shift = 2 * bsh;
    let ssq_rnd = (1i32 << shift) >> 1;
    let sum_rnd = (1i32 << bsh) >> 1;
    let s64 = s as i64;

    let vn = _mm256_set1_epi32(n);
    let von = _mm256_set1_epi32(one_over_n);
    let vssq_rnd = _mm256_set1_epi32(ssq_rnd);
    let vsum_rnd = _mm256_set1_epi32(sum_rnd);
    let zero = _mm256_setzero_si256();
    let vs64 = _mm256_set1_epi64x(s64);
    let vrnd19 = _mm256_set1_epi64x(1 << 19);
    let v255 = _mm256_set1_epi32(255);
    let v256 = _mm256_set1_epi32(256);
    let v2048 = _mm256_set1_epi32(1 << 11);

    let sp = sum.as_ptr();
    let qp = ssq.as_ptr();
    let ap = a.as_mut_ptr();
    let bp = b.as_mut_ptr();
    let dx0 = 2 - rad;
    let dx1 = 3 + rad;

    for i in 0..ah {
        let y = r.y0 as isize + i as isize - 1;
        if rad == 2 && y.rem_euclid(2) == 0 {
            continue;
        }
        let rtop = (i + 2 - rad) * w1;
        let rbot = (i + 3 + rad) * w1;
        let arow = ap.add(i * aw);
        let brow = bp.add(i * aw);
        let mut j = 0usize;
        while j + 8 <= aw {
            let x0 = j + dx0;
            let x1 = j + dx1;
            let sm = _mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_sub_epi32(_mm256_loadu_si256(sp.add(rbot + x1).cast()), _mm256_loadu_si256(sp.add(rtop + x1).cast())),
                    _mm256_loadu_si256(sp.add(rbot + x0).cast()),
                ),
                _mm256_loadu_si256(sp.add(rtop + x0).cast()),
            );
            let sq = _mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_sub_epi32(_mm256_loadu_si256(qp.add(rbot + x1).cast()), _mm256_loadu_si256(qp.add(rtop + x1).cast())),
                    _mm256_loadu_si256(qp.add(rbot + x0).cast()),
                ),
                _mm256_loadu_si256(qp.add(rtop + x0).cast()),
            );
            let (scaled_ssq, scaled_sum) = if bsh == 0 {
                (sq, sm)
            } else {
                (_mm256_srai_epi32(_mm256_add_epi32(sq, vssq_rnd), 4), _mm256_srai_epi32(_mm256_add_epi32(sm, vsum_rnd), 2))
            };
            let vp = _mm256_max_epi32(
                _mm256_sub_epi32(_mm256_mullo_epi32(scaled_ssq, vn), _mm256_mullo_epi32(scaled_sum, scaled_sum)),
                zero,
            );
            let z_even = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epu32(vp, vs64), vrnd19), 20);
            let z_odd = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(vp, 32), vs64), vrnd19), 20);
            let vz = _mm256_min_epi32(_mm256_or_si256(z_even, _mm256_slli_epi64(z_odd, 32)), v255);
            let mut zbuf = [0i32; 8];
            _mm256_storeu_si256(zbuf.as_mut_ptr().cast(), vz);
            let av_arr = [
                SGR_X_BY_X_I32[zbuf[0] as usize],
                SGR_X_BY_X_I32[zbuf[1] as usize],
                SGR_X_BY_X_I32[zbuf[2] as usize],
                SGR_X_BY_X_I32[zbuf[3] as usize],
                SGR_X_BY_X_I32[zbuf[4] as usize],
                SGR_X_BY_X_I32[zbuf[5] as usize],
                SGR_X_BY_X_I32[zbuf[6] as usize],
                SGR_X_BY_X_I32[zbuf[7] as usize],
            ];
            let vav = _mm256_loadu_si256(av_arr.as_ptr().cast());
            let vbv = _mm256_srai_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v256, vav), sm), von), v2048),
                12,
            );
            _mm256_storeu_si256(arow.add(j).cast(), vav);
            _mm256_storeu_si256(brow.add(j).cast(), vbv);
            j += 8;
        }
        while j < aw {
            let x0 = j + dx0;
            let x1 = j + dx1;
            let sm = (*sp.add(rbot + x1)).wrapping_sub(*sp.add(rtop + x1)).wrapping_sub(*sp.add(rbot + x0)).wrapping_add(*sp.add(rtop + x0)) as i32;
            let sq = (*qp.add(rbot + x1)).wrapping_sub(*qp.add(rtop + x1)).wrapping_sub(*qp.add(rbot + x0)).wrapping_add(*qp.add(rtop + x0)) as i32;
            let scaled_ssq = (sq + ssq_rnd) >> shift;
            let scaled_sum = (sm + sum_rnd) >> bsh;
            let p = (scaled_ssq * n - scaled_sum * scaled_sum).max(0) as i64;
            let z = ((p * s64 + (1 << 19)) >> 20).min(255) as usize;
            let av = SGR_X_BY_X_I32[z];
            let bv = ((256 - av) * sm * one_over_n + (1 << 11)) >> 12;
            *arow.add(j) = av;
            *brow.add(j) = bv;
            j += 1;
        }
    }
}

/// AVX2 self-guided combine pass in `i32` for `bd <= 10` (exact match with `i64` scalar).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn self_guided_combine_avx2(
    win: &[i32],
    a1: &[i32],
    b1: &[i32],
    a2: &[i32],
    b2: &[i32],
    r: Rect,
    r0: usize,
    r1: usize,
    xq0: i32,
    xq1: i32,
    maxv: i32,
    out: &mut Band,
) {
    use std::arch::x86_64::*;
    let aw = r.w + 2;
    let ww = r.w + 6;
    let wp = win.as_ptr();
    let a1p = a1.as_ptr();
    let b1p = b1.as_ptr();
    let a2p = a2.as_ptr();
    let b2p = b2.as_ptr();
    let dp = out.data.as_mut_ptr();
    let ostride = out.stride;

    let vxq0 = _mm256_set1_epi32(xq0);
    let vxq1 = _mm256_set1_epi32(xq1);
    let v128 = _mm256_set1_epi32(128);
    let v256 = _mm256_set1_epi32(256);
    let v1024 = _mm256_set1_epi32(1024);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi32(maxv);

    #[inline(always)]
    unsafe fn load8(p: *const i32) -> __m256i {
        _mm256_loadu_si256(p.cast())
    }
    #[inline(always)]
    unsafe fn mul5(x: __m256i) -> __m256i {
        _mm256_add_epi32(_mm256_slli_epi32(x, 2), x)
    }
    #[inline(always)]
    unsafe fn mul6(x: __m256i) -> __m256i {
        _mm256_add_epi32(_mm256_slli_epi32(x, 2), _mm256_slli_epi32(x, 1))
    }
    #[inline(always)]
    unsafe fn mul3(x: __m256i) -> __m256i {
        _mm256_add_epi32(_mm256_slli_epi32(x, 1), x)
    }

    for j in 0..r.h {
        let yabs = r.y0 + j;
        let even = yabs.is_multiple_of(2);
        let wr = wp.add((j + 3) * ww + 3);
        let dr = dp.add((yabs - out.row0) * ostride + r.x0);
        let up_base = j * aw + 1;
        let ui_base = (j + 1) * aw + 1;
        let dn_base = (j + 2) * aw + 1;

        let mut c = 0usize;
        if r0 != 0 && r1 != 0 {
            if even {
                while c + 8 <= r.w {
                    let vp = load8(wr.add(c));
                    let vur = _mm256_slli_epi32(vp, 4);
                    let (up, ui, dn) = (up_base + c, ui_base + c, dn_base + c);
                    let a2_diag = _mm256_add_epi32(
                        _mm256_add_epi32(load8(a2p.add(up - 1)), load8(a2p.add(up + 1))),
                        _mm256_add_epi32(load8(a2p.add(dn - 1)), load8(a2p.add(dn + 1))),
                    );
                    let a2_ud = _mm256_add_epi32(load8(a2p.add(up)), load8(a2p.add(dn)));
                    let ac2 = _mm256_add_epi32(mul5(a2_diag), mul6(a2_ud));
                    let b2_diag = _mm256_add_epi32(
                        _mm256_add_epi32(load8(b2p.add(up - 1)), load8(b2p.add(up + 1))),
                        _mm256_add_epi32(load8(b2p.add(dn - 1)), load8(b2p.add(dn + 1))),
                    );
                    let b2_ud = _mm256_add_epi32(load8(b2p.add(up)), load8(b2p.add(dn)));
                    let bc2 = _mm256_add_epi32(mul5(b2_diag), mul6(b2_ud));
                    let f0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac2, vp), bc2), v256), 9);

                    let a1_diag = _mm256_add_epi32(
                        _mm256_add_epi32(load8(a1p.add(up - 1)), load8(a1p.add(up + 1))),
                        _mm256_add_epi32(load8(a1p.add(dn - 1)), load8(a1p.add(dn + 1))),
                    );
                    let a1_cross = _mm256_add_epi32(
                        _mm256_add_epi32(load8(a1p.add(up)), load8(a1p.add(dn))),
                        _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(ui - 1)), load8(a1p.add(ui + 1))), load8(a1p.add(ui))),
                    );
                    let ac1 = _mm256_add_epi32(mul3(a1_diag), _mm256_slli_epi32(a1_cross, 2));
                    let b1_diag = _mm256_add_epi32(
                        _mm256_add_epi32(load8(b1p.add(up - 1)), load8(b1p.add(up + 1))),
                        _mm256_add_epi32(load8(b1p.add(dn - 1)), load8(b1p.add(dn + 1))),
                    );
                    let b1_cross = _mm256_add_epi32(
                        _mm256_add_epi32(load8(b1p.add(up)), load8(b1p.add(dn))),
                        _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(ui - 1)), load8(b1p.add(ui + 1))), load8(b1p.add(ui))),
                    );
                    let bc1 = _mm256_add_epi32(mul3(b1_diag), _mm256_slli_epi32(b1_cross, 2));
                    let f1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac1, vp), bc1), v256), 9);

                    let v = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq0, _mm256_sub_epi32(f0, vur))),
                        _mm256_mullo_epi32(vxq1, _mm256_sub_epi32(f1, vur)),
                    );
                    let res = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11), zero), vmax);
                    let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(res, res), 0xD8);
                    _mm_storeu_si128(dr.add(c).cast(), _mm256_castsi256_si128(packed));
                    c += 8;
                }
            } else {
                while c + 8 <= r.w {
                    let vp = load8(wr.add(c));
                    let vur = _mm256_slli_epi32(vp, 4);
                    let (up, ui, dn) = (up_base + c, ui_base + c, dn_base + c);
                    let ac2 = _mm256_add_epi32(mul5(_mm256_add_epi32(load8(a2p.add(ui - 1)), load8(a2p.add(ui + 1)))), mul6(load8(a2p.add(ui))));
                    let bc2 = _mm256_add_epi32(mul5(_mm256_add_epi32(load8(b2p.add(ui - 1)), load8(b2p.add(ui + 1)))), mul6(load8(b2p.add(ui))));
                    let f0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac2, vp), bc2), v128), 8);

                    let a1_diag = _mm256_add_epi32(
                        _mm256_add_epi32(load8(a1p.add(up - 1)), load8(a1p.add(up + 1))),
                        _mm256_add_epi32(load8(a1p.add(dn - 1)), load8(a1p.add(dn + 1))),
                    );
                    let a1_cross = _mm256_add_epi32(
                        _mm256_add_epi32(load8(a1p.add(up)), load8(a1p.add(dn))),
                        _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(ui - 1)), load8(a1p.add(ui + 1))), load8(a1p.add(ui))),
                    );
                    let ac1 = _mm256_add_epi32(mul3(a1_diag), _mm256_slli_epi32(a1_cross, 2));
                    let b1_diag = _mm256_add_epi32(
                        _mm256_add_epi32(load8(b1p.add(up - 1)), load8(b1p.add(up + 1))),
                        _mm256_add_epi32(load8(b1p.add(dn - 1)), load8(b1p.add(dn + 1))),
                    );
                    let b1_cross = _mm256_add_epi32(
                        _mm256_add_epi32(load8(b1p.add(up)), load8(b1p.add(dn))),
                        _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(ui - 1)), load8(b1p.add(ui + 1))), load8(b1p.add(ui))),
                    );
                    let bc1 = _mm256_add_epi32(mul3(b1_diag), _mm256_slli_epi32(b1_cross, 2));
                    let f1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac1, vp), bc1), v256), 9);

                    let v = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq0, _mm256_sub_epi32(f0, vur))),
                        _mm256_mullo_epi32(vxq1, _mm256_sub_epi32(f1, vur)),
                    );
                    let res = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11), zero), vmax);
                    let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(res, res), 0xD8);
                    _mm_storeu_si128(dr.add(c).cast(), _mm256_castsi256_si128(packed));
                    c += 8;
                }
            }
        } else if r0 != 0 {
            if even {
                while c + 8 <= r.w {
                    let vp = load8(wr.add(c));
                    let vur = _mm256_slli_epi32(vp, 4);
                    let (up, dn) = (up_base + c, dn_base + c);
                    let a2_diag = _mm256_add_epi32(
                        _mm256_add_epi32(load8(a2p.add(up - 1)), load8(a2p.add(up + 1))),
                        _mm256_add_epi32(load8(a2p.add(dn - 1)), load8(a2p.add(dn + 1))),
                    );
                    let a2_ud = _mm256_add_epi32(load8(a2p.add(up)), load8(a2p.add(dn)));
                    let ac2 = _mm256_add_epi32(mul5(a2_diag), mul6(a2_ud));
                    let b2_diag = _mm256_add_epi32(
                        _mm256_add_epi32(load8(b2p.add(up - 1)), load8(b2p.add(up + 1))),
                        _mm256_add_epi32(load8(b2p.add(dn - 1)), load8(b2p.add(dn + 1))),
                    );
                    let b2_ud = _mm256_add_epi32(load8(b2p.add(up)), load8(b2p.add(dn)));
                    let bc2 = _mm256_add_epi32(mul5(b2_diag), mul6(b2_ud));
                    let f0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac2, vp), bc2), v256), 9);
                    let v = _mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq0, _mm256_sub_epi32(f0, vur)));
                    let res = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11), zero), vmax);
                    let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(res, res), 0xD8);
                    _mm_storeu_si128(dr.add(c).cast(), _mm256_castsi256_si128(packed));
                    c += 8;
                }
            } else {
                while c + 8 <= r.w {
                    let vp = load8(wr.add(c));
                    let vur = _mm256_slli_epi32(vp, 4);
                    let ui = ui_base + c;
                    let ac2 = _mm256_add_epi32(mul5(_mm256_add_epi32(load8(a2p.add(ui - 1)), load8(a2p.add(ui + 1)))), mul6(load8(a2p.add(ui))));
                    let bc2 = _mm256_add_epi32(mul5(_mm256_add_epi32(load8(b2p.add(ui - 1)), load8(b2p.add(ui + 1)))), mul6(load8(b2p.add(ui))));
                    let f0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac2, vp), bc2), v128), 8);
                    let v = _mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq0, _mm256_sub_epi32(f0, vur)));
                    let res = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11), zero), vmax);
                    let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(res, res), 0xD8);
                    _mm_storeu_si128(dr.add(c).cast(), _mm256_castsi256_si128(packed));
                    c += 8;
                }
            }
        } else if r1 != 0 {
            while c + 8 <= r.w {
                let vp = load8(wr.add(c));
                let vur = _mm256_slli_epi32(vp, 4);
                let (up, ui, dn) = (up_base + c, ui_base + c, dn_base + c);
                let a1_diag = _mm256_add_epi32(
                    _mm256_add_epi32(load8(a1p.add(up - 1)), load8(a1p.add(up + 1))),
                    _mm256_add_epi32(load8(a1p.add(dn - 1)), load8(a1p.add(dn + 1))),
                );
                let a1_cross = _mm256_add_epi32(
                    _mm256_add_epi32(load8(a1p.add(up)), load8(a1p.add(dn))),
                    _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(ui - 1)), load8(a1p.add(ui + 1))), load8(a1p.add(ui))),
                );
                let ac1 = _mm256_add_epi32(mul3(a1_diag), _mm256_slli_epi32(a1_cross, 2));
                let b1_diag = _mm256_add_epi32(
                    _mm256_add_epi32(load8(b1p.add(up - 1)), load8(b1p.add(up + 1))),
                    _mm256_add_epi32(load8(b1p.add(dn - 1)), load8(b1p.add(dn + 1))),
                );
                let b1_cross = _mm256_add_epi32(
                    _mm256_add_epi32(load8(b1p.add(up)), load8(b1p.add(dn))),
                    _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(ui - 1)), load8(b1p.add(ui + 1))), load8(b1p.add(ui))),
                );
                let bc1 = _mm256_add_epi32(mul3(b1_diag), _mm256_slli_epi32(b1_cross, 2));
                let f1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac1, vp), bc1), v256), 9);
                let v = _mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq1, _mm256_sub_epi32(f1, vur)));
                let res = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11), zero), vmax);
                let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(res, res), 0xD8);
                _mm_storeu_si128(dr.add(c).cast(), _mm256_castsi256_si128(packed));
                c += 8;
            }
        }
        // Scalar tail for remaining < 8 pixels.
        while c < r.w {
            let p = *wr.add(c);
            let ur = p << 4;
            let (up, ui, dn) = (up_base + c, ui_base + c, dn_base + c);
            let mut v = p << 11;
            if r0 != 0 {
                let f0 = if even {
                    let ac2 = 5 * (*a2p.add(up - 1) + *a2p.add(up + 1) + *a2p.add(dn - 1) + *a2p.add(dn + 1)) + 6 * (*a2p.add(up) + *a2p.add(dn));
                    let bc2 = 5 * (*b2p.add(up - 1) + *b2p.add(up + 1) + *b2p.add(dn - 1) + *b2p.add(dn + 1)) + 6 * (*b2p.add(up) + *b2p.add(dn));
                    (ac2 * p + bc2 + (1 << 8)) >> 9
                } else {
                    let ac2 = 5 * (*a2p.add(ui - 1) + *a2p.add(ui + 1)) + 6 * *a2p.add(ui);
                    let bc2 = 5 * (*b2p.add(ui - 1) + *b2p.add(ui + 1)) + 6 * *b2p.add(ui);
                    (ac2 * p + bc2 + (1 << 7)) >> 8
                };
                v += xq0 * (f0 - ur);
            }
            if r1 != 0 {
                let ac1 = 3 * (*a1p.add(up - 1) + *a1p.add(up + 1) + *a1p.add(dn - 1) + *a1p.add(dn + 1))
                    + 4 * (*a1p.add(up) + *a1p.add(dn) + *a1p.add(ui - 1) + *a1p.add(ui + 1) + *a1p.add(ui));
                let bc1 = 3 * (*b1p.add(up - 1) + *b1p.add(up + 1) + *b1p.add(dn - 1) + *b1p.add(dn + 1))
                    + 4 * (*b1p.add(up) + *b1p.add(dn) + *b1p.add(ui - 1) + *b1p.add(ui + 1) + *b1p.add(ui));
                let f1 = (ac1 * p + bc1 + (1 << 8)) >> 9;
                v += xq1 * (f1 - ur);
            }
            *dr.add(c) = ((v + (1 << 10)) >> 11).clamp(0, maxv) as u16;
            c += 1;
        }
    }
}

/// The self-guided filter (spec 7.17.3) of one rectangle, with the weights of its unit.
fn self_guided(sc: &mut LrScratch, r: Rect, u: &Unit, bd: u32, out: &mut Band) {
    let set = SGR_PARAMS[u.set];
    let (r0, s0, r1, s1) = (set[0] as usize, set[1], set[2] as usize, set[3]);
    let (xq0, xq1) = if r0 == 0 {
        (0i64, (1 << 7) - u.xqd[1] as i64)
    } else if r1 == 0 {
        (u.xqd[0] as i64, 0)
    } else {
        (u.xqd[0] as i64, (1 << 7) - u.xqd[0] as i64 - u.xqd[1] as i64)
    };
    let ww = r.w + 6;
    #[cfg(target_arch = "x86_64")]
    if bd <= 10 && r.w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        let w1 = build_integral_u32(&sc.win, ww, r.h + 6, &mut sc.sum32, &mut sc.ssq32);
        // SAFETY: AVX2 checked above; `bd <= 10` ensures all intermediate values fit `i32`.
        unsafe {
            if r1 != 0 {
                fill_box_ab_avx2(&sc.sum32, &sc.ssq32, w1, r, 1, s1, bd, &mut sc.a1_32, &mut sc.b1_32);
            }
            if r0 != 0 {
                fill_box_ab_avx2(&sc.sum32, &sc.ssq32, w1, r, 2, s0, bd, &mut sc.a2_32, &mut sc.b2_32);
            }
            self_guided_combine_avx2(&sc.win, &sc.a1_32, &sc.b1_32, &sc.a2_32, &sc.b2_32, r, r0, r1, xq0 as i32, xq1 as i32, (1i32 << bd) - 1, out);
        }
        return;
    }
    let aw = r.w + 2;
    let w1 = build_integral(&sc.win, ww, r.h + 6, &mut sc.sum, &mut sc.ssq);
    if r1 != 0 {
        fill_box_ab(&sc.sum, &sc.ssq, w1, r, 1, s1, bd, &mut sc.a1, &mut sc.b1);
    }
    if r0 != 0 {
        fill_box_ab(&sc.sum, &sc.ssq, w1, r, 2, s0, bd, &mut sc.a2, &mut sc.b2);
    }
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
/// deblocked planes from before CDEF, which the stripe boundaries read. Because each 64-row stripe
/// reads `cdef` exclusively within its own disjoint rows `[y0..=y1]` (and `pre` outside them),
/// stripes restore in-place via a small L2-resident thread-local stripe buffer with zero full-frame
/// plane clones, both single-threaded and multi-threaded.
pub fn loop_restore(f: &mut FrameDec, pre: &[Plane; 3], threads: usize) {
    let mut planes = std::mem::replace(&mut f.planes, [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)]);
    {
        let f: &FrameDec = f;
        let mut jobs = Vec::new();
        for (plane, pl) in planes.iter_mut().enumerate().take(f.num_planes) {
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
        for_each_par(jobs, threads, |(plane, m, mut band)| lr_stripe_inplace(f, pre, plane, m, &mut band));
    }
    f.planes = planes;
}

/// Restores stripe `m` of one plane in place: reads `band` (CDEF rows `y0..=y1`) and `pre`
/// (above/below boundary rows), writes restored units into a thread-local stripe buffer, then
/// copies restored unit rectangles back into `band`.
fn lr_stripe_inplace(f: &FrameDec, pre: &[Plane; 3], plane: usize, m: usize, band: &mut Band) {
    let bd = f.bd;
    let (sx, sy) = if plane == 0 { (0, 0) } else { (f.ss[0], f.ss[1]) };
    let pw = (f.h.upscaled_width as usize + sx) >> sx;
    let ph = (f.h.height as usize + sy) >> sy;
    let unit = f.h.lr_size[plane] as usize;
    let lr = &f.lr[plane];
    // StripeStartY is 64 luma rows (offset by 8) per stripe; the first stripe starts above the frame.
    let ss = (64 * m as isize - 8) >> sy;
    let se = ss + (64 >> sy) as isize - 1;
    let y0 = ss.max(0) as usize;
    let y1 = (se.min(ph as isize - 1)) as usize;
    // Stripes never straddle a unit row (unit rows are offset by 8 luma rows too).
    let ur = (lr.rows - 1).min((y0 + (8 >> sy)) / unit);
    if (0..lr.cols).all(|uc| lr.u[ur * lr.cols + uc].typ == RESTORE_NONE) {
        return;
    }
    let sh = y1 + 1 - y0;
    let stride = band.stride;
    std::thread_local! {
        static SCRATCH: std::cell::RefCell<LrScratch> = std::cell::RefCell::new(LrScratch::default());
    }
    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let need = sh * stride;
        if sc.stripe_out.len() < need {
            sc.stripe_out.resize(need, 0);
        }
        let mut stripe_out = std::mem::take(&mut sc.stripe_out);
        {
            let src = Source {
                cdef: band.data,
                cdef_stride: stride,
                cdef_row0: y0,
                pre: &pre[plane],
                pw: pw as isize,
                ph: ph as isize,
                ss,
                se,
            };
            let mut out = Band { data: &mut stripe_out[..need], stride, row0: y0 };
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
                let r = Rect { x0, y0, w: x1 - x0, h: sh };
                fill_window(&src, r, &mut sc.win);
                match u.typ {
                    RESTORE_WIENER => {
                        let LrScratch { win, mid, .. } = &mut *sc;
                        wiener(win, mid, r, &u.wiener, bd, &mut out);
                    }
                    _ => self_guided(&mut sc, r, &u, bd, &mut out),
                }
            }
        }
        for uc in 0..lr.cols {
            let x0 = uc * unit;
            let x1 = if uc + 1 == lr.cols { pw } else { (uc + 1) * unit };
            if x0 >= x1 || lr.u[ur * lr.cols + uc].typ == RESTORE_NONE {
                continue;
            }
            for j in 0..sh {
                let off = j * stride + x0;
                band.data[off..off + (x1 - x0)].copy_from_slice(&stripe_out[off..off + (x1 - x0)]);
            }
        }
        sc.stripe_out = stripe_out;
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

    #[test]
    fn self_guided_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 0xCAFE_BABEu32;
        let mut next = |mask: u32| -> i32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) & mask) as i32
        };
        for &bd in &[8u32, 10] {
            let mask = (1u32 << bd) - 1;
            for set in 0..16 {
                for &(w, h, y0) in &[(13usize, 9usize, 0usize), (16, 12, 1), (25, 17, 2)] {
                    let r = Rect { x0: 4, y0, w, h };
                    let ww = w + 6;
                    let win: Vec<i32> = (0..ww * (h + 6)).map(|_| next(mask)).collect();
                    let u = Unit { typ: RESTORE_SGRPROJ, wiener: [[0; 3]; 2], set, xqd: [-32, 47] };
                    let stride = 40usize;
                    let mut a = vec![0u16; stride * (y0 + h + 4)];
                    let mut b = vec![0u16; stride * (y0 + h + 4)];
                    let mut sc_avx = LrScratch { win: win.clone(), ..LrScratch::default() };
                    let mut band_a = Band { data: &mut a, stride, row0: 0 };
                    self_guided(&mut sc_avx, r, &u, bd, &mut band_a);

                    // Pure scalar i64 path
                    let mut sc_ref = LrScratch { win, ..LrScratch::default() };
                    let s = SGR_PARAMS[set];
                    let (r0, s0, r1, s1) = (s[0] as usize, s[1], s[2] as usize, s[3]);
                    let w1 = build_integral(&sc_ref.win, ww, h + 6, &mut sc_ref.sum, &mut sc_ref.ssq);
                    if r1 != 0 {
                        fill_box_ab(&sc_ref.sum, &sc_ref.ssq, w1, r, 1, s1, bd, &mut sc_ref.a1, &mut sc_ref.b1);
                    }
                    if r0 != 0 {
                        fill_box_ab(&sc_ref.sum, &sc_ref.ssq, w1, r, 2, s0, bd, &mut sc_ref.a2, &mut sc_ref.b2);
                    }
                    let (xq0, xq1) = if r0 == 0 {
                        (0i64, (1 << 7) - u.xqd[1] as i64)
                    } else if r1 == 0 {
                        (u.xqd[0] as i64, 0)
                    } else {
                        (u.xqd[0] as i64, (1 << 7) - u.xqd[0] as i64 - u.xqd[1] as i64)
                    };
                    let maxv = (1i64 << bd) - 1;
                    let aw = w + 2;
                    for j in 0..h {
                        let yabs = y0 + j;
                        let even = yabs.is_multiple_of(2);
                        for c in 0..w {
                            let p = sc_ref.win[(j + 3) * ww + 3 + c] as i64;
                            let ur = p << 4;
                            let up = j * aw + 1 + c;
                            let ui = (j + 1) * aw + 1 + c;
                            let dn = (j + 2) * aw + 1 + c;
                            let mut v = p << 11;
                            if r0 != 0 {
                                let f0 = if even {
                                    let ac2 = 5 * (sc_ref.a2[up - 1] + sc_ref.a2[up + 1] + sc_ref.a2[dn - 1] + sc_ref.a2[dn + 1]) + 6 * (sc_ref.a2[up] + sc_ref.a2[dn]);
                                    let bc2 = 5 * (sc_ref.b2[up - 1] + sc_ref.b2[up + 1] + sc_ref.b2[dn - 1] + sc_ref.b2[dn + 1]) + 6 * (sc_ref.b2[up] + sc_ref.b2[dn]);
                                    (ac2 * p + bc2 + (1 << 8)) >> 9
                                } else {
                                    let ac2 = 5 * (sc_ref.a2[ui - 1] + sc_ref.a2[ui + 1]) + 6 * sc_ref.a2[ui];
                                    let bc2 = 5 * (sc_ref.b2[ui - 1] + sc_ref.b2[ui + 1]) + 6 * sc_ref.b2[ui];
                                    (ac2 * p + bc2 + (1 << 7)) >> 8
                                };
                                v += xq0 * (f0 - ur);
                            }
                            if r1 != 0 {
                                let ac1 = 3 * (sc_ref.a1[up - 1] + sc_ref.a1[up + 1] + sc_ref.a1[dn - 1] + sc_ref.a1[dn + 1])
                                    + 4 * (sc_ref.a1[up] + sc_ref.a1[dn] + sc_ref.a1[ui - 1] + sc_ref.a1[ui + 1] + sc_ref.a1[ui]);
                                let bc1 = 3 * (sc_ref.b1[up - 1] + sc_ref.b1[up + 1] + sc_ref.b1[dn - 1] + sc_ref.b1[dn + 1])
                                    + 4 * (sc_ref.b1[up] + sc_ref.b1[dn] + sc_ref.b1[ui - 1] + sc_ref.b1[ui + 1] + sc_ref.b1[ui]);
                                let f1 = (ac1 * p + bc1 + (1 << 8)) >> 9;
                                v += xq1 * (f1 - ur);
                            }
                            b[yabs * stride + r.x0 + c] = ((v + (1 << 10)) >> 11).clamp(0, maxv) as u16;
                        }
                    }
                    assert_eq!(a, b, "bd={bd} set={set} w={w} h={h} y0={y0}");
                }
            }
        }
    }
}
