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
    win_u16: Vec<u16>,
    win_u8: Vec<u8>,
    mid_i16: Vec<i16>,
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
    stripe_out_u8: Vec<u8>,
}

/// Native 8-bit LR stripe source: reads CDEF output inside `[ss, se]` and tiny 2-row saved
/// deblocked strips above and below the stripe (zero 6.27 MB full-frame `PRE` clone!).
struct Source8<'a> {
    cdef: &'a [u8],
    cdef_stride: usize,
    cdef_row0: usize,
    pre_above: [&'a [u8]; 2],
    pre_below: [&'a [u8]; 2],
    pw: isize,
    ph: isize,
    ss: isize,
    se: isize,
}

impl<'a> Source8<'a> {
    #[inline(always)]
    fn row_slice(&self, y: isize) -> &'a [u8] {
        let y = y.clamp(0, self.ph - 1);
        if y < self.ss {
            if y <= self.ss - 2 {
                self.pre_above[0]
            } else {
                self.pre_above[1]
            }
        } else if y > self.se {
            if y == self.se + 1 {
                self.pre_below[0]
            } else {
                self.pre_below[1]
            }
        } else {
            let ry = y as usize - self.cdef_row0;
            &self.cdef[ry * self.cdef_stride..]
        }
    }
}

fn fill_window_u8(src: &Source8, r: Rect, v: &mut Vec<u8>) {
    let ww = r.w + 6;
    let total = ww * (r.h + 6);
    v.resize(total, 0);
    let last = src.pw - 1;
    let inside_x = r.x0 >= 3 && (r.x0 + r.w + 3) as isize <= src.pw;
    for (j, row) in v[..total].chunks_exact_mut(ww).enumerate() {
        let line = src.row_slice((r.y0 + j) as isize - 3);
        if inside_x {
            row.copy_from_slice(&line[r.x0 - 3..r.x0 - 3 + ww]);
        } else {
            for (i, s) in row.iter_mut().enumerate() {
                let x = (r.x0 as isize + i as isize - 3).clamp(0, last) as usize;
                *s = line[x];
            }
        }
    }
}

/// Copies the source rectangle with a 3-pixel margin directly as `u16` (no `u16 -> i32` widening)
/// for the 16-wide `vpmaddwd` Wiener filter.
fn fill_window_u16(src: &Source, r: Rect, v: &mut Vec<u16>) {
    let ww = r.w + 6;
    let total = ww * (r.h + 6);
    v.resize(total, 0);
    let last = src.pw - 1;
    let inside_x = r.x0 >= 3 && (r.x0 + r.w + 3) as isize <= src.pw;
    for (j, row) in v[..total].chunks_exact_mut(ww).enumerate() {
        let line = src.row_slice((r.y0 + j) as isize - 3);
        if inside_x {
            row.copy_from_slice(&line[r.x0 - 3..r.x0 - 3 + ww]);
        } else {
            for (i, s) in row.iter_mut().enumerate() {
                let x = (r.x0 as isize + i as isize - 3).clamp(0, last) as usize;
                *s = line[x];
            }
        }
    }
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

/// 16-wide `vpmaddwd` AVX2 Wiener filter over `u16` window -> `i16` intermediate -> `u16` output.
/// Exact for 8, 10, and 12-bit: `s0 + s6 <= 8190` fits in `i16`, `mid in [-8192, 24575]` fits in `i16`,
/// and vertical pairs `(r0, r6) * (vf[0], vf[0])` never overflow `i32` (`<= 10.7M`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn wiener_avx2(
    win: &[u16],
    mid: &mut [i16],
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
    #[inline(always)]
    fn pack_pair(a: i32, b: i32) -> i32 {
        ((a as i16 as u16 as u32) | ((b as i16 as u16 as u32) << 16)) as i32
    }

    let ww = r.w + 6;
    let rw = r.w;
    let rh_add = 1i32 << (round_h - 1);
    let rv_add = 1i32 << (round_v - 1);
    let hi_bound = limit - offset;

    // Horizontal pass: 16 pixels/iter using only 2 `vpmaddwd` per 8 pixels and ZERO `vpermq`!
    let hk01 = _mm256_set1_epi32(pack_pair(hf[0], hf[1]));
    let hk23 = _mm256_set1_epi32(pack_pair(hf[2], hf[3]));
    let vrh = _mm256_set1_epi32(rh_add);
    let vmin_h = _mm256_set1_epi32(-offset);
    let vmax_h = _mm256_set1_epi32(hi_bound);
    let wp = win.as_ptr();
    let mp = mid.as_mut_ptr();
    for j in 0..r.h + 6 {
        let wr = wp.add(j * ww);
        let mr = mp.add(j * rw);
        let mut c = 0usize;
        while c + 16 <= rw {
            let s0 = _mm256_loadu_si256(wr.add(c).cast());
            let s1 = _mm256_loadu_si256(wr.add(c + 1).cast());
            let s2 = _mm256_loadu_si256(wr.add(c + 2).cast());
            let s3 = _mm256_loadu_si256(wr.add(c + 3).cast());
            let s4 = _mm256_loadu_si256(wr.add(c + 4).cast());
            let s5 = _mm256_loadu_si256(wr.add(c + 5).cast());
            let s6 = _mm256_loadu_si256(wr.add(c + 6).cast());
            let a06 = _mm256_add_epi16(s0, s6);
            let a15 = _mm256_add_epi16(s1, s5);
            let a24 = _mm256_add_epi16(s2, s4);
            let lo = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a06, a15), hk01), _mm256_madd_epi16(_mm256_unpacklo_epi16(a24, s3), hk23)),
                vrh,
            );
            let hi = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a06, a15), hk01), _mm256_madd_epi16(_mm256_unpackhi_epi16(a24, s3), hk23)),
                vrh,
            );
            let (sl, sh) = if round_h == 3 {
                (_mm256_srai_epi32::<3>(lo), _mm256_srai_epi32::<3>(hi))
            } else {
                (_mm256_srai_epi32::<5>(lo), _mm256_srai_epi32::<5>(hi))
            };
            let cl = _mm256_min_epi32(_mm256_max_epi32(sl, vmin_h), vmax_h);
            let ch = _mm256_min_epi32(_mm256_max_epi32(sh, vmin_h), vmax_h);
            // `unpacklo`=[0..4|8..12], `unpackhi`=[4..8|12..16] -> `packs_epi32(cl, ch)`=[0..16] linearly!
            _mm256_storeu_si256(mr.add(c).cast(), _mm256_packs_epi32(cl, ch));
            c += 16;
        }
        if c + 8 <= rw {
            let hk01_128 = _mm256_castsi256_si128(hk01);
            let hk23_128 = _mm256_castsi256_si128(hk23);
            let vrh_128 = _mm256_castsi256_si128(vrh);
            let vmin_128 = _mm256_castsi256_si128(vmin_h);
            let vmax_128 = _mm256_castsi256_si128(vmax_h);
            let s0 = _mm_loadu_si128(wr.add(c).cast());
            let s1 = _mm_loadu_si128(wr.add(c + 1).cast());
            let s2 = _mm_loadu_si128(wr.add(c + 2).cast());
            let s3 = _mm_loadu_si128(wr.add(c + 3).cast());
            let s4 = _mm_loadu_si128(wr.add(c + 4).cast());
            let s5 = _mm_loadu_si128(wr.add(c + 5).cast());
            let s6 = _mm_loadu_si128(wr.add(c + 6).cast());
            let a06 = _mm_add_epi16(s0, s6);
            let a15 = _mm_add_epi16(s1, s5);
            let a24 = _mm_add_epi16(s2, s4);
            let lo = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a06, a15), hk01_128), _mm_madd_epi16(_mm_unpacklo_epi16(a24, s3), hk23_128)), vrh_128);
            let hi = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(a06, a15), hk01_128), _mm_madd_epi16(_mm_unpackhi_epi16(a24, s3), hk23_128)), vrh_128);
            let (sl, sh) = if round_h == 3 {
                (_mm_srai_epi32::<3>(lo), _mm_srai_epi32::<3>(hi))
            } else {
                (_mm_srai_epi32::<5>(lo), _mm_srai_epi32::<5>(hi))
            };
            let cl = _mm_min_epi32(_mm_max_epi32(sl, vmin_128), vmax_128);
            let ch = _mm_min_epi32(_mm_max_epi32(sh, vmin_128), vmax_128);
            _mm_storeu_si128(mr.add(c).cast(), _mm_packs_epi32(cl, ch));
            c += 8;
        }
        while c < rw {
            let acc = hf[0] * (*wr.add(c) as i32 + *wr.add(c + 6) as i32)
                + hf[1] * (*wr.add(c + 1) as i32 + *wr.add(c + 5) as i32)
                + hf[2] * (*wr.add(c + 2) as i32 + *wr.add(c + 4) as i32)
                + hf[3] * *wr.add(c + 3) as i32;
            *mr.add(c) = ((acc + rh_add) >> round_h).clamp(-offset, hi_bound) as i16;
            c += 1;
        }
    }

    // Vertical pass: 16-column stripes with 6-row sliding `i16` window + `vpmaddwd`, ZERO `vpermq`!
    let vk0 = _mm256_set1_epi32(pack_pair(vf[0], vf[0]));
    let vk1 = _mm256_set1_epi32(pack_pair(vf[1], vf[1]));
    let vk2 = _mm256_set1_epi32(pack_pair(vf[2], vf[2]));
    let vk3 = _mm256_set1_epi32(pack_pair(vf[3], 0));
    let vrv = _mm256_set1_epi32(rv_add);
    let zero = _mm256_setzero_si256();
    let vmax_v = _mm256_set1_epi32(maxv);
    let dp = out.data.as_mut_ptr();
    let ostride = out.stride;
    let ybase = r.y0 - out.row0;

    let mut c = 0usize;
    while c + 16 <= rw {
        let mc = mp.add(c);
        let mut r0 = _mm256_loadu_si256(mc.cast());
        let mut r1 = _mm256_loadu_si256(mc.add(rw).cast());
        let mut r2 = _mm256_loadu_si256(mc.add(2 * rw).cast());
        let mut r3 = _mm256_loadu_si256(mc.add(3 * rw).cast());
        let mut r4 = _mm256_loadu_si256(mc.add(4 * rw).cast());
        let mut r5 = _mm256_loadu_si256(mc.add(5 * rw).cast());
        for j in 0..r.h {
            let r6 = _mm256_loadu_si256(mc.add((j + 6) * rw).cast());
            let mut lo = _mm256_add_epi32(vrv, _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r6), vk0));
            let mut hi = _mm256_add_epi32(vrv, _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r6), vk0));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r1, r5), vk1));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r1, r5), vk1));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r4), vk2));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r4), vk2));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r3, zero), vk3));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r3, zero), vk3));
            let (sl, sh) = if round_v == 11 {
                (_mm256_srai_epi32::<11>(lo), _mm256_srai_epi32::<11>(hi))
            } else {
                (_mm256_srai_epi32::<9>(lo), _mm256_srai_epi32::<9>(hi))
            };
            let cl = _mm256_min_epi32(_mm256_max_epi32(sl, zero), vmax_v);
            let ch = _mm256_min_epi32(_mm256_max_epi32(sh, zero), vmax_v);
            _mm256_storeu_si256(dp.add((ybase + j) * ostride + r.x0 + c).cast(), _mm256_packus_epi32(cl, ch));
            r0 = r1;
            r1 = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = r6;
        }
        c += 16;
    }
    if c + 8 <= rw {
        let vk0_128 = _mm256_castsi256_si128(vk0);
        let vk1_128 = _mm256_castsi256_si128(vk1);
        let vk2_128 = _mm256_castsi256_si128(vk2);
        let vk3_128 = _mm256_castsi256_si128(vk3);
        let vrv_128 = _mm256_castsi256_si128(vrv);
        let zero_128 = _mm_setzero_si128();
        let vmax_128 = _mm256_castsi256_si128(vmax_v);
        let mc = mp.add(c);
        let mut r0 = _mm_loadu_si128(mc.cast());
        let mut r1 = _mm_loadu_si128(mc.add(rw).cast());
        let mut r2 = _mm_loadu_si128(mc.add(2 * rw).cast());
        let mut r3 = _mm_loadu_si128(mc.add(3 * rw).cast());
        let mut r4 = _mm_loadu_si128(mc.add(4 * rw).cast());
        let mut r5 = _mm_loadu_si128(mc.add(5 * rw).cast());
        for j in 0..r.h {
            let r6 = _mm_loadu_si128(mc.add((j + 6) * rw).cast());
            let mut lo = _mm_add_epi32(vrv_128, _mm_madd_epi16(_mm_unpacklo_epi16(r0, r6), vk0_128));
            let mut hi = _mm_add_epi32(vrv_128, _mm_madd_epi16(_mm_unpackhi_epi16(r0, r6), vk0_128));
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r1, r5), vk1_128));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r1, r5), vk1_128));
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r4), vk2_128));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r4), vk2_128));
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r3, zero_128), vk3_128));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r3, zero_128), vk3_128));
            let (sl, sh) = if round_v == 11 {
                (_mm_srai_epi32::<11>(lo), _mm_srai_epi32::<11>(hi))
            } else {
                (_mm_srai_epi32::<9>(lo), _mm_srai_epi32::<9>(hi))
            };
            let cl = _mm_min_epi32(_mm_max_epi32(sl, zero_128), vmax_128);
            let ch = _mm_min_epi32(_mm_max_epi32(sh, zero_128), vmax_128);
            _mm_storeu_si128(dp.add((ybase + j) * ostride + r.x0 + c).cast(), _mm_packus_epi32(cl, ch));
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
            let acc = vf[0] * (*mp.add(j * rw + c) as i32 + *mp.add((j + 6) * rw + c) as i32)
                + vf[1] * (*mp.add((j + 1) * rw + c) as i32 + *mp.add((j + 5) * rw + c) as i32)
                + vf[2] * (*mp.add((j + 2) * rw + c) as i32 + *mp.add((j + 4) * rw + c) as i32)
                + vf[3] * *mp.add((j + 3) * rw + c) as i32;
            *dp.add((ybase + j) * ostride + r.x0 + c) = ((acc + rv_add) >> round_v).clamp(0, maxv) as u16;
        }
        c += 1;
    }
}

/// The Wiener filter (spec 7.17.4) of one rectangle.
fn wiener(win: &[u16], mid: &mut Vec<i16>, r: Rect, coef: &[[i32; 3]; 2], bd: u32, out: &mut Band) {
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
    #[cfg(target_arch = "aarch64")]
    if r.w >= 8 && r.h > 0 {
        let first = |f: &[i32; 7]| [f[0] as i16, f[1] as i16, f[2] as i16, f[3] as i16];
        let at = (r.y0 - out.row0) * out.stride + r.x0;
        super::neon::wiener(win, mid, (r.w, r.h), first(&vf), first(&hf), bd, &mut out.data[at..], out.stride);
        return;
    }

    let ww = r.w + 6;
    // Horizontal pass over every window row: row j is the sample row y0 + j - 3.
    for j in 0..r.h + 6 {
        for c in 0..r.w {
            let w0 = j * ww + c;
            let acc = hf[0] * (win[w0] as i32 + win[w0 + 6] as i32)
                + hf[1] * (win[w0 + 1] as i32 + win[w0 + 5] as i32)
                + hf[2] * (win[w0 + 2] as i32 + win[w0 + 4] as i32)
                + hf[3] * win[w0 + 3] as i32;
            mid[j * r.w + c] = (((acc + (1 << (round_h - 1))) >> round_h).clamp(-offset, limit - offset)) as i16;
        }
    }
    // Vertical pass.
    for j in 0..r.h {
        for c in 0..r.w {
            let acc = vf[0] * (mid[j * r.w + c] as i32 + mid[(j + 6) * r.w + c] as i32)
                + vf[1] * (mid[(j + 1) * r.w + c] as i32 + mid[(j + 5) * r.w + c] as i32)
                + vf[2] * (mid[(j + 2) * r.w + c] as i32 + mid[(j + 4) * r.w + c] as i32)
                + vf[3] * mid[(j + 3) * r.w + c] as i32;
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

/// The self-guided filter with NEON, for rectangles at least 8 samples wide. `win` is the
/// rectangle with 3 more samples on each side; `dst` starts at its first sample.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn self_guided_neon<S: super::neon::Sample8, T: super::neon::Sample8>(
    win: &[S],
    [sum, ssq]: [&mut Vec<u32>; 2],
    [a1, b1, a2, b2]: [&mut Vec<i32>; 4],
    r: Rect,
    set: [u32; 4],
    xq: (i32, i32),
    bd: u32,
    dst: &mut [T],
    stride: usize,
) {
    use super::neon::{box_ab, self_guided_combine};
    let (size, odd) = ((r.w, r.h), !r.y0.is_multiple_of(2));
    if set[2] != 0 {
        box_ab::<1, 3, S>(win, size, set[3], bd, 0, &SGR_X_BY_X_I32, (&mut *sum, &mut *ssq), a1, b1);
    }
    if set[0] != 0 {
        // Box row `i` is frame row `y0 + i - 1`; only the odd frame rows are used.
        box_ab::<2, 5, S>(win, size, set[1], bd, odd as usize, &SGR_X_BY_X_I32, (sum, ssq), a2, b2);
    }
    let combine = match (set[0] != 0, set[2] != 0) {
        (true, true) => self_guided_combine::<true, true, S, T>,
        (true, false) => self_guided_combine::<true, false, S, T>,
        _ => self_guided_combine::<false, true, S, T>,
    };
    combine(win, size, (a2, b2), (a1, b1), xq, odd, bd, dst, stride);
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
    #[cfg(target_arch = "aarch64")]
    if r.w >= 8 {
        let LrScratch { win, sum32, ssq32, a1_32, b1_32, a2_32, b2_32, .. } = sc;
        let dst = &mut out.data[(r.y0 - out.row0) * out.stride + r.x0..];
        self_guided_neon(win, [sum32, ssq32], [a1_32, b1_32, a2_32, b2_32], r, set, (xq0 as i32, xq1 as i32), bd, dst, out.stride);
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
                match u.typ {
                    RESTORE_WIENER => {
                        fill_window_u16(&src, r, &mut sc.win_u16);
                        let LrScratch { win_u16, mid_i16, .. } = &mut *sc;
                        wiener(win_u16, mid_i16, r, &u.wiener, bd, &mut out);
                    }
                    _ => {
                        fill_window(&src, r, &mut sc.win);
                        self_guided(&mut sc, r, &u, bd, &mut out);
                    }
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

/// Native 8-bit 16-wide AVX2 Wiener filter directly `win_u8 -> mid_i16 -> out_u8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn wiener_u8_avx2(
    win: &[u8],
    mid: &mut [i16],
    r: Rect,
    vf: &[i32; 7],
    hf: &[i32; 7],
    out: &mut [u8],
    ostride: usize,
    out_row0: usize,
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    fn pack_pair(a: i32, b: i32) -> i32 {
        ((a as i16 as u16 as u32) | ((b as i16 as u16 as u32) << 16)) as i32
    }

    let ww = r.w + 6;
    let rw = r.w;
    let offset = 2048i32;
    let hi_bound = 6143i32;

    let hk01 = _mm256_set1_epi32(pack_pair(hf[0], hf[1]));
    let hk23 = _mm256_set1_epi32(pack_pair(hf[2], hf[3]));
    let vrh = _mm256_set1_epi32(4);
    let vmin_h = _mm256_set1_epi32(-offset);
    let vmax_h = _mm256_set1_epi32(hi_bound);
    let wp = win.as_ptr();
    let mp = mid.as_mut_ptr();
    for j in 0..r.h + 6 {
        let wr = wp.add(j * ww);
        let mr = mp.add(j * rw);
        let mut c = 0usize;
        while c + 16 <= rw {
            let s0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wr.add(c).cast()));
            let s1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wr.add(c + 1).cast()));
            let s2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wr.add(c + 2).cast()));
            let s3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wr.add(c + 3).cast()));
            let s4 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wr.add(c + 4).cast()));
            let s5 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wr.add(c + 5).cast()));
            let s6 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wr.add(c + 6).cast()));
            let a06 = _mm256_add_epi16(s0, s6);
            let a15 = _mm256_add_epi16(s1, s5);
            let a24 = _mm256_add_epi16(s2, s4);
            let lo = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a06, a15), hk01), _mm256_madd_epi16(_mm256_unpacklo_epi16(a24, s3), hk23)),
                vrh,
            );
            let hi = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a06, a15), hk01), _mm256_madd_epi16(_mm256_unpackhi_epi16(a24, s3), hk23)),
                vrh,
            );
            let cl = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<3>(lo), vmin_h), vmax_h);
            let ch = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<3>(hi), vmin_h), vmax_h);
            _mm256_storeu_si256(mr.add(c).cast(), _mm256_packs_epi32(cl, ch));
            c += 16;
        }
        if c + 8 <= rw {
            let hk01_128 = _mm256_castsi256_si128(hk01);
            let hk23_128 = _mm256_castsi256_si128(hk23);
            let vrh_128 = _mm256_castsi256_si128(vrh);
            let vmin_128 = _mm256_castsi256_si128(vmin_h);
            let vmax_128 = _mm256_castsi256_si128(vmax_h);
            let s0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wr.add(c).cast()));
            let s1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wr.add(c + 1).cast()));
            let s2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wr.add(c + 2).cast()));
            let s3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wr.add(c + 3).cast()));
            let s4 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wr.add(c + 4).cast()));
            let s5 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wr.add(c + 5).cast()));
            let s6 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wr.add(c + 6).cast()));
            let a06 = _mm_add_epi16(s0, s6);
            let a15 = _mm_add_epi16(s1, s5);
            let a24 = _mm_add_epi16(s2, s4);
            let lo = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a06, a15), hk01_128), _mm_madd_epi16(_mm_unpacklo_epi16(a24, s3), hk23_128)), vrh_128);
            let hi = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(a06, a15), hk01_128), _mm_madd_epi16(_mm_unpackhi_epi16(a24, s3), hk23_128)), vrh_128);
            let cl = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<3>(lo), vmin_128), vmax_128);
            let ch = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<3>(hi), vmin_128), vmax_128);
            _mm_storeu_si128(mr.add(c).cast(), _mm_packs_epi32(cl, ch));
            c += 8;
        }
        while c < rw {
            let acc = hf[0] * (*wr.add(c) as i32 + *wr.add(c + 6) as i32)
                + hf[1] * (*wr.add(c + 1) as i32 + *wr.add(c + 5) as i32)
                + hf[2] * (*wr.add(c + 2) as i32 + *wr.add(c + 4) as i32)
                + hf[3] * *wr.add(c + 3) as i32;
            *mr.add(c) = ((acc + 4) >> 3).clamp(-offset, hi_bound) as i16;
            c += 1;
        }
    }

    let vk0 = _mm256_set1_epi32(pack_pair(vf[0], vf[0]));
    let vk1 = _mm256_set1_epi32(pack_pair(vf[1], vf[1]));
    let vk2 = _mm256_set1_epi32(pack_pair(vf[2], vf[2]));
    let vk3 = _mm256_set1_epi32(pack_pair(vf[3], 0));
    let vrv = _mm256_set1_epi32(1024);
    let zero = _mm256_setzero_si256();
    let dp = out.as_mut_ptr();
    let ybase = r.y0 - out_row0;

    let mut c = 0usize;
    while c + 16 <= rw {
        let mc = mp.add(c);
        let mut r0 = _mm256_loadu_si256(mc.cast());
        let mut r1 = _mm256_loadu_si256(mc.add(rw).cast());
        let mut r2 = _mm256_loadu_si256(mc.add(2 * rw).cast());
        let mut r3 = _mm256_loadu_si256(mc.add(3 * rw).cast());
        let mut r4 = _mm256_loadu_si256(mc.add(4 * rw).cast());
        let mut r5 = _mm256_loadu_si256(mc.add(5 * rw).cast());
        for j in 0..r.h {
            let r6 = _mm256_loadu_si256(mc.add((j + 6) * rw).cast());
            let mut lo = _mm256_add_epi32(vrv, _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r6), vk0));
            let mut hi = _mm256_add_epi32(vrv, _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r6), vk0));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r1, r5), vk1));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r1, r5), vk1));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r4), vk2));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r4), vk2));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r3, zero), vk3));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r3, zero), vk3));
            let p16 = _mm256_packs_epi32(_mm256_srai_epi32::<11>(lo), _mm256_srai_epi32::<11>(hi));
            _mm_storeu_si128(dp.add((ybase + j) * ostride + r.x0 + c).cast(), _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16)));
            r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6;
        }
        c += 16;
    }
    if c + 8 <= rw {
        let vk0_128 = _mm256_castsi256_si128(vk0);
        let vk1_128 = _mm256_castsi256_si128(vk1);
        let vk2_128 = _mm256_castsi256_si128(vk2);
        let vk3_128 = _mm256_castsi256_si128(vk3);
        let vrv_128 = _mm256_castsi256_si128(vrv);
        let zero_128 = _mm_setzero_si128();
        let mc = mp.add(c);
        let mut r0 = _mm_loadu_si128(mc.cast());
        let mut r1 = _mm_loadu_si128(mc.add(rw).cast());
        let mut r2 = _mm_loadu_si128(mc.add(2 * rw).cast());
        let mut r3 = _mm_loadu_si128(mc.add(3 * rw).cast());
        let mut r4 = _mm_loadu_si128(mc.add(4 * rw).cast());
        let mut r5 = _mm_loadu_si128(mc.add(5 * rw).cast());
        for j in 0..r.h {
            let r6 = _mm_loadu_si128(mc.add((j + 6) * rw).cast());
            let mut lo = _mm_add_epi32(vrv_128, _mm_madd_epi16(_mm_unpacklo_epi16(r0, r6), vk0_128));
            let mut hi = _mm_add_epi32(vrv_128, _mm_madd_epi16(_mm_unpackhi_epi16(r0, r6), vk0_128));
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r1, r5), vk1_128));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r1, r5), vk1_128));
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r4), vk2_128));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r4), vk2_128));
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r3, zero_128), vk3_128));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r3, zero_128), vk3_128));
            let p16 = _mm_packs_epi32(_mm_srai_epi32::<11>(lo), _mm_srai_epi32::<11>(hi));
            _mm_storel_epi64(dp.add((ybase + j) * ostride + r.x0 + c).cast(), _mm_packus_epi16(p16, p16));
            r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6;
        }
        c += 8;
    }
    while c < rw {
        for j in 0..r.h {
            let acc = vf[0] * (*mp.add(j * rw + c) as i32 + *mp.add((j + 6) * rw + c) as i32)
                + vf[1] * (*mp.add((j + 1) * rw + c) as i32 + *mp.add((j + 5) * rw + c) as i32)
                + vf[2] * (*mp.add((j + 2) * rw + c) as i32 + *mp.add((j + 4) * rw + c) as i32)
                + vf[3] * *mp.add((j + 3) * rw + c) as i32;
            *dp.add((ybase + j) * ostride + r.x0 + c) = ((acc + 1024) >> 11).clamp(0, 255) as u8;
        }
        c += 1;
    }
}

fn wiener_u8(win: &[u8], mid: &mut Vec<i16>, r: Rect, coef: &[[i32; 3]; 2], out: &mut [u8], ostride: usize, out_row0: usize) {
    let taps = |c: &[i32; 3]| [c[0], c[1], c[2], 128 - 2 * (c[0] + c[1] + c[2]), c[2], c[1], c[0]];
    let (vf, hf) = (taps(&coef[0]), taps(&coef[1]));
    let need = (r.h + 6) * r.w;
    mid.resize(need, 0);

    #[cfg(target_arch = "x86_64")]
    if r.w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; slices cover rectangle.
        unsafe { wiener_u8_avx2(win, &mut mid[..need], r, &vf, &hf, out, ostride, out_row0) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if r.w >= 8 && r.h > 0 {
        let first = |f: &[i32; 7]| [f[0] as i16, f[1] as i16, f[2] as i16, f[3] as i16];
        let at = (r.y0 - out_row0) * ostride + r.x0;
        super::neon::wiener(win, mid, (r.w, r.h), first(&vf), first(&hf), 8, &mut out[at..], ostride);
        return;
    }

    let ww = r.w + 6;
    for j in 0..r.h + 6 {
        for c in 0..r.w {
            let w0 = j * ww + c;
            let acc = hf[0] * (win[w0] as i32 + win[w0 + 6] as i32)
                + hf[1] * (win[w0 + 1] as i32 + win[w0 + 5] as i32)
                + hf[2] * (win[w0 + 2] as i32 + win[w0 + 4] as i32)
                + hf[3] * win[w0 + 3] as i32;
            mid[j * r.w + c] = ((acc + 4) >> 3).clamp(-2048, 6143) as i16;
        }
    }
    let ybase = r.y0 - out_row0;
    for j in 0..r.h {
        for c in 0..r.w {
            let acc = vf[0] * (mid[j * r.w + c] as i32 + mid[(j + 6) * r.w + c] as i32)
                + vf[1] * (mid[(j + 1) * r.w + c] as i32 + mid[(j + 5) * r.w + c] as i32)
                + vf[2] * (mid[(j + 2) * r.w + c] as i32 + mid[(j + 4) * r.w + c] as i32)
                + vf[3] * mid[(j + 3) * r.w + c] as i32;
            out[(ybase + j) * ostride + r.x0 + c] = ((acc + 1024) >> 11).clamp(0, 255) as u8;
        }
    }
}

/// Fully-vectorized 8-bit AVX2 separable box-sum + `box_ab` directly from `win_u8` (eliminates
/// scalar `build_integral_u32` and `u16 -> i32` window widening completely!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_box_ab_u8_avx2(win: &[u8], r: Rect, rad: usize, s: u32, a: &mut Vec<i32>, b: &mut Vec<i32>) {
    use std::arch::x86_64::*;
    let ww = r.w + 6;
    let (aw, ah) = (r.w + 2, r.h + 2);
    let total = aw * ah;
    a.resize(total, 0);
    b.resize(total, 0);
    let n = ((2 * rad + 1) * (2 * rad + 1)) as i32;
    let one_over_n = if rad == 1 { 455i32 } else { 164i32 };
    let s64 = s as i64;

    let vn = _mm256_set1_epi32(n);
    let von = _mm256_set1_epi32(one_over_n);
    let zero = _mm256_setzero_si256();
    let vs64 = _mm256_set1_epi64x(s64);
    let vrnd19 = _mm256_set1_epi64x(1 << 19);
    let v255 = _mm256_set1_epi32(255);
    let v256 = _mm256_set1_epi32(256);
    let v2048 = _mm256_set1_epi32(1 << 11);

    // L1-hot single-row vertical column-sum scratch (ww <= 518 -> 3 KB total!).
    let mut vsum_stack = [0i16; 544];
    let mut vssq_stack = [0i32; 544];
    let mut vsum_heap = Vec::new();
    let mut vssq_heap = Vec::new();
    let (vsum, vssq): (&mut [i16], &mut [i32]) = if ww + 16 <= vsum_stack.len() {
        (&mut vsum_stack[..ww + 16], &mut vssq_stack[..ww + 16])
    } else {
        vsum_heap.resize(ww + 16, 0);
        vssq_heap.resize(ww + 16, 0);
        (&mut vsum_heap, &mut vssq_heap)
    };

    let wp = win.as_ptr();
    let vsp = vsum.as_mut_ptr();
    let vqp = vssq.as_mut_ptr();
    let ap = a.as_mut_ptr();
    let bp = b.as_mut_ptr();

    for i in 0..ah {
        let y = r.y0 as isize + i as isize - 1;
        if rad == 2 && y.rem_euclid(2) == 0 {
            continue;
        }
        let yc0 = i + 2 - rad;
        // 1) Vertical sum of 3 or 5 rows directly from `win_u8` (`p*p <= 65025` uses 16-wide `vpmullw`!).
        let mut x = 0usize;
        if rad == 1 {
            let p0 = wp.add(yc0 * ww);
            let p1 = p0.add(ww);
            let p2 = p1.add(ww);
            while x + 16 <= ww {
                let r0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0.add(x).cast()));
                let r1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1.add(x).cast()));
                let r2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p2.add(x).cast()));
                _mm256_storeu_si256(vsp.add(x).cast(), _mm256_add_epi16(_mm256_add_epi16(r0, r1), r2));
                let q0 = _mm256_mullo_epi16(r0, r0);
                let q1 = _mm256_mullo_epi16(r1, r1);
                let q2 = _mm256_mullo_epi16(r2, r2);
                let q0l = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(q0));
                let q1l = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(q1));
                let q2l = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(q2));
                _mm256_storeu_si256(vqp.add(x).cast(), _mm256_add_epi32(_mm256_add_epi32(q0l, q1l), q2l));
                let q0h = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(q0));
                let q1h = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(q1));
                let q2h = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(q2));
                _mm256_storeu_si256(vqp.add(x + 8).cast(), _mm256_add_epi32(_mm256_add_epi32(q0h, q1h), q2h));
                x += 16;
            }
            while x < ww {
                let a0 = *p0.add(x) as i32;
                let a1 = *p1.add(x) as i32;
                let a2 = *p2.add(x) as i32;
                *vsp.add(x) = (a0 + a1 + a2) as i16;
                *vqp.add(x) = a0 * a0 + a1 * a1 + a2 * a2;
                x += 1;
            }
        } else {
            let p0 = wp.add(yc0 * ww);
            let p1 = p0.add(ww);
            let p2 = p1.add(ww);
            let p3 = p2.add(ww);
            let p4 = p3.add(ww);
            while x + 16 <= ww {
                let r0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0.add(x).cast()));
                let r1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1.add(x).cast()));
                let r2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p2.add(x).cast()));
                let r3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p3.add(x).cast()));
                let r4 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p4.add(x).cast()));
                let s = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(r0, r1), _mm256_add_epi16(r2, r3)), r4);
                _mm256_storeu_si256(vsp.add(x).cast(), s);
                let q0 = _mm256_mullo_epi16(r0, r0);
                let q1 = _mm256_mullo_epi16(r1, r1);
                let q2 = _mm256_mullo_epi16(r2, r2);
                let q3 = _mm256_mullo_epi16(r3, r3);
                let q4 = _mm256_mullo_epi16(r4, r4);
                let ql = _mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(q0)), _mm256_cvtepu16_epi32(_mm256_castsi256_si128(q1))),
                        _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(q2)), _mm256_cvtepu16_epi32(_mm256_castsi256_si128(q3))),
                    ),
                    _mm256_cvtepu16_epi32(_mm256_castsi256_si128(q4)),
                );
                let qh = _mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(q0)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(q1))),
                        _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(q2)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(q3))),
                    ),
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(q4)),
                );
                _mm256_storeu_si256(vqp.add(x).cast(), ql);
                _mm256_storeu_si256(vqp.add(x + 8).cast(), qh);
                x += 16;
            }
            while x < ww {
                let a0 = *p0.add(x) as i32;
                let a1 = *p1.add(x) as i32;
                let a2 = *p2.add(x) as i32;
                let a3 = *p3.add(x) as i32;
                let a4 = *p4.add(x) as i32;
                *vsp.add(x) = (a0 + a1 + a2 + a3 + a4) as i16;
                *vqp.add(x) = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4;
                x += 1;
            }
        }

        // 2) Horizontal sum of 3 or 5 columns + `a`, `b` (8 wide in AVX2).
        let arow = ap.add(i * aw);
        let brow = bp.add(i * aw);
        let off = 2 - rad;
        let mut j = 0usize;
        while j + 8 <= aw {
            let x0 = j + off;
            let (sm, sq) = if rad == 1 {
                let s16 = _mm_add_epi16(
                    _mm_add_epi16(_mm_loadu_si128(vsp.add(x0).cast()), _mm_loadu_si128(vsp.add(x0 + 1).cast())),
                    _mm_loadu_si128(vsp.add(x0 + 2).cast()),
                );
                let sq = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_loadu_si256(vqp.add(x0).cast()), _mm256_loadu_si256(vqp.add(x0 + 1).cast())),
                    _mm256_loadu_si256(vqp.add(x0 + 2).cast()),
                );
                (_mm256_cvtepi16_epi32(s16), sq)
            } else {
                let s16 = _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_add_epi16(_mm_loadu_si128(vsp.add(x0).cast()), _mm_loadu_si128(vsp.add(x0 + 1).cast())),
                        _mm_add_epi16(_mm_loadu_si128(vsp.add(x0 + 2).cast()), _mm_loadu_si128(vsp.add(x0 + 3).cast())),
                    ),
                    _mm_loadu_si128(vsp.add(x0 + 4).cast()),
                );
                let sq = _mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_loadu_si256(vqp.add(x0).cast()), _mm256_loadu_si256(vqp.add(x0 + 1).cast())),
                        _mm256_add_epi32(_mm256_loadu_si256(vqp.add(x0 + 2).cast()), _mm256_loadu_si256(vqp.add(x0 + 3).cast())),
                    ),
                    _mm256_loadu_si256(vqp.add(x0 + 4).cast()),
                );
                (_mm256_cvtepi16_epi32(s16), sq)
            };
            let vp = _mm256_max_epi32(_mm256_sub_epi32(_mm256_mullo_epi32(sq, vn), _mm256_mullo_epi32(sm, sm)), zero);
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
            let x0 = j + off;
            let (sm, sq) = if rad == 1 {
                (
                    *vsp.add(x0) as i32 + *vsp.add(x0 + 1) as i32 + *vsp.add(x0 + 2) as i32,
                    *vqp.add(x0) + *vqp.add(x0 + 1) + *vqp.add(x0 + 2),
                )
            } else {
                (
                    *vsp.add(x0) as i32 + *vsp.add(x0 + 1) as i32 + *vsp.add(x0 + 2) as i32 + *vsp.add(x0 + 3) as i32 + *vsp.add(x0 + 4) as i32,
                    *vqp.add(x0) + *vqp.add(x0 + 1) + *vqp.add(x0 + 2) + *vqp.add(x0 + 3) + *vqp.add(x0 + 4),
                )
            };
            let p = (sq * n - sm * sm).max(0) as i64;
            let z = ((p * s64 + (1 << 19)) >> 20).min(255) as usize;
            let av = SGR_X_BY_X_I32[z];
            let bv = ((256 - av) * sm * one_over_n + (1 << 11)) >> 12;
            *arow.add(j) = av;
            *brow.add(j) = bv;
            j += 1;
        }
    }
}

/// Native 8-bit AVX2 self-guided combine reading `win_u8` directly and writing `out_u8` directly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn self_guided_combine_u8_avx2(
    win: &[u8],
    a1: &[i32],
    b1: &[i32],
    a2: &[i32],
    b2: &[i32],
    r: Rect,
    r0: usize,
    r1: usize,
    xq0: i32,
    xq1: i32,
    out: &mut [u8],
    ostride: usize,
    out_row0: usize,
) {
    use std::arch::x86_64::*;
    let aw = r.w + 2;
    let ww = r.w + 6;
    let wp = win.as_ptr();
    let a1p = a1.as_ptr();
    let b1p = b1.as_ptr();
    let a2p = a2.as_ptr();
    let b2p = b2.as_ptr();
    let dp = out.as_mut_ptr();

    let vxq0 = _mm256_set1_epi32(xq0);
    let vxq1 = _mm256_set1_epi32(xq1);
    let v128 = _mm256_set1_epi32(128);
    let v256 = _mm256_set1_epi32(256);
    let v1024 = _mm256_set1_epi32(1024);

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
    #[inline(always)]
    unsafe fn store8_u8(dst: *mut u8, v: __m256i) {
        let p16 = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        _mm_storel_epi64(dst.cast(), _mm_packus_epi16(p16, p16));
    }

    for j in 0..r.h {
        let yabs = r.y0 + j;
        let even = yabs.is_multiple_of(2);
        let wr = wp.add((j + 3) * ww + 3);
        let dr = dp.add((yabs - out_row0) * ostride + r.x0);
        let up_base = j * aw + 1;
        let ui_base = (j + 1) * aw + 1;
        let dn_base = (j + 2) * aw + 1;
        let mut c = 0usize;
        if r0 != 0 && r1 != 0 {
            if even {
                while c + 8 <= r.w {
                    let vp = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wr.add(c).cast()));
                    let vur = _mm256_slli_epi32(vp, 4);
                    let (up, ui, dn) = (up_base + c, ui_base + c, dn_base + c);
                    let a2_diag = _mm256_add_epi32(_mm256_add_epi32(load8(a2p.add(up - 1)), load8(a2p.add(up + 1))), _mm256_add_epi32(load8(a2p.add(dn - 1)), load8(a2p.add(dn + 1))));
                    let a2_ud = _mm256_add_epi32(load8(a2p.add(up)), load8(a2p.add(dn)));
                    let ac2 = _mm256_add_epi32(mul5(a2_diag), mul6(a2_ud));
                    let b2_diag = _mm256_add_epi32(_mm256_add_epi32(load8(b2p.add(up - 1)), load8(b2p.add(up + 1))), _mm256_add_epi32(load8(b2p.add(dn - 1)), load8(b2p.add(dn + 1))));
                    let b2_ud = _mm256_add_epi32(load8(b2p.add(up)), load8(b2p.add(dn)));
                    let bc2 = _mm256_add_epi32(mul5(b2_diag), mul6(b2_ud));
                    let f0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac2, vp), bc2), v256), 9);

                    let a1_diag = _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(up - 1)), load8(a1p.add(up + 1))), _mm256_add_epi32(load8(a1p.add(dn - 1)), load8(a1p.add(dn + 1))));
                    let a1_cross = _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(up)), load8(a1p.add(dn))), _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(ui - 1)), load8(a1p.add(ui + 1))), load8(a1p.add(ui))));
                    let ac1 = _mm256_add_epi32(mul3(a1_diag), _mm256_slli_epi32(a1_cross, 2));
                    let b1_diag = _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(up - 1)), load8(b1p.add(up + 1))), _mm256_add_epi32(load8(b1p.add(dn - 1)), load8(b1p.add(dn + 1))));
                    let b1_cross = _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(up)), load8(b1p.add(dn))), _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(ui - 1)), load8(b1p.add(ui + 1))), load8(b1p.add(ui))));
                    let bc1 = _mm256_add_epi32(mul3(b1_diag), _mm256_slli_epi32(b1_cross, 2));
                    let f1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac1, vp), bc1), v256), 9);

                    let v = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq0, _mm256_sub_epi32(f0, vur))), _mm256_mullo_epi32(vxq1, _mm256_sub_epi32(f1, vur)));
                    store8_u8(dr.add(c), _mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11));
                    c += 8;
                }
            } else {
                while c + 8 <= r.w {
                    let vp = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wr.add(c).cast()));
                    let vur = _mm256_slli_epi32(vp, 4);
                    let (up, ui, dn) = (up_base + c, ui_base + c, dn_base + c);
                    let ac2 = _mm256_add_epi32(mul5(_mm256_add_epi32(load8(a2p.add(ui - 1)), load8(a2p.add(ui + 1)))), mul6(load8(a2p.add(ui))));
                    let bc2 = _mm256_add_epi32(mul5(_mm256_add_epi32(load8(b2p.add(ui - 1)), load8(b2p.add(ui + 1)))), mul6(load8(b2p.add(ui))));
                    let f0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac2, vp), bc2), v128), 8);

                    let a1_diag = _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(up - 1)), load8(a1p.add(up + 1))), _mm256_add_epi32(load8(a1p.add(dn - 1)), load8(a1p.add(dn + 1))));
                    let a1_cross = _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(up)), load8(a1p.add(dn))), _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(ui - 1)), load8(a1p.add(ui + 1))), load8(a1p.add(ui))));
                    let ac1 = _mm256_add_epi32(mul3(a1_diag), _mm256_slli_epi32(a1_cross, 2));
                    let b1_diag = _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(up - 1)), load8(b1p.add(up + 1))), _mm256_add_epi32(load8(b1p.add(dn - 1)), load8(b1p.add(dn + 1))));
                    let b1_cross = _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(up)), load8(b1p.add(dn))), _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(ui - 1)), load8(b1p.add(ui + 1))), load8(b1p.add(ui))));
                    let bc1 = _mm256_add_epi32(mul3(b1_diag), _mm256_slli_epi32(b1_cross, 2));
                    let f1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac1, vp), bc1), v256), 9);

                    let v = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq0, _mm256_sub_epi32(f0, vur))), _mm256_mullo_epi32(vxq1, _mm256_sub_epi32(f1, vur)));
                    store8_u8(dr.add(c), _mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11));
                    c += 8;
                }
            }
        } else if r0 != 0 {
            if even {
                while c + 8 <= r.w {
                    let vp = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wr.add(c).cast()));
                    let vur = _mm256_slli_epi32(vp, 4);
                    let (up, dn) = (up_base + c, dn_base + c);
                    let a2_diag = _mm256_add_epi32(_mm256_add_epi32(load8(a2p.add(up - 1)), load8(a2p.add(up + 1))), _mm256_add_epi32(load8(a2p.add(dn - 1)), load8(a2p.add(dn + 1))));
                    let a2_ud = _mm256_add_epi32(load8(a2p.add(up)), load8(a2p.add(dn)));
                    let ac2 = _mm256_add_epi32(mul5(a2_diag), mul6(a2_ud));
                    let b2_diag = _mm256_add_epi32(_mm256_add_epi32(load8(b2p.add(up - 1)), load8(b2p.add(up + 1))), _mm256_add_epi32(load8(b2p.add(dn - 1)), load8(b2p.add(dn + 1))));
                    let b2_ud = _mm256_add_epi32(load8(b2p.add(up)), load8(b2p.add(dn)));
                    let bc2 = _mm256_add_epi32(mul5(b2_diag), mul6(b2_ud));
                    let f0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac2, vp), bc2), v256), 9);
                    let v = _mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq0, _mm256_sub_epi32(f0, vur)));
                    store8_u8(dr.add(c), _mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11));
                    c += 8;
                }
            } else {
                while c + 8 <= r.w {
                    let vp = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wr.add(c).cast()));
                    let vur = _mm256_slli_epi32(vp, 4);
                    let ui = ui_base + c;
                    let ac2 = _mm256_add_epi32(mul5(_mm256_add_epi32(load8(a2p.add(ui - 1)), load8(a2p.add(ui + 1)))), mul6(load8(a2p.add(ui))));
                    let bc2 = _mm256_add_epi32(mul5(_mm256_add_epi32(load8(b2p.add(ui - 1)), load8(b2p.add(ui + 1)))), mul6(load8(b2p.add(ui))));
                    let f0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac2, vp), bc2), v128), 8);
                    let v = _mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq0, _mm256_sub_epi32(f0, vur)));
                    store8_u8(dr.add(c), _mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11));
                    c += 8;
                }
            }
        } else if r1 != 0 {
            while c + 8 <= r.w {
                let vp = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wr.add(c).cast()));
                let vur = _mm256_slli_epi32(vp, 4);
                let (up, ui, dn) = (up_base + c, ui_base + c, dn_base + c);
                let a1_diag = _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(up - 1)), load8(a1p.add(up + 1))), _mm256_add_epi32(load8(a1p.add(dn - 1)), load8(a1p.add(dn + 1))));
                let a1_cross = _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(up)), load8(a1p.add(dn))), _mm256_add_epi32(_mm256_add_epi32(load8(a1p.add(ui - 1)), load8(a1p.add(ui + 1))), load8(a1p.add(ui))));
                let ac1 = _mm256_add_epi32(mul3(a1_diag), _mm256_slli_epi32(a1_cross, 2));
                let b1_diag = _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(up - 1)), load8(b1p.add(up + 1))), _mm256_add_epi32(load8(b1p.add(dn - 1)), load8(b1p.add(dn + 1))));
                let b1_cross = _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(up)), load8(b1p.add(dn))), _mm256_add_epi32(_mm256_add_epi32(load8(b1p.add(ui - 1)), load8(b1p.add(ui + 1))), load8(b1p.add(ui))));
                let bc1 = _mm256_add_epi32(mul3(b1_diag), _mm256_slli_epi32(b1_cross, 2));
                let f1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ac1, vp), bc1), v256), 9);
                let v = _mm256_add_epi32(_mm256_slli_epi32(vp, 11), _mm256_mullo_epi32(vxq1, _mm256_sub_epi32(f1, vur)));
                store8_u8(dr.add(c), _mm256_srai_epi32(_mm256_add_epi32(v, v1024), 11));
                c += 8;
            }
        }
        while c < r.w {
            let p = *wr.add(c) as i32;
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
            *dr.add(c) = ((v + (1 << 10)) >> 11).clamp(0, 255) as u8;
            c += 1;
        }
    }
}

fn self_guided_u8(sc: &mut LrScratch, r: Rect, u: &Unit, out: &mut [u8], ostride: usize, out_row0: usize) {
    let set = SGR_PARAMS[u.set];
    let (r0, s0, r1, s1) = (set[0] as usize, set[1], set[2] as usize, set[3]);
    let (xq0, xq1) = if r0 == 0 {
        (0i32, (1 << 7) - u.xqd[1])
    } else if r1 == 0 {
        (u.xqd[0], 0)
    } else {
        (u.xqd[0], (1 << 7) - u.xqd[0] - u.xqd[1])
    };
    #[cfg(target_arch = "x86_64")]
    if r.w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; `sc.win_u8` has `(r.w + 6) * (r.h + 6)` bytes.
        unsafe {
            if r1 != 0 {
                fill_box_ab_u8_avx2(&sc.win_u8, r, 1, s1, &mut sc.a1_32, &mut sc.b1_32);
            }
            if r0 != 0 {
                fill_box_ab_u8_avx2(&sc.win_u8, r, 2, s0, &mut sc.a2_32, &mut sc.b2_32);
            }
            self_guided_combine_u8_avx2(&sc.win_u8, &sc.a1_32, &sc.b1_32, &sc.a2_32, &sc.b2_32, r, r0, r1, xq0, xq1, out, ostride, out_row0);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if r.w >= 8 {
        let LrScratch { win_u8, sum32, ssq32, a1_32, b1_32, a2_32, b2_32, .. } = sc;
        let dst = &mut out[(r.y0 - out_row0) * ostride + r.x0..];
        self_guided_neon(win_u8, [sum32, ssq32], [a1_32, b1_32, a2_32, b2_32], r, set, (xq0, xq1), 8, dst, ostride);
        return;
    }
    // Scalar fallback.
    let ww = r.w + 6;
    sc.win.resize(sc.win_u8.len(), 0);
    for (d, &s) in sc.win.iter_mut().zip(&sc.win_u8) {
        *d = s as i32;
    }
    let aw = r.w + 2;
    let w1 = build_integral(&sc.win, ww, r.h + 6, &mut sc.sum, &mut sc.ssq);
    if r1 != 0 {
        fill_box_ab(&sc.sum, &sc.ssq, w1, r, 1, s1, 8, &mut sc.a1, &mut sc.b1);
    }
    if r0 != 0 {
        fill_box_ab(&sc.sum, &sc.ssq, w1, r, 2, s0, 8, &mut sc.a2, &mut sc.b2);
    }
    let (xq0, xq1) = (xq0 as i64, xq1 as i64);
    for j in 0..r.h {
        let yabs = r.y0 + j;
        let even = yabs.is_multiple_of(2);
        let wrow = &sc.win_u8[(j + 3) * ww + 3..];
        let drow = &mut out[(yabs - out_row0) * ostride + r.x0..];
        let (up_base, ui_base, dn_base) = (j * aw + 1, (j + 1) * aw + 1, (j + 2) * aw + 1);
        for c in 0..r.w {
            let p = wrow[c] as i64;
            let ur = p << 4;
            let (up, ui, dn) = (up_base + c, ui_base + c, dn_base + c);
            let mut v = p << 11;
            if r0 != 0 {
                let f0 = if even {
                    let ac2 = 5 * (sc.a2[up - 1] + sc.a2[up + 1] + sc.a2[dn - 1] + sc.a2[dn + 1]) + 6 * (sc.a2[up] + sc.a2[dn]);
                    let bc2 = 5 * (sc.b2[up - 1] + sc.b2[up + 1] + sc.b2[dn - 1] + sc.b2[dn + 1]) + 6 * (sc.b2[up] + sc.b2[dn]);
                    (ac2 * p + bc2 + (1 << 8)) >> 9
                } else {
                    let ac2 = 5 * (sc.a2[ui - 1] + sc.a2[ui + 1]) + 6 * sc.a2[ui];
                    let bc2 = 5 * (sc.b2[ui - 1] + sc.b2[ui + 1]) + 6 * sc.b2[ui];
                    (ac2 * p + bc2 + (1 << 7)) >> 8
                };
                v += xq0 * (f0 - ur);
            }
            if r1 != 0 {
                let ac1 = 3 * (sc.a1[up - 1] + sc.a1[up + 1] + sc.a1[dn - 1] + sc.a1[dn + 1])
                    + 4 * (sc.a1[up] + sc.a1[dn] + sc.a1[ui - 1] + sc.a1[ui + 1] + sc.a1[ui]);
                let bc1 = 3 * (sc.b1[up - 1] + sc.b1[up + 1] + sc.b1[dn - 1] + sc.b1[dn + 1])
                    + 4 * (sc.b1[up] + sc.b1[dn] + sc.b1[ui - 1] + sc.b1[ui + 1] + sc.b1[ui]);
                let f1 = (ac1 * p + bc1 + (1 << 8)) >> 9;
                v += xq1 * (f1 - ur);
            }
            drow[c] = ((v + (1 << 10)) >> 11).clamp(0, 255) as u8;
        }
    }
}

/// Restores stripe `m` of native 8-bit `plane` in place (with zero full-frame `PRE` clone!):
/// `band` starts at frame row `y0` and holds CDEF output for `y0..=y1`; `pre_above` holds the 2
/// deblocked rows above `ss` (`ss-2, ss-1`), and `pre_below` holds the 2 deblocked rows below `se`
/// (`se+1, se+2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn lr_stripe_u8_inplace(
    f: &FrameDec,
    plane: usize,
    m: usize,
    band: &mut [u8],
    stride: usize,
    pre_above: [&[u8]; 2],
    pre_below: [&[u8]; 2],
) {
    if f.h.lr_type[plane] == RESTORE_NONE {
        return;
    }
    let (sx, sy) = if plane == 0 { (0, 0) } else { (f.ss[0], f.ss[1]) };
    let pw = (f.h.upscaled_width as usize + sx) >> sx;
    let ph = (f.h.height as usize + sy) >> sy;
    let unit = f.h.lr_size[plane] as usize;
    let lr = &f.lr[plane];
    let ss = (64 * m as isize - 8) >> sy;
    if ss >= ph as isize {
        return;
    }
    let se = ss + (64 >> sy) as isize - 1;
    let y0 = ss.max(0) as usize;
    let y1 = (se.min(ph as isize - 1)) as usize;
    let ur = (lr.rows - 1).min((y0 + (8 >> sy)) / unit);
    if (0..lr.cols).all(|uc| lr.u[ur * lr.cols + uc].typ == RESTORE_NONE) {
        return;
    }
    let sh = y1 + 1 - y0;
    std::thread_local! {
        static SCRATCH8: std::cell::RefCell<LrScratch> = std::cell::RefCell::new(LrScratch::default());
    }
    SCRATCH8.with(|cell| {
        let mut sc = cell.borrow_mut();
        let need = sh * stride;
        if sc.stripe_out_u8.len() < need {
            sc.stripe_out_u8.resize(need, 0);
        }
        let mut stripe_out = std::mem::take(&mut sc.stripe_out_u8);
        {
            let src = Source8 {
                cdef: band,
                cdef_stride: stride,
                cdef_row0: y0,
                pre_above,
                pre_below,
                pw: pw as isize,
                ph: ph as isize,
                ss,
                se,
            };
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
                fill_window_u8(&src, r, &mut sc.win_u8);
                match u.typ {
                    RESTORE_WIENER => {
                        let LrScratch { win_u8, mid_i16, .. } = &mut *sc;
                        wiener_u8(win_u8, mid_i16, r, &u.wiener, &mut stripe_out[..need], stride, y0);
                    }
                    _ => {
                        self_guided_u8(&mut sc, r, &u, &mut stripe_out[..need], stride, y0);
                    }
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
                band[off..off + (x1 - x0)].copy_from_slice(&stripe_out[off..off + (x1 - x0)]);
            }
        }
        sc.stripe_out_u8 = stripe_out;
    });
}

/// The Wiener filter as the decoder calls it, against the sums written out.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wiener_matches_the_written_out_sums() {
        let mut state = 0xBEEF_1234u32;
        let mut next = |n: u32| -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % n
        };
        let ranges = [(-5i32, 10i32), (-23, 8), (-17, 46)];
        for round in 0..240 {
            let bd = [8u32, 10, 12][round % 3];
            let (w, h) = (1 + next(40) as usize, 1 + next(20) as usize);
            let max = (1i32 << bd) - 1;
            // Random samples, then only the extremes, with taps at the ends of their ranges.
            let hard = round / 3 % 2 == 1;
            let mut tap = |(lo, hi): (i32, i32)| if hard { [lo, hi][next(2) as usize] } else { lo + next((hi - lo + 1) as u32) as i32 };
            let coef: [[i32; 3]; 2] = std::array::from_fn(|_| ranges.map(&mut tap));
            let win: Vec<u16> = (0..(w + 6) * (h + 6)).map(|_| if hard { next(2) as i32 * max } else { next(1 << bd) as i32 } as u16).collect();
            let taps = |c: &[i32; 3]| [c[0], c[1], c[2], 128 - 2 * (c[0] + c[1] + c[2]), c[2], c[1], c[0]];
            let (vf, hf) = (taps(&coef[0]), taps(&coef[1]));
            let (round_h, round_v) = if bd == 12 { (5, 9) } else { (3, 11) };
            let (offset, limit) = (1i32 << (bd + 6 - round_h), (1i32 << (bd + 8 - round_h)) - 1);
            let mid: Vec<i32> = (0..w * (h + 6))
                .map(|i| {
                    let acc: i32 = (0..7).map(|t| hf[t] * win[i / w * (w + 6) + i % w + t] as i32).sum();
                    ((acc + (1 << (round_h - 1))) >> round_h).clamp(-offset, limit - offset)
                })
                .collect();
            let (r, stride) = (Rect { x0: 5, y0: 7, w, h }, 48usize);
            let mut want = vec![0u16; stride * 32];
            for i in 0..w * h {
                let acc: i32 = (0..7).map(|t| vf[t] * mid[i + t * w]).sum();
                want[(4 + i / w) * stride + 5 + i % w] = ((acc + (1 << (round_v - 1))) >> round_v).clamp(0, max) as u16;
            }
            let mut got = vec![0u16; stride * 32];
            wiener(&win, &mut Vec::new(), r, &coef, bd, &mut Band { data: &mut got, stride, row0: 3 });
            assert_eq!(got, want, "bd={bd} w={w} h={h} coef={coef:?}");
            if bd == 8 {
                let narrow = |v: &[u16]| -> Vec<u8> { v.iter().map(|&x| x as u8).collect() };
                let mut got = vec![0u8; stride * 32];
                wiener_u8(&narrow(&win), &mut Vec::new(), r, &coef, &mut got, stride, 3);
                assert_eq!(got, narrow(&want), "u8 w={w} h={h} coef={coef:?}");
            }
        }
    }
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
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
                let win_u16: Vec<u16> = (0..ww * (h + 6)).map(|_| next(mask) as u16).collect();
                let coef = [[3, -7, 15], [-5, 8, 31]];
                let taps = |c: &[i32; 3]| [c[0], c[1], c[2], 128 - 2 * (c[0] + c[1] + c[2]), c[2], c[1], c[0]];
                let (vf, hf) = (taps(&coef[0]), taps(&coef[1]));
                let stride = 40usize;
                let mut a = vec![0u16; stride * 32];
                let mut b = vec![0u16; stride * 32];
                let mut mid = vec![0i16; (h + 6) * w];
                let mut band_a = Band { data: &mut a, stride, row0: 0 };
                unsafe { wiener_avx2(&win_u16, &mut mid, r, &vf, &hf, round_h, round_v, offset, limit, maxv, &mut band_a) };

                // Scalar reference
                let mut mid_ref = vec![0i32; (h + 6) * w];
                for j in 0..h + 6 {
                    for c in 0..w {
                        let acc: i32 = (0..7).map(|t| hf[t] * win_u16[j * ww + c + t] as i32).sum();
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
                if bd == 8 {
                    let win_u8: Vec<u8> = win_u16.iter().map(|&v| v as u8).collect();
                    let mut a8 = vec![0u8; stride * 32];
                    let mut mid8 = vec![0i16; (h + 6) * w];
                    unsafe { wiener_u8_avx2(&win_u8, &mut mid8, r, &vf, &hf, &mut a8, stride, 0) };
                    let want8: Vec<u8> = b.iter().map(|&v| v as u8).collect();
                    assert_eq!(a8, want8, "wiener u8 w={w} h={h}");
                }
            }
        }
    }

    #[test]
    fn self_guided_matches_scalar() {
        let mut state = 0xCAFE_BABEu32;
        let mut next = |mask: u32| -> i32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) & mask) as i32
        };
        // Random samples, then only the smallest and largest, with weights at the ends of their ranges.
        let xqds = [[-32, 47], [SGRPROJ_XQD_MIN[0], SGRPROJ_XQD_MAX[1]], [SGRPROJ_XQD_MAX[0], SGRPROJ_XQD_MIN[1]], SGRPROJ_XQD_MIN, SGRPROJ_XQD_MAX];
        for (round, &bd) in [8u32, 10, 12].iter().cycle().take(15).enumerate() {
            let mask = (1u32 << bd) - 1;
            for set in 0..16 {
                for &(w, h, y0) in &[(13usize, 9usize, 0usize), (16, 12, 1), (25, 17, 2), (8, 1, 1), (9, 2, 0), (5, 6, 1)] {
                    let r = Rect { x0: 4, y0, w, h };
                    let ww = w + 6;
                    let win: Vec<i32> = (0..ww * (h + 6)).map(|_| if round % 2 == 0 { next(mask) } else { next(1) * mask as i32 }).collect();
                    let u = Unit { typ: RESTORE_SGRPROJ, wiener: [[0; 3]; 2], set, xqd: xqds[round / 3] };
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
                    if bd == 8 {
                        let win_u8: Vec<u8> = sc_avx.win.iter().map(|&v| v as u8).collect();
                        let mut sc8 = LrScratch { win_u8, ..LrScratch::default() };
                        let mut a8 = vec![0u8; stride * (y0 + h + 4)];
                        self_guided_u8(&mut sc8, r, &u, &mut a8, stride, 0);
                        let want8: Vec<u8> = b.iter().map(|&v| v as u8).collect();
                        assert_eq!(a8, want8, "sgr u8 set={set} w={w} h={h} y0={y0}");
                    }
                }
            }
        }
    }
}
