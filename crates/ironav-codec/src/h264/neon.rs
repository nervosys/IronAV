//! NEON kernels for H.264 decoding. NEON is part of every AArch64 processor, so there is
//! nothing to detect at run time.
use super::tables::TC0;
use std::arch::aarch64::*;

/// Samples of 8 or more bits, loaded into and stored from 16-bit lanes.
pub(super) trait Sample: Copy {
    /// Whether a sample times 64 may not fit 16 bits.
    const WIDE: bool;
    /// `N` (2, 4 or 8) samples; the other lanes are 0.
    ///
    /// # Safety
    /// `N` samples must be readable at `p`.
    unsafe fn load<const N: usize>(p: *const Self) -> uint16x8_t;
    /// Stores the first `N` (2, 4 or 8) lanes, which must be in the sample's range.
    ///
    /// # Safety
    /// `N` samples must be writable at `p`.
    unsafe fn store<const N: usize>(p: *mut Self, v: uint16x8_t);
}

impl Sample for u8 {
    const WIDE: bool = false;
    #[inline(always)]
    unsafe fn load<const N: usize>(p: *const u8) -> uint16x8_t {
        vmovl_u8(match N {
            8 => vld1_u8(p),
            4 => vcreate_u8(p.cast::<u32>().read_unaligned() as u64),
            _ => vcreate_u8(p.cast::<u16>().read_unaligned() as u64),
        })
    }
    #[inline(always)]
    unsafe fn store<const N: usize>(p: *mut u8, v: uint16x8_t) {
        let v = vmovn_u16(v);
        match N {
            8 => vst1_u8(p, v),
            4 => p.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v))),
            _ => p.cast::<u16>().write_unaligned(vget_lane_u16::<0>(vreinterpret_u16_u8(v))),
        }
    }
}

impl Sample for u16 {
    const WIDE: bool = true;
    #[inline(always)]
    unsafe fn load<const N: usize>(p: *const u16) -> uint16x8_t {
        match N {
            8 => vld1q_u16(p),
            4 => vcombine_u16(vld1_u16(p), vdup_n_u16(0)),
            _ => vcombine_u16(vcreate_u16(p.cast::<u32>().read_unaligned() as u64), vdup_n_u16(0)),
        }
    }
    #[inline(always)]
    unsafe fn store<const N: usize>(p: *mut u16, v: uint16x8_t) {
        match N {
            8 => vst1q_u16(p, v),
            4 => vst1_u16(p, vget_low_u16(v)),
            _ => p.cast::<u32>().write_unaligned(vgetq_lane_u32::<0>(vreinterpretq_u32_u16(v))),
        }
    }
}

/// One of the sample planes the quarter-sample positions are made from (8.4.2.2.1).
#[derive(Clone, Copy)]
enum Plane {
    /// Full samples, some rows down and columns right of the block.
    Full(usize, usize),
    /// Horizontal half samples, some rows down.
    Horiz(usize),
    /// Vertical half samples, some columns right.
    Vert(usize),
    /// Half samples in both directions.
    Centre,
}

/// The 6-tap filter without its rounding, for samples of at most 10 bits: `a + f + 20 * (c + d)`
/// (at most 42 * 1023) and `5 * (b + e)`.
#[inline(always)]
unsafe fn taps(s: [uint16x8_t; 6]) -> (uint16x8_t, uint16x8_t) {
    let [a, b, c, d, e, f] = s;
    (vmlaq_n_u16(vaddq_u16(a, f), vaddq_u16(c, d), 20), vmulq_n_u16(vaddq_u16(b, e), 5))
}

/// Half samples: the filter, rounded and limited to `0..=max`.
#[inline(always)]
unsafe fn half(s: [uint16x8_t; 6], max: uint16x8_t) -> uint16x8_t {
    // A negative sum becomes 0 at once; the limit would do the same after rounding.
    let (plus, minus) = taps(s);
    vminq_u16(vrshrq_n_u16::<5>(vqsubq_u16(plus, minus)), max)
}

/// Half samples in both directions from six rows of `taps`, each less `BIAS` so that it fits.
#[inline(always)]
unsafe fn centre(m: &[int16x8_t], max: uint16x8_t) -> uint16x8_t {
    // The taps add up to 32.
    let bias = vdupq_n_s32(32 * BIAS);
    let lo = |v: int16x8_t| vget_low_s16(v);
    let l = vmlal_n_s16(vaddq_s32(vaddl_s16(lo(m[0]), lo(m[5])), bias), lo(m[2]), 20);
    let l = vmlal_n_s16(vmlal_n_s16(vmlal_n_s16(l, lo(m[3]), 20), lo(m[1]), -5), lo(m[4]), -5);
    let h = vmlal_high_n_s16(vaddq_s32(vaddl_high_s16(m[0], m[5]), bias), m[2], 20);
    let h = vmlal_high_n_s16(vmlal_high_n_s16(vmlal_high_n_s16(h, m[3], 20), m[1], -5), m[4], -5);
    vminq_u16(vcombine_u16(vqrshrun_n_s32::<10>(l), vqrshrun_n_s32::<10>(h)), max)
}
const BIAS: i32 = 16384;

/// Luma interpolation at the quarter-sample position (`fx`, `fy`), not (0, 0), of a block of `w`
/// (4, 8 or 16) by `h` (at most 16) samples of at most 10 bits. `src` holds the block with 2 more
/// samples to the left and above and 3 to the right and below, rows `st` apart, from `base`.
/// With `AVG`, the result is averaged with what `out` holds.
#[allow(clippy::too_many_arguments)]
pub(super) fn luma<T: Sample, const AVG: bool>(src: &[T], st: usize, base: usize, fx: usize, fy: usize, w: usize, h: usize, out: &mut [T], os: usize, maxv: i32) {
    use Plane::*;
    assert!(matches!(w, 4 | 8 | 16) && (1..=16).contains(&h) && maxv <= 1023);
    assert!(src.len() >= base + (h + 4) * st + w + 5 && out.len() >= (h - 1) * os + w);
    let planes = match (fx, fy) {
        (1, 0) => (Full(0, 0), Some(Horiz(0))),
        (2, 0) => (Horiz(0), None),
        (3, 0) => (Full(0, 1), Some(Horiz(0))),
        (0, 1) => (Full(0, 0), Some(Vert(0))),
        (0, 2) => (Vert(0), None),
        (0, 3) => (Full(1, 0), Some(Vert(0))),
        (1, 1) => (Horiz(0), Some(Vert(0))),
        (3, 1) => (Horiz(0), Some(Vert(1))),
        (1, 3) => (Horiz(1), Some(Vert(0))),
        (3, 3) => (Horiz(1), Some(Vert(1))),
        (2, 1) => (Horiz(0), Some(Centre)),
        (2, 3) => (Horiz(1), Some(Centre)),
        (1, 2) => (Vert(0), Some(Centre)),
        (3, 2) => (Vert(1), Some(Centre)),
        _ => (Centre, None),
    };
    // SAFETY: NEON is always there; the window and the block are inside the slices (asserted above).
    unsafe {
        let (s, o) = (src.as_ptr().add(base), out.as_mut_ptr());
        if w == 4 {
            luma_columns::<T, 4, AVG>(s, st, planes, h, o, os, maxv);
        } else {
            for c in (0..w).step_by(8) {
                luma_columns::<T, 8, AVG>(s.add(c), st, planes, h, o.add(c), os, maxv);
            }
        }
    }
}

/// `N` columns of `luma`.
///
/// # Safety
/// `s` must have `h + 5` rows of `N + 5` samples, `o` `h` rows of `N`.
#[inline(always)]
unsafe fn luma_columns<T: Sample, const N: usize, const AVG: bool>(s: *const T, st: usize, (a, b): (Plane, Option<Plane>), h: usize, o: *mut T, os: usize, maxv: i32) {
    let max = vdupq_n_u16(maxv as u16);
    let at = |r: usize, c: usize| T::load::<N>(s.add(r * st + c));
    let across = |r: usize| [at(r, 0), at(r, 1), at(r, 2), at(r, 3), at(r, 4), at(r, 5)];
    let mut mid = [vdupq_n_s16(0); 21];
    if matches!(a, Plane::Centre) || matches!(b, Some(Plane::Centre)) {
        for (r, m) in mid[..h + 5].iter_mut().enumerate() {
            let (plus, minus) = taps(across(r));
            *m = vreinterpretq_s16_u16(vsubq_u16(vsubq_u16(plus, minus), vdupq_n_u16(BIAS as u16)));
        }
    }
    let plane = |p: Plane, r: usize| match p {
        Plane::Full(dr, dc) => at(r + 2 + dr, 2 + dc),
        Plane::Horiz(dr) => half(across(r + 2 + dr), max),
        Plane::Vert(dc) => half([at(r, 2 + dc), at(r + 1, 2 + dc), at(r + 2, 2 + dc), at(r + 3, 2 + dc), at(r + 4, 2 + dc), at(r + 5, 2 + dc)], max),
        Plane::Centre => centre(&mid[r..r + 6], max),
    };
    for r in 0..h {
        let mut v = plane(a, r);
        if let Some(b) = b {
            v = vrhaddq_u16(v, plane(b, r));
        }
        let d = o.add(r * os);
        if AVG {
            v = vrhaddq_u16(v, T::load::<N>(d));
        }
        T::store::<N>(d, v);
    }
}

/// Chroma interpolation at the eighth-sample position (`fx`, `fy`) of a block of `w` (2, 4, 8 or
/// 16) by `h` samples; `src` holds one more column and row, rows `st` apart, from `base`.
/// With `AVG`, the result is averaged with what `out` holds.
#[allow(clippy::too_many_arguments)]
pub(super) fn chroma<T: Sample, const AVG: bool>(src: &[T], st: usize, base: usize, (fx, fy): (i32, i32), w: usize, h: usize, out: &mut [T], os: usize) {
    assert!(matches!(w, 2 | 4 | 8 | 16) && h > 0 && (0..8).contains(&fx) && (0..8).contains(&fy));
    assert!(src.len() > base + h * st + w && out.len() >= (h - 1) * os + w);
    // SAFETY: NEON is always there; the window and the block are inside the slices (asserted above).
    unsafe {
        let (s, o) = (src.as_ptr().add(base), out.as_mut_ptr());
        match w {
            2 => chroma_columns::<T, 2, AVG>(s, st, (fx, fy), h, o, os),
            4 => chroma_columns::<T, 4, AVG>(s, st, (fx, fy), h, o, os),
            _ => {
                for c in (0..w).step_by(8) {
                    chroma_columns::<T, 8, AVG>(s.add(c), st, (fx, fy), h, o.add(c), os);
                }
            }
        }
    }
}

/// `N` columns of `chroma`.
///
/// # Safety
/// `s` must have `h + 1` rows of `N + 1` samples, `o` `h` rows of `N`.
#[inline(always)]
unsafe fn chroma_columns<T: Sample, const N: usize, const AVG: bool>(s: *const T, st: usize, (fx, fy): (i32, i32), h: usize, o: *mut T, os: usize) {
    let (fx, fy) = (fx as u16, fy as u16);
    let k = [(8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy];
    let row = |r: usize| (T::load::<N>(s.add(r * st)), T::load::<N>(s.add(r * st + 1)));
    let mut top = row(0);
    for r in 0..h {
        let bottom = row(r + 1);
        let (a, b, c, d) = (top.0, top.1, bottom.0, bottom.1);
        let mut v = if T::WIDE {
            let l = vmlal_n_u16(vmull_n_u16(vget_low_u16(a), k[0]), vget_low_u16(b), k[1]);
            let l = vmlal_n_u16(vmlal_n_u16(l, vget_low_u16(c), k[2]), vget_low_u16(d), k[3]);
            let h = vmlal_high_n_u16(vmull_high_n_u16(a, k[0]), b, k[1]);
            let h = vmlal_high_n_u16(vmlal_high_n_u16(h, c, k[2]), d, k[3]);
            vcombine_u16(vrshrn_n_u32::<6>(l), vrshrn_n_u32::<6>(h))
        } else {
            let v = vmlaq_n_u16(vmulq_n_u16(a, k[0]), b, k[1]);
            vrshrq_n_u16::<6>(vmlaq_n_u16(vmlaq_n_u16(v, c, k[2]), d, k[3]))
        };
        let p = o.add(r * os);
        if AVG {
            v = vrhaddq_u16(v, T::load::<N>(p));
        }
        T::store::<N>(p, v);
        top = bottom;
    }
}

/// Averages one row onto `dst`.
#[inline(always)]
pub(super) fn average_row(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let (d, s) = (dst.as_mut_ptr(), src.as_ptr());
    let mut c = 0;
    // SAFETY: NEON is always there, and `c` stays a whole step inside both slices.
    unsafe {
        while c + 16 <= n {
            vst1q_u8(d.add(c), vrhaddq_u8(vld1q_u8(d.add(c)), vld1q_u8(s.add(c))));
            c += 16;
        }
        while c + 8 <= n {
            vst1_u8(d.add(c), vrhadd_u8(vld1_u8(d.add(c)), vld1_u8(s.add(c))));
            c += 8;
        }
    }
    for (d, &s) in dst[c..n].iter_mut().zip(&src[c..n]) {
        *d = (*d as u16 + s as u16).div_ceil(2) as u8;
    }
}

/// The thresholds and strengths that eight lines across an edge are filtered with, by lane.
struct Lanes {
    bs: int16x8_t,
    tc0: int16x8_t,
    alpha: int16x8_t,
    beta: int16x8_t,
    max: int16x8_t,
}

#[inline(always)]
unsafe fn any(m: uint16x8_t) -> bool {
    vmaxvq_u16(m) != 0
}

#[inline(always)]
unsafe fn sum<const N: usize>(v: [int16x8_t; N]) -> int16x8_t {
    v[1..].iter().fold(v[0], |a, &b| vaddq_s16(a, b))
}

#[inline(always)]
unsafe fn twice(v: int16x8_t) -> int16x8_t {
    vshlq_n_s16::<1>(v)
}

impl Lanes {
    /// Where the difference of `a` and `b` is below beta.
    #[inline(always)]
    unsafe fn smooth(&self, a: int16x8_t, b: int16x8_t) -> uint16x8_t {
        vcltq_s16(vabdq_s16(a, b), self.beta)
    }

    /// The lines that are filtered at all (8.7.2.2).
    #[inline(always)]
    unsafe fn active(&self, [p1, p0, q0, q1]: [int16x8_t; 4]) -> uint16x8_t {
        let m = vandq_u16(vcgtzq_s16(self.bs), vcltq_s16(vabdq_s16(p0, q0), self.alpha));
        vandq_u16(m, vandq_u16(self.smooth(p1, p0), self.smooth(q1, q0)))
    }

    /// The new p0 and q0 of lines with a strength below 4 and the clipping threshold `tc`.
    #[inline(always)]
    unsafe fn weak(&self, tc: int16x8_t, [p1, p0, q0, q1]: [int16x8_t; 4]) -> (int16x8_t, int16x8_t) {
        let d = vrshrq_n_s16::<3>(vaddq_s16(vshlq_n_s16::<2>(vsubq_s16(q0, p0)), vsubq_s16(p1, q1)));
        let d = vminq_s16(vmaxq_s16(d, vnegq_s16(tc)), tc);
        let clip = |v| vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), self.max);
        (clip(vaddq_s16(p0, d)), clip(vsubq_s16(q0, d)))
    }

    /// Filters the luma samples p3 to p0 and q0 to q3 of each line. False if no line changed.
    #[inline(always)]
    unsafe fn luma(&self, v: &mut [int16x8_t; 8]) -> bool {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = *v;
        let on = self.active([p1, p0, q0, q1]);
        if !any(on) {
            return false;
        }
        let (ap, aq) = (self.smooth(p2, p0), self.smooth(q2, q0));
        // Strengths below 4: tc is tc0 plus one for each smooth side (a set mask is -1).
        let tc = vsubq_s16(vsubq_s16(self.tc0, vreinterpretq_s16_u16(ap)), vreinterpretq_s16_u16(aq));
        let (mut p0n, mut q0n) = self.weak(tc, [p1, p0, q0, q1]);
        let mid = vrhaddq_s16(p0, q0);
        let side = |s2, s1| {
            let d = vshrq_n_s16::<1>(vsubq_s16(vaddq_s16(s2, mid), twice(s1)));
            vaddq_s16(s1, vminq_s16(vmaxq_s16(d, vnegq_s16(self.tc0)), self.tc0))
        };
        let mut p1n = vbslq_s16(ap, side(p2, p1), p1);
        let mut q1n = vbslq_s16(aq, side(q2, q1), q1);
        let strong = vcgtq_s16(self.bs, vdupq_n_s16(3));
        if any(vandq_u16(on, strong)) {
            let small = vcltq_s16(vabdq_s16(p0, q0), vaddq_s16(vshrq_n_s16::<2>(self.alpha), vdupq_n_s16(2)));
            // One side: its samples from the edge outwards, then the other side's first two.
            let deep = |smooth, s0, s1, s2, s3, o0, o1| {
                let m = vandq_u16(smooth, small);
                let near = sum([s1, s0, o0]);
                (
                    vbslq_s16(m, vrshrq_n_s16::<3>(sum([twice(near), s2, o1])), vrshrq_n_s16::<2>(sum([twice(s1), s0, o1]))),
                    vbslq_s16(m, vrshrq_n_s16::<2>(vaddq_s16(near, s2)), s1),
                    vbslq_s16(m, vrshrq_n_s16::<3>(sum([twice(vaddq_s16(s3, s2)), s2, near])), s2),
                )
            };
            let (p0s, p1s, p2s) = deep(ap, p0, p1, p2, p3, q0, q1);
            let (q0s, q1s, q2s) = deep(aq, q0, q1, q2, q3, p0, p1);
            p0n = vbslq_s16(strong, p0s, p0n);
            q0n = vbslq_s16(strong, q0s, q0n);
            p1n = vbslq_s16(strong, p1s, p1n);
            q1n = vbslq_s16(strong, q1s, q1n);
            let m = vandq_u16(on, strong);
            v[1] = vbslq_s16(m, p2s, p2);
            v[6] = vbslq_s16(m, q2s, q2);
        }
        v[2] = vbslq_s16(on, p1n, p1);
        v[3] = vbslq_s16(on, p0n, p0);
        v[4] = vbslq_s16(on, q0n, q0);
        v[5] = vbslq_s16(on, q1n, q1);
        true
    }

    /// The new p0 and q0 of chroma lines; `None` if no line changed.
    #[inline(always)]
    unsafe fn chroma(&self, v: [int16x8_t; 4]) -> Option<(int16x8_t, int16x8_t)> {
        let [p1, p0, q0, q1] = v;
        let on = self.active(v);
        if !any(on) {
            return None;
        }
        let (p0w, q0w) = self.weak(vaddq_s16(self.tc0, vdupq_n_s16(1)), v);
        let strong = vcgtq_s16(self.bs, vdupq_n_s16(3));
        let p0s = vrshrq_n_s16::<2>(sum([twice(p1), p0, q1]));
        let q0s = vrshrq_n_s16::<2>(sum([twice(q1), q0, p1]));
        Some((vbslq_s16(on, vbslq_s16(strong, p0s, p0w), p0), vbslq_s16(on, vbslq_s16(strong, q0s, q0w), q0)))
    }
}

/// Transposes 8 rows of 8 samples.
#[inline(always)]
unsafe fn transpose(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let pair = |a, b| (vreinterpretq_s32_s16(vtrn1q_s16(a, b)), vreinterpretq_s32_s16(vtrn2q_s16(a, b)));
    let ((a0, a1), (a2, a3), (a4, a5), (a6, a7)) = (pair(r[0], r[1]), pair(r[2], r[3]), pair(r[4], r[5]), pair(r[6], r[7]));
    let quad = |a, b| (vreinterpretq_s64_s32(vtrn1q_s32(a, b)), vreinterpretq_s64_s32(vtrn2q_s32(a, b)));
    let ((b0, b2), (b1, b3), (b4, b6), (b5, b7)) = (quad(a0, a2), quad(a1, a3), quad(a4, a6), quad(a5, a7));
    let lo = |a, b| vreinterpretq_s16_s64(vtrn1q_s64(a, b));
    let hi = |a, b| vreinterpretq_s16_s64(vtrn2q_s64(a, b));
    [lo(b0, b4), lo(b1, b5), lo(b2, b6), lo(b3, b7), hi(b0, b4), hi(b1, b5), hi(b2, b6), hi(b3, b7)]
}

/// Filters the lines across one edge, as `deblock::filter_edge` does, for samples of at most 10
/// bits: four segments of `per_bs` (2 or 4) lines, each with its strength in `bs`. `pos` is the
/// first q0 sample, and one of `xs`, the step across the edge, and `ys`, the step along it, is 1.
#[allow(clippy::too_many_arguments)]
pub(super) fn filter_edge<T: Sample>(buf: &mut [T], pos: usize, xs: usize, ys: usize, per_bs: usize, bs: &[u8; 4], alpha: i32, beta: i32, index_a: usize, chroma: bool, bd: u32) {
    assert!(matches!(per_bs, 2 | 4) && bd <= 10 && (xs == 1 || ys == 1));
    // Samples read on each side of the edge.
    let reach = if chroma { 2 } else { 4 };
    let lines = 4 * per_bs;
    assert!(pos >= reach * xs && pos + (reach - 1) * xs + (lines - 1) * ys < buf.len());
    let p = buf.as_mut_ptr();
    for g in 0..per_bs / 2 {
        let (mut strengths, mut tc0) = ([0i16; 8], [0i16; 8]);
        for l in 0..8 {
            let b = bs[(g * 8 + l) / per_bs];
            strengths[l] = b as i16;
            if (1..4).contains(&b) {
                tc0[l] = (TC0[index_a][b as usize].max(0) as i16) << (bd - 8);
            }
        }
        if strengths == [0; 8] {
            continue;
        }
        // SAFETY: NEON is always there; the lines' samples up to `reach` from the edge are inside
        // `buf` (asserted above).
        unsafe {
            let load = |q: *const T| vreinterpretq_s16_u16(T::load::<8>(q));
            let store = |q: *mut T, v| T::store::<8>(q, vreinterpretq_u16_s16(v));
            let lanes = Lanes { bs: vld1q_s16(strengths.as_ptr()), tc0: vld1q_s16(tc0.as_ptr()), alpha: vdupq_n_s16(alpha as i16), beta: vdupq_n_s16(beta as i16), max: vdupq_n_s16((1 << bd) - 1) };
            let first = p.add(pos + g * 8 * ys - reach * xs);
            match (xs == 1, chroma) {
                (true, true) => {
                    // Rows of p1 p0 q0 q1, two to a vector.
                    let four = |r: usize| vreinterpretq_s16_u16(T::load::<4>(first.add(r * ys)));
                    let two = |r: usize| vcombine_s16(vget_low_s16(four(r)), vget_low_s16(four(r + 4)));
                    let (a, b, c, d) = (two(0), two(1), two(2), two(3));
                    let wide = |v| vreinterpretq_s32_s16(v);
                    let (e, f) = (wide(vtrn1q_s16(a, b)), wide(vtrn2q_s16(a, b)));
                    let (g, h) = (wide(vtrn1q_s16(c, d)), wide(vtrn2q_s16(c, d)));
                    let back = |v| vreinterpretq_s16_s32(v);
                    let v = [back(vtrn1q_s32(e, g)), back(vtrn1q_s32(f, h)), back(vtrn2q_s32(e, g)), back(vtrn2q_s32(f, h))];
                    if let Some((p0, q0)) = lanes.chroma(v) {
                        let (l, h) = (vreinterpretq_u32_s16(vzip1q_s16(p0, q0)), vreinterpretq_u32_s16(vzip2q_s16(p0, q0)));
                        let put = |r: usize, v: u32| T::store::<2>(first.add(r * ys + 1), vreinterpretq_u16_u32(vdupq_n_u32(v)));
                        put(0, vgetq_lane_u32::<0>(l));
                        put(1, vgetq_lane_u32::<1>(l));
                        put(2, vgetq_lane_u32::<2>(l));
                        put(3, vgetq_lane_u32::<3>(l));
                        put(4, vgetq_lane_u32::<0>(h));
                        put(5, vgetq_lane_u32::<1>(h));
                        put(6, vgetq_lane_u32::<2>(h));
                        put(7, vgetq_lane_u32::<3>(h));
                    }
                }
                (true, false) => {
                    let mut v = transpose(std::array::from_fn(|r| load(first.add(r * ys))));
                    if lanes.luma(&mut v) {
                        for (r, v) in transpose(v).into_iter().enumerate() {
                            store(first.add(r * ys), v);
                        }
                    }
                }
                (false, true) => {
                    if let Some((p0, q0)) = lanes.chroma(std::array::from_fn(|k| load(first.add(k * xs)))) {
                        store(first.add(xs), p0);
                        store(first.add(2 * xs), q0);
                    }
                }
                (false, false) => {
                    let mut v = std::array::from_fn(|k| load(first.add(k * xs)));
                    if lanes.luma(&mut v) {
                        for (k, &v) in v.iter().enumerate().take(7).skip(1) {
                            store(first.add(k * xs), v);
                        }
                    }
                }
            }
        }
    }
}
