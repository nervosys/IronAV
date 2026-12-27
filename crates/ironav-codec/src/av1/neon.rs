//! NEON kernels for 8-bit AV1 decoding. NEON is part of every AArch64 processor, so there is
//! nothing to detect at run time.
use std::arch::aarch64::*;

/// Rows of `W` pixels (8 or 4) packed into one vector: two rows of 8 or four of 4.
#[inline(always)]
unsafe fn load_rows<const W: usize>(p: *const u8, stride: isize) -> uint8x16_t {
    if W == 8 {
        vcombine_u8(vld1_u8(p), vld1_u8(p.offset(stride)))
    } else {
        let r = |i: isize| p.offset(i * stride).cast::<u32>().read_unaligned();
        vreinterpretq_u8_u32(vld1q_u32([r(0), r(1), r(2), r(3)].as_ptr()))
    }
}

/// One CDEF block, `W` pixels wide (8 or 4) and `h` rows high (a multiple of 16 / `W`).
/// `offs` are the byte offsets of the taps in `src`: two primary at distance 1, two at distance 2,
/// four secondary at distance 1, four at distance 2.
///
/// With `MASKED`, `avail` has `src`'s layout and is 0xFF where a pixel is available: a tap on an
/// unavailable pixel takes the centre pixel's value, which adds nothing to the sum and cannot
/// move the minimum or maximum.
///
/// # Safety
/// The block's rows, moved by every offset, must lie inside `src` (and `avail` with `MASKED`),
/// and the block inside `dst`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn cdef_block<const W: usize, const MASKED: bool>(
    src: *const u8,
    sstride: usize,
    avail: *const u8,
    dst: *mut u8,
    dstride: usize,
    h: usize,
    (pri, pri_adj): (i32, i32),
    (sec, sec_adj): (i32, i32),
    pt: [i32; 2],
    offs: &[isize; 12],
) {
    let ss = sstride as isize;
    let rows = 16 / W;
    let (vpri, vsec) = (vdupq_n_u8(pri as u8), vdupq_n_u8(sec as u8));
    let (spri, ssec) = (vdupq_n_s8(-(pri_adj as i8)), vdupq_n_s8(-(sec_adj as i8)));
    let (w0, w1) = (vdup_n_s8(pt[0] as i8), vdup_n_s8(pt[1] as i8));
    for y in (0..h).step_by(rows) {
        let s = src.offset(y as isize * ss);
        let x = load_rows::<W>(s, ss);
        let (mut mx, mut mn) = (x, x);
        // The constrained differences of `N` taps, added up. Each is at most 15, so eight bits do.
        let mut taps = |at: usize, n: usize, thr: uint8x16_t, shift: int8x16_t| {
            let mut sum = vdupq_n_s8(0);
            for &o in &offs[at..at + n] {
                let mut p = load_rows::<W>(s.offset(o), ss);
                if MASKED {
                    p = vbslq_u8(load_rows::<W>(avail.offset(y as isize * ss + o), ss), p, x);
                }
                mx = vmaxq_u8(mx, p);
                mn = vminq_u8(mn, p);
                let d = vabdq_u8(p, x);
                let mag = vminq_u8(d, vqsubq_u8(thr, vshlq_u8(d, shift)));
                // Negate where the tap is below the centre pixel: (m ^ -1) - -1.
                let neg = vreinterpretq_s8_u8(vcltq_u8(p, x));
                sum = vaddq_s8(sum, vsubq_s8(veorq_s8(vreinterpretq_s8_u8(mag), neg), neg));
            }
            sum
        };
        let p1 = taps(0, 2, vpri, spri);
        let p2 = taps(2, 2, vpri, spri);
        let s1 = taps(4, 4, vsec, ssec);
        let s2 = taps(8, 4, vsec, ssec);
        // Secondary weights 2 and 1: at most 4 * 4 * 3 = 48.
        let sw = vaddq_s8(vaddq_s8(s1, s1), s2);
        let finish = |p1: int8x8_t, p2: int8x8_t, sw: int8x8_t, x: uint8x8_t| {
            let sum = vaddw_s8(vmlal_s8(vmull_s8(p1, w0), p2, w1), sw);
            // (8 + sum - (sum < 0)) >> 4
            let d = vrshrq_n_s16::<4>(vsraq_n_s16::<15>(sum, sum));
            vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(d), x)))
        };
        let lo = finish(vget_low_s8(p1), vget_low_s8(p2), vget_low_s8(sw), vget_low_u8(x));
        let hi = finish(vget_high_s8(p1), vget_high_s8(p2), vget_high_s8(sw), vget_high_u8(x));
        let v = vminq_u8(vmaxq_u8(vcombine_u8(lo, hi), mn), mx);
        let d = dst.add(y * dstride);
        if W == 8 {
            vst1_u8(d, vget_low_u8(v));
            vst1_u8(d.add(dstride), vget_high_u8(v));
        } else {
            let mut four = [0u32; 4];
            vst1q_u32(four.as_mut_ptr(), vreinterpretq_u32_u8(v));
            for (i, &r) in four.iter().enumerate() {
                d.add(i * dstride).cast::<u32>().write_unaligned(r);
            }
        }
    }
}

/// Adds up eight rows, row `i` moved right by `i` lanes: lanes 0..8 and 8..16 of the sums.
#[inline(always)]
unsafe fn diagonals(r: [int16x8_t; 8]) -> (int16x8_t, int16x8_t) {
    let z = vdupq_n_s16(0);
    let (mut lo, mut hi) = (r[0], z);
    macro_rules! row {
        ($($i:literal $n:literal),*) => {$(
            lo = vaddq_s16(lo, vextq_s16::<$n>(z, r[$i]));
            hi = vaddq_s16(hi, vextq_s16::<$n>(r[$i], z));
        )*};
    }
    row!(1 7, 2 6, 3 5, 4 4, 5 3, 6 2, 7 1);
    (lo, hi)
}

/// The squares of the 16 sums, weighted and added up.
#[inline(always)]
unsafe fn weighted((lo, hi): (int16x8_t, int16x8_t), w: &[i32; 16]) -> i64 {
    let sq = |v: int16x4_t, at: usize| vmulq_s32(vmull_s16(v, v), vld1q_s32(w[at..at + 4].as_ptr()));
    let a = vaddq_s32(sq(vget_low_s16(lo), 0), sq(vget_high_s16(lo), 4));
    let b = vaddq_s32(sq(vget_low_s16(hi), 8), sq(vget_high_s16(hi), 12));
    vaddvq_s32(vaddq_s32(a, b)) as i64
}

/// The costs of the eight CDEF directions of the 8x8 block at `src`.
///
/// # Safety
/// Eight rows of eight pixels must be readable at `src`.
pub(super) unsafe fn cdef_costs(src: *const u8, stride: usize) -> [i64; 8] {
    // 840 / n for a line of n pixels; the pairs of the odd directions count double.
    const W15: [i32; 16] = [840, 420, 280, 210, 168, 140, 120, 105, 120, 140, 168, 210, 280, 420, 840, 0];
    const W11: [i32; 16] = [420, 210, 140, 105, 105, 105, 105, 105, 140, 210, 420, 0, 0, 0, 0, 0];
    let z = vdupq_n_s16(0);
    let mut r = [z; 8];
    let mut rev = [z; 8]; // each row, right to left
    let mut pair = [z; 8]; // sums of neighbours, in the low four lanes
    let mut pair_rev = [z; 8];
    let mut row_sq = 0i64;
    for i in 0..8 {
        let v = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src.add(i * stride)), vdup_n_u8(128)));
        r[i] = v;
        let q = vrev64q_s16(v);
        rev[i] = vextq_s16::<4>(q, q);
        let p = vpadd_s16(vget_low_s16(v), vget_high_s16(v));
        pair[i] = vcombine_s16(p, vdup_n_s16(0));
        pair_rev[i] = vcombine_s16(vrev64_s16(p), vdup_n_s16(0));
        let s = vaddv_s16(p) as i64;
        row_sq += s * s;
    }
    let two = [vaddq_s16(r[0], r[1]), vaddq_s16(r[2], r[3]), vaddq_s16(r[4], r[5]), vaddq_s16(r[6], r[7])];
    let cols = vaddq_s16(vaddq_s16(two[0], two[1]), vaddq_s16(two[2], two[3]));
    [
        weighted(diagonals(r), &W15),
        weighted(diagonals(pair), &W11),
        row_sq * 105,
        weighted(diagonals(pair_rev), &W11),
        weighted(diagonals(rev), &W15),
        weighted(diagonals([two[3], two[2], two[1], two[0], z, z, z, z]), &W11),
        weighted((cols, z), &[105; 16]),
        weighted(diagonals([two[0], two[1], two[2], two[3], z, z, z, z]), &W11),
    ]
}

/// Where a filter's or a blend's eight results go: `i16` predictions or pixels.
pub(super) trait Out: Copy {
    /// # Safety
    /// `n` (4 or 8) values must be writable at `p`.
    unsafe fn store(p: *mut Self, v: int16x8_t, n: usize);
}

impl Out for i16 {
    #[inline(always)]
    unsafe fn store(p: *mut i16, v: int16x8_t, n: usize) {
        if n == 8 {
            vst1q_s16(p, v);
        } else {
            vst1_s16(p, vget_low_s16(v));
        }
    }
}

impl Out for u8 {
    /// Clamps to 0..=255.
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: int16x8_t, n: usize) {
        let v = vqmovun_s16(v);
        if n == 8 {
            vst1_u8(p, v);
        } else {
            p.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v)));
        }
    }
}

#[inline(always)]
unsafe fn load_i16(p: *const i16, n: usize) -> int16x8_t {
    if n == 8 {
        vld1q_s16(p)
    } else {
        vcombine_s16(vld1_s16(p), vdup_n_s16(0))
    }
}

#[inline(always)]
unsafe fn load_u8(p: *const u8, n: usize) -> int16x8_t {
    let v = if n == 8 { vld1_u8(p) } else { vreinterpret_u8_u32(vdup_n_u32(p.cast::<u32>().read_unaligned())) };
    vreinterpretq_s16_u16(vmovl_u8(v))
}

/// Block widths the kernels below take: 4, or a multiple of 8. Returns the values per step.
#[inline(always)]
fn step(w: usize) -> usize {
    assert!(w == 4 || (w >= 8 && w.is_multiple_of(8)), "unsupported block width {w}");
    w.min(8)
}

/// Runs `$run::<N>` for the number of taps, 4, 6 or 8, that do something.
macro_rules! by_taps {
    ($taps:expr, $run:ident, ($($arg:expr),*)) => {
        match $taps {
            4 => $run::<4, _>($($arg),*),
            6 => $run::<6, _>($($arg),*),
            _ => $run::<8, _>($($arg),*),
        }
    };
}

/// The horizontal filter for one row: `src` starts 3 samples left of `dst` and has 7 more. `hf`
/// are the halved taps, `taps` how many of them count. The results are `(sum + 2) >> 2`, then,
/// if `last`, `(t + 8) >> 4`.
pub(super) fn horiz_row<T: Out>(src: &[u8], dst: &mut [T], hf: &[i8; 8], taps: usize, last: bool) {
    #[inline(always)]
    unsafe fn run<const N: usize, T: Out>(src: &[u8], dst: &mut [T], hf: &[i8; 8], last: bool) {
        let (w, n) = (dst.len(), step(dst.len()));
        assert!(src.len() >= w + 7);
        let k = vmovl_s8(vld1_s8(hf.as_ptr()));
        let (k0, k1) = (vget_low_s16(k), vget_high_s16(k));
        let z = vdup_n_u8(0);
        let shift = vdupq_n_s16(if last { -4 } else { 0 });
        for c in (0..w).step_by(n) {
            let p = src.as_ptr().add(c);
            // The 8 samples at `p`, and those after them that the block has.
            let more = if n == 8 { vext_u8::<1>(vld1_u8(p.add(7)), z) } else { vext_u8::<5>(vld1_u8(p.add(3)), z) };
            let a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p)));
            let b = vreinterpretq_s16_u16(vmovl_u8(more));
            let mut s = vmulq_lane_s16::<3>(vextq_s16::<3>(a, b), k0);
            s = vmlaq_lane_s16::<0>(s, vextq_s16::<4>(a, b), k1);
            s = vmlaq_lane_s16::<2>(s, vextq_s16::<2>(a, b), k0);
            s = vmlaq_lane_s16::<1>(s, vextq_s16::<5>(a, b), k1);
            if N >= 6 {
                s = vmlaq_lane_s16::<1>(s, vextq_s16::<1>(a, b), k0);
                s = vmlaq_lane_s16::<2>(s, vextq_s16::<6>(a, b), k1);
            }
            if N == 8 {
                s = vmlaq_lane_s16::<0>(s, a, k0);
                s = vmlaq_lane_s16::<3>(s, vextq_s16::<7>(a, b), k1);
            }
            T::store(dst.as_mut_ptr().add(c), vrshlq_s16(vrshrq_n_s16::<2>(s), shift), n);
        }
    }
    // SAFETY: `run` checks that `src` has the 7 samples more; NEON is always there.
    unsafe { by_taps!(taps, run, (src, dst, hf, last)) }
}

/// The vertical filter straight from the reference: `rows` are the `h + 7` rows from 3 above the
/// block on, `vf` the halved taps. The results are the sums shifted right by `shift`, rounded.
///
/// # Safety
/// Every row must have `w` readable samples.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn vert_u8<T: Out>(rows: &[*const u8], dst: &mut [T], dstride: usize, w: usize, h: usize, vf: &[i8; 8], taps: usize, shift: i16) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run<const N: usize, T: Out>(rows: &[*const u8], dst: *mut T, dstride: usize, w: usize, vf: &[i8; 8], shift: i16) {
        let n = step(w);
        let first = (8 - N) / 2;
        let shift = vdupq_n_s16(-shift);
        for c in (0..w).step_by(n) {
            let mut v = [vdupq_n_s16(0); 8];
            for t in 0..N - 1 {
                v[t] = load_u8(rows[first + t].add(c), n);
            }
            for (r, win) in rows.windows(8).enumerate() {
                v[N - 1] = load_u8(win[first + N - 1].add(c), n);
                let mut s = vmulq_n_s16(v[0], vf[first] as i16);
                for t in 1..N {
                    s = vmlaq_n_s16(s, v[t], vf[first + t] as i16);
                }
                T::store(dst.add(r * dstride + c), vrshlq_s16(s, shift), n);
                for t in 0..N - 1 {
                    v[t] = v[t + 1];
                }
            }
        }
    }
    assert!(rows.len() == h + 7 && dst.len() >= (h - 1) * dstride + w);
    by_taps!(taps, run, (rows, dst.as_mut_ptr(), dstride, w, vf, shift))
}

/// The vertical filter over the horizontal one's results: `tmp` holds `h + 7` rows of `w`, of
/// which those only for taps beyond `taps` are not read. The results are the sums shifted right
/// by `shift`, rounded.
#[allow(clippy::too_many_arguments)]
pub(super) fn vert_i16<T: Out>(tmp: &[i16], dst: &mut [T], dstride: usize, w: usize, h: usize, vf: &[i16; 8], taps: usize, shift: u32) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run<const N: usize, T: Out>(tmp: *const i16, dst: *mut T, dstride: usize, w: usize, h: usize, vf: &[i16; 8], shift: u32) {
        let n = step(w);
        let first = (8 - N) / 2;
        let shift = vdupq_n_s32(-(shift as i32));
        for c in (0..w).step_by(n) {
            let row = |r: usize| load_i16(tmp.add((first + r) * w + c), n);
            let mut v = [vdupq_n_s16(0); 8];
            for (t, slot) in v.iter_mut().enumerate().take(N - 1) {
                *slot = row(t);
            }
            for r in 0..h {
                v[N - 1] = row(r + N - 1);
                let mut lo = vmull_n_s16(vget_low_s16(v[0]), vf[first]);
                let mut hi = vmull_n_s16(vget_high_s16(v[0]), vf[first]);
                for t in 1..N {
                    lo = vmlal_n_s16(lo, vget_low_s16(v[t]), vf[first + t]);
                    hi = vmlal_n_s16(hi, vget_high_s16(v[t]), vf[first + t]);
                }
                let s = vcombine_s16(vqmovn_s32(vrshlq_s32(lo, shift)), vqmovn_s32(vrshlq_s32(hi, shift)));
                T::store(dst.add(r * dstride + c), s, n);
                for t in 0..N - 1 {
                    v[t] = v[t + 1];
                }
            }
        }
    }
    assert!(tmp.len() >= (h + 7) * w && dst.len() >= (h - 1) * dstride + w);
    // SAFETY: `run` reads rows `0..h + 7` of `tmp` and writes `h` rows of `dst`, checked above.
    unsafe { by_taps!(taps, run, (tmp.as_ptr(), dst.as_mut_ptr(), dstride, w, h, vf, shift)) }
}

/// Calls `f` with every eight (or four) values of two `w` by `h` predictions and their place in
/// the block, and stores what it returns as pixels.
#[inline(always)]
fn combine(p0: &[i16], p1: &[i16], dst: &mut [u8], stride: usize, w: usize, h: usize, f: impl Fn(int16x8_t, int16x8_t, usize, usize) -> int16x8_t) {
    let n = step(w);
    assert!(p0.len() >= w * h && p1.len() >= w * h && dst.len() >= (h - 1) * stride + w);
    for r in 0..h {
        for c in (0..w).step_by(n) {
            // SAFETY: the block lies in all three slices (asserted above).
            unsafe {
                let at = r * w + c;
                let v = f(load_i16(p0.as_ptr().add(at), n), load_i16(p1.as_ptr().add(at), n), r, c);
                u8::store(dst.as_mut_ptr().add(r * stride + c), v, n);
            }
        }
    }
}

/// `round2(p0 + p1, shift)` as pixels.
#[allow(clippy::too_many_arguments)]
pub(super) fn average(p0: &[i16], p1: &[i16], dst: &mut [u8], stride: usize, w: usize, h: usize, shift: u32) {
    // SAFETY: NEON is always there.
    combine(p0, p1, dst, stride, w, h, |a, b, _, _| unsafe { vrshlq_s16(vaddq_s16(a, b), vdupq_n_s16(-(shift as i16))) });
}

/// `round2(a * wa + b * wb, shift)`
#[inline(always)]
unsafe fn weigh(a: int16x8_t, wa: int16x8_t, b: int16x8_t, wb: int16x8_t, shift: u32) -> int16x8_t {
    let sh = vdupq_n_s32(-(shift as i32));
    let lo = vmlal_s16(vmull_s16(vget_low_s16(a), vget_low_s16(wa)), vget_low_s16(b), vget_low_s16(wb));
    let hi = vmlal_s16(vmull_s16(vget_high_s16(a), vget_high_s16(wa)), vget_high_s16(b), vget_high_s16(wb));
    vcombine_s16(vqmovn_s32(vrshlq_s32(lo, sh)), vqmovn_s32(vrshlq_s32(hi, sh)))
}

/// `round2(p0 * w0 + p1 * w1, shift)` as pixels.
#[allow(clippy::too_many_arguments)]
pub(super) fn weighted_average(p0: &[i16], p1: &[i16], dst: &mut [u8], stride: usize, w: usize, h: usize, (w0, w1): (i32, i32), shift: u32) {
    // SAFETY: NEON is always there.
    combine(p0, p1, dst, stride, w, h, |a, b, _, _| unsafe { weigh(a, vdupq_n_s16(w0 as i16), b, vdupq_n_s16(w1 as i16), shift) });
}

/// `round2(m * p0 + (64 - m) * p1, shift)` as pixels, with a mask value `m` for each.
#[allow(clippy::too_many_arguments)]
pub(super) fn mask_blend(p0: &[i16], p1: &[i16], mask: &[u8], ms: usize, dst: &mut [u8], stride: usize, w: usize, h: usize, shift: u32) {
    assert!(mask.len() >= (h - 1) * ms + w);
    let n = step(w);
    // SAFETY: the mask covers the block (asserted above).
    combine(p0, p1, dst, stride, w, h, |a, b, r, c| unsafe {
        let m = load_u8(mask.as_ptr().add(r * ms + c), n);
        weigh(a, m, b, vsubq_s16(vdupq_n_s16(64), m), shift)
    });
}

/// The difference-weighted mask: `38 + (round2(|p0 - p1|, shift) >> 4)`, at most 64, or if `inv`
/// 64 less that. The slices are equally long, a multiple of 8.
pub(super) fn diff_mask(p0: &[i16], p1: &[i16], mask: &mut [u8], shift: u32, inv: bool) {
    assert!(p0.len() == mask.len() && p1.len() == mask.len() && mask.len().is_multiple_of(8));
    for ((a, b), m) in p0.as_chunks::<8>().0.iter().zip(p1.as_chunks::<8>().0).zip(mask.as_chunks_mut::<8>().0) {
        // SAFETY: each chunk has 8 values.
        unsafe {
            let d = vreinterpretq_u16_s16(vabdq_s16(vld1q_s16(a.as_ptr()), vld1q_s16(b.as_ptr())));
            let d = vshrq_n_u16::<4>(vrshlq_u16(d, vdupq_n_s16(-(shift as i16))));
            let v = vmin_u8(vqmovn_u16(vaddq_u16(d, vdupq_n_u16(38))), vdup_n_u8(64));
            vst1_u8(m.as_mut_ptr(), if inv { vsub_u8(vdup_n_u8(64), v) } else { v });
        }
    }
}
