//! NEON kernels for AV1 decoding. NEON is part of every AArch64 processor, so there is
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

/// As `cdef_block`, for samples of up to 12 bits; `avail` is 0xFFFF where one is available.
///
/// # Safety
/// As for `cdef_block`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn cdef_block_u16<const W: usize, const MASKED: bool>(
    src: *const u16,
    sstride: usize,
    avail: *const u16,
    dst: *mut u16,
    dstride: usize,
    h: usize,
    (pri, pri_adj): (i32, i32),
    (sec, sec_adj): (i32, i32),
    pt: [i32; 2],
    offs: &[isize; 12],
) {
    /// One row of 8 or two of 4.
    #[inline(always)]
    unsafe fn rows<const W: usize>(p: *const u16, stride: isize) -> uint16x8_t {
        if W == 8 {
            vld1q_u16(p)
        } else {
            vcombine_u16(vld1_u16(p), vld1_u16(p.offset(stride)))
        }
    }
    let ss = sstride as isize;
    let (vpri, vsec) = (vdupq_n_u16(pri as u16), vdupq_n_u16(sec as u16));
    let (spri, ssec) = (vdupq_n_s16(-(pri_adj as i16)), vdupq_n_s16(-(sec_adj as i16)));
    for y in (0..h).step_by(8 / W) {
        let s = src.offset(y as isize * ss);
        let x = rows::<W>(s, ss);
        let (mut mx, mut mn) = (x, x);
        let mut taps = |at: usize, n: usize, thr: uint16x8_t, shift: int16x8_t| {
            let mut sum = vdupq_n_s16(0);
            for &o in &offs[at..at + n] {
                let mut p = rows::<W>(s.offset(o), ss);
                if MASKED {
                    p = vbslq_u16(rows::<W>(avail.offset(y as isize * ss + o), ss), p, x);
                }
                mx = vmaxq_u16(mx, p);
                mn = vminq_u16(mn, p);
                let d = vabdq_u16(p, x);
                let mag = vminq_u16(d, vqsubq_u16(thr, vshlq_u16(d, shift)));
                let neg = vreinterpretq_s16_u16(vcltq_u16(p, x));
                sum = vaddq_s16(sum, vsubq_s16(veorq_s16(vreinterpretq_s16_u16(mag), neg), neg));
            }
            sum
        };
        // At most 12 * 240 + 12 * 64 in all, for 12 bits.
        let mut sum = vmulq_n_s16(taps(0, 2, vpri, spri), pt[0] as i16);
        sum = vmlaq_n_s16(sum, taps(2, 2, vpri, spri), pt[1] as i16);
        sum = vmlaq_n_s16(sum, taps(4, 4, vsec, ssec), 2);
        sum = vaddq_s16(sum, taps(8, 4, vsec, ssec));
        let d = vrshrq_n_s16::<4>(vsraq_n_s16::<15>(sum, sum));
        let v = vaddq_s16(vreinterpretq_s16_u16(x), d);
        let v = vminq_s16(vmaxq_s16(v, vreinterpretq_s16_u16(mn)), vreinterpretq_s16_u16(mx));
        let v = vreinterpretq_u16_s16(v);
        let d = dst.add(y * dstride);
        if W == 8 {
            vst1q_u16(d, v);
        } else {
            vst1_u16(d, vget_low_u16(v));
            vst1_u16(d.add(dstride), vget_high_u16(v));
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
    costs(|i| vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src.add(i * stride)), vdup_n_u8(128))))
}

/// As `cdef_costs`, for samples of `bd` bits.
///
/// # Safety
/// Eight rows of eight samples must be readable at `src`.
pub(super) unsafe fn cdef_costs_u16(src: *const u16, stride: usize, bd: u32) -> [i64; 8] {
    let shift = vdupq_n_s16(8 - bd as i16);
    costs(|i| vsubq_s16(vreinterpretq_s16_u16(vshlq_u16(vld1q_u16(src.add(i * stride)), shift)), vdupq_n_s16(128)))
}

/// `cdef_costs` for the rows `row` gives, scaled to eight bits, less 128.
#[inline(always)]
unsafe fn costs(row: impl Fn(usize) -> int16x8_t) -> [i64; 8] {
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
        let v = row(i);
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

    /// As `store`, for results in two halves of 32 bits.
    ///
    /// # Safety
    /// As for `store`.
    #[inline(always)]
    unsafe fn store_wide(p: *mut Self, lo: int32x4_t, hi: int32x4_t, n: usize) {
        Self::store(p, vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)), n);
    }
}

/// Predictions of more than 8 bits, which may not fit `i16`.
impl Out for i32 {
    #[inline(always)]
    unsafe fn store(p: *mut i32, v: int16x8_t, n: usize) {
        Self::store_wide(p, vmovl_s16(vget_low_s16(v)), vmovl_s16(vget_high_s16(v)), n);
    }

    #[inline(always)]
    unsafe fn store_wide(p: *mut i32, lo: int32x4_t, hi: int32x4_t, n: usize) {
        vst1q_s32(p, lo);
        if n == 8 {
            vst1q_s32(p.add(4), hi);
        }
    }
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
                T::store_wide(dst.add(r * dstride + c), vrshlq_s32(lo, shift), vrshlq_s32(hi, shift), n);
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

/// The horizontal filter for one row of more than 8 bits: `src` starts 3 samples left of `dst` and
/// has 7 more. The results are the sums shifted right by `shift`, rounded.
pub(super) fn horiz_row_u16(src: &[u16], dst: &mut [i16], hf: &[i16; 8], taps: usize, shift: u32) {
    #[inline(always)]
    unsafe fn run<const N: usize>(src: &[u16], dst: &mut [i16], hf: &[i16; 8], shift: u32) {
        let (w, n) = (dst.len(), step(dst.len()));
        assert!(src.len() >= w + 7);
        let first = (8 - N) / 2;
        let shift = vdupq_n_s32(-(shift as i32));
        for c in (0..w).step_by(n) {
            let p = src.as_ptr().cast::<i16>().add(c + first);
            let v = load_i16(p, n);
            let mut lo = vmull_n_s16(vget_low_s16(v), hf[first]);
            let mut hi = vmull_n_s16(vget_high_s16(v), hf[first]);
            for t in 1..N {
                let v = load_i16(p.add(t), n);
                lo = vmlal_n_s16(lo, vget_low_s16(v), hf[first + t]);
                hi = vmlal_n_s16(hi, vget_high_s16(v), hf[first + t]);
            }
            i16::store_wide(dst.as_mut_ptr().add(c), vrshlq_s32(lo, shift), vrshlq_s32(hi, shift), n);
        }
    }
    // SAFETY: `run` checks that `src` has the 7 samples more; NEON is always there.
    unsafe {
        match taps {
            4 => run::<4>(src, dst, hf, shift),
            6 => run::<6>(src, dst, hf, shift),
            _ => run::<8>(src, dst, hf, shift),
        }
    }
}

/// As `combine`, for predictions and samples of more than 8 bits, four at a time.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn combine_wide(p0: &[i32], p1: &[i32], dst: &mut [u16], stride: usize, w: usize, h: usize, max: i32, f: impl Fn(int32x4_t, int32x4_t, usize, usize) -> int32x4_t) {
    assert!(w >= 4 && w.is_multiple_of(4) && p0.len() >= w * h && p1.len() >= w * h && dst.len() >= (h - 1) * stride + w);
    for r in 0..h {
        for c in (0..w).step_by(4) {
            // SAFETY: the block lies in all three slices (asserted above).
            unsafe {
                let at = r * w + c;
                let v = f(vld1q_s32(p0.as_ptr().add(at)), vld1q_s32(p1.as_ptr().add(at)), r, c);
                vst1_u16(dst.as_mut_ptr().add(r * stride + c), vmin_u16(vqmovun_s32(v), vdup_n_u16(max as u16)));
            }
        }
    }
}

/// `round2(p0 * w0 + p1 * w1, shift)` as samples up to `max`.
#[allow(clippy::too_many_arguments)]
pub(super) fn weighted_average_wide(p0: &[i32], p1: &[i32], dst: &mut [u16], stride: usize, w: usize, h: usize, (w0, w1): (i32, i32), shift: u32, max: i32) {
    // SAFETY: NEON is always there.
    combine_wide(p0, p1, dst, stride, w, h, max, |a, b, _, _| unsafe { vrshlq_s32(vmlaq_n_s32(vmulq_n_s32(a, w0), b, w1), vdupq_n_s32(-(shift as i32))) });
}

/// `round2(m * p0 + (64 - m) * p1, shift)` as samples up to `max`, with a mask value `m` for each.
#[allow(clippy::too_many_arguments)]
pub(super) fn mask_blend_wide(p0: &[i32], p1: &[i32], mask: &[u8], ms: usize, dst: &mut [u16], stride: usize, w: usize, h: usize, shift: u32, max: i32) {
    assert!(mask.len() >= (h - 1) * ms + w);
    // SAFETY: the mask covers the block (asserted above).
    combine_wide(p0, p1, dst, stride, w, h, max, |a, b, r, c| unsafe {
        let m = vmovl_s16(vget_low_s16(load_u8(mask.as_ptr().add(r * ms + c), 4)));
        let s = vmlaq_s32(vmulq_s32(a, m), b, vsubq_s32(vdupq_n_s32(64), m));
        vrshlq_s32(s, vdupq_n_s32(-(shift as i32)))
    });
}

/// Samples the deblocking filter loads and stores four at a time.
pub(super) trait Sample: Copy {
    /// # Safety
    /// Four samples must be readable at `p`.
    unsafe fn load4(p: *const Self) -> int16x4_t;
    /// # Safety
    /// Four samples must be writable at `p`.
    unsafe fn store4(p: *mut Self, v: int16x4_t);
}

impl Sample for u16 {
    #[inline(always)]
    unsafe fn load4(p: *const u16) -> int16x4_t {
        vld1_s16(p.cast())
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u16, v: int16x4_t) {
        vst1_s16(p.cast(), v);
    }
}

impl Sample for u8 {
    #[inline(always)]
    unsafe fn load4(p: *const u8) -> int16x4_t {
        vget_low_s16(load_u8(p, 4))
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u8, v: int16x4_t) {
        u8::store(p, vcombine_s16(v, v), 4);
    }
}

#[inline(always)]
unsafe fn transpose4(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
    let (a, b) = (vtrn_s16(r[0], r[1]), vtrn_s16(r[2], r[3]));
    let w = |v| vreinterpret_s32_s16(v);
    let n = |v| vreinterpret_s16_s32(v);
    let (c, d) = (vtrn_s32(w(a.0), w(b.0)), vtrn_s32(w(a.1), w(b.1)));
    [n(c.0), n(d.0), n(c.1), n(d.1)]
}

/// Deblocks four positions along an edge, for up to 10 bits. `q0` is the first sample behind the
/// edge; the edge is on its left with `VERTICAL`, otherwise above it. `size` is the filter size (4,
/// 8 or 16) and `lim` are the limits as `lf` has them.
///
/// # Safety
/// The samples the filter reads must be readable and writable: on both sides of the edge 2 for a
/// size of 4, 3 for `chroma`, 4 for a size of 8 and 7 for 16.
pub(super) unsafe fn deblock4<const VERTICAL: bool, T: Sample>(q0: *mut T, stride: usize, size: usize, chroma: bool, lim: [i32; 3], bd: u32) {
    let st = stride as isize;
    let n: isize = if size == 4 { 2 } else if chroma { 3 } else if size == 8 { 4 } else { 7 };
    // s[8 + k] are the samples k behind the edge, or for k < 0 before it.
    let mut s = [vdup_n_s16(0); 16];
    let cols = |s: &mut [int16x4_t; 16], k: isize| {
        let t = transpose4(std::array::from_fn(|i| T::load4(q0.offset(i as isize * st + k))));
        s[(8 + k) as usize..(12 + k) as usize].copy_from_slice(&t);
    };
    if VERTICAL {
        match n {
            2 => cols(&mut s, -2),
            3 => {
                cols(&mut s, -3);
                cols(&mut s, -1);
            }
            4 => {
                cols(&mut s, -4);
                cols(&mut s, 0);
            }
            _ => {
                cols(&mut s, -7);
                cols(&mut s, -3);
                cols(&mut s, 1);
                cols(&mut s, 3);
            }
        }
    } else {
        for k in -n..n {
            s[(8 + k) as usize] = T::load4(q0.offset(k * st));
        }
    }
    let radius = deblock_samples(&mut s, size, chroma, lim, bd);
    if VERTICAL {
        let put = |k: isize| {
            let t = transpose4(std::array::from_fn(|i| s[(8 + k) as usize + i]));
            for (i, &v) in t.iter().enumerate() {
                T::store4(q0.offset(i as isize * st + k), v);
            }
        };
        match radius {
            0 => {}
            2 => put(-2),
            3 => {
                put(-3);
                put(-1);
            }
            _ => {
                put(-6);
                put(-2);
                put(2);
            }
        }
    } else {
        for k in -radius..radius {
            T::store4(q0.offset(k * st), s[(8 + k) as usize]);
        }
    }
}

/// The filter of `deblock4` on loaded samples. Returns how many on each side may have changed.
#[inline(always)]
unsafe fn deblock_samples(s: &mut [int16x4_t; 16], size: usize, chroma: bool, lim: [i32; 3], bd: u32) -> isize {
    let any = |m: uint16x4_t| vget_lane_u64::<0>(vreinterpret_u64_u16(m)) != 0;
    let o = *s;
    let near = |a: usize, b: usize, v: int16x4_t| vcle_s16(vabd_s16(o[a], o[b]), v);
    let [limit, blimit, thresh] = lim.map(|v| vdup_n_s16(v as i16));
    let long = size >= 8 && !chroma;

    let across = vadd_s16(vshl_n_s16::<1>(vabd_s16(o[7], o[8])), vshr_n_s16::<1>(vabd_s16(o[6], o[9])));
    let mut active = vand_u16(vand_u16(near(6, 7, limit), near(9, 8, limit)), vcle_s16(across, blimit));
    if size >= 8 {
        active = vand_u16(active, vand_u16(near(5, 6, limit), near(10, 9, limit)));
    }
    if long {
        active = vand_u16(active, vand_u16(near(4, 5, limit), near(11, 10, limit)));
    }
    if !any(active) {
        return 0;
    }

    let one = vdup_n_s16(1 << (bd - 8));
    let flat_to = |k: usize| vand_u16(near(7 - k, 7, one), near(8 + k, 8, one));
    let mut flat = vdup_n_u16(0);
    if size >= 8 {
        flat = vand_u16(active, vand_u16(flat_to(1), flat_to(2)));
        if long {
            flat = vand_u16(flat, flat_to(3));
        }
    }
    let mut flat2 = vdup_n_u16(0);
    if size >= 16 && any(flat) {
        flat2 = vand_u16(flat, vand_u16(vand_u16(flat_to(4), flat_to(5)), flat_to(6)));
    }
    let mut radius = 2;
    let add = |a, b| vadd_s16(a, b);

    // Where the outer samples are flat too: 13 taps.
    if any(flat2) {
        let mut win = vmul_n_s16(o[1], 6);
        for &v in &o[2..=8] {
            win = add(win, v);
        }
        for i in 2..14usize {
            let t = add(win, add(add(o[i - 1], o[i]), o[i + 1]));
            s[i] = vbsl_s16(flat2, vrshr_n_s16::<4>(t), s[i]);
            win = vsub_s16(add(win, o[(i + 7).min(14)]), o[i.saturating_sub(6).max(1)]);
        }
        radius = 6;
    }
    // Where only the inner ones are: 5 taps for chroma, 7 for luma.
    let flat1 = vbic_u16(flat, flat2);
    if any(flat1) {
        if chroma {
            let mid = |a: usize, b: usize, c: usize| vshl_n_s16::<1>(add(add(o[a], o[b]), o[c]));
            let w = [
                add(vadd_s16(o[5], o[8]), mid(5, 6, 7)),
                add(vadd_s16(o[5], o[9]), mid(6, 7, 8)),
                add(vadd_s16(o[6], o[10]), mid(7, 8, 9)),
                add(vadd_s16(o[7], o[10]), mid(8, 9, 10)),
            ];
            for (i, &v) in w.iter().enumerate() {
                s[6 + i] = vbsl_s16(flat1, vrshr_n_s16::<3>(v), s[6 + i]);
            }
        } else {
            let mut win = add(vmul_n_s16(o[4], 3), add(add(o[5], o[6]), add(o[7], o[8])));
            for i in 5..11usize {
                s[i] = vbsl_s16(flat1, vrshr_n_s16::<3>(add(win, o[i])), s[i]);
                win = vsub_s16(add(win, o[(i + 4).min(11)]), o[(i - 3).max(4)]);
            }
            radius = radius.max(3);
        }
    }
    // Elsewhere: the narrow filter.
    let narrow = vbic_u16(active, flat);
    if any(narrow) {
        let (lo, hi) = (vdup_n_s16(-(1 << (bd - 1))), vdup_n_s16((1 << (bd - 1)) - 1));
        let clamp = |v| vmin_s16(vmax_s16(v, lo), hi);
        let sample = |v| vmin_s16(vmax_s16(v, vdup_n_s16(0)), vdup_n_s16(((1i32 << bd) - 1) as i16));
        let hev = vorr_u16(vcgt_s16(vabd_s16(o[6], o[7]), thresh), vcgt_s16(vabd_s16(o[9], o[8]), thresh));
        let outer = vand_s16(clamp(vsub_s16(o[6], o[9])), vreinterpret_s16_u16(hev));
        let f = clamp(vmla_n_s16(outer, vsub_s16(o[8], o[7]), 3));
        let f1 = vshr_n_s16::<3>(vmin_s16(add(f, vdup_n_s16(4)), hi));
        let f2 = vshr_n_s16::<3>(vmin_s16(add(f, vdup_n_s16(3)), hi));
        s[7] = vbsl_s16(narrow, sample(add(o[7], f2)), s[7]);
        s[8] = vbsl_s16(narrow, sample(vsub_s16(o[8], f1)), s[8]);
        let both = vbic_u16(narrow, hev);
        let f = vrshr_n_s16::<1>(f1);
        s[6] = vbsl_s16(both, sample(add(o[6], f)), s[6]);
        s[9] = vbsl_s16(both, sample(vsub_s16(o[9], f)), s[9]);
    }
    radius
}

/// Samples the restoration filters load and store eight at a time.
pub(super) trait Sample8: Copy {
    /// # Safety
    /// Eight samples must be readable at `p`.
    unsafe fn load8(p: *const Self) -> int16x8_t;
    /// Stores `v`, limited to `0..=max`.
    ///
    /// # Safety
    /// Eight samples must be writable at `p`.
    unsafe fn store8(p: *mut Self, v: int16x8_t, max: i16);
}

impl Sample8 for u16 {
    #[inline(always)]
    unsafe fn load8(p: *const u16) -> int16x8_t {
        vld1q_s16(p.cast())
    }
    #[inline(always)]
    unsafe fn store8(p: *mut u16, v: int16x8_t, max: i16) {
        vst1q_s16(p.cast(), vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), vdupq_n_s16(max)));
    }
}

impl Sample8 for u8 {
    #[inline(always)]
    unsafe fn load8(p: *const u8) -> int16x8_t {
        load_u8(p, 8)
    }
    #[inline(always)]
    unsafe fn store8(p: *mut u8, v: int16x8_t, _max: i16) {
        vst1_u8(p, vqmovun_s16(v));
    }
}

impl Sample8 for i32 {
    #[inline(always)]
    unsafe fn load8(p: *const i32) -> int16x8_t {
        vcombine_s16(vmovn_s32(vld1q_s32(p)), vmovn_s32(vld1q_s32(p.add(4))))
    }
    #[inline(always)]
    unsafe fn store8(p: *mut i32, v: int16x8_t, max: i16) {
        let v = vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), vdupq_n_s16(max));
        vst1q_s32(p, vmovl_s16(vget_low_s16(v)));
        vst1q_s32(p.add(4), vmovl_high_s16(v));
    }
}

/// Where each step of eight columns starts; the last may overlap the one before it.
#[inline(always)]
fn eights(w: usize) -> impl Iterator<Item = usize> {
    (0..w).step_by(8).map(move |c| c.min(w - 8))
}

/// The Wiener filter for a rectangle of `w` (at least 8) by `h` samples of `bd` bits. `win` is the
/// rectangle with 3 more samples on each side, `mid` has room for `h + 6` rows of `w`. `vf` and
/// `hf` are the first four of the seven taps, which are symmetric.
#[allow(clippy::too_many_arguments)]
pub(super) fn wiener<T: Sample8>(win: &[T], mid: &mut [i16], (w, h): (usize, usize), vf: [i16; 4], hf: [i16; 4], bd: u32, dst: &mut [T], stride: usize) {
    let ww = w + 6;
    assert!(w >= 8 && h > 0 && win.len() >= ww * (h + 6) && mid.len() >= w * (h + 6) && dst.len() >= (h - 1) * stride + w);
    let (round_h, round_v) = if bd == 12 { (5, 9) } else { (3, 11) };
    let offset = 1i32 << (bd + 6 - round_h);
    let limit = (1i32 << (bd + 8 - round_h)) - 1;
    // SAFETY: NEON is always there, and the rows and columns are inside the slices (asserted above).
    unsafe {
        let (hf, vf) = (vld1_s16(hf.as_ptr()), vld1_s16(vf.as_ptr()));
        let (lo_h, hi_h) = (vdupq_n_s16(-offset as i16), vdupq_n_s16((limit - offset) as i16));
        let (sh, sv) = (vdupq_n_s32(-(round_h as i32)), vdupq_n_s32(-round_v));
        for j in 0..h + 6 {
            for c in eights(w) {
                let p = win.as_ptr().add(j * ww + c);
                let s = |k: usize| T::load8(p.add(k));
                // Sums of two samples fit, for 12 bits too.
                let (a, b, d, e) = (vaddq_s16(s(0), s(6)), vaddq_s16(s(1), s(5)), vaddq_s16(s(2), s(4)), s(3));
                let mut lo = vmull_lane_s16::<0>(vget_low_s16(a), hf);
                let mut hi = vmull_high_lane_s16::<0>(a, hf);
                lo = vmlal_lane_s16::<1>(lo, vget_low_s16(b), hf);
                hi = vmlal_high_lane_s16::<1>(hi, b, hf);
                lo = vmlal_lane_s16::<2>(lo, vget_low_s16(d), hf);
                hi = vmlal_high_lane_s16::<2>(hi, d, hf);
                lo = vmlal_lane_s16::<3>(lo, vget_low_s16(e), hf);
                hi = vmlal_high_lane_s16::<3>(hi, e, hf);
                let v = vcombine_s16(vqmovn_s32(vrshlq_s32(lo, sh)), vqmovn_s32(vrshlq_s32(hi, sh)));
                vst1q_s16(mid.as_mut_ptr().add(j * w + c), vminq_s16(vmaxq_s16(v, lo_h), hi_h));
            }
        }
        let max = ((1i32 << bd) - 1) as i16;
        for c in eights(w) {
            let row = |j: usize| vld1q_s16(mid.as_ptr().add(j * w + c));
            let mut r = [row(0), row(1), row(2), row(3), row(4), row(5)];
            for j in 0..h {
                let r6 = row(j + 6);
                // The outer two of a pair may not fit 16 bits together.
                let mut lo = vmull_lane_s16::<3>(vget_low_s16(r[3]), vf);
                let mut hi = vmull_high_lane_s16::<3>(r[3], vf);
                for v in [r[0], r6] {
                    lo = vmlal_lane_s16::<0>(lo, vget_low_s16(v), vf);
                    hi = vmlal_high_lane_s16::<0>(hi, v, vf);
                }
                for v in [r[1], r[5]] {
                    lo = vmlal_lane_s16::<1>(lo, vget_low_s16(v), vf);
                    hi = vmlal_high_lane_s16::<1>(hi, v, vf);
                }
                for v in [r[2], r[4]] {
                    lo = vmlal_lane_s16::<2>(lo, vget_low_s16(v), vf);
                    hi = vmlal_high_lane_s16::<2>(hi, v, vf);
                }
                let v = vcombine_s16(vqmovn_s32(vrshlq_s32(lo, sv)), vqmovn_s32(vrshlq_s32(hi, sv)));
                T::store8(dst.as_mut_ptr().add(j * stride + c), v, max);
                r = [r[1], r[2], r[3], r[4], r[5], r6];
            }
        }
    }
}

/// The box sums of the self-guided filter with radius `RAD` (1 or 2), `D` = 2 * `RAD` + 1, for a
/// rectangle of `w` (at least 8) by `h` samples of `bd` bits: `a` and `b` get `h + 2` rows of
/// `w + 2`. `win` is the rectangle with 3 more samples on each side, `s` the filter's epsilon and
/// `x_by_x` the spec's table. Radius 2 needs every other row only, from row `first`.
/// `cols` is scratch space.
///
/// Everything fits 32 bits up to 12-bit samples: the largest value, 255 * 25 * 4095 * 164, is
/// just below 2^32.
#[allow(clippy::too_many_arguments)]
pub(super) fn box_ab<const RAD: usize, const D: usize, S: Sample8>(
    win: &[S],
    (w, h): (usize, usize),
    s: u32,
    bd: u32,
    first: usize,
    x_by_x: &[i32; 256],
    cols: (&mut Vec<u32>, &mut Vec<u32>),
    a: &mut Vec<i32>,
    b: &mut Vec<i32>,
) {
    const { assert!(D == 2 * RAD + 1 && (RAD == 1 || RAD == 2)) };
    let (ww, aw, ah) = (w + 6, w + 2, h + 2);
    assert!(w >= 8 && win.len() >= ww * (h + 6));
    let (sums, squares) = cols;
    sums.resize(ww, 0);
    squares.resize(ww, 0);
    a.resize(aw * ah, 0);
    b.resize(aw * ah, 0);
    // SAFETY: NEON is always there; rows reach `ah - 1 + 2 + RAD` = `h + 5` at most and columns
    // `aw - 1 + 2 + RAD` = `w + 5`, inside the buffers sized or checked above.
    unsafe {
        let n = vdupq_n_u32((D * D) as u32);
        let one_over_n = vdupq_n_u32(if RAD == 1 { 455 } else { 164 });
        let (sh, sh2) = (vdupq_n_s32(8 - bd as i32), vdupq_n_s32(2 * (8 - bd as i32)));
        let s = vdup_n_u32(s);
        let (sp, qp) = (sums.as_mut_ptr(), squares.as_mut_ptr());
        let across = |p: *const u32| {
            let mut v = vld1q_u32(p);
            for k in 1..D {
                v = vaddq_u32(v, vld1q_u32(p.add(k)));
            }
            v
        };
        for i in (first..ah).step_by(RAD) {
            // The sums of each column's `D` samples and of their squares.
            for c in eights(ww) {
                let mut sum = vdupq_n_u16(0);
                let (mut lo, mut hi) = (vdupq_n_u32(0), vdupq_n_u32(0));
                for k in 0..D {
                    let v = vreinterpretq_u16_s16(S::load8(win.as_ptr().add((i + 2 - RAD + k) * ww + c)));
                    sum = vaddq_u16(sum, v);
                    lo = vmlal_u16(lo, vget_low_u16(v), vget_low_u16(v));
                    hi = vmlal_high_u16(hi, v, v);
                }
                vst1q_u32(sp.add(c), vmovl_u16(vget_low_u16(sum)));
                vst1q_u32(sp.add(c + 4), vmovl_high_u16(sum));
                vst1q_u32(qp.add(c), lo);
                vst1q_u32(qp.add(c + 4), hi);
            }
            for j in (0..aw).step_by(4).map(|j| j.min(aw - 4)) {
                let sum = across(sp.add(j + 2 - RAD));
                let square = across(qp.add(j + 2 - RAD));
                let (rs, rq) = (vrshlq_u32(sum, sh), vrshlq_u32(square, sh2));
                let p = vqsubq_u32(vmulq_u32(rq, n), vmulq_u32(rs, rs));
                let z = vcombine_u32(vrshrn_n_u64::<20>(vmull_u32(vget_low_u32(p), s)), vrshrn_n_u64::<20>(vmull_u32(vget_high_u32(p), s)));
                let z = vminq_u32(z, vdupq_n_u32(255));
                let at = |z: u32| x_by_x[(z & 255) as usize];
                let av = [at(vgetq_lane_u32::<0>(z)), at(vgetq_lane_u32::<1>(z)), at(vgetq_lane_u32::<2>(z)), at(vgetq_lane_u32::<3>(z))];
                let av = vld1q_s32(av.as_ptr());
                let rest = vreinterpretq_u32_s32(vsubq_s32(vdupq_n_s32(256), av));
                let bv = vrshrq_n_u32::<12>(vmulq_u32(vmulq_u32(rest, sum), one_over_n));
                vst1q_s32(a.as_mut_ptr().add(i * aw + j), av);
                vst1q_s32(b.as_mut_ptr().add(i * aw + j), vreinterpretq_s32_u32(bv));
            }
        }
    }
}

/// The self-guided filter's output from the box sums `ab2` (radius 2, used if `R2`) and `ab1`
/// (radius 1, used if `R1`), weighted by `xq`, for a rectangle of `w` (at least 8) by `h`.
/// `odd` tells whether the first row's number in the frame is odd.
#[allow(clippy::too_many_arguments)]
pub(super) fn self_guided_combine<const R2: bool, const R1: bool, S: Sample8, T: Sample8>(
    win: &[S],
    (w, h): (usize, usize),
    ab2: (&[i32], &[i32]),
    ab1: (&[i32], &[i32]),
    xq: (i32, i32),
    odd: bool,
    bd: u32,
    dst: &mut [T],
    stride: usize,
) {
    let (ww, aw) = (w + 6, w + 2);
    let n = aw * (h + 2);
    assert!(w >= 8 && h > 0 && win.len() >= ww * (h + 6) && dst.len() >= (h - 1) * stride + w);
    assert!(!R2 || (ab2.0.len() >= n && ab2.1.len() >= n));
    assert!(!R1 || (ab1.0.len() >= n && ab1.1.len() >= n));
    let max = ((1i32 << bd) - 1) as i16;
    // SAFETY: NEON is always there, and the rows and columns are inside the slices (asserted above).
    unsafe {
        // The sum of a value and its neighbours to the left and right.
        let three = |p: *const i32| vaddq_s32(vaddq_s32(vld1q_s32(p), vld1q_s32(p.add(2))), vld1q_s32(p.add(1)));
        // Rows between two of radius 2: 5 * (corners) + 6 * (above and below).
        let between = |p: *const i32| {
            let dn = p.add(2 * aw);
            vmlaq_n_s32(vaddq_s32(vld1q_s32(p.add(1)), vld1q_s32(dn.add(1))), vaddq_s32(three(p), three(dn)), 5)
        };
        // Rows of radius 2: 5 * (left and right) + 6 * centre.
        let on = |p: *const i32| vmlaq_n_s32(vld1q_s32(p.add(aw + 1)), three(p.add(aw)), 5);
        // Radius 1: 3 * (corners) + 4 * (the other five).
        let all = |p: *const i32| {
            let dn = p.add(2 * aw);
            let corners = vaddq_s32(vaddq_s32(vld1q_s32(p), vld1q_s32(p.add(2))), vaddq_s32(vld1q_s32(dn), vld1q_s32(dn.add(2))));
            vsubq_s32(vshlq_n_s32::<2>(vaddq_s32(vaddq_s32(three(p), three(dn)), three(p.add(aw)))), corners)
        };
        for j in 0..h {
            let on_row = (j % 2 == 1) != odd;
            for c in eights(w) {
                let px = S::load8(win.as_ptr().add((j + 3) * ww + 3 + c));
                let four = |p: int32x4_t, c: usize| {
                    let i = j * aw + c;
                    let ur = vshlq_n_s32::<4>(p);
                    let mut v = vshlq_n_s32::<11>(p);
                    if R2 {
                        let (a, b) = (ab2.0.as_ptr().add(i), ab2.1.as_ptr().add(i));
                        let f = if on_row { vrshrq_n_s32::<8>(vmlaq_s32(on(b), on(a), p)) } else { vrshrq_n_s32::<9>(vmlaq_s32(between(b), between(a), p)) };
                        v = vmlaq_n_s32(v, vsubq_s32(f, ur), xq.0);
                    }
                    if R1 {
                        let (a, b) = (ab1.0.as_ptr().add(i), ab1.1.as_ptr().add(i));
                        let f = vrshrq_n_s32::<9>(vmlaq_s32(all(b), all(a), p));
                        v = vmlaq_n_s32(v, vsubq_s32(f, ur), xq.1);
                    }
                    vqrshrn_n_s32::<11>(v)
                };
                let v = vcombine_s16(four(vmovl_s16(vget_low_s16(px)), c), four(vmovl_high_s16(px), c + 4));
                T::store8(dst.as_mut_ptr().add(j * stride + c), v, max);
            }
        }
    }
}
