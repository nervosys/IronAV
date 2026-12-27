//! The hot loops of the HEVC decoder in NEON, which every 64-bit ARM processor has.
//!
//! One version serves both plane types: samples are widened to 16 bits as they are read. The bit depth is at
//! most 12, so a sample and a residual always fit an `i16` lane.

use super::tables::TRANSFORM;
use std::arch::aarch64::*;

/// A value the filters read: picture samples of either size, or the 14-bit samples between two passes.
pub(super) trait Sample: Copy {
    unsafe fn load8(p: *const Self) -> int16x8_t;
    unsafe fn load4(p: *const Self) -> int16x4_t;
}

/// A picture sample. The values stored must already lie within the bit depth.
pub(super) trait Pixel: Sample + Default {
    unsafe fn store8(p: *mut Self, v: int16x8_t);
    unsafe fn store4(p: *mut Self, v: int16x4_t);
}

impl Sample for i16 {
    #[inline(always)]
    unsafe fn load8(p: *const i16) -> int16x8_t {
        vld1q_s16(p)
    }
    #[inline(always)]
    unsafe fn load4(p: *const i16) -> int16x4_t {
        vld1_s16(p)
    }
}

impl Sample for u16 {
    #[inline(always)]
    unsafe fn load8(p: *const u16) -> int16x8_t {
        vld1q_s16(p.cast())
    }
    #[inline(always)]
    unsafe fn load4(p: *const u16) -> int16x4_t {
        vld1_s16(p.cast())
    }
}

impl Pixel for u16 {
    #[inline(always)]
    unsafe fn store8(p: *mut u16, v: int16x8_t) {
        vst1q_s16(p.cast(), v)
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u16, v: int16x4_t) {
        vst1_s16(p.cast(), v)
    }
}

impl Sample for u8 {
    #[inline(always)]
    unsafe fn load8(p: *const u8) -> int16x8_t {
        vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p)))
    }
    #[inline(always)]
    unsafe fn load4(p: *const u8) -> int16x4_t {
        let v = vdup_n_u32(p.cast::<u32>().read_unaligned());
        vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(v))))
    }
}

impl Pixel for u8 {
    #[inline(always)]
    unsafe fn store8(p: *mut u8, v: int16x8_t) {
        vst1_u8(p, vqmovun_s16(v))
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u8, v: int16x4_t) {
        let b = vreinterpret_u32_u8(vqmovun_s16(vcombine_s16(v, v)));
        p.cast::<u32>().write_unaligned(vget_lane_u32::<0>(b));
    }
}

#[inline(always)]
unsafe fn clamp8(v: int16x8_t, max: int16x8_t) -> int16x8_t {
    vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), max)
}

/// Runs `op` over a row of `n` samples, eight at a time; the last few go through a buffer. `load` reads the
/// sources of the eight samples at an offset, `tail` those of fewer.
#[inline(always)]
unsafe fn map_row<P: Pixel, V>(d: *mut P, n: usize, load: impl Fn(usize) -> V, tail: impl Fn(usize, usize) -> V, op: impl Fn(V) -> int16x8_t) {
    let mut x = 0;
    while x + 8 <= n {
        P::store8(d.add(x), op(load(x)));
        x += 8;
    }
    if x < n {
        let mut b = [P::default(); 8];
        P::store8(b.as_mut_ptr(), op(tail(x, n - x)));
        std::ptr::copy_nonoverlapping(b.as_ptr(), d.add(x), n - x);
    }
}

/// The `n` (fewer than eight) samples at `p`, the other lanes zero.
#[inline(always)]
unsafe fn load_tail<S: Sample + Default>(p: *const S, n: usize) -> int16x8_t {
    let mut b = [S::default(); 8];
    std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), n);
    S::load8(b.as_ptr())
}

/// The sum of `c[k] * s[k * step]` for eight samples, in two halves.
#[inline(always)]
unsafe fn taps8<const T: usize, S: Sample>(s: *const S, step: usize, c: &[i8; T]) -> (int32x4_t, int32x4_t) {
    let v = S::load8(s);
    let mut lo = vmull_n_s16(vget_low_s16(v), c[0] as i16);
    let mut hi = vmull_high_n_s16(v, c[0] as i16);
    for k in 1..T {
        let v = S::load8(s.add(k * step));
        lo = vmlal_n_s16(lo, vget_low_s16(v), c[k] as i16);
        hi = vmlal_high_n_s16(hi, v, c[k] as i16);
    }
    (lo, hi)
}

#[inline(always)]
unsafe fn taps4<const T: usize, S: Sample>(s: *const S, step: usize, c: &[i8; T]) -> int32x4_t {
    let mut sum = vmull_n_s16(S::load4(s), c[0] as i16);
    for k in 1..T {
        sum = vmlal_n_s16(sum, S::load4(s.add(k * step)), c[k] as i16);
    }
    sum
}

/// Checks that a filter whose taps lie `step` apart stays inside its source.
#[inline(always)]
fn check_source(len: usize, ss: usize, bw: usize, bh: usize, taps: usize, step: usize) {
    assert!(len >= (bh - 1) * ss + bw + (taps - 1) * step);
}

/// Interpolation of `bw` x `bh` samples into 14-bit samples, rows `bw` apart: the sum of `c[k] * s[k * step]`
/// shifted right by `shift`, with `step` 1 for the horizontal filter and `ss` for the vertical one. Returns how
/// many columns it did.
pub(super) fn filter<const T: usize, S: Sample>(s: &[S], ss: usize, step: usize, c: &[i8; T], bw: usize, bh: usize, shift: i32, out: &mut [i16]) -> usize {
    let done = bw & !3;
    if done == 0 || bh == 0 {
        return done;
    }
    check_source(s.len(), ss, bw, bh, T, step);
    assert!(out.len() >= bh * bw);
    // SAFETY: the asserts cover every sample read and written.
    unsafe {
        let sh = vdupq_n_s32(-shift);
        for y in 0..bh {
            let (sp, dp) = (s.as_ptr().add(y * ss), out.as_mut_ptr().add(y * bw));
            let mut x = 0;
            while x + 8 <= done {
                let (lo, hi) = taps8::<T, S>(sp.add(x), step, c);
                vst1q_s16(dp.add(x), vmovn_high_s32(vmovn_s32(vshlq_s32(lo, sh)), vshlq_s32(hi, sh)));
                x += 8;
            }
            if x < done {
                vst1_s16(dp.add(x), vmovn_s32(vshlq_s32(taps4::<T, S>(sp.add(x), step, c), sh)));
            }
        }
    }
    done
}

/// Interpolation straight to picture samples: as [`filter`], but rounded and clamped to `0..=maxv`.
#[allow(clippy::too_many_arguments)]
pub(super) fn filter_put<const T: usize, S: Sample, P: Pixel>(
    s: &[S], ss: usize, step: usize, c: &[i8; T], bw: usize, bh: usize, shift: i32, maxv: i32, dst: &mut [P], stride: usize,
) -> usize {
    let done = bw & !3;
    if done == 0 || bh == 0 {
        return done;
    }
    check_source(s.len(), ss, bw, bh, T, step);
    assert!(dst.len() >= (bh - 1) * stride + bw);
    // SAFETY: the asserts cover every sample read and written.
    unsafe {
        let sh = vdupq_n_s32(-shift);
        let max = vdupq_n_s16(maxv as i16);
        for y in 0..bh {
            let (sp, dp) = (s.as_ptr().add(y * ss), dst.as_mut_ptr().add(y * stride));
            let mut x = 0;
            while x + 8 <= done {
                let (lo, hi) = taps8::<T, S>(sp.add(x), step, c);
                let v = vqmovn_high_s32(vqmovn_s32(vrshlq_s32(lo, sh)), vrshlq_s32(hi, sh));
                P::store8(dp.add(x), clamp8(v, max));
                x += 8;
            }
            if x < done {
                let v = vqmovn_s32(vrshlq_s32(taps4::<T, S>(sp.add(x), step, c), sh));
                P::store4(dp.add(x), vget_low_s16(clamp8(vcombine_s16(v, v), max)));
            }
        }
    }
    done
}

/// What [`finish`] does with the 14-bit samples of a block.
pub(super) enum Weight<'a> {
    /// One list, rounded.
    One(&'a [i16]),
    /// The mean of both.
    Two(&'a [i16], &'a [i16]),
    /// One list times a weight, shifted right with rounding, plus an offset.
    OneWeighted(&'a [i16], i32, i32),
    /// Both lists times their weights plus a rounding term, shifted right.
    TwoWeighted(&'a [i16], &'a [i16], [i32; 2], i32),
}

/// Turns 14-bit samples (rows `bw` apart) into picture samples. `shift` is the right shift of `how`.
pub(super) fn finish<P: Pixel>(dst: &mut [P], stride: usize, bw: usize, bh: usize, shift: i32, maxv: i32, how: Weight) {
    if bw == 0 || bh == 0 {
        return;
    }
    assert!(dst.len() >= (bh - 1) * stride + bw);
    let n = bw * bh;
    // SAFETY: the asserts cover every sample read and written.
    unsafe {
        let max = vdupq_n_s16(maxv as i16);
        let (sh16, sh32) = (vdupq_n_s16(-shift as i16), vdupq_n_s32(-shift));
        let dst = dst.as_mut_ptr();
        match how {
            Weight::One(a) => {
                let a = a[..n].as_ptr();
                for y in 0..bh {
                    let a = a.add(y * bw);
                    map_row(dst.add(y * stride), bw, |x| vld1q_s16(a.add(x)), |x, k| load_tail(a.add(x), k), |v| clamp8(vrshlq_s16(v, sh16), max));
                }
            }
            Weight::Two(a, b) => {
                let (a, b) = (a[..n].as_ptr(), b[..n].as_ptr());
                for y in 0..bh {
                    let (a, b) = (a.add(y * bw), b.add(y * bw));
                    // a sum that saturates is far outside the range of a sample either way
                    map_row(
                        dst.add(y * stride),
                        bw,
                        |x| (vld1q_s16(a.add(x)), vld1q_s16(b.add(x))),
                        |x, k| (load_tail(a.add(x), k), load_tail(b.add(x), k)),
                        |(a, b)| clamp8(vrshlq_s16(vqaddq_s16(a, b), sh16), max),
                    );
                }
            }
            Weight::OneWeighted(a, w, o) => {
                let a = a[..n].as_ptr();
                let (w, o) = (w as i16, vdupq_n_s32(o));
                for y in 0..bh {
                    let a = a.add(y * bw);
                    map_row(
                        dst.add(y * stride),
                        bw,
                        |x| vld1q_s16(a.add(x)),
                        |x, k| load_tail(a.add(x), k),
                        |v| {
                            let lo = vaddq_s32(vrshlq_s32(vmull_n_s16(vget_low_s16(v), w), sh32), o);
                            let hi = vaddq_s32(vrshlq_s32(vmull_high_n_s16(v, w), sh32), o);
                            clamp8(vqmovn_high_s32(vqmovn_s32(lo), hi), max)
                        },
                    );
                }
            }
            Weight::TwoWeighted(a, b, w, rnd) => {
                let (a, b) = (a[..n].as_ptr(), b[..n].as_ptr());
                let (w0, w1, rnd) = (w[0] as i16, w[1] as i16, vdupq_n_s32(rnd));
                for y in 0..bh {
                    let (a, b) = (a.add(y * bw), b.add(y * bw));
                    map_row(
                        dst.add(y * stride),
                        bw,
                        |x| (vld1q_s16(a.add(x)), vld1q_s16(b.add(x))),
                        |x, k| (load_tail(a.add(x), k), load_tail(b.add(x), k)),
                        |(a, b)| {
                            let lo = vmlal_n_s16(vmlal_n_s16(rnd, vget_low_s16(a), w0), vget_low_s16(b), w1);
                            let hi = vmlal_high_n_s16(vmlal_high_n_s16(rnd, a, w0), b, w1);
                            clamp8(vqmovn_high_s32(vqmovn_s32(vshlq_s32(lo, sh32)), vshlq_s32(hi, sh32)), max)
                        },
                    );
                }
            }
        }
    }
}

/// Adds `dc` to an `n` x `n` block, `n` a multiple of 4.
pub(super) fn add_dc<P: Pixel>(dst: &mut [P], stride: usize, n: usize, dc: i32, maxv: i32) {
    assert!(n >= 4 && n % 4 == 0 && dst.len() >= (n - 1) * stride + n);
    // SAFETY: the assert covers every sample.
    unsafe {
        let v = vdupq_n_s16(dc.clamp(-32768, 32767) as i16);
        let max = vdupq_n_s16(maxv as i16);
        for y in 0..n {
            let d = dst.as_mut_ptr().add(y * stride);
            if n == 4 {
                let s = P::load4(d);
                P::store4(d, vget_low_s16(clamp8(vqaddq_s16(vcombine_s16(s, s), v), max)));
            } else {
                for x in (0..n).step_by(8) {
                    P::store8(d.add(x), clamp8(vqaddq_s16(P::load8(d.add(x)), v), max));
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn transpose4(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
    let (a, b) = (vtrn_s16(r[0], r[1]), vtrn_s16(r[2], r[3]));
    let e = vtrn_s32(vreinterpret_s32_s16(a.0), vreinterpret_s32_s16(b.0));
    let o = vtrn_s32(vreinterpret_s32_s16(a.1), vreinterpret_s32_s16(b.1));
    [vreinterpret_s16_s32(e.0), vreinterpret_s16_s32(o.0), vreinterpret_s16_s32(e.1), vreinterpret_s16_s32(o.1)]
}

#[inline(always)]
unsafe fn transpose8(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let t: [int16x8x2_t; 4] = std::array::from_fn(|i| vtrnq_s16(r[2 * i], r[2 * i + 1]));
    let w = |v| vreinterpretq_s32_s16(v);
    let (a, b) = (vtrnq_s32(w(t[0].0), w(t[1].0)), vtrnq_s32(w(t[0].1), w(t[1].1)));
    let (c, d) = (vtrnq_s32(w(t[2].0), w(t[3].0)), vtrnq_s32(w(t[2].1), w(t[3].1)));
    let lo = |x, y| vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y)));
    let hi = |x, y| vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y)));
    [lo(a.0, c.0), lo(b.0, d.0), lo(a.1, c.1), lo(b.1, d.1), hi(a.0, c.0), hi(b.0, d.0), hi(a.1, c.1), hi(b.1, d.1)]
}

/// Four 4-point transforms at once. The sine transform follows its matrix; the cosine one splits into halves.
#[inline(always)]
unsafe fn transform4<const DST: bool>([a, b, c, d]: [int16x4_t; 4]) -> [int32x4_t; 4] {
    if DST {
        let row = |w: [i16; 4]| vmlal_n_s16(vmlal_n_s16(vmlal_n_s16(vmull_n_s16(a, w[0]), b, w[1]), c, w[2]), d, w[3]);
        [row([29, 74, 84, 55]), row([55, 74, -29, -84]), row([74, 0, -74, 74]), row([84, -74, 55, -29])]
    } else {
        let (x, y) = (vshll_n_s16::<6>(a), vshll_n_s16::<6>(c));
        let (e0, e1) = (vaddq_s32(x, y), vsubq_s32(x, y));
        let o0 = vmlal_n_s16(vmull_n_s16(b, 83), d, 36);
        let o1 = vmlsl_n_s16(vmull_n_s16(b, 36), d, 83);
        [vaddq_s32(e0, o0), vaddq_s32(e1, o1), vsubq_s32(e1, o1), vsubq_s32(e0, o0)]
    }
}

/// The inverse 4x4 transform added to the picture. Coefficients past `max_x` and `max_y` are not read.
#[allow(clippy::too_many_arguments)]
pub(super) fn inverse4_add<const DST: bool, P: Pixel>(c: &[i16], shift: u32, max_x: usize, max_y: usize, dst: &mut [P], stride: usize, maxv: i32) {
    assert!(c.len() >= 16 && dst.len() >= 3 * stride + 4 && max_x < 4 && max_y < 4);
    // SAFETY: the assert covers every coefficient and sample.
    unsafe {
        let zero = vdup_n_s16(0);
        let mut s: [int16x4_t; 4] = std::array::from_fn(|y| if y <= max_y { vld1_s16(c.as_ptr().add(4 * y)) } else { zero });
        s = transpose4(transform4::<DST>(s).map(|v| vqrshrn_n_s32::<7>(v)));
        // after the transpose a column is a register, so the ones never set are cleared whole
        for v in &mut s[max_x + 1..] {
            *v = zero;
        }
        let sh = vdupq_n_s32(-(shift as i32));
        let r = transpose4(transform4::<DST>(s).map(|v| vqmovn_s32(vrshlq_s32(v, sh))));
        let max = vdupq_n_s16(maxv as i16);
        for y in 0..4 {
            let d = dst.as_mut_ptr().add(y * stride);
            let v = vqadd_s16(P::load4(d), r[y]);
            P::store4(d, vget_low_s16(clamp8(vcombine_s16(v, v), max)));
        }
    }
}

/// Eight inverse cosine transforms of `N` points at once: `out` is the transform of `s`, whose entries from `k`
/// on are zero and are not read. The even inputs make the transform of half the size.
#[inline(always)]
unsafe fn idct<const N: usize>(s: &[int16x8_t; 32], k: usize, out: &mut [[int32x4_t; 2]; 32]) {
    let x = [vshll_n_s16::<6>(vget_low_s16(s[0])), vshll_high_n_s16::<6>(s[0])];
    if N / 2 < k {
        let y = [vshll_n_s16::<6>(vget_low_s16(s[N / 2])), vshll_high_n_s16::<6>(s[N / 2])];
        out[0] = [vaddq_s32(x[0], y[0]), vaddq_s32(x[1], y[1])];
        out[1] = [vsubq_s32(x[0], y[0]), vsubq_s32(x[1], y[1])];
    } else {
        out[0] = x;
        out[1] = x;
    }
    let mut h = 2;
    while h < N {
        let l = 2 * h;
        let (stride, rowmul) = (N / l, 32 / l);
        if stride >= k {
            for i in 0..h {
                out[l - 1 - i] = out[i];
            }
            h = l;
            continue;
        }
        // out[i] and its mirror image are written together; out[i] is not read again on this level
        for i in 0..h {
            let w = TRANSFORM[rowmul][i] as i16;
            let mut lo = vmull_n_s16(vget_low_s16(s[stride]), w);
            let mut hi = vmull_high_n_s16(s[stride], w);
            let mut j = 3 * stride;
            while j < k {
                let w = TRANSFORM[(j / stride) * rowmul][i] as i16;
                lo = vmlal_n_s16(lo, vget_low_s16(s[j]), w);
                hi = vmlal_high_n_s16(hi, s[j], w);
                j += 2 * stride;
            }
            let e = out[i];
            out[i] = [vaddq_s32(e[0], lo), vaddq_s32(e[1], hi)];
            out[l - 1 - i] = [vsubq_s32(e[0], lo), vsubq_s32(e[1], hi)];
        }
        h = l;
    }
}

/// The inverse transform of an `N` x `N` block (8, 16 or 32) added to the picture. Coefficients past `max_x` and
/// `max_y` are not read.
#[allow(clippy::too_many_arguments)]
pub(super) fn inverse_add<const N: usize, P: Pixel>(c: &[i16], shift: u32, max_x: usize, max_y: usize, dst: &mut [P], stride: usize, maxv: i32) {
    assert!(matches!(N, 8 | 16 | 32) && c.len() >= N * N && dst.len() >= (N - 1) * stride + N && max_x < N && max_y < N);
    // SAFETY: the assert covers every coefficient and sample; `tmp` holds N rows of N.
    unsafe {
        let zero = vdupq_n_s16(0);
        let mut s = [zero; 32];
        let mut o = [[vdupq_n_s32(0); 2]; 32];
        // tmp[r][x]: column x of the first pass's result, in the eight rows from 8r on
        let mut tmp = [[zero; 32]; 4];
        for g in 0..=max_x / 8 {
            for y in 0..=max_y {
                s[y] = vld1q_s16(c.as_ptr().add(y * N + 8 * g));
            }
            idct::<N>(&s, max_y + 1, &mut o);
            for r in 0..N / 8 {
                let rows = transpose8(std::array::from_fn(|i| {
                    let v = o[8 * r + i];
                    vqrshrn_high_n_s32::<7>(vqrshrn_n_s32::<7>(v[0]), v[1])
                }));
                tmp[r][8 * g..8 * g + 8].copy_from_slice(&rows);
            }
        }
        let sh = vdupq_n_s32(-(shift as i32));
        let max = vdupq_n_s16(maxv as i16);
        for r in 0..N / 8 {
            idct::<N>(&tmp[r], max_x + 1, &mut o);
            for g in 0..N / 8 {
                let rows = transpose8(std::array::from_fn(|i| {
                    let v = o[8 * g + i];
                    vqmovn_high_s32(vqmovn_s32(vrshlq_s32(v[0], sh)), vrshlq_s32(v[1], sh))
                }));
                for (i, v) in rows.into_iter().enumerate() {
                    let d = dst.as_mut_ptr().add((8 * r + i) * stride + 8 * g);
                    P::store8(d, clamp8(vqaddq_s16(P::load8(d), v), max));
                }
            }
        }
    }
}

/// Eight entries of 16 bits as a byte table; an index past the end picks zero.
#[inline(always)]
unsafe fn table(t: [i32; 8]) -> uint8x16_t {
    vreinterpretq_u8_s16(vld1q_s16(t.map(|v| v as i16).as_ptr()))
}

/// The table's entry for each lane, whose value must be below 128.
#[inline(always)]
unsafe fn look_up(t: uint8x16_t, k: uint16x8_t) -> int16x8_t {
    let bytes = vmlaq_n_u16(vdupq_n_u16(0x0100), k, 0x0202);
    vreinterpretq_s16_u8(vqtbl1q_u8(t, vreinterpretq_u8_u16(bytes)))
}

#[inline(always)]
unsafe fn band<P: Pixel>(d: *mut P, cur: *const P, n: usize, offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32) {
    let t = table([offs[0], offs[1], offs[2], offs[3], 0, 0, 0, 0]);
    let (sh, pos) = (vdupq_n_s16(-(shift as i16)), vdupq_n_u16(band_pos as u16));
    let max = vdupq_n_s16(maxv as i16);
    map_row(
        d,
        n,
        |x| P::load8(cur.add(x)),
        |x, k| load_tail(cur.add(x), k),
        |v| {
            let k = vandq_u16(vsubq_u16(vshlq_u16(vreinterpretq_u16_s16(v), sh), pos), vdupq_n_u16(31));
            clamp8(vaddq_s16(v, look_up(t, k)), max)
        },
    );
}

/// The band offset of SAO on a row.
pub(super) fn band_row<P: Pixel>(dst: &mut [P], cur: &[P], offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32) {
    let n = dst.len().min(cur.len());
    // SAFETY: both rows have `n` samples.
    unsafe { band(dst.as_mut_ptr(), cur.as_ptr(), n, offs, band_pos, shift, maxv) }
}

/// The band offset of SAO on a row, in place.
pub(super) fn band_row_in_place<P: Pixel>(dst: &mut [P], offs: [i32; 4], band_pos: i32, shift: u32, maxv: i32) {
    let d = dst.as_mut_ptr();
    // SAFETY: each group is read before it is written, through the same pointer.
    unsafe { band(d, d, dst.len(), offs, band_pos, shift, maxv) }
}

/// The edge offset of SAO on a row, comparing each sample with its neighbours in `a` and `b`.
pub(super) fn edge_row<P: Pixel>(dst: &mut [P], cur: &[P], a: &[P], b: &[P], offs: [i32; 4], maxv: i32) {
    let n = dst.len().min(cur.len()).min(a.len()).min(b.len());
    let (c, a, b) = (cur.as_ptr(), a.as_ptr(), b.as_ptr());
    // SAFETY: all four rows have `n` samples.
    unsafe {
        let t = table([offs[0], offs[1], 0, offs[2], offs[3], 0, 0, 0]);
        let max = vdupq_n_s16(maxv as i16);
        map_row(
            dst.as_mut_ptr(),
            n,
            |x| (P::load8(c.add(x)), P::load8(a.add(x)), P::load8(b.add(x))),
            |x, k| (load_tail(c.add(x), k), load_tail(a.add(x), k), load_tail(b.add(x), k)),
            |(c, a, b)| {
                // a mask that is set counts as -1
                let sign = |p| vsubq_u16(vcltq_s16(c, p), vcgtq_s16(c, p));
                let k = vaddq_u16(vaddq_u16(sign(a), sign(b)), vdupq_n_u16(2));
                clamp8(vaddq_s16(c, look_up(t, k)), max)
            },
        );
    }
}

/// Deblocks one 4-line luma edge. `pos` is the first q0 sample; `beta` and `tc` are not zero and are scaled to
/// the bit depth, which is at most 10.
#[allow(clippy::too_many_arguments)]
pub(super) fn luma_edge<const VERTICAL: bool, P: Pixel>(p: &mut [P], pos: usize, width: usize, beta: i32, tc: i32, maxv: i32, no_p: bool, no_q: bool) {
    let (start, len) = if VERTICAL { (pos - 4, 3 * width + 8) } else { (pos - 4 * width, 7 * width + 4) };
    let base = p[start..start + len].as_mut_ptr();
    // SAFETY: the slice above is the 4 x 8 samples around the edge.
    unsafe {
        // the first and last line decide whether anything is filtered
        let at = |line: usize, k: usize| if VERTICAL { base.add(line * width + k) } else { base.add(k * width + line) };
        let r: [int16x4_t; 8] = if VERTICAL {
            let rows: [int16x8_t; 4] = std::array::from_fn(|l| P::load8(at(l, 0)));
            let (a, b) = (transpose4(rows.map(|v| vget_low_s16(v))), transpose4(rows.map(|v| vget_high_s16(v))));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        } else {
            std::array::from_fn(|k| P::load4(at(0, k)))
        };
        let [p3, p2, p1, p0, q0, q1, q2, q3] = r;
        let bend = |a, b, c| vabs_s16(vsub_s16(vadd_s16(a, c), vadd_s16(b, b)));
        let (dp, dq) = (bend(p2, p1, p0), bend(q2, q1, q0));
        let ends = |v| (vget_lane_s16::<0>(v) as i32, vget_lane_s16::<3>(v) as i32);
        let ((dp0, dp3), (dq0, dq3)) = (ends(dp), ends(dq));
        if dp0 + dq0 + dp3 + dq3 >= beta {
            return;
        }
        let flat = ends(vadd_s16(vabd_s16(p3, p0), vabd_s16(q0, q3)));
        let step = ends(vabd_s16(p0, q0));
        let strong = 2 * (dp0 + dq0) < beta >> 2
            && 2 * (dp3 + dq3) < beta >> 2
            && flat.0 < beta >> 3
            && flat.1 < beta >> 3
            && step.0 < (5 * tc + 1) >> 1
            && step.1 < (5 * tc + 1) >> 1;
        let add = |a, b| vadd_s16(a, b);
        let (mut n, mut near) = (r, false);
        if strong {
            let t = vdup_n_s16(2 * tc as i16);
            let lim = |v, o| vmax_s16(vmin_s16(v, add(o, t)), vsub_s16(o, t));
            let mid = add(p0, q0);
            if !no_p {
                let s = add(add(p2, p1), mid);
                n[3] = lim(vrshr_n_s16::<3>(add(add(s, s), vsub_s16(q1, p2))), p0);
                n[2] = lim(vrshr_n_s16::<2>(s), p1);
                n[1] = lim(vrshr_n_s16::<3>(add(s, vshl_n_s16::<1>(add(p3, p2)))), p2);
            }
            if !no_q {
                let s = add(add(q2, q1), mid);
                n[4] = lim(vrshr_n_s16::<3>(add(add(s, s), vsub_s16(p1, q2))), q0);
                n[5] = lim(vrshr_n_s16::<2>(s), q1);
                n[6] = lim(vrshr_n_s16::<3>(add(s, vshl_n_s16::<1>(add(q3, q2)))), q2);
            }
        } else {
            let (zero, max, t) = (vdup_n_s16(0), vdup_n_s16(maxv as i16), vdup_n_s16(tc as i16));
            let lim = |v, t| vmax_s16(vmin_s16(v, t), vneg_s16(t));
            let sample = |v| vmax_s16(vmin_s16(v, max), zero);
            let delta = vrshr_n_s16::<4>(vsub_s16(vmul_n_s16(vsub_s16(q0, p0), 9), vmul_n_s16(vsub_s16(q1, p1), 3)));
            // lines with a real edge stay as they are
            let on = vclt_s16(vabs_s16(delta), vdup_n_s16((10 * tc) as i16));
            if vget_lane_u64::<0>(vreinterpret_u64_u16(on)) == 0 {
                return;
            }
            let delta = lim(delta, t);
            let half = vshr_n_s16::<1>(t);
            let side = (beta + (beta >> 1)) >> 3;
            if !no_p {
                n[3] = vbsl_s16(on, sample(add(p0, delta)), p0);
                if dp0 + dp3 < side {
                    let d = vshr_n_s16::<1>(add(vsub_s16(vrhadd_s16(p2, p0), p1), delta));
                    n[2] = vbsl_s16(on, sample(add(p1, lim(d, half))), p1);
                }
            }
            if !no_q {
                n[4] = vbsl_s16(on, sample(vsub_s16(q0, delta)), q0);
                if dq0 + dq3 < side {
                    let d = vshr_n_s16::<1>(vsub_s16(vsub_s16(vrhadd_s16(q2, q0), q1), delta));
                    n[5] = vbsl_s16(on, sample(add(q1, lim(d, half))), q1);
                }
            }
            near = true;
        }
        if VERTICAL {
            let (a, b) = (transpose4([n[0], n[1], n[2], n[3]]), transpose4([n[4], n[5], n[6], n[7]]));
            for l in 0..4 {
                P::store8(at(l, 0), vcombine_s16(a[l], b[l]));
            }
        } else {
            for k in if near { 2..6 } else { 1..7 } {
                P::store4(at(0, k), n[k]);
            }
        }
    }
}
