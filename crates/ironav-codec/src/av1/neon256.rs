//! The AVX2 and SSE operations the vector inverse transforms in `itx` use, for AArch64: the same
//! code then runs on pairs of NEON registers. Only what `itx` needs, under Intel's names.
#![allow(non_camel_case_types)]
use std::arch::aarch64::*;

pub type __m128i = int32x4_t;

#[derive(Clone, Copy)]
pub struct __m256i(int32x4_t, int32x4_t);

/// Lane-wise operations on both halves, `name(args) = neon operation`.
macro_rules! lanes {
    ($($name:ident($($a:ident),*) = $op:expr;)*) => {$(
        #[inline(always)]
        pub unsafe fn $name($($a: __m256i),*) -> __m256i {
            #[allow(clippy::redundant_closure_call)]
            __m256i($op($($a.0),*), $op($($a.1),*))
        }
    )*};
}

/// The bits of `v` as 64-bit lanes, and back.
#[inline(always)]
unsafe fn wide(v: int32x4_t) -> int64x2_t {
    vreinterpretq_s64_s32(v)
}

#[inline(always)]
unsafe fn narrow(v: int64x2_t) -> int32x4_t {
    vreinterpretq_s32_s64(v)
}

lanes! {
    _mm256_add_epi32(a, b) = vaddq_s32;
    _mm256_sub_epi32(a, b) = vsubq_s32;
    _mm256_mullo_epi32(a, b) = vmulq_s32;
    _mm256_min_epi32(a, b) = vminq_s32;
    _mm256_max_epi32(a, b) = vmaxq_s32;
    _mm256_or_si256(a, b) = vorrq_s32;
    _mm256_unpacklo_epi32(a, b) = vzip1q_s32;
    _mm256_unpackhi_epi32(a, b) = vzip2q_s32;
    _mm256_unpacklo_epi64(a, b) = |a, b| narrow(vzip1q_s64(wide(a), wide(b)));
    _mm256_unpackhi_epi64(a, b) = |a, b| narrow(vzip2q_s64(wide(a), wide(b)));
}

/// `(in0 * w0 + in1 * w1 + 2048) >> 12`
#[inline(always)]
pub unsafe fn butterfly(w0: i32, in0: __m256i, w1: i32, in1: __m256i) -> __m256i {
    let f = |a, b| vrshrq_n_s32::<12>(vmlaq_n_s32(vmulq_n_s32(a, w0), b, w1));
    __m256i(f(in0.0, in1.0), f(in0.1, in1.1))
}

#[inline(always)]
pub unsafe fn _mm256_set1_epi32(v: i32) -> __m256i {
    __m256i(vdupq_n_s32(v), vdupq_n_s32(v))
}

#[inline(always)]
pub unsafe fn _mm256_setzero_si256() -> __m256i {
    _mm256_set1_epi32(0)
}

#[inline(always)]
pub unsafe fn _mm256_srai_epi32(v: __m256i, n: i32) -> __m256i {
    _mm256_slli_epi32(v, -n)
}

/// `n` may be negative, to shift right.
#[inline(always)]
pub unsafe fn _mm256_slli_epi32(v: __m256i, n: i32) -> __m256i {
    let n = vdupq_n_s32(n);
    __m256i(vshlq_s32(v.0, n), vshlq_s32(v.1, n))
}

/// Halves of `a` and `b`: the two low ones (`0x20`) or the two high ones (`0x31`).
#[inline(always)]
pub unsafe fn _mm256_permute2x128_si256<const H: i32>(a: __m256i, b: __m256i) -> __m256i {
    const { assert!(H == 0x20 || H == 0x31) };
    if H == 0x20 {
        __m256i(a.0, b.0)
    } else {
        __m256i(a.1, b.1)
    }
}

/// 1 if `a & b` is zero. `itx` only passes the same value twice.
#[inline(always)]
pub unsafe fn _mm256_testz_si256(a: __m256i, b: __m256i) -> i32 {
    let v = vorrq_s32(vandq_s32(a.0, b.0), vandq_s32(a.1, b.1));
    (vmaxvq_u32(vreinterpretq_u32_s32(v)) == 0) as i32
}

/// The upper half, undefined on x86, is zero.
#[inline(always)]
pub unsafe fn _mm256_castsi128_si256(v: __m128i) -> __m256i {
    __m256i(v, vdupq_n_s32(0))
}

#[inline(always)]
pub unsafe fn _mm256_castsi256_si128(v: __m256i) -> __m128i {
    v.0
}

#[inline(always)]
pub unsafe fn _mm256_loadu_si256(p: *const __m256i) -> __m256i {
    __m256i(vld1q_s32(p.cast()), vld1q_s32(p.cast::<i32>().add(4)))
}

#[inline(always)]
pub unsafe fn _mm256_storeu_si256(p: *mut __m256i, v: __m256i) {
    vst1q_s32(p.cast(), v.0);
    vst1q_s32(p.cast::<i32>().add(4), v.1);
}

#[inline(always)]
pub unsafe fn _mm_loadu_si128(p: *const __m128i) -> __m128i {
    vld1q_s32(p.cast())
}

/// Adds residuals to eight pixels, or the first four of them if not `EIGHT`.
///
/// # Safety
/// The pixels must be readable and writable.
#[inline(always)]
pub unsafe fn add_to_u8<const EIGHT: bool>(p: *mut u8, res: __m256i) {
    let res = vcombine_s16(vqmovn_s32(res.0), vqmovn_s32(res.1));
    let cur = if EIGHT { vld1_u8(p) } else { vreinterpret_u8_u32(vdup_n_u32(p.cast::<u32>().read_unaligned())) };
    let sum = vqmovun_s16(vqaddq_s16(vreinterpretq_s16_u16(vmovl_u8(cur)), res));
    if EIGHT {
        vst1_u8(p, sum);
    } else {
        p.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(sum)));
    }
}

/// As `add_to_u8`, for samples up to `max`.
///
/// # Safety
/// The samples must be readable and writable.
#[inline(always)]
pub unsafe fn add_to_u16<const EIGHT: bool>(p: *mut u16, res: __m256i, max: i32) {
    let max = vdupq_n_u16(max as u16);
    let cur = if EIGHT { vld1q_u16(p) } else { vcombine_u16(vld1_u16(p), vdup_n_u16(0)) };
    let lo = vqmovun_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(cur))), res.0));
    let hi = vqmovun_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(cur))), res.1));
    let sum = vminq_u16(vcombine_u16(lo, hi), max);
    if EIGHT {
        vst1q_u16(p, sum);
    } else {
        vst1_u16(p, vget_low_u16(sum));
    }
}

#[inline(always)]
pub unsafe fn _mm_storeu_si128(p: *mut __m128i, v: __m128i) {
    vst1q_s32(p.cast(), v);
}
