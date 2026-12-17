//! FLAC encoder. Per block it tries constant / verbatim / fixed (orders 0-4) / LPC subframes,
//! picks the cheapest Rice partitioning for each, and for stereo chooses the best of
//! left-right, left-side, side-right and mid-side. Sizes are estimated with the standard
//! Rice cost model and the winner is then written exactly.

use super::bits::BitWriter;
use super::crc::{crc16, crc8};
use super::header::write_utf8_number;
use ironav_core::{Encoder, Error, Frame, Packet, Result};
use std::cell::RefCell;
use std::sync::Mutex;

const BLOCK_SIZE: usize = 4096;
const MAX_LPC_ORDER: usize = 12;
const MAX_PARTITION_ORDER: u32 = 8;
const MAX_PARTITIONS: usize = 1 << MAX_PARTITION_ORDER;
const LPC_PRECISION: u32 = 15;

struct Plan {
    method: u32,
    porder: u32,
    params: [u8; MAX_PARTITIONS],
    bits: u64,
}

enum Kind {
    Constant(i32),
    Verbatim,
    Fixed(usize),
    Lpc { order: usize, shift: u32, coefs: [i32; MAX_LPC_ORDER] },
}

struct SubMeta {
    bits: u64,
    kind: Kind,
    plan: Option<Plan>,
}

struct ChannelScratch {
    best_res: Vec<i32>,
    cand_res: Vec<i32>,
    sub: SubMeta,
}

impl ChannelScratch {
    fn new() -> Self {
        Self {
            best_res: Vec::with_capacity(BLOCK_SIZE),
            cand_res: Vec::with_capacity(BLOCK_SIZE),
            sub: SubMeta { bits: u64::MAX, kind: Kind::Verbatim, plan: None },
        }
    }
}

struct BlockScratch {
    side: Vec<i32>,
    mid: Vec<i32>,
    window_buf: Vec<f64>,
    ch: Vec<ChannelScratch>,
}

impl BlockScratch {
    fn new() -> Self {
        Self {
            side: Vec::with_capacity(BLOCK_SIZE),
            mid: Vec::with_capacity(BLOCK_SIZE),
            window_buf: Vec::with_capacity(BLOCK_SIZE),
            ch: Vec::new(),
        }
    }

    fn ensure_channels(&mut self, n: usize) {
        if self.ch.len() < n {
            self.ch.resize_with(n, ChannelScratch::new);
        }
    }
}

#[inline]
fn zigzag(v: i32) -> u64 {
    let x = v as i64;
    ((x << 1) ^ (x >> 63)) as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn zigzag_sum_avx2(res: &[i32]) -> u64 {
    use std::arch::x86_64::*;

    let n = res.len();
    let ptr = res.as_ptr();
    let zero = _mm256_setzero_si256();
    let mut abs_sum = _mm256_setzero_si256();
    let mut neg_cnt = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let a = _mm256_abs_epi32(v);
        let s = _mm256_srli_epi32::<31>(v);
        // Zero-extend u32 abs values to u64 and accumulate.
        abs_sum = _mm256_add_epi64(abs_sum, _mm256_unpacklo_epi32(a, zero));
        abs_sum = _mm256_add_epi64(abs_sum, _mm256_unpackhi_epi32(a, zero));
        neg_cnt = _mm256_add_epi32(neg_cnt, s);
        i += 8;
    }
    let mut abs_lanes = [0u64; 4];
    let mut neg_lanes = [0u32; 8];
    unsafe {
        _mm256_storeu_si256(abs_lanes.as_mut_ptr().cast(), abs_sum);
        _mm256_storeu_si256(neg_lanes.as_mut_ptr().cast(), neg_cnt);
    }
    let total_abs = abs_lanes[0] + abs_lanes[1] + abs_lanes[2] + abs_lanes[3];
    let total_neg: u64 = neg_lanes.iter().map(|&x| x as u64).sum();
    let mut sum = total_abs * 2 - total_neg;
    for &v in &res[i..] {
        sum += zigzag(v);
    }
    sum
}

#[inline]
fn zigzag_sum(res: &[i32], avx2: bool) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if avx2 && res.len() >= 16 {
        // SAFETY: `avx2` was verified by the caller.
        return unsafe { zigzag_sum_avx2(res) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    let mut s = 0u64;
    for &v in res {
        s += zigzag(v);
    }
    s
}

#[inline]
fn best_k_with_avg(sum: u64, n: usize, avg: u64) -> (u32, u64) {
    let cost = |k: u32| n as u64 * (k as u64 + 1) + (sum >> k);
    let mut k = avg.checked_ilog2().unwrap_or(0).min(30);
    while k > 0 && cost(k - 1) <= cost(k) {
        k -= 1;
    }
    while k < 30 && cost(k + 1) < cost(k) {
        k += 1;
    }
    (k, cost(k))
}

/// Best Rice parameter and estimated cost for `n` values whose zigzag sum is `sum`.
#[inline]
fn best_k(sum: u64, n: usize) -> (u32, u64) {
    if n == 0 {
        return (0, 0);
    }
    best_k_with_avg(sum, n, sum / n as u64)
}

/// Shift-only Rice parameter selection when `n == 1 << shift` (eliminates 64-bit hardware DIV).
#[inline]
fn best_k_pow2(sum: u64, n: usize, shift: u32) -> (u32, u64) {
    best_k_with_avg(sum, n, sum >> shift)
}

/// Choose the partition order and Rice parameters for residuals `res` (which follow `order`
/// warm-up samples in a block of `n` samples).
fn plan_residual(res: &[i32], n: usize, order: usize, avx2: bool) -> Plan {
    let mut max_p = 0u32;
    while max_p < MAX_PARTITION_ORDER && n.is_multiple_of(1 << (max_p + 1)) && (n >> (max_p + 1)) >= 8.max(order) {
        max_p += 1;
    }
    let parts = 1usize << max_p;
    let psize = n >> max_p;
    let mut level = [(0u64, 0usize); MAX_PARTITIONS];
    for (j, slot) in level.iter_mut().take(parts).enumerate() {
        let lo = (j * psize).saturating_sub(order);
        let hi = ((j + 1) * psize).saturating_sub(order);
        *slot = (zigzag_sum(&res[lo..hi], avx2), hi - lo);
    }
    let mut best_bits = u64::MAX;
    let mut best_p = 0u32;
    let mut best_params = [0u8; MAX_PARTITIONS];
    let mut cur_params = [0u8; MAX_PARTITIONS];
    let mut cur_parts = parts;
    let mut cur_psize = psize;
    for p in (0..=max_p).rev() {
        let mut bits = 6u64;
        if cur_psize.is_power_of_two() {
            let shift = cur_psize.trailing_zeros();
            let (k0, c0) = best_k(level[0].0, level[0].1);
            cur_params[0] = k0 as u8;
            bits += 4 + c0;
            for j in 1..cur_parts {
                let (k, c) = best_k_pow2(level[j].0, cur_psize, shift);
                cur_params[j] = k as u8;
                bits += 4 + c;
            }
        } else {
            for j in 0..cur_parts {
                let (k, c) = best_k(level[j].0, level[j].1);
                cur_params[j] = k as u8;
                bits += 4 + c;
            }
        }
        if bits < best_bits {
            best_bits = bits;
            best_p = p;
            best_params[..cur_parts].copy_from_slice(&cur_params[..cur_parts]);
        }
        if p > 0 {
            cur_parts >>= 1;
            cur_psize <<= 1;
            for j in 0..cur_parts {
                level[j] = (level[2 * j].0 + level[2 * j + 1].0, level[2 * j].1 + level[2 * j + 1].1);
            }
        }
    }
    let count = 1usize << best_p;
    let method = if best_params[..count].iter().any(|&k| k > 14) { 1 } else { 0 };
    Plan { method, porder: best_p, params: best_params, bits: best_bits }
}

fn fixed_residual_into(s: &[i32], order: usize, out: &mut Vec<i32>) {
    let n = s.len();
    out.clear();
    out.reserve(n.saturating_sub(order));
    match order {
        0 => out.extend_from_slice(s),
        1 => {
            for i in 1..n {
                out.push(s[i] - s[i - 1]);
            }
        }
        2 => {
            for i in 2..n {
                out.push(s[i] - (2 * s[i - 1] - s[i - 2]));
            }
        }
        3 => {
            for i in 3..n {
                out.push(s[i] - (3 * s[i - 1] - 3 * s[i - 2] + s[i - 3]));
            }
        }
        _ => {
            for i in 4..n {
                out.push(s[i] - (4 * s[i - 1] - 6 * s[i - 2] + 4 * s[i - 3] - s[i - 4]));
            }
        }
    }
}

/// Zigzag sums of the fixed-order residuals of every order 0..=4, from one pass of repeated
/// differencing. All orders cover samples 4.. so that the sums are comparable.
fn fixed_zigzag_sums(s: &[i32]) -> [u64; 5] {
    let mut sums = [0u64; 5];
    let (mut d1p, mut d2p, mut d3p) = (0i32, 0i32, 0i32);
    for i in 1..s.len() {
        let d1 = s[i] - s[i - 1];
        let d2 = d1 - d1p;
        let d3 = d2 - d2p;
        let d4 = d3 - d3p;
        if i >= 4 {
            sums[0] += zigzag(s[i]);
            sums[1] += zigzag(d1);
            sums[2] += zigzag(d2);
            sums[3] += zigzag(d3);
            sums[4] += zigzag(d4);
        }
        (d1p, d2p, d3p) = (d1, d2, d3);
    }
    sums
}

#[inline]
fn rough_bits(sum: u64, n: usize) -> u64 {
    best_k(sum, n).1
}

/// Tukey (0.5) window for blocks of `n` samples (a cosine per sample, so worth computing once).
fn tukey(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            if t < 0.25 {
                0.5 - 0.5 * (4.0 * std::f64::consts::PI * t).cos()
            } else if t > 0.75 {
                0.5 - 0.5 * (4.0 * std::f64::consts::PI * (1.0 - t)).cos()
            } else {
                1.0
            }
        })
        .collect()
}

fn with_window<R>(n: usize, f: impl FnOnce(&[f64]) -> R) -> R {
    static FULL: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    if n == BLOCK_SIZE {
        f(FULL.get_or_init(|| tukey(BLOCK_SIZE)))
    } else {
        f(&tukey(n))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_window_avx2(s: &[i32], w: &[f64], xs: &mut [f64]) {
    use std::arch::x86_64::*;

    let n = s.len();
    let sp = s.as_ptr();
    let wp = w.as_ptr();
    let dp = xs.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let vi = _mm_loadu_si128(sp.add(i).cast());
            let vf = _mm256_cvtepi32_pd(vi);
            let vw = _mm256_loadu_pd(wp.add(i));
            _mm256_storeu_pd(dp.add(i), _mm256_mul_pd(vf, vw));
        }
        i += 4;
    }
    while i < n {
        xs[i] = s[i] as f64 * w[i];
        i += 1;
    }
}

fn dot_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..4 {
            acc[l] += x[l] * y[l];
        }
    }
    let tail: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// Compute autocorrelation lags `0..=max_order` using AVX2+FMA in 2 passes (lags 0..7 and 7..=12),
/// halving memory passes over the 32 KiB windowed buffer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn autocorr_avx2_fma(x: &[f64], max_order: usize, r: &mut [f64; MAX_LPC_ORDER + 1]) {
    use std::arch::x86_64::*;

    let n = x.len();
    let ptr = x.as_ptr();
    let hsum = |v: __m256d| -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum2 = _mm_add_pd(lo, hi);
        let shuf = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
    };

    if max_order == MAX_LPC_ORDER && n >= 64 {
        // Pass 1: lags 0..7 (7 accumulators, zero spills).
        let end1 = n - 6;
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        let mut a2 = _mm256_setzero_pd();
        let mut a3 = _mm256_setzero_pd();
        let mut a4 = _mm256_setzero_pd();
        let mut a5 = _mm256_setzero_pd();
        let mut a6 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 4 <= end1 {
            // SAFETY: `i + 6 + 4 <= n`.
            unsafe {
                let xv = _mm256_loadu_pd(ptr.add(i));
                a0 = _mm256_fmadd_pd(xv, xv, a0);
                a1 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + 1)), a1);
                a2 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + 2)), a2);
                a3 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + 3)), a3);
                a4 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + 4)), a4);
                a5 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + 5)), a5);
                a6 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + 6)), a6);
            }
            i += 4;
        }
        let accs1 = [hsum(a0), hsum(a1), hsum(a2), hsum(a3), hsum(a4), hsum(a5), hsum(a6)];
        for (lag, &init) in accs1.iter().enumerate() {
            let mut s = init;
            for k in i..n - lag {
                s += x[k] * x[k + lag];
            }
            r[lag] = s;
        }

        // Pass 2: lags 7..=12 (6 accumulators, zero spills).
        let end2 = n - 12;
        let mut b0 = _mm256_setzero_pd();
        let mut b1 = _mm256_setzero_pd();
        let mut b2 = _mm256_setzero_pd();
        let mut b3 = _mm256_setzero_pd();
        let mut b4 = _mm256_setzero_pd();
        let mut b5 = _mm256_setzero_pd();
        let mut j = 0usize;
        while j + 4 <= end2 {
            // SAFETY: `j + 12 + 4 <= n`.
            unsafe {
                let xv = _mm256_loadu_pd(ptr.add(j));
                b0 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(j + 7)), b0);
                b1 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(j + 8)), b1);
                b2 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(j + 9)), b2);
                b3 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(j + 10)), b3);
                b4 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(j + 11)), b4);
                b5 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(j + 12)), b5);
            }
            j += 4;
        }
        let accs2 = [hsum(b0), hsum(b1), hsum(b2), hsum(b3), hsum(b4), hsum(b5)];
        for (idx, &init) in accs2.iter().enumerate() {
            let lag = 7 + idx;
            let mut s = init;
            for k in j..n - lag {
                s += x[k] * x[k + lag];
            }
            r[lag] = s;
        }
        return;
    }

    let mut lag = 0usize;
    while lag + 4 <= max_order + 1 {
        let end = n - (lag + 3);
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        let mut a2 = _mm256_setzero_pd();
        let mut a3 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 4 <= end {
            // SAFETY: `i + lag + 3 + 4 <= n`.
            unsafe {
                let xv = _mm256_loadu_pd(ptr.add(i));
                a0 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + lag)), a0);
                a1 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + lag + 1)), a1);
                a2 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + lag + 2)), a2);
                a3 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(ptr.add(i + lag + 3)), a3);
            }
            i += 4;
        }
        let mut s0 = hsum(a0);
        let mut s1 = hsum(a1);
        let mut s2 = hsum(a2);
        let mut s3 = hsum(a3);
        for k in i..n - lag {
            s0 += x[k] * x[k + lag];
        }
        for k in i..n - (lag + 1) {
            s1 += x[k] * x[k + lag + 1];
        }
        for k in i..n - (lag + 2) {
            s2 += x[k] * x[k + lag + 2];
        }
        for k in i..n - (lag + 3) {
            s3 += x[k] * x[k + lag + 3];
        }
        r[lag] = s0;
        r[lag + 1] = s1;
        r[lag + 2] = s2;
        r[lag + 3] = s3;
        lag += 4;
    }
    while lag <= max_order {
        let end = n - lag;
        let mut acc = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 4 <= end {
            unsafe {
                acc = _mm256_fmadd_pd(_mm256_loadu_pd(ptr.add(i)), _mm256_loadu_pd(ptr.add(i + lag)), acc);
            }
            i += 4;
        }
        let mut s = hsum(acc);
        for k in i..end {
            s += x[k] * x[k + lag];
        }
        r[lag] = s;
        lag += 1;
    }
}

/// Levinson-Durbin on a Tukey-windowed autocorrelation; returns coefficients for each order 1..=max.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn lpc_coefficients(
    s: &[i32],
    max_order: usize,
    xs: &mut Vec<f64>,
    avx2: bool,
    fma: bool,
) -> Option<([[f64; MAX_LPC_ORDER]; MAX_LPC_ORDER], [f64; MAX_LPC_ORDER], usize)> {
    let n = s.len();
    xs.resize(n, 0.0);
    with_window(n, |w| {
        #[cfg(target_arch = "x86_64")]
        if avx2 && n >= 16 {
            // SAFETY: `avx2` verified by caller; `s.len() == w.len() == xs.len()`.
            unsafe { apply_window_avx2(s, w, xs) };
            return;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = avx2;
        for ((dst, &v), &win) in xs.iter_mut().zip(s).zip(w) {
            *dst = v as f64 * win;
        }
    });
    let mut r = [0f64; MAX_LPC_ORDER + 1];
    #[cfg(target_arch = "x86_64")]
    if n >= 64 && avx2 && fma {
        // SAFETY: AVX2 and FMA verified by caller; `max_order <= MAX_LPC_ORDER`.
        unsafe { autocorr_avx2_fma(xs, max_order, &mut r) };
    } else {
        for (lag, slot) in r.iter_mut().take(max_order + 1).enumerate() {
            *slot = dot_scalar(&xs[lag..], &xs[..n - lag]);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = fma;
        for (lag, slot) in r.iter_mut().take(max_order + 1).enumerate() {
            *slot = dot_scalar(&xs[lag..], &xs[..n - lag]);
        }
    }
    if r[0] <= 0.0 {
        return None;
    }
    r[0] *= 1.0 + 1e-9;
    let mut a = [0f64; MAX_LPC_ORDER];
    let mut prev = [0f64; MAX_LPC_ORDER];
    let mut err = r[0];
    let mut all_coefs = [[0f64; MAX_LPC_ORDER]; MAX_LPC_ORDER];
    let mut all_err = [0f64; MAX_LPC_ORDER];
    let mut count = 0usize;
    for i in 0..max_order {
        let mut acc = r[i + 1];
        for j in 0..i {
            acc -= a[j] * r[i - j];
        }
        let k = acc / err;
        prev[..i].copy_from_slice(&a[..i]);
        for j in 0..i {
            a[j] = prev[j] - k * prev[i - 1 - j];
        }
        a[i] = k;
        err *= 1.0 - k * k;
        if !(err > 0.0) || !k.is_finite() {
            break;
        }
        all_coefs[count][..=i].copy_from_slice(&a[..=i]);
        all_err[count] = err;
        count += 1;
    }
    (count > 0).then_some((all_coefs, all_err, count))
}

fn quantize(coefs: &[f64]) -> Option<([i32; MAX_LPC_ORDER], u32)> {
    let cmax = coefs.iter().fold(0f64, |m, c| m.max(c.abs()));
    if cmax <= 0.0 || !cmax.is_finite() {
        return None;
    }
    let shift = ((LPC_PRECISION as i32 - 1) - cmax.log2().ceil() as i32).clamp(0, 15) as u32;
    let limit = (1i64 << (LPC_PRECISION - 1)) - 1;
    let scale = (1i64 << shift) as f64;
    let mut err = 0f64;
    let mut q = [0i32; MAX_LPC_ORDER];
    for (slot, &c) in q.iter_mut().zip(coefs) {
        let v = c * scale + err;
        let qi = (v.round() as i64).clamp(-limit - 1, limit);
        err = v - qi as f64;
        *slot = qi as i32;
    }
    Some((q, shift))
}

/// Vectorized 8-wide LPC residual using AVX2 `vpmuldq` (exact 64-bit signed accumulation +
/// bias-shifted arithmetic right shift, bit-for-bit identical to scalar `s[i] - (sum >> shift)`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lpc_residual_avx2(s: &[i32], coefs: &[i32], shift: u32, out: &mut Vec<i32>) {
    use std::arch::x86_64::*;

    let n = s.len();
    let order = coefs.len();
    let out_len = n - order;
    out.clear();
    out.reserve(out_len);

    let sp = s.as_ptr();
    let dp = out.as_mut_ptr();
    let bias = _mm256_set1_epi64x(1i64 << 62);
    let unbias = _mm256_set1_epi64x(1i64 << (62 - shift));
    let vshift = _mm_cvtsi32_si128(shift as i32);

    let mut vc = [_mm256_setzero_si256(); MAX_LPC_ORDER];
    for (slot, &c) in vc.iter_mut().zip(coefs) {
        *slot = _mm256_set1_epi64x(c as i64);
    }

    let mut i = order;
    while i + 8 <= n {
        let mut sum_even = bias;
        let mut sum_odd = bias;
        for (j, &cvec) in vc.iter().take(order).enumerate() {
            // SAFETY: `i >= order`, `j < order` -> `i - 1 - j >= 0` and `i - 1 - j + 8 < n`.
            let v = unsafe { _mm256_loadu_si256(sp.add(i - 1 - j).cast()) };
            let v_odd = _mm256_srli_epi64::<32>(v);
            sum_even = _mm256_add_epi64(sum_even, _mm256_mul_epi32(v, cvec));
            sum_odd = _mm256_add_epi64(sum_odd, _mm256_mul_epi32(v_odd, cvec));
        }
        let pe = _mm256_sub_epi64(_mm256_srl_epi64(sum_even, vshift), unbias);
        let po = _mm256_sub_epi64(_mm256_srl_epi64(sum_odd, vshift), unbias);
        let pred = _mm256_blend_epi32::<0xAA>(pe, _mm256_slli_epi64::<32>(po));
        // SAFETY: `i + 8 <= n` and `i - order + 8 <= out.capacity()`.
        unsafe {
            let cur = _mm256_loadu_si256(sp.add(i).cast());
            _mm256_storeu_si256(dp.add(i - order).cast(), _mm256_sub_epi32(cur, pred));
        }
        i += 8;
    }
    // SAFETY: `i - order` elements initialized above.
    unsafe { out.set_len(i - order) };
    while i < n {
        let mut sum = 0i64;
        for (j, &c) in coefs.iter().enumerate() {
            sum += c as i64 * s[i - 1 - j] as i64;
        }
        out.push((s[i] as i64 - (sum >> shift)) as i32);
        i += 1;
    }
}

/// Compute LPC residual into `out`. Returns `false` if any residual overflows signed 32-bit
/// (FLAC RFC 9639 forbids residuals outside signed 32-bit, so the caller safely skips this candidate).
fn lpc_residual_into(s: &[i32], coefs: &[i32], shift: u32, bps: u32, avx2: bool, out: &mut Vec<i32>) -> bool {
    let n = s.len();
    let order = coefs.len();
    let max_sig = 1i64 << (bps - 1);
    let c_sum: i64 = coefs.iter().map(|&c| (c as i64).abs()).sum();
    let max_pred = (c_sum * max_sig) >> shift;
    let guaranteed_i32 = max_pred + max_sig <= i32::MAX as i64;

    #[cfg(target_arch = "x86_64")]
    if guaranteed_i32 && avx2 && order <= MAX_LPC_ORDER && n >= order + 8 {
        // SAFETY: AVX2 verified by caller; `guaranteed_i32` guarantees no i32 overflow or 62-bit bias wrap.
        unsafe { lpc_residual_avx2(s, coefs, shift, out) };
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;

    out.clear();
    out.reserve(n - order);
    if guaranteed_i32 {
        macro_rules! res_order {
            ($ord:expr, [$($j:expr),*]) => {{
                for i in $ord..n {
                    let mut sum = 0i64;
                    $(sum += coefs[$j] as i64 * s[i - 1 - $j] as i64;)*
                    out.push((s[i] as i64 - (sum >> shift)) as i32);
                }
            }};
        }
        match order {
            1 => res_order!(1, [0]),
            2 => res_order!(2, [0, 1]),
            3 => res_order!(3, [0, 1, 2]),
            4 => res_order!(4, [0, 1, 2, 3]),
            5 => res_order!(5, [0, 1, 2, 3, 4]),
            6 => res_order!(6, [0, 1, 2, 3, 4, 5]),
            7 => res_order!(7, [0, 1, 2, 3, 4, 5, 6]),
            8 => res_order!(8, [0, 1, 2, 3, 4, 5, 6, 7]),
            9 => res_order!(9, [0, 1, 2, 3, 4, 5, 6, 7, 8]),
            10 => res_order!(10, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            11 => res_order!(11, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
            12 => res_order!(12, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            _ => {
                for i in order..n {
                    let mut sum = 0i64;
                    for (j, &c) in coefs.iter().enumerate() {
                        sum += c as i64 * s[i - 1 - j] as i64;
                    }
                    out.push((s[i] as i64 - (sum >> shift)) as i32);
                }
            }
        }
        return true;
    }

    for i in order..n {
        let mut sum = 0i64;
        for (j, &c) in coefs.iter().enumerate() {
            sum += c as i64 * s[i - 1 - j] as i64;
        }
        let r = s[i] as i64 - (sum >> shift);
        if r < i32::MIN as i64 || r > i32::MAX as i64 {
            return false;
        }
        out.push(r as i32);
    }
    true
}

fn analyze_into(s: &[i32], bps: u32, cs: &mut ChannelScratch, win_buf: &mut Vec<f64>, avx2: bool, fma: bool) {
    let n = s.len();
    if s.iter().all(|&v| v == s[0]) {
        cs.sub = SubMeta { bits: 8 + bps as u64, kind: Kind::Constant(s[0]), plan: None };
        return;
    }
    cs.sub = SubMeta { bits: 8 + n as u64 * bps as u64, kind: Kind::Verbatim, plan: None };

    let fixed_best = (n > 4).then(|| fixed_zigzag_sums(s)).and_then(|sums| {
        (0..=4usize)
            .map(|order| (order, order as u64 * bps as u64 + rough_bits(sums[order], n - 4)))
            .min_by_key(|&(_, bits)| bits)
    });
    if let Some((order, _)) = fixed_best {
        fixed_residual_into(s, order, &mut cs.cand_res);
        let plan = plan_residual(&cs.cand_res, n, order, avx2);
        let bits = 8 + order as u64 * bps as u64 + plan.bits;
        if bits < cs.sub.bits {
            std::mem::swap(&mut cs.best_res, &mut cs.cand_res);
            cs.sub = SubMeta { bits, kind: Kind::Fixed(order), plan: Some(plan) };
        }
    }

    if n >= 64 {
        if let Some((all_coefs, all_err, count)) = lpc_coefficients(s, MAX_LPC_ORDER.min(n / 4), win_buf, avx2, fma) {
            let scale = 0.5 / n as f64;
            let est = |order: usize, err: f64| {
                let per_sample = if err > 0.0 { (0.5 * (err * scale).log2()).max(0.0) } else { 0.0 };
                per_sample * (n - order) as f64 + (order as u32 * (LPC_PRECISION + bps)) as f64
            };
            let order = (1..=count)
                .min_by(|&x, &y| est(x, all_err[x - 1]).total_cmp(&est(y, all_err[y - 1])))
                .expect("non-empty");
            if let Some((coefs, shift)) = quantize(&all_coefs[order - 1][..order]) {
                if lpc_residual_into(s, &coefs[..order], shift, bps, avx2, &mut cs.cand_res) {
                    let plan = plan_residual(&cs.cand_res, n, order, avx2);
                    let bits = 8 + order as u64 * bps as u64 + 4 + 5 + order as u64 * LPC_PRECISION as u64 + plan.bits;
                    if bits < cs.sub.bits {
                        std::mem::swap(&mut cs.best_res, &mut cs.cand_res);
                        cs.sub = SubMeta { bits, kind: Kind::Lpc { order, shift, coefs }, plan: Some(plan) };
                    }
                }
            }
        }
    }
}

fn write_subframe(w: &mut BitWriter, s: &[i32], cs: &ChannelScratch, bps: u32) {
    w.write(0, 1);
    match &cs.sub.kind {
        Kind::Constant(v) => {
            w.write(0, 7);
            w.write_signed(*v as i64, bps);
        }
        Kind::Verbatim => {
            w.write(1 << 1, 7);
            for &v in s {
                w.write_signed(v as i64, bps);
            }
        }
        Kind::Fixed(order) => {
            w.write((8 + *order as u64) << 1, 7);
            for &v in &s[..*order] {
                w.write_signed(v as i64, bps);
            }
            write_residual(w, cs);
        }
        Kind::Lpc { order, shift, coefs } => {
            w.write((31 + *order as u64) << 1, 7);
            for &v in &s[..*order] {
                w.write_signed(v as i64, bps);
            }
            w.write(LPC_PRECISION as u64 - 1, 4);
            w.write(*shift as u64, 5);
            for &c in &coefs[..*order] {
                w.write_signed(c as i64, LPC_PRECISION);
            }
            write_residual(w, cs);
        }
    }
}

fn write_residual(w: &mut BitWriter, cs: &ChannelScratch) {
    let plan = cs.sub.plan.as_ref().expect("predicted subframes have a plan");
    let param_bits = 4 + plan.method;
    w.write(plan.method as u64, 2);
    w.write(plan.porder as u64, 4);
    let parts = 1usize << plan.porder;
    let order = match &cs.sub.kind {
        Kind::Fixed(o) => *o,
        Kind::Lpc { order, .. } => *order,
        _ => 0,
    };
    let n = cs.best_res.len() + order;
    let psize = n >> plan.porder;
    let mut idx = 0;
    for p in 0..parts {
        let count = if p == 0 { psize - order } else { psize };
        let k = plan.params[p] as u32;
        w.write(k as u64, param_bits);
        w.write_rice_partition_i32(&cs.best_res[idx..idx + count], k);
        idx += count;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compute_side_mid_avx2(l: &[i32], r: &[i32], side: &mut Vec<i32>, mid: &mut Vec<i32>) {
    use std::arch::x86_64::*;

    let n = l.len();
    side.clear();
    mid.clear();
    side.reserve(n);
    mid.reserve(n);
    let lp = l.as_ptr();
    let rp = r.as_ptr();
    let sp = side.as_mut_ptr();
    let mp = mid.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, `side` and `mid` reserved for `n`.
        unsafe {
            let vl = _mm256_loadu_si256(lp.add(i).cast());
            let vr = _mm256_loadu_si256(rp.add(i).cast());
            _mm256_storeu_si256(sp.add(i).cast(), _mm256_sub_epi32(vl, vr));
            _mm256_storeu_si256(mp.add(i).cast(), _mm256_srai_epi32::<1>(_mm256_add_epi32(vl, vr)));
        }
        i += 8;
    }
    // SAFETY: `i` elements initialized above.
    unsafe {
        side.set_len(i);
        mid.set_len(i);
    }
    while i < n {
        side.push(l[i] - r[i]);
        mid.push((l[i] + r[i]) >> 1);
        i += 1;
    }
}

fn block_size_code(n: usize) -> (u8, [u8; 2], usize) {
    match n {
        192 => (1, [0; 2], 0),
        576 => (2, [0; 2], 0),
        1152 => (3, [0; 2], 0),
        2304 => (4, [0; 2], 0),
        4608 => (5, [0; 2], 0),
        256 => (8, [0; 2], 0),
        512 => (9, [0; 2], 0),
        1024 => (10, [0; 2], 0),
        2048 => (11, [0; 2], 0),
        4096 => (12, [0; 2], 0),
        8192 => (13, [0; 2], 0),
        16384 => (14, [0; 2], 0),
        32768 => (15, [0; 2], 0),
        n if n <= 256 => (6, [(n - 1) as u8, 0], 1),
        n => (7, ((n - 1) as u16).to_be_bytes(), 2),
    }
}

fn sample_rate_code(rate: u32) -> (u8, [u8; 2], usize) {
    match rate {
        88_200 => (1, [0; 2], 0),
        176_400 => (2, [0; 2], 0),
        192_000 => (3, [0; 2], 0),
        8_000 => (4, [0; 2], 0),
        16_000 => (5, [0; 2], 0),
        22_050 => (6, [0; 2], 0),
        24_000 => (7, [0; 2], 0),
        32_000 => (8, [0; 2], 0),
        44_100 => (9, [0; 2], 0),
        48_000 => (10, [0; 2], 0),
        96_000 => (11, [0; 2], 0),
        r if r % 1000 == 0 && r / 1000 <= 255 => (12, [(r / 1000) as u8, 0], 1),
        r if r <= 65_535 => (13, (r as u16).to_be_bytes(), 2),
        r if r % 10 == 0 && r / 10 <= 65_535 => (14, ((r / 10) as u16).to_be_bytes(), 2),
        _ => (0, [0; 2], 0), // defer to STREAMINFO
    }
}

fn sample_size_code(bits: u32) -> u8 {
    match bits {
        8 => 1,
        12 => 2,
        16 => 4,
        20 => 5,
        24 => 6,
        _ => 0,
    }
}

#[derive(Clone, Copy)]
struct Params {
    sample_rate: u32,
    channels: usize,
    bits: u32,
}

/// Encode one block (one FLAC frame) from borrowed channel slices, reusing thread-local scratch.
fn encode_block_slices(p: Params, frame_no: u64, pts: i64, chans: &[&[i32]]) -> Packet {
    std::thread_local! {
        static SCRATCH: RefCell<BlockScratch> = RefCell::new(BlockScratch::new());
    }
    #[cfg(target_arch = "x86_64")]
    let (avx2, fma) = (std::is_x86_feature_detected!("avx2"), std::is_x86_feature_detected!("fma"));
    #[cfg(not(target_arch = "x86_64"))]
    let (avx2, fma) = (false, false);

    let n = chans[0].len();
    let bps = p.bits;

    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;

        let (assignment, picks_len, picks_idx, picks_bps): (u8, usize, [usize; 8], [u32; 8]) = if p.channels == 2 {
            let (l, r) = (chans[0], chans[1]);
            #[cfg(target_arch = "x86_64")]
            if avx2 && n >= 16 {
                // SAFETY: `avx2` checked above; `l.len() == r.len() == n`.
                unsafe { compute_side_mid_avx2(l, r, &mut sc.side, &mut sc.mid) };
            } else {
                sc.side.clear();
                sc.mid.clear();
                sc.side.extend(l.iter().zip(r).map(|(&a, &b)| a - b));
                sc.mid.extend(l.iter().zip(r).map(|(&a, &b)| (a + b) >> 1));
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                sc.side.clear();
                sc.mid.clear();
                sc.side.extend(l.iter().zip(r).map(|(&a, &b)| a - b));
                sc.mid.extend(l.iter().zip(r).map(|(&a, &b)| (a + b) >> 1));
            }
            sc.ensure_channels(4);
            analyze_into(l, bps, &mut sc.ch[0], &mut sc.window_buf, avx2, fma);
            analyze_into(r, bps, &mut sc.ch[1], &mut sc.window_buf, avx2, fma);
            analyze_into(&sc.side, bps + 1, &mut sc.ch[2], &mut sc.window_buf, avx2, fma);
            analyze_into(&sc.mid, bps, &mut sc.ch[3], &mut sc.window_buf, avx2, fma);

            let costs = [
                sc.ch[0].sub.bits + sc.ch[1].sub.bits,
                sc.ch[0].sub.bits + sc.ch[2].sub.bits,
                sc.ch[2].sub.bits + sc.ch[1].sub.bits,
                sc.ch[3].sub.bits + sc.ch[2].sub.bits,
            ];
            let best = (0..4).min_by_key(|&i| costs[i]).unwrap();
            let (code_id, pair, bpair): (u8, [usize; 2], [u32; 2]) = [
                (1, [0, 1], [bps, bps]),
                (8, [0, 2], [bps, bps + 1]),
                (9, [2, 1], [bps + 1, bps]),
                (10, [3, 2], [bps, bps + 1]),
            ][best];
            let mut pi = [0usize; 8];
            let mut pb = [0u32; 8];
            pi[0] = pair[0];
            pi[1] = pair[1];
            pb[0] = bpair[0];
            pb[1] = bpair[1];
            (code_id, 2, pi, pb)
        } else {
            sc.ensure_channels(p.channels);
            let mut pi = [0usize; 8];
            let mut pb = [0u32; 8];
            for c in 0..p.channels {
                analyze_into(chans[c], bps, &mut sc.ch[c], &mut sc.window_buf, avx2, fma);
                pi[c] = c;
                pb[c] = bps;
            }
            (p.channels as u8 - 1, p.channels, pi, pb)
        };

        let est_bits: u64 = (0..picks_len).map(|i| sc.ch[picks_idx[i]].sub.bits).sum();
        let mut frame = Vec::with_capacity((est_bits as usize / 8) + 32);
        let (bs_code, bs_extra, bs_len) = block_size_code(n);
        let (sr_code, sr_extra, sr_len) = sample_rate_code(p.sample_rate);
        frame.extend_from_slice(&[0xFF, 0xF8, bs_code << 4 | sr_code, assignment << 4 | sample_size_code(bps) << 1]);
        write_utf8_number(&mut frame, frame_no);
        frame.extend_from_slice(&bs_extra[..bs_len]);
        frame.extend_from_slice(&sr_extra[..sr_len]);
        frame.push(crc8(&frame));

        let mut w = BitWriter::from_vec(frame);
        for i in 0..picks_len {
            let idx = picks_idx[i];
            let sig: &[i32] = if p.channels == 2 {
                match idx {
                    0 => chans[0],
                    1 => chans[1],
                    2 => &sc.side,
                    _ => &sc.mid,
                }
            } else {
                chans[idx]
            };
            write_subframe(&mut w, sig, &sc.ch[idx], picks_bps[i]);
        }
        w.align();
        let crc = crc16(&w.bytes);
        w.bytes.extend_from_slice(&crc.to_be_bytes());
        Packet { stream: 0, pts, duration: n as i64, data: w.bytes }
    })
}

/// Blocks are independent, so they are encoded in batches across the persistent codec thread pool.
pub struct FlacEncoder {
    params: Params,
    pending: Vec<Vec<i32>>,
    frame_no: u64,
    emitted: i64,
    threads: usize,
}

impl FlacEncoder {
    pub fn new(sample_rate: u32, channels: u16, bits: Option<u8>) -> Result<Self> {
        let bits = bits.unwrap_or(16) as u32;
        if ![8, 12, 16, 20, 24].contains(&bits) {
            return Err(Error::invalid_arg(format!("the FLAC encoder supports 8, 12, 16, 20 or 24 bits per sample, not {bits}")));
        }
        if !(1..=8).contains(&channels) {
            return Err(Error::invalid_arg("FLAC holds 1 to 8 channels"));
        }
        if sample_rate == 0 || sample_rate > 655_350 {
            return Err(Error::invalid_arg("FLAC sample rate must be 1..=655350 Hz"));
        }
        let threads = crate::pool::threads().max(1);
        Ok(Self {
            params: Params { sample_rate, channels: channels as usize, bits },
            pending: vec![Vec::new(); channels as usize],
            frame_no: 0,
            emitted: 0,
            threads,
        })
    }

    /// Directly ingest interleaved 16-bit little-endian PCM bytes into a 16-bit FLAC encoder,
    /// bypassing intermediate `f64` `AudioFrame` conversion and deinterleaving with AVX2.
    pub fn encode_pcm_s16_le(&mut self, bytes: &[u8]) -> Result<Vec<Packet>> {
        if self.params.bits != 16 {
            return Err(Error::invalid_arg("encode_pcm_s16_le requires a 16-bit FLAC encoder"));
        }
        let width = 2 * self.params.channels;
        if !bytes.len().is_multiple_of(width) {
            return Err(Error::invalid_input(format!(
                "PCM packet of {} bytes is not a whole number of {}-channel s16 frames",
                bytes.len(),
                self.params.channels,
            )));
        }
        let frames = bytes.len() / width;
        if self.params.channels == 2 {
            let (left, right) = self.pending.split_at_mut(1);
            #[cfg(target_arch = "x86_64")]
            if frames >= 8 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked above; `bytes.len() == frames * 4`.
                unsafe { deinterleave_s16_stereo_avx2(bytes, &mut left[0], &mut right[0]) };
            } else {
                left[0].reserve(frames);
                right[0].reserve(frames);
                for c in bytes.as_chunks::<4>().0 {
                    left[0].push(i16::from_le_bytes([c[0], c[1]]) as i32);
                    right[0].push(i16::from_le_bytes([c[2], c[3]]) as i32);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                left[0].reserve(frames);
                right[0].reserve(frames);
                for c in bytes.as_chunks::<4>().0 {
                    left[0].push(i16::from_le_bytes([c[0], c[1]]) as i32);
                    right[0].push(i16::from_le_bytes([c[2], c[3]]) as i32);
                }
            }
        } else if self.params.channels == 1 {
            self.pending[0].reserve(frames);
            for c in bytes.as_chunks::<2>().0 {
                self.pending[0].push(i16::from_le_bytes([c[0], c[1]]) as i32);
            }
        } else {
            for ch in &mut self.pending {
                ch.reserve(frames);
            }
            for frame_bytes in bytes.chunks_exact(width) {
                for (c, ch) in self.pending.iter_mut().enumerate() {
                    let b = &frame_bytes[c * 2..c * 2 + 2];
                    ch.push(i16::from_le_bytes([b[0], b[1]]) as i32);
                }
            }
        }
        if self.pending[0].len() >= BLOCK_SIZE * self.threads.max(1) * 4 {
            Ok(self.drain(false))
        } else {
            Ok(Vec::new())
        }
    }

    /// Encode all full blocks waiting (and the short tail too when `all`), in parallel via `crate::pool`.
    fn drain(&mut self, all: bool) -> Vec<Packet> {
        let total = self.pending[0].len();
        let mut blocks: Vec<(usize, usize, u64, i64)> = Vec::with_capacity(total / BLOCK_SIZE + 1);
        let mut pos = 0usize;
        while total - pos >= BLOCK_SIZE || (all && pos < total) {
            let n = (total - pos).min(BLOCK_SIZE);
            blocks.push((pos, n, self.frame_no, self.emitted));
            self.frame_no += 1;
            self.emitted += n as i64;
            pos += n;
        }
        let count = blocks.len();
        if count == 0 {
            return Vec::new();
        }
        let p = self.params;
        let pending = &self.pending;
        let workers = self.threads.min(count);
        let out = if workers <= 1 {
            blocks
                .iter()
                .map(|&(start, n, frame_no, pts)| {
                    let mut refs: [&[i32]; 8] = [&[]; 8];
                    for (c, ch) in pending.iter().enumerate() {
                        refs[c] = &ch[start..start + n];
                    }
                    encode_block_slices(p, frame_no, pts, &refs[..p.channels])
                })
                .collect()
        } else {
            let done: Vec<Mutex<Option<Packet>>> = (0..count).map(|_| Mutex::new(None)).collect();
            crate::pool::run(count, |i| {
                let (start, n, frame_no, pts) = blocks[i];
                let mut refs: [&[i32]; 8] = [&[]; 8];
                for (c, ch) in pending.iter().enumerate() {
                    refs[c] = &ch[start..start + n];
                }
                let pkt = encode_block_slices(p, frame_no, pts, &refs[..p.channels]);
                *done[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(pkt);
            });
            done.into_iter()
                .map(|d| d.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner).expect("every block encoded"))
                .collect()
        };
        for c in &mut self.pending {
            if pos == c.len() {
                c.clear();
            } else {
                c.drain(..pos);
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_s16_stereo_avx2(bytes: &[u8], left: &mut Vec<i32>, right: &mut Vec<i32>) {
    use std::arch::x86_64::*;

    let frames = bytes.len() / 4;
    let base_l = left.len();
    let base_r = right.len();
    left.reserve(frames);
    right.reserve(frames);
    let sp = bytes.as_ptr();
    let lp = unsafe { left.as_mut_ptr().add(base_l) };
    let rp = unsafe { right.as_mut_ptr().add(base_r) };
    let mut i = 0usize;
    while i + 8 <= frames {
        // SAFETY: `i + 8 <= frames` -> `4 * (i + 8) <= bytes.len()`; `left`/`right` reserved for `frames`.
        // Each 32-bit lane holds [L: low 16 bits | R: high 16 bits] in little-endian.
        unsafe {
            let v = _mm256_loadu_si256(sp.add(i * 4).cast());
            let vl = _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v));
            let vr = _mm256_srai_epi32::<16>(v);
            _mm256_storeu_si256(lp.add(i).cast(), vl);
            _mm256_storeu_si256(rp.add(i).cast(), vr);
        }
        i += 8;
    }
    // SAFETY: `i` elements initialized above.
    unsafe {
        left.set_len(base_l + i);
        right.set_len(base_r + i);
    }
    while i < frames {
        let o = i * 4;
        left.push(i16::from_le_bytes([bytes[o], bytes[o + 1]]) as i32);
        right.push(i16::from_le_bytes([bytes[o + 2], bytes[o + 3]]) as i32);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_stereo_avx2(samples: &[f64], scale: f64, left: &mut Vec<i32>, right: &mut Vec<i32>) {
    use std::arch::x86_64::*;

    let frames = samples.len() / 2;
    left.reserve(frames);
    right.reserve(frames);
    let vscale = _mm256_set1_pd(scale);
    let vlo = _mm256_set1_pd(-scale);
    let vhi = _mm256_set1_pd(scale - 1.0);
    let vhalf = _mm256_set1_pd(0.5);
    let vsign = _mm256_set1_pd(-0.0);

    let mut i = 0usize;
    let ptr = samples.as_ptr();
    let mut tmp = [0i32; 4];
    while i + 4 <= samples.len() {
        // SAFETY: `i + 4 <= samples.len()`.
        let v = _mm256_mul_pd(unsafe { _mm256_loadu_pd(ptr.add(i)) }, vscale);
        let s = _mm256_and_pd(v, vsign);
        let a = _mm256_andnot_pd(vsign, v);
        let r = _mm256_or_pd(_mm256_floor_pd(_mm256_add_pd(a, vhalf)), s);
        let c = _mm256_min_pd(_mm256_max_pd(r, vlo), vhi);
        let ints = _mm256_cvttpd_epi32(c);
        unsafe { _mm_storeu_si128(tmp.as_mut_ptr().cast(), ints) };
        left.push(tmp[0]);
        right.push(tmp[1]);
        left.push(tmp[2]);
        right.push(tmp[3]);
        i += 4;
    }
    while i + 2 <= samples.len() {
        left.push((samples[i] * scale).round().clamp(-scale, scale - 1.0) as i32);
        right.push((samples[i + 1] * scale).round().clamp(-scale, scale - 1.0) as i32);
        i += 2;
    }
}

impl Encoder for FlacEncoder {
    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>> {
        let Frame::Audio(a) = frame else {
            return Err(Error::invalid_input("FLAC encoder received a video frame"));
        };
        if a.channels as usize != self.params.channels {
            return Err(Error::invalid_input("audio frame channel count changed mid-stream"));
        }
        let scale = (1i64 << (self.params.bits - 1)) as f64;
        if self.params.channels == 2 {
            let (left, right) = self.pending.split_at_mut(1);
            #[cfg(target_arch = "x86_64")]
            if a.samples.len() >= 16 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked above; `bits <= 24` fits cleanly in `i32`.
                unsafe { quantize_stereo_avx2(&a.samples, scale, &mut left[0], &mut right[0]) };
            } else {
                let frames = a.samples.len() / 2;
                left[0].reserve(frames);
                right[0].reserve(frames);
                for pair in a.samples.as_chunks::<2>().0 {
                    left[0].push((pair[0] * scale).round().clamp(-scale, scale - 1.0) as i32);
                    right[0].push((pair[1] * scale).round().clamp(-scale, scale - 1.0) as i32);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let frames = a.samples.len() / 2;
                left[0].reserve(frames);
                right[0].reserve(frames);
                for pair in a.samples.as_chunks::<2>().0 {
                    left[0].push((pair[0] * scale).round().clamp(-scale, scale - 1.0) as i32);
                    right[0].push((pair[1] * scale).round().clamp(-scale, scale - 1.0) as i32);
                }
            }
        } else {
            for (c, pending) in self.pending.iter_mut().enumerate() {
                pending.extend(
                    a.samples
                        .iter()
                        .skip(c)
                        .step_by(self.params.channels)
                        .map(|&s| (s * scale).round().clamp(-scale, scale - 1.0) as i32),
                );
            }
        }
        if self.pending[0].len() >= BLOCK_SIZE * self.threads.max(1) * 4 {
            Ok(self.drain(false))
        } else {
            Ok(Vec::new())
        }
    }

    fn flush(&mut self) -> Result<Vec<Packet>> {
        Ok(self.drain(true))
    }
}
