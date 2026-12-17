//! FLAC encoder. Per block it tries constant / verbatim / fixed (orders 0-4) / LPC subframes,
//! picks the cheapest Rice partitioning for each, and for stereo chooses the best of
//! left-right, left-side, side-right and mid-side. Sizes are estimated with the standard
//! Rice cost model and the winner is then written exactly.

use super::bits::BitWriter;
use super::crc::{crc16, crc8};
use super::header::write_utf8_number;
use ironav_core::{Encoder, Error, Frame, Packet, Result};
use std::sync::Mutex;

const BLOCK_SIZE: usize = 4096;
const MAX_LPC_ORDER: usize = 12;
const MAX_PARTITION_ORDER: u32 = 8;
const LPC_PRECISION: u32 = 15;

struct Plan {
    method: u32,
    porder: u32,
    params: Vec<u32>,
    bits: u64,
}

enum Kind {
    Constant(i64),
    Verbatim,
    Fixed(usize),
    Lpc { order: usize, shift: u32, coefs: [i64; MAX_LPC_ORDER] },
}

struct Sub {
    bits: u64,
    kind: Kind,
    residual: Vec<i64>,
    plan: Option<Plan>,
}

/// A signal together with its chosen subframe encoding and coded bit depth.
struct Coded {
    sig: Vec<i64>,
    sub: Sub,
    bps: u32,
}

fn code_all(signals: Vec<(Vec<i64>, u32)>) -> Vec<Coded> {
    signals
        .into_iter()
        .map(|(sig, bps)| {
            let sub = analyze(&sig, bps);
            Coded { sig, sub, bps }
        })
        .collect()
}

#[inline]
fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Best Rice parameter and estimated cost for `n` values whose zigzag sum is `sum`.
#[inline]
fn best_k(sum: u64, n: usize) -> (u32, u64) {
    if n == 0 {
        return (0, 0);
    }
    let cost = |k: u32| n as u64 * (k as u64 + 1) + (sum >> k);
    let mut k = (sum / n as u64).checked_ilog2().unwrap_or(0).min(30);
    while k > 0 && cost(k - 1) <= cost(k) {
        k -= 1;
    }
    while k < 30 && cost(k + 1) < cost(k) {
        k += 1;
    }
    (k, cost(k))
}

/// Choose the partition order and Rice parameters for residuals `res` (which follow `order`
/// warm-up samples in a block of `n` samples).
fn plan_residual(res: &[i64], n: usize, order: usize) -> Plan {
    let mut max_p = 0u32;
    while max_p < MAX_PARTITION_ORDER && n.is_multiple_of(1 << (max_p + 1)) && (n >> (max_p + 1)) >= 8.max(order) {
        max_p += 1;
    }
    let parts = 1usize << max_p;
    let psize = n >> max_p;
    let mut level = [(0u64, 0usize); 1 << MAX_PARTITION_ORDER];
    for (j, slot) in level.iter_mut().take(parts).enumerate() {
        let lo = (j * psize).saturating_sub(order);
        let hi = ((j + 1) * psize).saturating_sub(order);
        let mut s = 0u64;
        for &v in &res[lo..hi] {
            s += zigzag(v);
        }
        *slot = (s, hi - lo);
    }
    let mut best_bits = u64::MAX;
    let mut best_p = 0u32;
    let mut best_params = [0u32; 1 << MAX_PARTITION_ORDER];
    let mut cur_params = [0u32; 1 << MAX_PARTITION_ORDER];
    let mut cur_parts = parts;
    for p in (0..=max_p).rev() {
        let mut bits = 6u64;
        for j in 0..cur_parts {
            let (k, c) = best_k(level[j].0, level[j].1);
            cur_params[j] = k;
            bits += 4 + c;
        }
        if bits < best_bits {
            best_bits = bits;
            best_p = p;
            best_params[..cur_parts].copy_from_slice(&cur_params[..cur_parts]);
        }
        if p > 0 {
            cur_parts >>= 1;
            for j in 0..cur_parts {
                level[j] = (level[2 * j].0 + level[2 * j + 1].0, level[2 * j].1 + level[2 * j + 1].1);
            }
        }
    }
    let count = 1usize << best_p;
    let params = best_params[..count].to_vec();
    let method = if params.iter().any(|&k| k > 14) { 1 } else { 0 };
    Plan { method, porder: best_p, params, bits: best_bits }
}

fn fixed_residual(s: &[i64], order: usize) -> Vec<i64> {
    let n = s.len();
    let mut out = Vec::with_capacity(n.saturating_sub(order));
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
    out
}

/// Zigzag sums of the fixed-order residuals of every order 0..=4, from one pass of repeated
/// differencing. All orders cover samples 4.. so that the sums are comparable.
fn fixed_zigzag_sums(s: &[i64]) -> [u64; 5] {
    let mut sums = [0u64; 5];
    let (mut d1p, mut d2p, mut d3p) = (0i64, 0i64, 0i64);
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

/// Compute autocorrelation lags `0..=max_order` using AVX2 (4 lags simultaneously per load).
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
fn lpc_coefficients(s: &[i64], max_order: usize) -> Option<([[f64; MAX_LPC_ORDER]; MAX_LPC_ORDER], [f64; MAX_LPC_ORDER], usize)> {
    let n = s.len();
    let mut x = [0f64; BLOCK_SIZE];
    let mut x_dyn = Vec::new();
    let xs: &mut [f64] = if n <= BLOCK_SIZE { &mut x[..n] } else { x_dyn.resize(n, 0.0); &mut x_dyn };
    with_window(n, |w| {
        for ((dst, &v), &win) in xs.iter_mut().zip(s).zip(w) {
            *dst = v as f64 * win;
        }
    });
    let mut r = [0f64; MAX_LPC_ORDER + 1];
    #[cfg(target_arch = "x86_64")]
    if n >= 64 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA verified above; `max_order <= MAX_LPC_ORDER`.
        unsafe { autocorr_avx2_fma(xs, max_order, &mut r) };
    } else {
        for (lag, slot) in r.iter_mut().take(max_order + 1).enumerate() {
            *slot = dot_scalar(&xs[lag..], &xs[..n - lag]);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for (lag, slot) in r.iter_mut().take(max_order + 1).enumerate() {
        *slot = dot_scalar(&xs[lag..], &xs[..n - lag]);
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

fn quantize(coefs: &[f64]) -> Option<([i64; MAX_LPC_ORDER], u32)> {
    let cmax = coefs.iter().fold(0f64, |m, c| m.max(c.abs()));
    if cmax <= 0.0 || !cmax.is_finite() {
        return None;
    }
    let shift = ((LPC_PRECISION as i32 - 1) - cmax.log2().ceil() as i32).clamp(0, 15) as u32;
    let limit = (1i64 << (LPC_PRECISION - 1)) - 1;
    let scale = (1i64 << shift) as f64;
    let mut err = 0f64;
    let mut q = [0i64; MAX_LPC_ORDER];
    for (slot, &c) in q.iter_mut().zip(coefs) {
        let v = c * scale + err;
        let qi = (v.round() as i64).clamp(-limit - 1, limit);
        err = v - qi as f64;
        *slot = qi;
    }
    Some((q, shift))
}

fn lpc_residual(s: &[i64], coefs: &[i64], shift: u32) -> Vec<i64> {
    let n = s.len();
    let order = coefs.len();
    let mut res = Vec::with_capacity(n - order);
    macro_rules! res_order {
        ($ord:expr, [$($j:expr),*]) => {{
            for i in $ord..n {
                let mut sum = 0i64;
                $(sum += coefs[$j] * s[i - 1 - $j];)*
                res.push(s[i] - (sum >> shift));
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
                    sum += c * s[i - 1 - j];
                }
                res.push(s[i] - (sum >> shift));
            }
        }
    }
    res
}

fn analyze(s: &[i64], bps: u32) -> Sub {
    let n = s.len();
    if s.iter().all(|&v| v == s[0]) {
        return Sub { bits: 8 + bps as u64, kind: Kind::Constant(s[0]), residual: Vec::new(), plan: None };
    }
    let mut best = Sub { bits: 8 + n as u64 * bps as u64, kind: Kind::Verbatim, residual: Vec::new(), plan: None };

    let fixed_best = (n > 4).then(|| fixed_zigzag_sums(s)).and_then(|sums| {
        (0..=4usize).map(|order| (order, order as u64 * bps as u64 + rough_bits(sums[order], n - 4))).min_by_key(|&(_, bits)| bits)
    });
    if let Some((order, _)) = fixed_best {
        let res = fixed_residual(s, order);
        let plan = plan_residual(&res, n, order);
        let bits = 8 + order as u64 * bps as u64 + plan.bits;
        if bits < best.bits {
            best = Sub { bits, kind: Kind::Fixed(order), residual: res, plan: Some(plan) };
        }
    }

    if n >= 64 {
        if let Some((all_coefs, all_err, count)) = lpc_coefficients(s, MAX_LPC_ORDER.min(n / 4)) {
            let scale = 0.5 / n as f64;
            let est = |order: usize, err: f64| {
                let per_sample = if err > 0.0 { (0.5 * (err * scale).log2()).max(0.0) } else { 0.0 };
                per_sample * (n - order) as f64 + (order as u32 * (LPC_PRECISION + bps)) as f64
            };
            let order = (1..=count).min_by(|&x, &y| est(x, all_err[x - 1]).total_cmp(&est(y, all_err[y - 1]))).expect("non-empty");
            if let Some((coefs, shift)) = quantize(&all_coefs[order - 1][..order]) {
                let res = lpc_residual(s, &coefs[..order], shift);
                let plan = plan_residual(&res, n, order);
                let bits = 8 + order as u64 * bps as u64 + 4 + 5 + order as u64 * LPC_PRECISION as u64 + plan.bits;
                if bits < best.bits {
                    best = Sub { bits, kind: Kind::Lpc { order, shift, coefs }, residual: res, plan: Some(plan) };
                }
            }
        }
    }
    best
}

fn write_subframe(w: &mut BitWriter, s: &[i64], sub: &Sub, bps: u32) {
    w.write(0, 1);
    match &sub.kind {
        Kind::Constant(v) => {
            w.write(0, 7);
            w.write_signed(*v, bps);
        }
        Kind::Verbatim => {
            w.write(1 << 1, 7);
            for &v in s {
                w.write_signed(v, bps);
            }
        }
        Kind::Fixed(order) => {
            w.write((8 + *order as u64) << 1, 7);
            for &v in &s[..*order] {
                w.write_signed(v, bps);
            }
            write_residual(w, sub);
        }
        Kind::Lpc { order, shift, coefs } => {
            w.write((31 + *order as u64) << 1, 7);
            for &v in &s[..*order] {
                w.write_signed(v, bps);
            }
            w.write(LPC_PRECISION as u64 - 1, 4);
            w.write(*shift as u64, 5);
            for &c in &coefs[..*order] {
                w.write_signed(c, LPC_PRECISION);
            }
            write_residual(w, sub);
        }
    }
}

fn write_residual(w: &mut BitWriter, sub: &Sub) {
    let plan = sub.plan.as_ref().expect("predicted subframes have a plan");
    let param_bits = 4 + plan.method;
    w.write(plan.method as u64, 2);
    w.write(plan.porder as u64, 4);
    let parts = 1usize << plan.porder;
    let order = match &sub.kind {
        Kind::Fixed(o) => *o,
        Kind::Lpc { order, .. } => *order,
        _ => 0,
    };
    let n = sub.residual.len() + order;
    let psize = n >> plan.porder;
    let mut idx = 0;
    for p in 0..parts {
        let count = if p == 0 { psize - order } else { psize };
        let k = plan.params[p];
        w.write(k as u64, param_bits);
        let mask = (1u64 << k) - 1;
        let one_k = 1u64 << k;
        for &v in &sub.residual[idx..idx + count] {
            let u = zigzag(v);
            let q = u >> k;
            if q + 1 + k as u64 <= 32 {
                w.write(one_k | (u & mask), q as u32 + 1 + k);
            } else {
                w.write_unary(q);
                w.write(u & mask, k);
            }
        }
        idx += count;
    }
}

fn block_size_code(n: usize) -> (u8, Vec<u8>) {
    match n {
        192 => (1, vec![]),
        576 => (2, vec![]),
        1152 => (3, vec![]),
        2304 => (4, vec![]),
        4608 => (5, vec![]),
        256 => (8, vec![]),
        512 => (9, vec![]),
        1024 => (10, vec![]),
        2048 => (11, vec![]),
        4096 => (12, vec![]),
        8192 => (13, vec![]),
        16384 => (14, vec![]),
        32768 => (15, vec![]),
        n if n <= 256 => (6, vec![(n - 1) as u8]),
        n => (7, ((n - 1) as u16).to_be_bytes().to_vec()),
    }
}

fn sample_rate_code(rate: u32) -> (u8, Vec<u8>) {
    match rate {
        88_200 => (1, vec![]),
        176_400 => (2, vec![]),
        192_000 => (3, vec![]),
        8_000 => (4, vec![]),
        16_000 => (5, vec![]),
        22_050 => (6, vec![]),
        24_000 => (7, vec![]),
        32_000 => (8, vec![]),
        44_100 => (9, vec![]),
        48_000 => (10, vec![]),
        96_000 => (11, vec![]),
        r if r % 1000 == 0 && r / 1000 <= 255 => (12, vec![(r / 1000) as u8]),
        r if r <= 65_535 => (13, (r as u16).to_be_bytes().to_vec()),
        r if r % 10 == 0 && r / 10 <= 65_535 => (14, ((r / 10) as u16).to_be_bytes().to_vec()),
        _ => (0, vec![]), // defer to STREAMINFO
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

struct Job {
    frame_no: u64,
    pts: i64,
    chans: Vec<Vec<i64>>,
}

/// Encode one block (one FLAC frame). Pure, so blocks can be encoded on any thread in any order.
fn encode_block(p: Params, job: Job) -> Packet {
    let Job { frame_no, pts, chans } = job;
    let n = chans[0].len();
    let bps = p.bits;
    let (assignment, coded): (u8, Vec<Coded>) = if p.channels == 2 {
        let side: Vec<i64> = chans[0].iter().zip(&chans[1]).map(|(a, b)| a - b).collect();
        let mid: Vec<i64> = chans[0].iter().zip(&chans[1]).map(|(a, b)| (a + b) >> 1).collect();
        let mut it = chans.into_iter();
        let (l, r) = (it.next().unwrap(), it.next().unwrap());
        let mut c = code_all(vec![(l, bps), (r, bps), (side, bps + 1), (mid, bps)]).into_iter().map(Some).collect::<Vec<_>>();
        let c: &mut [Option<Coded>; 4] = c.as_mut_slice().try_into().expect("four signals");
        let cost = |c: &[Option<Coded>; 4], i: usize| c[i].as_ref().unwrap().sub.bits;
        let costs = [cost(c, 0) + cost(c, 1), cost(c, 0) + cost(c, 2), cost(c, 2) + cost(c, 1), cost(c, 3) + cost(c, 2)];
        let best = (0..4).min_by_key(|&i| costs[i]).unwrap();
        let (code_id, picks): (u8, [usize; 2]) = [(1, [0, 1]), (8, [0, 2]), (9, [2, 1]), (10, [3, 2])][best];
        (code_id, picks.iter().map(|&i| c[i].take().unwrap()).collect())
    } else {
        (p.channels as u8 - 1, code_all(chans.into_iter().map(|c| (c, bps)).collect()))
    };

    let mut frame = Vec::with_capacity(n * p.channels * 2);
    let (bs_code, bs_extra) = block_size_code(n);
    let (sr_code, sr_extra) = sample_rate_code(p.sample_rate);
    frame.extend_from_slice(&[0xFF, 0xF8, bs_code << 4 | sr_code, assignment << 4 | sample_size_code(bps) << 1]);
    write_utf8_number(&mut frame, frame_no);
    frame.extend_from_slice(&bs_extra);
    frame.extend_from_slice(&sr_extra);
    frame.push(crc8(&frame));

    let mut w = BitWriter::with_capacity(n * p.channels * 2);
    for c in &coded {
        write_subframe(&mut w, &c.sig, &c.sub, c.bps);
    }
    w.align();
    frame.extend_from_slice(&w.bytes);
    frame.extend_from_slice(&crc16(&frame).to_be_bytes());
    Packet { stream: 0, pts, duration: n as i64, data: frame }
}

/// Blocks are independent, so they are encoded in batches across the persistent codec thread pool.
pub struct FlacEncoder {
    params: Params,
    pending: Vec<Vec<i64>>,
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
        Ok(Self { params: Params { sample_rate, channels: channels as usize, bits }, pending: vec![Vec::new(); channels as usize], frame_no: 0, emitted: 0, threads })
    }

    /// Encode all full blocks waiting (and the short tail too when `all`), in parallel via `crate::pool`.
    fn drain(&mut self, all: bool) -> Vec<Packet> {
        let total = self.pending[0].len();
        let mut pos = 0usize;
        let mut jobs: Vec<Job> = Vec::with_capacity(total / BLOCK_SIZE + 1);
        while total - pos >= BLOCK_SIZE || (all && pos < total) {
            let n = (total - pos).min(BLOCK_SIZE);
            let chans = self.pending.iter().map(|c| c[pos..pos + n].to_vec()).collect();
            jobs.push(Job { frame_no: self.frame_no, pts: self.emitted, chans });
            self.frame_no += 1;
            self.emitted += n as i64;
            pos += n;
        }
        if pos > 0 {
            for c in &mut self.pending {
                if pos == c.len() {
                    c.clear();
                } else {
                    c.drain(..pos);
                }
            }
        }
        let count = jobs.len();
        if count == 0 {
            return Vec::new();
        }
        let p = self.params;
        let workers = self.threads.min(count);
        if workers <= 1 {
            return jobs.into_iter().map(|j| encode_block(p, j)).collect();
        }
        let slots: Vec<Mutex<Option<Job>>> = jobs.into_iter().map(|j| Mutex::new(Some(j))).collect();
        let done: Vec<Mutex<Option<Packet>>> = (0..count).map(|_| Mutex::new(None)).collect();
        crate::pool::run(count, |i| {
            let job = slots[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner).take().expect("job");
            let pkt = encode_block(p, job);
            *done[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(pkt);
        });
        done.into_iter().map(|d| d.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner).expect("every block encoded")).collect()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_stereo_avx2(samples: &[f64], scale: f64, left: &mut Vec<i64>, right: &mut Vec<i64>) {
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
        left.push(tmp[0] as i64);
        right.push(tmp[1] as i64);
        left.push(tmp[2] as i64);
        right.push(tmp[3] as i64);
        i += 4;
    }
    while i + 2 <= samples.len() {
        left.push((samples[i] * scale).round().clamp(-scale, scale - 1.0) as i64);
        right.push((samples[i + 1] * scale).round().clamp(-scale, scale - 1.0) as i64);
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
                    left[0].push((pair[0] * scale).round().clamp(-scale, scale - 1.0) as i64);
                    right[0].push((pair[1] * scale).round().clamp(-scale, scale - 1.0) as i64);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let frames = a.samples.len() / 2;
                left[0].reserve(frames);
                right[0].reserve(frames);
                for pair in a.samples.as_chunks::<2>().0 {
                    left[0].push((pair[0] * scale).round().clamp(-scale, scale - 1.0) as i64);
                    right[0].push((pair[1] * scale).round().clamp(-scale, scale - 1.0) as i64);
                }
            }
        } else {
            for (c, pending) in self.pending.iter_mut().enumerate() {
                pending.extend(a.samples.iter().skip(c).step_by(self.params.channels).map(|&s| (s * scale).round().clamp(-scale, scale - 1.0) as i64));
            }
        }
        if self.pending[0].len() >= BLOCK_SIZE * self.threads.max(1) * 2 {
            Ok(self.drain(false))
        } else {
            Ok(Vec::new())
        }
    }

    fn flush(&mut self) -> Result<Vec<Packet>> {
        Ok(self.drain(true))
    }
}
