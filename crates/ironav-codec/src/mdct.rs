//! The forward and inverse MDCT of CELT and Vorbis, for sizes of the form `15 * 2^k` and `2^k`,
//! as a DCT-IV computed by an iterative SoA Stockham mixed-radix (2, 3, 4, 5) complex FFT with
//! runtime-dispatched AVX2+FMA kernels and shared cached plans.

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

#[allow(dead_code)]
type C = [f32; 2];

const C3: f32 = -0.5;
const S3: f32 = -0.866_025_4; // -sqrt(3)/2
const C51: f32 = 0.309_017; // cos(2*pi/5)
const S51: f32 = -0.951_056_5; // -sin(2*pi/5)
const C52: f32 = -0.809_017; // cos(4*pi/5)
const S52: f32 = -0.587_785_24; // -sin(4*pi/5)

#[derive(Clone, Copy)]
enum Radix {
    R2,
    R3,
    R4,
    R5,
}

impl Radix {
    #[inline]
    const fn value(self) -> usize {
        match self {
            Self::R2 => 2,
            Self::R3 => 3,
            Self::R4 => 4,
            Self::R5 => 5,
        }
    }
}

struct Stage {
    radix: Radix,
    s: usize,
    q: usize,
    /// `(radix - 1) * s` contiguous twiddle real parts `cos(-2*pi*j*i/(r*s))` for `j=1..r, i=0..s`.
    tw_re: Vec<f32>,
    /// `(radix - 1) * s` contiguous twiddle imag parts `sin(-2*pi*j*i/(r*s))` for `j=1..r, i=0..s`.
    tw_im: Vec<f32>,
}

pub(crate) struct Fft {
    #[allow(dead_code)]
    m: usize,
    stages: Vec<Stage>,
    use_avx2_fma: bool,
}

impl Fft {
    pub(crate) fn new(m: usize) -> Self {
        let mut radices = Vec::new();
        let mut rest = m;
        // Put radix-4 / radix-2 stages first so `s` grows rapidly and subsequent radix-3 / radix-5
        // stages operate on long contiguous `s`-element strips for 8-wide AVX2+FMA.
        while rest.is_multiple_of(4) {
            radices.push(Radix::R4);
            rest /= 4;
        }
        while rest.is_multiple_of(2) {
            radices.push(Radix::R2);
            rest /= 2;
        }
        while rest.is_multiple_of(3) {
            radices.push(Radix::R3);
            rest /= 3;
        }
        while rest.is_multiple_of(5) {
            radices.push(Radix::R5);
            rest /= 5;
        }
        assert_eq!(rest, 1, "FFT length {m} has a prime factor above 5");

        let mut stages = Vec::with_capacity(radices.len());
        let mut s = 1usize;
        for radix in radices {
            let r = radix.value();
            let rs = r * s;
            let q = m / rs;
            let (tw_re, tw_im) = if s == 1 {
                (Vec::new(), Vec::new())
            } else {
                let mut re = Vec::with_capacity((r - 1) * s);
                let mut im = Vec::with_capacity((r - 1) * s);
                for j in 1..r {
                    for i in 0..s {
                        let a = -2.0 * PI * (j * i) as f64 / rs as f64;
                        re.push(a.cos() as f32);
                        im.push(a.sin() as f32);
                    }
                }
                (re, im)
            };
            stages.push(Stage { radix, s, q, tw_re, tw_im });
            s = rs;
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2_fma = false;
        Self { m, stages, use_avx2_fma }
    }

    /// Runs the complex DFT on split-array SoA buffers; returns `true` if final output is in `b`,
    /// `false` if final output is in `a`. Allocates nothing.
    #[inline]
    pub(crate) fn run_soa(&self, a_re: &mut [f32], a_im: &mut [f32], b_re: &mut [f32], b_im: &mut [f32]) -> bool {
        let mut src_is_a = true;
        for st in &self.stages {
            if src_is_a {
                self.run_stage(st, a_re, a_im, b_re, b_im);
            } else {
                self.run_stage(st, b_re, b_im, a_re, a_im);
            }
            src_is_a = !src_is_a;
        }
        !src_is_a
    }

    #[allow(dead_code)]
    pub(crate) fn run(&self, input: &[C], out: &mut [C]) {
        let m = self.m;
        if m == 0 {
            return;
        }
        if m == 1 {
            out[0] = input[0];
            return;
        }
        if m <= 1024 {
            let (mut a_re, mut a_im) = ([0f32; 1024], [0f32; 1024]);
            let (mut b_re, mut b_im) = ([0f32; 1024], [0f32; 1024]);
            for i in 0..m {
                a_re[i] = input[i][0];
                a_im[i] = input[i][1];
            }
            let in_b = self.run_soa(&mut a_re[..m], &mut a_im[..m], &mut b_re[..m], &mut b_im[..m]);
            let (ore, oim) = if in_b { (&b_re[..m], &b_im[..m]) } else { (&a_re[..m], &a_im[..m]) };
            for i in 0..m {
                out[i] = [ore[i], oim[i]];
            }
        } else {
            let (mut a_re, mut a_im) = (vec![0f32; m], vec![0f32; m]);
            let (mut b_re, mut b_im) = (vec![0f32; m], vec![0f32; m]);
            for i in 0..m {
                a_re[i] = input[i][0];
                a_im[i] = input[i][1];
            }
            let in_b = self.run_soa(&mut a_re, &mut a_im, &mut b_re, &mut b_im);
            let (ore, oim) = if in_b { (&b_re[..], &b_im[..]) } else { (&a_re[..], &a_im[..]) };
            for i in 0..m {
                out[i] = [ore[i], oim[i]];
            }
        }
    }

    #[inline]
    fn run_stage(&self, st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2_fma {
            if st.s >= 8 {
                // SAFETY: AVX2 and FMA verified at plan construction.
                unsafe {
                    match st.radix {
                        Radix::R2 => avx2::stage_r2(st, in_re, in_im, out_re, out_im),
                        Radix::R3 => avx2::stage_r3(st, in_re, in_im, out_re, out_im),
                        Radix::R4 => avx2::stage_r4(st, in_re, in_im, out_re, out_im),
                        Radix::R5 => avx2::stage_r5(st, in_re, in_im, out_re, out_im),
                    }
                }
                return;
            }
            if matches!(st.radix, Radix::R4) {
                if st.s == 1 && st.q >= 8 {
                    // SAFETY: AVX2 and FMA verified at plan construction.
                    unsafe { avx2::stage_r4_s1(st, in_re, in_im, out_re, out_im) };
                    return;
                }
                if st.s == 4 && st.q >= 2 {
                    // SAFETY: AVX2 and FMA verified at plan construction.
                    unsafe { avx2::stage_r4_s4(st, in_re, in_im, out_re, out_im) };
                    return;
                }
            }
        }
        match st.radix {
            Radix::R2 => stage_r2_scalar(st, in_re, in_im, out_re, out_im),
            Radix::R3 => stage_r3_scalar(st, in_re, in_im, out_re, out_im),
            Radix::R4 => stage_r4_scalar(st, in_re, in_im, out_re, out_im),
            Radix::R5 => stage_r5_scalar(st, in_re, in_im, out_re, out_im),
        }
    }
}

#[inline]
fn cmul(ar: f32, ai: f32, br: f32, bi: f32) -> (f32, f32) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

fn stage_r2_scalar(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    let (s, q) = (st.s, st.q);
    if s == 1 {
        for k in 0..q {
            let (x0r, x0i) = (in_re[k], in_im[k]);
            let (x1r, x1i) = (in_re[q + k], in_im[q + k]);
            let o = 2 * k;
            out_re[o] = x0r + x1r;
            out_im[o] = x0i + x1i;
            out_re[o + 1] = x0r - x1r;
            out_im[o + 1] = x0i - x1i;
        }
        return;
    }
    let qs = q * s;
    let tw_re = &st.tw_re;
    let tw_im = &st.tw_im;
    for k in 0..q {
        let base_in = k * s;
        let base_out = k * 2 * s;
        for i in 0..s {
            let (x0r, x0i) = (in_re[base_in + i], in_im[base_in + i]);
            let (t1r, t1i) = cmul(in_re[qs + base_in + i], in_im[qs + base_in + i], tw_re[i], tw_im[i]);
            out_re[base_out + i] = x0r + t1r;
            out_im[base_out + i] = x0i + t1i;
            out_re[base_out + s + i] = x0r - t1r;
            out_im[base_out + s + i] = x0i - t1i;
        }
    }
}

fn stage_r4_scalar(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    let (s, q) = (st.s, st.q);
    if s == 1 {
        let (q2, q3) = (2 * q, 3 * q);
        for k in 0..q {
            let (x0r, x0i) = (in_re[k], in_im[k]);
            let (x1r, x1i) = (in_re[q + k], in_im[q + k]);
            let (x2r, x2i) = (in_re[q2 + k], in_im[q2 + k]);
            let (x3r, x3i) = (in_re[q3 + k], in_im[q3 + k]);
            let (a0r, a0i) = (x0r + x2r, x0i + x2i);
            let (a1r, a1i) = (x0r - x2r, x0i - x2i);
            let (b0r, b0i) = (x1r + x3r, x1i + x3i);
            let (b1r, b1i) = (x1r - x3r, x1i - x3i);
            let o = 4 * k;
            out_re[o] = a0r + b0r;
            out_im[o] = a0i + b0i;
            out_re[o + 1] = a1r + b1i;
            out_im[o + 1] = a1i - b1r;
            out_re[o + 2] = a0r - b0r;
            out_im[o + 2] = a0i - b0i;
            out_re[o + 3] = a1r - b1i;
            out_im[o + 3] = a1i + b1r;
        }
        return;
    }
    let qs = q * s;
    let (qs2, qs3) = (2 * qs, 3 * qs);
    let (w1r, w2r, w3r) = (&st.tw_re[..s], &st.tw_re[s..2 * s], &st.tw_re[2 * s..3 * s]);
    let (w1i, w2i, w3i) = (&st.tw_im[..s], &st.tw_im[s..2 * s], &st.tw_im[2 * s..3 * s]);
    for k in 0..q {
        let bi = k * s;
        let bo = k * 4 * s;
        for i in 0..s {
            let (t0r, t0i) = (in_re[bi + i], in_im[bi + i]);
            let (t1r, t1i) = cmul(in_re[qs + bi + i], in_im[qs + bi + i], w1r[i], w1i[i]);
            let (t2r, t2i) = cmul(in_re[qs2 + bi + i], in_im[qs2 + bi + i], w2r[i], w2i[i]);
            let (t3r, t3i) = cmul(in_re[qs3 + bi + i], in_im[qs3 + bi + i], w3r[i], w3i[i]);
            let (a0r, a0i) = (t0r + t2r, t0i + t2i);
            let (a1r, a1i) = (t0r - t2r, t0i - t2i);
            let (b0r, b0i) = (t1r + t3r, t1i + t3i);
            let (b1r, b1i) = (t1r - t3r, t1i - t3i);
            out_re[bo + i] = a0r + b0r;
            out_im[bo + i] = a0i + b0i;
            out_re[bo + s + i] = a1r + b1i;
            out_im[bo + s + i] = a1i - b1r;
            out_re[bo + 2 * s + i] = a0r - b0r;
            out_im[bo + 2 * s + i] = a0i - b0i;
            out_re[bo + 3 * s + i] = a1r - b1i;
            out_im[bo + 3 * s + i] = a1i + b1r;
        }
    }
}

fn stage_r3_scalar(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    let (s, q) = (st.s, st.q);
    if s == 1 {
        let q2 = 2 * q;
        for k in 0..q {
            let (t0r, t0i) = (in_re[k], in_im[k]);
            let (t1r, t1i) = (in_re[q + k], in_im[q + k]);
            let (t2r, t2i) = (in_re[q2 + k], in_im[q2 + k]);
            let (ur, ui) = (t1r + t2r, t1i + t2i);
            let (vr, vi) = (t1r - t2r, t1i - t2i);
            let (mr, mi) = (t0r + C3 * ur, t0i + C3 * ui);
            let (dr, di) = (S3 * vi, S3 * vr);
            let o = 3 * k;
            out_re[o] = t0r + ur;
            out_im[o] = t0i + ui;
            out_re[o + 1] = mr - dr;
            out_im[o + 1] = mi + di;
            out_re[o + 2] = mr + dr;
            out_im[o + 2] = mi - di;
        }
        return;
    }
    let qs = q * s;
    let qs2 = 2 * qs;
    let (w1r, w2r) = (&st.tw_re[..s], &st.tw_re[s..2 * s]);
    let (w1i, w2i) = (&st.tw_im[..s], &st.tw_im[s..2 * s]);
    for k in 0..q {
        let bi = k * s;
        let bo = k * 3 * s;
        for i in 0..s {
            let (t0r, t0i) = (in_re[bi + i], in_im[bi + i]);
            let (t1r, t1i) = cmul(in_re[qs + bi + i], in_im[qs + bi + i], w1r[i], w1i[i]);
            let (t2r, t2i) = cmul(in_re[qs2 + bi + i], in_im[qs2 + bi + i], w2r[i], w2i[i]);
            let (ur, ui) = (t1r + t2r, t1i + t2i);
            let (vr, vi) = (t1r - t2r, t1i - t2i);
            let (mr, mi) = (t0r + C3 * ur, t0i + C3 * ui);
            let (dr, di) = (S3 * vi, S3 * vr);
            out_re[bo + i] = t0r + ur;
            out_im[bo + i] = t0i + ui;
            out_re[bo + s + i] = mr - dr;
            out_im[bo + s + i] = mi + di;
            out_re[bo + 2 * s + i] = mr + dr;
            out_im[bo + 2 * s + i] = mi - di;
        }
    }
}

fn stage_r5_scalar(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    let (s, q) = (st.s, st.q);
    if s == 1 {
        let (q2, q3, q4) = (2 * q, 3 * q, 4 * q);
        for k in 0..q {
            let (t0r, t0i) = (in_re[k], in_im[k]);
            let (t1r, t1i) = (in_re[q + k], in_im[q + k]);
            let (t2r, t2i) = (in_re[q2 + k], in_im[q2 + k]);
            let (t3r, t3i) = (in_re[q3 + k], in_im[q3 + k]);
            let (t4r, t4i) = (in_re[q4 + k], in_im[q4 + k]);
            let (u1r, u1i) = (t1r + t4r, t1i + t4i);
            let (v1r, v1i) = (t1r - t4r, t1i - t4i);
            let (u2r, u2i) = (t2r + t3r, t2i + t3i);
            let (v2r, v2i) = (t2r - t3r, t2i - t3i);
            let (m1r, m1i) = (t0r + C51 * u1r + C52 * u2r, t0i + C51 * u1i + C52 * u2i);
            let (m2r, m2i) = (t0r + C52 * u1r + C51 * u2r, t0i + C52 * u1i + C51 * u2i);
            let (p1r, p1i) = (S51 * v1r + S52 * v2r, S51 * v1i + S52 * v2i);
            let (p2r, p2i) = (S52 * v1r - S51 * v2r, S52 * v1i - S51 * v2i);
            let o = 5 * k;
            out_re[o] = t0r + u1r + u2r;
            out_im[o] = t0i + u1i + u2i;
            out_re[o + 1] = m1r - p1i;
            out_im[o + 1] = m1i + p1r;
            out_re[o + 2] = m2r - p2i;
            out_im[o + 2] = m2i + p2r;
            out_re[o + 3] = m2r + p2i;
            out_im[o + 3] = m2i - p2r;
            out_re[o + 4] = m1r + p1i;
            out_im[o + 4] = m1i - p1r;
        }
        return;
    }
    let qs = q * s;
    let (qs2, qs3, qs4) = (2 * qs, 3 * qs, 4 * qs);
    let (w1r, w2r, w3r, w4r) = (&st.tw_re[..s], &st.tw_re[s..2 * s], &st.tw_re[2 * s..3 * s], &st.tw_re[3 * s..4 * s]);
    let (w1i, w2i, w3i, w4i) = (&st.tw_im[..s], &st.tw_im[s..2 * s], &st.tw_im[2 * s..3 * s], &st.tw_im[3 * s..4 * s]);
    for k in 0..q {
        let bi = k * s;
        let bo = k * 5 * s;
        for i in 0..s {
            let (t0r, t0i) = (in_re[bi + i], in_im[bi + i]);
            let (t1r, t1i) = cmul(in_re[qs + bi + i], in_im[qs + bi + i], w1r[i], w1i[i]);
            let (t2r, t2i) = cmul(in_re[qs2 + bi + i], in_im[qs2 + bi + i], w2r[i], w2i[i]);
            let (t3r, t3i) = cmul(in_re[qs3 + bi + i], in_im[qs3 + bi + i], w3r[i], w3i[i]);
            let (t4r, t4i) = cmul(in_re[qs4 + bi + i], in_im[qs4 + bi + i], w4r[i], w4i[i]);
            let (u1r, u1i) = (t1r + t4r, t1i + t4i);
            let (v1r, v1i) = (t1r - t4r, t1i - t4i);
            let (u2r, u2i) = (t2r + t3r, t2i + t3i);
            let (v2r, v2i) = (t2r - t3r, t2i - t3i);
            let (m1r, m1i) = (t0r + C51 * u1r + C52 * u2r, t0i + C51 * u1i + C52 * u2i);
            let (m2r, m2i) = (t0r + C52 * u1r + C51 * u2r, t0i + C52 * u1i + C51 * u2i);
            let (p1r, p1i) = (S51 * v1r + S52 * v2r, S51 * v1i + S52 * v2i);
            let (p2r, p2i) = (S52 * v1r - S51 * v2r, S52 * v1i - S51 * v2i);
            out_re[bo + i] = t0r + u1r + u2r;
            out_im[bo + i] = t0i + u1i + u2i;
            out_re[bo + s + i] = m1r - p1i;
            out_im[bo + s + i] = m1i + p1r;
            out_re[bo + 2 * s + i] = m2r - p2i;
            out_im[bo + 2 * s + i] = m2i + p2r;
            out_re[bo + 3 * s + i] = m2r + p2i;
            out_im[bo + 3 * s + i] = m2i - p2r;
            out_re[bo + 4 * s + i] = m1r + p1i;
            out_im[bo + 4 * s + i] = m1i - p1r;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{cmul, Stage, C3, C51, C52, S3, S51, S52};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn cmul8(ar: __m256, ai: __m256, br: __m256, bi: __m256) -> (__m256, __m256) {
        (_mm256_fnmadd_ps(ai, bi, _mm256_mul_ps(ar, br)), _mm256_fmadd_ps(ar, bi, _mm256_mul_ps(ai, br)))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn stage_r2(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let (s, q) = (st.s, st.q);
        let qs = q * s;
        let ir = in_re.as_ptr();
        let ii = in_im.as_ptr();
        let or = out_re.as_mut_ptr();
        let oi = out_im.as_mut_ptr();
        let wr = st.tw_re.as_ptr();
        let wi = st.tw_im.as_ptr();
        for k in 0..q {
            let bi = k * s;
            let bo = k * 2 * s;
            let mut i = 0;
            while i + 8 <= s {
                let x0r = _mm256_loadu_ps(ir.add(bi + i));
                let x0i = _mm256_loadu_ps(ii.add(bi + i));
                let (t1r, t1i) = cmul8(
                    _mm256_loadu_ps(ir.add(qs + bi + i)),
                    _mm256_loadu_ps(ii.add(qs + bi + i)),
                    _mm256_loadu_ps(wr.add(i)),
                    _mm256_loadu_ps(wi.add(i)),
                );
                _mm256_storeu_ps(or.add(bo + i), _mm256_add_ps(x0r, t1r));
                _mm256_storeu_ps(oi.add(bo + i), _mm256_add_ps(x0i, t1i));
                _mm256_storeu_ps(or.add(bo + s + i), _mm256_sub_ps(x0r, t1r));
                _mm256_storeu_ps(oi.add(bo + s + i), _mm256_sub_ps(x0i, t1i));
                i += 8;
            }
            while i < s {
                let (x0r, x0i) = (*ir.add(bi + i), *ii.add(bi + i));
                let (t1r, t1i) = cmul(*ir.add(qs + bi + i), *ii.add(qs + bi + i), *wr.add(i), *wi.add(i));
                *or.add(bo + i) = x0r + t1r;
                *oi.add(bo + i) = x0i + t1i;
                *or.add(bo + s + i) = x0r - t1r;
                *oi.add(bo + s + i) = x0i - t1i;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn store_4x8_transposed(dst: *mut f32, y0: __m256, y1: __m256, y2: __m256, y3: __m256) {
        let t0 = _mm256_unpacklo_ps(y0, y1);
        let t1 = _mm256_unpackhi_ps(y0, y1);
        let t2 = _mm256_unpacklo_ps(y2, y3);
        let t3 = _mm256_unpackhi_ps(y2, y3);
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        _mm256_storeu_ps(dst, _mm256_permute2f128_ps::<0x20>(u0, u1));
        _mm256_storeu_ps(dst.add(8), _mm256_permute2f128_ps::<0x20>(u2, u3));
        _mm256_storeu_ps(dst.add(16), _mm256_permute2f128_ps::<0x31>(u0, u1));
        _mm256_storeu_ps(dst.add(24), _mm256_permute2f128_ps::<0x31>(u2, u3));
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn stage_r4_s1(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let q = st.q;
        let (q2, q3) = (2 * q, 3 * q);
        let ir = in_re.as_ptr();
        let ii = in_im.as_ptr();
        let or = out_re.as_mut_ptr();
        let oi = out_im.as_mut_ptr();
        let mut k = 0;
        while k + 8 <= q {
            let x0r = _mm256_loadu_ps(ir.add(k));
            let x0i = _mm256_loadu_ps(ii.add(k));
            let x1r = _mm256_loadu_ps(ir.add(q + k));
            let x1i = _mm256_loadu_ps(ii.add(q + k));
            let x2r = _mm256_loadu_ps(ir.add(q2 + k));
            let x2i = _mm256_loadu_ps(ii.add(q2 + k));
            let x3r = _mm256_loadu_ps(ir.add(q3 + k));
            let x3i = _mm256_loadu_ps(ii.add(q3 + k));
            let a0r = _mm256_add_ps(x0r, x2r);
            let a0i = _mm256_add_ps(x0i, x2i);
            let a1r = _mm256_sub_ps(x0r, x2r);
            let a1i = _mm256_sub_ps(x0i, x2i);
            let b0r = _mm256_add_ps(x1r, x3r);
            let b0i = _mm256_add_ps(x1i, x3i);
            let b1r = _mm256_sub_ps(x1r, x3r);
            let b1i = _mm256_sub_ps(x1i, x3i);
            let o = 4 * k;
            store_4x8_transposed(
                or.add(o),
                _mm256_add_ps(a0r, b0r),
                _mm256_add_ps(a1r, b1i),
                _mm256_sub_ps(a0r, b0r),
                _mm256_sub_ps(a1r, b1i),
            );
            store_4x8_transposed(
                oi.add(o),
                _mm256_add_ps(a0i, b0i),
                _mm256_sub_ps(a1i, b1r),
                _mm256_sub_ps(a0i, b0i),
                _mm256_add_ps(a1i, b1r),
            );
            k += 8;
        }
        while k < q {
            let (x0r, x0i) = (*ir.add(k), *ii.add(k));
            let (x1r, x1i) = (*ir.add(q + k), *ii.add(q + k));
            let (x2r, x2i) = (*ir.add(q2 + k), *ii.add(q2 + k));
            let (x3r, x3i) = (*ir.add(q3 + k), *ii.add(q3 + k));
            let (a0r, a0i) = (x0r + x2r, x0i + x2i);
            let (a1r, a1i) = (x0r - x2r, x0i - x2i);
            let (b0r, b0i) = (x1r + x3r, x1i + x3i);
            let (b1r, b1i) = (x1r - x3r, x1i - x3i);
            let o = 4 * k;
            *or.add(o) = a0r + b0r;
            *oi.add(o) = a0i + b0i;
            *or.add(o + 1) = a1r + b1i;
            *oi.add(o + 1) = a1i - b1r;
            *or.add(o + 2) = a0r - b0r;
            *oi.add(o + 2) = a0i - b0i;
            *or.add(o + 3) = a1r - b1i;
            *oi.add(o + 3) = a1i + b1r;
            k += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn stage_r4_s4(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let q = st.q;
        let qs = q * 4;
        let (qs2, qs3) = (2 * qs, 3 * qs);
        let ir = in_re.as_ptr();
        let ii = in_im.as_ptr();
        let or = out_re.as_mut_ptr();
        let oi = out_im.as_mut_ptr();
        let w1r_p = st.tw_re.as_ptr();
        let w1i_p = st.tw_im.as_ptr();
        let dup4 = |p: *const f32| {
            let v = _mm_loadu_ps(p);
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(v), v)
        };
        let w1r = dup4(w1r_p);
        let w2r = dup4(w1r_p.add(4));
        let w3r = dup4(w1r_p.add(8));
        let w1i = dup4(w1i_p);
        let w2i = dup4(w1i_p.add(4));
        let w3i = dup4(w1i_p.add(8));
        let mut k = 0;
        while k + 2 <= q {
            let bi = k * 4;
            let bo = k * 16;
            let t0r = _mm256_loadu_ps(ir.add(bi));
            let t0i = _mm256_loadu_ps(ii.add(bi));
            let (t1r, t1i) = cmul8(_mm256_loadu_ps(ir.add(qs + bi)), _mm256_loadu_ps(ii.add(qs + bi)), w1r, w1i);
            let (t2r, t2i) = cmul8(_mm256_loadu_ps(ir.add(qs2 + bi)), _mm256_loadu_ps(ii.add(qs2 + bi)), w2r, w2i);
            let (t3r, t3i) = cmul8(_mm256_loadu_ps(ir.add(qs3 + bi)), _mm256_loadu_ps(ii.add(qs3 + bi)), w3r, w3i);
            let a0r = _mm256_add_ps(t0r, t2r);
            let a0i = _mm256_add_ps(t0i, t2i);
            let a1r = _mm256_sub_ps(t0r, t2r);
            let a1i = _mm256_sub_ps(t0i, t2i);
            let b0r = _mm256_add_ps(t1r, t3r);
            let b0i = _mm256_add_ps(t1i, t3i);
            let b1r = _mm256_sub_ps(t1r, t3r);
            let b1i = _mm256_sub_ps(t1i, t3i);
            let y0r = _mm256_add_ps(a0r, b0r);
            let y1r = _mm256_add_ps(a1r, b1i);
            let y2r = _mm256_sub_ps(a0r, b0r);
            let y3r = _mm256_sub_ps(a1r, b1i);
            let y0i = _mm256_add_ps(a0i, b0i);
            let y1i = _mm256_sub_ps(a1i, b1r);
            let y2i = _mm256_sub_ps(a0i, b0i);
            let y3i = _mm256_add_ps(a1i, b1r);
            _mm256_storeu_ps(or.add(bo), _mm256_permute2f128_ps::<0x20>(y0r, y1r));
            _mm256_storeu_ps(or.add(bo + 8), _mm256_permute2f128_ps::<0x20>(y2r, y3r));
            _mm256_storeu_ps(or.add(bo + 16), _mm256_permute2f128_ps::<0x31>(y0r, y1r));
            _mm256_storeu_ps(or.add(bo + 24), _mm256_permute2f128_ps::<0x31>(y2r, y3r));
            _mm256_storeu_ps(oi.add(bo), _mm256_permute2f128_ps::<0x20>(y0i, y1i));
            _mm256_storeu_ps(oi.add(bo + 8), _mm256_permute2f128_ps::<0x20>(y2i, y3i));
            _mm256_storeu_ps(oi.add(bo + 16), _mm256_permute2f128_ps::<0x31>(y0i, y1i));
            _mm256_storeu_ps(oi.add(bo + 24), _mm256_permute2f128_ps::<0x31>(y2i, y3i));
            k += 2;
        }
        while k < q {
            let bi = k * 4;
            let bo = k * 16;
            for i in 0..4 {
                let (t0r, t0i) = (*ir.add(bi + i), *ii.add(bi + i));
                let (t1r, t1i) = cmul(*ir.add(qs + bi + i), *ii.add(qs + bi + i), *w1r_p.add(i), *w1i_p.add(i));
                let (t2r, t2i) = cmul(*ir.add(qs2 + bi + i), *ii.add(qs2 + bi + i), *w1r_p.add(4 + i), *w1i_p.add(4 + i));
                let (t3r, t3i) = cmul(*ir.add(qs3 + bi + i), *ii.add(qs3 + bi + i), *w1r_p.add(8 + i), *w1i_p.add(8 + i));
                let (a0r, a0i) = (t0r + t2r, t0i + t2i);
                let (a1r, a1i) = (t0r - t2r, t0i - t2i);
                let (b0r, b0i) = (t1r + t3r, t1i + t3i);
                let (b1r, b1i) = (t1r - t3r, t1i - t3i);
                *or.add(bo + i) = a0r + b0r;
                *oi.add(bo + i) = a0i + b0i;
                *or.add(bo + 4 + i) = a1r + b1i;
                *oi.add(bo + 4 + i) = a1i - b1r;
                *or.add(bo + 8 + i) = a0r - b0r;
                *oi.add(bo + 8 + i) = a0i - b0i;
                *or.add(bo + 12 + i) = a1r - b1i;
                *oi.add(bo + 12 + i) = a1i + b1r;
            }
            k += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn stage_r4(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let (s, q) = (st.s, st.q);
        let qs = q * s;
        let (qs2, qs3) = (2 * qs, 3 * qs);
        let ir = in_re.as_ptr();
        let ii = in_im.as_ptr();
        let or = out_re.as_mut_ptr();
        let oi = out_im.as_mut_ptr();
        let w1r = st.tw_re.as_ptr();
        let w2r = w1r.add(s);
        let w3r = w1r.add(2 * s);
        let w1i = st.tw_im.as_ptr();
        let w2i = w1i.add(s);
        let w3i = w1i.add(2 * s);
        for k in 0..q {
            let bi = k * s;
            let bo = k * 4 * s;
            let mut i = 0;
            while i + 8 <= s {
                let t0r = _mm256_loadu_ps(ir.add(bi + i));
                let t0i = _mm256_loadu_ps(ii.add(bi + i));
                let (t1r, t1i) = cmul8(_mm256_loadu_ps(ir.add(qs + bi + i)), _mm256_loadu_ps(ii.add(qs + bi + i)), _mm256_loadu_ps(w1r.add(i)), _mm256_loadu_ps(w1i.add(i)));
                let (t2r, t2i) = cmul8(_mm256_loadu_ps(ir.add(qs2 + bi + i)), _mm256_loadu_ps(ii.add(qs2 + bi + i)), _mm256_loadu_ps(w2r.add(i)), _mm256_loadu_ps(w2i.add(i)));
                let (t3r, t3i) = cmul8(_mm256_loadu_ps(ir.add(qs3 + bi + i)), _mm256_loadu_ps(ii.add(qs3 + bi + i)), _mm256_loadu_ps(w3r.add(i)), _mm256_loadu_ps(w3i.add(i)));
                let a0r = _mm256_add_ps(t0r, t2r);
                let a0i = _mm256_add_ps(t0i, t2i);
                let a1r = _mm256_sub_ps(t0r, t2r);
                let a1i = _mm256_sub_ps(t0i, t2i);
                let b0r = _mm256_add_ps(t1r, t3r);
                let b0i = _mm256_add_ps(t1i, t3i);
                let b1r = _mm256_sub_ps(t1r, t3r);
                let b1i = _mm256_sub_ps(t1i, t3i);
                _mm256_storeu_ps(or.add(bo + i), _mm256_add_ps(a0r, b0r));
                _mm256_storeu_ps(oi.add(bo + i), _mm256_add_ps(a0i, b0i));
                _mm256_storeu_ps(or.add(bo + s + i), _mm256_add_ps(a1r, b1i));
                _mm256_storeu_ps(oi.add(bo + s + i), _mm256_sub_ps(a1i, b1r));
                _mm256_storeu_ps(or.add(bo + 2 * s + i), _mm256_sub_ps(a0r, b0r));
                _mm256_storeu_ps(oi.add(bo + 2 * s + i), _mm256_sub_ps(a0i, b0i));
                _mm256_storeu_ps(or.add(bo + 3 * s + i), _mm256_sub_ps(a1r, b1i));
                _mm256_storeu_ps(oi.add(bo + 3 * s + i), _mm256_add_ps(a1i, b1r));
                i += 8;
            }
            while i < s {
                let (t0r, t0i) = (*ir.add(bi + i), *ii.add(bi + i));
                let (t1r, t1i) = cmul(*ir.add(qs + bi + i), *ii.add(qs + bi + i), *w1r.add(i), *w1i.add(i));
                let (t2r, t2i) = cmul(*ir.add(qs2 + bi + i), *ii.add(qs2 + bi + i), *w2r.add(i), *w2i.add(i));
                let (t3r, t3i) = cmul(*ir.add(qs3 + bi + i), *ii.add(qs3 + bi + i), *w3r.add(i), *w3i.add(i));
                let (a0r, a0i) = (t0r + t2r, t0i + t2i);
                let (a1r, a1i) = (t0r - t2r, t0i - t2i);
                let (b0r, b0i) = (t1r + t3r, t1i + t3i);
                let (b1r, b1i) = (t1r - t3r, t1i - t3i);
                *or.add(bo + i) = a0r + b0r;
                *oi.add(bo + i) = a0i + b0i;
                *or.add(bo + s + i) = a1r + b1i;
                *oi.add(bo + s + i) = a1i - b1r;
                *or.add(bo + 2 * s + i) = a0r - b0r;
                *oi.add(bo + 2 * s + i) = a0i - b0i;
                *or.add(bo + 3 * s + i) = a1r - b1i;
                *oi.add(bo + 3 * s + i) = a1i + b1r;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn stage_r3(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let (s, q) = (st.s, st.q);
        let qs = q * s;
        let qs2 = 2 * qs;
        let ir = in_re.as_ptr();
        let ii = in_im.as_ptr();
        let or = out_re.as_mut_ptr();
        let oi = out_im.as_mut_ptr();
        let w1r = st.tw_re.as_ptr();
        let w2r = w1r.add(s);
        let w1i = st.tw_im.as_ptr();
        let w2i = w1i.add(s);
        let vc3 = _mm256_set1_ps(C3);
        let vs3 = _mm256_set1_ps(S3);
        for k in 0..q {
            let bi = k * s;
            let bo = k * 3 * s;
            let mut i = 0;
            while i + 8 <= s {
                let t0r = _mm256_loadu_ps(ir.add(bi + i));
                let t0i = _mm256_loadu_ps(ii.add(bi + i));
                let (t1r, t1i) = cmul8(_mm256_loadu_ps(ir.add(qs + bi + i)), _mm256_loadu_ps(ii.add(qs + bi + i)), _mm256_loadu_ps(w1r.add(i)), _mm256_loadu_ps(w1i.add(i)));
                let (t2r, t2i) = cmul8(_mm256_loadu_ps(ir.add(qs2 + bi + i)), _mm256_loadu_ps(ii.add(qs2 + bi + i)), _mm256_loadu_ps(w2r.add(i)), _mm256_loadu_ps(w2i.add(i)));
                let ur = _mm256_add_ps(t1r, t2r);
                let ui = _mm256_add_ps(t1i, t2i);
                let vr = _mm256_sub_ps(t1r, t2r);
                let vi = _mm256_sub_ps(t1i, t2i);
                let mr = _mm256_fmadd_ps(vc3, ur, t0r);
                let mi = _mm256_fmadd_ps(vc3, ui, t0i);
                let dr = _mm256_mul_ps(vs3, vi);
                let di = _mm256_mul_ps(vs3, vr);
                _mm256_storeu_ps(or.add(bo + i), _mm256_add_ps(t0r, ur));
                _mm256_storeu_ps(oi.add(bo + i), _mm256_add_ps(t0i, ui));
                _mm256_storeu_ps(or.add(bo + s + i), _mm256_sub_ps(mr, dr));
                _mm256_storeu_ps(oi.add(bo + s + i), _mm256_add_ps(mi, di));
                _mm256_storeu_ps(or.add(bo + 2 * s + i), _mm256_add_ps(mr, dr));
                _mm256_storeu_ps(oi.add(bo + 2 * s + i), _mm256_sub_ps(mi, di));
                i += 8;
            }
            while i < s {
                let (t0r, t0i) = (*ir.add(bi + i), *ii.add(bi + i));
                let (t1r, t1i) = cmul(*ir.add(qs + bi + i), *ii.add(qs + bi + i), *w1r.add(i), *w1i.add(i));
                let (t2r, t2i) = cmul(*ir.add(qs2 + bi + i), *ii.add(qs2 + bi + i), *w2r.add(i), *w2i.add(i));
                let (ur, ui) = (t1r + t2r, t1i + t2i);
                let (vr, vi) = (t1r - t2r, t1i - t2i);
                let (mr, mi) = (t0r + C3 * ur, t0i + C3 * ui);
                let (dr, di) = (S3 * vi, S3 * vr);
                *or.add(bo + i) = t0r + ur;
                *oi.add(bo + i) = t0i + ui;
                *or.add(bo + s + i) = mr - dr;
                *oi.add(bo + s + i) = mi + di;
                *or.add(bo + 2 * s + i) = mr + dr;
                *oi.add(bo + 2 * s + i) = mi - di;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn stage_r5(st: &Stage, in_re: &[f32], in_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let (s, q) = (st.s, st.q);
        let qs = q * s;
        let (qs2, qs3, qs4) = (2 * qs, 3 * qs, 4 * qs);
        let ir = in_re.as_ptr();
        let ii = in_im.as_ptr();
        let or = out_re.as_mut_ptr();
        let oi = out_im.as_mut_ptr();
        let w1r = st.tw_re.as_ptr();
        let w2r = w1r.add(s);
        let w3r = w1r.add(2 * s);
        let w4r = w1r.add(3 * s);
        let w1i = st.tw_im.as_ptr();
        let w2i = w1i.add(s);
        let w3i = w1i.add(2 * s);
        let w4i = w1i.add(3 * s);
        let vc51 = _mm256_set1_ps(C51);
        let vc52 = _mm256_set1_ps(C52);
        let vs51 = _mm256_set1_ps(S51);
        let vs52 = _mm256_set1_ps(S52);
        for k in 0..q {
            let bi = k * s;
            let bo = k * 5 * s;
            let mut i = 0;
            while i + 8 <= s {
                let t0r = _mm256_loadu_ps(ir.add(bi + i));
                let t0i = _mm256_loadu_ps(ii.add(bi + i));
                let (t1r, t1i) = cmul8(_mm256_loadu_ps(ir.add(qs + bi + i)), _mm256_loadu_ps(ii.add(qs + bi + i)), _mm256_loadu_ps(w1r.add(i)), _mm256_loadu_ps(w1i.add(i)));
                let (t2r, t2i) = cmul8(_mm256_loadu_ps(ir.add(qs2 + bi + i)), _mm256_loadu_ps(ii.add(qs2 + bi + i)), _mm256_loadu_ps(w2r.add(i)), _mm256_loadu_ps(w2i.add(i)));
                let (t3r, t3i) = cmul8(_mm256_loadu_ps(ir.add(qs3 + bi + i)), _mm256_loadu_ps(ii.add(qs3 + bi + i)), _mm256_loadu_ps(w3r.add(i)), _mm256_loadu_ps(w3i.add(i)));
                let (t4r, t4i) = cmul8(_mm256_loadu_ps(ir.add(qs4 + bi + i)), _mm256_loadu_ps(ii.add(qs4 + bi + i)), _mm256_loadu_ps(w4r.add(i)), _mm256_loadu_ps(w4i.add(i)));
                let u1r = _mm256_add_ps(t1r, t4r);
                let u1i = _mm256_add_ps(t1i, t4i);
                let v1r = _mm256_sub_ps(t1r, t4r);
                let v1i = _mm256_sub_ps(t1i, t4i);
                let u2r = _mm256_add_ps(t2r, t3r);
                let u2i = _mm256_add_ps(t2i, t3i);
                let v2r = _mm256_sub_ps(t2r, t3r);
                let v2i = _mm256_sub_ps(t2i, t3i);

                let m1r = _mm256_fmadd_ps(vc52, u2r, _mm256_fmadd_ps(vc51, u1r, t0r));
                let m1i = _mm256_fmadd_ps(vc52, u2i, _mm256_fmadd_ps(vc51, u1i, t0i));
                let m2r = _mm256_fmadd_ps(vc51, u2r, _mm256_fmadd_ps(vc52, u1r, t0r));
                let m2i = _mm256_fmadd_ps(vc51, u2i, _mm256_fmadd_ps(vc52, u1i, t0i));

                let p1r = _mm256_fmadd_ps(vs52, v2r, _mm256_mul_ps(vs51, v1r));
                let p1i = _mm256_fmadd_ps(vs52, v2i, _mm256_mul_ps(vs51, v1i));
                let p2r = _mm256_fnmadd_ps(vs51, v2r, _mm256_mul_ps(vs52, v1r));
                let p2i = _mm256_fnmadd_ps(vs51, v2i, _mm256_mul_ps(vs52, v1i));

                _mm256_storeu_ps(or.add(bo + i), _mm256_add_ps(t0r, _mm256_add_ps(u1r, u2r)));
                _mm256_storeu_ps(oi.add(bo + i), _mm256_add_ps(t0i, _mm256_add_ps(u1i, u2i)));
                _mm256_storeu_ps(or.add(bo + s + i), _mm256_sub_ps(m1r, p1i));
                _mm256_storeu_ps(oi.add(bo + s + i), _mm256_add_ps(m1i, p1r));
                _mm256_storeu_ps(or.add(bo + 2 * s + i), _mm256_sub_ps(m2r, p2i));
                _mm256_storeu_ps(oi.add(bo + 2 * s + i), _mm256_add_ps(m2i, p2r));
                _mm256_storeu_ps(or.add(bo + 3 * s + i), _mm256_add_ps(m2r, p2i));
                _mm256_storeu_ps(oi.add(bo + 3 * s + i), _mm256_sub_ps(m2i, p2r));
                _mm256_storeu_ps(or.add(bo + 4 * s + i), _mm256_add_ps(m1r, p1i));
                _mm256_storeu_ps(oi.add(bo + 4 * s + i), _mm256_sub_ps(m1i, p1r));
                i += 8;
            }
            while i < s {
                let (t0r, t0i) = (*ir.add(bi + i), *ii.add(bi + i));
                let (t1r, t1i) = cmul(*ir.add(qs + bi + i), *ii.add(qs + bi + i), *w1r.add(i), *w1i.add(i));
                let (t2r, t2i) = cmul(*ir.add(qs2 + bi + i), *ii.add(qs2 + bi + i), *w2r.add(i), *w2i.add(i));
                let (t3r, t3i) = cmul(*ir.add(qs3 + bi + i), *ii.add(qs3 + bi + i), *w3r.add(i), *w3i.add(i));
                let (t4r, t4i) = cmul(*ir.add(qs4 + bi + i), *ii.add(qs4 + bi + i), *w4r.add(i), *w4i.add(i));
                let (u1r, u1i) = (t1r + t4r, t1i + t4i);
                let (v1r, v1i) = (t1r - t4r, t1i - t4i);
                let (u2r, u2i) = (t2r + t3r, t2i + t3i);
                let (v2r, v2i) = (t2r - t3r, t2i - t3i);
                let (m1r, m1i) = (t0r + C51 * u1r + C52 * u2r, t0i + C51 * u1i + C52 * u2i);
                let (m2r, m2i) = (t0r + C52 * u1r + C51 * u2r, t0i + C52 * u1i + C51 * u2i);
                let (p1r, p1i) = (S51 * v1r + S52 * v2r, S51 * v1i + S52 * v2i);
                let (p2r, p2i) = (S52 * v1r - S51 * v2r, S52 * v1i - S51 * v2i);
                *or.add(bo + i) = t0r + u1r + u2r;
                *oi.add(bo + i) = t0i + u1i + u2i;
                *or.add(bo + s + i) = m1r - p1i;
                *oi.add(bo + s + i) = m1i + p1r;
                *or.add(bo + 2 * s + i) = m2r - p2i;
                *oi.add(bo + 2 * s + i) = m2i + p2r;
                *or.add(bo + 3 * s + i) = m2r + p2i;
                *oi.add(bo + 3 * s + i) = m2i - p2r;
                *or.add(bo + 4 * s + i) = m1r + p1i;
                *oi.add(bo + 4 * s + i) = m1i - p1r;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dct4_pre_stride1(x: &[f32], pre_re: &[f32], pre_im: &[f32], a_re: &mut [f32], a_im: &mut [f32]) {
        let m = pre_re.len();
        let n = 2 * m;
        let xp = x.as_ptr();
        let pr = pre_re.as_ptr();
        let pi = pre_im.as_ptr();
        let ar = a_re.as_mut_ptr();
        let ai = a_im.as_mut_ptr();
        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let mut k = 0;
        while k + 8 <= m {
            // Load 16 forward samples `x[2k .. 2k+16]` -> extract even lanes `[x[2k], x[2k+2], ..., x[2k+14]]`.
            let f0 = _mm256_loadu_ps(xp.add(2 * k));
            let f1 = _mm256_loadu_ps(xp.add(2 * k + 8));
            let ev = _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(f0, f1)));
            let a = _mm256_castsi256_ps(ev);

            // Load 16 backward samples `x[n - 16 - 2k .. n - 2k]` -> extract odd lanes and reverse to `[x[n-1-2k], ..., x[n-15-2k]]`.
            let b_base = n - 2 * k - 16;
            let b0 = _mm256_loadu_ps(xp.add(b_base));
            let b1 = _mm256_loadu_ps(xp.add(b_base + 8));
            let od = _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(b0, b1)));
            let b = _mm256_permutevar8x32_ps(_mm256_castsi256_ps(od), rev);

            let (re, im) = cmul8(a, b, _mm256_loadu_ps(pr.add(k)), _mm256_loadu_ps(pi.add(k)));
            _mm256_storeu_ps(ar.add(k), re);
            _mm256_storeu_ps(ai.add(k), im);
            k += 8;
        }
        while k < m {
            let (a, b) = (*xp.add(2 * k), *xp.add(n - 1 - 2 * k));
            let (re, im) = cmul(a, b, *pr.add(k), *pi.add(k));
            *ar.add(k) = re;
            *ai.add(k) = im;
            k += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dct4_post(b_re: &[f32], b_im: &[f32], post_re: &[f32], post_im: &[f32], v: &mut [f32]) {
        let m = post_re.len();
        let n = 2 * m;
        let br = b_re.as_ptr();
        let bi = b_im.as_ptr();
        let pr = post_re.as_ptr();
        let pi = post_im.as_ptr();
        let vp = v.as_mut_ptr();
        let mut k = 0;
        while k + 8 <= m {
            let (tr, ti) = cmul8(_mm256_loadu_ps(br.add(k)), _mm256_loadu_ps(bi.add(k)), _mm256_loadu_ps(pr.add(k)), _mm256_loadu_ps(pi.add(k)));
            let mut tr_arr = [0f32; 8];
            let mut ti_arr = [0f32; 8];
            _mm256_storeu_ps(tr_arr.as_mut_ptr(), tr);
            _mm256_storeu_ps(ti_arr.as_mut_ptr(), ti);
            for j in 0..8 {
                let kk = k + j;
                *vp.add(2 * kk) = tr_arr[j];
                *vp.add(n - 1 - 2 * kk) = -ti_arr[j];
            }
            k += 8;
        }
        while k < m {
            let (tr, ti) = cmul(*br.add(k), *bi.add(k), *pr.add(k), *pi.add(k));
            *vp.add(2 * k) = tr;
            *vp.add(n - 1 - 2 * k) = -ti;
            k += 1;
        }
    }
}

#[cfg_attr(not(any(feature = "opus", feature = "vorbis")), allow(dead_code))]
struct Dct4Plan {
    n: usize,
    pre_re: Vec<f32>,
    pre_im: Vec<f32>,
    post_re: Vec<f32>,
    post_im: Vec<f32>,
    fft: Fft,
}

#[cfg_attr(not(any(feature = "opus", feature = "vorbis")), allow(dead_code))]
impl Dct4Plan {
    fn build(n: usize) -> Arc<Self> {
        let m = n / 2;
        let mut pre_re = Vec::with_capacity(m);
        let mut pre_im = Vec::with_capacity(m);
        let mut post_re = Vec::with_capacity(m);
        let mut post_im = Vec::with_capacity(m);
        for k in 0..m {
            let a = -PI * (4 * k + 1) as f64 / (4 * n) as f64;
            pre_re.push(a.cos() as f32);
            pre_im.push(a.sin() as f32);
            let b = -PI * k as f64 / n as f64;
            post_re.push(b.cos() as f32);
            post_im.push(b.sin() as f32);
        }
        Arc::new(Self { n, pre_re, pre_im, post_re, post_im, fft: Fft::new(m) })
    }

    fn cached(n: usize) -> Arc<Self> {
        macro_rules! slot {
            ($val:expr) => {{
                static P: OnceLock<Arc<Dct4Plan>> = OnceLock::new();
                Arc::clone(P.get_or_init(|| Self::build($val)))
            }};
        }
        match n {
            120 => slot!(120),
            240 => slot!(240),
            480 => slot!(480),
            960 => slot!(960),
            32 => slot!(32),
            64 => slot!(64),
            128 => slot!(128),
            256 => slot!(256),
            512 => slot!(512),
            1024 => slot!(1024),
            2048 => slot!(2048),
            4096 => slot!(4096),
            _ => Self::build(n),
        }
    }
}

#[cfg_attr(not(any(feature = "opus", feature = "vorbis")), allow(dead_code))]
pub struct Dct4 {
    plan: Arc<Dct4Plan>,
    a_re: Vec<f32>,
    a_im: Vec<f32>,
    b_re: Vec<f32>,
    b_im: Vec<f32>,
}

#[cfg_attr(not(any(feature = "opus", feature = "vorbis")), allow(dead_code))]
impl Dct4 {
    pub fn new(n: usize) -> Self {
        let m = n / 2;
        Self { plan: Dct4Plan::cached(n), a_re: vec![0.0; m], a_im: vec![0.0; m], b_re: vec![0.0; m], b_im: vec![0.0; m] }
    }

    /// `v[m] = sum_k x[k * stride] cos(pi/n (m + 1/2)(k + 1/2))` for `m` in `0..n`.
    pub fn run(&mut self, x: &[f32], stride: usize, v: &mut [f32]) {
        let plan = &self.plan;
        let (n, m) = (plan.n, plan.n / 2);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = plan.fft.use_avx2_fma;
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        if stride == 1 && use_avx2 && m >= 8 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: AVX2+FMA verified at plan creation; `x.len() >= n`.
            unsafe {
                avx2::dct4_pre_stride1(x, &plan.pre_re, &plan.pre_im, &mut self.a_re, &mut self.a_im);
            }
        } else {
            for k in 0..m {
                let (a, b) = (x[2 * k * stride], x[(n - 1 - 2 * k) * stride]);
                let (re, im) = cmul(a, b, plan.pre_re[k], plan.pre_im[k]);
                self.a_re[k] = re;
                self.a_im[k] = im;
            }
        }
        let in_b = plan.fft.run_soa(&mut self.a_re, &mut self.a_im, &mut self.b_re, &mut self.b_im);
        let (ore, oim) = if in_b { (&self.b_re[..], &self.b_im[..]) } else { (&self.a_re[..], &self.a_im[..]) };
        if use_avx2 && m >= 8 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: AVX2+FMA verified; `v.len() >= n`.
            unsafe {
                avx2::dct4_post(ore, oim, &plan.post_re, &plan.post_im, v);
            }
        } else {
            for k in 0..m {
                let (tr, ti) = cmul(ore[k], oim[k], plan.post_re[k], plan.post_im[k]);
                v[2 * k] = tr;
                v[n - 1 - 2 * k] = -ti;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct4_matches_the_definition_for_every_celt_size() {
        for n in [120usize, 240, 480, 960, 64, 256, 1024] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 13) as f32 - 6.0) / 9.0).collect();
            let mut v = vec![0f32; n];
            Dct4::new(n).run(&x, 1, &mut v);
            for m in (0..n).step_by(7) {
                let want: f64 = (0..n).map(|k| x[k] as f64 * (PI / n as f64 * (m as f64 + 0.5) * (k as f64 + 0.5)).cos()).sum();
                assert!((v[m] as f64 - want).abs() < 2e-3, "n={n} m={m}: {} vs {want}", v[m]);
            }
        }
    }

    #[test]
    fn a_stride_picks_every_nth_coefficient() {
        let n = 120;
        let x: Vec<f32> = (0..n * 3).map(|i| (i % 17) as f32 - 8.0).collect();
        let every: Vec<f32> = x.iter().step_by(3).copied().collect();
        let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
        let mut d = Dct4::new(n);
        d.run(&x, 3, &mut a);
        d.run(&every, 1, &mut b);
        for i in 0..n {
            assert!((a[i] - b[i]).abs() < 1e-4, "i={i}: {} vs {}", a[i], b[i]);
        }
    }
}
