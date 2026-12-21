//! Sample-rate conversion: a polyphase windowed-sinc filter for any ratio of two rates.
//!
//! Each output sample is the input convolved with a Kaiser-windowed sinc centred on the output's
//! instant, so there is no delay. The cut-off is the lower of the two Nyquist frequencies, which
//! keeps anything above it from aliasing when the rate goes down. One set of filter taps is
//! precomputed per fractional position (`L` of them for a ratio `L / M`).

mod stream;

pub use stream::StreamResampler;

#[cfg(feature = "filters")]
use ironav_core::{AudioFrame, Error, Filter, Frame, Result, StreamParams};
use std::f64::consts::PI;

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    #[cfg(feature = "filters")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum256_pd(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let s = _mm_add_pd(lo, hi);
        let s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
        _mm_cvtsd_f64(s)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    #[cfg(feature = "filters")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= n {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i + 4)), _mm256_loadu_pd(bp.add(i + 4)), s1);
            i += 8;
        }
        while i + 4 <= n {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), s0);
            i += 4;
        }
        let mut sum = hsum256_pd(_mm256_add_pd(s0, s1));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16)), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24)), s3);
            i += 32;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            i += 8;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
}

#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(feature = "filters")]
#[inline]
fn dot_f64(a: &[f64], b: &[f64], avx2: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: AVX2+FMA checked by caller, `a.len() == b.len()`.
        return unsafe { simd::dot_f64(a, b) };
    }
    let _ = avx2;
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32], avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: AVX2+FMA checked by caller, `a.len() == b.len()`.
        return unsafe { simd::dot_f32(a, b) };
    }
    let _ = avx2;
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Stateless parallel planar `f32` batch resampler matching [`Resample`] and [`StreamResampler`]'s
/// exact Kaiser-windowed polyphase sinc filter.
pub fn resample_planar_f32(input: &[Vec<f32>], in_rate: u32, out_rate: u32) -> Vec<Vec<f32>> {
    if in_rate == out_rate || input.is_empty() || input[0].is_empty() {
        return input.to_vec();
    }
    let channels = input.len();
    let total_in = input[0].len();
    let (l, m, half, table_f64) = design(in_rate, out_rate);
    let taps = 2 * half;
    let table: Vec<f32> = table_f64.iter().map(|&c| c as f32).collect();
    let total_out = (total_in as u64 * l as u64).div_ceil(m as u64) as usize;
    let lead = half - 1;
    let mut padded: Vec<Vec<f32>> = Vec::with_capacity(channels);
    for ch in input {
        let mut buf = vec![0f32; total_in + taps];
        buf[lead..lead + total_in].copy_from_slice(ch);
        padded.push(buf);
    }

    let mut out: Vec<Vec<f32>> = (0..channels).map(|_| vec![0f32; total_out]).collect();
    let avx2 = has_avx2_fma();
    let step_i = m / l;
    let step_p = m % l;

    let run_range = |j0: usize, j1: usize, out_ptrs: &[usize]| {
        let pos0 = j0 as u64 * m as u64;
        let mut i0 = (pos0 / l as u64) as usize;
        let mut p = (pos0 % l as u64) as usize;
        for j in j0..j1 {
            let row = &table[p * taps..(p + 1) * taps];
            for c in 0..channels {
                let v = dot_f32(&padded[c][i0..i0 + taps], row, avx2);
                // SAFETY: each worker writes strictly disjoint `[j0..j1)` slices of `out[c]`.
                unsafe { *(out_ptrs[c] as *mut f32).add(j) = v };
            }
            i0 += step_i;
            p += step_p;
            if p >= l {
                p -= l;
                i0 += 1;
            }
        }
    };

    let out_ptrs: Vec<usize> = out.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let threads = crate::pool::threads().max(1);
    if threads <= 1 || total_out < 16_384 {
        run_range(0, total_out, &out_ptrs);
    } else {
        let workers = threads.min(total_out / 4096).max(1);
        let chunk = total_out.div_ceil(workers);
        crate::pool::run(workers, |wid| {
            let j0 = wid * chunk;
            let j1 = (j0 + chunk).min(total_out);
            if j0 < j1 {
                run_range(j0, j1, &out_ptrs);
            }
        });
    }
    out
}

/// Input samples on each side of the centre in the passband, before widening for a lower cut-off.
const HALF_WIDTH: f64 = 16.0;
const KAISER_BETA: f64 = 9.0;

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    let q = x * x / 4.0;
    for k in 1..60 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-18 {
            break;
        }
    }
    sum
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

// The `Resample` filter: the sample-rate conversion behind the registry's `resample` entry.
#[cfg(feature = "filters")]
struct State {
    channels: usize,
    /// Output samples per `m` input samples.
    l: usize,
    m: usize,
    taps: usize,
    /// `l` rows of `taps` coefficients.
    table: Vec<f64>,
    /// Input samples not yet out of reach of a future output, per channel, from index `base`.
    hist: Vec<Vec<f64>>,
    base: i64,
    /// Index of the next output sample.
    next: i64,
    /// Input samples received per channel.
    received: i64,
    in_rate: u32,
    started: bool,
}

/// The filter for a conversion: `(l, m, half, table)`, where `l / m` is the output samples per
/// input sample in lowest terms, `half` the input samples on each side of an output's instant,
/// and `table` the `l` rows of `2 * half` coefficients, one row per fractional position.
pub(crate) fn design(in_rate: u32, out_rate: u32) -> (usize, usize, usize, Vec<f64>) {
    {
        let g = gcd(in_rate as u64, out_rate as u64);
        let (l, m) = ((out_rate as u64 / g) as usize, (in_rate as u64 / g) as usize);
        // the cut-off, as a fraction of the input's Nyquist frequency
        let fc = (out_rate as f64 / in_rate as f64).min(1.0);
        let half = (HALF_WIDTH / fc).ceil() as usize;
        let taps = 2 * half;
        let norm = bessel_i0(KAISER_BETA);
        let mut table = vec![0.0; l * taps];
        for p in 0..l {
            let frac = p as f64 / l as f64;
            let row = &mut table[p * taps..(p + 1) * taps];
            for (k, c) in row.iter_mut().enumerate() {
                let tau = frac + half as f64 - 1.0 - k as f64;
                let x = fc * tau;
                let sinc = if x.abs() < 1e-12 { 1.0 } else { (PI * x).sin() / (PI * x) };
                let r = tau / half as f64;
                let win = if r.abs() >= 1.0 { 0.0 } else { bessel_i0(KAISER_BETA * (1.0 - r * r).sqrt()) / norm };
                *c = fc * sinc * win;
            }
            let sum: f64 = row.iter().sum();
            for c in row.iter_mut() {
                *c /= sum;
            }
        }
        (l, m, half, table)
    }
}

#[cfg(feature = "filters")]
impl State {
    fn new(in_rate: u32, out_rate: u32, channels: usize) -> Self {
        let (l, m, half, table) = design(in_rate, out_rate);
        Self { channels, l, m, taps: 2 * half, table, hist: vec![Vec::new(); channels], base: -(half as i64 - 1), next: 0, received: 0, in_rate, started: false }
    }

    fn half(&self) -> i64 {
        (self.taps / 2) as i64
    }

    /// Append interleaved input and return the output samples that are now complete, interleaved.
    /// `limit` stops at that output index (for the end of the stream).
    fn run(&mut self, input: &[f64], limit: Option<i64>) -> Vec<f64> {
        let ch = self.channels;
        if !self.started {
            self.started = true;
            // before the first sample the signal is zero
            let lead = (self.half() - 1) as usize;
            for h in self.hist.iter_mut() {
                h.resize(lead, 0.0);
            }
        }
        for (c, h) in self.hist.iter_mut().enumerate() {
            h.extend(input.iter().skip(c).step_by(ch));
        }
        self.received += (input.len() / ch) as i64;
        let mut out = Vec::new();
        let avx2 = has_avx2_fma();
        let have = self.base + self.hist[0].len() as i64;
        let half = self.half();
        let l = self.l as i64;
        let m = self.m as i64;
        let step_i = m / l;
        let step_p = (m % l) as usize;
        let pos0 = self.next * m;
        let mut i0 = pos0 / l;
        let mut p = (pos0 % l) as usize;
        loop {
            if limit.is_some_and(|lim| self.next >= lim) {
                break;
            }
            // the window covers input i0 - half + 1 ..= i0 + half; it must all have arrived
            if i0 + half >= have {
                break;
            }
            let first = (i0 - half + 1 - self.base) as usize;
            let row = &self.table[p * self.taps..(p + 1) * self.taps];
            for h in &self.hist {
                out.push(dot_f64(&h[first..first + self.taps], row, avx2));
            }
            self.next += 1;
            i0 += step_i;
            p += step_p;
            if p >= self.l {
                p -= self.l;
                i0 += 1;
            }
        }
        // forget what no later output reaches
        let pos = self.next * self.m as i64;
        let keep_from = pos / self.l as i64 - self.half() + 1;
        let drop = (keep_from - self.base).max(0) as usize;
        if drop > 0 {
            for h in self.hist.iter_mut() {
                h.drain(..drop.min(h.len()));
            }
            self.base += drop as i64;
        }
        out
    }
}

/// The `resample` filter.
#[cfg(feature = "filters")]
pub struct Resample {
    pub rate: u32,
    state: Option<State>,
}

#[cfg(feature = "filters")]
impl Resample {
    pub fn new(rate: u32) -> Self {
        Self { rate, state: None }
    }
}

#[cfg(feature = "filters")]
impl Filter for Resample {
    fn output_params(&self, input: &StreamParams) -> StreamParams {
        match input {
            StreamParams::Audio { channels, .. } => StreamParams::Audio { sample_rate: self.rate, channels: *channels },
            other => other.clone(),
        }
    }

    fn process(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        let Frame::Audio(a) = frame else {
            return Err(Error::invalid_input("the resample filter received a video frame"));
        };
        if a.sample_rate == self.rate {
            return Ok(vec![Frame::Audio(a)]);
        }
        let channels = a.channels as usize;
        let st = self.state.get_or_insert_with(|| State::new(a.sample_rate, self.rate, channels));
        if st.channels != channels || st.in_rate != a.sample_rate {
            return Err(Error::invalid_input("the audio changed sample rate or channel count mid-stream"));
        }
        let first = st.next;
        let samples = st.run(&a.samples, None);
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: self.rate, channels: a.channels, pts: first, samples })])
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        let Some(st) = self.state.as_mut() else { return Ok(Vec::new()) };
        // as many output samples as the input's length asks for; the window needs zeros past its end
        let total = (st.received * st.l as i64 + st.m as i64 - 1) / st.m as i64;
        let first = st.next;
        let zeros = vec![0.0; st.taps * st.channels];
        let samples = st.run(&zeros, Some(total));
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: self.rate, channels: st.channels as u16, pts: first, samples })])
    }
}

#[cfg(all(test, feature = "filters"))]
mod tests {
    use super::*;

    fn run(rate_in: u32, rate_out: u32, hz: f64, secs: f64) -> Vec<f64> {
        let n = (rate_in as f64 * secs) as usize;
        let x: Vec<f64> = (0..n).map(|i| 0.5 * (2.0 * PI * hz * i as f64 / rate_in as f64).sin()).collect();
        let mut f = Resample::new(rate_out);
        let mut out = Vec::new();
        for chunk in x.chunks(1000) {
            for fr in f.process(Frame::Audio(AudioFrame { sample_rate: rate_in, channels: 1, pts: 0, samples: chunk.to_vec() })).unwrap() {
                let Frame::Audio(a) = fr else { panic!() };
                out.extend(a.samples);
            }
        }
        for fr in f.flush().unwrap() {
            let Frame::Audio(a) = fr else { panic!() };
            out.extend(a.samples);
        }
        out
    }

    #[test]
    fn a_tone_keeps_its_frequency_phase_and_length() {
        for (a, b) in [(44_100u32, 48_000u32), (48_000, 44_100), (22_050, 48_000), (96_000, 48_000), (8_000, 48_000), (48_000, 16_000)] {
            let hz = 1000.0;
            let out = run(a, b, hz, 0.5);
            let want = (a as f64 * 0.5 * b as f64 / a as f64).ceil() as usize;
            assert_eq!(out.len(), want, "{a}->{b}");
            // away from the ends the output is the same sinusoid, sampled at the new rate
            for (j, &v) in out.iter().enumerate().skip(200).take(out.len() - 400) {
                let want = 0.5 * (2.0 * PI * hz * j as f64 / b as f64).sin();
                assert!((v - want).abs() < 2e-3, "{a}->{b} sample {j}: {v} vs {want}");
            }
        }
    }

    #[test]
    fn what_the_new_rate_cannot_hold_is_removed_not_aliased() {
        // 30 kHz at 96 kHz has no place at 48 kHz (Nyquist 24 kHz) and must not fold down to 18 kHz
        let out = run(96_000, 48_000, 30_000.0, 0.2);
        let peak = out.iter().skip(200).take(out.len() - 400).fold(0f64, |m, v| m.max(v.abs()));
        assert!(peak < 0.01, "{peak}");
    }
}
