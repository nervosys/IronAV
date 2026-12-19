//! The encoder's pitch pre-filter: a comb filter that takes out the signal's pitch before the
//! transform, so the bands code what is left; the decoder's post-filter puts it back. Voiced
//! speech gains most, since its harmonics would otherwise spread bits over every band.

use super::*;

/// The longest pitch period the filter takes, in samples, and the history it keeps.
pub const MAX_PERIOD: usize = 1024;
const MIN_PERIOD: usize = POSTFILTER_MINPERIOD as usize;

/// What the decoder needs to undo a frame's pre-filter: the period, the gain (0 to 7, for
/// 3/32 to 24/32) and the tap set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchParams {
    pub period: usize,
    pub qg: u32,
    pub tapset: usize,
}

/// The pre-filter's state: the unfiltered history and the filter the last frame used.
pub struct Prefilter {
    hist: [Vec<f32>; 2],
    /// History and frame together, unfiltered, per channel.
    pre: [Vec<f32>; 2],
    period: usize,
    gain: f32,
    tapset: usize,
}

impl Default for Prefilter {
    fn default() -> Self {
        Self {
            hist: [vec![0.0; MAX_PERIOD], vec![0.0; MAX_PERIOD]],
            pre: [vec![0.0; MAX_PERIOD + MAX_FRAME], vec![0.0; MAX_PERIOD + MAX_FRAME]],
            period: MIN_PERIOD,
            gain: 0.0,
            tapset: 0,
        }
    }
}

impl Prefilter {
    /// Starts again from no filtering, as a decoder's post-filter does after a reset, keeping
    /// the input's history.
    pub fn restart(&mut self) {
        (self.period, self.gain, self.tapset) = (MIN_PERIOD, 0.0, 0);
    }

    /// Keeps the input's history up to date over a frame of `n` samples (each slice as
    /// [`run`](Self::run) takes it) that is coded without the pre-filter.
    pub fn skip(&mut self, sig: &[&[f32]], n: usize) {
        for (h, s) in self.hist.iter_mut().zip(sig) {
            let x = &s[OVERLAP..OVERLAP + n];
            if n >= MAX_PERIOD {
                h.copy_from_slice(&x[n - MAX_PERIOD..]);
            } else {
                h.copy_within(n.., 0);
                h[MAX_PERIOD - n..].copy_from_slice(x);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn corr(x: &[f32], y: &[f32]) -> (f32, f32, f32) {
        let n = x.len().min(y.len());
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let mut sxy = _mm256_setzero_ps();
        let mut sxx = _mm256_setzero_ps();
        let mut syy = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let a = _mm256_loadu_ps(xp.add(i));
            let b = _mm256_loadu_ps(yp.add(i));
            sxy = _mm256_fmadd_ps(a, b, sxy);
            sxx = _mm256_fmadd_ps(a, a, sxx);
            syy = _mm256_fmadd_ps(b, b, syy);
            i += 8;
        }
        let mut xy = hsum256(sxy);
        let mut xx = hsum256(sxx);
        let mut yy = hsum256(syy);
        while i < n {
            let a = *xp.add(i);
            let b = *yp.add(i);
            xy += a * b;
            xx += a * a;
            yy += b * b;
            i += 1;
        }
        (xy, xx, yy)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(yp.add(i)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 8)), _mm256_loadu_ps(yp.add(i + 8)), s1);
            i += 16;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(yp.add(i)), s0);
            i += 8;
        }
        let mut sum = hsum256(_mm256_add_ps(s0, s1));
        while i < n {
            sum += *xp.add(i) * *yp.add(i);
            i += 1;
        }
        sum
    }

    /// 4-lag cross-correlation: computes `dot(x, y[start..]), dot(x, y[start-1..]), dot(x, y[start-2..]), dot(x, y[start-3..])`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn xcorr4(x: &[f32], y_base: *const f32) -> [f32; 4] {
        let n = x.len();
        let xp = x.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let vx = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y_base.add(i)), a0);
            a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y_base.sub(1).add(i)), a1);
            a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y_base.sub(2).add(i)), a2);
            a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y_base.sub(3).add(i)), a3);
            i += 8;
        }
        let mut r = [hsum256(a0), hsum256(a1), hsum256(a2), hsum256(a3)];
        while i < n {
            let vx = *xp.add(i);
            r[0] += vx * *y_base.add(i);
            r[1] += vx * *y_base.sub(1).add(i);
            r[2] += vx * *y_base.sub(2).add(i);
            r[3] += vx * *y_base.sub(3).add(i);
            i += 1;
        }
        r
    }

    /// Steady-state comb filter tail `y[i] = x[base + i] + b0*x[d+i] + b1*(x[d+i+1]+x[d+i-1]) + b2*(x[d+i+2]+x[d+i-2])`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn comb_steady(y: &mut [f32], x: &[f32], base: usize, t1: usize, b: [f32; 3], start: usize) {
        let n = y.len();
        let yp = y.as_mut_ptr();
        let xp = x.as_ptr();
        let d = base - t1;
        let vb0 = _mm256_set1_ps(b[0]);
        let vb1 = _mm256_set1_ps(b[1]);
        let vb2 = _mm256_set1_ps(b[2]);
        let mut i = start;
        while i + 8 <= n {
            let cur = _mm256_loadu_ps(xp.add(base + i));
            let xm2 = _mm256_loadu_ps(xp.add(d + i - 2));
            let xm1 = _mm256_loadu_ps(xp.add(d + i - 1));
            let x0 = _mm256_loadu_ps(xp.add(d + i));
            let xp1 = _mm256_loadu_ps(xp.add(d + i + 1));
            let xp2 = _mm256_loadu_ps(xp.add(d + i + 2));
            let acc = _mm256_fmadd_ps(vb0, x0, cur);
            let acc = _mm256_fmadd_ps(vb1, _mm256_add_ps(xp1, xm1), acc);
            let acc = _mm256_fmadd_ps(vb2, _mm256_add_ps(xp2, xm2), acc);
            _mm256_storeu_ps(yp.add(i), acc);
            i += 8;
        }
        while i < n {
            let di = d + i;
            *yp.add(i) = *xp.add(base + i) + b[0] * *xp.add(di) + b[1] * (*xp.add(di + 1) + *xp.add(di - 1)) + b[2] * (*xp.add(di + 2) + *xp.add(di - 2));
            i += 1;
        }
    }
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `x . y` and the energies of both.
#[inline]
fn corr(x: &[f32], y: &[f32], avx2: bool) -> (f32, f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: AVX2+FMA checked by caller.
        return unsafe { simd::corr(x, y) };
    }
    let _ = avx2;
    let (mut xy, mut xx, mut yy) = (0f32, 0f32, 0f32);
    for (a, b) in x.iter().zip(y) {
        xy += a * b;
        xx += a * a;
        yy += b * b;
    }
    (xy, xx, yy)
}

#[inline]
fn dot(x: &[f32], y: &[f32], avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: AVX2+FMA checked by caller.
        return unsafe { simd::dot(x, y) };
    }
    let _ = avx2;
    let mut s = 0f32;
    for (a, b) in x.iter().zip(y) {
        s += a * b;
    }
    s
}

/// How well the frame (from `at` in `x`, `n` long) matches itself `t` earlier, as a gain from 0 to 1.
#[inline]
fn pitch_gain(x: &[f32], at: usize, n: usize, t: usize, avx2: bool) -> f32 {
    let (xy, xx, yy) = corr(&x[at..at + n], &x[at - t..at - t + n], avx2);
    if xy <= 0.0 {
        0.0
    } else {
        (xy / (1.0 + xx * yy).sqrt()).min(1.0)
    }
}

/// Stateless 4x-decimated (12 kHz) coarse + 24 kHz + 48 kHz refined pitch search on `pre`
/// (`channels` slices each of length `>= MAX_PERIOD + n`, where `MAX_PERIOD` is history).
/// Allocates nothing.
pub fn search_raw(pre: &[&[f32]], n: usize) -> (usize, f32) {
    let channels = pre.len();
    let avx2 = has_avx2_fma();
    let total = MAX_PERIOD + n;

    // Mix channels to mono at 48 kHz first (reused for both decimation and full-rate refinement).
    let mut mix = [0f32; MAX_PERIOD + MAX_FRAME];
    if channels == 1 {
        mix[..total].copy_from_slice(&pre[0][..total]);
    } else {
        let (a, b) = (&pre[0][..total], &pre[1][..total]);
        for i in 0..total {
            mix[i] = a[i] + b[i];
        }
    }

    // 2x decimation (24 kHz) with [0.25, 0.5, 0.25] low-pass.
    let len2 = total / 2;
    let mut low2 = [0f32; (MAX_PERIOD + MAX_FRAME) / 2];
    low2[0] = 0.5 * mix[0] + 0.25 * mix[1];
    for i in 1..len2 {
        let k = 2 * i;
        low2[i] = 0.5 * mix[k] + 0.25 * (mix[k - 1] + mix[k + 1]);
    }

    // 4x decimation (12 kHz) with [0.25, 0.5, 0.25] low-pass.
    let len4 = len2 / 2;
    let mut low4 = [0f32; (MAX_PERIOD + MAX_FRAME) / 4];
    low4[0] = 0.5 * low2[0] + 0.25 * low2[1];
    for i in 1..len4 {
        let k = 2 * i;
        low4[i] = 0.5 * low2[k] + 0.25 * (low2[k - 1] + low2[k + 1]);
    }

    let (at4, m4) = (MAX_PERIOD / 4, n / 4);
    let target4 = &low4[at4..at4 + m4];
    let t4_min = (MIN_PERIOD / 4).max(1); // 3
    let t4_max = MAX_PERIOD / 4 - 1; // 255

    // Keep top-2 coarse candidates at 12 kHz using O(1) sliding energy + 4-lag AVX2+FMA xcorr.
    let mut best0 = (0usize, 0f32);
    let mut best1 = (0usize, 0f32);
    let mut yy = dot(&low4[at4 - t4_min..at4 - t4_min + m4], &low4[at4 - t4_min..at4 - t4_min + m4], avx2);
    let mut t4 = t4_min;
    let mut slide_count = 0usize;
    while t4 < t4_max {
        if t4 + 4 <= t4_max {
            let xys = {
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: `at4 - t4 - 3 >= at4 - (t4_max - 1) >= 1` and `at4 - t4 + m4 <= len4`.
                    unsafe { simd::xcorr4(target4, low4.as_ptr().add(at4 - t4)) }
                } else {
                    [
                        dot(target4, &low4[at4 - t4..at4 - t4 + m4], false),
                        dot(target4, &low4[at4 - t4 - 1..at4 - t4 - 1 + m4], false),
                        dot(target4, &low4[at4 - t4 - 2..at4 - t4 - 2 + m4], false),
                        dot(target4, &low4[at4 - t4 - 3..at4 - t4 - 3 + m4], false),
                    ]
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    [
                        dot(target4, &low4[at4 - t4..at4 - t4 + m4], false),
                        dot(target4, &low4[at4 - t4 - 1..at4 - t4 - 1 + m4], false),
                        dot(target4, &low4[at4 - t4 - 2..at4 - t4 - 2 + m4], false),
                        dot(target4, &low4[at4 - t4 - 3..at4 - t4 - 3 + m4], false),
                    ]
                }
            };
            for (k, &xy) in xys.iter().enumerate() {
                let lag = t4 + k;
                if xy > 0.0 {
                    let score = xy * xy / (yy.max(0.0) + 1e-9);
                    if score > best0.1 {
                        best1 = best0;
                        best0 = (lag, score);
                    } else if score > best1.1 {
                        best1 = (lag, score);
                    }
                }
                if lag + 1 < t4_max {
                    let enter = low4[at4 - (lag + 1)];
                    let leave = low4[at4 - (lag + 1) + m4];
                    yy = (yy + enter * enter - leave * leave).max(0.0);
                }
            }
            t4 += 4;
            slide_count += 4;
            if slide_count >= 64 && t4 < t4_max {
                yy = dot(&low4[at4 - t4..at4 - t4 + m4], &low4[at4 - t4..at4 - t4 + m4], avx2);
                slide_count = 0;
            }
        } else {
            let xy = dot(target4, &low4[at4 - t4..at4 - t4 + m4], avx2);
            if xy > 0.0 {
                let score = xy * xy / (yy.max(0.0) + 1e-9);
                if score > best0.1 {
                    best1 = best0;
                    best0 = (t4, score);
                } else if score > best1.1 {
                    best1 = (t4, score);
                }
            }
            t4 += 1;
            if t4 < t4_max {
                let enter = low4[at4 - t4];
                let leave = low4[at4 - t4 + m4];
                yy = (yy + enter * enter - leave * leave).max(0.0);
            }
        }
    }

    if best0.0 == 0 {
        return (MIN_PERIOD, 0.0);
    }

    // Refine top-2 candidates at 24 kHz (`+-2` lags around `2 * best`).
    let (at2, m2) = (MAX_PERIOD / 2, n / 2);
    let target2 = &low2[at2..at2 + m2];
    let mut best2 = (0usize, 0f32);
    for &(c4, _) in &[best0, best1] {
        if c4 == 0 {
            continue;
        }
        let lo = (2 * c4).saturating_sub(2).max(MIN_PERIOD / 2);
        let hi = (2 * c4 + 2).min(MAX_PERIOD / 2 - 2);
        for lag2 in lo..=hi {
            let (xy, _, yy2) = corr(target2, &low2[at2 - lag2..at2 - lag2 + m2], avx2);
            if xy > 0.0 {
                let score = xy * xy / (yy2 + 1e-9);
                if score > best2.1 {
                    best2 = (lag2, score);
                }
            }
        }
    }
    if best2.0 == 0 {
        return (MIN_PERIOD, 0.0);
    }

    // Refine at 48 kHz (`+-2` around `2 * best2`).
    let mut t = (2 * best2.0).clamp(MIN_PERIOD, MAX_PERIOD - 2);
    let mut g = pitch_gain(&mix, MAX_PERIOD, n, t, avx2);
    for cand in (2 * best2.0).saturating_sub(2).max(MIN_PERIOD)..=(2 * best2.0 + 2).min(MAX_PERIOD - 2) {
        let gc = pitch_gain(&mix, MAX_PERIOD, n, cand, avx2);
        if gc > g {
            (t, g) = (cand, gc);
        }
    }

    // A multiple of the true period matches nearly as well; take the shortest that does.
    for k in (2..=6).rev() {
        let s = (t + k / 2) / k;
        if s < MIN_PERIOD {
            continue;
        }
        let mut gs = 0f32;
        let mut ts = s;
        for cand in s.saturating_sub(1).max(MIN_PERIOD)..=(s + 1).min(MAX_PERIOD - 2) {
            let gc = pitch_gain(&mix, MAX_PERIOD, n, cand, avx2);
            if gc > gs {
                (ts, gs) = (cand, gc);
            }
        }
        if gs > 0.85 * g {
            (t, g) = (ts, gs);
            break;
        }
    }
    (t, g)
}

/// Hysteresis state machine for pitch pre-filter decisions (sequential, ~5 ns/frame).
pub struct PitchHysteresis {
    period: usize,
    gain: f32,
    tapset: usize,
}

impl Default for PitchHysteresis {
    fn default() -> Self {
        Self { period: MIN_PERIOD, gain: 0.0, tapset: 0 }
    }
}

/// Decision returned by [`PitchHysteresis::step`] for applying the comb filter to one frame.
#[derive(Clone, Copy)]
pub struct CombStep {
    pub params: Option<PitchParams>,
    pub t: (usize, usize),
    pub g: (f32, f32),
    pub tapset: (usize, usize),
}

impl PitchHysteresis {
    pub fn step(&mut self, raw_period: usize, raw_gain: f32, enabled: bool, bytes: usize) -> CombStep {
        let (mut period, mut gain) = if enabled { (raw_period, raw_gain) } else { (MIN_PERIOD, 0.0) };
        period = period.clamp(MIN_PERIOD, MAX_PERIOD - 2);
        gain *= 0.7;
        // libopus's thresholds: harder to turn on for a new period or a small frame
        let mut threshold = 0.2f32;
        if period.abs_diff(self.period) * 10 > period {
            threshold += 0.2;
        }
        if bytes < 25 {
            threshold += 0.1;
        }
        if bytes < 35 {
            threshold += 0.1;
        }
        if self.gain > 0.4 {
            threshold -= 0.1;
        }
        if self.gain > 0.55 {
            threshold -= 0.1;
        }
        threshold = threshold.max(0.2);
        let params = if gain < threshold {
            gain = 0.0;
            None
        } else {
            if (gain - self.gain).abs() < 0.1 {
                gain = self.gain;
            }
            let qg = ((0.5 + gain * 32.0 / 3.0).floor() as i32 - 1).clamp(0, 7) as u32;
            gain = 0.09375 * (qg + 1) as f32;
            Some(PitchParams { period, qg, tapset: 0 })
        };
        let tapset = 0;
        let step = CombStep { params, t: (self.period, period), g: (-self.gain, -gain), tapset: (self.tapset, tapset) };
        (self.period, self.gain, self.tapset) = (period, gain, tapset);
        step
    }
}

impl Prefilter {
    /// Filters the `n` new samples of each channel in `sig` (after its `OVERLAP` samples of the
    /// last frame) in place, and says how, or `None` when it is off. `enabled` is false when the
    /// frame has too few bits for the parameters or is silent: the filter then fades out.
    pub fn run(&mut self, sig: &mut [&mut [f32]], n: usize, enabled: bool, bytes: usize) -> Option<PitchParams> {
        let channels = sig.len();
        for c in 0..channels {
            self.pre[c][..MAX_PERIOD].copy_from_slice(&self.hist[c]);
            self.pre[c][MAX_PERIOD..MAX_PERIOD + n].copy_from_slice(&sig[c][OVERLAP..OVERLAP + n]);
        }
        let (raw_period, raw_gain) = if enabled {
            let refs: [&[f32]; 2] = [&self.pre[0], &self.pre[1]];
            search_raw(&refs[..channels], n)
        } else {
            (MIN_PERIOD, 0.0)
        };
        let mut hyst = PitchHysteresis { period: self.period, gain: self.gain, tapset: self.tapset };
        let step = hyst.step(raw_period, raw_gain, enabled, bytes);
        (self.period, self.gain, self.tapset) = (hyst.period, hyst.gain, hyst.tapset);
        for c in 0..channels {
            comb(&mut sig[c][OVERLAP..OVERLAP + n], &self.pre[c], MAX_PERIOD, step.t, step.g, step.tapset);
            self.hist[c].copy_from_slice(&self.pre[c][n..n + MAX_PERIOD]);
        }
        step.params
    }
}

/// `y = x + g * (taps around x[i - T])`, changing from the old period, gain and tap set to the
/// new over the window's overlap. `x` is read from `base` on; `y` holds as many samples.
pub fn comb(y: &mut [f32], x: &[f32], base: usize, t: (usize, usize), g: (f32, f32), tapset: (usize, usize)) {
    let n = y.len();
    if g.0 == 0.0 && g.1 == 0.0 {
        y.copy_from_slice(&x[base..base + n]);
        return;
    }
    let (t0, t1) = (t.0.max(MIN_PERIOD), t.1.max(MIN_PERIOD));
    let tap = |s: usize, gain: f32| [gain * CELT_POSTFILTER_TAPS[s][0], gain * CELT_POSTFILTER_TAPS[s][1], gain * CELT_POSTFILTER_TAPS[s][2]];
    let (a, b) = (tap(tapset.0, g.0), tap(tapset.1, g.1));
    let at = |i: usize, back: usize, k: isize| x[((base + i - back) as isize + k) as usize];
    let overlap = if g.0 == g.1 && t0 == t1 && tapset.0 == tapset.1 { 0 } else { OVERLAP.min(n) };
    for i in 0..overlap {
        let new = b[0] * at(i, t1, 0) + b[1] * (at(i, t1, 1) + at(i, t1, -1)) + b[2] * (at(i, t1, 2) + at(i, t1, -2));
        let f = window(i) * window(i);
        let old = a[0] * at(i, t0, 0) + a[1] * (at(i, t0, 1) + at(i, t0, -1)) + a[2] * (at(i, t0, 2) + at(i, t0, -2));
        y[i] = x[base + i] + (1.0 - f) * old + f * new;
    }
    if overlap >= n {
        return;
    }
    if g.1 == 0.0 {
        y[overlap..n].copy_from_slice(&x[base + overlap..base + n]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked above; `t1 <= MAX_PERIOD - 2` and `base >= MAX_PERIOD` ensure `base - t1 >= 2`.
        unsafe { simd::comb_steady(y, x, base, t1, b, overlap) };
        return;
    }
    for i in overlap..n {
        let new = b[0] * at(i, t1, 0) + b[1] * (at(i, t1, 1) + at(i, t1, -1)) + b[2] * (at(i, t1, 2) + at(i, t1, -2));
        y[i] = x[base + i] + new;
    }
}
