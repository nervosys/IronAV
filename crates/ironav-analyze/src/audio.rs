//! Audio analyzers: levels, loudness (EBU R128) and silence.

use crate::{db_power, round, Analyzer, Input, Observation, Settings, Spans};
use ironav_core::{StreamInfo, StreamParams};
use serde_json::{json, Value};

/// A sample at or above this magnitude counts as clipped.
const CLIP: f64 = 0.999;

#[derive(Default)]
pub struct Levels {
    peak: f64,
    sum_sq: f64,
    n: u64,
    clipped: u64,
    all_peak: f64,
    all_sum_sq: f64,
    all_n: u64,
    all_clipped: u64,
    last_clip_report: Option<f64>,
}

impl Analyzer for Levels {
    fn observe(&mut self, input: &Input, out: &mut Vec<Observation>) {
        let Input::Audio { frame, t } = input else { return };
        let mut clipped = 0;
        for &s in &frame.samples {
            let a = s.abs();
            self.peak = self.peak.max(a);
            self.sum_sq += s * s;
            if a >= CLIP {
                clipped += 1;
            }
        }
        self.n += frame.samples.len() as u64;
        self.clipped += clipped;
        if clipped > 0 && self.last_clip_report.is_none_or(|l| t - l >= 1.0) {
            self.last_clip_report = Some(*t);
            out.push(Observation::new("clipping", "levels", *t, json!({ "samples": clipped })));
        }
    }

    fn digest(&mut self, _seconds: f64) -> Option<Value> {
        let v = json!({
            "peak_dbfs": db_power(self.peak * self.peak),
            "rms_dbfs": db_power(self.sum_sq / self.n.max(1) as f64),
            "clipped_samples": self.clipped,
        });
        self.all_peak = self.all_peak.max(self.peak);
        self.all_sum_sq += self.sum_sq;
        self.all_n += self.n;
        self.all_clipped += self.clipped;
        (self.peak, self.sum_sq, self.n, self.clipped) = (0.0, 0.0, 0, 0);
        Some(v)
    }

    fn finish(&mut self, _t: f64, _out: &mut Vec<Observation>) -> Option<Value> {
        self.digest(0.0);
        Some(json!({
            "peak_dbfs": db_power(self.all_peak * self.all_peak),
            "rms_dbfs": db_power(self.all_sum_sq / self.all_n.max(1) as f64),
            "clipped_samples": self.all_clipped,
        }))
    }
}

/// A second-order IIR section (direct form I).
#[derive(Clone, Copy)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    x: [f64; 2],
    y: [f64; 2],
}

impl Biquad {
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.b[1] * self.x[0] + self.b[2] * self.x[1] - self.a[0] * self.y[0] - self.a[1] * self.y[1];
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}

/// The two K-weighting stages of BS.1770 at sample rate `fs`: a high shelf, then a high pass. The
/// analogue prototypes are the ones libebur128 derives, so any rate gets the 48 kHz response.
fn k_weighting(fs: f64) -> [Biquad; 2] {
    let pi = std::f64::consts::PI;
    let (f0, g, q) = (1681.974450955533, 3.999843853973347, 0.7071752369554196);
    let k = (pi * f0 / fs).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad {
        b: [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        x: [0.0; 2],
        y: [0.0; 2],
    };
    let (f0, q) = (38.13547087602444, 0.5003270373238773);
    let k = (pi * f0 / fs).tan();
    let a0 = 1.0 + k / q + k * k;
    let high_pass = Biquad { b: [1.0, -2.0, 1.0], a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0], x: [0.0; 2], y: [0.0; 2] };
    [shelf, high_pass]
}

fn lufs(energy: f64) -> f64 {
    -0.691 + 10.0 * energy.log10()
}

fn lufs_value(energy: f64) -> Value {
    if energy > 0.0 { json!(round(lufs(energy), 2)) } else { Value::Null }
}

/// Linear energy corresponding to -70 LUFS: `10^((-70 + 0.691) / 10)`.
const ABS_GATE_ENERGY: f64 = 1.172_465_304_286_246_2e-7;

/// Gated loudness (BS.1770-4) of block energies: an absolute gate at -70 LUFS, then a relative
/// one `rel` LU below the loudness of what passed it. Returns the energies that pass both.
fn gated(blocks: &[f64], rel: f64) -> Vec<f64> {
    let mut abs_sum = 0.0;
    let mut abs_count = 0usize;
    for &e in blocks {
        if e > ABS_GATE_ENERGY {
            abs_sum += e;
            abs_count += 1;
        }
    }
    if abs_count == 0 {
        return Vec::new();
    }
    let rel_thresh = (abs_sum / abs_count as f64) * 10f64.powf(rel / 10.0);
    blocks.iter().copied().filter(|&e| e > ABS_GATE_ENERGY && e > rel_thresh).collect()
}

/// Loudness per EBU R128: 100 ms blocks of K-weighted, channel-weighted energy; momentary loudness
/// over 4 of them, short-term over 30; integrated loudness gated over every momentary block, and
/// the loudness range (EBU Tech 3342) from the short-term values.
pub struct Loudness {
    /// The rate the filters are tuned for.
    rate: u32,
    filters: Vec<[Biquad; 2]>,
    weights: Vec<f64>,
    block_len: usize,
    acc: f64,
    filled: usize,
    emit_raw: bool,
    /// Circular buffer of the last 30 100 ms block energies.
    ring: [f64; 30],
    blocks_seen: usize,
    last_momentary: f64,
    max_momentary: f64,
    /// Momentary block energies that passed the -70 LUFS absolute gate, and their sum.
    abs_momentary: Vec<f64>,
    abs_momentary_sum: f64,
    short_term: Vec<f64>,
    window_max_momentary: f64,
}

impl Loudness {
    #[cfg(test)]
    pub fn new(s: &StreamInfo) -> Self {
        Self::with_settings(s, &Settings::default())
    }

    pub fn with_settings(s: &StreamInfo, settings: &Settings) -> Self {
        let (rate, channels) = match s.params {
            StreamParams::Audio { sample_rate, channels } => (sample_rate.max(1), channels.max(1) as usize),
            _ => (48000, 2),
        };
        let mut l = Loudness {
            rate: 0,
            filters: Vec::new(),
            weights: Vec::new(),
            block_len: 1,
            acc: 0.0,
            filled: 0,
            emit_raw: settings.emit_raw,
            ring: [0.0; 30],
            blocks_seen: 0,
            last_momentary: 0.0,
            max_momentary: 0.0,
            abs_momentary: Vec::new(),
            abs_momentary_sum: 0.0,
            short_term: Vec::new(),
            window_max_momentary: 0.0,
        };
        l.tune(rate, channels);
        l
    }

    /// Filters and weights for `rate` and `channels`.
    fn tune(&mut self, rate: u32, channels: usize) {
        // BS.1770 weights: the surround channels count 1.41 and the LFE not at all. With six
        // channels the order is taken to be L R C LFE Ls Rs.
        self.weights = (0..channels).map(|c| if channels == 6 { [1.0, 1.0, 1.0, 0.0, 1.41, 1.41][c] } else { 1.0 }).collect();
        self.filters = vec![k_weighting(rate as f64); channels];
        self.block_len = (rate as usize / 10).max(1);
        self.rate = rate;
        (self.acc, self.filled) = (0.0, 0);
    }

    fn block_done(&mut self, t: f64, out: &mut Vec<Observation>) {
        self.ring[self.blocks_seen % 30] = self.acc / self.block_len as f64;
        self.blocks_seen += 1;
        self.acc = 0.0;
        self.filled = 0;
        let n = self.blocks_seen;
        if n >= 4 {
            let mut sum4 = 0.0;
            for k in (n - 4)..n {
                sum4 += self.ring[k % 30];
            }
            let m = sum4 * 0.25;
            self.last_momentary = m;
            self.max_momentary = self.max_momentary.max(m);
            self.window_max_momentary = self.window_max_momentary.max(m);
            if m > ABS_GATE_ENERGY {
                self.abs_momentary.push(m);
                self.abs_momentary_sum += m;
            }
        }
        if n >= 30 {
            self.short_term.push(self.ring.iter().sum::<f64>() / 30.0);
        }
        if self.emit_raw && n.is_multiple_of(10) {
            out.push(Observation::new("loudness", "loudness", t, json!({
                "momentary_lufs": lufs_value(self.last_momentary),
                "short_term_lufs": lufs_value(*self.short_term.last().unwrap_or(&0.0)),
            })));
        }
    }

    fn integrated(&self) -> Value {
        if self.abs_momentary.is_empty() {
            return Value::Null;
        }
        let rel_thresh = (self.abs_momentary_sum / self.abs_momentary.len() as f64) * 0.1;
        let mut sum = 0.0;
        let mut count = 0usize;
        for &e in &self.abs_momentary {
            if e > rel_thresh {
                sum += e;
                count += 1;
            }
        }
        if count == 0 { Value::Null } else { json!(round(lufs(sum / count as f64), 2)) }
    }

    fn range(&self) -> Value {
        let mut g: Vec<f64> = gated(&self.short_term, -20.0).into_iter().map(lufs).collect();
        if g.len() < 2 {
            return Value::Null;
        }
        g.sort_by(f64::total_cmp);
        let at = |p: f64| g[((g.len() - 1) as f64 * p).round() as usize];
        json!(round(at(0.95) - at(0.10), 2))
    }
}

impl Analyzer for Loudness {
    fn observe(&mut self, input: &Input, out: &mut Vec<Observation>) {
        let Input::Audio { frame, t } = input else { return };
        if frame.channels as usize != self.filters.len() || frame.sample_rate.max(1) != self.rate {
            // a chained stream's next link can change both: the block in progress is dropped,
            // the blocks measured stay
            self.tune(frame.sample_rate.max(1), frame.channels.max(1) as usize);
        }
        let ch = self.filters.len();
        let rate = frame.sample_rate.max(1) as f64;
        let total_frames = frame.samples.len() / ch;
        let mut pos = 0;
        while pos < total_frames {
            let take = (self.block_len - self.filled).min(total_frames - pos);
            let slice = &frame.samples[pos * ch..(pos + take) * ch];
            let mut acc = self.acc;
            match ch {
                1 => {
                    let [mut a, mut b] = self.filters[0];
                    let w = self.weights[0];
                    for &x in slice {
                        let y = b.run(a.run(x));
                        acc += w * y * y;
                    }
                    self.filters[0] = [a, b];
                }
                2 => {
                    let [mut a0, mut b0] = self.filters[0];
                    let [mut a1, mut b1] = self.filters[1];
                    let (w0, w1) = (self.weights[0], self.weights[1]);
                    for s in slice.as_chunks::<2>().0 {
                        let y0 = b0.run(a0.run(s[0]));
                        let y1 = b1.run(a1.run(s[1]));
                        acc += w0 * y0 * y0 + w1 * y1 * y1;
                    }
                    self.filters[0] = [a0, b0];
                    self.filters[1] = [a1, b1];
                }
                _ => {
                    for samples in slice.chunks_exact(ch) {
                        for (c, &x) in samples.iter().enumerate() {
                            let [a, b] = &mut self.filters[c];
                            let y = b.run(a.run(x));
                            acc += self.weights[c] * y * y;
                        }
                    }
                }
            }
            self.acc = acc;
            self.filled += take;
            pos += take;
            if self.filled == self.block_len {
                self.block_done(t + pos as f64 / rate, out);
            }
        }
    }

    fn digest(&mut self, _seconds: f64) -> Option<Value> {
        let v = json!({
            "momentary_max_lufs": lufs_value(self.window_max_momentary),
            "short_term_lufs": lufs_value(*self.short_term.last().unwrap_or(&0.0)),
            "integrated_lufs": self.integrated(),
        });
        self.window_max_momentary = 0.0;
        Some(v)
    }

    fn finish(&mut self, _t: f64, _out: &mut Vec<Observation>) -> Option<Value> {
        Some(json!({
            "integrated_lufs": self.integrated(),
            "range_lu": self.range(),
            "momentary_max_lufs": lufs_value(self.max_momentary),
        }))
    }
}

/// Linear mean-square threshold matching -50 dBFS (`10^(-50/10)`).
const SILENCE_ENERGY: f64 = 1e-5;
/// Silence is measured over chunks this long.
const SILENCE_CHUNK: f64 = 0.01;

pub struct Silence {
    spans: Spans,
    sum_sq: f64,
    n: usize,
    chunk_start: Option<f64>,
    last_end: f64,
}

impl Silence {
    pub fn new() -> Self {
        Silence { spans: Spans::new("silence", "silence_start", "silence_end", 0.5), sum_sq: 0.0, n: 0, chunk_start: None, last_end: 0.0 }
    }
}

impl Analyzer for Silence {
    fn observe(&mut self, input: &Input, out: &mut Vec<Observation>) {
        let Input::Audio { frame, t } = input else { return };
        let ch = frame.channels.max(1) as usize;
        let rate = frame.sample_rate.max(1) as f64;
        let chunk = ((rate * SILENCE_CHUNK) as usize).max(1);
        let total_frames = frame.samples.len() / ch;
        let mut pos = 0;
        let inv_ch = 1.0 / ch as f64;
        while pos < total_frames {
            let start = *self.chunk_start.get_or_insert(t + pos as f64 / rate);
            let take = (chunk - self.n).min(total_frames - pos);
            let slice = &frame.samples[pos * ch..(pos + take) * ch];
            let sub_sq: f64 = slice.iter().map(|&s| s * s).sum();
            self.sum_sq += sub_sq * inv_ch;
            self.n += take;
            pos += take;
            if self.n == chunk {
                let ms = self.sum_sq / chunk as f64;
                let silent = ms < SILENCE_ENERGY;
                let dt = chunk as f64 / rate;
                self.spans.update(start, dt, silent, out);
                self.last_end = start + dt;
                (self.sum_sq, self.n, self.chunk_start) = (0.0, 0, None);
            }
        }
    }

    fn digest(&mut self, _seconds: f64) -> Option<Value> {
        Some(json!({ "silent_seconds": round(self.spans.take_window(), 3) }))
    }

    fn finish(&mut self, t: f64, out: &mut Vec<Observation>) -> Option<Value> {
        self.spans.close(t.max(self.last_end), out);
        Some(self.spans.summary())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironav_core::{AudioFrame, CodecId, Rational};

    fn stream(rate: u32, channels: u16) -> StreamInfo {
        StreamInfo {
            index: 0,
            codec: CodecId::PcmF32Le,
            time_base: Rational { num: 1, den: rate as i64 },
            duration: None,
            bits: None,
            extradata: Vec::new(),
            lead_in: 0,
            params: StreamParams::Audio { sample_rate: rate, channels },
        }
    }

    /// `seconds` of a stereo sine of amplitude `amp` at `freq` Hz, in 0.1 s frames.
    fn sine(rate: u32, freq: f64, amp: f64, seconds: f64) -> Vec<AudioFrame> {
        let n = (rate as f64 * seconds) as usize;
        let per = rate as usize / 10;
        (0..n)
            .step_by(per)
            .map(|s0| AudioFrame {
                sample_rate: rate,
                channels: 2,
                pts: s0 as i64,
                samples: (s0..(s0 + per).min(n)).flat_map(|i| {
                    let v = amp * (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin();
                    [v, v]
                }).collect(),
            })
            .collect()
    }

    fn feed(a: &mut dyn Analyzer, frames: &[AudioFrame], rate: u32) -> Vec<Observation> {
        let mut out = Vec::new();
        for f in frames {
            a.observe(&Input::Audio { frame: f, t: f.pts as f64 / rate as f64 }, &mut out);
        }
        out
    }

    #[test]
    fn a_stereo_sine_at_minus_23_dbfs_measures_minus_23_lufs() {
        // EBU Tech 3341 test 1: a 1 kHz stereo sine at -23 dBFS reads -23.0 LUFS (±0.1).
        for rate in [44100, 48000] {
            let mut l = Loudness::new(&stream(rate, 2));
            feed(&mut l, &sine(rate, 1000.0, 10f64.powf(-23.0 / 20.0), 20.0), rate);
            let s = l.finish(20.0, &mut Vec::new()).unwrap();
            let i = s["integrated_lufs"].as_f64().unwrap();
            assert!((i + 23.0).abs() <= 0.1, "{rate} Hz: integrated {i}");
            // a steady tone has no loudness range
            assert!(s["range_lu"].as_f64().unwrap().abs() <= 0.1, "{s}");
        }
    }

    #[test]
    fn loudness_range_of_two_levels_is_their_difference() {
        // EBU Tech 3342 test 1: 20 s at -20 dBFS then 20 s at -30 dBFS gives LRA 10 LU (±1).
        let rate = 48000;
        let mut frames = sine(rate, 1000.0, 10f64.powf(-20.0 / 20.0), 20.0);
        for mut f in sine(rate, 1000.0, 10f64.powf(-30.0 / 20.0), 20.0) {
            f.pts += 20 * rate as i64;
            frames.push(f);
        }
        let mut l = Loudness::new(&stream(rate, 2));
        feed(&mut l, &frames, rate);
        let lra = l.finish(40.0, &mut Vec::new()).unwrap()["range_lu"].as_f64().unwrap();
        assert!((lra - 10.0).abs() <= 1.0, "LRA {lra}");
    }

    #[test]
    fn silence_between_tones_is_one_span() {
        let rate = 48000;
        // a tone, two seconds of nothing, a tone; renumbered so the three parts follow each other
        let per = rate as i64 / 10;
        let frames: Vec<_> = [(0.5, 1.0), (0.0, 2.0), (0.5, 1.0)]
            .iter()
            .flat_map(|&(amp, secs)| sine(rate, 440.0, amp, secs))
            .enumerate()
            .map(|(k, mut f)| {
                f.pts = k as i64 * per;
                f
            })
            .collect();
        let mut s = Silence::new();
        let mut out = feed(&mut s, &frames, rate);
        s.finish(4.0, &mut out);
        let kinds: Vec<_> = out.iter().map(|o| o.kind).collect();
        assert_eq!(kinds, ["silence_start", "silence_end"], "{out:?}");
        assert!((out[1].t - 1.0).abs() < 0.02 && (out[1].t_end.unwrap() - 3.0).abs() < 0.02, "{out:?}");
    }

    #[test]
    fn full_scale_samples_are_reported_as_clipping() {
        let rate = 48000;
        let mut lv = Levels::default();
        let out = feed(&mut lv, &sine(rate, 100.0, 1.2f64.min(1.0), 0.5), rate);
        assert!(out.iter().any(|o| o.kind == "clipping"), "{out:?}");
        let s = lv.finish(0.5, &mut Vec::new()).unwrap();
        assert_eq!(s["peak_dbfs"].as_f64(), Some(0.0));
    }
}
