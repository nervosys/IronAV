//! The causal RGB tubelet encoder from CodecMem (arXiv:2612.04174, §4.1 and Appendix A).
//! Block matching provides the backward flow without an external computer vision runtime.

use crate::chunk::{Opener, cancelled, video_stream};
use crate::tools::Ctx;
use ironav_core::{Error, ErrorCode, Frame, Result, VideoSampling};
use serde::Deserialize;
use serde_json::{Value, json};
use std::ops::Range;

const FLOW_TILE: usize = 8;
const THUMB: usize = 32;
const WINDOW: usize = 4;
const MAX_SAMPLES: usize = 1 + 128 * WINDOW;
const MAX_PACKETS: usize = 20_000;

struct Picture {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Region {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Region {
    #[cfg(test)]
    fn indices(self, stride: usize) -> impl Iterator<Item = usize> {
        (self.y..self.y + self.height).flat_map(move |y| {
            let start = (y * stride + self.x) * 3;
            start..start + self.width * 3
        })
    }

    fn overlaps(self, b: Self) -> bool {
        self.x < b.x + b.width
            && b.x < self.x + self.width
            && self.y < b.y + b.height
            && b.y < self.y + self.height
    }
}

struct Tubelet {
    region: Region,
    scale: usize,
    frames: Vec<Picture>,
}

struct Candidate {
    region: Region,
    scale: usize,
    /// Computed lazily once the tile's prediction error exceeds `max_mse`.
    frames: Option<Vec<Picture>>,
    intrinsic_error: u64,
    score: u64,
}

struct Encoder {
    reference: Picture,
    max_mse: f64,
}

impl Encoder {
    fn new(reference: Picture, quality_db: f64) -> Self {
        Self {
            reference,
            max_mse: 255.0_f64.powi(2) / 10.0_f64.powf(quality_db / 10.0),
        }
    }

    /// Observations have the reference's dimensions and make up one window in display order.
    /// The final reconstructed picture becomes the next window's reference.
    fn encode(&mut self, window: &[Picture], budget: usize) -> Vec<Tubelet> {
        let (width, height) = (self.reference.width, self.reference.height);
        debug_assert!(!window.is_empty() && window.len() <= WINDOW);
        debug_assert!(
            window
                .iter()
                .all(|p| (p.width, p.height) == (width, height))
        );
        if window.iter().all(|p| p.rgb == self.reference.rgb) {
            return Vec::new();
        }

        let flow = estimate_flow(&self.reference, &window[0]);
        let mut prediction = Vec::with_capacity(window.len());
        let mut previous = &self.reference;
        for _ in window {
            let next = warp(previous, &flow);
            prediction.push(next);
            previous = prediction.last().unwrap();
        }
        let mut candidates = Vec::new();
        for scale in [32, 64, 128, 256] {
            for y in (0..height).step_by(scale) {
                for x in (0..width).step_by(scale) {
                    let region = Region {
                        x,
                        y,
                        width: scale.min(width - x),
                        height: scale.min(height - y),
                    };
                    let error = window_error(region, window, &prediction);
                    if error == 0 {
                        continue;
                    }
                    let (frames, intrinsic_error, score) = if self.exceeds_mse(region, window.len(), error) {
                        let frames: Vec<_> = window.iter().map(|p| thumbnail(p, region)).collect();
                        let intrinsic_error = intrinsic_region_error(region, window, &frames);
                        let score = error.saturating_sub(intrinsic_error);
                        (Some(frames), intrinsic_error, score)
                    } else {
                        (None, 0, 0)
                    };
                    candidates.push(Some(Candidate {
                        region,
                        scale,
                        frames,
                        intrinsic_error,
                        score,
                    }));
                }
            }
            if scale >= width.max(height) {
                break;
            }
        }
        let mut selected: Vec<(Tubelet, Option<Vec<Picture>>)> = Vec::new();
        while selected.len() < budget {
            let Some((index, _)) = candidates
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    let score = c.as_ref()?.score;
                    (score > 0).then_some((i, (score, std::cmp::Reverse(i))))
                })
                .max_by_key(|&(_, key)| key)
            else {
                break;
            };
            let cand = candidates[index].take().unwrap();
            let frames = cand.frames.unwrap_or_else(|| window.iter().map(|p| thumbnail(p, cand.region)).collect());
            let tubelet = Tubelet { region: cand.region, scale: cand.scale, frames };
            let expanded = if tubelet.frames.first().is_some_and(|t| (t.width, t.height) != (tubelet.region.width, tubelet.region.height)) {
                Some(tubelet.frames.iter().map(|t| expand(t, tubelet.region)).collect::<Vec<_>>())
            } else {
                None
            };
            for (i, ((pred, original), thumb)) in prediction.iter_mut().zip(window).zip(&tubelet.frames).enumerate() {
                paste(pred, original, thumb, expanded.as_ref().map(|e| &e[i]), tubelet.region);
            }
            for c in candidates
                .iter_mut()
                .flatten()
                .filter(|c| c.region.overlaps(tubelet.region))
            {
                let region = c.region;
                let error = window_error(region, window, &prediction);
                if self.exceeds_mse(region, window.len(), error) {
                    if c.frames.is_none() {
                        let f: Vec<_> = window.iter().map(|p| thumbnail(p, region)).collect();
                        c.intrinsic_error = intrinsic_region_error(region, window, &f);
                        c.frames = Some(f);
                    }
                    c.score = error.saturating_sub(c.intrinsic_error);
                } else {
                    c.score = 0;
                }
            }
            selected.push((tubelet, expanded));
        }

        // Replay from the previous window's reconstruction. For i == 0, `prediction[0]` was warped
        // with the same `flow` and patched by the exact same `selected` tubelets in order, so it is
        // already the reconstructed frame 0; replay re-estimates flow from i == 1 onward.
        self.reference = prediction.into_iter().next().unwrap();
        for (i, original) in window.iter().enumerate().skip(1) {
            let flow = estimate_flow(&self.reference, original);
            let mut reconstructed = warp(&self.reference, &flow);
            for (tubelet, expanded) in &selected {
                paste(
                    &mut reconstructed,
                    original,
                    &tubelet.frames[i],
                    expanded.as_ref().map(|e| &e[i]),
                    tubelet.region,
                );
            }
            self.reference = reconstructed;
        }
        selected.into_iter().map(|(t, _)| t).collect()
    }

    fn exceeds_mse(&self, r: Region, frames: usize, error: u64) -> bool {
        let samples = r.width * r.height * 3 * frames;
        error as f64 > self.max_mse * samples as f64
    }
}

fn slice_square_error(a: &[u8], b: &[u8]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let diff = i32::from(x) - i32::from(y);
            (diff * diff) as u64
        })
        .sum()
}

fn intrinsic_region_error(region: Region, window: &[Picture], frames: &[Picture]) -> u64 {
    let row_bytes = region.width * 3;
    window
        .iter()
        .zip(frames)
        .map(|(p, thumb)| {
            if (thumb.width, thumb.height) == (region.width, region.height) {
                return 0;
            }
            let expanded = expand(thumb, region);
            let mut sum = 0u64;
            for (dy, y) in (region.y..region.y + region.height).enumerate() {
                let ps = (y * p.width + region.x) * 3;
                let es = dy * row_bytes;
                sum += slice_square_error(&p.rgb[ps..ps + row_bytes], &expanded.rgb[es..es + row_bytes]);
            }
            sum
        })
        .sum()
}

fn window_error(r: Region, window: &[Picture], prediction: &[Picture]) -> u64 {
    let row_bytes = r.width * 3;
    window
        .iter()
        .zip(prediction)
        .map(|(a, b)| {
            let mut sum = 0u64;
            for y in r.y..r.y + r.height {
                let s = (y * a.width + r.x) * 3;
                sum += slice_square_error(&a.rgb[s..s + row_bytes], &b.rgb[s..s + row_bytes]);
            }
            sum
        })
        .sum()
}

/// Average pool the window region. Clipped edge tiles keep their actual dimensions.
fn thumbnail(p: &Picture, r: Region) -> Picture {
    let (width, height) = (r.width.min(THUMB), r.height.min(THUMB));
    let mut rgb = Vec::with_capacity(width * height * 3);
    if (width, height) == (r.width, r.height) {
        for y in r.y..r.y + r.height {
            let start = (y * p.width + r.x) * 3;
            rgb.extend_from_slice(&p.rgb[start..start + width * 3]);
        }
        return Picture { width, height, rgb };
    }
    for y in 0..height {
        let ys = r.y + y * r.height / height..r.y + (y + 1) * r.height / height;
        for x in 0..width {
            let xs = r.x + x * r.width / width..r.x + (x + 1) * r.width / width;
            let count = (xs.len() * ys.len()) as u32;
            let mut sum = [0u32; 3];
            for sy in ys.clone() {
                for sx in xs.clone() {
                    let i = (sy * p.width + sx) * 3;
                    for c in 0..3 {
                        sum[c] += u32::from(p.rgb[i + c]);
                    }
                }
            }
            rgb.extend(sum.map(|s| ((s + count / 2) / count) as u8));
        }
    }
    Picture { width, height, rgb }
}

/// Bilinear, center-aligned expansion of a thumbnail to the region it represents.
fn expand(p: &Picture, r: Region) -> Picture {
    if (p.width, p.height) == (r.width, r.height) {
        return Picture {
            width: p.width,
            height: p.height,
            rgb: p.rgb.clone(),
        };
    }
    let axis = |src: usize, dst: usize| {
        (0..dst)
            .map(|i| {
                let step = ((2 * i + 1) * src * 128 / dst)
                    .saturating_sub(128)
                    .min((src - 1) * 256);
                (
                    step / 256,
                    (step / 256 + 1).min(src - 1),
                    (step % 256) as u32,
                )
            })
            .collect::<Vec<_>>()
    };
    let xs: Vec<_> = axis(p.width, r.width).into_iter().map(|(l, rt, wx)| (l * 3, rt * 3, wx)).collect();
    let ys = axis(p.height, r.height);
    let stride = p.width * 3;
    let mut rgb = Vec::with_capacity(r.width * r.height * 3);
    for (lo, hi, wy) in ys {
        let row_lo = &p.rgb[lo * stride..(lo + 1) * stride];
        let row_hi = &p.rgb[hi * stride..(hi + 1) * stride];
        let wy0 = 256 - wy;
        for &(left, right, wx) in &xs {
            let wx0 = 256 - wx;
            for c in 0..3 {
                let a = u32::from(row_lo[left + c]) * wx0 + u32::from(row_lo[right + c]) * wx;
                let b = u32::from(row_hi[left + c]) * wx0 + u32::from(row_hi[right + c]) * wx;
                rgb.push(((a * wy0 + b * wy + 32768) >> 16) as u8);
            }
        }
    }
    Picture {
        width: r.width,
        height: r.height,
        rgb,
    }
}

/// Compare the expanded patch with the current prediction in blocks corresponding to
/// thumbnail pixels. Keeping the closer block prevents overlapping patches adding error.
fn paste(pred: &mut Picture, original: &Picture, thumb: &Picture, cached: Option<&Picture>, r: Region) {
    if (thumb.width, thumb.height) == (r.width, r.height) {
        for (row, bytes) in (r.y..r.y + r.height).zip(thumb.rgb.chunks_exact(r.width * 3)) {
            let start = (row * pred.width + r.x) * 3;
            pred.rgb[start..start + r.width * 3].copy_from_slice(bytes);
        }
        return;
    }
    let owned;
    let expanded = match cached {
        Some(e) => e,
        None => {
            owned = expand(thumb, r);
            &owned
        }
    };
    let pred_stride = pred.width * 3;
    let exp_stride = r.width * 3;
    for ty in 0..thumb.height {
        let y = ty * r.height / thumb.height;
        let height = (ty + 1) * r.height / thumb.height - y;
        for tx in 0..thumb.width {
            let x = tx * r.width / thumb.width;
            let width = (tx + 1) * r.width / thumb.width - x;
            let w3 = width * 3;
            let mut old = 0u64;
            let mut new = 0u64;
            for dy in 0..height {
                let ps = (r.y + y + dy) * pred_stride + (r.x + x) * 3;
                let es = (y + dy) * exp_stride + x * 3;
                let orig = &original.rgb[ps..ps + w3];
                old += slice_square_error(&pred.rgb[ps..ps + w3], orig);
                new += slice_square_error(orig, &expanded.rgb[es..es + w3]);
            }
            if new < old {
                for dy in 0..height {
                    let ps = (r.y + y + dy) * pred_stride + (r.x + x) * 3;
                    let es = (y + dy) * exp_stride + x * 3;
                    pred.rgb[ps..ps + w3].copy_from_slice(&expanded.rgb[es..es + w3]);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Motion {
    dx: isize,
    dy: isize,
}

fn shifted(x: usize, delta: isize, limit: usize) -> usize {
    x.saturating_add_signed(delta).min(limit - 1)
}

/// Coarse-to-fine luma block matching. Keep zero motion when it already explains the tile.
fn estimate_flow(reference: &Picture, current: &Picture) -> Vec<Motion> {
    let (w, h) = (current.width, current.height);
    let mut flow = vec![Motion::default(); w.div_ceil(FLOW_TILE) * h.div_ceil(FLOW_TILE)];
    if reference.rgb == current.rgb {
        return flow;
    }
    let grayscale = |p: &Picture| {
        p.rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| {
                ((77 * u16::from(c[0]) + 150 * u16::from(c[1]) + 29 * u16::from(c[2])) >> 8) as u8
            })
            .collect::<Vec<_>>()
    };
    let from = grayscale(reference);
    let to = grayscale(current);
    for (tile, vector) in flow.iter_mut().enumerate() {
        let tiles_x = w.div_ceil(FLOW_TILE);
        let x = (tile % tiles_x) * FLOW_TILE;
        let y = (tile / tiles_x) * FLOW_TILE;
        let xs = x.saturating_sub(2)..(x + FLOW_TILE + 2).min(w);
        let ys = y.saturating_sub(2)..(y + FLOW_TILE + 2).min(h);
        let samples = xs.len().div_ceil(2) * ys.len().div_ceil(2);
        let sad = |m: Motion, ceiling: usize| {
            let mut error = 0;
            let in_x = xs.start.checked_add_signed(m.dx).is_some()
                && (xs.end - 1).checked_add_signed(m.dx).is_some_and(|e| e < w);
            for py in ys.clone().step_by(2) {
                let to_row = &to[py * w..];
                let from_row = &from[shifted(py, m.dy, h) * w..];
                if in_x {
                    let dx = m.dx;
                    for px in xs.clone().step_by(2) {
                        error += usize::from(to_row[px].abs_diff(from_row[(px as isize + dx) as usize]));
                    }
                } else {
                    for px in xs.clone().step_by(2) {
                        error += usize::from(to_row[px].abs_diff(from_row[shifted(px, m.dx, w)]));
                    }
                }
                if error >= ceiling {
                    break;
                }
            }
            error
        };
        let mut best = Motion::default();
        let still = sad(best, usize::MAX);
        let mut error = still;
        for (radius, step) in [(8, 4), (2, 2), (1, 1)] {
            if error == 0 {
                break;
            }
            let center = best;
            for dy in (-radius..=radius).step_by(step) {
                for dx in (-radius..=radius).step_by(step) {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let motion = Motion {
                        dx: center.dx + dx,
                        dy: center.dy + dy,
                    };
                    let score = sad(motion, error);
                    if score < error {
                        best = motion;
                        error = score;
                    }
                }
            }
        }
        if (still - error) * 10 >= samples {
            *vector = best;
        }
    }
    flow
}

fn warp(p: &Picture, flow: &[Motion]) -> Picture {
    let (width, height) = (p.width, p.height);
    let mut rgb = Vec::with_capacity(p.rgb.len());
    for y in 0..height {
        let offset = (y / FLOW_TILE) * width.div_ceil(FLOW_TILE);
        for x in (0..width).step_by(FLOW_TILE) {
            let m = flow[offset + x / FLOW_TILE];
            let sy = shifted(y, m.dy, height);
            let end = (x + FLOW_TILE).min(width);
            if let Some(sx) = x
                .checked_add_signed(m.dx)
                .filter(|sx| sx + (end - x) <= width)
            {
                let src = (sy * width + sx) * 3;
                rgb.extend_from_slice(&p.rgb[src..src + (end - x) * 3]);
                continue;
            }
            for px in x..end {
                let src = (sy * width + shifted(px, m.dx, width)) * 3;
                rgb.extend_from_slice(&p.rgb[src..src + 3]);
            }
        }
    }
    Picture { width, height, rgb }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Options {
    sample_fps: f64,
    quality_db: f64,
    tubelets_per_window: usize,
    max_tubelets: usize,
    sidecar: Option<String>,
    include_images: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            sample_fps: 8.0,
            quality_db: 28.0,
            tubelets_per_window: 4,
            max_tubelets: 16,
            sidecar: None,
            include_images: true,
        }
    }
}

impl Options {
    fn validate(&self) -> Result<()> {
        if !(0.5..=30.0).contains(&self.sample_fps) {
            return Err(Error::invalid_arg(
                "codecmem.sample_fps must be between 0.5 and 30",
            ));
        }
        if !(15.0..=60.0).contains(&self.quality_db) {
            return Err(Error::invalid_arg(
                "codecmem.quality_db must be between 15 and 60",
            ));
        }
        if !(1..=16).contains(&self.tubelets_per_window) || !(1..=64).contains(&self.max_tubelets) {
            return Err(Error::invalid_arg(
                "codecmem requires 1–16 tubelets per window and 1–64 per request",
            ));
        }
        Ok(())
    }
}

struct Stop {
    next_t: f64,
    reason: &'static str,
}

struct Capture<'a> {
    options: &'a Options,
    max_bytes: usize,
    encode_base64: bool,
    encoder: Encoder,
    anchor: Value,
    tubelets: Vec<Value>,
    pictures: Vec<Picture>,
    times: Vec<f64>,
    encoded_bytes: usize,
    samples: usize,
    last_t: f64,
}

impl<'a> Capture<'a> {
    fn new(at: f64, picture: Picture, options: &'a Options, max_bytes: usize, encode_base64: bool) -> Result<Self> {
        let (anchor, encoded_bytes) = image(at, &picture, encode_base64)?;
        if encoded_bytes > max_bytes {
            return Err(
                Error::invalid_arg("the CodecMem reference image exceeds max_bytes")
                    .hint("reduce max_side or increase max_bytes"),
            );
        }
        Ok(Self {
            options,
            max_bytes,
            encode_base64,
            encoder: Encoder::new(picture, options.quality_db),
            anchor,
            tubelets: Vec::new(),
            pictures: Vec::with_capacity(WINDOW),
            times: Vec::with_capacity(WINDOW),
            encoded_bytes,
            samples: 1,
            last_t: at,
        })
    }

    fn push(&mut self, at: f64, picture: Picture, ctx: &Ctx) -> Result<Option<Stop>> {
        let reference = &self.encoder.reference;
        let reason = if (picture.width, picture.height) != (reference.width, reference.height) {
            Some("dimensions_changed")
        } else if self.samples == MAX_SAMPLES {
            Some("sample_limit")
        } else if self.tubelets.len() == self.options.max_tubelets {
            Some("tubelet_limit")
        } else {
            None
        };
        if let Some(reason) = reason {
            return Ok(self.commit(ctx)?.or(Some(Stop { next_t: at, reason })));
        }
        self.pictures.push(picture);
        self.times.push(at);
        if self.pictures.len() == WINDOW {
            return self.commit(ctx);
        }
        Ok(None)
    }

    fn commit(&mut self, ctx: &Ctx) -> Result<Option<Stop>> {
        cancelled(ctx)?;
        if self.pictures.is_empty() {
            return Ok(None);
        }
        let remaining = self.options.max_tubelets - self.tubelets.len();
        let budget = remaining.min(self.options.tubelets_per_window);
        let mut encoded_bytes = self.encoded_bytes;
        let mut encoded = Vec::new();
        for tubelet in self.encoder.encode(&self.pictures, budget) {
            cancelled(ctx)?;
            let mut frames = Vec::new();
            for (pic, &t) in tubelet.frames.iter().zip(&self.times) {
                let (frame, n) = image(t, pic, self.encode_base64)?;
                encoded_bytes += n;
                if encoded_bytes > self.max_bytes {
                    return Ok(Some(Stop {
                        next_t: self.times[0],
                        reason: "byte_limit",
                    }));
                }
                frames.push(frame);
            }
            let Region {
                x,
                y,
                width,
                height,
            } = tubelet.region;
            let window_index = (self.samples - 1) / WINDOW;
            encoded.push(json!({
                "window_index": window_index, "x": x, "y": y, "width": width, "height": height,
                "scale": tubelet.scale, "frames": frames,
            }));
        }
        self.samples += self.pictures.len();
        self.last_t = *self.times.last().unwrap();
        self.times.clear();
        self.pictures.clear();
        self.encoded_bytes = encoded_bytes;
        self.tubelets.extend(encoded);
        Ok(None)
    }

    fn finish(mut self, backend: &str, stop: Option<Stop>, ctx: &Ctx) -> Result<Value> {
        let stop = match stop {
            Some(stop) => Some(stop),
            None => self.commit(ctx)?,
        };
        let mut result = json!({
            "anchor": self.anchor, "tubelets": self.tubelets,
            "decoder": backend, "sample_fps": self.options.sample_fps, "sample_count": self.samples,
            "last_t": self.last_t, "bytes": self.encoded_bytes,
        });
        if let Some(Stop { next_t, reason }) = stop {
            result["next_t"] = json!(next_t);
            result["stop_reason"] = json!(reason);
        }
        Ok(result)
    }
}

fn image(at: f64, p: &Picture, encode_base64: bool) -> Result<(Value, usize)> {
    let (w, h) = (p.width as u32, p.height as u32);
    let png = ironav_player::to_png(w, h, &p.rgb)?;
    let value = if encode_base64 {
        json!({ "t": at, "width": w, "height": h, "png_base64": ironav_player::base64(&png) })
    } else {
        json!({ "t": at, "width": w, "height": h })
    };
    Ok((value, png.len()))
}

/// Decode the range in a single pass, feeding only sampled RGB frames to the encoder.
pub(crate) fn capture(
    open: Opener,
    range: Range<f64>,
    max_side: u32,
    max_bytes: usize,
    hwaccel: &str,
    options: &Options,
    ctx: &Ctx,
) -> Result<Value> {
    options.validate()?;
    cancelled(ctx)?;
    let model = crate::sidecar::resolve(options.sidecar.as_slice())?.pop();
    let mut demux = open()?;
    let info = video_stream(demux.as_ref())?;
    crate::policy::current().check_decode(&info)?;
    for stream in demux.streams().to_vec() {
        if stream.index != info.index {
            demux.discard(stream.index);
        }
    }
    let _ = demux.seek(range.start);
    let cached = model.as_ref().and_then(|(name, config)| {
        crate::sidecar::codecmem::take_cuda_decoder(name, config, &info, hwaccel)
    });
    let decoder_reused = cached.is_some();
    let (mut decoder, backend) = match cached {
        Some(decoder) => (decoder, "cuda"),
        None => ironav_player::open_video_decoder(&info, hwaccel)?,
    };
    let mut sampling = VideoSampling::new(info.time_base, range.start, range.end, options.sample_fps);
    decoder.set_video_sampling(Some(sampling));
    let (color, hdr) = (demux.color_info(info.index), demux.hdr_metadata(info.index));
    ironav_player::request_rgb_output(decoder.as_mut(), max_side, color);
    let encode_base64 = options.include_images || model.is_some();
    let mut captured: Option<Capture<'_>> = None;
    let mut stop = None;
    let mut packets = 0;

    'input: loop {
        cancelled(ctx)?;
        let (frames, eof) = match demux.read_packet()? {
            Some(p) => {
                packets += 1;
                if packets > MAX_PACKETS {
                    return Err(Error::invalid_arg(
                        "the CodecMem range exceeded the packet scan limit",
                    )
                    .hint("fetch a shorter range or start closer to a seekable keyframe"));
                }
                if p.stream != info.index {
                    continue;
                }
                (decoder.decode(&p)?, false)
            }
            None => (decoder.flush()?, true),
        };
        for frame in frames {
            let Frame::Video(frame) = frame else { continue };
            let at = sampling.seconds(frame.pts);
            if at >= range.end {
                break 'input;
            }
            if !sampling.keep(frame.pts) {
                // a skipped frame's buffers can hold a later one
                decoder.recycle(Frame::Video(frame));
                continue;
            }
            let (frame_color, frame_hdr) = (decoder.color_info().or(color), decoder.hdr_metadata().or(hdr));
            let (width, height, rgb) = ironav_player::into_rgb_frame_recycling(
                frame,
                decoder.as_mut(),
                frame_color,
                frame_hdr,
                Some(max_side),
                Some(max_side),
            );
            if width == 0 || height == 0 {
                continue;
            }
            let picture = Picture {
                width: width as usize,
                height: height as usize,
                rgb,
            };
            let complete = if let Some(capture) = &mut captured {
                stop = capture.push(at, picture, ctx)?;
                if stop.is_some() {
                    break 'input;
                }
                capture.pictures.is_empty()
            } else {
                captured = Some(Capture::new(at, picture, options, max_bytes, encode_base64)?);
                true
            };
            if complete {
                ctx.progress(
                    at - range.start,
                    Some(range.end - range.start),
                    "encoding CodecMem window",
                );
            }
            // The remaining packets cannot supply a sample for this range.
            if sampling.exhausted() {
                break 'input;
            }
        }
        if eof {
            break;
        }
    }
    let captured = captured
        .ok_or_else(|| Error::new(ErrorCode::NotFound, "no video frames in the CodecMem range"))?;
    let mut memory = captured.finish(backend, stop, ctx)?;
    cancelled(ctx)?;
    if let Some((name, config)) = model.as_ref().filter(|(_, c)| c.keep_warm_seconds.is_some() && backend == "cuda") {
        crate::sidecar::codecmem::park_cuda_decoder(name, config, &info, hwaccel, decoder);
        memory["decoder_reused"] = json!(decoder_reused);
    } else {
        drop(decoder);
    }
    if let Some((name, config)) = model {
        let end = memory["next_t"].as_f64().unwrap_or(range.end);
        ctx.progress(end - range.start, Some(range.end - range.start), "running CodecMem sidecar");
        memory["sidecar"] = crate::sidecar::codecmem::run(
            name, &config, &info, range.start..end, &memory, ctx,
        )?;
    }
    if !options.include_images {
        memory["anchor"].as_object_mut().unwrap().remove("png_base64");
        for tubelet in memory["tubelets"].as_array_mut().unwrap() {
            for frame in tubelet["frames"].as_array_mut().unwrap() {
                frame.as_object_mut().unwrap().remove("png_base64");
            }
        }
    }
    Ok(memory)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(width: usize, height: usize, value: u8) -> Picture {
        Picture {
            width,
            height,
            rgb: vec![value; width * height * 3],
        }
    }

    #[test]
    fn transient_detail_is_kept_and_static_content_costs_no_tubelets() {
        let mut encoder = Encoder::new(solid(70, 49, 40), 28.0);
        assert!(encoder.encode(&[solid(70, 49, 40)], 4).is_empty());
        let mut observation = solid(70, 49, 40);
        let edge = Region {
            x: 64,
            y: 32,
            width: 6,
            height: 17,
        };
        for i in edge.indices(70) {
            observation.rgb[i] = 240;
        }
        let window = [solid(70, 49, 40), observation, solid(70, 49, 40)];
        let patches = encoder.encode(&window, 1);
        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].region, edge);
        let frames = &patches[0].frames;
        assert_eq!(frames.len(), 3);
        assert!(frames[1].rgb.iter().all(|&p| p == 240));
        assert_eq!(encoder.reference.rgb, window[2].rgb);
    }

    #[test]
    fn coarse_tubelets_earn_their_budget_on_broad_changes() {
        let mut encoder = Encoder::new(solid(128, 128, 20), 28.0);
        let patches = encoder.encode(&[solid(128, 128, 100)], 2);
        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].scale, 128);
        assert_eq!(patches[0].frames[0].rgb.len(), 32 * 32 * 3);
        assert!(encoder.encode(&[solid(128, 128, 100)], 2).is_empty());
    }

    #[test]
    fn motion_prediction_explains_a_translation() {
        let mut reference = solid(61, 39, 0);
        for (i, pixel) in reference.rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            pixel.fill((i.wrapping_mul(2654435761) >> 18) as u8);
        }
        let motion = vec![Motion { dx: -4, dy: 4 }; 61_usize.div_ceil(8) * 39_usize.div_ceil(8)];
        let translated = warp(&reference, &motion);
        let mut encoder = Encoder::new(reference, 28.0);
        assert!(encoder.encode(&[translated], 8).is_empty());
    }
}
