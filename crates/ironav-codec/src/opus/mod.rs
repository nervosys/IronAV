//! An Opus decoder (RFC 6716): the SILK, CELT and hybrid modes, mono and stereo.
//!
//! The band and linear-prediction decoding follow FFmpeg's native Opus decoder. SILK's 8, 12 and
//! 16 kHz output is brought to 48 kHz by libopus's own resampler (`silk_resampler`), so SILK and
//! hybrid frames decode to what libopus decodes, to a few LSB.
//!
//! Channel-mapping family 0 (one stream of one or two channels) and the multistream families 1 and
//! 255 ([`MultistreamDecoder`], [`MultistreamEncoder`]): see `multistream` for the layouts.

mod celt;
mod encoder;
mod multistream;
mod plc;
mod rc;
mod silk;
mod silk_resampler;
mod silk_enc;
mod tables;

use ironav_core::{AudioFrame, Decoder, Error, ErrorCode, Frame, Packet, Result, StreamParams};
use rc::RangeDecoder;
pub use crate::options::{OpusMode, OpusSignal};
pub use encoder::{encode_celt_batch_s16_le, opus_head, OpusEncoder, SILK_PRE_SKIP};
pub use multistream::{new_decoder, MultistreamDecoder, MultistreamEncoder};
use silk_resampler::SilkResampler;
use tables::CELT_WINDOW2;

const RATE: u32 = 48_000;

/// Frame length in 48 kHz samples for each of the 32 TOC configurations.
const FRAME_DURATION: [usize; 32] = [
    480, 960, 1920, 2880, 480, 960, 1920, 2880, 480, 960, 1920, 2880, 480, 960, 480, 960, 120, 240, 480, 960, 120, 240, 480, 960, 120, 240, 480, 960, 120,
    240, 480, 960,
];
const SILK_FRAME_MS: [usize; 16] = [10, 20, 40, 60, 10, 20, 40, 60, 10, 20, 40, 60, 10, 20, 10, 20];
/// SILK's internal rate per bandwidth (narrow, medium, wide), in kHz.
const FS_IN_KHZ: [usize; 3] = [8, 12, 16];
/// The last CELT band coded for each bandwidth (narrow, medium, wide, super-wide, full).
const BAND_END: [usize; 5] = [13, 17, 17, 19, 21];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Silk,
    Hybrid,
    Celt,
}

struct Toc {
    mode: Mode,
    /// 0 narrow .. 4 full.
    bandwidth: usize,
    stereo: bool,
    config: usize,
    duration: usize,
}

fn toc(byte: u8) -> Toc {
    let config = (byte >> 3) as usize;
    let (mode, bandwidth) = match config {
        0..=11 => (Mode::Silk, config / 4),
        12..=15 => (Mode::Hybrid, 3 + (config - 12) / 2),
        _ => (
            Mode::Celt,
            match (config - 16) / 4 {
                0 => 0,
                1 => 2,
                2 => 3,
                _ => 4,
            },
        ),
    };
    Toc { mode, bandwidth, stereo: byte & 4 != 0, config, duration: FRAME_DURATION[config] }
}

/// The number of 48 kHz samples a packet decodes to, from its header alone.
pub fn packet_samples(data: &[u8]) -> Option<usize> {
    let t = toc(*data.first()?);
    let frames = match data[0] & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => (*data.get(1)? & 0x3F) as usize,
    };
    Some(frames * t.duration)
}

fn bad(msg: &str) -> Error {
    Error::invalid_input(format!("Opus: {msg}"))
}

fn lacing16(d: &[u8], p: &mut usize) -> Result<usize> {
    let mut v = *d.get(*p).ok_or_else(|| bad("truncated packet"))? as usize;
    *p += 1;
    if v >= 252 {
        v += 4 * *d.get(*p).ok_or_else(|| bad("truncated packet"))? as usize;
        *p += 1;
    }
    Ok(v)
}

/// A packet's frames: offset and length into it, at most 48.
struct Frames {
    at: [(usize, usize); 48],
    n: usize,
}

impl Frames {
    fn push(&mut self, f: (usize, usize)) {
        self.at[self.n] = f;
        self.n += 1;
    }

    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.at[..self.n].iter()
    }

    fn len(&self) -> usize {
        self.n
    }
}

/// Split a packet into its frames (offset and length into `d`).
fn frames_of(d: &[u8]) -> Result<Frames> {
    if d.is_empty() {
        return Err(bad("empty packet"));
    }
    let code = d[0] & 3;
    let mut p = 1;
    let mut end = d.len();
    let mut out = Frames { at: [(0, 0); 48], n: 0 };
    match code {
        0 => out.push((p, end - p)),
        1 => {
            let n = end - p;
            if !n.is_multiple_of(2) {
                return Err(bad("odd size for two equal frames"));
            }
            out.push((p, n / 2));
            out.push((p + n / 2, n / 2));
        }
        2 => {
            let a = lacing16(d, &mut p)?;
            if a > end - p {
                return Err(bad("frame longer than packet"));
            }
            out.push((p, a));
            out.push((p + a, end - p - a));
        }
        _ => {
            let b = *d.get(p).ok_or_else(|| bad("truncated packet"))?;
            p += 1;
            let count = (b & 0x3F) as usize;
            let vbr = b & 0x80 != 0;
            let mut padding = 0usize;
            if b & 0x40 != 0 {
                loop {
                    let n = *d.get(p).ok_or_else(|| bad("truncated padding"))? as usize;
                    p += 1;
                    if n < 255 {
                        padding += n;
                        break;
                    }
                    padding += 254;
                }
            }
            if count == 0 || count > 48 || padding > end - p {
                return Err(bad("invalid frame count"));
            }
            end -= padding;
            if vbr {
                // the sizes first, then the offsets once the sizes' end is known
                let mut total = 0;
                for _ in 0..count - 1 {
                    let s = lacing16(d, &mut p)?;
                    total += s;
                    out.push((0, s));
                }
                if p > end || total > end - p {
                    return Err(bad("frame sizes exceed the packet"));
                }
                out.push((0, end - p - total));
                for f in out.at[..count].iter_mut() {
                    f.0 = p;
                    p += f.1;
                }
            } else {
                let n = end - p;
                if !n.is_multiple_of(count) {
                    return Err(bad("frames of unequal size in a constant-bitrate packet"));
                }
                for i in 0..count {
                    out.push((p + i * (n / count), n / count));
                }
            }
        }
    }
    if out.iter().any(|&(_, s)| s > 1275) {
        return Err(bad("frame longer than 1275 bytes"));
    }
    Ok(out)
}

/// Resamples one channel of SILK's output to 48 kHz. SILK's floats (in [-1, 1), the 16-bit samples
/// over 32768) are rounded to the 16-bit samples libopus's SILK produces, resampled as libopus does,
/// and given back as floats.
fn silk_to_48k(rs: &mut SilkResampler, input: &[f32], out: &mut [f32]) {
    let mut pcm = [0i16; 960];
    let mut up = [0i16; 2880];
    for (p, &x) in pcm.iter_mut().zip(input) {
        *p = (x * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
    }
    rs.process(&pcm[..input.len()], &mut up[..input.len() * rs.ratio()]);
    for (o, &u) in out.iter_mut().zip(&up[..input.len() * rs.ratio()]) {
        *o = u as f32 / 32768.0;
    }
}

pub struct OpusDecoder {
    channels: usize,
    pre_skip: usize,
    gain: f32,
    skip_left: usize,
    silk: silk::Silk,
    celt: celt::Celt,
    up: [Option<SilkResampler>; 2],
    up_bandwidth: usize,
    /// Scratch planes, sized once: a frame's output, SILK's, CELT's, and a redundancy frame's.
    planes: [Vec<f32>; 2],
    silk_out: [Vec<f32>; 2],
    celt_out: [Vec<f32>; 2],
    red_out: [Vec<f32>; 2],
    /// The last frame decoded: its length and whether it was CELT only, for concealment.
    last: Option<(usize, bool)>,
    /// The mode of the last frame decoded, and whether it had a redundant CELT frame: CELT
    /// starts again at a change of mode unless it did.
    prev_mode: Option<Mode>,
    prev_red: bool,
    plc: plc::Plc,
}

/// Samples per channel in the longest packet (120 ms).
pub const MAX_PACKET_SAMPLES: usize = 5760;

fn parse_head(extradata: &[u8], channels: u16) -> Result<(usize, usize, f32)> {
    if extradata.is_empty() {
        return Ok((channels.clamp(1, 2) as usize, 0, 1.0));
    }
    if extradata.len() < 19 || &extradata[..8] != b"OpusHead" {
        return Err(bad("the codec private data is not an OpusHead"));
    }
    let ch = extradata[9] as usize;
    let pre_skip = u16::from_le_bytes([extradata[10], extradata[11]]) as usize;
    let gain_q8 = i16::from_le_bytes([extradata[16], extradata[17]]);
    if extradata[18] != 0 || !(1..=2).contains(&ch) {
        return Err(Error::new(ErrorCode::UnsupportedCodec, "Opus: the single-stream decoder takes mono and stereo (channel-mapping family 0)")
            .hint("a multichannel or mapped stream is decoded by opus::new_decoder"));
    }
    Ok((ch, pre_skip, 10f32.powf(gain_q8 as f32 / (20.0 * 256.0))))
}

impl OpusDecoder {
    pub fn new(extradata: &[u8], params: &StreamParams) -> Result<Self> {
        let StreamParams::Audio { channels, .. } = params else {
            return Err(Error::invalid_arg("Opus decoder needs an audio stream"));
        };
        let (ch, pre_skip, gain) = parse_head(extradata, *channels)?;
        Ok(Self::with_channels(ch, pre_skip, gain))
    }

    /// A decoder of one stream of `channels` channels, whose output is not trimmed or scaled (a
    /// multistream decoder does that for all its streams).
    fn stream(channels: usize) -> Self {
        Self::with_channels(channels, 0, 1.0)
    }

    fn with_channels(ch: usize, pre_skip: usize, gain: f32) -> Self {
        Self {
            channels: ch,
            pre_skip,
            gain,
            skip_left: pre_skip,
            silk: silk::Silk::new(ch),
            celt: celt::Celt::new(ch, true),
            up: [None, None],
            up_bandwidth: 9,
            planes: [vec![0.0; 2880], vec![0.0; 2880]],
            silk_out: [vec![0.0; 960], vec![0.0; 960]],
            celt_out: [vec![0.0; 960], vec![0.0; 960]],
            red_out: [vec![0.0; 240], vec![0.0; 240]],
            last: None,
            prev_mode: None,
            prev_red: false,
            plc: plc::Plc::new(ch),
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Decodes a packet into `out` as interleaved samples at 48 kHz, after the stream's gain and
    /// pre-skip, and returns the samples per channel written. `out` must hold the packet's
    /// duration (at most [`MAX_PACKET_SAMPLES`] per channel). An empty packet means a lost one:
    /// it is concealed as [`conceal_into`](Self::conceal_into) does. Allocates nothing once the
    /// stream's bandwidth has been seen. A damaged frame comes out as silence.
    pub fn decode_into(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize> {
        if packet.is_empty() {
            return self.conceal_into(out);
        }
        let frames = frames_of(packet)?;
        let t = toc(packet[0]);
        let ch = self.channels;
        let total = frames.len() * t.duration;
        if out.len() < total * ch {
            return Err(Error::invalid_arg(format!("the packet decodes to {total} samples per channel; the buffer holds {}", out.len() / ch)));
        }
        let mut w = 0;
        for &(off, len) in frames.iter() {
            if len == 0 {
                // nothing sent for the frame (discontinuous transmission): concealed as a lost one
                self.conceal(t.duration)?;
                w = self.put(t.duration, out, w);
                continue;
            }
            if self.decode_frame(&t, &packet[off..off + len]).is_err() {
                // a damaged or empty frame is replaced by silence rather than ending the stream
                for p in self.planes.iter_mut() {
                    p[..t.duration].fill(0.0);
                }
            }
            self.plc.decoded(&mut self.planes, t.duration);
            self.last = Some((t.duration, t.mode == Mode::Celt));
            w = self.put(t.duration, out, w);
        }
        Ok(w / ch)
    }

    /// A frame standing in for a lost packet, of the last frame's length. In voiced speech, the
    /// last pitch period repeated: at full level for 10 ms, then 3 dB quieter each 10 ms, gone
    /// after 100 ms, and the next frame that arrives cross-fades in from it over 2.5 ms; this
    /// follows any mode. Otherwise, for CELT, noise shaped like the last frame's bands and fading
    /// (9 dB, then 3 dB a frame), joined to the frames on either side without a click; after SILK
    /// or hybrid frames, or before any, silence. Written to `out` as
    /// [`decode_into`](Self::decode_into) writes; returns the samples per channel.
    pub fn conceal_into(&mut self, out: &mut [f32]) -> Result<usize> {
        let ch = self.channels;
        let n = self.last.map_or(960, |l| l.0);
        if out.len() < n * ch {
            return Err(Error::invalid_arg(format!("a concealed frame is {n} samples per channel; the buffer holds {}", out.len() / ch)));
        }
        self.conceal(n)?;
        Ok(self.put(n, out, 0) / ch)
    }

    /// The packet lost before `packet`, rebuilt from the in-band redundancy (LBRR) `packet`
    /// carries, as libopus's decoder does with FEC: a SILK or hybrid packet from an encoder with
    /// FEC on holds a coarser copy of the speech of the packet before it. Written to `out` as
    /// [`decode_into`](Self::decode_into) writes, as long as `packet` (the lost one is taken to
    /// be as long); returns the samples per channel. The copy is of the SILK layer: the high
    /// band of a hybrid packet is not in it; and of the last frame of a packet of several (a 40 or
    /// 60 ms hybrid packet): the ones before it are concealed. Without a copy (a CELT packet, a
    /// pause, FEC off) it conceals as [`conceal_into`](Self::conceal_into) does.
    /// Then decode `packet` itself with `decode_into`.
    pub fn decode_fec_into(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize> {
        if packet.is_empty() {
            return self.conceal_into(out);
        }
        let frames = frames_of(packet)?;
        let t = toc(packet[0]);
        let (off, len) = frames.at[0];
        if t.mode == Mode::Celt || len < 2 {
            return self.conceal_into(out);
        }
        let (ch, n, m) = (self.channels, t.duration, frames.len());
        if out.len() < m * n * ch {
            return Err(Error::invalid_arg(format!("the packet decodes to {} samples per channel; the buffer holds {}", m * n, out.len() / ch)));
        }
        // in a packet of several frames, the copy is of the lost packet's last frame: those
        // before it are concealed
        let mut w = 0;
        for _ in 1..m {
            self.conceal(n)?;
            w = self.put(n, out, w);
        }
        let sbw = t.bandwidth.min(2);
        if self.up_bandwidth != sbw {
            self.up = [Some(SilkResampler::new(FS_IN_KHZ[sbw])), Some(SilkResampler::new(FS_IN_KHZ[sbw]))];
            self.up_bandwidth = sbw;
        }
        let mut rc = RangeDecoder::new(&packet[off..off + len]);
        let mut silk = std::mem::take(&mut self.silk_out);
        let got = self.silk.decode_lbrr(&mut rc, &mut silk, sbw, t.stereo as usize + 1, SILK_FRAME_MS[t.config]);
        let Some(got) = got.filter(|&g| g * [6, 4, 3][sbw] == n) else {
            self.silk_out = silk;
            self.conceal(n)?;
            return Ok(self.put(n, out, w) / ch);
        };
        let mut planes = std::mem::take(&mut self.planes);
        for c in 0..ch {
            silk_to_48k(self.up[c].as_mut().unwrap(), &silk[c][..got], &mut planes[c][..n]);
        }
        if t.mode == Mode::Hybrid {
            // the high band of the lost frame is not in the copy
            self.celt.flush();
        }
        self.plc.decoded(&mut planes, n);
        (self.planes, self.silk_out) = (planes, silk);
        self.last = Some((n, false));
        Ok(self.put(n, out, w) / ch)
    }

    /// Fills `n` samples of the planes for a frame that did not arrive.
    fn conceal(&mut self, n: usize) -> Result<()> {
        let celt = self.last.is_some_and(|l| l.1);
        let mut planes = std::mem::take(&mut self.planes);
        if celt && n <= 960 {
            self.celt.conceal(&mut planes, n)?;
        } else {
            // SILK keeps its state, as the frames after a loss were coded from it (an encoder
            // with DTX takes this as the state after a pause, and an FEC copy is coded from it)
            for p in planes.iter_mut() {
                p[..n].fill(0.0);
            }
            self.celt.flush();
        }
        self.plc.conceal(&mut planes, n);
        self.planes = planes;
        Ok(())
    }

    /// Decodes one packet directly into interleaved signed 16-bit little-endian PCM bytes in `out`,
    /// skipping the intermediate `f64` `AudioFrame` and packet-loss concealment ring buffer
    /// (for offline file transcodes with no packet loss). Applies pre-skip, header gain, optional
    /// end-trimming (`max_samples`), and matches `pcm.rs` round-half-away-from-zero bit-exactly.
    /// Returns the number of output samples per channel written.
    pub fn decode_packet_to_s16_le(&mut self, packet: &[u8], max_samples: Option<usize>, out: &mut Vec<u8>) -> Result<usize> {
        if packet.is_empty() {
            return Ok(0);
        }
        let frames = frames_of(packet)?;
        let t = toc(packet[0]);
        let ch = self.channels;
        let mut written = 0usize;
        let limit = max_samples.unwrap_or(usize::MAX);
        for &(off, len) in frames.iter() {
            if written >= limit {
                // Still decode to keep stateful decoder in sync, though `max_samples` is only set on the last packet.
                break;
            }
            if len == 0 {
                self.conceal(t.duration)?;
            } else {
                if self.decode_frame(&t, &packet[off..off + len]).is_err() {
                    for p in self.planes.iter_mut() {
                        p[..t.duration].fill(0.0);
                    }
                }
                if self.plc.is_active() {
                    self.plc.decoded(&mut self.planes, t.duration);
                }
                self.last = Some((t.duration, t.mode == Mode::Celt));
            }
            let skip = self.skip_left.min(t.duration);
            self.skip_left -= skip;
            let avail = t.duration - skip;
            let take = avail.min(limit - written);
            if take > 0 {
                pack_planar_f32_to_s16_le(&self.planes, ch, skip, take, self.gain, out);
                written += take;
            }
        }
        Ok(written)
    }

    /// Interleaves `n` samples of the planes into `out` from `w`, after the gain and pre-skip;
    /// returns the new end.
    fn put(&mut self, n: usize, out: &mut [f32], mut w: usize) -> usize {
        let skip = self.skip_left.min(n);
        self.skip_left -= skip;
        for i in skip..n {
            for c in 0..self.channels {
                out[w] = (self.planes[c][i] * self.gain).clamp(-1.0, 1.0);
                w += 1;
            }
        }
        w
    }

    fn decode_redundancy(&mut self, t: &Toc, data: &[u8], out: &mut [Vec<f32>; 2]) -> Result<()> {
        let mut rc = RangeDecoder::new(data);
        rc.set_raw(data.len(), data.len());
        self.celt.decode_frame(&mut rc, out, t.stereo as usize + 1, 240, 0, BAND_END[t.bandwidth])
    }

    /// Decodes one frame into the scratch planes.
    fn decode_frame(&mut self, t: &Toc, data: &[u8]) -> Result<()> {
        let mut out = std::mem::take(&mut self.planes);
        let mut silk = std::mem::take(&mut self.silk_out);
        let mut celt = std::mem::take(&mut self.celt_out);
        let mut red = std::mem::take(&mut self.red_out);
        let r = self.decode_frame_to(t, data, &mut out, &mut silk, &mut celt, &mut red);
        (self.planes, self.silk_out, self.celt_out, self.red_out) = (out, silk, celt, red);
        r
    }

    fn decode_frame_to(&mut self, t: &Toc, data: &[u8], out: &mut [Vec<f32>; 2], silk_out: &mut [Vec<f32>; 2], celt_out: &mut [Vec<f32>; 2], red_out: &mut [Vec<f32>; 2]) -> Result<()> {
        let n = t.duration;
        let mut size = data.len();
        if size < 2 {
            for o in out.iter_mut() {
                o[..n].fill(0.0);
            }
            return Err(bad("frame too short"));
        }
        let mut rc = RangeDecoder::new(data);

        if t.mode != Mode::Celt {
            for o in out.iter_mut() {
                o[..n].fill(0.0);
            }
            let sbw = t.bandwidth.min(2);
            if self.up_bandwidth != sbw {
                self.up = [Some(SilkResampler::new(FS_IN_KHZ[sbw])), Some(SilkResampler::new(FS_IN_KHZ[sbw]))];
                self.up_bandwidth = sbw;
            }
            let got = self.silk.decode_superframe(&mut rc, silk_out, sbw, t.stereo as usize + 1, SILK_FRAME_MS[t.config]);
            let ratio = [6, 4, 3][sbw];
            if got * ratio != n {
                return Err(bad("SILK frame length does not match the TOC"));
            }
            for c in 0..self.channels {
                silk_to_48k(self.up[c].as_mut().unwrap(), &silk_out[c][..got], &mut out[c][..n]);
            }
        } else {
            self.silk.flush();
            self.up = [None, None];
            self.up_bandwidth = 9;
        }

        // in-band redundancy: a short CELT frame to smooth a mode transition
        let consumed = rc.tell();
        let mut redundancy = false;
        if t.mode == Mode::Hybrid && consumed + 37 <= size as i32 * 8 {
            redundancy = rc.log(12) != 0;
        } else if t.mode == Mode::Silk && consumed + 17 <= size as i32 * 8 {
            redundancy = true;
        }
        let (mut red_pos, mut red_size) = (false, 0usize);
        if redundancy {
            red_pos = rc.log(1) != 0;
            red_size = if t.mode == Mode::Hybrid { rc.uint(256) as usize + 2 } else { size.saturating_sub(((rc.tell() + 7) / 8) as usize) };
            if red_size > size {
                return Err(bad("invalid redundancy frame size"));
            }
            size -= red_size;
            if red_pos {
                self.decode_redundancy(t, &data[size..size + red_size], red_out)?;
                self.celt.flush();
            }
        }

        let changed = self.prev_mode.is_some_and(|m| m != t.mode);
        if t.mode == Mode::Celt {
            // Pure CELT overwrites all `n` samples of `out[0..channels]` directly.
            if changed && !self.prev_red {
                self.celt.flush();
            }
            rc.set_raw(size, size);
            self.celt.decode_frame(&mut rc, out, t.stereo as usize + 1, n, 0, BAND_END[t.bandwidth])?;
        } else if t.mode != Mode::Silk {
            // CELT starts again at a change of mode, but carries on from a redundant frame
            if changed && !self.prev_red {
                self.celt.flush();
            }
            rc.set_raw(size, size);
            let start = if t.mode == Mode::Hybrid { 17 } else { 0 };
            self.celt.decode_frame(&mut rc, celt_out, t.stereo as usize + 1, n, start, BAND_END[t.bandwidth])?;
            for c in 0..self.channels {
                for (o, v) in out[c][..n].iter_mut().zip(&celt_out[c][..n]) {
                    *o += *v;
                }
            }
        } else {
            // after a hybrid frame, the end of its high band's last window
            if self.prev_mode == Some(Mode::Hybrid) && !(redundancy && red_pos && self.prev_red) {
                let mut silence = RangeDecoder::new(&[0xff, 0xff]);
                self.celt.decode_frame(&mut silence, celt_out, t.stereo as usize + 1, 120, 0, BAND_END[t.bandwidth])?;
                for c in 0..self.channels {
                    for (o, v) in out[c][..120].iter_mut().zip(&celt_out[c][..120]) {
                        *o += *v;
                    }
                }
            }
            self.celt.flush();
        }
        (self.prev_mode, self.prev_red) = (Some(t.mode), redundancy);

        if redundancy {
            if !red_pos {
                self.celt.flush();
                self.decode_redundancy(t, &data[size..size + red_size], red_out)?;
                for c in 0..self.channels {
                    for i in 0..120 {
                        let w = CELT_WINDOW2[i];
                        let o = &mut out[c][n - 120 + i];
                        *o = red_out[c][120 + i] * w + *o * (1.0 - w);
                    }
                }
            } else {
                for c in 0..self.channels {
                    out[c][..120].copy_from_slice(&red_out[c][..120]);
                    for i in 0..120 {
                        let w = CELT_WINDOW2[i];
                        let o = &mut out[c][120 + i];
                        *o = *o * w + red_out[c][120 + i] * (1.0 - w);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_planar_f32_to_s16_le_avx2(planes: &[Vec<f32>; 2], ch: usize, start: usize, len: usize, gain: f32, out: &mut Vec<u8>) {
    use std::arch::x86_64::*;

    let base = out.len();
    out.reserve(len * ch * 2);
    let dp = out.as_mut_ptr().add(base);
    let vgain = _mm256_set1_ps(gain);
    let vm1 = _mm256_set1_ps(-1.0);
    let vp1 = _mm256_set1_ps(1.0);
    let vscale = _mm256_set1_ps(32768.0);
    let vlo = _mm256_set1_ps(-32768.0);
    let vhi = _mm256_set1_ps(32767.0);
    // `0.5f32.next_down()` = `0.49999997f32` (`0x3effffff`): exact `roundf` (round-half-away-from-zero)
    // in `f32` for every `f32` in `[-32768.0, 32768.0]` because `v * 32768.0` is an exact power-of-2
    // exponent shift and `|x| + 0.49999997f32` rounds to `k + 1` iff `|x| >= k + 0.5`.
    let vhalf = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
    let vsign = _mm256_set1_ps(-0.0);

    let cvt8 = |p: *const f32| -> __m256i {
        let f = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p), vgain), vm1), vp1);
        let d = _mm256_mul_ps(f, vscale);
        let s = _mm256_and_ps(d, vsign);
        let r = _mm256_or_ps(_mm256_floor_ps(_mm256_add_ps(_mm256_andnot_ps(vsign, d), vhalf)), s);
        _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(r, vlo), vhi))
    };

    if ch == 2 {
        let lp = planes[0].as_ptr().add(start);
        let rp = planes[1].as_ptr().add(start);
        let mut i = 0;
        while i + 8 <= len {
            let l32 = cvt8(lp.add(i));
            let r32 = cvt8(rp.add(i));
            // Per 128-bit lane: lo = [L0, R0, L1, R1 | L4, R4, L5, R5], hi = [L2, R2, L3, R3 | L6, R6, L7, R7].
            // `_mm256_packs_epi32(lo, hi)` produces [L0..R3 | L4..R7] in exact interleaved order!
            let lo = _mm256_unpacklo_epi32(l32, r32);
            let hi = _mm256_unpackhi_epi32(l32, r32);
            let packed = _mm256_packs_epi32(lo, hi);
            _mm256_storeu_si256(dp.add(i * 4).cast(), packed);
            i += 8;
        }
        out.set_len(base + i * 4);
        while i < len {
            let l = ((planes[0][start + i] * gain).clamp(-1.0, 1.0) as f64 * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            let r = ((planes[1][start + i] * gain).clamp(-1.0, 1.0) as f64 * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
            i += 1;
        }
    } else {
        let lp = planes[0].as_ptr().add(start);
        let mut i = 0;
        while i + 16 <= len {
            let a = cvt8(lp.add(i));
            let b = cvt8(lp.add(i + 8));
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a, b));
            _mm256_storeu_si256(dp.add(i * 2).cast(), packed);
            i += 16;
        }
        while i + 8 <= len {
            let a = cvt8(lp.add(i));
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            _mm_storeu_si128(dp.add(i * 2).cast(), _mm_packs_epi32(lo, hi));
            i += 8;
        }
        out.set_len(base + i * 2);
        while i < len {
            let s = ((planes[0][start + i] * gain).clamp(-1.0, 1.0) as f64 * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
            i += 1;
        }
    }
}

fn pack_planar_f32_to_s16_le(planes: &[Vec<f32>; 2], ch: usize, start: usize, len: usize, gain: f32, out: &mut Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    if len >= 8 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above, `start + len <= planes[c].len()`.
        unsafe { pack_planar_f32_to_s16_le_avx2(planes, ch, start, len, gain, out) };
        return;
    }
    out.reserve(len * ch * 2);
    for i in start..start + len {
        for plane in planes.iter().take(ch) {
            let s = ((plane[i] * gain).clamp(-1.0, 1.0) as f64 * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
}

impl Decoder for OpusDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let d = &packet.data;
        let frames = frames_of(d)?;
        let t = toc(d[0]);
        let ch = self.channels;
        let before = self.skip_left;
        let mut pcm = vec![0f32; frames.len() * t.duration * ch];
        let n = self.decode_into(d, &mut pcm)?;
        let skip = before - self.skip_left;
        let samples: Vec<f64> = pcm[..n * ch].iter().map(|&v| v as f64).collect();
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        // times run from the start of the first kept sample
        let pts = packet.pts + skip as i64 - self.pre_skip as i64;
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: RATE, channels: ch as u16, pts, samples })])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random packets per config, channel count and frame-count code in the quick sweep.
    const PACKETS_PER_CASE: usize = 40;

    #[test]
    fn toc_decodes_mode_bandwidth_and_length() {
        let t = toc(8 << 3 | 4); // config 8: SILK wideband 10 ms, stereo
        assert_eq!((t.mode, t.bandwidth, t.stereo, t.duration), (Mode::Silk, 2, true, 480));
        let t = toc(15 << 3); // hybrid full band 20 ms
        assert_eq!((t.mode, t.bandwidth, t.duration), (Mode::Hybrid, 4, 960));
        let t = toc(19 << 3); // CELT narrow 20 ms
        assert_eq!((t.mode, t.bandwidth, t.duration), (Mode::Celt, 0, 960));
        let t = toc(31 << 3); // CELT full band 20 ms
        assert_eq!((t.mode, t.bandwidth, t.duration), (Mode::Celt, 4, 960));
    }

    #[test]
    fn framing_codes() {
        assert_eq!(frames_of(&[0x00, 1, 2, 3]).unwrap().iter().copied().collect::<Vec<_>>(), vec![(1, 3)]);
        assert_eq!(frames_of(&[0x01, 1, 2, 3, 4]).unwrap().iter().copied().collect::<Vec<_>>(), vec![(1, 2), (3, 2)]);
        assert_eq!(frames_of(&[0x02, 1, 9, 8, 7]).unwrap().iter().copied().collect::<Vec<_>>(), vec![(2, 1), (3, 2)]);
        // code 3, CBR, three frames of two bytes
        assert_eq!(frames_of(&[0x03, 3, 1, 2, 3, 4, 5, 6]).unwrap().iter().copied().collect::<Vec<_>>(), vec![(2, 2), (4, 2), (6, 2)]);
        assert_eq!(packet_samples(&[19 << 3 | 3, 3, 0, 0, 0, 0, 0, 0]), Some(3 * 960));
    }

    #[test]
    fn silk_resampler_passes_dc() {
        for fs in [8, 12, 16] {
            let mut rs = SilkResampler::new(fs);
            let x = vec![0.5f32; 20 * fs];
            let mut y = vec![0f32; x.len() * rs.ratio()];
            silk_to_48k(&mut rs, &x, &mut y);
            assert!((y[y.len() - 1] - 0.5).abs() < 1e-3, "{fs} kHz: {}", y[y.len() - 1]);
        }
    }

    /// A fixed-seed generator, so a failing packet replays from the seed.
    struct Lcg(u64);

    impl Lcg {
        fn word(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.word() % n
        }
    }

    /// A random packet of up to 1275 bytes with the given config byte fields.
    fn random_packet(rng: &mut Lcg, config: u8, stereo: bool, code: u8) -> Vec<u8> {
        let len = 1 + rng.below(1275) as usize;
        let mut p: Vec<u8> = (0..len).map(|_| rng.word() as u8).collect();
        p[0] = config << 3 | (stereo as u8) << 2 | code;
        if code == 3 && len > 1 {
            // a frame count of up to 7 most of the time, so the frames are decoded
            p[1] = (p[1] & 0xC0) | rng.below(8) as u8;
        }
        p
    }

    /// Random packets through `decode_into` for every config byte (32 configs, mono and stereo,
    /// each frame-count code), with a decoder that is reset every 16 packets so its state is
    /// reached too. A malformed packet must decode or fail with an error; a panic (overflow checks
    /// are on in test builds) fails the test.
    fn fuzz_all_configs(per_case: usize, seed: u64) {
        let mut rng = Lcg(seed);
        for config in 0..32u8 {
            for stereo in [false, true] {
                for code in 0..4u8 {
                    let ch = 1 + stereo as usize;
                    let mut dec = OpusDecoder::stream(ch);
                    let mut out = vec![0f32; MAX_PACKET_SAMPLES * ch];
                    for i in 0..per_case {
                        if i % 16 == 15 {
                            dec = OpusDecoder::stream(ch);
                        }
                        let p = random_packet(&mut rng, config, stereo, code);
                        if let Ok(n) = dec.decode_into(&p, &mut out) {
                            assert!(n <= MAX_PACKET_SAMPLES, "config {config} stereo {stereo} code {code}: {n} samples");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn random_packets_never_panic() {
        fuzz_all_configs(PACKETS_PER_CASE, 0x0BAD_C0DE);
    }

    /// The same sweep, longer: `cargo test -p ironav-codec --lib -- --ignored random_packets_long`.
    #[test]
    #[ignore = "a longer sweep, a few minutes in debug; run by hand"]
    fn random_packets_long_never_panic() {
        fuzz_all_configs(20_000, 0x1234_5678);
    }

    /// A hybrid packet whose in-band redundancy takes every byte leaves the CELT frame with no
    /// bytes. Its bit count starts at zero, and the fraction of a bit below it must not overflow.
    #[test]
    fn pack_planar_f32_to_s16_le_is_bit_exact_on_boundary_values() {
        let mut vals = Vec::with_capacity(8192);
        // Critical midpoints (k + 0.5) / 32768 and their ±1 ULP neighbors across the full [-1, 1] range.
        for k in 0..=32768i32 {
            if !(64..=32700).contains(&k) || k % 257 == 0 {
                let half = (k as f32 + 0.5) / 32768.0;
                for &v in &[half.next_down(), half, half.next_up(), -half.next_down(), -half, -half.next_up()] {
                    vals.push(v);
                }
            }
        }
        for &v in &[-1.5f32, -1.0, -0.0, 0.0, 1.0, 1.5, f32::MIN_POSITIVE, -f32::MIN_POSITIVE] {
            vals.push(v);
        }
        let n = vals.len();
        let rev: Vec<f32> = vals.iter().rev().copied().collect();
        let planes = [vals.clone(), rev.clone()];
        for ch in [1usize, 2] {
            let mut got = Vec::new();
            pack_planar_f32_to_s16_le(&planes, ch, 0, n, 1.0, &mut got);
            let mut want = Vec::with_capacity(n * ch * 2);
            for i in 0..n {
                for p in planes.iter().take(ch) {
                    let s = ((p[i] * 1.0).clamp(-1.0, 1.0) as f64 * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                    want.extend_from_slice(&s.to_le_bytes());
                }
            }
            assert_eq!(got, want, "ch={ch}");
        }
    }

    #[test]
    fn an_empty_celt_frame_decodes_without_overflow() {
        let mut celt = celt::Celt::new(2, true);
        let mut out = [vec![0f32; 960], vec![0f32; 960]];
        for data in [&[][..], &[0xff][..], &[0x5a, 0xc3][..]] {
            for stereo in [1, 2] {
                let mut rc = RangeDecoder::new(data);
                rc.set_raw(data.len(), data.len());
                let _ = celt.decode_frame(&mut rc, &mut out, stereo, 960, 17, BAND_END[4]);
                assert!(rc.tell() >= 0);
            }
        }
    }
}
