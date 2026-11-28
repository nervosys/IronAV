//! TTA (The True Audio): lossless, 1 to 16 channels of 8, 16 and 24-bit samples, decoded as FFmpeg's
//! `tta` decoder does, sample for sample.
//!
//! The stream's `extradata` is the 22-byte header of the file (`TTA1`, the format, the channels, the
//! bits a sample, the rate, the sample count and a CRC; a Matroska track's CodecPrivate is the same).
//! A packet is a frame: a second of samples (`256 * rate / 245`) coded channel by channel as adaptive
//! Rice codes through a cascade of an 8-tap sign-LMS filter and a fixed first-order predictor, with
//! the channels decorrelated at the end of each sample, then a CRC. The last frame holds what is left
//! of the sample count. Every frame starts afresh, so a frame is decoded without those before it.
//! The frame CRC is not checked, as in FFmpeg.
//!
//! 8-bit streams are 8-bit samples, 16-bit streams 16-bit, and 24-bit streams 24-bit (FFmpeg's 32-bit
//! samples, shifted up by eight); 32-bit streams, and password-protected ones (format 2), are refused.

use ironav_core::{AudioFrame, Decoder, Error, ErrorCode, Frame, Packet, Result, StreamInfo, StreamParams};

/// The length of the file header, which is the extradata.
pub const HEADER_LEN: usize = 22;

/// The most bits of a Rice code's remainder the bit reader gives at once.
const MAX_K: u32 = 25;

/// The most channels.
const MAX_CHANNELS: usize = 16;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("TTA: {msg}"))
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// What the 22-byte header says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub channels: u16,
    pub bits: u16,
    pub sample_rate: u32,
    /// Samples a channel in the whole stream.
    pub samples: u32,
}

impl Header {
    /// Parses and checks a header: the signature, a format it can decode, and plausible fields.
    pub fn parse(b: &[u8]) -> Result<Header> {
        if b.len() < HEADER_LEN || &b[..4] != b"TTA1" {
            return Err(bad("the header is missing or not TTA1"));
        }
        let format = u16::from_le_bytes([b[4], b[5]]);
        match format {
            1 => {}
            2 => return Err(Error::new(ErrorCode::UnsupportedFormat, "TTA: password-protected (encrypted) streams are not supported")),
            f => return Err(bad(format!("unknown format {f}"))),
        }
        let h = Header { channels: u16::from_le_bytes([b[6], b[7]]), bits: u16::from_le_bytes([b[8], b[9]]), sample_rate: le32(b, 10), samples: le32(b, 14) };
        if h.channels == 0 || h.channels as usize > MAX_CHANNELS {
            return Err(bad(format!("{} channels", h.channels)));
        }
        if h.sample_rate == 0 || h.sample_rate > 1_000_000 {
            return Err(bad(format!("sample rate {}", h.sample_rate)));
        }
        if !(1..=3).contains(&h.bytes()) {
            return Err(Error::new(ErrorCode::UnsupportedCodec, format!("TTA: {} bits a sample is not supported (8, 16 and 24 are)", h.bits)));
        }
        Ok(h)
    }

    /// Bytes a sample is stored in.
    pub fn bytes(&self) -> u32 {
        (self.bits as u32).div_ceil(8)
    }

    /// Frames of samples in all but the last frame.
    pub fn frame_len(&self) -> u32 {
        (256u64 * self.sample_rate as u64 / 245) as u32
    }
}

/// The table of powers of two the Rice code's state is kept against (FFmpeg's `ff_tta_shift_1`).
fn shift_1(i: usize) -> u32 {
    match i {
        0..=31 => 1 << i,
        32..=39 => 0x8000_0000,
        _ => 0xFFFF_FFFF,
    }
}

/// `ff_tta_shift_16`: the same table, from its fifth entry.
fn shift_16(i: usize) -> u32 {
    shift_1(i + 4)
}

#[derive(Clone, Copy)]
struct Rice {
    k0: u32,
    k1: u32,
    sum0: u32,
    sum1: u32,
}

struct Filter {
    qm: [i32; 8],
    dx: [i32; 8],
    dl: [i32; 8],
    shift: u32,
    round: i32,
    error: i32,
}

impl Filter {
    fn new(shift: u32) -> Self {
        Filter { qm: [0; 8], dx: [0; 8], dl: [0; 8], shift, round: shift_1(shift as usize - 1) as i32, error: 0 }
    }

    /// `tta_filter_process_c`.
    fn process(&mut self, input: i32) -> i32 {
        let (qm, dx, dl) = (&mut self.qm, &mut self.dx, &mut self.dl);
        if self.error < 0 {
            for i in 0..8 {
                qm[i] = qm[i].wrapping_sub(dx[i]);
            }
        } else if self.error > 0 {
            for i in 0..8 {
                qm[i] = qm[i].wrapping_add(dx[i]);
            }
        }
        let mut round = self.round;
        for i in 0..8 {
            round = round.wrapping_add(dl[i].wrapping_mul(qm[i]));
        }
        for i in 0..4 {
            dx[i] = dx[i + 1];
            dl[i] = dl[i + 1];
        }
        dx[4] = (dl[4] >> 30) | 1;
        dx[5] = ((dl[5] >> 30) | 2) & !1;
        dx[6] = ((dl[6] >> 30) | 2) & !1;
        dx[7] = ((dl[7] >> 30) | 4) & !3;
        self.error = input;
        let out = input.wrapping_add(round >> self.shift);
        dl[4] = dl[5].wrapping_neg();
        dl[5] = dl[6].wrapping_neg();
        dl[6] = out.wrapping_sub(dl[7]);
        dl[7] = out;
        dl[5] = dl[5].wrapping_add(dl[6]);
        dl[4] = dl[4].wrapping_add(dl[5]);
        out
    }
}

struct Channel {
    filter: Filter,
    predictor: i32,
    rice: Rice,
}

/// Bits least significant first.
struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn left(&self) -> usize {
        (self.d.len() * 8).saturating_sub(self.pos)
    }

    fn bit(&mut self) -> u32 {
        let b = (self.d[self.pos >> 3] >> (self.pos & 7)) & 1;
        self.pos += 1;
        b as u32
    }

    /// `get_unary(gb, 0, bits left)`: the ones before a zero, which is read too.
    fn unary(&mut self) -> u32 {
        let len = self.left() as u32;
        let mut i = 0;
        while i < len && self.bit() != 0 {
            i += 1;
        }
        i
    }

    fn get(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for i in 0..n {
            v |= self.bit() << i;
        }
        v
    }
}

/// Decodes TTA frames to interleaved samples.
pub struct TtaDecoder {
    h: Header,
    frame_len: usize,
    last_frame_len: usize,
}

impl TtaDecoder {
    pub fn new(s: &StreamInfo) -> Result<Self> {
        let h = Header::parse(&s.extradata)?;
        if let StreamParams::Audio { sample_rate, channels } = s.params {
            if sample_rate != h.sample_rate || channels != h.channels {
                return Err(bad("the stream's parameters differ from the header's"));
            }
        }
        let frame_len = h.frame_len() as usize;
        if frame_len == 0 {
            return Err(bad("the frame length is zero"));
        }
        Ok(Self { h, frame_len, last_frame_len: h.samples as usize % frame_len })
    }

    /// One frame's samples, interleaved, as the integers FFmpeg's decoder makes (before 24-bit's shift).
    fn decode_frame(&self, d: &[u8]) -> Result<Vec<i32>> {
        let channels = self.h.channels as usize;
        let bps = self.h.bytes() as usize;
        let mut ch: Vec<Channel> = (0..channels)
            .map(|_| Channel { filter: Filter::new([10, 9, 10][bps - 1]), predictor: 0, rice: Rice { k0: 10, k1: 10, sum0: shift_16(10), sum1: shift_16(10) } })
            .collect();
        let total = self.frame_len * channels;
        let mut buf: Vec<i32> = Vec::with_capacity(total.min(d.len().saturating_mul(8)));
        let mut bits = Bits { d, pos: 0 };
        let mut cur = 0usize;
        let mut done = 0usize;
        let mut frames = self.frame_len;
        while buf.len() < total {
            let c = &mut ch[cur];
            let mut unary = bits.unary();
            let (depth, k) = if unary == 0 {
                (0, c.rice.k0)
            } else {
                unary -= 1;
                (1, c.rice.k1)
            };
            if (bits.left() as u64) < k as u64 {
                return Err(bad("the frame is cut short"));
            }
            let mut value: i32 = if k > 0 {
                if k > MAX_K || unary > (i32::MAX as u32) >> k {
                    return Err(bad("a code is out of range"));
                }
                ((unary << k) + bits.get(k)) as i32
            } else {
                unary as i32
            };
            let r = &mut c.rice;
            if depth == 1 {
                r.sum1 = r.sum1.wrapping_add(value as u32).wrapping_sub(r.sum1 >> 4);
                if r.k1 > 0 && r.sum1 < shift_16(r.k1 as usize) {
                    r.k1 -= 1;
                } else if r.sum1 > shift_16(r.k1 as usize + 1) {
                    r.k1 += 1;
                }
                value = value.wrapping_add(shift_1(r.k0 as usize) as i32);
            }
            r.sum0 = r.sum0.wrapping_add(value as u32).wrapping_sub(r.sum0 >> 4);
            if r.k0 > 0 && r.sum0 < shift_16(r.k0 as usize) {
                r.k0 -= 1;
            } else if r.sum0 > shift_16(r.k0 as usize + 1) {
                r.k0 += 1;
            }
            // the coded value, folded to its sign
            value = 1i32.wrapping_add((value >> 1) ^ ((value & 1) - 1));
            value = c.filter.process(value);
            // the fixed first-order prediction: x - x / 2^k, in 64 bits as FFmpeg does
            let p = c.predictor as i64 as u64;
            let sh = if bps == 1 { 4 } else { 5 };
            value = value.wrapping_add(((p << sh).wrapping_sub(p) >> sh) as i32);
            c.predictor = value;
            buf.push(value);
            if cur < channels - 1 {
                cur += 1;
                continue;
            }
            // decorrelate the channels of this sample
            if channels > 1 {
                let p = buf.len() - 1;
                buf[p] = buf[p].wrapping_add(buf[p - 1] / 2);
                let mut r = p as isize - 1;
                while r > p as isize - channels as isize {
                    let u = r as usize;
                    buf[u] = buf[u + 1].wrapping_sub(buf[u]);
                    r -= 1;
                }
            }
            cur = 0;
            done += 1;
            if done == self.last_frame_len && bits.left() / 8 == 4 {
                frames = self.last_frame_len;
                break;
            }
        }
        // the frame's CRC follows, on a byte boundary
        bits.pos = bits.pos.div_ceil(8) * 8;
        if bits.left() < 32 {
            return Err(bad("the frame has no CRC"));
        }
        buf.truncate(frames * channels);
        Ok(buf)
    }
}

impl Decoder for TtaDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let ints = self.decode_frame(&packet.data)?;
        let samples: Vec<f64> = match self.h.bytes() {
            1 => ints.iter().map(|&v| ((v as u8).wrapping_add(0x80) as f64 - 128.0) / 128.0).collect(),
            2 => ints.iter().map(|&v| v as i16 as f64 / 32768.0).collect(),
            _ => ints.iter().map(|&v| v.wrapping_mul(256) as f64 / 2147483648.0).collect(),
        };
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: self.h.sample_rate, channels: self.h.channels, pts: packet.pts, samples })])
    }

    /// Frames are independent: there is nothing to forget.
    fn reset(&mut self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests;
