//! RCV (`.rcv`): the VC-1 test bitstream of the FATE suite (FFmpeg's `vc1test` demuxer, LGPL-2.1
//! or later). A 24-bit frame count, a `0xC5` tag and the size of the sequence header; the 4-byte
//! sequence header (the decoder's extradata), the padding to that size, the height and the width,
//! a `0xC` word, eight bytes, and the frame rate (`0xFFFFFFFF` for a millisecond time base, in
//! which the packets carry their presentation times). Each packet is a 24-bit size, a flags byte
//! (`0x80` for a key frame), a 32-bit presentation time and the frame.
//!
//! The file is walked once to build the frame table, which goes to the MP4 reader's machinery
//! (`Mp4Demuxer::from_parts`) like IVF. Demuxing only: the file is read, not written.

use crate::mp4demux::{Config, Mp4Demuxer, Sample, TrackInfo};
use ironav_core::{CodecId, Error, Rational, Result, StreamInfo, StreamParams};
use std::io::{BufReader, Read, Seek, SeekFrom};

/// The most frames indexed.
const MAX_FRAMES: usize = 1 << 24;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("RCV: {msg}"))
}

fn rl32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Whether `magic` (the first bytes of a file) starts an RCV file: the tag and the sequence header
/// size, and the `0xC` word after the sequence header's picture size fields.
pub fn looks_like_rcv(magic: &[u8]) -> bool {
    if magic.len() < 24 || magic[3] != 0xC5 {
        return false;
    }
    let size = rl32(&magic[4..8]) as usize;
    size >= 4 && size <= magic.len() - 20 && rl32(&magic[size + 16..size + 20]) == 0xC
}

/// Opens an RCV file for reading.
pub fn open<R: Read + Seek + Send>(mut r: R) -> Result<Mp4Demuxer<R>> {
    let total = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    let mut head = [0u8; 8];
    r.read_exact(&mut head).map_err(|_| bad("the file is shorter than its header"))?;
    if head[3] != 0xC5 {
        return Err(bad("not an RCV file"));
    }
    let size = rl32(&head[4..8]) as u64;
    if size < 4 {
        return Err(bad("the sequence header is shorter than four bytes"));
    }
    let mut extradata = [0u8; 4];
    r.read_exact(&mut extradata).map_err(|_| bad("the file is shorter than its sequence header"))?;
    // the picture size follows the sequence header; then the 0xC word, eight bytes and the frame rate
    let mut tail = [0u8; 8];
    r.seek(SeekFrom::Start(8 + size))?;
    r.read_exact(&mut tail).map_err(|_| bad("the file is shorter than its picture size"))?;
    let (height, width) = (rl32(&tail[0..4]), rl32(&tail[4..8]));
    let mut word = [0u8; 4];
    r.read_exact(&mut word).map_err(|_| bad("the file is shorter than its header"))?;
    if rl32(&word) != 0xC {
        return Err(bad("the header is not an RCV header"));
    }
    let mut skip = [0u8; 8];
    r.read_exact(&mut skip).map_err(|_| bad("the file is shorter than its header"))?;
    let mut fps_bytes = [0u8; 4];
    r.read_exact(&mut fps_bytes).map_err(|_| bad("the file is shorter than its header"))?;
    let fps = rl32(&fps_bytes);
    if width == 0 || height == 0 {
        return Err(bad("the header gives no picture size"));
    }
    if width > 16384 || height > 16384 {
        return Err(bad("the picture size is out of range"));
    }
    // a millisecond time base carries the presentation times; otherwise the frames are numbered
    let millis = fps == 0xFFFF_FFFF;
    let fps = if millis || fps == 0 { 1 } else { fps };
    let time_base = if millis { Rational::new(1, 1000) } else { Rational::new(1, fps as i64) };

    let mut samples: Vec<Sample> = Vec::new();
    let mut times: Vec<i64> = Vec::new();
    let mut pos = 32 + size;
    {
        let mut b = BufReader::with_capacity(1 << 16, &mut r);
        b.seek(SeekFrom::Start(pos))?;
        while pos + 8 <= total && samples.len() < MAX_FRAMES {
            let mut h = [0u8; 8];
            if b.read_exact(&mut h).is_err() {
                break;
            }
            let frame = u32::from_le_bytes([h[0], h[1], h[2], 0]) as u64;
            let key = h[3] & 0x80 != 0;
            let pts = rl32(&h[4..8]) as i64;
            let body = pos + 8;
            if body + frame > total {
                break; // the last frame is cut short
            }
            let t = if millis { pts } else { samples.len() as i64 };
            samples.push(Sample { stream: 0, sync: key, offset: body, size: frame as u32, dts: t, cts_offset: 0, duration: 0 });
            times.push(t);
            b.seek_relative(frame as i64)?;
            pos = body + frame;
        }
    }
    if samples.is_empty() {
        return Err(bad("the file holds no frames"));
    }
    // a frame lasts until the next one; the last lasts as long as the one before it
    let n = samples.len();
    for i in 0..n {
        let d = if i + 1 < n { times[i + 1] - times[i] } else if i > 0 { times[i] - times[i - 1] } else { 1 };
        samples[i].duration = u32::try_from(d.max(0)).unwrap_or(u32::MAX);
    }
    let span: i64 = samples.iter().map(|s| s.duration as i64).sum();
    let frame_rate = if millis {
        if span > 0 {
            let (fn_, fd) = (n as i64 * time_base.den, span * time_base.num);
            let g = crate::mp4demux::gcd(fn_, fd);
            Rational::new(fn_ / g, fd / g)
        } else {
            Rational::new(0, 1)
        }
    } else {
        Rational::new(fps as i64, 1)
    };
    let config = Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 };
    let params = StreamParams::Video { width, height, pix_fmt: config.pix_fmt(), frame_rate };
    let stream = StreamInfo {
        index: 0,
        codec: CodecId::Wmv3,
        time_base,
        duration: Some(span),
        bits: None,
        extradata: extradata.to_vec(),
        lead_in: 0,
        params,
    };
    let track = TrackInfo { stream, config, convert: false, swap: 0, unwrap: Vec::new(), meta: Default::default() };
    Ok(Mp4Demuxer::from_parts(r, "rcv", vec![track], samples))
}
