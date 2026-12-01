//! Raw VC-1 elementary streams (`.vc1`, the Advanced profile): a start-code stream of sequence
//! headers (`00 00 01 0F`), entry points (`0E`), frames (`0D`), fields (`0C`) and slices (`0B`),
//! split into frames as FFmpeg's VC-1 parser does: a frame starts at a sequence header, entry point
//! or frame start code that follows a frame's data, and field and slice start codes belong to the
//! frame before them. The sequence header and entry point of the first frame are the stream's
//! extradata (the decoder also accepts them in every frame, where the stream repeats them).
//!
//! The frame size comes from the entry point's coded size when it has one, else from the sequence
//! header's maximum coded size; the frame rate from the display extension when it gives one, else
//! 25 frames a second. Frame `n` has presentation time `n`. A frame is a key frame when its picture is
//! an I picture (or a BI picture) and the sequence is progressive. Demuxing only: the file is read,
//! not written. Only the Advanced profile is probed (the Simple and Main profiles are WMV3 streams).

use crate::mp4demux::{Config, Mp4Demuxer, Sample, TrackInfo};
use ironav_core::{CodecId, Error, Rational, Result, StreamInfo, StreamParams};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};

const FRAME: u8 = 0x0D;
const ENTRY_POINT: u8 = 0x0E;
const SEQ_HDR: u8 = 0x0F;

/// The frame rates of the display extension (`ff_vc1_fps_nr`, `ff_vc1_fps_dr`).
const FPS_NR: [i64; 7] = [24, 25, 30, 50, 60, 48, 72];
const FPS_DR: [i64; 2] = [1000, 1001];

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("VC-1: {msg}"))
}

/// Whether `magic` (the first bytes of a file) starts a VC-1 Advanced profile elementary stream: a
/// sequence header start code whose profile is 3.
pub fn looks_like_vc1(magic: &[u8]) -> bool {
    magic.len() >= 5 && magic[..4] == [0, 0, 1, SEQ_HDR] && magic[4] >> 6 == 3
}

/// A start code of the stream: the position of its first zero byte, its code byte and the byte that
/// follows it (the first byte of the payload, which tells the picture type of a frame).
struct Code {
    pos: u64,
    code: u8,
    first: Option<u8>,
}

/// Every start code of the stream, read in one pass.
fn scan<R: Read + Seek>(r: &mut R) -> Result<Vec<Code>> {
    r.seek(SeekFrom::Start(0))?;
    let mut codes: Vec<Code> = Vec::new();
    let mut buf = BufReader::with_capacity(1 << 16, r);
    let mut pos: u64 = 0;
    let mut zeros = 0u32;
    let mut awaiting_code: Option<u64> = None;
    let mut awaiting_first: Option<usize> = None;
    loop {
        let chunk = buf.fill_buf()?;
        if chunk.is_empty() {
            break;
        }
        for &b in chunk {
            if let Some(i) = awaiting_first.take() {
                codes[i].first = Some(b);
            }
            if let Some(start) = awaiting_code.take() {
                codes.push(Code { pos: start, code: b, first: None });
                awaiting_first = Some(codes.len() - 1);
            }
            if b == 1 && zeros >= 2 {
                awaiting_code = Some(pos - 2);
                zeros = 0;
            } else if b == 0 {
                zeros += 1;
            } else {
                zeros = 0;
            }
            pos += 1;
        }
        let n = chunk.len();
        buf.consume(n);
    }
    Ok(codes)
}

/// The payload without its emulation prevention bytes (`vc1_unescape_buffer`).
fn unescape(src: &[u8]) -> Vec<u8> {
    let size = src.len();
    if size < 4 {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(size);
    let mut i = 0;
    while i < size {
        if src[i] == 3 && i >= 2 && src[i - 1] == 0 && src[i - 2] == 0 && i < size - 1 && src[i + 1] < 4 {
            out.push(src[i + 1]);
            i += 2;
        } else {
            out.push(src[i]);
            i += 1;
        }
    }
    out
}

/// The bits of an unescaped header, read most significant first; past the end they are zeros.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> bool {
        let byte = self.data.get(self.pos >> 3).copied().unwrap_or(0);
        let b = byte >> (7 - (self.pos & 7)) & 1 == 1;
        self.pos += 1;
        b
    }

    fn read(&mut self, n: usize) -> u32 {
        (0..n).fold(0, |v, _| (v << 1) | self.bit() as u32)
    }

    fn skip(&mut self, n: usize) {
        self.pos += n;
    }
}

/// What the headers of the stream give: the picture size, the frame rate and whether the sequence is
/// interlaced.
struct Headers {
    width: u32,
    height: u32,
    frame_rate: Rational,
    interlace: bool,
}

/// The sequence header (`decode_sequence_header_adv`) for the size, the interlace flag and the frame
/// rate: returns (the maximum coded size, the interlace flag, the frame rate if the display extension
/// gives one).
fn parse_sequence(payload: &[u8]) -> Result<((u32, u32), bool, Option<Rational>)> {
    let mut br = Bits { data: payload, pos: 0 };
    if br.read(2) != 3 {
        return Err(bad("only the Advanced profile is read from a raw stream"));
    }
    br.skip(3 + 2 + 3 + 5 + 1);
    let w = (br.read(12) + 1) << 1;
    let h = (br.read(12) + 1) << 1;
    br.skip(1); // BROADCAST
    let interlace = br.bit();
    br.skip(1 + 1 + 1 + 1); // TFCNTR, FINTERPFLAG, reserved, PSF
    let mut rate = None;
    if br.bit() {
        br.skip(28); // the display size
        if br.bit() && br.read(4) == 15 {
            br.skip(16); // the aspect ratio
        }
        if br.bit() {
            if br.bit() {
                rate = Some(Rational::new(br.read(16) as i64 + 1, 32));
            } else {
                let nr = br.read(8) as usize;
                let dr = br.read(4) as usize;
                if (1..8).contains(&nr) && (1..3).contains(&dr) {
                    rate = Some(Rational::new(FPS_NR[nr - 1] * 1000, FPS_DR[dr - 1]));
                }
            }
        }
    }
    Ok(((w, h), interlace, rate))
}

/// The coded size an entry point carries, when it does (`ff_vc1_decode_entry_point`).
fn parse_entry_point(payload: &[u8], hrd_buckets: usize) -> Option<(u32, u32)> {
    let mut br = Bits { data: payload, pos: 0 };
    br.skip(13 + 8 * hrd_buckets);
    if br.bit() {
        let w = (br.read(12) + 1) << 1;
        let h = (br.read(12) + 1) << 1;
        Some((w, h))
    } else {
        None
    }
}

/// The HRD bucket count of a sequence header (its display extension and HRD fields come last).
fn hrd_buckets(payload: &[u8]) -> usize {
    let mut br = Bits { data: payload, pos: 0 };
    br.skip(2 + 3 + 2 + 3 + 5 + 1 + 24 + 1 + 1 + 1 + 1 + 1 + 1);
    if br.bit() {
        br.skip(28);
        if br.bit() && br.read(4) == 15 {
            br.skip(16);
        }
        if br.bit() {
            if br.bit() {
                br.skip(16);
            } else {
                br.skip(12);
            }
        }
        if br.bit() {
            br.skip(24);
        }
    }
    if br.bit() {
        br.read(5) as usize
    } else {
        0
    }
}

/// The headers of the stream from its first frame's bytes (the sequence header and entry point
/// that come before the frame start code).
fn headers(extradata: &[u8]) -> Result<Headers> {
    let mut seq: Option<(Vec<u8>, usize)> = None;
    let mut entry: Option<Vec<u8>> = None;
    for (code, payload) in segments(extradata) {
        match code {
            Some(SEQ_HDR) => {
                let bytes = unescape(payload);
                let buckets = hrd_buckets(&bytes);
                seq = Some((bytes, buckets));
            }
            Some(ENTRY_POINT) => entry = Some(unescape(payload)),
            _ => {}
        }
    }
    let (seq_bytes, buckets) = seq.ok_or_else(|| bad("the first frame has no sequence header"))?;
    let (coded, interlace, rate) = parse_sequence(&seq_bytes)?;
    let (width, height) = match entry.as_deref().and_then(|e| parse_entry_point(e, buckets)) {
        Some(size) => size,
        None => coded,
    };
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(bad("the picture size is out of range"));
    }
    Ok(Headers { width, height, frame_rate: rate.unwrap_or(Rational::new(25, 1)), interlace })
}

/// The start-code segments of a stream fragment: the code byte and the payload after it, up to the
/// next start code (empty payloads dropped).
fn segments(data: &[u8]) -> Vec<(Option<u8>, &[u8])> {
    let is_start = |i: usize| i + 4 <= data.len() && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1;
    let mut out = Vec::new();
    let mut start = 0;
    while is_start(start) {
        let next = (start + 4..data.len()).find(|&i| is_start(i)).unwrap_or(data.len());
        if next > start + 4 {
            out.push((Some(data[start + 3]), &data[start + 4..next]));
        }
        if next >= data.len() {
            break;
        }
        start = next;
    }
    out
}

/// Opens a raw VC-1 Advanced profile stream for reading.
pub fn open<R: Read + Seek + Send>(mut r: R) -> Result<Mp4Demuxer<R>> {
    let total = r.seek(SeekFrom::End(0))?;
    let codes = scan(&mut r)?;
    // the frames: a unit starts at a sequence header, entry point or frame code that follows a frame
    let mut units: Vec<(u64, u64, usize)> = Vec::new(); // (start, end, the frame's code index)
    let mut cur: Option<(u64, Option<usize>)> = None;
    for (i, c) in codes.iter().enumerate() {
        match cur {
            None => cur = Some((c.pos, (c.code == FRAME).then_some(i))),
            Some((start, frame)) if frame.is_some() && matches!(c.code, FRAME | ENTRY_POINT | SEQ_HDR) => {
                units.push((start, c.pos, frame.unwrap_or(0)));
                cur = Some((c.pos, (c.code == FRAME).then_some(i)));
            }
            Some((start, None)) if c.code == FRAME => cur = Some((start, Some(i))),
            Some(_) => {}
        }
    }
    if let Some((start, Some(frame))) = cur {
        units.push((start, total, frame));
    }
    let Some(&(first_start, first_end, first_frame)) = units.first() else {
        return Err(bad("the file holds no frames"));
    };
    // the extradata: the first unit's bytes before its frame start code
    let frame_pos = codes[first_frame].pos;
    if frame_pos <= first_start || frame_pos > first_end {
        return Err(bad("the first frame has no sequence header"));
    }
    let mut head = vec![0u8; (frame_pos - first_start) as usize];
    r.seek(SeekFrom::Start(first_start))?;
    r.read_exact(&mut head)?;
    let info = headers(&head)?;

    let time_base = Rational::new(info.frame_rate.den, info.frame_rate.num);
    let mut samples = Vec::with_capacity(units.len());
    for (i, &(start, end, frame)) in units.iter().enumerate() {
        let first = codes[frame].first.unwrap_or(0);
        // an I picture is coded 110, a BI picture 1110, a P picture 0 or 1111, a B picture 10
        let key = !info.interlace && (first & 0xE0 == 0xC0 || first & 0xF0 == 0xE0);
        samples.push(Sample { stream: 0, sync: key, offset: start, size: (end - start) as u32, dts: i as i64, cts_offset: 0, duration: 1 });
    }
    let n = samples.len() as i64;
    let config = Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 };
    let params = StreamParams::Video { width: info.width, height: info.height, pix_fmt: config.pix_fmt(), frame_rate: info.frame_rate };
    let stream = StreamInfo {
        index: 0,
        codec: CodecId::Vc1,
        time_base,
        duration: Some(n),
        bits: None,
        extradata: head,
        lead_in: 0,
        params,
    };
    let track = TrackInfo { stream, config, convert: false, swap: 0, unwrap: Vec::new(), meta: Default::default() };
    Ok(Mp4Demuxer::from_parts(r, "vc1", vec![track], samples))
}
