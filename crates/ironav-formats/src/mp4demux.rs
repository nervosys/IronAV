//! MP4 / QuickTime (ISO BMFF) reader.
//!
//! The `moov` index (and the `moof` boxes of a fragmented file) is read into memory and turned into a
//! flat list of samples; the media data is never read until a packet is asked for. Packets come out
//! in decode-time order across all tracks, which is the order the engine's input merge expects. The
//! Matroska reader builds the same list of samples and reuses everything below it.
//!
//! H.264 and HEVC samples are length-prefixed in the file; they are rewritten as Annex B here
//! (start codes, with the parameter sets from `avcC` / `hvcC` put in front of every sync
//! sample), which is the form the hardware decoder and the MP4 writer both use. Other codecs
//! are exposed so they can be named in errors, and their samples pass through untouched.

use ironav_core::{CodecId, Demuxer, Error, ErrorCode, Packet, PixelFormat, Rational, Result, StreamInfo, StreamParams};
use std::io::{Read, Seek, SeekFrom};

mod colour;
pub(crate) mod live;
pub(crate) use colour::VideoMeta;

/// Sanity cap on the size of the index we are willing to hold in memory.
const MAX_MOOV: u64 = 1 << 30;

pub(crate) fn corrupt(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("MP4: {msg}"))
}

/// Whether `magic` (the first 12 bytes of a file) looks like an MP4 or QuickTime file.
pub fn looks_like_mp4(magic: &[u8]) -> bool {
    magic.len() >= 12 && matches!(&magic[4..8], b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide")
}

/// Whether `magic` (the first bytes of a file) is QuickTime: a `qt  ` major brand, or an index,
/// media or padding box with no `ftyp` in front, which old QuickTime writers leave.
pub fn looks_like_mov(magic: &[u8]) -> bool {
    magic.len() >= 12 && (matches!(&magic[4..8], b"moov" | b"mdat" | b"wide" | b"free") || (&magic[4..8] == b"ftyp" && &magic[8..12] == b"qt  "))
}

struct Boxes<'a> {
    data: &'a [u8],
}

impl<'a> Iterator for Boxes<'a> {
    type Item = Result<([u8; 4], &'a [u8])>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.data.is_empty() {
            return None;
        }
        if self.data.len() < 8 {
            self.data = &[];
            return Some(Err(corrupt("truncated box header")));
        }
        let size = u32::from_be_bytes(self.data[..4].try_into().unwrap()) as u64;
        let kind: [u8; 4] = self.data[4..8].try_into().unwrap();
        let (hdr, total) = match size {
            0 => (8, self.data.len() as u64),
            1 if self.data.len() >= 16 => (16, u64::from_be_bytes(self.data[8..16].try_into().unwrap())),
            1 => {
                self.data = &[];
                return Some(Err(corrupt("truncated 64-bit box header")));
            }
            n => (8, n),
        };
        if total < hdr as u64 || total > self.data.len() as u64 {
            self.data = &[];
            return Some(Err(corrupt(format!("box '{}' has a size that runs past its parent", String::from_utf8_lossy(&kind)))));
        }
        let body = &self.data[hdr..total as usize];
        self.data = &self.data[total as usize..];
        Some(Ok((kind, body)))
    }
}

fn boxes(data: &[u8]) -> Boxes<'_> {
    Boxes { data }
}

/// First child box of `kind`, if any.
fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Result<Option<&'a [u8]>> {
    for b in boxes(data) {
        let (k, body) = b?;
        if &k == kind {
            return Ok(Some(body));
        }
    }
    Ok(None)
}

/// The channels of the core described by the body of a `ddts` box (ETSI TS 102 114 annex E): the
/// core layout (the audio mode) and the LFE flag, after the rates and the sample depth. `None` when
/// the box has no core (size 0) or an unlisted layout.
fn ddts_channels(b: &[u8]) -> Option<u16> {
    const CHANNELS: [u16; 10] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5];
    let (lfe, layout, core_size) = (b.get(13)? & 1, b.get(14)? >> 2, (u32::from(*b.get(14)? & 3) << 12) | (u32::from(*b.get(15)?) << 4) | u32::from(b.get(16)? >> 4));
    (core_size > 0).then(|| CHANNELS.get(layout as usize).map(|c| c + u16::from(lfe)))?
}

fn need<'a>(data: &'a [u8], kind: &[u8; 4], within: &str) -> Result<&'a [u8]> {
    child(data, kind)?.ok_or_else(|| corrupt(format!("'{}' box missing from '{within}'", String::from_utf8_lossy(kind))))
}

fn be32(d: &[u8], at: usize) -> Result<u32> {
    d.get(at..at + 4).map(|b| u32::from_be_bytes(b.try_into().unwrap())).ok_or_else(|| corrupt("box is shorter than its fields"))
}

fn be16(d: &[u8], at: usize) -> Result<u16> {
    d.get(at..at + 2).map(|b| u16::from_be_bytes(b.try_into().unwrap())).ok_or_else(|| corrupt("box is shorter than its fields"))
}

/// Entries of a table box: after version/flags and an entry count, `entry` bytes each.
fn table(d: &[u8], entry: usize) -> Result<(usize, &[u8])> {
    let n = be32(d, 4)? as usize;
    let rows = d.get(8..).unwrap_or(&[]);
    if n.checked_mul(entry).is_none_or(|need| need > rows.len()) {
        return Err(corrupt("table claims more entries than it holds"));
    }
    Ok((n, rows))
}

#[derive(Debug)]
pub(crate) struct Config {
    /// Annex B parameter sets to put before sync samples (empty for other codecs).
    pub prefix: Vec<u8>,
    pub nal_length: usize,
    /// Bits per sample of the video: 8, or 10 for 4:2:0 high-bit-depth profiles.
    pub bits: u8,
    /// chroma_format_idc of the video: 0 monochrome, 1 4:2:0, 2 4:2:2 (8-bit H.264 and MPEG-2 only).
    pub chroma: u8,
}

impl Config {
    /// The format the stream is declared as. Monochrome 8-bit is declared gray so the GPU, which cannot
    /// decode it, is not chosen.
    pub(crate) fn pix_fmt(&self) -> PixelFormat {
        let layout = match self.chroma {
            0 if self.bits == 8 => return PixelFormat::Gray8,
            2 => PixelFormat::Yuv422p,
            3 => PixelFormat::Yuv444p,
            _ => PixelFormat::Yuv420p,
        };
        layout.with_depth(self.bits).unwrap_or(layout)
    }
}

/// Sets an MPEG-2 track's pixel format from the sequence header and extension of its first picture, for
/// a container whose codec configuration has none (FFmpeg writes MPEG-2 tracks that way, so the
/// configuration cannot say 4:2:2). `first` is the start of the track's first sample.
pub(crate) fn mpeg2_chroma_from_picture(t: &mut TrackInfo, first: &[u8]) {
    if t.stream.codec != CodecId::Mpeg2Video || t.config.chroma == 2 {
        return;
    }
    t.config.chroma = crate::mpegvideo::chroma_of(CodecId::Mpeg2Video, first);
    if let StreamParams::Video { pix_fmt, .. } = &mut t.stream.params {
        *pix_fmt = t.config.pix_fmt();
    }
}

/// A transform that turns a stored frame back into the frame the codec sees (Matroska content encodings).
#[derive(Clone, Debug)]
pub(crate) enum Unwrap {
    /// Header stripping: these bytes went in front of every frame.
    Prepend(Vec<u8>),
    /// zlib compression (RFC 1950) of the whole frame.
    Inflate,
    /// A D-10 (SMPTE 331M) AES3 element: a 4-byte header, then for each sample 8 channels of 32-bit
    /// little-endian AES3 words, of which the first `channels` are kept as `bits`-bit (16 or 24) PCM.
    Aes3 { channels: usize, bits: u8 },
}

/// The most a compressed frame may inflate to.
const MAX_INFLATED: u64 = 256 << 20;

/// Applies `steps` to a stored frame, first step first.
pub(crate) fn unwrap_frame(steps: &[Unwrap], mut data: Vec<u8>) -> Result<Vec<u8>> {
    for step in steps {
        data = match step {
            Unwrap::Prepend(prefix) => [prefix.as_slice(), data.as_slice()].concat(),
            Unwrap::Inflate => {
                let mut out = Vec::with_capacity(data.len().saturating_mul(2).min(1 << 20));
                // a frame that inflates past the cap is a zip bomb, not a frame
                flate2::read::ZlibDecoder::new(&data[..])
                    .take(MAX_INFLATED + 1)
                    .read_to_end(&mut out)
                    .map_err(|e| corrupt(format!("a zlib-compressed frame does not inflate: {e}")))?;
                if out.len() as u64 > MAX_INFLATED {
                    return Err(corrupt("a zlib-compressed frame inflates to more than 256 MiB"));
                }
                out
            }
            Unwrap::Aes3 { channels, bits } => {
                let width = if *bits == 24 { 3 } else { 2 };
                let mut out = Vec::with_capacity(data.len().saturating_sub(4) / 32 * channels * width);
                for sample in data.get(4..).unwrap_or(&[]).as_chunks::<32>().0 {
                    for word in sample.as_chunks::<4>().0.iter().take(*channels) {
                        let w = u32::from_le_bytes(*word);
                        if width == 3 {
                            out.extend_from_slice(&((w >> 4) & 0xFF_FFFF).to_le_bytes()[..3]);
                        } else {
                            out.extend_from_slice(&(((w >> 12) & 0xFFFF) as u16).to_le_bytes());
                        }
                    }
                }
                out
            }
        };
    }
    Ok(data)
}

pub(crate) struct TrackInfo {
    pub stream: StreamInfo,
    pub config: Config,
    /// Whether samples are length-prefixed NAL units to be rewritten as Annex B (H.264 and HEVC).
    pub convert: bool,
    /// Byte width of each big-endian sample to reverse (QuickTime PCM), or 0.
    pub swap: usize,
    /// Undoes the frame's Matroska content encodings (header stripping, zlib), in order; empty for MP4.
    pub unwrap: Vec<Unwrap>,
    /// The colour description and HDR metadata the container gives a video track.
    pub meta: VideoMeta,
}

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    pub stream: u16,
    pub sync: bool,
    pub offset: u64,
    pub size: u32,
    pub dts: i64,
    pub cts_offset: i32,
    pub duration: u32,
}

pub(crate) fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a.abs().max(1) } else { gcd(b, a % b) }
}

pub struct Mp4Demuxer<R: Read + Seek + Send> {
    name: &'static str,
    r: R,
    pos: u64,
    streams: Vec<StreamInfo>,
    tracks: Vec<TrackInfo>,
    samples: Vec<Sample>,
    next: usize,
    discarded: Vec<bool>,
    /// Samples handed out per stream, to know when a stream's first sample is due.
    seen: Vec<u64>,
    /// What the container held besides its streams (Matroska chapters and attachments), and the tracks left out.
    chapters: Vec<ironav_core::Chapter>,
    attachments: Vec<ironav_core::Attachment>,
    unsupported: Vec<String>,
    /// Reusable large-packet buffers returned via `Demuxer::recycle_packet`.
    pkt_pool: Vec<Vec<u8>>,
}

impl<R: Read + Seek + Send> Mp4Demuxer<R> {
    pub fn open(r: R) -> Result<Self> {
        Self::open_inner(r, false)
    }

    /// Lightweight metadata-only open for `probe`: avoids expanding and sorting the full sample
    /// table for non-fragmented files, while returning identical stream metadata, durations,
    /// frame rates, colour/HDR info, and first-frame codec sniffing.
    pub fn probe(r: R) -> Result<Self> {
        Self::open_inner(r, true)
    }

    fn open_inner(mut r: R, probe_only: bool) -> Result<Self> {
        let len = r.seek(SeekFrom::End(0))?;
        let mut at = 0u64;
        let mut moov = None;
        let mut moofs: Vec<(u64, u64, u64)> = Vec::new(); // (box start, body start, body length)
        let mut quicktime = false;
        while at + 8 <= len {
            r.seek(SeekFrom::Start(at))?;
            let mut h = [0u8; 16];
            let n = r.read(&mut h)?.min(16);
            if n < 8 {
                break;
            }
            if at == 0 {
                quicktime = looks_like_mov(&h[..n]);
            }
            let size = u32::from_be_bytes(h[..4].try_into().unwrap()) as u64;
            let (hdr, total) = match size {
                0 => (8, len - at),
                1 if n >= 16 => (16, u64::from_be_bytes(h[8..16].try_into().unwrap())),
                1 => return Err(corrupt("truncated 64-bit box header")),
                s => (8, s),
            };
            if total < hdr || at + total > len {
                // A file cut short in mdat still has its index only if moov came first.
                if &h[4..8] == b"mdat" {
                    break;
                }
                return Err(corrupt(format!("box '{}' runs past the end of the file", String::from_utf8_lossy(&h[4..8]))));
            }
            if &h[4..8] == b"moov" {
                if total - hdr > MAX_MOOV {
                    return Err(corrupt("the index is implausibly large"));
                }
                r.seek(SeekFrom::Start(at + hdr))?;
                let mut body = vec![0u8; (total - hdr) as usize];
                r.read_exact(&mut body)?;
                let is_frag = probe_only && child(&body, b"mvex")?.is_some();
                moov = Some(body);
                if probe_only && !is_frag && moofs.is_empty() {
                    break;
                }
            }
            if &h[4..8] == b"moof" {
                if total - hdr > MAX_MOOV {
                    return Err(corrupt("a fragment header is implausibly large"));
                }
                moofs.push((at, at + hdr, total - hdr));
            }
            at += total;
        }
        let moov = moov.ok_or_else(|| {
            Error::new(ErrorCode::UnsupportedFormat, "MP4 has no 'moov' index (a file cut short while recording, or not an MP4)")
        })?;
        let mvex = child(&moov, b"mvex")?;
        if mvex.is_none() && !moofs.is_empty() {
            return Err(corrupt("the file has fragments but its index does not say so (no 'mvex')"));
        }

        let movie_ts = movie_timescale(&moov)?;
        let mut tracks = Vec::new();
        let mut ids: Vec<u32> = Vec::new();
        let mut samples = Vec::new();
        for b in boxes(&moov) {
            let (kind, body) = b?;
            if &kind != b"trak" {
                continue;
            }
            let before = samples.len();
            if let Some(mut t) = parse_trak(body, tracks.len(), &mut samples, movie_ts, probe_only)? {
                let tkhd = need(body, b"tkhd", "trak")?;
                t.meta.rotation = colour::rotation(tkhd);
                ids.push(if tkhd.first() == Some(&1) { be32(tkhd, 20)? } else { be32(tkhd, 12)? });
                tracks.push(t);
            } else {
                // a track of a kind or codec not read: its samples are not the next track's
                samples.truncate(before);
            }
        }
        if let Some(mvex) = mvex {
            let mut defaults: Vec<[u32; 3]> = vec![[0; 3]; ids.len()]; // duration, size, flags from each 'trex'
            for b in boxes(mvex) {
                let (kind, trex) = b?;
                if &kind == b"trex" {
                    if let Some(i) = ids.iter().position(|&id| id == be32(trex, 4).unwrap_or(0)) {
                        defaults[i] = [be32(trex, 12)?, be32(trex, 16)?, be32(trex, 20)?];
                    }
                }
            }
            let mut next_dts = vec![0i64; ids.len()];
            for (start, body_at, body_len) in moofs {
                r.seek(SeekFrom::Start(body_at))?;
                let mut body = vec![0u8; body_len as usize];
                r.read_exact(&mut body)?;
                parse_moof(&body, start, &ids, &defaults, &mut next_dts, &mut samples, usize::MAX)?;
            }
            // The index of a fragmented file is empty, so frame rate and length come from the fragments.
            for (i, t) in tracks.iter_mut().enumerate() {
                let (n, total) = samples.iter().filter(|s| s.stream as usize == i).fold((0i64, 0i64), |(n, d), s| (n + 1, d + s.duration as i64));
                t.stream.duration = Some(total);
                if let StreamParams::Video { frame_rate, .. } = &mut t.stream.params {
                    if total > 0 {
                        let (num, den) = (n * t.stream.time_base.den, total);
                        let g = gcd(num, den);
                        *frame_rate = Rational::new(num / g, den / g);
                    }
                }
            }
        }
        // An MPEG audio entry is taken as MP3 (object types 0x69 and 0x6B both), but its first frame says
        // whether it is Layer II, which is MP2 (FFmpeg writes MP2 as 0x69 too).
        for (i, t) in tracks.iter_mut().enumerate() {
            if t.stream.codec != CodecId::Mp3 {
                continue;
            }
            let Some(first) = samples.iter().find(|s| s.stream as usize == i) else { continue };
            let mut head = [0u8; 4];
            r.seek(SeekFrom::Start(first.offset))?;
            if r.read_exact(&mut head).is_ok() {
                if let Some(h) = ironav_codec::mp3::parse_frame(&head) {
                    t.stream.codec = h.codec();
                }
            }
        }
        for (i, t) in tracks.iter_mut().enumerate() {
            if t.stream.codec != CodecId::Mpeg2Video {
                continue;
            }
            let Some(first) = samples.iter().find(|s| s.stream as usize == i) else { continue };
            let mut head = vec![0u8; (first.size as usize).min(1024)];
            r.seek(SeekFrom::Start(first.offset))?;
            let n = r.read(&mut head)?;
            mpeg2_chroma_from_picture(t, &head[..n]);
        }
        // DNxHD and DNxHR: the sample entry does not say the bit depth or chroma format, the first frame's header does
        for (i, t) in tracks.iter_mut().enumerate() {
            if !matches!(t.stream.codec, CodecId::Dnxhd | CodecId::DvVideo) {
                continue;
            }
            let Some(first) = samples.iter().find(|s| s.stream as usize == i) else { continue };
            let mut head = vec![0u8; (first.size as usize).min(1024)];
            r.seek(SeekFrom::Start(first.offset))?;
            let n = r.read(&mut head)?;
            let probed = if t.stream.codec == CodecId::DvVideo {
                ironav_codec::dv::probe(&head[..n]).map(|p| p.2)
            } else {
                ironav_codec::dnxhd::probe(&head[..n]).map(|p| p.2)
            };
            if let (Some(p), StreamParams::Video { pix_fmt, .. }) = (probed, &mut t.stream.params) {
                *pix_fmt = p;
            }
        }
        if tracks.is_empty() {
            return Err(Error::new(ErrorCode::UnsupportedCodec, "the MP4 has no audio or video track IronAV recognises"));
        }
        if probe_only {
            samples.clear();
        }
        Ok(Self::from_parts(r, if quicktime { "mov" } else { "mp4" }, tracks, samples))
    }

    /// A demuxer over samples some other container reader has found: `samples` index into `tracks`
    /// and `offset` is a position in `r`. Puts them in decode-time order across tracks.
    pub(crate) fn from_parts(r: R, name: &'static str, tracks: Vec<TrackInfo>, mut samples: Vec<Sample>) -> Self {
        // Decode-time order across tracks; stable, so ties keep track order.
        let scale: Vec<f64> = tracks.iter().map(|t| t.stream.time_base.as_f64()).collect();
        samples.sort_by(|a, b| (a.dts as f64 * scale[a.stream as usize]).total_cmp(&(b.dts as f64 * scale[b.stream as usize])));
        let n = tracks.len();
        let streams = tracks.iter().map(|t| t.stream.clone()).collect();
        Self { name, r, pos: u64::MAX, streams, tracks, samples, next: 0, discarded: vec![false; n], seen: vec![0; n], chapters: Vec::new(), attachments: Vec::new(), unsupported: Vec::new(), pkt_pool: Vec::new() }
    }

    /// Adds what a container holds besides its streams: chapters, attachments, and a description of each track left out.
    pub(crate) fn with_extras(mut self, chapters: Vec<ironav_core::Chapter>, attachments: Vec<ironav_core::Attachment>, unsupported: Vec<String>) -> Self {
        self.chapters = chapters;
        self.attachments = attachments;
        self.unsupported = unsupported;
        self
    }
}

fn be64(d: &[u8], at: usize) -> Result<u64> {
    d.get(at..at + 8).map(|b| u64::from_be_bytes(b.try_into().unwrap())).ok_or_else(|| corrupt("box is shorter than its fields"))
}

/// Add the samples of one `moof` to `samples`. `defaults` holds each track's `trex` duration, size
/// and flags; `next_dts` is where each track's next sample starts when a fragment has no `tfdt`.
/// At most `limit` samples are added.
fn parse_moof(moof: &[u8], moof_start: u64, ids: &[u32], defaults: &[[u32; 3]], next_dts: &mut [i64], samples: &mut Vec<Sample>, limit: usize) -> Result<()> {
    let first = samples.len();
    // a traf with neither a base offset nor default-base-is-moof continues where the previous
    // traf's data ended (ISO/IEC 14496-12 8.8.7.1); the first starts at the moof
    let mut prev_end = moof_start;
    for b in boxes(moof) {
        let (kind, traf) = b?;
        if &kind != b"traf" {
            continue;
        }
        let tfhd = need(traf, b"tfhd", "traf")?;
        let flags = be32(tfhd, 0)? & 0xFF_FFFF;
        let Some(ti) = ids.iter().position(|&id| id == be32(tfhd, 4).unwrap_or(0)) else { continue };
        let mut at = 8;
        let mut base = if flags & 0x2_0000 != 0 { moof_start } else { prev_end };
        if flags & 1 != 0 {
            base = be64(tfhd, at)?;
            at += 8;
        }
        if flags & 2 != 0 {
            at += 4;
        }
        let mut def = defaults[ti];
        for (bit, slot) in [(0x8, 0), (0x10, 1), (0x20, 2)] {
            if flags & bit != 0 {
                def[slot] = be32(tfhd, at)?;
                at += 4;
            }
        }
        if let Some(tfdt) = child(traf, b"tfdt")? {
            next_dts[ti] = if tfdt.first() == Some(&1) { be64(tfdt, 4)? as i64 } else { be32(tfdt, 4)? as i64 };
        }
        let mut cursor = base;
        for b in boxes(traf) {
            let (kind, trun) = b?;
            if &kind != b"trun" {
                continue;
            }
            let flags = be32(trun, 0)? & 0xFF_FFFF;
            let count = be32(trun, 4)? as usize;
            if count > trun.len() {
                return Err(corrupt("a fragment run claims more samples than it holds"));
            }
            if count > limit.saturating_sub(samples.len() - first) {
                return Err(corrupt("fragments describe more samples than IronAV holds at once"));
            }
            let mut at = 8;
            if flags & 1 != 0 {
                cursor = base.checked_add_signed(be32(trun, at)? as i32 as i64).ok_or_else(|| corrupt("a fragment's data offset is out of range"))?;
                at += 4;
            }
            let first_flags = if flags & 4 != 0 {
                at += 4;
                Some(be32(trun, at - 4)?)
            } else {
                None
            };
            for i in 0..count {
                let mut field = |present: bool, default: u32| -> Result<u32> {
                    if present {
                        at += 4;
                        be32(trun, at - 4)
                    } else {
                        Ok(default)
                    }
                };
                let duration = field(flags & 0x100 != 0, def[0])?;
                let size = field(flags & 0x200 != 0, def[1])?;
                let sample_flags = match (flags & 0x400 != 0, i, first_flags) {
                    (true, _, _) => field(true, 0)?,
                    (false, 0, Some(f)) => f,
                    _ => def[2],
                };
                let cts = field(flags & 0x800 != 0, 0)? as i32; // version 0 offsets are unsigned but never reach 2^31
                samples.push(Sample { stream: ti as u16, sync: sample_flags & 0x1_0000 == 0, offset: cursor, size, dts: next_dts[ti], cts_offset: cts, duration });
                cursor = cursor.checked_add(size as u64).ok_or_else(|| corrupt("a fragment's data runs past the largest offset"))?;
                next_dts[ti] = next_dts[ti].saturating_add(duration as i64);
            }
        }
        prev_end = cursor;
    }
    Ok(())
}

/// The most samples one track's index may list (a fixed-size `stsz` can claim billions in a few
/// bytes); 2^27 is a month of 48 kHz AAC packets or 50 days of 30 fps video.
const MAX_TRACK_SAMPLES: usize = 1 << 27;

fn parse_trak(trak: &[u8], index: usize, samples: &mut Vec<Sample>, movie_ts: u32, probe_only: bool) -> Result<Option<TrackInfo>> {
    let mdia = need(trak, b"mdia", "trak")?;
    let mdhd = need(mdia, b"mdhd", "mdia")?;
    let timescale = if mdhd.first() == Some(&1) { be32(mdhd, 20)? } else { be32(mdhd, 12)? };
    if timescale == 0 {
        return Err(corrupt("track has a zero time scale"));
    }
    let hdlr = need(mdia, b"hdlr", "mdia")?;
    let handler: [u8; 4] = hdlr.get(8..12).ok_or_else(|| corrupt("hdlr is too short"))?.try_into().unwrap();
    let is_sub = matches!(&handler, b"sbtl" | b"text" | b"subt");
    let is_video = match &handler {
        b"vide" => true,
        b"soun" | b"sbtl" | b"text" | b"subt" => false,
        _ => return Ok(None), // timecode, hints
    };
    let stbl = need(need(mdia, b"minf", "mdia")?, b"stbl", "minf")?;
    let stsd = need(stbl, b"stsd", "stbl")?;
    let Some(entry) = boxes(stsd.get(8..).unwrap_or(&[])).next().transpose()? else {
        return Err(corrupt("stsd has no sample entry"));
    };
    let (fourcc, e) = entry;
    // timed text (3GPP `tx3g`, and QuickTime's `text`) is the one kind of subtitle track read
    if is_sub && !matches!(&fourcc, b"tx3g" | b"text") {
        return Ok(None);
    }

    // Sample table, shared by every codec.
    let stts = need(stbl, b"stts", "stbl")?;
    let (n_stts, rows) = table(stts, 8)?;
    let deltas: Vec<(u32, u32)> = (0..n_stts).map(|i| Ok((be32(rows, i * 8)?, be32(rows, i * 8 + 4)?))).collect::<Result<_>>()?;
    let stsz = need(stbl, b"stsz", "stbl")?;
    let (fixed, count) = (be32(stsz, 4)?, be32(stsz, 8)? as usize);
    let size_rows = stsz.get(12..).unwrap_or(&[]);
    if fixed == 0 && count.checked_mul(4).is_none_or(|n| n > size_rows.len()) {
        return Err(corrupt("stsz claims more samples than it holds"));
    }
    // audio of a constant sample size whose samples each last one tick (PCM and G.711, a sample a frame)
    // is read in packets of up to 1024 samples of a chunk, as FFmpeg reads it: a packet a sample would
    // be hundreds of millions of packets for a film's sound
    let grouped = !is_video && fixed != 0 && deltas.iter().all(|&(n, d)| d == 1 || n == 0) && child(stbl, b"ctts")?.is_none();
    if count > MAX_TRACK_SAMPLES && !grouped {
        return Err(corrupt(format!("a track lists {count} samples, more than IronAV indexes")));
    }
    let size_of = |i: usize| -> u32 { if fixed != 0 { fixed } else { u32::from_be_bytes(size_rows[i * 4..i * 4 + 4].try_into().unwrap()) } };

    let first = samples.len();
    let (n, total_dur, last_dur) = if probe_only {
        let mut total_dur = 0i64;
        let mut last_dur = None;
        if grouped {
            if deltas.iter().map(|&(c, _)| c as u64).sum::<u64>() < count as u64 {
                return Err(corrupt("stts covers fewer samples than stsz"));
            }
            total_dur = count as i64;
            if count > 0 {
                last_dur = Some(((count - 1) % 1024 + 1) as u32);
            }
        } else {
            let mut rem = count;
            for &(c, d) in &deltas {
                if rem == 0 {
                    break;
                }
                let take = (c as usize).min(rem);
                if take > 0 {
                    total_dur += take as i64 * d as i64;
                    last_dur = Some(d);
                    rem -= take;
                }
            }
            if rem > 0 {
                return Err(corrupt("stts covers fewer samples than stsz"));
            }
        }
        // Record only the first sample's offset and size for codecs whose header is sniffed from sample 0.
        if count > 0 {
            let first_off = if let Some(co64) = child(stbl, b"co64")? {
                let (nc, rows) = table(co64, 8)?;
                if nc > 0 { Some(u64::from_be_bytes(rows[0..8].try_into().unwrap())) } else { None }
            } else {
                let stco = need(stbl, b"stco", "stbl")?;
                let (nc, rows) = table(stco, 4)?;
                if nc > 0 { Some(be32(rows, 0)? as u64) } else { None }
            };
            if let Some(off) = first_off {
                samples.push(Sample { stream: index as u16, sync: true, offset: off, size: size_of(0), dts: 0, cts_offset: 0, duration: last_dur.unwrap_or(0) });
            }
        }
        (count as i64, total_dur, last_dur)
    } else {
        let mut offsets: Vec<u64> = Vec::new();
        if let Some(co64) = child(stbl, b"co64")? {
            let (n, rows) = table(co64, 8)?;
            offsets.reserve(n);
            for i in 0..n {
                offsets.push(u64::from_be_bytes(rows[i * 8..i * 8 + 8].try_into().unwrap()));
            }
        } else {
            let stco = need(stbl, b"stco", "stbl")?;
            let (n, rows) = table(stco, 4)?;
            offsets.reserve(n);
            for i in 0..n {
                offsets.push(be32(rows, i * 4)? as u64);
            }
        }
        let stsc = need(stbl, b"stsc", "stbl")?;
        let (n_stsc, rows) = table(stsc, 12)?;
        let runs: Vec<(u32, u32)> = (0..n_stsc).map(|i| Ok((be32(rows, i * 12)?, be32(rows, i * 12 + 4)?))).collect::<Result<_>>()?;
        let runs_monotonic = runs.windows(2).all(|w| w[0].0 <= w[1].0);
        let sync: Option<Vec<u32>> = match child(stbl, b"stss")? {
            Some(s) => {
                let (n, rows) = table(s, 4)?;
                Some((0..n).map(|i| be32(rows, i * 4)).collect::<Result<_>>()?)
            }
            None => None,
        };
        let ctts: Vec<(u32, i32)> = match child(stbl, b"ctts")? {
            Some(c) => {
                let (n, rows) = table(c, 8)?;
                (0..n).map(|i| Ok((be32(rows, i * 8)?, be32(rows, i * 8 + 4)? as i32))).collect::<Result<_>>()?
            }
            None => Vec::new(),
        };

        // Expand: chunk layout gives offsets, stts gives times, ctts gives composition offsets.
        let mut dts = 0i64;
        let mut di = deltas.iter().copied();
        let mut cur_delta = di.next();
        let mut ci = ctts.iter().copied();
        let mut cur_cts = ci.next();
        let mut sample_no = 0usize;
        let mut stss_pos = 0usize;
        let mut run_idx = 0usize;
        let per_chunk_at = |chunk: usize, run_idx: &mut usize| -> u32 {
            if runs_monotonic {
                while *run_idx + 1 < runs.len() && (runs[*run_idx + 1].0 as usize) <= chunk + 1 {
                    *run_idx += 1;
                }
                runs.get(*run_idx).filter(|r| r.0 as usize <= chunk + 1).map_or(0, |r| r.1)
            } else {
                runs.iter().rev().find(|r| r.0 as usize <= chunk + 1).map_or(0, |r| r.1)
            }
        };
        if grouped {
            if deltas.iter().map(|&(n, _)| n as u64).sum::<u64>() < count as u64 {
                return Err(corrupt("stts covers fewer samples than stsz"));
            }
            for (chunk, &chunk_off) in offsets.iter().enumerate() {
                let per_chunk = per_chunk_at(chunk, &mut run_idx);
                let mut left = (per_chunk as usize).min(count - sample_no);
                let mut off = chunk_off;
                while left > 0 {
                    if samples.len() - first >= MAX_TRACK_SAMPLES {
                        return Err(corrupt("a track has more packets than IronAV indexes"));
                    }
                    let k = left.min(1024);
                    let size = u32::try_from(fixed as u64 * k as u64).map_err(|_| corrupt("a sample is too large"))?;
                    samples.push(Sample { stream: index as u16, sync: true, offset: off, size, dts, cts_offset: 0, duration: k as u32 });
                    off += size as u64;
                    dts += k as i64;
                    sample_no += k;
                    left -= k;
                }
                if sample_no >= count {
                    break;
                }
            }
        } else {
            samples.reserve(count);
            for (chunk, &chunk_off) in offsets.iter().enumerate() {
                let per_chunk = per_chunk_at(chunk, &mut run_idx);
                let mut off = chunk_off;
                for _ in 0..per_chunk {
                    if sample_no >= count {
                        break;
                    }
                    let size = size_of(sample_no);
                    let dur = loop {
                        match cur_delta {
                            Some((0, _)) => cur_delta = di.next(),
                            Some((n, d)) => {
                                cur_delta = Some((n - 1, d));
                                break d;
                            }
                            None => return Err(corrupt("stts covers fewer samples than stsz")),
                        }
                    };
                    let cts_offset = loop {
                        match cur_cts {
                            Some((0, _)) => cur_cts = ci.next(),
                            Some((n, o)) => {
                                cur_cts = Some((n - 1, o));
                                break o;
                            }
                            None => break 0,
                        }
                    };
                    let is_sync = match &sync {
                        None => true,
                        Some(list) => {
                            while stss_pos < list.len() && (list[stss_pos] as usize) < sample_no + 1 {
                                stss_pos += 1;
                            }
                            list.get(stss_pos).is_some_and(|&s| s as usize == sample_no + 1)
                        }
                    };
                    samples.push(Sample { stream: index as u16, sync: is_sync, offset: off, size, dts, cts_offset, duration: dur });
                    off += size as u64;
                    dts += dur as i64;
                    sample_no += 1;
                }
            }
        }
        if sample_no != count {
            return Err(corrupt("the chunk table covers fewer samples than stsz lists"));
        }
        ((samples.len() - first) as i64, dts, samples[first..].last().map(|s| s.duration))
    };

    let time_base = Rational::new(1, timescale as i64);
    let mut extradata = Vec::new();
    let mut swap = 0usize;
    let (codec, params, bits, config, convert) = if is_video {
        let codec = match &fourcc {
            b"avc1" | b"avc3" => CodecId::H264,
            b"hvc1" | b"hev1" => CodecId::Hevc,
            b"av01" => CodecId::Av1,
            b"vp09" => CodecId::Vp9,
            b"mp4v" => CodecId::Mpeg4,
            b"s263" | b"h263" => CodecId::H263,
            b"jpeg" | b"mjpa" => CodecId::Mjpeg,
            b"apco" | b"apcs" | b"apcn" | b"apch" | b"ap4h" | b"ap4x" => CodecId::ProRes,
            b"AVdn" | b"AVdh" => CodecId::Dnxhd,
            b"dvc " | b"dvcp" | b"dvpp" | b"dv5n" | b"dv5p" | b"dvh5" | b"dvh6" | b"dvhp" | b"dvhq" => CodecId::DvVideo,
            b"vc-1" => CodecId::Vc1,
            _ => return Ok(None),
        };
        let (width, height) = (be16(e, 24)? as u32, be16(e, 26)? as u32);
        // a version 1 QuickTime video entry has 16 more bytes before its child boxes
        let kids_at = if be16(e, 8)? == 1 { 94 } else { 78 };
        let kids = e.get(kids_at..).unwrap_or(&[]);
        // an mp4v entry holds MPEG-4 Part 2, MPEG-2 or MPEG-1 video: the esds object type says which
        // (only that entry has one: a QuickTime entry of DNxHD ends in a zero-size box, which is no box to look in)
        let codec = match (codec, if codec == CodecId::Mpeg4 { child(kids, b"esds")? } else { None }) {
            (CodecId::Mpeg4, Some(es)) => match esds_parts(es)?.0 {
                0x60..=0x65 => CodecId::Mpeg2Video,
                0x6A => CodecId::Mpeg1Video,
                _ => CodecId::Mpeg4,
            },
            (c, _) => c,
        };
        let config = match codec {
            CodecId::H264 => parse_avcc(need(kids, b"avcC", "the avc1 entry")?)?,
            CodecId::Hevc => parse_hvcc(need(kids, b"hvcC", "the hvc1 entry")?)?,
            CodecId::Av1 => {
                let c = need(kids, b"av1C", "the av01 entry")?;
                extradata = c.to_vec();
                av1c_config(c)?
            }
            CodecId::Vp9 => vpcc_config(child(kids, b"vpcC")?),
            CodecId::ProRes => {
                // the sample entry's FOURCC names the profile; 4444 is 12-bit 4:4:4, the others 10-bit 4:2:2
                extradata = fourcc.to_vec();
                let is444 = matches!(&fourcc, b"ap4h" | b"ap4x");
                Config { prefix: Vec::new(), nal_length: 0, bits: if is444 { 12 } else { 10 }, chroma: if is444 { 3 } else { 2 } }
            }
            CodecId::Mpeg4 => {
                // the decoder-specific info of the esds box holds the visual object and layer headers
                extradata = esds_config(need(kids, b"esds", "the mp4v entry")?)?.1;
                Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 }
            }
            CodecId::Mpeg2Video | CodecId::Mpeg1Video => {
                // the decoder-specific info, if there is any, holds the sequence header
                extradata = esds_parts(need(kids, b"esds", "the mp4v entry")?)?.1.unwrap_or_default();
                Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: crate::mpegvideo::chroma_of(codec, &extradata) }
            }
            CodecId::Vc1 => {
                // a dvc1 box (SMPTE RP 2025) holds a profile and level byte (0xC0 for the Advanced profile,
                // else there is no extradata), 6 more bytes, then the sequence header and entry point
                if let Some(d) = child(kids, b"dvc1")?.filter(|d| d.first().is_some_and(|b| b & 0xF0 == 0xC0)) {
                    extradata = d.get(7..).unwrap_or(&[]).to_vec();
                }
                Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 }
            }
            _ => Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 },
        };
        let total = total_dur;
        let frame_rate = if total > 0 {
            let (num, den) = (n * timescale as i64, total);
            let g = gcd(num, den);
            Rational::new(num / g, den / g)
        } else {
            Rational::new(0, 1)
        };
        let pix_fmt = config.pix_fmt();
        let params = StreamParams::Video { width, height, pix_fmt, frame_rate };
        (codec, params, None, config, matches!(codec, CodecId::H264 | CodecId::Hevc))
    } else if is_sub {
        // a tx3g entry holds its default style and font table after the 8 bytes every sample entry
        // starts with; a QuickTime `text` entry is another layout, and its samples are read with the
        // defaults of the format
        if &fourcc == b"tx3g" {
            extradata = e.get(8..).unwrap_or(&[]).to_vec();
            extradata.truncate(crate::subtitle::MAX_CUE_BYTES);
        }
        (CodecId::MovText, StreamParams::Subtitle, None, Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 }, false)
    } else {
        // QuickTime sound entries of version 1 and 2 carry extra fields before the child boxes.
        let version = be16(e, 8)?;
        let kids_at = match version {
            1 => 28 + 16,
            2 => 28 + 36,
            _ => 28,
        };
        let kids = e.get(kids_at..).unwrap_or(&[]);
        let pcm = quicktime_pcm(&fourcc, e, kids)?;
        // an mp4a entry whose object type is MPEG-1 or MPEG-2 audio holds MP3 (FFmpeg writes it so)
        let mpeg_audio = match child(kids, b"esds")? {
            Some(e) if &fourcc == b"mp4a" => matches!(esds_parts(e)?.0, 0x69 | 0x6B),
            _ => false,
        };
        // an mp4a entry whose object type is 0xA9 to 0xAC holds DTS (FFmpeg writes it so)
        let mp4a_dts = match child(kids, b"esds")? {
            Some(e) if &fourcc == b"mp4a" => matches!(esds_parts(e)?.0, 0xA9..=0xAC),
            _ => false,
        };
        let codec = match (&pcm, &fourcc) {
            (Some(p), _) => p.codec,
            (None, b"fLaC") => CodecId::Flac,
            (None, b"mp4a") if mpeg_audio => CodecId::Mp3,
            (None, b"mp4a") if mp4a_dts => CodecId::Dts,
            (None, b"mp4a") => CodecId::Aac,
            (None, b"Opus") => CodecId::Opus,
            (None, b"alac") => CodecId::Alac,
            (None, b"ac-3") => CodecId::Ac3,
            (None, b"ec-3") => CodecId::Eac3,
            // DTS with a core: core only, core and extension, and lossless with a core; `dtse` is an
            // extension substream alone (DTS Express), which has no core to decode
            (None, b"dtsc" | b"dtsh" | b"dtsl") => CodecId::Dts,
            // TrueHD, the only codec `mlpa` is used for
            (None, b"mlpa") => CodecId::TrueHd,
            (None, b".mp3") => CodecId::Mp3,
            // G.711 (a byte a sample), and IMA ADPCM as QuickTime has it (blocks of 34 bytes a channel
            // that are 64 frames, one block to a sample)
            (None, b"alaw") => CodecId::PcmAlaw,
            (None, b"ulaw") => CodecId::PcmMulaw,
            (None, b"ima4") => CodecId::AdpcmImaQt,
            _ => return Ok(None),
        };
        // version 2 states the rate and channel count in its own fields, as doubles and words
        let (mut channels, mut rate) = if version == 2 {
            (be32(e, 40)? as u16, e.get(32..40).map_or(0.0, |b| f64::from_be_bytes(b.try_into().unwrap())).round() as u32)
        } else {
            (be16(e, 16)?, be32(e, 24)? >> 16)
        };
        let mut bits = Some(be16(e, 18)? as u8).filter(|&b| b > 0);
        if let Some(p) = &pcm {
            bits = Some(p.bits);
        }
        match codec {
            CodecId::PcmAlaw | CodecId::PcmMulaw => bits = Some(8),
            CodecId::AdpcmImaQt => bits = None,
            _ => {}
        }
        if codec == CodecId::Flac {
            let dfla = need(e.get(kids_at..).unwrap_or(&[]), b"dfLa", "the fLaC entry")?;
            let si = dfla.get(4..).filter(|b| b.len() >= 4 + 34 && b[0] & 0x7F == 0).ok_or_else(|| corrupt("dfLa has no STREAMINFO block"))?;
            let packed = u64::from_be_bytes(si[4 + 10..4 + 18].try_into().unwrap());
            rate = (packed >> 44) as u32;
            channels = ((packed >> 41) & 7) as u16 + 1;
            bits = Some(((packed >> 36) & 31) as u8 + 1);
        }
        if codec == CodecId::Eac3 {
            // the dec3 box describes the independent substream, which is what the decoder outputs; the
            // entry's own count may include the channels of dependent substreams
            if let Some(c) = child(kids, b"dec3")?.and_then(ironav_codec::ac3::dec3_channels) {
                channels = c;
            }
        }
        if codec == CodecId::Dts {
            // the ddts box says what the core is; the entry's own count may be of the whole stream
            if let Some(c) = child(kids, b"ddts")?.and_then(ddts_channels) {
                channels = c;
            }
        }
        if codec == CodecId::TrueHd {
            // the dmlp box has the true rate (the entry's 16.16 field cannot hold 96 kHz and up) and
            // the channels of the presentation the decoder outputs
            if let Some((r, c)) = child(kids, b"dmlp")?.and_then(|b| b.get(..4)).and_then(|b| ironav_codec::mlp::dmlp_params(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))) {
                rate = r;
                channels = c;
            }
        }
        if codec == CodecId::Aac {
            extradata = aac_config(sound_child(kids, b"esds", "the mp4a entry")?)?;
            // HE-AAC v2 is a mono core with parametric stereo: two channels out, whatever the entry says
            // (many writers put the core's one there); SBR doubles the core's rate, which many
            // writers leave in the entry as well
            if ironav_codec::aac::parametric_stereo(&extradata) {
                channels = 2;
            }
            if let Some((out_rate, _)) = ironav_codec::aac::output_params(&extradata) {
                if out_rate == rate.saturating_mul(2) {
                    rate = out_rate;
                }
            }
        }
        if codec == CodecId::Opus {
            // the dOps box carries the OpusHead's fields, big-endian and without its magic; the
            // channel count is its own, as the sample entry's may be capped
            let d = need(e.get(kids_at..).unwrap_or(&[]), b"dOps", "the Opus entry")?;
            extradata = opus_head_from_dops(d)?;
            channels = d.get(1).copied().unwrap_or(0) as u16;
        }
        if codec == CodecId::Alac {
            // the box holds a version and flags, then the 24-byte ALACSpecificConfig, which has the true rate, channels and depth
            let body = need(e.get(kids_at..).unwrap_or(&[]), b"alac", "the alac entry")?;
            let cfg = match body.len() {
                28 => &body[4..],
                24 => body,
                _ => return Err(corrupt("alac is not a 24-byte ALACSpecificConfig")),
            };
            extradata = cfg.to_vec();
            bits = Some(cfg[5]);
            channels = cfg[9] as u16;
            rate = u32::from_be_bytes([cfg[20], cfg[21], cfg[22], cfg[23]]);
        }
        swap = pcm.as_ref().filter(|p| p.big && p.bits > 8).map_or(0, |p| p.bits as usize / 8);
        let params = StreamParams::Audio { sample_rate: rate, channels };
        (codec, params, bits, Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 }, false)
    };
    let mut duration: i64 = total_dur;
    let (lead_in, span) = edit_lead_in(trak, timescale, movie_ts)?;
    // an audio edit that starts late also ends where its segment does: the samples after it are not shown
    if let (Some(span), true, StreamParams::Audio { .. }) = (span, lead_in > 0, &params) {
        duration = span;
    }
    // an audio edit from the start that ends inside the last sample cuts that sample short: the padding of
    // a last block of fixed size (QuickTime `ima4`, as FFmpeg 9.1 writes it). Only when the movie's time
    // scale counts the track's samples exactly, so a segment rounded to the millisecond cuts nothing.
    if let (Some(span), 0, StreamParams::Audio { .. }) = (span, lead_in, &params) {
        let exact = movie_ts.is_multiple_of(timescale);
        if let (true, Some(ld)) = (exact, last_dur) {
            let cut = duration - span;
            if cut > 0 && cut < ld as i64 {
                if !probe_only {
                    if let Some(last) = samples[first..].last_mut() {
                        last.duration -= cut as u32;
                    }
                }
                duration = span;
            }
        }
    }
    let stream = StreamInfo { index, codec, time_base, duration: Some(duration), bits, extradata, lead_in, params };
    // a visual entry has 78 bytes of fields (94 for a version 1 QuickTime one) before its child boxes
    let meta = if is_video { colour::visual_meta(e.get(if be16(e, 8)? == 1 { 94 } else { 78 }..).unwrap_or(&[])) } else { VideoMeta::default() };
    Ok(Some(TrackInfo { stream, config, convert, swap, unwrap: Vec::new(), meta }))
}

/// The OpusHead for a `dOps` box (RFC 7845 section 5.1 in ISO BMFF form): the same fields, with
/// the multi-byte ones big-endian and no magic, so they are swapped into the OpusHead's order.
fn opus_head_from_dops(d: &[u8]) -> Result<Vec<u8>> {
    if d.len() < 11 || d[0] != 0 {
        return Err(corrupt("the dOps box is too short or has an unknown version"));
    }
    let mut h = b"OpusHead".to_vec();
    h.push(1);
    h.push(d[1]);
    h.extend_from_slice(&[d[3], d[2]]);
    h.extend_from_slice(&[d[7], d[6], d[5], d[4]]);
    h.extend_from_slice(&[d[9], d[8]]);
    h.extend_from_slice(&d[10..]);
    Ok(h)
}

/// The movie's time scale (`mvhd`), which the edit segments are counted in; 1000 without an `mvhd`.
fn movie_timescale(moov: &[u8]) -> Result<u32> {
    let Some(mvhd) = child(moov, b"mvhd")? else { return Ok(1000) };
    let ts = if mvhd.first() == Some(&1) { be32(mvhd, 20)? } else { be32(mvhd, 12)? };
    if ts == 0 {
        return Err(corrupt("the movie header has a time scale of 0"));
    }
    Ok(ts)
}

/// Media time at which the track's first non-empty edit starts, from `edts/elst`, and that edit's
/// length in the track's time scale when it has one (`None` otherwise); 0 and `None` without an edit.
fn edit_lead_in(trak: &[u8], timescale: u32, movie_ts: u32) -> Result<(i64, Option<i64>)> {
    let Some(edts) = child(trak, b"edts")? else { return Ok((0, None)) };
    let Some(elst) = child(edts, b"elst")? else { return Ok((0, None)) };
    let wide = elst.first() == Some(&1);
    let width = if wide { 20 } else { 12 };
    let n = be32(elst, 4)? as usize;
    for i in 0..n {
        let entry = elst.get(8 + i * width..8 + (i + 1) * width).ok_or_else(|| corrupt("elst is cut short"))?;
        let (segment, media_time) = if wide {
            (u64::from_be_bytes(entry[0..8].try_into().unwrap()), i64::from_be_bytes(entry[8..16].try_into().unwrap()))
        } else {
            (u32::from_be_bytes(entry[0..4].try_into().unwrap()) as u64, i32::from_be_bytes(entry[4..8].try_into().unwrap()) as i64)
        };
        if media_time >= 0 {
            // the segment counts the movie's time scale; a segment too long for an i64 is 'to the end'
            let span = (segment as u128 * timescale as u128 / movie_ts as u128).try_into().ok().filter(|_| segment > 0);
            return Ok((media_time, span));
        }
    }
    Ok((0, None))
}

/// A QuickTime PCM sample entry: its codec, sample size in bits, and whether its samples are big-endian.
struct Pcm {
    codec: CodecId,
    bits: u8,
    big: bool,
}

/// The PCM format of a sound entry by its four-character code (`None` for other codecs).
fn quicktime_pcm(fourcc: &[u8; 4], e: &[u8], kids: &[u8]) -> Result<Option<Pcm>> {
    // a `wave` box's `enda` says whether the samples are little-endian (1) or big-endian (0)
    let enda = match child(kids, b"wave")? {
        Some(wave) => child(wave, b"enda")?.map(|b| be16(b, 0)).transpose()?,
        None => None,
    };
    let (codec, bits, big) = match fourcc {
        b"twos" => (CodecId::PcmS16Le, 16, true),
        b"sowt" => (CodecId::PcmS16Le, 16, false),
        b"in24" => (CodecId::PcmS24Le, 24, true),
        b"in32" => (CodecId::PcmS32Le, 32, true),
        b"fl32" => (CodecId::PcmF32Le, 32, true),
        b"fl64" => (CodecId::PcmF64Le, 64, true),
        b"raw " => (CodecId::PcmU8, 8, false),
        b"lpcm" => {
            // version 2: the format is in the flags (1 float, 2 big-endian, 4 signed)
            let (flags, bits) = (be32(e, 52)?, be32(e, 48)? as u8);
            let codec = match (flags & 1 != 0, flags & 4 != 0, bits) {
                (true, _, 32) => CodecId::PcmF32Le,
                (true, _, 64) => CodecId::PcmF64Le,
                (false, true, 16) => CodecId::PcmS16Le,
                (false, true, 24) => CodecId::PcmS24Le,
                (false, true, 32) => CodecId::PcmS32Le,
                (false, false, 8) => CodecId::PcmU8,
                _ => return Err(Error::new(ErrorCode::UnsupportedCodec, format!("lpcm of {bits} bits (flags {flags:#x}) is not supported"))),
            };
            (codec, bits, flags & 2 != 0)
        }
        _ => return Ok(None),
    };
    Ok(Some(Pcm { codec, bits, big: enda.map_or(big, |v| v == 0) }))
}

/// A child box of a sound entry, which QuickTime may keep inside its `wave` box.
fn sound_child<'a>(kids: &'a [u8], kind: &[u8; 4], within: &str) -> Result<&'a [u8]> {
    match child(kids, b"wave")? {
        Some(wave) => need(wave, kind, within).or_else(|_| need(kids, kind, within)),
        None => need(kids, kind, within),
    }
}

/// The AudioSpecificConfig inside an `esds` box, which must be MPEG-4 AAC (object type 0x40).
pub(crate) fn aac_config(esds: &[u8]) -> Result<Vec<u8>> {
    match esds_config(esds)? {
        (0x40, dsi) => Ok(dsi),
        _ => Err(Error::new(ErrorCode::UnsupportedCodec, "the mp4a track is not MPEG-4 AAC (object type is not 0x40)")),
    }
}

/// The object type and the decoder specific info of an `esds` box: ES descriptor (0x03) > decoder
/// config (0x04) > decoder specific info (0x05). For MPEG-4 Visual the info is the VOS and VOL headers.
fn esds_config(esds: &[u8]) -> Result<(u8, Vec<u8>)> {
    let (object, info) = esds_parts(esds)?;
    Ok((object, info.ok_or_else(|| corrupt("esds has no decoder specific info"))?))
}

/// The object type of an `esds` box and its decoder specific info, if it has any.
fn esds_parts(esds: &[u8]) -> Result<(u8, Option<Vec<u8>>)> {
    fn descriptor(d: &[u8], at: &mut usize) -> Result<(u8, usize)> {
        let tag = *d.get(*at).ok_or_else(|| corrupt("esds is cut short"))?;
        *at += 1;
        let mut len = 0usize;
        for _ in 0..4 {
            let b = *d.get(*at).ok_or_else(|| corrupt("esds is cut short"))?;
            *at += 1;
            len = len << 7 | (b & 0x7F) as usize;
            if b & 0x80 == 0 {
                break;
            }
        }
        Ok((tag, len))
    }
    let d = esds.get(4..).ok_or_else(|| corrupt("esds is cut short"))?; // version and flags
    let mut at = 0;
    let (tag, _) = descriptor(d, &mut at)?;
    if tag != 3 {
        return Err(corrupt("esds does not start with an ES descriptor"));
    }
    let flags = *d.get(at + 2).ok_or_else(|| corrupt("esds is cut short"))?;
    at += 3; // ES_ID and flags
    if flags & 0x80 != 0 {
        at += 2;
    }
    if flags & 0x40 != 0 {
        at += 1 + *d.get(at).ok_or_else(|| corrupt("esds is cut short"))? as usize;
    }
    if flags & 0x20 != 0 {
        at += 2;
    }
    let (tag, _) = descriptor(d, &mut at)?;
    if tag != 4 {
        return Err(corrupt("esds has no decoder configuration"));
    }
    let object = *d.get(at).ok_or_else(|| corrupt("esds is cut short"))?;
    at += 13; // object type, stream type, buffer size, max and average bit rate
    if at >= d.len() {
        return Ok((object, None));
    }
    let (tag, len) = descriptor(d, &mut at)?;
    if tag != 5 {
        return Ok((object, None));
    }
    let info = d.get(at..at + len).map(<[u8]>::to_vec).ok_or_else(|| corrupt("decoder specific info runs past the esds box"))?;
    Ok((object, Some(info)))
}

const NAL_START_CODE: [u8; 4] = [0, 0, 0, 1];

fn push_start_coded(out: &mut Vec<u8>, nal: &[u8]) {
    out.extend_from_slice(&NAL_START_CODE);
    out.extend_from_slice(nal);
}

fn replace_nal_lengths(mut sample: &mut [u8]) -> Result<()> {
    while !sample.is_empty() {
        let (length, payload) = sample.split_first_chunk_mut::<4>()
            .ok_or_else(|| corrupt("video sample ends inside a NAL length"))?;
        let size = u32::from_be_bytes(*length) as usize;
        sample = payload.get_mut(size..)
            .ok_or_else(|| corrupt("video sample ends inside a NAL unit"))?;
        *length = NAL_START_CODE;
    }
    Ok(())
}

/// Bit depth and chroma layout from a VP9 `vpcC` box (version 1); 8-bit 4:2:0 without one.
fn vpcc_config(c: Option<&[u8]>) -> Config {
    let (bits, chroma) = match c {
        Some(c) if c.len() >= 7 && c[0] == 1 => (c[6] >> 4, match c[6] >> 1 & 7 { 2 => 2, 3 => 3, _ => 1 }),
        _ => (8, 1),
    };
    Config { prefix: Vec::new(), nal_length: 0, bits, chroma }
}

/// Bit depth and chroma layout from an AV1CodecConfigurationRecord (`av1C`, also Matroska's
/// CodecPrivate for AV1). Twelve-bit streams are reported as 12 bits, which no decoder here takes.
pub(crate) fn av1c_config(c: &[u8]) -> Result<Config> {
    if c.len() < 4 || c[0] != 0x81 {
        return Err(corrupt("av1C is malformed"));
    }
    let bits = if c[2] & 0x40 == 0 { 8 } else if c[2] & 0x20 == 0 { 10 } else { 12 };
    let chroma = match (c[2] & 0x10 != 0, c[2] & 0x08 != 0, c[2] & 0x04 != 0) {
        (true, _, _) => 0,
        (false, true, true) => 1,
        (false, true, false) => 2,
        _ => 3,
    };
    Ok(Config { prefix: Vec::new(), nal_length: 0, bits, chroma })
}

pub(crate) fn parse_avcc(c: &[u8]) -> Result<Config> {
    if c.len() < 7 || c[0] != 1 {
        return Err(corrupt("avcC is malformed"));
    }
    let mut at = 6;
    let mut prefix = Vec::new();
    let n_sps = (c[5] & 0x1F) as usize;
    for _ in 0..n_sps {
        let len = be16(c, at)? as usize;
        push_start_coded(&mut prefix, c.get(at + 2..at + 2 + len).ok_or_else(|| corrupt("avcC SPS runs past the box"))?);
        at += 2 + len;
    }
    let n_pps = *c.get(at).ok_or_else(|| corrupt("avcC has no PPS count"))? as usize;
    at += 1;
    for _ in 0..n_pps {
        let len = be16(c, at)? as usize;
        push_start_coded(&mut prefix, c.get(at + 2..at + 2 + len).ok_or_else(|| corrupt("avcC PPS runs past the box"))?);
        at += 2 + len;
    }
    // High profiles may state chroma format and bit depth after the parameter sets.
    let (mut bits, mut chroma) = (8, 1);
    if matches!(c[1], 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134) {
        if let Some(ext) = c.get(at..at + 3) {
            let (cf, luma, chroma_bits) = (ext[0] & 3, ext[1] & 7, ext[2] & 7);
            bits = supported_depth(cf, luma, chroma_bits, 10)?;
            chroma = cf;
        } else if matches!(c[1], 110 | 122 | 244) {
            return Err(Error::new(ErrorCode::UnsupportedCodec, "H.264 high-bit-depth profile without a stated bit depth; only 8-bit and 10-bit 4:2:0 are supported"));
        }
    }
    Ok(Config { prefix, nal_length: (c[4] & 3) as usize + 1, bits, chroma })
}

pub(crate) fn parse_hvcc(c: &[u8]) -> Result<Config> {
    if c.len() < 23 || c[0] != 1 {
        return Err(corrupt("hvcC is malformed"));
    }
    let (chroma, luma, chroma_bits) = (c[16] & 3, c[17] & 7, c[18] & 7);
    // the HEVC decoder takes monochrome as well as 4:2:0, and 12 bits
    let bits = supported_depth(chroma, luma, chroma_bits, 12)?;
    let mut prefix = Vec::new();
    let mut at = 23;
    for _ in 0..c[22] {
        let n = be16(c, at + 1)? as usize;
        at += 3;
        for _ in 0..n {
            let len = be16(c, at)? as usize;
            push_start_coded(&mut prefix, c.get(at + 2..at + 2 + len).ok_or_else(|| corrupt("hvcC parameter set runs past the box"))?);
            at += 2 + len;
        }
    }
    Ok(Config { prefix, nal_length: (c[21] & 3) as usize + 1, bits, chroma })
}

/// 8-bit, 10-bit or (up to `max`) 12-bit video (monochrome, 4:2:0, 4:2:2 or 4:4:4) with the same
/// depth for luma and chroma; anything else is refused.
fn supported_depth(chroma: u8, luma_minus8: u8, chroma_minus8: u8, max: u8) -> Result<u8> {
    match (luma_minus8, chroma_minus8) {
        (0, 0) => Ok(8),
        (2, 2) => Ok(10),
        (4, 4) if max >= 12 => Ok(12),
        _ => Err(unsupported_format(chroma, luma_minus8 + 8, max)),
    }
}

fn unsupported_format(chroma: u8, bits: u8, max: u8) -> Error {
    let chroma = ["4:0:0", "4:2:0", "4:2:2", "4:4:4"][chroma as usize & 3];
    let depths = if max >= 12 { "8-bit, 10-bit and 12-bit" } else { "8-bit and 10-bit" };
    Error::new(ErrorCode::UnsupportedCodec, format!("the video is {bits}-bit {chroma}; only {depths} video with the same depth for luma and chroma is supported"))
        .hint("convert the source to one of those depths first")
}

impl<R: Read + Seek + Send> Demuxer for Mp4Demuxer<R> {
    fn format_name(&self) -> &'static str {
        self.name
    }

    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }

    fn color_info(&self, stream: usize) -> Option<ironav_core::ColorInfo> {
        self.tracks.get(stream)?.meta.color
    }

    fn hdr_metadata(&self, stream: usize) -> Option<ironav_core::HdrMetadata> {
        self.tracks.get(stream)?.meta.hdr
    }

    fn rotation(&self, stream: usize) -> u16 {
        self.tracks.get(stream).map_or(0, |t| t.meta.rotation)
    }

    fn discard(&mut self, stream: usize) {
        if let Some(d) = self.discarded.get_mut(stream) {
            *d = true;
        }
    }

    fn recycle_packet(&mut self, buf: Vec<u8>) {
        // Keep `buf` initialized at its previous length so `buf.resize(want, 0)` avoids zeroing
        // hundreds of kilobytes per frame before `read_exact` immediately overwrites every byte.
        if buf.capacity() >= 64 * 1024 && self.pkt_pool.len() < 4 {
            self.pkt_pool.push(buf);
        }
    }

    fn chapters(&self) -> Vec<ironav_core::Chapter> {
        self.chapters.clone()
    }

    fn attachments(&self) -> Vec<ironav_core::Attachment> {
        self.attachments.clone()
    }

    fn unsupported_streams(&self) -> Vec<String> {
        self.unsupported.clone()
    }

    /// Lands on the last video keyframe at or before `seconds` (or the packet containing it when
    /// there is no video), so the decoder starts on a picture it can decode alone.
    fn seek(&mut self, seconds: f64) -> Result<f64> {
        let t = seconds.max(0.0);
        let at = |s: &Sample| s.dts as f64 * self.tracks[s.stream as usize].stream.time_base.as_f64();
        let video = |s: &Sample| {
            matches!(self.tracks[s.stream as usize].stream.params, StreamParams::Video { .. }) && !self.discarded[s.stream as usize]
        };
        // The samples are in time order: those at or before `t` are a prefix, found by bisection, and
        // the landing sample is searched backwards from its end (a keyframe is a GOP away at most).
        let upto = &self.samples[..self.samples.partition_point(|s| at(s) <= t + 1e-9)];
        // a key frame is wanted by when it is shown, not when it is decoded: with reordered pictures the
        // key frame decoded just before the target can be shown just after it
        let shown = |s: &Sample| (s.dts + s.cts_offset as i64) as f64 * self.tracks[s.stream as usize].stream.time_base.as_f64();
        let landing = if self.samples.iter().any(&video) {
            upto.iter().rfind(|s| video(s) && s.sync && shown(s) <= t + 1e-9).map_or(0.0, at)
        } else {
            // No video: start on the packet that contains the requested time (a subtitle cue is not one, unless there is nothing else)
            let sub = |s: &Sample| matches!(self.tracks[s.stream as usize].stream.params, StreamParams::Subtitle);
            let timed = self.samples.iter().any(|s| !sub(s) && !self.discarded[s.stream as usize]);
            // (a TrueHD or MLP decoder can only start at a major sync, which is a sync sample)
            let needs_sync = |s: &Sample| matches!(self.tracks[s.stream as usize].stream.codec, CodecId::TrueHd | CodecId::Mlp) && !s.sync;
            upto.iter().rfind(|s| !self.discarded[s.stream as usize] && (!timed || !sub(s)) && !needs_sync(s)).map_or(t, at)
        };
        self.next = self.samples.partition_point(|s| at(s) < landing - 1e-9);
        self.seen.fill(0); // the first video packet after a seek needs its parameter sets again
        self.pos = u64::MAX;
        Ok(landing)
    }

    fn read_packet(&mut self) -> Result<Option<Packet>> {
        while let Some(&s) = self.samples.get(self.next) {
            self.next += 1;
            let st = s.stream as usize;
            if self.discarded[st] {
                continue;
            }
            if self.pos != s.offset {
                // relative, so a buffered reader keeps its buffer when the sample is in it: the tracks'
                // samples interleave, and an absolute seek would read the buffer again at every switch
                let prev = self.pos;
                self.pos = u64::MAX;
                let here = if prev != u64::MAX { prev } else { self.r.stream_position()? };
                self.r.seek_relative(s.offset as i64 - here as i64)?;
            }
            let want = s.size as usize;
            let mut raw = if let Some(mut buf) = self.pkt_pool.pop() {
                buf.resize(want, 0);
                buf
            } else {
                vec![0u8; want]
            };
            self.r.read_exact(&mut raw).map_err(|_| corrupt("a sample lies beyond the end of the file (truncated file?)"))?;
            self.pos = s.offset + s.size as u64;

            let t = &self.tracks[st];
            let mut raw = if t.unwrap.is_empty() { raw } else { unwrap_frame(&t.unwrap, raw)? };
            let data = if t.convert {
                let n = t.config.nal_length;
                let prefix = if s.sync || self.seen[st] == 0 { t.config.prefix.as_slice() } else { &[] };
                if n == NAL_START_CODE.len() && prefix.is_empty() {
                    replace_nal_lengths(&mut raw)?;
                    raw
                } else {
                    let mut out = Vec::with_capacity(raw.len() + prefix.len() + 16);
                    out.extend_from_slice(prefix);
                    let mut at = 0;
                    while at < raw.len() {
                        let len = raw.get(at..at + n).ok_or_else(|| corrupt("video sample ends inside a NAL length"))?.iter().fold(0usize, |a, &b| (a << 8) | b as usize);
                        at += n;
                        push_start_coded(&mut out, raw.get(at..at + len).ok_or_else(|| corrupt("video sample ends inside a NAL unit"))?);
                        at += len;
                    }
                    out
                }
            } else {
                if t.swap > 0 {
                    raw.chunks_exact_mut(t.swap).for_each(<[u8]>::reverse);
                }
                raw
            };
            // an empty timed-text sample (a length of zero) only ends the cue before it: a gap, not a cue
            if t.stream.codec == CodecId::MovText && data.len() <= 2 && data.iter().all(|&b| b == 0) {
                continue;
            }
            self.seen[st] += 1;
            return Ok(Some(Packet { stream: st, pts: s.dts.saturating_add(s.cts_offset as i64), duration: s.duration as i64, data }));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_byte_nal_lengths_are_replaced_without_moving_payloads() {
        let mut sample = [0, 0, 0, 2, 0x67, 0xa5, 0, 0, 0, 0, 0, 0, 0, 1, 0x68];
        replace_nal_lengths(&mut sample).unwrap();
        assert_eq!(sample, [0, 0, 0, 1, 0x67, 0xa5, 0, 0, 0, 1, 0, 0, 0, 1, 0x68]);
        assert!(replace_nal_lengths(&mut [0, 0, 0]).is_err());
        assert!(replace_nal_lengths(&mut [0, 0, 0, 2, 0x67]).is_err());
    }

    #[test]
    fn av1c_gives_bit_depth_and_chroma_layout() {
        let fmt = |b2: u8| av1c_config(&[0x81, 0x08, b2, 0x00]).unwrap().pix_fmt();
        assert_eq!(fmt(0x0C), PixelFormat::Yuv420p);
        assert_eq!(fmt(0x4C), PixelFormat::Yuv420p10);
        assert_eq!(fmt(0x1C), PixelFormat::Gray8);
        assert_eq!(fmt(0x08), PixelFormat::Yuv422p);
        assert_eq!(fmt(0x40), PixelFormat::Yuv444p10);
        assert_eq!(av1c_config(&[0x81, 0x08, 0x6C, 0x00]).unwrap().bits, 12);
        assert!(av1c_config(&[0x01, 0, 0, 0]).is_err());
        assert!(av1c_config(&[0x81, 0]).is_err());
    }

    #[test]
    fn recognises_mp4_by_its_first_box() {
        assert!(looks_like_mp4(b"\0\0\0\x20ftypisom...."));
        assert!(!looks_like_mp4(b"RIFF....WAVE"));
        assert!(!looks_like_mp4(b"short"));
    }

    #[test]
    fn box_sizes_that_overrun_the_parent_are_errors() {
        let bad = [0, 0, 0, 40, b'm', b'o', b'o', b'v', 1, 2];
        assert!(boxes(&bad).next().unwrap().is_err());
    }

    #[test]
    fn avcc_yields_annex_b_parameter_sets_and_checks_bit_depth() {
        // version, profile 100, compat, level 40, 4-byte lengths, 1 SPS, 1 PPS, then the extension.
        let mut c = vec![1, 100, 0, 40, 0xFF, 0xE1, 0, 3, 0x67, 1, 2, 1, 0, 2, 0x68, 9];
        c.extend_from_slice(&[0xFD, 0xF8, 0xF8, 0]);
        let cfg = parse_avcc(&c).unwrap();
        assert_eq!(cfg.nal_length, 4);
        assert_eq!(cfg.prefix, vec![0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x68, 9]);
        let n = c.len();
        c[n - 3] = 0xFA; // luma 10-bit but chroma 8-bit: mixed depths are refused
        assert_eq!(parse_avcc(&c).unwrap_err().code, ErrorCode::UnsupportedCodec);
        c[n - 2] = 0xFA; // both 10-bit
        assert_eq!(parse_avcc(&c).unwrap().bits, 10);
        c[n - 4] = 0xFE; // 4:2:2 at 10 bits is accepted
        assert_eq!(parse_avcc(&c).unwrap().chroma, 2);
        c[n - 3] = 0xF8; // 4:2:2 at 8 bits is accepted
        c[n - 2] = 0xF8;
        assert_eq!(parse_avcc(&c).unwrap().chroma, 2);
        c[n - 4] = 0xFC; // monochrome
        assert_eq!(parse_avcc(&c).unwrap().chroma, 0);
        c[n - 4] = 0xFF; // 4:4:4 at 8 bits is accepted
        assert_eq!(parse_avcc(&c).unwrap().chroma, 3);
        c[n - 3] = 0xFA; // and at 10 bits
        c[n - 2] = 0xFA;
        assert_eq!(parse_avcc(&c).unwrap().bits, 10);
        c[n - 3] = 0xFC; // but mixed depths are still refused
        assert_eq!(parse_avcc(&c).unwrap_err().code, ErrorCode::UnsupportedCodec);
    }

    use crate::mp4::Mp4Muxer;
    use ironav_core::Muxer;
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};

    struct Shared(Arc<Mutex<Cursor<Vec<u8>>>>);
    impl std::io::Write for Shared {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(b)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl Seek for Shared {
        fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
            self.0.lock().unwrap().seek(p)
        }
    }

    #[test]
    fn copied_aac_keeps_its_config_and_encoder_delay() {
        let sink = Arc::new(Mutex::new(Cursor::new(Vec::new())));
        let mut m = Mp4Muxer::new(Box::new(Shared(sink.clone())));
        let asc = vec![0x12, 0x10]; // AAC-LC, 44.1 kHz, stereo
        m.write_header(&[StreamInfo {
            index: 0,
            codec: CodecId::Aac,
            time_base: Rational::new(1, 44100),
            duration: None,
            bits: None,
            extradata: asc.clone(),
            lead_in: 1024,
            params: StreamParams::Audio { sample_rate: 44100, channels: 2 },
        }])
        .unwrap();
        for i in 0..4 {
            m.write_packet(&Packet { stream: 0, pts: i * 1024, duration: 1024, data: vec![i as u8; 10] }).unwrap();
        }
        m.finish().unwrap();
        let file = sink.lock().unwrap().get_ref().clone();
        let mut d = Mp4Demuxer::open(Cursor::new(file)).unwrap();
        let s = &d.streams()[0];
        assert_eq!((s.codec, s.extradata.clone(), s.lead_in), (CodecId::Aac, asc, 1024));
        assert_eq!(d.read_packet().unwrap().unwrap().data, vec![0u8; 10]);
    }

    /// Write a small video+audio MP4 with our own muxer and read it back.
    fn round_trip() -> (Vec<Packet>, Mp4Demuxer<Cursor<Vec<u8>>>) {
        let sink = Arc::new(Mutex::new(Cursor::new(Vec::new())));
        let mut m = Mp4Muxer::new(Box::new(Shared(sink.clone())));
        let streams = [
            StreamInfo {
                index: 0,
                codec: CodecId::H264,
                time_base: Rational::new(1, 30),
                duration: None,
                bits: None,
                extradata: Vec::new(),
                lead_in: 0,
                params: StreamParams::Video { width: 64, height: 48, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(30000, 1001) },
            },
            StreamInfo {
                index: 1,
                codec: CodecId::Flac,
                time_base: Rational::new(1, 48000),
                duration: None,
                bits: Some(16),
                extradata: Vec::new(),
                lead_in: 0,
                params: StreamParams::Audio { sample_rate: 48000, channels: 2 },
            },
        ];
        m.write_header(&streams).unwrap();
        let idr = [&[0u8, 0, 0, 1, 0x67, 100, 0, 40, 0xAC, 0, 0, 0, 1, 0x68, 0xEE, 0x3C, 0, 0, 0, 1, 0x65][..], &[7; 9]].concat();
        let p = [&[0u8, 0, 0, 1, 0x41][..], &[5; 4]].concat();
        let sent = vec![
            Packet { stream: 0, pts: 0, duration: 1, data: idr },
            Packet { stream: 1, pts: 0, duration: 4096, data: vec![0xFF, 0xF8, 1, 2, 3] },
            Packet { stream: 0, pts: 1, duration: 1, data: p.clone() },
            Packet { stream: 0, pts: 2, duration: 1, data: p },
            Packet { stream: 1, pts: 4096, duration: 4096, data: vec![0xFF, 0xF8, 9, 9] },
        ];
        for pk in &sent {
            m.write_packet(pk).unwrap();
        }
        m.finish().unwrap();
        let bytes = sink.lock().unwrap().get_ref().clone();
        (sent, Mp4Demuxer::open(Cursor::new(bytes)).unwrap())
    }

    #[test]
    fn reads_back_what_the_writer_wrote() {
        let (sent, mut d) = round_trip();
        let s = d.streams().to_vec();
        assert_eq!((s[0].codec, s[1].codec), (CodecId::H264, CodecId::Flac));
        assert!(matches!(s[0].params, StreamParams::Video { width: 64, height: 48, frame_rate, .. } if frame_rate == Rational::new(30000, 1001)));
        assert!(matches!(s[1].params, StreamParams::Audio { sample_rate: 48000, channels: 2 }));
        assert_eq!((s[1].bits, s[1].duration), (Some(16), Some(8192)));

        let mut got = Vec::new();
        while let Some(p) = d.read_packet().unwrap() {
            got.push(p);
        }
        assert_eq!(got.len(), 5);
        // Video comes back as Annex B: parameter sets in front of the keyframe only.
        let video: Vec<&Packet> = got.iter().filter(|p| p.stream == 0).collect();
        assert_eq!(video[0].data, [&[0u8, 0, 0, 1, 0x67, 100, 0, 40, 0xAC, 0, 0, 0, 1, 0x68, 0xEE, 0x3C, 0, 0, 0, 1, 0x65][..], &[7; 9]].concat());
        assert_eq!(video[1].data, sent[2].data);
        // The track's time base is 1/30000, so a 30000/1001 fps frame lasts 1001 ticks.
        assert_eq!(video.iter().map(|p| (p.pts, p.duration)).collect::<Vec<_>>(), vec![(0, 1001), (1001, 1001), (2002, 1001)]);
        // Audio frames are untouched, with their times.
        let audio: Vec<&Packet> = got.iter().filter(|p| p.stream == 1).collect();
        assert_eq!((audio[0].data.clone(), audio[0].pts, audio[0].duration), (sent[1].data.clone(), 0, 4096));
        assert_eq!((audio[1].data.clone(), audio[1].pts), (sent[4].data.clone(), 4096));
        // Across tracks the order is by decode time.
        let times: Vec<f64> = got.iter().map(|p| p.pts as f64 * s[p.stream].time_base.as_f64()).collect();
        assert!(times.windows(2).all(|w| w[0] <= w[1] + 1e-9), "{times:?}");
    }

    #[test]
    fn discarded_streams_are_not_read() {
        let (_, mut d) = round_trip();
        d.discard(1);
        let mut n = 0;
        while let Some(p) = d.read_packet().unwrap() {
            assert_eq!(p.stream, 0);
            n += 1;
        }
        assert_eq!(n, 3);
    }

    #[test]
    fn a_file_with_no_index_is_refused() {
        let junk = [&[0u8, 0, 0, 16, b'f', b't', b'y', b'p'][..], b"isom    ", &[0, 0, 0, 8, b'f', b'r', b'e', b'e']].concat();
        let e = Mp4Demuxer::open(Cursor::new(junk)).err().unwrap();
        assert_eq!(e.code, ErrorCode::UnsupportedFormat);
    }

    #[test]
    fn seeking_lands_on_a_keyframe_and_replays_from_there() {
        let (_, mut d) = round_trip();
        // Only the first video frame is a keyframe, so any seek lands on it and restarts cleanly.
        let landed = d.seek(0.07).unwrap();
        assert_eq!(landed, 0.0);
        let first = d.read_packet().unwrap().unwrap();
        assert_eq!(first.stream, 0);
        assert!(first.data.starts_with(&[0, 0, 0, 1, 0x67]), "parameter sets are repeated after a seek");
        // With video discarded the audio is positioned exactly.
        let (_, mut a) = round_trip();
        a.discard(0);
        let landed = a.seek(0.09).unwrap();
        assert!((landed - 4096.0 / 48000.0).abs() < 1e-9, "audio frame 2 starts at {landed}");
        assert_eq!(a.read_packet().unwrap().unwrap().pts, 4096);
    }

    #[test]
    fn recognises_quicktime_by_brand_or_by_a_leading_index_or_padding_box() {
        assert!(looks_like_mov(b"\0\0\0\x14ftypqt  \0\0\x02\0"));
        assert!(looks_like_mov(b"\0\0\0\x08wide\0\0\0\x08mdat"));
        assert!(looks_like_mov(b"\0\0\x01\0moov\0\0\0\0\0\0\0\0"));
        assert!(!looks_like_mov(b"\0\0\0\x14ftypisom\0\0\x02\0"));
    }

    #[test]
    fn quicktime_pcm_round_trips_in_every_sample_format() {
        for (codec, bits) in [(CodecId::PcmU8, 8u8), (CodecId::PcmS16Le, 16), (CodecId::PcmS24Le, 24), (CodecId::PcmS32Le, 32), (CodecId::PcmF32Le, 32), (CodecId::PcmF64Le, 64)] {
            let sink = Arc::new(Mutex::new(Cursor::new(Vec::new())));
            let mut m = crate::mp4::Mp4Muxer::quicktime(Box::new(Shared(sink.clone())), None);
            let info = StreamInfo {
                index: 0,
                codec,
                time_base: Rational::new(1, 8000),
                duration: None,
                bits: Some(bits),
                extradata: Vec::new(),
                lead_in: 0,
                params: StreamParams::Audio { sample_rate: 8000, channels: 2 },
            };
            m.write_header(&[info]).unwrap();
            let data: Vec<u8> = (0..40 * 2 * bits as usize / 8).map(|i| (i * 37) as u8).collect();
            m.write_packet(&Packet { stream: 0, pts: 0, duration: 40, data: data.clone() }).unwrap();
            m.finish().unwrap();
            let file = sink.lock().unwrap().get_ref().clone();
            assert_eq!(&file[8..12], b"qt  ", "a QuickTime brand");
            let mut d = Mp4Demuxer::open(Cursor::new(file)).unwrap();
            assert_eq!(d.format_name(), "mov");
            let s = &d.streams()[0];
            assert_eq!((s.codec, s.bits), (codec, Some(bits)), "{codec:?}");
            assert!(matches!(s.params, StreamParams::Audio { sample_rate: 8000, channels: 2 }));
            assert_eq!(d.read_packet().unwrap().unwrap().data, data, "{codec:?}");
        }
    }
}
