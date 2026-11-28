use crate::WriteSeek;
use ironav_core::{CodecId, Demuxer, Error, ErrorCode, Muxer, Packet, Rational, Result, SampleFormat, StreamInfo, StreamParams};
use std::io::{Read, Seek, SeekFrom};

/// Audio frames per packet. Large enough to amortise per-packet overhead, small enough
/// to keep end-to-end latency in the single-digit-millisecond range at 48 kHz.
const FRAMES_PER_PACKET: usize = 4096;

/// Opens a WAV file: as PCM, or, when its data is DTS (format tag 0x2001, or 16-bit stereo PCM whose
/// data starts with a DTS sync word, as DTS CDs are ripped), as a DTS stream.
pub fn open_any<R: Read + Seek + Send + 'static>(mut r: R) -> Result<Box<dyn Demuxer>> {
    if let Some((start, len)) = dts_payload(&mut r)? {
        return Ok(Box::new(crate::dts::open_range(r, start, len, "wav")?));
    }
    r.seek(SeekFrom::Start(0))?;
    Ok(Box::new(WavDemuxer::open(r)?))
}

/// Where the data chunk is, if the file holds DTS.
fn dts_payload<R: Read + Seek>(r: &mut R) -> Result<Option<(u64, u64)>> {
    let total = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(12))?;
    let mut fmt = None;
    loop {
        let mut h = [0u8; 8];
        if r.read_exact(&mut h).is_err() {
            return Ok(None);
        }
        let size = u32::from_le_bytes([h[4], h[5], h[6], h[7]]) as u64;
        match &h[..4] {
            b"fmt " if size <= 1 << 16 => {
                let mut b = vec![0u8; size as usize];
                if r.read_exact(&mut b).is_err() {
                    return Ok(None);
                }
                fmt = fmt_fields(&b).ok();
                if size % 2 == 1 {
                    r.seek(SeekFrom::Current(1))?;
                }
            }
            b"data" => {
                let Some((tag, channels, _, _, bits)) = fmt else { return Ok(None) };
                let start = r.stream_position()?;
                let avail = total.saturating_sub(start);
                let len = if size == 0 || size > avail { avail } else { size };
                let dts = tag == 0x2001 || (tag == 1 && bits == 16 && channels == 2 && {
                    let mut magic = [0u8; 64];
                    let n = r.read(&mut magic)?;
                    crate::dts::looks_like_dts(&magic[..n])
                });
                return Ok(dts.then_some((start, len)));
            }
            _ => {
                r.seek(SeekFrom::Current((size + (size & 1)) as i64))?;
            }
        }
    }
}

pub struct WavDemuxer<R: Read + Seek + Send> {
    r: R,
    streams: Vec<StreamInfo>,
    block_align: usize,
    remaining: u64,
    pos_frames: i64,
    data_start: u64,
    total_frames: u64,
    /// How an ADPCM stream is cut into packets of whole blocks.
    adpcm: Option<AdpcmFraming>,
}

/// The block structure of an ADPCM stream.
struct AdpcmFraming {
    codec: CodecId,
    channels: u16,
    extradata: Vec<u8>,
    /// Frames in a whole block.
    frames_per_block: u64,
    /// Bytes of sound data.
    len: u64,
}

/// The ADPCM codec a WAV format tag is: IMA (0x11), Microsoft (2) or Yamaha (0x20).
pub(crate) fn adpcm_codec(tag: u16) -> Option<CodecId> {
    match tag {
        0x11 => Some(CodecId::AdpcmImaWav),
        2 => Some(CodecId::AdpcmMs),
        0x20 => Some(CodecId::AdpcmYamaha),
        _ => None,
    }
}

impl<R: Read + Seek + Send> WavDemuxer<R> {
    pub fn open(mut r: R) -> Result<Self> {
        let total = r.seek(SeekFrom::End(0))?;
        r.seek(SeekFrom::Start(12))?;
        let mut fmt: Option<(u16, u16, u32, u16, u16)> = None;
        let mut fmt_body: Vec<u8> = Vec::new();
        loop {
            let mut h = [0u8; 8];
            if r.read_exact(&mut h).is_err() {
                return Err(Error::invalid_input("WAV file has no 'data' chunk"));
            }
            let size = u32::from_le_bytes([h[4], h[5], h[6], h[7]]) as u64;
            match &h[..4] {
                b"fmt " => {
                    // the format fields are a few dozen bytes; a longer chunk is not a format header
                    if size > 1 << 16 {
                        return Err(Error::invalid_input("WAV fmt chunk is implausibly large"));
                    }
                    let mut b = vec![0u8; size as usize];
                    r.read_exact(&mut b)?;
                    fmt = Some(fmt_fields(&b)?);
                    fmt_body = b;
                    if size % 2 == 1 {
                        r.seek(SeekFrom::Current(1))?;
                    }
                }
                b"data" => {
                    let (tag, channels, rate, align, bits) =
                        fmt.ok_or_else(|| Error::invalid_input("WAV 'data' chunk precedes 'fmt ' chunk"))?;
                    let start = r.stream_position()?;
                    // Streaming writers leave 0 / 0xFFFFFFFF here; trust the file length instead.
                    let avail = total.saturating_sub(start);
                    let len = if size == 0 || size > avail { avail } else { size };
                    if let Some(codec) = adpcm_codec(tag) {
                        if channels == 0 || rate == 0 || align == 0 {
                            return Err(Error::invalid_input("WAV header has zero channels, sample rate or block alignment"));
                        }
                        let extradata = ironav_codec::adpcm::wave_extradata(&fmt_body);
                        let per_block = ironav_codec::adpcm::frames_in(codec, channels, &extradata, align as usize) as u64;
                        if per_block == 0 {
                            return Err(Error::new(ErrorCode::UnsupportedCodec, format!("WAV: {} with a block alignment of {align} bytes and {channels} channels holds no samples", codec.name())));
                        }
                        let frames = ironav_codec::adpcm::frames_in(codec, channels, &extradata, len as usize) as i64;
                        let stream = StreamInfo {
                            index: 0,
                            codec,
                            time_base: Rational::new(1, rate as i64),
                            duration: Some(frames),
                            bits: Some(bits.min(255) as u8),
                            extradata: extradata.clone(),
                            lead_in: 0,
                            params: StreamParams::Audio { sample_rate: rate, channels },
                        };
                        return Ok(Self {
                            r,
                            streams: vec![stream],
                            block_align: align as usize,
                            remaining: len,
                            pos_frames: 0,
                            data_start: start,
                            total_frames: frames as u64,
                            adpcm: Some(AdpcmFraming { codec, channels, extradata, frames_per_block: per_block, len }),
                        });
                    }
                    let codec = pcm_codec(tag, bits, channels, rate, align)?;
                    // G.711 is a byte a sample, whatever the header's alignment says
                    let align = if matches!(codec, CodecId::PcmAlaw | CodecId::PcmMulaw) { channels } else { align };
                    let frames = (len / align as u64) as i64;
                    let stream = StreamInfo {
                        index: 0,
                        codec,
                        time_base: Rational::new(1, rate as i64),
                        duration: Some(frames),
                        bits: Some(bits as u8),
                        extradata: Vec::new(),
                        lead_in: 0,
                        params: StreamParams::Audio { sample_rate: rate, channels },
                    };
                    return Ok(Self {
                        r,
                        streams: vec![stream],
                        block_align: align as usize,
                        remaining: frames as u64 * align as u64,
                        pos_frames: 0,
                        data_start: start,
                        total_frames: frames as u64,
                        adpcm: None,
                    });
                }
                _ => {
                    r.seek(SeekFrom::Current((size + (size & 1)) as i64))?;
                }
            }
        }
    }
}

/// Format tag (the subformat's, for WAVE_FORMAT_EXTENSIBLE), channels, sample rate, block
/// alignment and bits per sample from the body of a 'fmt ' chunk.
pub(crate) fn fmt_fields(b: &[u8]) -> Result<(u16, u16, u32, u16, u16)> {
    if b.len() < 16 {
        return Err(Error::invalid_input("WAV 'fmt ' chunk is too short"));
    }
    let mut tag = u16::from_le_bytes([b[0], b[1]]);
    if tag == 0xFFFE && b.len() >= 26 {
        tag = u16::from_le_bytes([b[24], b[25]]);
    }
    Ok((
        tag,
        u16::from_le_bytes([b[2], b[3]]),
        u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        u16::from_le_bytes([b[12], b[13]]),
        u16::from_le_bytes([b[14], b[15]]),
    ))
}

/// The PCM codec a WAV format describes, after checking it can be read.
pub(crate) fn pcm_codec(tag: u16, bits: u16, channels: u16, rate: u32, align: u16) -> Result<CodecId> {
    let codec = match (tag, bits) {
        (1, 8) => CodecId::PcmU8,
        (1, 16) => CodecId::PcmS16Le,
        (1, 24) => CodecId::PcmS24Le,
        (1, 32) => CodecId::PcmS32Le,
        (3, 32) => CodecId::PcmF32Le,
        (3, 64) => CodecId::PcmF64Le,
        (6, 8) => CodecId::PcmAlaw,
        (7, 8) => CodecId::PcmMulaw,
        _ => {
            return Err(Error::new(ErrorCode::UnsupportedCodec, format!("WAV format tag {tag} with {bits} bits per sample is not supported"))
                .hint("supported: 8/16/24/32-bit integer PCM, 32/64-bit float PCM, 8-bit A-law and mu-law, and IMA, Microsoft and Yamaha ADPCM"))
        }
    };
    if channels == 0 || rate == 0 || align == 0 {
        return Err(Error::invalid_input("WAV header has zero channels, sample rate or block alignment"));
    }
    Ok(codec)
}

impl<R: Read + Seek + Send> Demuxer for WavDemuxer<R> {
    fn format_name(&self) -> &'static str {
        "wav"
    }
    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }
    fn read_packet(&mut self) -> Result<Option<Packet>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        if let Some(a) = &self.adpcm {
            // whole blocks, about a packet's frames of them; the last packet keeps a partial block
            let blocks = (FRAMES_PER_PACKET as u64 / a.frames_per_block).max(1) as usize;
            let want = (blocks * self.block_align).min(self.remaining as usize);
            let mut data = vec![0u8; want];
            self.r.read_exact(&mut data)?;
            self.remaining -= want as u64;
            let frames = ironav_codec::adpcm::frames_in(a.codec, a.channels, &a.extradata, want) as i64;
            let pts = self.pos_frames;
            self.pos_frames += frames;
            return Ok(Some(Packet { stream: 0, pts, duration: frames, data }));
        }
        let want = (FRAMES_PER_PACKET * self.block_align).min(self.remaining as usize);
        let mut data = vec![0u8; want];
        self.r.read_exact(&mut data)?;
        self.remaining -= want as u64;
        let frames = (want / self.block_align) as i64;
        let pts = self.pos_frames;
        self.pos_frames += frames;
        Ok(Some(Packet { stream: 0, pts, duration: frames, data }))
    }

    fn seek(&mut self, seconds: f64) -> Result<f64> {
        let rate = self.streams[0].time_base.invert().as_f64();
        if let Some(a) = &self.adpcm {
            // to the block that holds the frame
            let want = ((seconds.max(0.0) * rate).round() as u64).min(self.total_frames);
            let block = (want / a.frames_per_block).min(a.len / self.block_align as u64);
            let at = block * self.block_align as u64;
            self.r.seek(SeekFrom::Start(self.data_start + at))?;
            self.remaining = a.len - at;
            self.pos_frames = (block * a.frames_per_block) as i64;
            return Ok(self.pos_frames as f64 / rate);
        }
        let frame = ((seconds.max(0.0) * rate).round() as u64).min(self.total_frames);
        self.r.seek(SeekFrom::Start(self.data_start + frame * self.block_align as u64))?;
        self.remaining = (self.total_frames - frame) * self.block_align as u64;
        self.pos_frames = frame as i64;
        Ok(frame as f64 / rate)
    }
}

pub struct WavMuxer {
    out: Box<dyn WriteSeek>,
    data_bytes: u64,
}

impl WavMuxer {
    pub fn new(out: Box<dyn WriteSeek>) -> Self {
        Self { out, data_bytes: 0 }
    }
}

impl Muxer for WavMuxer {
    fn write_header(&mut self, streams: &[StreamInfo]) -> Result<()> {
        let [s] = streams else {
            return Err(Error::invalid_arg("wav holds exactly one audio stream"));
        };
        let StreamParams::Audio { sample_rate, channels } = s.params else {
            return Err(Error::invalid_arg("wav can only hold audio"));
        };
        let fmt = s.codec.sample_format().ok_or_else(|| {
            Error::new(ErrorCode::UnsupportedCodec, format!("wav cannot hold {}", s.codec.name()))
                .alternatives(SampleFormat::ALL.iter().map(|f| CodecId::pcm_for(*f).name()))
        })?;
        let tag: u16 = if matches!(fmt, SampleFormat::F32 | SampleFormat::F64) { 3 } else { 1 };
        let align = fmt.bytes() as u16 * channels;
        let mut h = Vec::with_capacity(44);
        h.extend_from_slice(b"RIFF\0\0\0\0WAVEfmt ");
        h.extend_from_slice(&16u32.to_le_bytes());
        h.extend_from_slice(&tag.to_le_bytes());
        h.extend_from_slice(&channels.to_le_bytes());
        h.extend_from_slice(&sample_rate.to_le_bytes());
        h.extend_from_slice(&(sample_rate * align as u32).to_le_bytes());
        h.extend_from_slice(&align.to_le_bytes());
        h.extend_from_slice(&((fmt.bytes() * 8) as u16).to_le_bytes());
        h.extend_from_slice(b"data\0\0\0\0");
        self.out.write_all(&h)?;
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        self.out.write_all(&p.data)?;
        self.data_bytes += p.data.len() as u64;
        Ok(())
    }
    fn finish(&mut self) -> Result<()> {
        if self.data_bytes % 2 == 1 {
            self.out.write_all(&[0])?;
        }
        if self.data_bytes > u32::MAX as u64 - 64 {
            return Err(Error::invalid_input("output exceeds the 4 GiB WAV limit"));
        }
        let padded = self.data_bytes + (self.data_bytes & 1);
        self.out.seek(SeekFrom::Start(4))?;
        self.out.write_all(&((36 + padded) as u32).to_le_bytes())?;
        self.out.seek(SeekFrom::Start(40))?;
        self.out.write_all(&(self.data_bytes as u32).to_le_bytes())?;
        self.out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn wav(fmt: &[u8], data: &[u8]) -> Vec<u8> {
        let mut f = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        f.extend((fmt.len() as u32).to_le_bytes());
        f.extend(fmt);
        f.extend(b"data");
        f.extend((data.len() as u32).to_le_bytes());
        f.extend(data);
        f
    }

    fn fmt(tag: u16, channels: u16, rate: u32, align: u16, bits: u16, ext: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        for v in [tag, channels] {
            b.extend(v.to_le_bytes());
        }
        b.extend(rate.to_le_bytes());
        b.extend((rate * align as u32).to_le_bytes());
        b.extend(align.to_le_bytes());
        b.extend(bits.to_le_bytes());
        if !ext.is_empty() || tag > 1 && tag != 6 && tag != 7 {
            b.extend((ext.len() as u16).to_le_bytes());
            b.extend(ext);
        }
        b
    }

    #[test]
    fn g711_is_a_byte_a_sample() {
        for (tag, codec) in [(6, CodecId::PcmAlaw), (7, CodecId::PcmMulaw)] {
            let mut d = WavDemuxer::open(Cursor::new(wav(&fmt(tag, 2, 8000, 2, 8, &[]), &[1, 2, 3, 4, 5, 6]))).unwrap();
            assert_eq!((d.streams()[0].codec, d.streams()[0].duration), (codec, Some(3)));
            let p = d.read_packet().unwrap().unwrap();
            assert_eq!((p.pts, p.duration, p.data), (0, 3, vec![1, 2, 3, 4, 5, 6]));
        }
    }

    #[test]
    fn ima_adpcm_is_cut_in_blocks_and_a_cut_block_counts_as_far_as_it_goes() {
        // mono, blocks of 8 bytes: 1 + 8 frames each; two blocks and 5 bytes of a third (a header and a byte)
        let f = fmt(0x11, 1, 8000, 8, 4, &[2, 0, 9, 0]);
        let mut d = WavDemuxer::open(Cursor::new(wav(&f, &[0; 8 * 2 + 5]))).unwrap();
        let s = d.streams()[0].clone();
        assert_eq!((s.codec, s.duration), (CodecId::AdpcmImaWav, Some(9 + 9 + 1)));
        let p = d.read_packet().unwrap().unwrap();
        assert_eq!((p.pts, p.duration, p.data.len()), (0, 19, 21));
        assert!(d.read_packet().unwrap().is_none());
        // seeking lands on the block that holds the time
        let landed = d.seek(10.0 / 8000.0).unwrap();
        assert_eq!(landed, 9.0 / 8000.0);
        assert_eq!(d.read_packet().unwrap().unwrap().pts, 9);
    }

    #[test]
    fn a_block_alignment_that_holds_no_samples_is_refused() {
        let f = fmt(0x11, 2, 8000, 4, 4, &[2, 0, 1, 0]);
        assert_eq!(WavDemuxer::open(Cursor::new(wav(&f, &[0; 16]))).err().unwrap().code, ErrorCode::UnsupportedCodec);
    }
}
