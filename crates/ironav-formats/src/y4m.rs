use crate::WriteSeek;
use ironav_core::{CodecId, Demuxer, Error, ErrorCode, Muxer, Packet, PixelFormat, Rational, Result, StreamInfo, StreamParams};
use std::io::{BufRead, Seek, SeekFrom};

pub struct Y4mDemuxer<R: BufRead + Seek + Send> {
    r: R,
    streams: Vec<StreamInfo>,
    frame_bytes: usize,
    index: i64,
    data_start: u64,
    /// Bytes from one frame to the next: the "FRAME" line plus the pixels.
    stride: u64,
    line: Vec<u8>,
}

impl<R: BufRead + Seek + Send> Y4mDemuxer<R> {
    pub fn open(mut r: R) -> Result<Self> {
        let mut line = Vec::new();
        r.read_until(b'\n', &mut line)?;
        let (w, h, fps, pix) = parse_header(&line)?;
        let data_start = r.stream_position()?;
        let frame_bytes = pix.frame_bytes(w as usize, h as usize);
        // Frames are "FRAME\n" plus pixels unless a file adds per-frame parameters (rare);
        // the first frame line corrects the guess below.
        let mut stride = 6 + frame_bytes as u64;
        let mut peek = Vec::new();
        r.read_until(b'\n', &mut peek)?;
        if peek.starts_with(b"FRAME") {
            stride = peek.len() as u64 + frame_bytes as u64;
        }
        let total = r.seek(SeekFrom::End(0))?;
        r.seek(SeekFrom::Start(data_start))?;
        let frames = total.saturating_sub(data_start) / stride;
        let stream = StreamInfo {
            index: 0,
            codec: CodecId::RawVideo,
            time_base: fps.invert(),
            duration: Some(frames as i64),
            bits: None,
            extradata: Vec::new(),
            lead_in: 0,
            params: StreamParams::Video { width: w, height: h, pix_fmt: pix, frame_rate: fps },
        };
        Ok(Self { r, streams: vec![stream], frame_bytes, index: 0, data_start, stride, line: Vec::with_capacity(32) })
    }
}

/// Width, height, frame rate and pixel format from a Y4M stream header line.
pub(crate) fn parse_header(line: &[u8]) -> Result<(u32, u32, Rational, PixelFormat)> {
    let header = String::from_utf8_lossy(line);
    if !header.starts_with("YUV4MPEG2") {
        return Err(Error::invalid_input("not a Y4M stream (no YUV4MPEG2 header)"));
    }
    let (mut w, mut h, mut fps, mut pix) = (0u32, 0u32, Rational::new(25, 1), PixelFormat::Yuv420p);
    for tok in header.trim_end().split(' ').skip(1) {
        // split after the first character: a lossy conversion can leave a multi-byte one first
        let (k, v) = tok.split_at(tok.char_indices().nth(1).map_or(tok.len(), |(i, _)| i));
        match k {
            "W" => w = v.parse().map_err(|_| Error::invalid_input("bad Y4M width"))?,
            "H" => h = v.parse().map_err(|_| Error::invalid_input("bad Y4M height"))?,
            "F" => {
                if let Some((n, d)) = v.split_once(':') {
                    fps = Rational::new(n.parse().unwrap_or(25), d.parse().unwrap_or(1));
                }
            }
            "C" => {
                pix = match v {
                    "420p10" => PixelFormat::Yuv420p10,
                    "422p10" => PixelFormat::Yuv422p10,
                    "444p10" => PixelFormat::Yuv444p10,
                    "420p12" => PixelFormat::Yuv420p12,
                    "422p12" => PixelFormat::Yuv422p12,
                    "444p12" => PixelFormat::Yuv444p12,
                    "440" => PixelFormat::Yuv440p,
                    "440p10" => PixelFormat::Yuv440p10,
                    "440p12" => PixelFormat::Yuv440p12,
                    v if v.starts_with("420p") && v != "420p" => {
                        return Err(Error::new(ErrorCode::UnsupportedFormat, format!("Y4M colour space '{v}' is not supported (only 8-bit, 10-bit and 12-bit)")))
                    }
                    v if v.starts_with("420") => PixelFormat::Yuv420p,
                    "422" => PixelFormat::Yuv422p,
                    "444" => PixelFormat::Yuv444p,
                    "mono" => PixelFormat::Gray8,
                    other => {
                        return Err(Error::new(ErrorCode::UnsupportedFormat, format!("Y4M colour space '{other}' is not supported"))
                            .alternatives(["420jpeg", "420p10", "422", "444", "mono"]))
                    }
                }
            }
            _ => {}
        }
    }
    if w == 0 || h == 0 || fps.num <= 0 || fps.den <= 0 {
        return Err(Error::invalid_input("Y4M header must give positive W, H and frame rate"));
    }
    // a frame is allocated from these, so the header bounds it
    const MAX_SIDE: u32 = 16384;
    const MAX_FRAME_BYTES: usize = 1 << 30;
    if w > MAX_SIDE || h > MAX_SIDE || pix.frame_bytes(w as usize, h as usize) > MAX_FRAME_BYTES {
        return Err(Error::invalid_input(format!("Y4M picture {w}x{h} is larger than the supported size (sides up to {MAX_SIDE}, frames up to 1 GiB)")));
    }
    Ok((w, h, fps, pix))
}

impl<R: BufRead + Seek + Send> Demuxer for Y4mDemuxer<R> {
    fn format_name(&self) -> &'static str {
        "y4m"
    }
    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }
    fn read_packet(&mut self) -> Result<Option<Packet>> {
        self.line.clear();
        if self.r.read_until(b'\n', &mut self.line)? == 0 {
            return Ok(None);
        }
        if !self.line.starts_with(b"FRAME") {
            return Err(Error::invalid_input("expected 'FRAME' marker in Y4M stream"));
        }
        let mut data = vec![0u8; self.frame_bytes];
        self.r.read_exact(&mut data).map_err(|_| Error::invalid_input("truncated Y4M frame"))?;
        let pts = self.index;
        self.index += 1;
        Ok(Some(Packet { stream: 0, pts, duration: 1, data }))
    }

    fn seek(&mut self, seconds: f64) -> Result<f64> {
        let fps = self.streams[0].time_base.invert().as_f64();
        let last = self.streams[0].duration.unwrap_or(0).max(1) - 1;
        let frame = ((seconds.max(0.0) * fps).floor() as i64).min(last);
        self.r.seek(SeekFrom::Start(self.data_start + frame as u64 * self.stride))?;
        self.index = frame;
        Ok(frame as f64 / fps)
    }
}

pub struct Y4mMuxer {
    out: Box<dyn WriteSeek>,
}

impl Y4mMuxer {
    pub fn new(out: Box<dyn WriteSeek>) -> Self {
        Self { out }
    }
}

impl Muxer for Y4mMuxer {
    fn write_header(&mut self, streams: &[StreamInfo]) -> Result<()> {
        let [s] = streams else {
            return Err(Error::invalid_arg("y4m holds exactly one video stream"));
        };
        let StreamParams::Video { width, height, pix_fmt, frame_rate } = s.params else {
            return Err(Error::invalid_arg("y4m can only hold video"));
        };
        let c = match pix_fmt {
            PixelFormat::Yuv420p => "420jpeg",
            PixelFormat::Yuv420p10 => "420p10",
            PixelFormat::Yuv422p10 => "422p10",
            PixelFormat::Yuv444p10 => "444p10",
            PixelFormat::Yuv420p12 => "420p12",
            PixelFormat::Yuv422p12 => "422p12",
            PixelFormat::Yuv444p12 => "444p12",
            PixelFormat::Yuv440p => "440",
            PixelFormat::Yuv440p10 => "440p10",
            PixelFormat::Yuv440p12 => "440p12",
            PixelFormat::Yuv422p => "422",
            PixelFormat::Yuv444p => "444",
            PixelFormat::Gray8 => "mono",
            fmt => {
                return Err(Error::new(ErrorCode::UnsupportedFormat, format!("y4m cannot hold {}", fmt.name()))
                    .hint("convert to a YUV or gray format first")
                    .alternatives(["yuv420p", "yuv422p", "yuv444p", "gray8"]))
            }
        };
        let line = format!("YUV4MPEG2 W{width} H{height} F{}:{} Ip A1:1 C{c}\n", frame_rate.num, frame_rate.den);
        self.out.write_all(line.as_bytes())?;
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        self.out.write_all(b"FRAME\n")?;
        self.out.write_all(&p.data)?;
        Ok(())
    }
    fn supports_raw_video(&self) -> bool {
        true
    }
    fn write_raw_video(&mut self, frame: &ironav_core::VideoFrame) -> Result<()> {
        let planes: Vec<&[u8]> = frame.planes.iter().map(Vec::as_slice).collect();
        self.write_raw_planes(&planes)
    }
    fn write_raw_planes(&mut self, planes: &[&[u8]]) -> Result<()> {
        self.out.write_all(b"FRAME\n")?;
        for plane in planes {
            self.out.write_all(plane)?;
        }
        Ok(())
    }
    fn finish(&mut self) -> Result<()> {
        self.out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Planes smaller and larger than the output buffer, as a packet, a frame and borrowed planes.
    #[test]
    fn raw_planes_are_written_as_packets_are() {
        for (width, height) in [(16u32, 8u32), (640, 360)] {
            let n = (width * height) as usize;
            let byte = |i: usize| (i * 7 + i / 251) as u8;
            let planes: Vec<Vec<u8>> = vec![(0..n).map(byte).collect(), (n..n + n / 4).map(byte).collect(), (n + n / 4..n + n / 2).map(byte).collect()];
            let params = StreamParams::Video { width, height, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
            let info = StreamInfo { index: 0, codec: CodecId::RawVideo, time_base: Rational::new(1, 25), duration: None, bits: None, extradata: Vec::new(), lead_in: 0, params };
            let write = |kind: usize| {
                let path = std::env::temp_dir().join(format!("ironav-y4m-{}-{width}-{kind}.y4m", std::process::id()));
                let mut m = crate::create_muxer(&path, "y4m").unwrap();
                m.write_header(std::slice::from_ref(&info)).unwrap();
                for pts in 0..3 {
                    match kind {
                        0 => m.write_packet(&Packet { stream: 0, pts, duration: 1, data: planes.concat() }).unwrap(),
                        1 => m.write_raw_video(&ironav_core::VideoFrame { width, height, pix_fmt: PixelFormat::Yuv420p, pts, planes: planes.clone() }).unwrap(),
                        _ => m.write_raw_planes(&planes.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap(),
                    }
                }
                m.finish().unwrap();
                drop(m);
                let bytes = std::fs::read(&path).unwrap();
                std::fs::remove_file(&path).unwrap();
                bytes
            };
            let packets = write(0);
            assert!(packets.ends_with(&planes[2]));
            assert!(write(1) == packets, "{width}x{height}: a frame differs from a packet");
            assert!(write(2) == packets, "{width}x{height}: borrowed planes differ from a packet");
        }
    }
}
