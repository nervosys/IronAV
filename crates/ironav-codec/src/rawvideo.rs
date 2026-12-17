use ironav_core::{Decoder, Encoder, Error, Frame, Packet, PixelFormat, Result, VideoFrame};

pub struct RawVideoDecoder {
    width: u32,
    height: u32,
    pix_fmt: PixelFormat,
    pool: Vec<Vec<Vec<u8>>>,
}

impl RawVideoDecoder {
    pub fn new(width: u32, height: u32, pix_fmt: PixelFormat) -> Self {
        Self { width, height, pix_fmt, pool: Vec::new() }
    }
}

impl Decoder for RawVideoDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let layout = self.pix_fmt.planes(self.width as usize, self.height as usize);
        let expect: usize = layout.iter().map(|&(w, h, b)| w * h * b).sum();
        if packet.data.len() != expect {
            return Err(Error::invalid_input(format!(
                "rawvideo packet is {} bytes, expected {expect} for {}x{} {}",
                packet.data.len(),
                self.width,
                self.height,
                self.pix_fmt.name()
            )));
        }
        let mut off = 0;
        let planes = if let Some(mut recycled) = self.pool.pop() {
            if recycled.len() == layout.len() {
                for (dst, &(w, h, b)) in recycled.iter_mut().zip(&layout) {
                    let n = w * h * b;
                    dst.clear();
                    dst.extend_from_slice(&packet.data[off..off + n]);
                    off += n;
                }
                recycled
            } else {
                layout
                    .iter()
                    .map(|&(w, h, b)| {
                        let n = w * h * b;
                        let p = packet.data[off..off + n].to_vec();
                        off += n;
                        p
                    })
                    .collect()
            }
        } else {
            layout
                .iter()
                .map(|&(w, h, b)| {
                    let n = w * h * b;
                    let p = packet.data[off..off + n].to_vec();
                    off += n;
                    p
                })
                .collect()
        };
        Ok(vec![Frame::Video(VideoFrame { width: self.width, height: self.height, pix_fmt: self.pix_fmt, pts: packet.pts, planes })])
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            if v.width == self.width && v.height == self.height && v.pix_fmt == self.pix_fmt && self.pool.len() < 8 {
                self.pool.push(v.planes);
            }
        }
    }
}

pub struct RawVideoEncoder;

impl Encoder for RawVideoEncoder {
    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>> {
        let Frame::Video(v) = frame else {
            return Err(Error::invalid_input("rawvideo encoder received an audio frame"));
        };
        let mut data = Vec::with_capacity(v.planes.iter().map(Vec::len).sum());
        for p in &v.planes {
            data.extend_from_slice(p);
        }
        Ok(vec![Packet { stream: 0, pts: v.pts, duration: 1, data }])
    }
}
