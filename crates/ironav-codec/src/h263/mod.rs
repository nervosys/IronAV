//! H.263 (ITU-T H.263, versions 1 and 2) and Sorenson Spark (FLV1) video decoding: I and P pictures of
//! 4:2:0 video, in the five standard source formats and the custom picture sizes of H.263+. Of the
//! optional modes it decodes Unrestricted Motion Vector (both the version 1 long vectors and the
//! version 2 Annex D coding), Advanced Prediction (four vectors per macroblock and overlapped block
//! motion compensation), Advanced Intra Coding, the Deblocking Filter, Slice Structured, Alternative
//! Inter VLC and Modified Quantization. PB and B pictures, Syntax-based Arithmetic Coding, Reference
//! Picture Selection and Resampling are refused with an error. FLV1 is the H.263 picture layer with
//! its own header, an escape code that has two level sizes, and "disposable" P pictures that no later
//! picture refers to.
//!
//! The syntax, the vector and DC/AC prediction rules, the overlapped block filter and the deblocking
//! filter follow FFmpeg's `ituh263dec.c`, `h263dec.c`, `h263.c`, `flvdec.c`, `mpegvideo_motion.c` and
//! `h263dsp.c` (Fabrice Bellard, Michael Niedermayer and the FFmpeg developers, LGPL-2.1-or-later), so
//! that the output matches FFmpeg's decoder with `-flags +bitexact -idct simple`; the bit reader, the
//! IDCT, the half-sample filters and the VLC tables are those of the MPEG-4 decoder.
//!
//! Each picture is decoded in three passes: the syntax of every macroblock (vectors, levels, the DC and
//! AC prediction of Advanced Intra Coding), then the reconstruction (motion compensation and the IDCT),
//! then the deblocking filter, which is what FFmpeg's per-macroblock order amounts to.

mod tables;

use crate::mpeg4::bits::{Bits, Rl};
use crate::mpeg4::mc::{self, Plane};
use crate::mpeg4::tables as T;
use crate::mpeg4::{idct, Tables};
use ironav_core::{Decoder, Error, ErrorCode, Frame, Packet, PixelFormat, Result, VideoFrame};
use std::sync::Arc;
use tables as H;

fn bad(msg: &str) -> Error {
    Error::new(ErrorCode::InvalidInput, format!("H.263: {msg}"))
}

fn unsupported(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedFormat, format!("H.263: {msg}"))
}

/// Sign-extends the low `n` bits of `v`.
fn sext(v: u32, n: u32) -> i32 {
    ((v << (32 - n)) as i32) >> (32 - n)
}

fn median(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

/// The half-sample chroma vector of the sum of the luma vectors of a macroblock with four of them.
fn round_chroma(x: i32) -> i32 {
    const TAB: [i32; 16] = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1];
    TAB[(x & 15) as usize] + (x >> 3)
}

/// A picture: the planes at macroblock-aligned size, and the size to show.
struct Pic {
    planes: [Vec<u8>; 3],
    width: usize,
    height: usize,
    mbw: usize,
    mbh: usize,
}

impl Pic {
    fn new(width: usize, height: usize, luma: u8, chroma: u8) -> Self {
        let (mbw, mbh) = (width.div_ceil(16), height.div_ceil(16));
        Pic { planes: [vec![luma; mbw * mbh * 256], vec![chroma; mbw * mbh * 64], vec![chroma; mbw * mbh * 64]], width, height, mbw, mbh }
    }

    /// The picture cropped to its size, as 8-bit 4:2:0.
    fn frame(&self, pts: i64) -> VideoFrame {
        let (w, h) = (self.width, self.height);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let crop = |src: &[u8], stride: usize, w: usize, h: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(w * h);
            for row in src.chunks(stride).take(h) {
                out.extend_from_slice(&row[..w]);
            }
            out
        };
        VideoFrame {
            width: w as u32,
            height: h as u32,
            pix_fmt: PixelFormat::Yuv420p,
            pts,
            planes: vec![crop(&self.planes[0], self.mbw * 16, w, h), crop(&self.planes[1], self.mbw * 8, cw, ch), crop(&self.planes[2], self.mbw * 8, cw, ch)],
        }
    }

    fn plane(&self, k: usize) -> Plane<'_> {
        let (s, h) = if k == 0 { (self.mbw * 16, self.mbh * 16) } else { (self.mbw * 8, self.mbh * 8) };
        Plane { d: &self.planes[k], stride: s, w: s as i32, h: h as i32 }
    }
}

/// The optional modes the pictures so far have switched on (they stay on until a picture header that
/// carries the mode flags again changes them).
#[derive(Clone, Default)]
struct Opts {
    umv: bool,
    long_vectors: bool,
    obmc: bool,
    aic: bool,
    loop_filter: bool,
    slice: bool,
    alt_inter: bool,
    modq: bool,
    custom_pcf: bool,
    no_rounding: bool,
    /// Whether the chroma quantiser follows the table of Modified Quantization (once on, it stays).
    chroma_table: bool,
}

struct Hdr {
    intra: bool,
    droppable: bool,
    qscale: i32,
}

/// What a macroblock was coded as, and which of its blocks have a residual (bit `n` for block `n`).
#[derive(Clone, Copy, Default)]
struct Mb {
    intra: bool,
    skip: bool,
    four: bool,
    coded: u8,
    q: u8,
}

/// The macroblock to the right as the overlapped motion of a macroblock sees it: FFmpeg reads its
/// syntax ahead, with the vectors of the macroblock being decoded not yet stored if it has one.
#[derive(Clone, Copy, Default)]
struct Preview {
    intra: bool,
    mv: [[i32; 2]; 2],
}

/// The H.263 / Sorenson Spark decoder: one packet is one picture.
pub struct H263Decoder {
    flv: bool,
    t: Tables,
    aic_rl: Rl,
    o: Opts,
    flv_escape: bool,
    width: usize,
    height: usize,
    /// FFmpeg's `last_pic` and `next_pic`: a picture refers to the one that was `next` before it.
    last: Option<Arc<Pic>>,
    next: Option<Arc<Pic>>,
}

impl H263Decoder {
    /// A decoder of H.263 pictures, or of Sorenson Spark ones when `flv` is set.
    pub fn new(flv: bool) -> Self {
        H263Decoder {
            flv,
            t: Tables::new(),
            aic_rl: Rl::new(&H::INTRA_AIC_VLC, &H::INTRA_AIC_RUN, &H::INTRA_AIC_LEVEL, 58),
            o: Opts::default(),
            flv_escape: false,
            width: 0,
            height: 0,
            last: None,
            next: None,
        }
    }

    fn flv_header(&mut self, br: &mut Bits) -> Result<Hdr> {
        if br.read(17) != 1 {
            return Err(bad("bad picture start code"));
        }
        let version = br.read(5);
        if version > 1 {
            return Err(bad("bad picture format"));
        }
        self.flv_escape = version == 1;
        br.skip(8);
        let (w, h) = match br.read(3) {
            0 => (br.read(8) as usize, br.read(8) as usize),
            1 => (br.read(16) as usize, br.read(16) as usize),
            2 => (352, 288),
            3 => (176, 144),
            4 => (128, 96),
            5 => (320, 240),
            6 => (160, 120),
            _ => (0, 0),
        };
        self.width = w;
        self.height = h;
        let kind = br.read(2);
        br.skip(1);
        let qscale = br.read(5) as i32;
        self.o.long_vectors = false;
        Ok(Hdr { intra: kind == 0, droppable: kind > 1, qscale })
    }

    fn h263_header(&mut self, br: &mut Bits) -> Result<Hdr> {
        br.align();
        let mut start = br.read(14);
        let mut i = br.left();
        while i > 24 {
            start = ((start << 8) | br.read(8)) & 0x3F_FFFF;
            if start == 0x20 {
                break;
            }
            i -= 8;
        }
        if start != 0x20 {
            return Err(bad("bad picture start code"));
        }
        br.skip(8); // temporal reference
        if !br.bit() {
            return Err(bad("missing marker in PTYPE"));
        }
        if br.bit() {
            return Err(bad("bad H.263 id"));
        }
        br.skip(3); // split screen, document camera, freeze picture release
        let mut format = br.read(3) as usize;
        let (intra, qscale);
        if format != 7 && format != 6 {
            let (w, h) = H::FORMAT[format];
            if w == 0 {
                return Err(bad("forbidden source format"));
            }
            intra = !br.bit();
            self.o.long_vectors = br.bit();
            if br.bit() {
                return Err(unsupported("syntax-based arithmetic coding is not supported"));
            }
            self.o.obmc = br.bit();
            if br.bit() {
                return Err(unsupported("PB pictures are not supported"));
            }
            qscale = br.read(5) as i32;
            br.skip(1); // continuous presence multipoint
            self.width = w;
            self.height = h;
        } else {
            let ufep = br.read(3);
            if ufep == 1 {
                format = br.read(3) as usize;
                self.o.custom_pcf = br.bit();
                self.o.umv = br.bit();
                if br.bit() {
                    return Err(unsupported("syntax-based arithmetic coding is not supported"));
                }
                self.o.obmc = br.bit();
                self.o.aic = br.bit();
                self.o.loop_filter = br.bit();
                self.o.slice = br.bit();
                if br.bit() {
                    return Err(unsupported("reference picture selection is not supported"));
                }
                br.skip(1); // independent segment decoding
                self.o.alt_inter = br.bit();
                self.o.modq = br.bit();
                if self.o.modq {
                    self.o.chroma_table = true;
                }
                br.skip(4); // start code emulation marker, reserved
            } else if ufep != 0 {
                return Err(bad("bad UFEP"));
            }
            intra = match br.read(3) {
                0 | 7 => true,
                1 => false,
                2 => return Err(unsupported("PB pictures are not supported")),
                3 => return Err(unsupported("B pictures are not supported")),
                _ => return Err(bad("bad picture type")),
            };
            let (resampling, reduced) = (br.bit(), br.bit());
            if resampling || reduced {
                return Err(unsupported("reference picture resampling and reduced-resolution update are not supported"));
            }
            self.o.no_rounding = br.bit();
            br.skip(4); // reserved, the start code emulation marker, continuous presence multipoint
            if ufep != 0 {
                let (w, h) = if format == 6 {
                    let aspect = br.read(4);
                    let w = (br.read(9) as usize + 1) * 4;
                    br.skip(1);
                    let h = br.read(9) as usize * 4;
                    if aspect == 15 {
                        br.skip(16);
                    }
                    (w, h)
                } else {
                    H::FORMAT[format]
                };
                if w == 0 || h == 0 {
                    return Err(bad("forbidden source format"));
                }
                self.width = w;
                self.height = h;
                if self.o.custom_pcf {
                    br.skip(8);
                }
            }
            if self.o.custom_pcf {
                br.skip(2);
            }
            if ufep != 0 {
                if self.o.umv && !br.bit() {
                    br.skip(1);
                }
                if self.o.slice {
                    br.skip(2);
                }
            }
            qscale = br.read(5) as i32;
        }
        Ok(Hdr { intra, droppable: false, qscale })
    }

    /// The header of a picture, and the part of the picture layer that follows it (the extra
    /// insertion information, and the first slice address of Slice Structured).
    fn header(&mut self, br: &mut Bits) -> Result<Hdr> {
        let hdr = if self.flv { self.flv_header(br)? } else { self.h263_header(br)? };
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 || w > 16384 || h > 16384 || w * h > 1 << 24 {
            return Err(bad("unsupported picture size"));
        }
        if (w * h / 256 / 8) as isize > br.left() {
            return Err(bad("the picture is too short for its size"));
        }
        // PEI: extra insertion information, skipped
        if br.left() <= 0 {
            return Err(bad("truncated picture header"));
        }
        while br.bit() {
            br.skip(8);
            if br.left() <= 0 {
                return Err(bad("truncated picture header"));
            }
        }
        if !self.flv && self.o.slice {
            let mb_num = w.div_ceil(16) * h.div_ceil(16);
            if !br.bit() {
                return Err(bad("missing marker before the slice address"));
            }
            br.skip(mba_length(mb_num) as usize);
            if !br.bit() {
                return Err(bad("missing marker after the slice address"));
            }
        }
        Ok(hdr)
    }

    fn decode_picture(&mut self, data: &[u8], pts: i64) -> Result<Option<Frame>> {
        let mut br = Bits::new(data);
        let hdr = self.header(&mut br)?;
        let (w, h) = (self.width, self.height);
        // a disposable picture before the second one has nothing to refer to, and is dropped
        if self.last.is_none() && hdr.droppable {
            return Ok(None);
        }
        let new_last = self.next.clone();
        let reference = if hdr.intra {
            None
        } else {
            Some(match new_last.clone() {
                Some(p) if p.width == w && p.height == h => p,
                _ => Arc::new(Pic::new(w, h, 16, 128)),
            })
        };
        let mut cur = Pic::new(w, h, 0, 0);
        let mut dec = Dec::new(self, br, &hdr, w, h);
        dec.parse()?;
        dec.reconstruct(&mut cur, reference.as_deref());
        if self.o.loop_filter {
            dec.deblock(&mut cur);
        }
        let frame = cur.frame(pts);
        self.last = new_last;
        if !hdr.droppable {
            self.next = Some(Arc::new(cur));
        }
        Ok(Some(Frame::Video(frame)))
    }
}

/// The length in bits of a macroblock address in a picture of `mb_num` macroblocks.
fn mba_length(mb_num: usize) -> u32 {
    let i = H::MBA_MAX.iter().position(|&m| mb_num - 1 <= m).unwrap_or(6);
    H::MBA_LENGTH[i]
}

impl Decoder for H263Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        Ok(self.decode_picture(&packet.data, packet.pts)?.into_iter().collect())
    }

    fn reset(&mut self) -> bool {
        self.last = None;
        self.next = None;
        true
    }
}

/// The weights (top, left, middle, right, bottom; they sum to 8) of the five predictions of an 8x8
/// block that Overlapped Block Motion Compensation blends, by position in the block.
fn put_obmc(dst: &mut [u8], stride: usize, mid: &[u8; 64], top: &[u8; 64], left: &[u8; 64], right: &[u8; 64], bottom: &[u8; 64]) {
    let f = |dst: &mut [u8], x: usize, y: usize, w: [i32; 5]| {
        let i = y * 8 + x;
        let v = w[0] * top[i] as i32 + w[1] * left[i] as i32 + w[2] * mid[i] as i32 + w[3] * right[i] as i32 + w[4] * bottom[i] as i32 + 4;
        dst[y * stride + x] = (v >> 3) as u8;
    };
    let f4 = |dst: &mut [u8], x: usize, y: usize, w: [i32; 5]| {
        f(dst, x, y, w);
        f(dst, x + 1, y, w);
        f(dst, x, y + 1, w);
        f(dst, x + 1, y + 1, w);
    };
    f(dst, 0, 0, [2, 2, 4, 0, 0]);
    f(dst, 1, 0, [2, 1, 5, 0, 0]);
    f4(dst, 2, 0, [2, 1, 5, 0, 0]);
    f4(dst, 4, 0, [2, 0, 5, 1, 0]);
    f(dst, 6, 0, [2, 0, 5, 1, 0]);
    f(dst, 7, 0, [2, 0, 4, 2, 0]);
    f(dst, 0, 1, [1, 2, 5, 0, 0]);
    f(dst, 1, 1, [1, 2, 5, 0, 0]);
    f(dst, 6, 1, [1, 0, 5, 2, 0]);
    f(dst, 7, 1, [1, 0, 5, 2, 0]);
    f4(dst, 0, 2, [1, 2, 5, 0, 0]);
    f4(dst, 2, 2, [1, 1, 6, 0, 0]);
    f4(dst, 4, 2, [1, 0, 6, 1, 0]);
    f4(dst, 6, 2, [1, 0, 5, 2, 0]);
    f4(dst, 0, 4, [0, 2, 5, 0, 1]);
    f4(dst, 2, 4, [0, 1, 6, 0, 1]);
    f4(dst, 4, 4, [0, 0, 6, 1, 1]);
    f4(dst, 6, 4, [0, 0, 5, 2, 1]);
    f(dst, 0, 6, [0, 2, 5, 0, 1]);
    f(dst, 1, 6, [0, 2, 5, 0, 1]);
    f4(dst, 2, 6, [0, 1, 5, 0, 2]);
    f4(dst, 4, 6, [0, 0, 5, 1, 2]);
    f(dst, 6, 6, [0, 0, 5, 2, 1]);
    f(dst, 7, 6, [0, 0, 5, 2, 1]);
    f(dst, 0, 7, [0, 2, 4, 0, 2]);
    f(dst, 1, 7, [0, 1, 5, 0, 2]);
    f(dst, 6, 7, [0, 0, 5, 1, 2]);
    f(dst, 7, 7, [0, 0, 4, 2, 2]);
}

/// One picture being decoded: the parameters of its header, and what the macroblock syntax gives.
struct Dec<'a> {
    t: &'a Tables,
    aic_rl: &'a Rl,
    o: Opts,
    flv_escape: bool,
    br: Bits<'a>,
    width: usize,
    height: usize,
    mbw: usize,
    mbh: usize,
    intra_pic: bool,
    qscale: i32,
    /// The macroblock the current slice (or group of blocks) starts at.
    resync: usize,
    mbs: Vec<Mb>,
    /// The six blocks of each macroblock, dequantised, in raster order.
    coef: Vec<i16>,
    /// The vector of each 8x8 block of luma, in half samples (zero outside the picture).
    mv: Vec<[i32; 2]>,
    preview: Vec<Option<Preview>>,
    /// The DC value and the first row and column of AC levels of each block of luma and of the two
    /// chroma planes, which Advanced Intra Coding predicts from (1024 and zero: nothing to predict).
    dcs: [Vec<i32>; 3],
    acs: [Vec<[i16; 16]>; 3],
}

impl<'a> Dec<'a> {
    fn new(d: &'a H263Decoder, br: Bits<'a>, hdr: &Hdr, width: usize, height: usize) -> Self {
        let (mbw, mbh) = (width.div_ceil(16), height.div_ceil(16));
        let n = mbw * mbh;
        let aic = d.o.aic;
        let (yn, cn) = if aic { (4 * n, n) } else { (0, 0) };
        Dec {
            t: &d.t,
            aic_rl: &d.aic_rl,
            o: d.o.clone(),
            flv_escape: d.flv_escape,
            br,
            width,
            height,
            mbw,
            mbh,
            intra_pic: hdr.intra,
            qscale: hdr.qscale.clamp(1, 31),
            resync: 0,
            mbs: vec![Mb::default(); n],
            coef: vec![0; n * 6 * 64],
            mv: vec![[0; 2]; 4 * n],
            preview: vec![None; n],
            dcs: [vec![1024; yn], vec![1024; cn], vec![1024; cn]],
            acs: [vec![[0; 16]; yn], vec![[0; 16]; cn], vec![[0; 16]; cn]],
        }
    }

    fn chroma_q(&self, q: i32) -> i32 {
        if self.o.chroma_table {
            H::CHROMA_QSCALE[q as usize] as i32
        } else {
            q
        }
    }

    // ---- syntax ----

    /// Decodes the macroblocks of the picture, from slice to slice (or group of blocks).
    fn parse(&mut self) -> Result<()> {
        let n = self.mbw * self.mbh;
        let mut pos = 0;
        self.resync = 0;
        loop {
            while pos < n {
                self.mb(pos)?;
                pos += 1;
                if self.br.left() < 0 {
                    return Err(bad("the picture ends inside a macroblock"));
                }
                if self.br.peek(16) == 0 {
                    break;
                }
            }
            if pos >= n {
                return Ok(());
            }
            pos = self.gob_header()?;
        }
    }

    /// Reads the header of a group of blocks or slice (the 16 zero bits of its start code are next),
    /// and returns the macroblock it starts at.
    fn gob_header(&mut self) -> Result<usize> {
        if self.br.peek(16) != 0 {
            return Err(bad("a slice does not end at a group of blocks header"));
        }
        self.br.skip(16);
        let mut left = self.br.left().min(32);
        while left > 13 {
            if self.br.bit() {
                break;
            }
            left -= 1;
        }
        if left <= 13 {
            return Err(bad("no start code at the end of a slice"));
        }
        let n = self.mbw * self.mbh;
        let (pos, qscale);
        if self.o.slice {
            if !self.br.bit() {
                return Err(bad("missing marker before the slice address"));
            }
            pos = self.br.read(mba_length(n)) as usize;
            if n > 1583 && !self.br.bit() {
                return Err(bad("missing marker after the slice address"));
            }
            qscale = self.br.read(5) as i32;
            if !self.br.bit() {
                return Err(bad("missing marker after SQUANT"));
            }
            self.br.skip(2);
        } else {
            let gob_h = if self.height <= 400 {
                1
            } else if self.height <= 800 {
                2
            } else {
                4
            };
            let gn = self.br.read(5) as usize;
            pos = gob_h * gn * self.mbw;
            self.br.skip(2);
            qscale = self.br.read(5) as i32;
        }
        if pos >= n {
            return Err(bad("a slice starts outside the picture"));
        }
        if qscale == 0 {
            return Err(bad("zero quantiser in a slice header"));
        }
        self.resync = pos;
        self.qscale = qscale;
        Ok(pos)
    }

    fn dquant(&mut self) {
        let q = if self.o.modq {
            if self.br.bit() {
                let which = self.br.read(1) as usize;
                H::MODIFIED_QUANT[which][self.qscale as usize] as i32
            } else {
                self.br.read(5) as i32
            }
        } else {
            const STEP: [i32; 4] = [-1, -2, 1, 2];
            self.qscale + STEP[self.br.read(2) as usize]
        };
        self.qscale = q.clamp(1, 31);
    }

    /// A vector component: the difference from `pred` in the code of H.263 (0xffff for a damaged one).
    fn motion(&mut self, pred: i32) -> i32 {
        let Some(code) = self.t.mv.read(&mut self.br) else { return 0xffff };
        if code == 0 {
            return pred;
        }
        let sign = self.br.bit();
        let mut val = code as i32;
        if sign {
            val = -val;
        }
        val += pred;
        if !self.o.long_vectors {
            val = sext(val as u32, 6);
        } else {
            if pred < -31 && val < -63 {
                val += 64;
            }
            if pred > 32 && val > 63 {
                val -= 64;
            }
        }
        val
    }

    /// A vector component in the code of Annex D (Unrestricted Motion Vector).
    fn umotion(&mut self, pred: i32) -> i32 {
        if self.br.bit() {
            return pred;
        }
        let mut code = 2 + self.br.read(1) as i32;
        while self.br.bit() {
            code <<= 1;
            code += self.br.read(1) as i32;
            if code >= 32768 {
                return 0xffff;
            }
        }
        let sign = code & 1 != 0;
        code >>= 1;
        if sign {
            pred - code
        } else {
            pred + code
        }
    }

    fn mvd(&mut self, pred: i32) -> i32 {
        if self.o.umv {
            self.umotion(pred)
        } else {
            self.motion(pred)
        }
    }

    fn mv_at(&self, bx: isize, by: isize) -> [i32; 2] {
        if bx < 0 || by < 0 || bx >= 2 * self.mbw as isize {
            return [0, 0];
        }
        self.mv[by as usize * 2 * self.mbw + bx as usize]
    }

    fn set_mv_block(&mut self, bx: usize, by: usize, v: [i32; 2]) {
        self.mv[by * 2 * self.mbw + bx] = [v[0] as i16 as i32, v[1] as i16 as i32];
    }

    /// The vector `block` of the macroblock at `mbx`, `mby` is predicted from.
    fn pred_motion(&self, block: usize, mbx: usize, mby: usize, first_line: bool) -> [i32; 2] {
        const OFF: [isize; 4] = [2, 1, 1, -1];
        let bx = (2 * mbx + (block & 1)) as isize;
        let by = (2 * mby + (block >> 1)) as isize;
        let resync_x = self.resync % self.mbw;
        let a = self.mv_at(bx - 1, by);
        if first_line && block < 3 {
            match block {
                0 => {
                    if mbx == resync_x {
                        [0, 0]
                    } else {
                        a
                    }
                }
                1 => a,
                _ => {
                    let b = self.mv_at(bx, by - 1);
                    let c = self.mv_at(bx + OFF[2], by - 1);
                    let a = if mbx == resync_x { [0, 0] } else { a };
                    [median(a[0], b[0], c[0]), median(a[1], b[1], c[1])]
                }
            }
        } else {
            let b = self.mv_at(bx, by - 1);
            let c = self.mv_at(bx + OFF[block], by - 1);
            [median(a[0], b[0], c[0]), median(a[1], b[1], c[1])]
        }
    }

    /// One macroblock's syntax.
    fn mb(&mut self, pos: usize) -> Result<()> {
        let mbw = self.mbw;
        let (mbx, mby) = (pos % mbw, pos / mbw);
        let first_line = pos < self.resync + mbw;
        let t = self.t;
        let mut m = Mb { intra: self.intra_pic, ..Mb::default() };
        let cbpc: i32;
        if self.intra_pic {
            loop {
                let c = t.intra_mcbpc.read(&mut self.br).ok_or_else(|| bad("damaged MCBPC"))?;
                if c != 8 {
                    cbpc = c as i32;
                    break;
                }
            }
        } else {
            loop {
                if self.br.bit() {
                    m.skip = true;
                    m.q = self.qscale as u8;
                    self.mbs[pos] = m;
                    for b in 0..4 {
                        self.set_mv_block(2 * mbx + (b & 1), 2 * mby + (b >> 1), [0, 0]);
                    }
                    return Ok(());
                }
                let c = t.inter_mcbpc.read(&mut self.br).ok_or_else(|| bad("damaged MCBPC"))?;
                if c != 20 {
                    cbpc = c as i32;
                    break;
                }
            }
            m.intra = cbpc & 4 != 0;
        }
        let dquant = if self.intra_pic { cbpc & 4 != 0 } else { cbpc & 8 != 0 };
        let cbp;
        let (mut ac_pred, mut aic_dir) = (false, false);
        let mut mvs = [[0i32; 2]; 4];
        if m.intra {
            if self.o.aic {
                ac_pred = self.br.bit();
                if ac_pred {
                    aic_dir = self.br.bit();
                }
            }
            let cbpy = t.cbpy.read(&mut self.br).ok_or_else(|| bad("damaged CBPY"))? as i32;
            cbp = (cbpc & 3) | (cbpy << 2);
            if dquant {
                self.dquant();
            }
        } else {
            let mut cbpy = t.cbpy.read(&mut self.br).ok_or_else(|| bad("damaged CBPY"))? as i32;
            if !self.o.alt_inter || (cbpc & 3) != 3 {
                cbpy ^= 0xF;
            }
            cbp = (cbpc & 3) | (cbpy << 2);
            if dquant {
                self.dquant();
            }
            if cbpc & 16 == 0 {
                let p = self.pred_motion(0, mbx, mby, first_line);
                let mx = self.mvd(p[0]);
                if mx >= 0xffff {
                    return Err(bad("damaged vector"));
                }
                let my = self.mvd(p[1]);
                if my >= 0xffff {
                    return Err(bad("damaged vector"));
                }
                mvs = [[mx, my]; 4];
                if self.o.umv && mx - p[0] == 1 && my - p[1] == 1 {
                    self.br.skip(1); // stuffing against start code emulation
                }
            } else {
                m.four = true;
                for i in 0..4 {
                    let p = self.pred_motion(i, mbx, mby, first_line);
                    let mx = self.mvd(p[0]);
                    if mx >= 0xffff {
                        return Err(bad("damaged vector"));
                    }
                    let my = self.mvd(p[1]);
                    if my >= 0xffff {
                        return Err(bad("damaged vector"));
                    }
                    if self.o.umv && mx - p[0] == 1 && my - p[1] == 1 {
                        self.br.skip(1);
                    }
                    mvs[i] = [mx, my];
                    self.set_mv_block(2 * mbx + (i & 1), 2 * mby + (i >> 1), [mx, my]);
                }
            }
        }
        let q = self.qscale;
        m.q = q as u8;
        for n in 0..6 {
            let coded = (cbp >> (5 - n)) & 1 != 0;
            if coded && !m.intra {
                m.coded |= 1 << n;
            }
            self.block(pos, n, coded, m.intra, ac_pred, aic_dir, first_line, q)?;
        }
        if m.intra {
            m.coded = 63;
        }
        if self.o.obmc && !m.intra && mbx + 1 < mbw {
            let pv = self.preview_next(pos);
            self.preview[pos] = Some(pv);
        }
        if !m.four {
            for b in 0..4 {
                self.set_mv_block(2 * mbx + (b & 1), 2 * mby + (b >> 1), mvs[b]);
            }
        }
        self.mbs[pos] = m;
        Ok(())
    }

    /// Reads the macroblock after `pos` ahead, as FFmpeg does for the overlapped motion of `pos`, and
    /// leaves the bit reader where it was.
    fn preview_next(&mut self, pos: usize) -> Preview {
        let saved = self.br.clone();
        let np = pos + 1;
        let (mbx, mby) = (np % self.mbw, np / self.mbw);
        // FFmpeg keeps the current macroblock's first-line state for the read ahead
        let first_line = pos < self.resync + self.mbw;
        let (bx, by) = (2 * mbx, 2 * mby);
        let mut intra = false;
        let t = self.t;
        let cbpc = loop {
            if self.br.bit() {
                for b in 0..4 {
                    self.set_mv_block(bx + (b & 1), by + (b >> 1), [0, 0]);
                }
                self.br = saved;
                return Preview { intra: false, mv: [[0, 0]; 2] };
            }
            let c = t.inter_mcbpc.read(&mut self.br).map_or(-1, |c| c as i32);
            if c != 20 {
                break c;
            }
        };
        if cbpc & 4 != 0 {
            intra = true;
        } else {
            t.cbpy.read(&mut self.br);
            if cbpc & 8 != 0 {
                let n = if self.o.modq {
                    if self.br.bit() {
                        1
                    } else {
                        5
                    }
                } else {
                    2
                };
                self.br.skip(n);
            }
            if cbpc & 16 == 0 {
                let p = self.pred_motion(0, mbx, mby, first_line);
                let mx = self.mvd(p[0]);
                let my = self.mvd(p[1]);
                for b in 0..4 {
                    self.set_mv_block(bx + (b & 1), by + (b >> 1), [mx, my]);
                }
            } else {
                for i in 0..4 {
                    let p = self.pred_motion(i, mbx, mby, first_line);
                    let mx = self.mvd(p[0]);
                    let my = self.mvd(p[1]);
                    if self.o.umv && mx - p[0] == 1 && my - p[1] == 1 {
                        self.br.skip(1);
                    }
                    self.set_mv_block(bx + (i & 1), by + (i >> 1), [mx, my]);
                }
            }
        }
        self.br = saved;
        Preview { intra, mv: [self.mv_at(bx as isize, by as isize), self.mv_at(bx as isize, by as isize + 1)] }
    }

    /// The levels of block `n` of the macroblock at `pos` into its place in `coef`, dequantised.
    #[allow(clippy::too_many_arguments)]
    fn block(&mut self, pos: usize, n: usize, coded: bool, intra: bool, ac_pred: bool, aic_dir: bool, first_line: bool, q: i32) -> Result<()> {
        let t = self.t;
        let mut blk = [0i16; 64];
        let aic = self.o.aic && intra;
        let mut scan: &[u8; 64] = &T::ZIGZAG;
        let mut rl: &Rl = &t.rl_inter;
        let mut start = 0i32;
        if aic {
            if coded {
                rl = self.aic_rl;
                if ac_pred {
                    scan = if aic_dir { &T::ALT_VERTICAL_SCAN } else { &T::ALT_HORIZONTAL_SCAN };
                }
            }
        } else if intra {
            let mut level = self.br.read(8) as i16;
            if level == 255 {
                level = 128;
            }
            blk[0] = level;
            start = 1;
        }
        if coded {
            let saved = self.br.pos;
            let mut retried = false;
            'retry: loop {
                let mut i = start - 1;
                loop {
                    let sym = rl.vlc.read(&mut self.br).ok_or_else(|| bad("damaged run-level code"))?;
                    let (run, level);
                    if sym == rl.escape {
                        if self.flv_escape {
                            let long = self.br.bit();
                            run = self.br.read(7) as i32 + 1;
                            level = if long { sext(self.br.read(11), 11) } else { sext(self.br.read(7), 7) };
                        } else {
                            run = self.br.read(7) as i32 + 1;
                            let mut l = sext(self.br.read(8), 8);
                            if l == -128 {
                                let lo = self.br.read(5) as i32;
                                l = lo | (sext(self.br.read(6), 6) << 5);
                            }
                            level = l;
                        }
                    } else {
                        let last = sym >= rl.last_from;
                        run = rl.run[sym] as i32 + 1 + if last { 192 } else { 0 };
                        let l = rl.level[sym] as i32;
                        level = if self.br.bit() { -l } else { l };
                    }
                    i += run;
                    if i >= 64 {
                        // a "last" coefficient lands here too: take its run without the flag
                        i = i - run + ((run - 1) & 63) + 1;
                        if i < 64 {
                            blk[scan[i as usize] as usize] = level as i16;
                            break 'retry;
                        }
                        if self.o.alt_inter && !intra && !retried {
                            // the alternative inter VLC reads such blocks with the intra table
                            retried = true;
                            rl = self.aic_rl;
                            self.br.pos = saved;
                            blk = [0; 64];
                            continue 'retry;
                        }
                        return Err(bad("run-level code runs past the block"));
                    }
                    blk[scan[i as usize] as usize] = level as i16;
                }
            }
        }
        if aic {
            self.pred_acdc(&mut blk, pos, n, ac_pred, aic_dir, first_line, q);
        }
        let qq = if n < 4 { q } else { self.chroma_q(q) };
        let qmul = qq << 1;
        let qadd = if aic { 0 } else { (qq - 1) | 1 };
        let from = if intra {
            if !aic {
                blk[0] = blk[0].wrapping_mul(8);
            }
            1
        } else {
            0
        };
        if coded || ac_pred || intra {
            for v in &mut blk[from..] {
                let l = *v as i32;
                if l != 0 {
                    *v = (if l < 0 { l * qmul - qadd } else { l * qmul + qadd }) as i16;
                }
            }
        }
        self.coef[(pos * 6 + n) * 64..(pos * 6 + n + 1) * 64].copy_from_slice(&blk);
        Ok(())
    }

    /// DC and AC prediction of Advanced Intra Coding: adds the prediction to `blk` (levels), makes the
    /// DC value, and records the block for its neighbours.
    #[allow(clippy::too_many_arguments)]
    fn pred_acdc(&mut self, blk: &mut [i16; 64], pos: usize, n: usize, ac_pred: bool, aic_dir: bool, first_line: bool, q: i32) {
        let (mbx, mby) = ((pos % self.mbw) as isize, (pos / self.mbw) as isize);
        let (comp, bx, by, stride, scale) = if n < 4 {
            (0, 2 * mbx + (n & 1) as isize, 2 * mby + (n >> 1) as isize, 2 * self.mbw as isize, 2 * q)
        } else {
            (n - 3, mbx, mby, self.mbw as isize, 2 * self.chroma_q(q))
        };
        let idx = |x: isize, y: isize| (y * stride + x) as usize;
        let dc_at = |s: &Self, x: isize, y: isize| if x < 0 || y < 0 { 1024 } else { s.dcs[comp][idx(x, y)] };
        let mut a = dc_at(self, bx - 1, by);
        let mut c = dc_at(self, bx, by - 1);
        let resync_x = (self.resync % self.mbw) as isize;
        // no prediction across the top of a slice, nor from the left of its first macroblock
        if first_line && n != 3 {
            if n != 2 {
                c = 1024;
            }
            if n != 1 && mbx == resync_x {
                a = 1024;
            }
        }
        let mut pred_dc = 1024;
        if ac_pred {
            if aic_dir {
                if a != 1024 {
                    let left = &self.acs[comp][idx(bx - 1, by)];
                    for i in 1..8 {
                        blk[i << 3] = blk[i << 3].wrapping_add(left[i]);
                    }
                    pred_dc = a;
                }
            } else if c != 1024 {
                let top = &self.acs[comp][idx(bx, by - 1)];
                for i in 1..8 {
                    blk[i] = blk[i].wrapping_add(top[8 + i]);
                }
                pred_dc = c;
            }
        } else if a != 1024 && c != 1024 {
            pred_dc = (a + c) >> 1;
        } else if a != 1024 {
            pred_dc = a;
        } else {
            pred_dc = c;
        }
        let mut dc = (blk[0] as i32 * scale + pred_dc) as i16;
        if dc < 0 {
            dc = 0;
        } else {
            dc |= 1;
        }
        blk[0] = dc;
        let at = idx(bx, by);
        self.dcs[comp][at] = dc as i32;
        let ac = &mut self.acs[comp][at];
        for i in 1..8 {
            ac[i] = blk[i << 3];
            ac[8 + i] = blk[i];
        }
    }

    // ---- reconstruction ----

    /// Motion compensation of an 8x8 block of luma at `bx`, `by` by `mv`, with the clipping FFmpeg's
    /// `hpel_motion` applies to the source position.
    fn pred8(&self, dst: &mut [u8], ds: usize, rf: &Plane, bx: i32, by: i32, mv: [i32; 2], nr: bool) {
        let (w, h) = (self.width as i32, self.height as i32);
        let sx = (bx + (mv[0] >> 1)).clamp(-16, w);
        let sy = (by + (mv[1] >> 1)).clamp(-16, h);
        let mut dxy = 0;
        if sx != w {
            dxy |= (mv[0] & 1) as u32;
        }
        if sy != h {
            dxy |= ((mv[1] & 1) as u32) << 1;
        }
        mc::hpel(dst, ds, 8, 8, rf, sx, sy, dxy, nr, false);
    }

    /// The chroma of a macroblock with several vectors: one vector from the sum of the four.
    fn chroma4(&self, cur: &mut Pic, rp: &Pic, mbx: usize, mby: usize, sum: [i32; 2], nr: bool) {
        let (mut mx, mut my) = (round_chroma(sum[0]), round_chroma(sum[1]));
        let mut dxy = (((my & 1) << 1) | (mx & 1)) as u32;
        mx >>= 1;
        my >>= 1;
        let (cw, ch) = ((self.width >> 1) as i32, (self.height >> 1) as i32);
        let sx = (mbx as i32 * 8 + mx).clamp(-8, cw);
        if sx == cw {
            dxy &= !1;
        }
        let sy = (mby as i32 * 8 + my).clamp(-8, ch);
        if sy == ch {
            dxy &= !2;
        }
        let stride = self.mbw * 8;
        let off = mby * 8 * stride + mbx * 8;
        for k in 1..3 {
            mc::hpel(&mut cur.planes[k][off..], stride, 8, 8, &rp.plane(k), sx, sy, dxy, nr, false);
        }
    }

    /// The vectors of the four blocks of the macroblock at `pos` and of its neighbours, as the
    /// overlapped block filter reads them: a neighbour that is intra (or off the picture) stands for
    /// the macroblock itself.
    fn obmc_cache(&self, pos: usize) -> [[[i32; 2]; 4]; 4] {
        let (mbx, mby) = (pos % self.mbw, pos / self.mbw);
        let (x0, y0) = (2 * mbx as isize, 2 * mby as isize);
        let g = |x: isize, y: isize| self.mv_at(x, y);
        let mut c = [[[0i32; 2]; 4]; 4];
        c[1][1] = g(x0, y0);
        c[1][2] = g(x0 + 1, y0);
        c[2][1] = g(x0, y0 + 1);
        c[2][2] = g(x0 + 1, y0 + 1);
        c[3][1] = c[2][1];
        c[3][2] = c[2][2];
        if mby == 0 || self.mbs[pos - self.mbw].intra {
            c[0][1] = c[1][1];
            c[0][2] = c[1][2];
        } else {
            c[0][1] = g(x0, y0 - 1);
            c[0][2] = g(x0 + 1, y0 - 1);
        }
        if mbx == 0 || self.mbs[pos - 1].intra {
            c[1][0] = c[1][1];
            c[2][0] = c[2][1];
        } else {
            c[1][0] = g(x0 - 1, y0);
            c[2][0] = g(x0 - 1, y0 + 1);
        }
        match self.preview[pos] {
            Some(p) if mbx + 1 < self.mbw && !p.intra => {
                c[1][3] = p.mv[0];
                c[2][3] = p.mv[1];
            }
            _ => {
                // intra, off the picture, or a skipped macroblock (whose right neighbour's vectors
                // read as zero, as its own do)
                c[1][3] = if self.preview[pos].is_none() && mbx + 1 < self.mbw { [0, 0] } else { c[1][2] };
                c[2][3] = if self.preview[pos].is_none() && mbx + 1 < self.mbw { [0, 0] } else { c[2][2] };
            }
        }
        c
    }

    /// Motion compensation of the macroblock at `pos` from `rp` into `cur`.
    fn predict(&self, cur: &mut Pic, rp: &Pic, pos: usize) {
        let (mbx, mby) = (pos % self.mbw, pos / self.mbw);
        let nr = self.o.no_rounding;
        let lstride = self.mbw * 16;
        let loff = mby * 16 * lstride + mbx * 16;
        let rl = rp.plane(0);
        let m = self.mbs[pos];
        let (x0, y0) = (mbx * 2, mby * 2);
        let blk = |b: usize| self.mv_at((x0 + (b & 1)) as isize, (y0 + (b >> 1)) as isize);
        if self.o.obmc {
            let c = self.obmc_cache(pos);
            let mut sum = [0i32; 2];
            for i in 0..4 {
                let (x, y) = ((i & 1) + 1, (i >> 1) + 1);
                let mv = [c[y][x], c[y - 1][x], c[y][x - 1], c[y][x + 1], c[y + 1][x]];
                let mut p = [[0u8; 64]; 5];
                for (k, v) in mv.iter().enumerate() {
                    if k > 0 && *v == mv[0] {
                        p[k] = p[0];
                    } else {
                        self.pred8(&mut p[k], 8, &rl, (mbx * 16 + (i & 1) * 8) as i32, (mby * 16 + (i >> 1) * 8) as i32, *v, nr);
                    }
                }
                let o = loff + (i & 1) * 8 + (i >> 1) * 8 * lstride;
                put_obmc(&mut cur.planes[0][o..], lstride, &p[0], &p[1], &p[2], &p[3], &p[4]);
                sum[0] += mv[0][0];
                sum[1] += mv[0][1];
            }
            self.chroma4(cur, rp, mbx, mby, sum, nr);
        } else if m.four {
            let mut sum = [0i32; 2];
            for i in 0..4 {
                let mv = blk(i);
                let o = loff + (i & 1) * 8 + (i >> 1) * 8 * lstride;
                self.pred8(&mut cur.planes[0][o..], lstride, &rl, (mbx * 16 + (i & 1) * 8) as i32, (mby * 16 + (i >> 1) * 8) as i32, mv, nr);
                sum[0] += mv[0];
                sum[1] += mv[1];
            }
            self.chroma4(cur, rp, mbx, mby, sum, nr);
        } else {
            let mv = blk(0);
            let dxy = (((mv[1] & 1) << 1) | (mv[0] & 1)) as u32;
            let (sx, sy) = (mbx as i32 * 16 + (mv[0] >> 1), mby as i32 * 16 + (mv[1] >> 1));
            mc::hpel(&mut cur.planes[0][loff..], lstride, 16, 16, &rl, sx, sy, dxy, nr, false);
            let uvdxy = dxy | (mv[1] & 2) as u32 | ((mv[0] & 2) >> 1) as u32;
            let cstride = self.mbw * 8;
            let coff = mby * 8 * cstride + mbx * 8;
            for k in 1..3 {
                mc::hpel(&mut cur.planes[k][coff..], cstride, 8, 8, &rp.plane(k), sx >> 1, sy >> 1, uvdxy, nr, false);
            }
        }
    }

    /// Builds the picture: the prediction of each inter macroblock plus the residuals, and the IDCT
    /// of intra ones.
    fn reconstruct(&self, cur: &mut Pic, reference: Option<&Pic>) {
        for pos in 0..self.mbw * self.mbh {
            let (mbx, mby) = (pos % self.mbw, pos / self.mbw);
            let m = self.mbs[pos];
            if !m.intra {
                if let Some(rp) = reference {
                    self.predict(cur, rp, pos);
                }
            }
            for n in 0..6 {
                if m.coded >> n & 1 == 0 {
                    continue;
                }
                let mut blk = [0i16; 64];
                blk.copy_from_slice(&self.coef[(pos * 6 + n) * 64..(pos * 6 + n + 1) * 64]);
                let (k, stride, off) = if n < 4 {
                    let s = self.mbw * 16;
                    (0, s, (mby * 16 + (n >> 1) * 8) * s + mbx * 16 + (n & 1) * 8)
                } else {
                    let s = self.mbw * 8;
                    (n - 3, s, mby * 8 * s + mbx * 8)
                };
                if m.intra {
                    idct::put(&mut blk, &mut cur.planes[k][off..], stride);
                } else {
                    idct::add(&mut blk, &mut cur.planes[k][off..], stride);
                }
            }
        }
    }

    // ---- deblocking ----

    /// Filters, in plane `k`, the horizontal edge before row `row` (eight columns from `col`) when
    /// `horizontal` is set, and the vertical edge before column `col` (eight rows from `row`) if not.
    fn edge(&self, cur: &mut Pic, k: usize, row: usize, col: usize, horizontal: bool, q: i32) {
        let strength = H::LOOP_STRENGTH[q as usize] as i32;
        let stride = if k == 0 { self.mbw * 16 } else { self.mbw * 8 };
        let p = &mut cur.planes[k];
        for i in 0..8 {
            let (at, step) = if horizontal { (row * stride + col + i, stride) } else { ((row + i) * stride + col, 1) };
            let (p0, mut p1, mut p2, p3) = (p[at - 2 * step] as i32, p[at - step] as i32, p[at] as i32, p[at + step] as i32);
            let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
            let d1 = if d < -2 * strength {
                0
            } else if d < -strength {
                -2 * strength - d
            } else if d < strength {
                d
            } else if d < 2 * strength {
                2 * strength - d
            } else {
                0
            };
            p1 += d1;
            p2 -= d1;
            if p1 & 256 != 0 {
                p1 = !(p1 >> 31);
            }
            if p2 & 256 != 0 {
                p2 = !(p2 >> 31);
            }
            p[at - step] = p1 as u8;
            p[at] = p2 as u8;
            let ad1 = d1.abs() >> 1;
            let d2 = ((p0 - p3) / 4).clamp(-ad1, ad1);
            p[at - 2 * step] = (p0 - d2) as u8;
            p[at + step] = (p3 + d2) as u8;
        }
    }

    /// The deblocking filter of Annex J over the picture, in FFmpeg's order (`ff_h263_loop_filter`
    /// for each macroblock after the macroblock is reconstructed).
    fn deblock(&self, cur: &mut Pic) {
        let mbw = self.mbw;
        let ctab = |q: i32| self.chroma_q(q);
        let skip = |p: usize| self.mbs[p].skip;
        let qs = |p: usize| self.mbs[p].q as i32;
        for pos in 0..mbw * self.mbh {
            let (mbx, mby) = (pos % mbw, pos / mbw);
            let (x0, y0, cx, cy) = (mbx * 16, mby * 16, mbx * 8, mby * 8);
            let qp_c = if !skip(pos) {
                let q = qs(pos);
                self.edge(cur, 0, y0 + 8, x0, true, q);
                self.edge(cur, 0, y0 + 8, x0 + 8, true, q);
                q
            } else {
                0
            };
            if mby > 0 {
                let top = pos - mbw;
                let qp_tt = if skip(top) { 0 } else { qs(top) };
                let qp_tc = if qp_c != 0 { qp_c } else { qp_tt };
                if qp_tc != 0 {
                    let cq = ctab(qp_tc);
                    self.edge(cur, 0, y0, x0, true, qp_tc);
                    self.edge(cur, 0, y0, x0 + 8, true, qp_tc);
                    self.edge(cur, 1, cy, cx, true, cq);
                    self.edge(cur, 2, cy, cx, true, cq);
                }
                if qp_tt != 0 {
                    self.edge(cur, 0, y0 - 8, x0 + 8, false, qp_tt);
                }
                if mbx > 0 {
                    let tl = top - 1;
                    let qp_dt = if qp_tt != 0 || skip(tl) { qp_tt } else { qs(tl) };
                    if qp_dt != 0 {
                        let cq = ctab(qp_dt);
                        self.edge(cur, 0, y0 - 8, x0, false, qp_dt);
                        self.edge(cur, 1, cy - 8, cx, false, cq);
                        self.edge(cur, 2, cy - 8, cx, false, cq);
                    }
                }
            }
            if qp_c != 0 {
                self.edge(cur, 0, y0, x0 + 8, false, qp_c);
                if mby + 1 == self.mbh {
                    self.edge(cur, 0, y0 + 8, x0 + 8, false, qp_c);
                }
            }
            if mbx > 0 {
                let qp_lc = if qp_c != 0 || skip(pos - 1) { qp_c } else { qs(pos - 1) };
                if qp_lc != 0 {
                    self.edge(cur, 0, y0, x0, false, qp_lc);
                    if mby + 1 == self.mbh {
                        let cq = ctab(qp_lc);
                        self.edge(cur, 0, y0 + 8, x0, false, qp_lc);
                        self.edge(cur, 1, cy, cx, false, cq);
                        self.edge(cur, 2, cy, cx, false, cq);
                    }
                }
            }
        }
    }
}

/// Whether the H.263 picture in `data` is an intra picture, from its picture header; `None` when it
/// does not start with a picture start code.
pub fn is_key_frame(data: &[u8]) -> Option<bool> {
    let mut br = Bits::new(data);
    if br.read(22) != 0x20 {
        return None;
    }
    br.skip(8);
    br.skip(5);
    let format = br.read(3);
    if format != 7 {
        return Some(!br.bit());
    }
    let ufep = br.read(3);
    if ufep == 1 {
        br.skip(18);
    }
    Some(matches!(br.read(3), 0 | 7))
}

/// The picture header of a Sorenson Spark picture: its size and whether it is an intra picture;
/// `None` when `data` does not start with one.
fn flv_header_of(data: &[u8]) -> Option<((u32, u32), bool)> {
    let mut br = Bits::new(data);
    if br.read(17) != 1 || br.read(5) > 1 {
        return None;
    }
    br.skip(8);
    let size = match br.read(3) {
        0 => (br.read(8), br.read(8)),
        1 => (br.read(16), br.read(16)),
        2 => (352, 288),
        3 => (176, 144),
        4 => (128, 96),
        5 => (320, 240),
        6 => (160, 120),
        _ => return None,
    };
    let key = br.read(2) == 0;
    (br.left() >= 0).then_some((size, key))
}

/// The picture size of the Sorenson Spark picture in `data`.
pub fn flv_picture_size(data: &[u8]) -> Option<(u32, u32)> {
    flv_header_of(data).map(|h| h.0).filter(|&(w, h)| w > 0 && h > 0)
}

/// Whether the Sorenson Spark picture in `data` is an intra picture.
pub fn flv_is_key_frame(data: &[u8]) -> Option<bool> {
    flv_header_of(data).map(|h| h.1)
}

#[cfg(test)]
mod tests;
