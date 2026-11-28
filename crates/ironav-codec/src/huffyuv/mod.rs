//! HuffYUV and FFVHuff video decoder.
//!
//! A translation of FFmpeg's `huffyuvdec.c` and `huffyuvdsp.c` to the same results bit for bit.
//! Both codecs are intra: each frame is Huffman coded differences from a left, plane (left then
//! the line above) or median (the line above and its left neighbour) prediction, in 32-bit words
//! that are read most significant bit first after swapping their bytes.
//!
//! Read: HuffYUV and FFVHuff version 2 (the codec data is four bytes then the three Huffman
//! tables, as the bitmap header of an AVI or Matroska `V_MS/VFW/FOURCC` track carries it)
//! with YUV 4:2:2 (16 bits) and 4:2:0 (12 bits), RGB (24 bits, and 32 bits with its alpha)
//! with the green decorrelation and the left and plane predictors, and FFVHuff version 3: grey,
//! planar RGB and YUV 4:4:4, 4:2:2, 4:4:0 and 4:2:0 at 8, 10 and 12 bits, with or without alpha
//! (kept as `Yuva...` where there is such a format), whose tables may come with every frame. Interlaced streams (the
//! prediction then looks two lines up) are decoded. RGB comes out as `Rgb24`, and 32-bit RGB as `Rgba`.
//!
//! Not decoded: the first version of the format (no codec data, the tables fixed in the codec;
//! "classic" HuffYUV 2.1 files), bit depths of 9 and above 12, and 4:1:1 and 4:1:0. Each is an error.

use crate::lossless::{swap_words, Bits, Vlc};
use ironav_core::{Decoder, Error, ErrorCode, Frame, Packet, PixelFormat, Result, StreamInfo, StreamParams, VideoFrame};

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("HuffYUV: {msg}"))
}

fn unsupported(msg: impl std::fmt::Display) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, format!("HuffYUV: {msg}"))
}

/// The most pixels in a picture, so a damaged header cannot ask for a huge allocation.
const MAX_PIXELS: u64 = 1 << 26;

const LEFT: u8 = 0;
const PLANE: u8 = 1;
const MEDIAN: u8 = 2;

/// FFmpeg's `read_len_table`: run-length coded code lengths. Returns the bytes used.
fn read_len_table(dst: &mut [u8], src: &[u8]) -> Result<usize> {
    let mut at = 0usize;
    let mut i = 0usize;
    while i < dst.len() {
        let b = *src.get(at).ok_or_else(|| bad("a Huffman table is cut short"))?;
        let mut repeat = (b >> 5) as usize;
        let val = b & 0x1F;
        at += 1;
        if repeat == 0 {
            repeat = *src.get(at).ok_or_else(|| bad("a Huffman table is cut short"))? as usize;
            at += 1;
        }
        if i + repeat > dst.len() {
            return Err(bad("a Huffman table is too long"));
        }
        dst[i..i + repeat].fill(val);
        i += repeat;
    }
    Ok(at)
}

/// FFmpeg's `ff_huffyuv_generate_bits_table`: canonical codes from the longest.
fn generate_bits(len: &[u8]) -> Result<Vec<u32>> {
    let mut lens = [0u32; 33];
    for &l in len {
        lens[l as usize] += 1;
    }
    let mut codes = [0u32; 33];
    for i in (1..33).rev() {
        if (lens[i] + codes[i]) & 1 != 0 {
            return Err(bad("a Huffman table is not a complete code"));
        }
        codes[i - 1] = (lens[i] + codes[i]) >> 1;
    }
    let mut out = vec![0u32; len.len()];
    for (i, &l) in len.iter().enumerate() {
        if l != 0 {
            out[i] = codes[l as usize];
            codes[l as usize] += 1;
        }
    }
    Ok(out)
}

/// The Huffman tables of a stream or frame, one code per plane (Y, U, V, A).
struct Tables {
    vlc: Vec<Vlc>,
}

/// Reads `count` tables from `src`; the tables and the bytes they took.
fn read_tables(src: &[u8], count: usize, vlc_n: usize) -> Result<(Tables, usize)> {
    let mut at = 0;
    let mut vlc = Vec::new();
    for _ in 0..count {
        let mut len = vec![0u8; vlc_n];
        at += read_len_table(&mut len, &src[at.min(src.len())..])?;
        let bits = generate_bits(&len)?;
        vlc.push(Vlc::new(&len, &bits));
    }
    Ok((Tables { vlc }, at))
}

/// One plane of samples.
struct Plane {
    d: Vec<u16>,
}

impl Plane {
    fn new(w: usize, h: usize) -> Plane {
        Plane { d: vec![0; w * h] }
    }
}

/// `dst[i] = acc += src[i]` (masked), from `at`; the accumulator.
fn left_pred(d: &mut [u16], at: usize, src: &[u16], mut acc: u32, mask: u32) -> u32 {
    for (i, &s) in src.iter().enumerate() {
        acc = (acc + s as u32) & mask;
        d[at + i] = acc as u16;
    }
    acc
}

/// `d[dst..dst + w] += d[src..src + w]`, masked.
fn add_rows(d: &mut [u16], dst: usize, src: usize, w: usize, mask: u32) {
    for i in 0..w {
        d[dst + i] = ((d[dst + i] as u32 + d[src + i] as u32) & mask) as u16;
    }
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

/// The median predictor: `d[dst..]` from the row at `src`, the differences and the running left and left-top samples.
fn median_pred(d: &mut [u16], dst: usize, src: usize, diff: &[u16], left: &mut i32, lt: &mut i32, mask: u32) {
    let mut l = *left & mask as i32;
    let mut t = *lt & mask as i32;
    for (i, &df) in diff.iter().enumerate() {
        let s = d[src + i] as i32;
        l = (mid_pred(l, s, (l + s - t) & mask as i32) + df as i32) & mask as i32;
        t = s;
        d[dst + i] = l as u16;
    }
    *left = l;
    *lt = t;
}

/// What the codec data says of the stream.
struct Params {
    version: u8,
    predictor: u8,
    decorrelate: bool,
    bitstream_bpp: u32,
    bps: u32,
    chroma: bool,
    yuv: bool,
    alpha: bool,
    hshift: u32,
    vshift: u32,
    interlaced: bool,
    context: bool,
}

impl Params {
    fn parse(extra: &[u8], height: usize) -> Result<Params> {
        if extra.is_empty() {
            return Err(unsupported("version 1 streams (no codec data; the tables are fixed in the codec)"));
        }
        if extra.len() < 4 {
            return Err(bad("the codec data is shorter than its header"));
        }
        let version = if extra[3] == 0 { 2 } else { 3 };
        let method = extra[0];
        let mut p = Params {
            version,
            predictor: method & 63,
            decorrelate: method & 64 != 0,
            bitstream_bpp: 0,
            bps: 8,
            chroma: true,
            yuv: false,
            alpha: false,
            hshift: 0,
            vshift: 0,
            interlaced: height > 288,
            context: false,
        };
        if version == 2 {
            p.bitstream_bpp = extra[1] as u32;
        } else {
            p.bps = (extra[1] >> 4) as u32 + 1;
            p.hshift = (extra[1] & 3) as u32;
            p.vshift = ((extra[1] >> 2) & 3) as u32;
            p.yuv = extra[2] & 1 != 0;
            p.chroma = extra[2] & 3 != 0;
            p.alpha = extra[2] & 4 != 0;
        }
        p.interlaced = match (extra[2] & 0x30) >> 4 {
            1 => true,
            2 => false,
            _ => p.interlaced,
        };
        p.context = extra[2] & 0x40 != 0;
        if p.predictor > MEDIAN {
            return Err(unsupported(format!("predictor {}", p.predictor)));
        }
        Ok(p)
    }

    /// The format the pictures are decoded to.
    fn pixel_format(&self) -> Result<PixelFormat> {
        if self.version <= 2 {
            return match self.bitstream_bpp {
                12 => Ok(PixelFormat::Yuv420p),
                16 => Ok(PixelFormat::Yuv422p),
                24 => Ok(PixelFormat::Rgb24),
                32 => Ok(PixelFormat::Rgba),
                b => Err(bad(format!("{b} bits per pixel"))),
            };
        }
        if self.bps != 8 && self.bps != 10 && self.bps != 12 {
            return Err(unsupported(format!("{} bits per sample", self.bps)));
        }
        let depth = self.bps as u8;
        if !self.chroma {
            // grey (the alpha plane, if any, is dropped: there is no grey and alpha format)
            return if self.bps == 8 { Ok(PixelFormat::Gray8) } else { Err(unsupported(format!("grey at {} bits", self.bps))) };
        }
        if !self.yuv {
            return if self.bps == 8 && self.hshift == 0 && self.vshift == 0 && !self.alpha { Ok(PixelFormat::Rgb24) } else { Err(unsupported("planar RGB with alpha or above 8 bits")) };
        }
        let base = match (self.hshift, self.vshift) {
            (0, 0) => PixelFormat::Yuv444p,
            (0, 1) => PixelFormat::Yuv440p,
            (1, 0) => PixelFormat::Yuv422p,
            (1, 1) => PixelFormat::Yuv420p,
            (h, v) => return Err(unsupported(format!("chroma subsampled by {h} and {v} bits"))),
        };
        let base = base.with_depth(depth).ok_or_else(|| unsupported("this bit depth"))?;
        // the alpha plane is kept where a format holds it (not for 4:4:0, nor 4:2:0 at 12 bits)
        Ok(if self.alpha { base.with_alpha().unwrap_or(base) } else { base })
    }
}

/// A HuffYUV or FFVHuff decoder.
pub struct HuffYuvDecoder {
    width: usize,
    height: usize,
    p: Params,
    fmt: PixelFormat,
    tables: Option<Tables>,
    vlc_n: usize,
}

impl HuffYuvDecoder {
    pub fn new(s: &StreamInfo) -> Result<HuffYuvDecoder> {
        let StreamParams::Video { width, height, .. } = s.params else { return Err(bad("not a video stream")) };
        Self::with_size(&s.extradata, width as usize, height as usize)
    }

    fn with_size(extra: &[u8], width: usize, height: usize) -> Result<HuffYuvDecoder> {
        if width == 0 || height == 0 || width as u64 * height as u64 > MAX_PIXELS {
            return Err(bad("the picture size is not usable"));
        }
        let p = Params::parse(extra, height)?;
        let fmt = p.pixel_format()?;
        if p.version <= 2 && matches!(fmt, PixelFormat::Yuv420p | PixelFormat::Yuv422p) && (width & 1 != 0 || (fmt == PixelFormat::Yuv420p && height & 1 != 0)) {
            return Err(bad("the size must be even for this colorspace"));
        }
        if p.version <= 2 && fmt == PixelFormat::Yuv422p && p.predictor == MEDIAN && !width.is_multiple_of(4) {
            return Err(bad("the width must be a multiple of 4 for the median predictor in 4:2:2"));
        }
        if p.version <= 2 && width < 4 && fmt != PixelFormat::Rgb24 {
            return Err(bad("the picture is too narrow"));
        }
        if p.version > 2 {
            let (cw, ch) = (!width.is_multiple_of(1 << p.hshift), !height.is_multiple_of(1 << p.vshift));
            if p.chroma && (cw || ch) {
                return Err(bad("the size is not a multiple of the chroma subsampling"));
            }
        }
        let vlc_n = 1usize << p.bps;
        let tables = if p.context {
            None
        } else {
            let count = if p.version > 2 { 1 + p.alpha as usize + 2 * p.chroma as usize } else { 3 };
            Some(read_tables(&extra[4..], count, vlc_n)?.0)
        };
        Ok(HuffYuvDecoder { width, height, p, fmt, tables, vlc_n })
    }

    /// The pixel format a stream decodes to, from its codec data.
    pub fn probe_format(extra: &[u8], height: u32) -> Option<PixelFormat> {
        let p = Params::parse(extra, height as usize).ok()?;
        p.pixel_format().ok()
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<VideoFrame> {
        let (w, h) = (self.width, self.height);
        if data.len() < (w * h).div_ceil(8) {
            return Err(bad("the packet is too short for the picture"));
        }
        // the bits are 32-bit little-endian words, read most significant bit first
        let swapped = swap_words(data);
        let mut table_size = 0;
        let mut frame_tables = None;
        if self.p.context {
            let count = if self.p.version > 2 { 1 + self.p.alpha as usize + 2 * self.p.chroma as usize } else { 3 };
            let (t, n) = read_tables(&swapped, count, self.vlc_n)?;
            frame_tables = Some(t);
            table_size = n;
        }
        let tables = frame_tables.as_ref().or(self.tables.as_ref()).ok_or_else(|| bad("no Huffman tables"))?;
        let mut gb = Bits { d: &swapped[table_size.min(swapped.len())..], pos: 0 };
        let frame = if self.p.version > 2 {
            self.decode_v3(&mut gb, tables)?
        } else if self.p.bitstream_bpp < 24 {
            self.decode_yuv(&mut gb, tables)?
        } else {
            self.decode_rgb(&mut gb, tables)?
        };
        if gb.pos > gb.d.len() * 8 + 64 {
            return Err(bad("the packet ends before the picture does"));
        }
        Ok(frame)
    }

    fn mask(&self) -> u32 {
        (1u32 << self.p.bps) - 1
    }

    /// Version 3: each plane in turn, `h` lines of `w` samples.
    fn decode_v3(&self, gb: &mut Bits, t: &Tables) -> Result<VideoFrame> {
        let p = &self.p;
        let mask = self.mask();
        let nplanes = 1 + 2 * p.chroma as usize + p.alpha as usize;
        let mut planes: Vec<Plane> = Vec::new();
        let fake = if p.interlaced { 2 } else { 1 };
        let mut line = vec![0u16; self.width + 2];
        for pl in 0..nplanes {
            let (mut w, mut h) = (self.width, self.height);
            if p.chroma && (pl == 1 || pl == 2) {
                w >>= p.hshift;
                h >>= p.vshift;
            }
            let mut pn = Plane::new(w, h);
            let vlc = &t.vlc[pl];
            let read_line = |gb: &mut Bits, line: &mut Vec<u16>| -> Result<()> {
                for v in line.iter_mut().take(w) {
                    *v = vlc.read(gb)? as u16;
                }
                Ok(())
            };
            match p.predictor {
                LEFT | PLANE => {
                    read_line(gb, &mut line)?;
                    let mut left = left_pred(&mut pn.d, 0, &line[..w], 0, mask);
                    for y in 1..h {
                        read_line(gb, &mut line)?;
                        left = left_pred(&mut pn.d, y * w, &line[..w], left, mask);
                        if p.predictor == PLANE && y > p.interlaced as usize {
                            add_rows(&mut pn.d, y * w, (y - fake) * w, w, mask);
                        }
                    }
                }
                _ => {
                    read_line(gb, &mut line)?;
                    let mut left = left_pred(&mut pn.d, 0, &line[..w], 0, mask) as i32;
                    let mut y = 1;
                    if y < h {
                        if p.interlaced {
                            read_line(gb, &mut line)?;
                            left = left_pred(&mut pn.d, w, &line[..w], left as u32, mask) as i32;
                            y += 1;
                        }
                        if y < h {
                            // the low byte of the first sample, even above 8 bits, as FFmpeg has it
                            let mut lt = if p.bps <= 8 { pn.d[0] as i32 } else { pn.d[0] as i32 & 0xFF };
                            read_line(gb, &mut line)?;
                            median_pred(&mut pn.d, fake * w, 0, &line[..w], &mut left, &mut lt, mask);
                            y += 1;
                            while y < h {
                                read_line(gb, &mut line)?;
                                median_pred(&mut pn.d, y * w, (y - fake) * w, &line[..w], &mut left, &mut lt, mask);
                                y += 1;
                            }
                        }
                    }
                }
            }
            planes.push(pn);
        }
        self.finish_planes(planes)
    }

    /// Planes to the frame: planar RGB (G, B, R) to `Rgb24`, the rest as they are.
    fn finish_planes(&self, planes: Vec<Plane>) -> Result<VideoFrame> {
        let (w, h) = (self.width, self.height);
        let out = if self.fmt == PixelFormat::Rgb24 {
            let mut rgb = vec![0u8; w * h * 3];
            for i in 0..w * h {
                rgb[i * 3] = planes[2].d[i] as u8;
                rgb[i * 3 + 1] = planes[0].d[i] as u8;
                rgb[i * 3 + 2] = planes[1].d[i] as u8;
            }
            vec![rgb]
        } else {
            let n = self.fmt.planes(w, h).len();
            planes
                .into_iter()
                .take(n)
                .map(|p| {
                    if self.p.bps <= 8 {
                        p.d.iter().map(|&v| v as u8).collect()
                    } else {
                        p.d.iter().flat_map(|v| v.to_le_bytes()).collect()
                    }
                })
                .collect()
        };
        Ok(VideoFrame { width: w as u32, height: h as u32, pix_fmt: self.fmt, pts: 0, planes: out })
    }

    /// Version 2 YUV: Y, U, Y, V in turn along each line.
    fn decode_yuv(&self, gb: &mut Bits, t: &Tables) -> Result<VideoFrame> {
        let p = &self.p;
        let (w, h) = (self.width, self.height);
        let w2 = w >> 1;
        let cw = w2;
        let ch = if p.bitstream_bpp == 12 { h.div_ceil(2) } else { h };
        let mut y_p = Plane::new(w, h);
        let mut u_p = Plane::new(cw, ch);
        let mut v_p = Plane::new(cw, ch);
        let fake_y = if p.interlaced { 2 } else { 1 };
        let interlaced = p.interlaced as usize;
        let (v0, v1, v2) = (&t.vlc[0], &t.vlc[1], &t.vlc[2]);
        let mut t0 = vec![0u16; w + 4];
        let mut t1 = vec![0u16; w2 + 2];
        let mut t2 = vec![0u16; w2 + 2];

        // `count` luma samples with the chroma of every second one
        let read422 = |gb: &mut Bits, count: usize, t0: &mut [u16], t1: &mut [u16], t2: &mut [u16]| -> Result<()> {
            for i in 0..count / 2 {
                t0[2 * i] = v0.read(gb)? as u16;
                t1[i] = v1.read(gb)? as u16;
                t0[2 * i + 1] = v0.read(gb)? as u16;
                t2[i] = v2.read(gb)? as u16;
            }
            Ok(())
        };
        let read_gray = |gb: &mut Bits, count: usize, t0: &mut [u16]| -> Result<()> {
            for v in t0.iter_mut().take(count / 2 * 2) {
                *v = v0.read(gb)? as u16;
            }
            Ok(())
        };

        let mut leftv = gb.get(8);
        v_p.d[0] = leftv as u16;
        let mut lefty = gb.get(8);
        y_p.d[1] = lefty as u16;
        let mut leftu = gb.get(8);
        u_p.d[0] = leftu as u16;
        y_p.d[0] = gb.get(8) as u16;

        match p.predictor {
            LEFT | PLANE => {
                read422(gb, w - 2, &mut t0, &mut t1, &mut t2)?;
                lefty = left_pred(&mut y_p.d, 2, &t0[..w - 2], lefty, 255);
                leftu = left_pred(&mut u_p.d, 1, &t1[..w2 - 1], leftu, 255);
                leftv = left_pred(&mut v_p.d, 1, &t2[..w2 - 1], leftv, 255);
                let (mut y, mut cy) = (1usize, 1usize);
                while y < h {
                    if p.bitstream_bpp == 12 {
                        read_gray(gb, w, &mut t0)?;
                        lefty = left_pred(&mut y_p.d, y * w, &t0[..w], lefty, 255);
                        if p.predictor == PLANE && y > interlaced {
                            add_rows(&mut y_p.d, y * w, (y - fake_y) * w, w, 255);
                        }
                        y += 1;
                        if y >= h {
                            break;
                        }
                    }
                    read422(gb, w, &mut t0, &mut t1, &mut t2)?;
                    lefty = left_pred(&mut y_p.d, y * w, &t0[..w], lefty, 255);
                    leftu = left_pred(&mut u_p.d, cy * cw, &t1[..w2], leftu, 255);
                    leftv = left_pred(&mut v_p.d, cy * cw, &t2[..w2], leftv, 255);
                    if p.predictor == PLANE && cy > interlaced {
                        add_rows(&mut y_p.d, y * w, (y - fake_y) * w, w, 255);
                        add_rows(&mut u_p.d, cy * cw, (cy - fake_y) * cw, w2, 255);
                        add_rows(&mut v_p.d, cy * cw, (cy - fake_y) * cw, w2, 255);
                    }
                    y += 1;
                    cy += 1;
                }
            }
            _ => {
                // the first line but its first two samples is left predicted
                read422(gb, w - 2, &mut t0, &mut t1, &mut t2)?;
                lefty = left_pred(&mut y_p.d, 2, &t0[..w - 2], lefty, 255);
                leftu = left_pred(&mut u_p.d, 1, &t1[..w2 - 1], leftu, 255);
                leftv = left_pred(&mut v_p.d, 1, &t2[..w2 - 1], leftv, 255);
                let (mut y, mut cy) = (1usize, 1usize);
                'rows: {
                    if y >= h {
                        break 'rows;
                    }
                    if p.interlaced {
                        read422(gb, w, &mut t0, &mut t1, &mut t2)?;
                        lefty = left_pred(&mut y_p.d, w, &t0[..w], lefty, 255);
                        leftu = left_pred(&mut u_p.d, cw, &t1[..w2], leftu, 255);
                        leftv = left_pred(&mut v_p.d, cw, &t2[..w2], leftv, 255);
                        y += 1;
                        cy += 1;
                        if y >= h {
                            break 'rows;
                        }
                    }
                    // the next four samples are left predicted too
                    read422(gb, 4, &mut t0, &mut t1, &mut t2)?;
                    lefty = left_pred(&mut y_p.d, y * w, &t0[..4], lefty, 255);
                    leftu = left_pred(&mut u_p.d, cy * cw, &t1[..2], leftu, 255);
                    leftv = left_pred(&mut v_p.d, cy * cw, &t2[..2], leftv, 255);
                    // the rest of the line is median predicted
                    let (mut lty, mut ltu, mut ltv) = (y_p.d[3] as i32, u_p.d[1] as i32, v_p.d[1] as i32);
                    let (mut ly, mut lu, mut lv) = (lefty as i32, leftu as i32, leftv as i32);
                    read422(gb, w - 4, &mut t0, &mut t1, &mut t2)?;
                    median_pred(&mut y_p.d, y * w + 4, 4, &t0[..w - 4], &mut ly, &mut lty, 255);
                    median_pred(&mut u_p.d, cy * cw + 2, 2, &t1[..w2 - 2], &mut lu, &mut ltu, 255);
                    median_pred(&mut v_p.d, cy * cw + 2, 2, &t2[..w2 - 2], &mut lv, &mut ltv, 255);
                    y += 1;
                    cy += 1;
                    while y < h {
                        if p.bitstream_bpp == 12 {
                            while 2 * cy > y {
                                read_gray(gb, w, &mut t0)?;
                                median_pred(&mut y_p.d, y * w, (y - fake_y) * w, &t0[..w], &mut ly, &mut lty, 255);
                                y += 1;
                                if y >= h {
                                    break;
                                }
                            }
                            if y >= h {
                                break;
                            }
                        }
                        read422(gb, w, &mut t0, &mut t1, &mut t2)?;
                        median_pred(&mut y_p.d, y * w, (y - fake_y) * w, &t0[..w], &mut ly, &mut lty, 255);
                        median_pred(&mut u_p.d, cy * cw, (cy - fake_y) * cw, &t1[..w2], &mut lu, &mut ltu, 255);
                        median_pred(&mut v_p.d, cy * cw, (cy - fake_y) * cw, &t2[..w2], &mut lv, &mut ltv, 255);
                        y += 1;
                        cy += 1;
                    }
                }
            }
        }
        self.finish_planes(vec![y_p, u_p, v_p])
    }

    /// Version 2 RGB: stored bottom line first, each pixel B, G, R (and A) as differences, from the green or alone.
    fn decode_rgb(&self, gb: &mut Bits, t: &Tables) -> Result<VideoFrame> {
        let p = &self.p;
        if p.predictor == MEDIAN {
            return Err(unsupported("the median predictor for RGB"));
        }
        let (w, h) = (self.width, self.height);
        let fake = if p.interlaced { 2 } else { 1 };
        let mut px = vec![0u8; w * h * 4]; // B, G, R, A
        let last = (h - 1) * w * 4;
        let mut left = [0u8; 4]; // B, G, R, A
        if p.bitstream_bpp == 32 {
            left[3] = gb.get(8) as u8;
            left[2] = gb.get(8) as u8;
            left[1] = gb.get(8) as u8;
            left[0] = gb.get(8) as u8;
        } else {
            left[2] = gb.get(8) as u8;
            left[1] = gb.get(8) as u8;
            left[0] = gb.get(8) as u8;
            left[3] = 255;
            gb.get(8);
        }
        px[last..last + 4].copy_from_slice(&left);
        let (vb, vg, vr) = (&t.vlc[0], &t.vlc[1], &t.vlc[2]);
        let alpha = p.bitstream_bpp == 32;
        let mut row = vec![0u8; w * 4];
        let read_px = |gb: &mut Bits, count: usize, row: &mut [u8]| -> Result<()> {
            for i in 0..count {
                let (b, g, r);
                if p.decorrelate {
                    g = vg.read(gb)? as u8;
                    b = (vb.read(gb)? as u8).wrapping_add(g);
                    r = (vr.read(gb)? as u8).wrapping_add(g);
                } else {
                    b = vb.read(gb)? as u8;
                    g = vg.read(gb)? as u8;
                    r = vr.read(gb)? as u8;
                }
                let a = if alpha { vr.read(gb)? as u8 } else { 0 };
                row[4 * i..4 * i + 4].copy_from_slice(&[b, g, r, a]);
            }
            Ok(())
        };
        let add_left = |left: &mut [u8; 4], dst: &mut [u8], src: &[u8], n: usize| {
            for i in 0..n {
                for c in 0..4 {
                    left[c] = left[c].wrapping_add(src[4 * i + c]);
                    dst[4 * i + c] = left[c];
                }
            }
        };
        read_px(gb, w - 1, &mut row)?;
        {
            let (_, tail) = px.split_at_mut(last + 4);
            add_left(&mut left, tail, &row, w - 1);
        }
        for y in (0..h.saturating_sub(1)).rev() {
            read_px(gb, w, &mut row)?;
            add_left(&mut left, &mut px[y * w * 4..(y + 1) * w * 4], &row, w);
            if p.predictor == PLANE {
                if !alpha {
                    left[3] = 0;
                }
                if y < h - 1 - p.interlaced as usize {
                    let (a, b) = px.split_at_mut((y + fake) * w * 4);
                    for (d, s) in a[y * w * 4..(y + 1) * w * 4].iter_mut().zip(&b[..w * 4]) {
                        *d = d.wrapping_add(*s);
                    }
                }
            }
        }
        let (pix_fmt, bpp) = if alpha { (PixelFormat::Rgba, 4) } else { (PixelFormat::Rgb24, 3) };
        let mut rgb = vec![0u8; w * h * bpp];
        for i in 0..w * h {
            rgb[i * bpp] = px[i * 4 + 2];
            rgb[i * bpp + 1] = px[i * 4 + 1];
            rgb[i * bpp + 2] = px[i * 4];
            if alpha {
                rgb[i * bpp + 3] = px[i * 4 + 3];
            }
        }
        Ok(VideoFrame { width: w as u32, height: h as u32, pix_fmt, pts: 0, planes: vec![rgb] })
    }
}

impl Decoder for HuffYuvDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        if packet.data.is_empty() {
            return Ok(Vec::new());
        }
        let mut v = self.decode_frame(&packet.data)?;
        v.pts = packet.pts;
        Ok(vec![Frame::Video(v)])
    }

    fn reset(&mut self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests;
