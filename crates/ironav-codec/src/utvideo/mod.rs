//! Ut Video decoder (the 8-bit formats: ULY0, ULY2, ULY4, ULH0, ULH2, ULH4, ULRG and ULRA).
//!
//! A translation of FFmpeg's `utvideodec.c` and the parts of `lossless_videodsp.c` and `utvideodsp.c`
//! it uses, to the same results bit for bit. Each plane is Huffman coded (the code lengths in 256
//! bytes, the longest codes to the left of the tree) in slices of whole lines, each slice a run of
//! 32-bit little-endian words read most significant bit first; a plane whose code has a single
//! symbol has no data at all. The prediction is none, left, gradient or median, the latter two
//! restored after the symbols are read, slice by slice; interlaced streams treat each pair of lines
//! as one. RGB is coded as G, B - G and R - G, with the alpha plane as it is. RGB comes out as `Rgb24`, and ULRA as `Rgba`.
//!
//! The format needs the FourCC: it says the planes and their subsampling (ULY and ULH differ only in
//! the colour matrix they imply). The codec data this decoder takes is therefore the four bytes of
//! the FourCC followed by what the container holds (the 16 bytes of the Ut Video extradata: the
//! encoder version, the original format, the size of the frame information and the flags, from which
//! the slice count and the interlacing come). [`extradata`] puts them together.
//!
//! Not decoded: the 10-bit "pro" formats (UQY0, UQY2, UQRG, UQRA) and the packed ones (UM*). Each
//! is an error.

use crate::lossless::{swap_words, Bits, Vlc};
use ironav_core::{Decoder, Error, ErrorCode, Frame, Packet, PixelFormat, Result, StreamInfo, StreamParams, VideoFrame};

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("Ut Video: {msg}"))
}

fn unsupported(msg: impl std::fmt::Display) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, format!("Ut Video: {msg}"))
}

/// The most pixels in a picture, so a damaged header cannot ask for a huge allocation.
const MAX_PIXELS: u64 = 1 << 26;

const PRED_NONE: u32 = 0;
const PRED_LEFT: u32 = 1;
const PRED_GRADIENT: u32 = 2;
const PRED_MEDIAN: u32 = 3;

/// The codec data for a stream: its FourCC, then the container's extradata.
pub fn extradata(fourcc: [u8; 4], container: &[u8]) -> Vec<u8> {
    let mut v = fourcc.to_vec();
    v.extend_from_slice(container);
    v
}

/// Whether `fourcc` names a Ut Video format this decoder reads.
pub fn is_supported_fourcc(fourcc: [u8; 4]) -> bool {
    Layout::from_fourcc(fourcc).is_some()
}

/// The pixel format a Ut Video FourCC decodes to.
pub fn pixel_format(fourcc: [u8; 4]) -> Option<PixelFormat> {
    Layout::from_fourcc(fourcc).map(|l| l.fmt)
}

#[derive(Clone, Copy)]
struct Layout {
    fmt: PixelFormat,
    planes: usize,
}

impl Layout {
    fn from_fourcc(f: [u8; 4]) -> Option<Layout> {
        let (fmt, planes) = match &f {
            b"ULY0" | b"ULH0" => (PixelFormat::Yuv420p, 3),
            b"ULY2" | b"ULH2" => (PixelFormat::Yuv422p, 3),
            b"ULY4" | b"ULH4" => (PixelFormat::Yuv444p, 3),
            b"ULRG" => (PixelFormat::Rgb24, 3),
            b"ULRA" => (PixelFormat::Rgba, 4),
            _ => return None,
        };
        Some(Layout { fmt, planes })
    }
}

/// A Ut Video decoder.
pub struct UtVideoDecoder {
    width: usize,
    height: usize,
    layout: Layout,
    slices: usize,
    interlaced: bool,
}

enum Code {
    /// Every sample of the plane is this symbol, and there is no data.
    Fill(u8),
    Vlc(Vlc),
}

/// FFmpeg's `build_huff`: the code of a plane from its 256 lengths.
fn build_huff(lens: &[u8]) -> Result<Code> {
    let mut bits = [0u8; 256];
    let mut count = [0u32; 34];
    for (i, &l) in lens.iter().enumerate().take(256) {
        match l {
            0 => return Ok(Code::Fill(i as u8)),
            255 => bits[i] = 0,
            1..=32 => bits[i] = l,
            _ => return Err(bad("a code length is out of range")),
        }
        count[bits[i] as usize] += 1;
    }
    if count[0] == 256 {
        return Err(bad("a plane has no codes"));
    }
    // longer codes to the left; for one length, the symbols descend from left to right
    for i in (0..32).rev() {
        count[i] += count[i + 1];
    }
    let mut he = [(0u8, 0u16); 256];
    for (i, &b) in bits.iter().enumerate() {
        count[b as usize] -= 1;
        he[count[b as usize] as usize] = (b, i as u16);
    }
    let used = count[0] as usize;
    let mut len = [0u8; 256];
    let mut code = [0u32; 256];
    let mut acc = 0u64;
    for &(l, sym) in &he[..used] {
        let shift = 32 - l as u32;
        if acc & ((1u64 << shift) - 1) != 0 {
            return Err(bad("a Huffman code is invalid"));
        }
        len[sym as usize] = l;
        code[sym as usize] = (acc >> shift) as u32;
        acc += 1u64 << shift;
        if acc > 1 << 32 {
            return Err(bad("a Huffman code is overdetermined"));
        }
    }
    Ok(Code::Vlc(Vlc::new(&len, &code)))
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

/// The median predictor over `w` samples at `dst`, from the line at `top` and the differences in `dst`
/// itself, with the running left and left-top samples.
fn add_median(p: &mut [u8], dst: usize, top: usize, w: usize, left: &mut i32, lt: &mut i32) {
    let (mut l, mut t) = (*left as u8, *lt as u8);
    for i in 0..w {
        let s = p[top + i];
        l = (mid_pred(l as i32, s as i32, (l as i32 + s as i32 - t as i32) & 0xFF) as u8).wrapping_add(p[dst + i]);
        t = s;
        p[dst + i] = l;
    }
    *left = l as i32;
    *lt = t as i32;
}

/// `p[at..at + w]` as running sums from `acc`; the last sum.
fn add_left(p: &mut [u8], at: usize, w: usize, mut acc: u32) -> u32 {
    for v in &mut p[at..at + w] {
        acc = acc.wrapping_add(*v as u32);
        *v = acc as u8;
    }
    acc
}

impl UtVideoDecoder {
    pub fn new(s: &StreamInfo) -> Result<UtVideoDecoder> {
        let StreamParams::Video { width, height, .. } = s.params else { return Err(bad("not a video stream")) };
        let (width, height) = (width as usize, height as usize);
        if s.extradata.len() < 4 {
            return Err(bad("no FourCC in the codec data"));
        }
        let fourcc: [u8; 4] = s.extradata[..4].try_into().unwrap();
        let Some(layout) = Layout::from_fourcc(fourcc) else {
            return Err(unsupported(format!("the format '{}'", String::from_utf8_lossy(&fourcc))));
        };
        let extra = &s.extradata[4..];
        if extra.len() < 16 {
            return Err(bad(format!("the codec data is {} bytes, not 16", extra.len())));
        }
        let le32 = |i: usize| u32::from_le_bytes([extra[i], extra[i + 1], extra[i + 2], extra[i + 3]]);
        let frame_info_size = le32(8);
        let flags = le32(12);
        if frame_info_size != 4 {
            return Err(unsupported("frame information that is not 4 bytes"));
        }
        if width == 0 || height == 0 || width as u64 * height as u64 > MAX_PIXELS {
            return Err(bad("the picture size is not usable"));
        }
        let (hs, vs) = match layout.fmt {
            PixelFormat::Yuv420p => (1, 1),
            PixelFormat::Yuv422p => (1, 0),
            _ => (0, 0),
        };
        if width & ((1 << hs) - 1) != 0 || height & ((1 << vs) - 1) != 0 {
            return Err(unsupported("odd dimensions"));
        }
        Ok(UtVideoDecoder { width, height, layout, slices: (flags >> 24) as usize + 1, interlaced: flags & 0x800 != 0 })
    }

    fn cmask(&self, plane_no: usize) -> usize {
        let luma_420 = self.layout.fmt == PixelFormat::Yuv420p && plane_no == 0;
        if self.interlaced {
            !(1 + 2 * luma_420 as usize)
        } else {
            !(luma_420 as usize)
        }
    }

    /// One plane: the symbols of every slice, and the left prediction if the frame uses it.
    fn read_plane(&self, plane_no: usize, src: &[u8], w: usize, h: usize, use_pred: bool) -> Result<Vec<u8>> {
        let mut out = vec![0u8; w * h];
        let cmask = self.cmask(plane_no);
        let code = build_huff(&src[..256])?;
        let src = &src[256..];
        let mut send = 0usize;
        for slice in 0..self.slices {
            let sstart = send;
            send = (h * (slice + 1) / self.slices) & cmask;
            if send < sstart {
                return Err(bad("slices overlap"));
            }
            match &code {
                Code::Fill(fsym) => {
                    let mut prev = 0x80u32;
                    for j in sstart..send {
                        for i in 0..w {
                            out[j * w + i] = if use_pred {
                                prev = prev.wrapping_add(*fsym as u32);
                                prev as u8
                            } else {
                                *fsym
                            };
                        }
                    }
                }
                Code::Vlc(vlc) => {
                    let le32 = |i: usize| u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]) as usize;
                    let start = if slice > 0 { le32(slice * 4 - 4) } else { 0 };
                    let end = le32(slice * 4);
                    if end <= start {
                        return Err(bad("a plane has more than one symbol yet a slice has a length of zero"));
                    }
                    let data = &src[self.slices * 4 + start..self.slices * 4 + end];
                    let words = swap_words(data);
                    let mut gb = Bits { d: &words[..data.len()], pos: 0 };
                    let total = data.len() * 8;
                    let mut prev = 0x80u32;
                    for j in sstart..send {
                        let row = j * w;
                        for i in 0..w {
                            if gb.pos >= total {
                                break;
                            }
                            out[row + i] = vlc.read(&mut gb)? as u8;
                        }
                        if use_pred {
                            add_left(&mut out, row, w, prev);
                        }
                        prev = out[row + w - 1] as u32;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Undoes the median prediction of a plane, slice by slice.
    fn restore_median(&self, p: &mut [u8], w: usize, h: usize, rmode: bool) {
        let slices = self.slices;
        let stride = w;
        if !self.interlaced {
            let cmask = !(rmode as usize);
            for slice in 0..slices {
                let start = ((slice * h) / slices) & cmask;
                let sh = ((((slice + 1) * h) / slices) & cmask).saturating_sub(start);
                if sh == 0 {
                    continue;
                }
                let b = start * stride;
                p[b] = p[b].wrapping_add(0x80);
                add_left(p, b, w, 0);
                if sh <= 1 {
                    continue;
                }
                let b1 = b + stride;
                let mut c = p[b] as i32;
                p[b1] = p[b1].wrapping_add(c as u8);
                let mut a = p[b1] as i32;
                let mut bb = a;
                for i in 1..w.min(16) {
                    bb = p[b + i] as i32;
                    p[b1 + i] = p[b1 + i].wrapping_add(mid_pred(a, bb, (a + bb - c) & 0xFF) as u8);
                    c = bb;
                    a = p[b1 + i] as i32;
                }
                if w > 16 {
                    add_median(p, b1 + 16, b + 16, w - 16, &mut a, &mut bb);
                }
                for j in 2..sh {
                    let row = b + j * stride;
                    add_median(p, row, row - stride, w, &mut a, &mut bb);
                }
            }
        } else {
            let cmask = !(if rmode { 3usize } else { 1 });
            let stride2 = stride * 2;
            for slice in 0..slices {
                let start = ((slice * h) / slices) & cmask;
                let sh = (((((slice + 1) * h) / slices) & cmask).saturating_sub(start)) >> 1;
                if sh == 0 {
                    continue;
                }
                let b = start * stride;
                p[b] = p[b].wrapping_add(0x80);
                let acc = add_left(p, b, w, 0);
                add_left(p, b + stride, w, acc);
                if sh <= 1 {
                    continue;
                }
                let b1 = b + stride2;
                let mut c = p[b1 - stride2] as i32;
                p[b1] = p[b1].wrapping_add(c as u8);
                let mut a = p[b1] as i32;
                let mut bb = a;
                for i in 1..w.min(16) {
                    bb = p[b1 + i - stride2] as i32;
                    p[b1 + i] = p[b1 + i].wrapping_add(mid_pred(a, bb, (a + bb - c) & 0xFF) as u8);
                    c = bb;
                    a = p[b1 + i] as i32;
                }
                if w > 16 {
                    add_median(p, b1 + 16, b1 - stride2 + 16, w - 16, &mut a, &mut bb);
                }
                add_median(p, b1 + stride, b1 - stride, w, &mut a, &mut bb);
                let mut row = b1 + stride2;
                for _ in 2..sh {
                    add_median(p, row, row - stride2, w, &mut a, &mut bb);
                    add_median(p, row + stride, row - stride, w, &mut a, &mut bb);
                    row += stride2;
                }
            }
        }
    }

    /// Undoes the gradient prediction of a plane, slice by slice.
    fn restore_gradient(&self, p: &mut [u8], w: usize, h: usize, rmode: bool) {
        let slices = self.slices;
        let stride = w;
        if !self.interlaced {
            let cmask = !(rmode as usize);
            for slice in 0..slices {
                let start = ((slice * h) / slices) & cmask;
                let sh = ((((slice + 1) * h) / slices) & cmask).saturating_sub(start);
                if sh == 0 {
                    continue;
                }
                let b = start * stride;
                p[b] = p[b].wrapping_add(0x80);
                add_left(p, b, w, 0);
                for j in 1..sh {
                    let row = b + j * stride;
                    p[row] = p[row].wrapping_add(p[row - stride]);
                    for i in 1..w {
                        let (a, bb, c) = (p[row + i - stride] as i32, p[row + i - stride - 1] as i32, p[row + i - 1] as i32);
                        p[row + i] = (a - bb + c + p[row + i] as i32) as u8;
                    }
                }
            }
        } else {
            let cmask = !(if rmode { 3usize } else { 1 });
            let stride2 = stride * 2;
            for slice in 0..slices {
                let start = ((slice * h) / slices) & cmask;
                let sh = (((((slice + 1) * h) / slices) & cmask).saturating_sub(start)) >> 1;
                if sh == 0 {
                    continue;
                }
                let b = start * stride;
                p[b] = p[b].wrapping_add(0x80);
                let acc = add_left(p, b, w, 0);
                add_left(p, b + stride, w, acc);
                for j in 1..sh {
                    let row = b + j * stride2;
                    p[row] = p[row].wrapping_add(p[row - stride2]);
                    for i in 1..w {
                        let (a, bb, c) = (p[row + i - stride2] as i32, p[row + i - stride2 - 1] as i32, p[row + i - 1] as i32);
                        p[row + i] = (a - bb + c + p[row + i] as i32) as u8;
                    }
                    // the lower line of the pair: its first sample has the line above and the last sample of the upper line,
                    // and the sample before that line's start (the last of the pair before) as its top left
                    let low = row + stride;
                    let (a, bb, c) = (p[row - stride] as i32, p[row - stride - 1] as i32, p[row + w - 1] as i32);
                    p[low] = (a - bb + c + p[low] as i32) as u8;
                    for i in 1..w {
                        let (a, bb, c) = (p[low + i - stride] as i32, p[low + i - stride - 1] as i32, p[low + i - 1] as i32);
                        p[low + i] = (a - bb + c + p[low + i] as i32) as u8;
                    }
                }
            }
        }
    }

    fn decode_frame(&self, buf: &[u8]) -> Result<VideoFrame> {
        let (w, h) = (self.width, self.height);
        let n = self.layout.planes;
        let le32 = |at: usize| u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]]);
        // the plane structure: 256 code lengths, the slice end offsets, the slice data
        let mut at = 0usize;
        let mut starts = Vec::new();
        for _ in 0..n {
            starts.push(at);
            if buf.len() < at + 256 + 4 * self.slices {
                return Err(bad("insufficient data for a plane"));
            }
            at += 256;
            let mut last = 0usize;
            let mut end = 0usize;
            for j in 0..self.slices {
                end = le32(at + 4 * j) as usize;
                if end < last || buf.len() < at + 4 * self.slices + end {
                    return Err(bad("an incorrect slice size"));
                }
                last = end;
            }
            at += 4 * self.slices + end;
        }
        if buf.len() < at + 4 {
            return Err(bad("not enough data for the frame information"));
        }
        let frame_pred = (le32(at) >> 8) & 3;

        let fmt = self.layout.fmt;
        let dims: Vec<(usize, usize)> = (0..n)
            .map(|i| match fmt {
                PixelFormat::Yuv420p if i > 0 && i < 3 => (w >> 1, h >> 1),
                PixelFormat::Yuv422p if i > 0 && i < 3 => (w >> 1, h),
                _ => (w, h),
            })
            .collect();
        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(n);
        for i in 0..n {
            let (pw, ph) = dims[i];
            let mut p = self.read_plane(i, &buf[starts[i]..], pw, ph, frame_pred == PRED_LEFT)?;
            let rmode = fmt == PixelFormat::Yuv420p && i == 0;
            match frame_pred {
                PRED_MEDIAN => self.restore_median(&mut p, pw, ph, rmode),
                PRED_GRADIENT => self.restore_gradient(&mut p, pw, ph, rmode),
                PRED_NONE | PRED_LEFT => {}
                _ => unreachable!(),
            }
            planes.push(p);
        }
        let planes = if matches!(fmt, PixelFormat::Rgb24 | PixelFormat::Rgba) {
            // planes G, B, R (A): B and R were coded as differences from G
            let bpp = if fmt == PixelFormat::Rgba { 4 } else { 3 };
            let mut rgb = vec![0u8; w * h * bpp];
            for i in 0..w * h {
                let g = planes[0][i];
                let b = planes[1][i].wrapping_add(g).wrapping_sub(0x80);
                let r = planes[2][i].wrapping_add(g).wrapping_sub(0x80);
                rgb[i * bpp] = r;
                rgb[i * bpp + 1] = g;
                rgb[i * bpp + 2] = b;
                if bpp == 4 {
                    rgb[i * bpp + 3] = planes[3][i];
                }
            }
            vec![rgb]
        } else {
            planes
        };
        Ok(VideoFrame { width: w as u32, height: h as u32, pix_fmt: fmt, pts: 0, planes })
    }
}

impl Decoder for UtVideoDecoder {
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
