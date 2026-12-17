//! Apple ProRes: intra-only 4:2:2 at 10 bits (Proxy, LT, Standard and HQ) and 4:4:4 at 12 bits
//! (4444 and 4444 XQ), progressive frames, with the encoder in `enc`.
//!
//! The decoder and the tables follow FFmpeg's `proresdec.c`, `proresdsp.c`, `proresdata.c` and
//! `simple_idct_template.c`, and the encoder its `proresenc_kostya.c`, so that a stream either
//! side writes decodes the same in the other. Copyright (c) 2010-2011 Maxim Poliakovski and Elvis
//! Presley (decoder), 2001 Michael Niedermayer (IDCT), 2011 Anatoliy Wasserman and 2012 Konstantin
//! Shishkov (encoder); LGPL-2.1-or-later. Interlaced pictures are rejected. The alpha plane of a
//! picture that has one (8 or 16 bits as coded) is decoded to the depth of the colour planes, 10 or
//! 12 bits, and comes out as the last plane of a `Yuva...` frame.

mod enc;
mod idct;

pub use enc::ProResEncoder;

use ironav_core::{Decoder, Error, ErrorCode, Frame, Packet, PixelFormat, Result, VideoFrame};
use std::sync::Mutex;

pub use crate::options::Profile;

const FRAME_ID: &[u8; 4] = b"icpf";
const FIRST_DC_CB: u8 = 0xB8;
const DC_CB: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
const RUN_CB: [u8; 16] = [0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29, 0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C];
const LEVEL_CB: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];
/// Raster index of each coefficient in scan order.
const SCAN: [u8; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28, 29, 22, 15, 23, 30, 31, 32, 33,
    40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58, 59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const LUMA_BLOCKS: [(usize, usize); 4] = [(0, 0), (8, 0), (0, 8), (8, 8)];
const CHROMA_BLOCKS_422: [(usize, usize); 2] = [(0, 0), (0, 8)];
const CHROMA_BLOCKS_444: [(usize, usize); 4] = [(0, 0), (0, 8), (8, 0), (8, 8)];

/// The blocks of a macroblock in plane `plane` (0 luma), as offsets of their corners in samples.
pub(crate) fn block_offsets(plane: usize, c444: bool) -> &'static [(usize, usize)] {
    match (plane, c444) {
        (0, _) => &LUMA_BLOCKS,
        (_, false) => &CHROMA_BLOCKS_422,
        _ => &CHROMA_BLOCKS_444,
    }
}

/// Samples across a macroblock in plane `plane`.
pub(crate) fn mb_width(plane: usize, c444: bool) -> usize {
    if plane == 0 || c444 {
        16
    } else {
        8
    }
}

/// The slices of a picture of `mbw` by `mbh` macroblocks, as (x, y, width in macroblocks): 8
/// macroblocks wide, halved where a row's end is nearer.
pub(crate) fn slices(mbw: usize, mbh: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for y in 0..mbh {
        let mut x = 0;
        while x < mbw {
            let mut n = 8;
            while mbw - x < n {
                n >>= 1;
            }
            out.push((x, y, n));
            x += n;
        }
    }
    out
}

fn bad(msg: &str) -> Error {
    Error::new(ErrorCode::InvalidInput, format!("ProRes: {msg}"))
}

#[inline]
fn be16(d: &[u8], at: usize) -> Result<usize> {
    d.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize).ok_or_else(|| bad("truncated header"))
}

#[inline]
fn be32(d: &[u8], at: usize) -> Result<usize> {
    d.get(at..at + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize).ok_or_else(|| bad("truncated header"))
}

/// 64-bit register-cached MSB-first bit reader over a slice plane; reads past the end see zeros.
struct Bits<'a> {
    d: &'a [u8],
    off: usize,
    buf: u64,
    avail: i32,
    pos: usize,
    total_bits: i64,
}

impl<'a> Bits<'a> {
    #[inline]
    fn new(d: &'a [u8]) -> Self {
        let mut b = Self { d, off: 0, buf: 0, avail: 0, pos: 0, total_bits: (d.len() as i64) * 8 };
        b.refill();
        b
    }

    #[inline]
    fn refill(&mut self) {
        if self.avail >= 32 {
            return;
        }
        let rem = self.d.len().saturating_sub(self.off);
        if rem >= 4 {
            let w = u32::from_be_bytes(self.d[self.off..self.off + 4].try_into().unwrap()) as u64;
            self.buf |= w << (32 - self.avail);
            self.off += 4;
            self.avail += 32;
        } else {
            while self.off < self.d.len() && self.avail <= 56 {
                self.buf |= (self.d[self.off] as u64) << (56 - self.avail);
                self.off += 1;
                self.avail += 8;
            }
        }
    }

    /// Next 32 bits left-aligned in a `u32` without consuming.
    #[inline]
    fn show32(&mut self) -> u32 {
        self.refill();
        (self.buf >> 32) as u32
    }

    /// Next `n` bits (1 to 32) without consuming.
    #[inline]
    fn show(&mut self, n: u32) -> u32 {
        self.refill();
        (self.buf >> (64 - n)) as u32
    }

    #[inline]
    fn skip(&mut self, n: u32) {
        self.buf = if n >= 64 { 0 } else { self.buf << n };
        self.avail = (self.avail - n as i32).max(0);
        self.pos += n as usize;
    }

    #[inline]
    fn left(&self) -> i64 {
        self.total_bits - self.pos as i64
    }

    #[inline]
    fn bit(&mut self) -> u32 {
        self.refill();
        let b = (self.buf >> 63) as u32;
        self.buf <<= 1;
        self.avail = (self.avail - 1).max(0);
        self.pos += 1;
        b
    }
}

/// One Rice or exp-Golomb codeword with the codebook `cb` (FFmpeg's DECODE_CODEWORD).
#[inline]
fn codeword(br: &mut Bits, cb: u8) -> Result<u32> {
    let buf = br.show32();
    let switch = (cb & 3) as i64;
    let rice = (cb >> 5) as u32;
    let exp = ((cb >> 2) & 7) as i64;
    let q = if buf == 0 { 31 } else { buf.leading_zeros() };
    if q as i64 > switch {
        let bits = exp - switch + 2 * q as i64;
        if !(1..=31).contains(&bits) {
            return Err(bad("a codeword runs past its slice"));
        }
        let bits = bits as u32;
        let val = (buf >> (32 - bits)).wrapping_sub(1 << exp).wrapping_add(((switch + 1) as u32) << rice);
        br.skip(bits);
        Ok(val)
    } else if rice != 0 {
        let bits = q + 1 + rice;
        br.skip(bits);
        Ok((q << rice) + ((buf >> (32 - bits)) & ((1 << rice) - 1)))
    } else {
        br.skip(q + 1);
        Ok(q)
    }
}

#[inline]
fn tosigned(x: i32) -> i32 {
    (x >> 1) ^ -(x & 1)
}

/// The DC coefficients of `blocks` (64 per block): the first, then differences.
fn decode_dcs(br: &mut Bits, blocks: &mut [i16]) -> Result<()> {
    let n = blocks.len() / 64;
    let mut prev = tosigned(codeword(br, FIRST_DC_CB)? as i32) as i16;
    blocks[0] = prev;
    let (mut code, mut sign) = (5i32, 0i32);
    for b in 1..n {
        let cb = if code < 0 { 6 } else { code.min(6) as usize };
        code = codeword(br, DC_CB[cb])? as i32;
        sign = if code != 0 { sign ^ -(code & 1) } else { 0 };
        prev = prev.wrapping_add((((code.wrapping_add(1)) >> 1) ^ sign).wrapping_sub(sign) as i16);
        blocks[b * 64] = prev;
    }
    Ok(())
}

/// The AC coefficients: runs and levels, interleaved over the blocks in scan order.
fn decode_acs(br: &mut Bits, blocks: &mut [i16]) -> Result<()> {
    let n = blocks.len() / 64;
    let log2 = n.ilog2();
    let (mut run, mut level) = (4u32, 2u32);
    let max = 64u32 << log2;
    let mask = n as u32 - 1;
    let mut pos = mask;
    loop {
        let left = br.left();
        if left <= 0 || (left < 32 && br.show(left as u32) == 0) {
            break;
        }
        run = codeword(br, RUN_CB[run.min(15) as usize])?;
        pos = pos.wrapping_add(run).wrapping_add(1);
        if pos >= max {
            return Err(bad("an AC run runs past its slice"));
        }
        level = codeword(br, LEVEL_CB[level.min(9) as usize])?.wrapping_add(1);
        let sign = if br.bit() == 1 { u32::MAX } else { 0 };
        let v = (level ^ sign).wrapping_sub(sign);
        blocks[((pos & mask) as usize) << 6 | SCAN[(pos >> log2) as usize] as usize] = v as i16;
    }
    Ok(())
}

/// An alpha slice plane (FFmpeg's `unpack_alpha`): `out.len()` samples of `num_bits` bits (8 or 16)
/// coded as differences, with runs of repeats, stored at `precision` bits (10 or 12).
fn unpack_alpha(d: &[u8], out: &mut [u16], num_bits: u32, precision: u32) {
    let mut br = Bits::new(d);
    let mask = (1i32 << num_bits) - 1;
    let store = |a: i32| -> u16 {
        let a = a as u32;
        (if num_bits == 16 { a >> (16 - precision) } else { (a << (precision - 8)) | (a >> (16 - precision)) }) as u16
    };
    let get = |br: &mut Bits, n: u32| -> i32 {
        let v = br.show(n) as i32;
        br.skip(n);
        v
    };
    let count = out.len();
    let mut idx = 0usize;
    let mut alpha = mask;
    while idx < count {
        loop {
            let val = if br.bit() == 1 {
                get(&mut br, num_bits)
            } else {
                let v = get(&mut br, if num_bits == 16 { 7 } else { 4 });
                let m = (v + 2) >> 1;
                if v & 1 == 1 { -m } else { m }
            };
            alpha = (alpha + val) & mask;
            out[idx] = store(alpha);
            idx += 1;
            if idx >= count || br.left() <= 0 || br.bit() == 0 {
                break;
            }
        }
        if idx >= count {
            break;
        }
        let mut run = get(&mut br, 4);
        if run == 0 {
            run = get(&mut br, 11);
        }
        let run = (run as usize).min(count - idx);
        out[idx..idx + run].fill(store(alpha));
        idx += run;
    }
}

fn decode_coeffs(d: &[u8], blocks: &mut [i16]) -> Result<()> {
    let mut br = Bits::new(d);
    decode_dcs(&mut br, blocks)?;
    decode_acs(&mut br, blocks)
}

/// The frame header: the picture size, chroma format and quantisation matrices.
struct FrameHeader {
    width: usize,
    height: usize,
    c444: bool,
    /// 0 for no alpha plane, 1 for an 8-bit one, 2 for a 16-bit one.
    alpha: u8,
    /// Bytes of header, before the picture.
    size: usize,
    luma: [u8; 64],
    chroma: [u8; 64],
}

fn matrix(f: &[u8], at: usize) -> Result<[u8; 64]> {
    f.get(at..at + 64).map(|m| m.try_into().unwrap()).ok_or_else(|| bad("the quantisation matrices are truncated"))
}

impl FrameHeader {
    fn parse(f: &[u8]) -> Result<Self> {
        if f.len() < 20 {
            return Err(bad("the frame header is truncated"));
        }
        let size = be16(f, 0)?;
        if size > f.len() {
            return Err(bad("the frame header is larger than the frame"));
        }
        if be16(f, 2)? > 1 {
            return Err(Error::new(ErrorCode::UnsupportedFormat, "ProRes: unsupported bitstream version"));
        }
        let (width, height) = (be16(f, 8)?, be16(f, 10)?);
        if width == 0 || height == 0 {
            return Err(bad("the frame has no size"));
        }
        if (f[12] >> 2) & 3 != 0 {
            return Err(Error::new(ErrorCode::UnsupportedFormat, "ProRes: interlaced pictures are not supported").hint("only progressive ProRes is decoded"));
        }
        if f[17] & 0xF > 2 {
            return Err(bad("an invalid alpha mode"));
        }
        let flags = f[19];
        let mut at = 20;
        let luma = if flags & 2 != 0 {
            at += 64;
            matrix(f, 20)?
        } else {
            [4; 64]
        };
        let chroma = if flags & 1 != 0 { matrix(f, at)? } else { luma };
        Ok(Self { width, height, c444: f[12] & 0xC0 == 0xC0, alpha: f[17] & 0xF, size, luma, chroma })
    }
}

/// `m` times the quantiser `q`, in the 16-bit words the transform takes.
#[inline]
fn scaled(m: &[u8; 64], q: i32) -> [i16; 64] {
    std::array::from_fn(|i| (m[i] as i32 * q) as i16)
}

/// Write inverse-transformed blocks directly into a plane's little-endian `u16` byte buffer.
/// `plane_ptr` points to the start of the plane (`pw * ph * 2` bytes).
#[allow(clippy::too_many_arguments)]
unsafe fn put_blocks_direct(
    blocks: &mut [i16],
    offs: &[(usize, usize)],
    qm: &[i16; 64],
    twelve: bool,
    plane_ptr: *mut u8,
    pw: usize,
    ph: usize,
    mb: (usize, usize),
    mbw_px: usize,
    use_avx2: bool,
) {
    let per = offs.len();
    let stride_bytes = pw * 2;
    let mut edge = [0u16; 64];
    for k in 0..blocks.len() / (64 * per) {
        for (t, &(dx, dy)) in offs.iter().enumerate() {
            let b = (k * per + t) * 64;
            let block: &mut [i16; 64] = (&mut blocks[b..b + 64]).try_into().unwrap();
            let (x, y) = ((mb.0 + k) * mbw_px + dx, mb.1 * 16 + dy);
            if x >= pw || y >= ph {
                continue;
            }
            if x + 8 <= pw && y + 8 <= ph {
                // SAFETY: `x + 8 <= pw` and `y + 8 <= ph`, and each macroblock row writes disjoint rows.
                unsafe {
                    idct::put_le_bytes(block, qm, twelve, plane_ptr.add(y * stride_bytes + x * 2), stride_bytes, use_avx2);
                }
            } else {
                idct::put(block, qm, twelve, &mut edge, 8);
                let rw = (pw - x).min(8);
                let rh = (ph - y).min(8);
                for ry in 0..rh {
                    let dst_row = unsafe { plane_ptr.add((y + ry) * stride_bytes + x * 2) };
                    for rx in 0..rw {
                        let le = edge[ry * 8 + rx].to_le_bytes();
                        unsafe {
                            *dst_row.add(rx * 2) = le[0];
                            *dst_row.add(rx * 2 + 1) = le[1];
                        }
                    }
                }
            }
        }
    }
}

/// Disjoint output plane pointers shared across macroblock-row workers.
#[derive(Clone, Copy)]
struct PlaneViews {
    ptrs: [usize; 4],
    dims: [(usize, usize); 4],
}

#[allow(clippy::too_many_arguments)]
fn decode_slice_into(
    d: &[u8],
    h: &FrameHeader,
    (x, y, n): (usize, usize, usize),
    views: PlaneViews,
    blocks_buf: &mut [i16; 32 * 64],
    alpha_buf: &mut [u16; 8 * 16 * 16],
    use_avx2: bool,
) -> Result<()> {
    let hdr = (d[0] >> 3) as usize;
    if hdr < 6 || hdr > d.len() {
        return Err(bad("the slice header is truncated"));
    }
    let mut q = d[1].clamp(1, 224) as i32;
    if q > 128 {
        q = (q - 96) << 2;
    }
    let (ys, us) = (be16(d, 2)?, be16(d, 4)?);
    let vs = if hdr > 7 { be16(d, 6)? } else { d.len().checked_sub(hdr + ys + us).ok_or_else(|| bad("the slice planes are larger than the slice"))? };
    if hdr + ys + us + vs > d.len() {
        return Err(bad("the slice planes are larger than the slice"));
    }
    let body = &d[hdr..];
    let (yb, rest) = body.split_at(ys);
    let (ub, rest) = rest.split_at(us);
    let (vb, ab) = rest.split_at(vs);
    let (ql, qc) = (scaled(&h.luma, q), scaled(&h.chroma, q));

    let luma_len = n * 4 * 64;
    blocks_buf[..luma_len].fill(0);
    decode_coeffs(yb, &mut blocks_buf[..luma_len])?;
    // SAFETY: macroblock rows `(y)` write strictly disjoint `[y*16 .. (y+1)*16)` row ranges.
    unsafe {
        put_blocks_direct(&mut blocks_buf[..luma_len], &LUMA_BLOCKS, &ql, h.c444, views.ptrs[0] as *mut u8, views.dims[0].0, views.dims[0].1, (x, y), 16, use_avx2);
    }

    let per = block_offsets(1, h.c444).len();
    let chroma_len = n * per * 64;
    for (p, data) in [(1usize, ub), (2usize, vb)] {
        blocks_buf[..chroma_len].fill(0);
        if !data.is_empty() {
            decode_coeffs(data, &mut blocks_buf[..chroma_len])?;
        }
        // SAFETY: macroblock rows `(y)` write strictly disjoint `[y*16 .. (y+1)*16)` row ranges.
        unsafe {
            put_blocks_direct(
                &mut blocks_buf[..chroma_len],
                block_offsets(p, h.c444),
                &qc,
                h.c444,
                views.ptrs[p] as *mut u8,
                views.dims[p].0,
                views.dims[p].1,
                (x, y),
                mb_width(p, h.c444),
                use_avx2,
            );
        }
    }

    if h.alpha != 0 && !ab.is_empty() {
        let a_len = n * 16 * 16;
        alpha_buf[..a_len].fill(0);
        unpack_alpha(ab, &mut alpha_buf[..a_len], if h.alpha == 2 { 16 } else { 8 }, if h.c444 { 12 } else { 10 });
        let (aw, ah) = views.dims[3];
        let aptr = views.ptrs[3] as *mut u8;
        let stride_bytes = aw * 2;
        let x0 = x * 16;
        if x0 < aw {
            let copy_w = (n * 16).min(aw - x0);
            for row in 0..16 {
                let yy = y * 16 + row;
                if yy >= ah {
                    break;
                }
                let src_row = &alpha_buf[row * n * 16..row * n * 16 + copy_w];
                // SAFETY: row `yy` belongs exclusively to macroblock row `y`, `x0 + copy_w <= aw`.
                let dst_row = unsafe { aptr.add(yy * stride_bytes + x0 * 2) };
                for (rx, &val) in src_row.iter().enumerate() {
                    let le = val.to_le_bytes();
                    unsafe {
                        *dst_row.add(rx * 2) = le[0];
                        *dst_row.add(rx * 2 + 1) = le[1];
                    }
                }
            }
        }
    }
    Ok(())
}

struct PlanePool {
    fmt: Option<(u32, u32, PixelFormat)>,
    frames: Vec<Vec<Vec<u8>>>,
}

impl PlanePool {
    fn new() -> Self {
        Self { fmt: None, frames: Vec::new() }
    }

    fn take(&mut self, w: usize, h: usize, pix_fmt: PixelFormat) -> Vec<Vec<u8>> {
        let key = (w as u32, h as u32, pix_fmt);
        if self.fmt != Some(key) {
            self.frames.clear();
            self.fmt = Some(key);
        }
        let layout = pix_fmt.planes(w, h);
        if let Some(mut planes) = self.frames.pop() {
            if planes.len() == layout.len() && planes.iter().zip(&layout).all(|(p, &(pw, ph, b))| p.len() == pw * ph * b) {
                return planes;
            }
            planes.clear();
        }
        layout.iter().map(|&(pw, ph, b)| vec![0u8; pw * ph * b]).collect()
    }

    fn recycle(&mut self, v: VideoFrame) {
        let key = (v.width, v.height, v.pix_fmt);
        if self.fmt == Some(key) && self.frames.len() < 8 {
            self.frames.push(v.planes);
        }
    }
}

fn decode_frame_with_pool(d: &[u8], pts: i64, pool: Option<&mut PlanePool>) -> Result<VideoFrame> {
    if d.len() < 28 || &d[4..8] != FRAME_ID {
        return Err(bad("the packet is not a frame (no 'icpf' atom)"));
    }
    let f = &d[8..];
    let h = FrameHeader::parse(f)?;
    let (mbw, mbh) = (h.width.div_ceil(16), h.height.div_ceil(16));
    let pic = &f[h.size..];
    if pic.len() < 8 || (pic[0] >> 3) < 8 || (pic[0] >> 3) as usize > pic.len() {
        return Err(bad("the picture header is truncated"));
    }
    let hdr = (pic[0] >> 3) as usize;
    if be32(pic, 1)? > pic.len() {
        return Err(bad("the picture is larger than the frame"));
    }
    let (lw, lh) = (pic[7] >> 4, pic[7] & 15);
    if lw > 3 || lh != 0 {
        return Err(bad("an unsupported slice size"));
    }
    let list = slices(mbw, mbh);
    let index = hdr;
    if pic.len() < index + 2 * list.len() {
        return Err(bad("the slice table is truncated"));
    }

    // Pre-validate every slice boundary and group by macroblock row for lock-free row parallelism.
    let slices_per_row = list.len() / mbh;
    let mut slice_ranges: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(list.len());
    let mut at = index + 2 * list.len();
    for (i, &(x, y, n)) in list.iter().enumerate() {
        let len = be16(pic, index + 2 * i)?;
        if len < 6 || at + len > pic.len() {
            return Err(bad("a slice runs past the picture"));
        }
        slice_ranges.push((at, at + len, x, y, n));
        at += len;
    }

    let pix_fmt = match (h.c444, h.alpha != 0) {
        (true, false) => PixelFormat::Yuv444p12,
        (false, false) => PixelFormat::Yuv422p10,
        (true, true) => PixelFormat::Yuva444p12,
        (false, true) => PixelFormat::Yuva422p10,
    };
    let layout = pix_fmt.planes(h.width, h.height);
    let mut out = match pool {
        Some(p) => p.take(h.width, h.height, pix_fmt),
        None => layout.iter().map(|&(pw, ph, b)| vec![0u8; pw * ph * b]).collect(),
    };
    if h.alpha != 0 {
        // An alpha slice may be empty; ensure alpha plane starts zeroed when recycled.
        out[3].fill(0);
    }

    let mut ptrs = [0usize; 4];
    let mut dims = [(0usize, 0usize); 4];
    for (p, &(pw, ph, _)) in layout.iter().enumerate() {
        ptrs[p] = out[p].as_mut_ptr() as usize;
        dims[p] = (pw, ph);
    }
    let views = PlaneViews { ptrs, dims };
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let workers = crate::pool::threads().min(mbh).max(1);
    if workers <= 1 || mbh < 4 {
        let mut blocks_buf = [0i16; 32 * 64];
        let mut alpha_buf = [0u16; 8 * 16 * 16];
        for &(s0, s1, x, y, n) in &slice_ranges {
            decode_slice_into(&pic[s0..s1], &h, (x, y, n), views, &mut blocks_buf, &mut alpha_buf, use_avx2)?;
        }
    } else {
        let rows_per_worker = mbh.div_ceil(workers);
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        crate::pool::run(workers, |wid| {
            let r0 = wid * rows_per_worker;
            let r1 = (r0 + rows_per_worker).min(mbh);
            if r0 >= r1 {
                return;
            }
            let mut blocks_buf = [0i16; 32 * 64];
            let mut alpha_buf = [0u16; 8 * 16 * 16];
            for row in r0..r1 {
                let base = row * slices_per_row;
                for &(s0, s1, x, y, n) in &slice_ranges[base..base + slices_per_row] {
                    if let Err(e) = decode_slice_into(&pic[s0..s1], &h, (x, y, n), views, &mut blocks_buf, &mut alpha_buf, use_avx2) {
                        first_err.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert(e);
                        return;
                    }
                }
            }
        });
        if let Some(e) = first_err.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
            return Err(e);
        }
    }

    Ok(VideoFrame { width: h.width as u32, height: h.height as u32, pix_fmt, pts, planes: out })
}

/// Decodes one ProRes frame (the packet, from its `icpf` atom on) to 10-bit 4:2:2 or 12-bit 4:4:4.
pub fn decode_frame(d: &[u8], pts: i64) -> Result<VideoFrame> {
    decode_frame_with_pool(d, pts, None)
}

/// Decodes ProRes packets (one frame each) to video frames.
pub struct ProResDecoder {
    pool: PlanePool,
}

impl ProResDecoder {
    pub fn new() -> Self {
        Self { pool: PlanePool::new() }
    }
}

impl Default for ProResDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for ProResDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        Ok(vec![Frame::Video(decode_frame_with_pool(&packet.data, packet.pts, Some(&mut self.pool))?)])
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            self.pool.recycle(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironav_core::{Encoder, Rational, StreamParams};

    fn psnr(a: &[u8], b: &[u8], peak: f64) -> f64 {
        let se: f64 = a.chunks(2).zip(b.chunks(2)).map(|(x, y)| {
            let (x, y) = (u16::from_le_bytes([x[0], x[1]]) as f64, u16::from_le_bytes([y[0], y[1]]) as f64);
            (x - y) * (x - y)
        }).sum();
        10.0 * (peak * peak * a.len() as f64 / 2.0 / se).log10()
    }

    fn picture(w: u32, h: u32, pix_fmt: PixelFormat) -> VideoFrame {
        let planes = pix_fmt
            .planes(w as usize, h as usize)
            .iter()
            .enumerate()
            .map(|(p, &(pw, ph, _))| {
                let mut v = Vec::new();
                for y in 0..ph {
                    for x in 0..pw {
                        let s = (512.0 + 380.0 * ((x as f64 + 3.0 * p as f64) * 0.19).sin() * ((y as f64) * 0.11).cos() + (x * 7 + y * 3) as f64 % 23.0) as u16;
                        v.extend_from_slice(&(s.min(1023) << if pix_fmt == PixelFormat::Yuv444p12 { 2 } else { 0 }).to_le_bytes());
                    }
                }
                v
            })
            .collect();
        VideoFrame { width: w, height: h, pix_fmt, pts: 0, planes }
    }

    #[test]
    fn a_422_frame_round_trips_above_45_db() {
        let src = picture(130, 74, PixelFormat::Yuv422p10);
        let params = StreamParams::Video { width: 130, height: 74, pix_fmt: PixelFormat::Yuv422p10, frame_rate: Rational::new(25, 1) };
        let mut enc = ProResEncoder::new(&params, Profile::Hq).unwrap();
        let pkt = enc.encode(&Frame::Video(src.clone())).unwrap().remove(0);
        assert_eq!(&pkt.data[4..8], b"icpf");
        let out = decode_frame(&pkt.data, 0).unwrap();
        assert_eq!((out.width, out.height, out.pix_fmt), (130, 74, PixelFormat::Yuv422p10));
        assert_eq!(out.planes.iter().map(Vec::len).collect::<Vec<_>>(), vec![130 * 74 * 2, 65 * 74 * 2, 65 * 74 * 2]);
        for p in 0..3 {
            assert!(psnr(&src.planes[p], &out.planes[p], 1023.0) > 45.0, "plane {p}");
        }
    }

    #[test]
    fn a_444_frame_decodes_at_twelve_bits() {
        let src = picture(64, 48, PixelFormat::Yuv444p12);
        let params = StreamParams::Video { width: 64, height: 48, pix_fmt: PixelFormat::Yuv444p12, frame_rate: Rational::new(25, 1) };
        let mut enc = ProResEncoder::new(&params, Profile::Fourfour).unwrap();
        let pkt = enc.encode(&Frame::Video(src.clone())).unwrap().remove(0);
        let out = decode_frame(&pkt.data, 0).unwrap();
        assert_eq!(out.pix_fmt, PixelFormat::Yuv444p12);
        assert!(psnr(&src.planes[0], &out.planes[0], 4095.0) > 45.0);
    }

    #[test]
    fn fourccs_round_trip() {
        for p in [Profile::Proxy, Profile::Lt, Profile::Standard, Profile::Hq, Profile::Fourfour, Profile::FourfourXq] {
            assert_eq!(Profile::from_fourcc(&p.fourcc()), Some(p));
        }
        assert_eq!(Profile::from_fourcc(b"avc1"), None);
    }
}
