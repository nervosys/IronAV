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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

pub use crate::options::Profile;

const FRAME_ID: &[u8; 4] = b"icpf";
const FIRST_DC_CB: u8 = 0xB8;
const DC_CB: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
const RUN_CB: [u8; 16] = [0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29, 0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C];
const LEVEL_CB: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];

/// Unique codebooks referenced by `RUN_CB` and `LEVEL_CB` (7 entries -> L1-resident LUTs).
const AC_CBS: [u8; 7] = [0x04, 0x05, 0x06, 0x0A, 0x28, 0x29, 0x4C];
const RUN_CB_IDX: [u8; 16] = [2, 2, 1, 1, 0, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 6];
const LEVEL_CB_IDX: [u8; 10] = [0, 3, 1, 2, 0, 4, 4, 4, 4, 6];

/// Decodes one ProRes codeword from a left-aligned 32-bit peek word at compile time.
/// Returns `(bits, val)` if `bits <= max_bits`, or `(0, 0)` to fall back to `codeword()`.
const fn decode_cb_const(cb: u8, buf: u32, max_bits: u32) -> (u32, u32) {
    let switch = (cb & 3) as i32;
    let rice = (cb >> 5) as u32;
    let exp = ((cb >> 2) & 7) as i32;
    let q = (buf | 1).leading_zeros();
    if q as i32 > switch {
        let bits = exp - switch + 2 * q as i32;
        if bits < 1 || bits > max_bits as i32 {
            return (0, 0);
        }
        let bits = bits as u32;
        let val = (buf >> (32 - bits)).wrapping_sub(1 << exp).wrapping_add(((switch + 1) as u32) << rice);
        (bits, val)
    } else if rice != 0 {
        let bits = q + 1 + rice;
        if bits > max_bits {
            return (0, 0);
        }
        let val = (q << rice) + ((buf >> (32 - bits)) & ((1 << rice) - 1));
        (bits, val)
    } else {
        let bits = q + 1;
        if bits > max_bits {
            return (0, 0);
        }
        (bits, q)
    }
}

/// 8-bit prefix LUT for AC runs (`(val << 4) | bits`, `0` = slow fallback). 7 * 512 B = 3.5 KiB.
const RUN_LUT: [[u16; 256]; 7] = {
    let mut t = [[0u16; 256]; 7];
    let mut c = 0;
    while c < 7 {
        let cb = AC_CBS[c];
        let mut i = 0u32;
        while i < 256 {
            let (bits, val) = decode_cb_const(cb, i << 24, 8);
            if bits != 0 {
                t[c][i as usize] = ((val as u16) << 4) | (bits as u16);
            }
            i += 1;
        }
        c += 1;
    }
    t
};

/// 9-bit fused prefix LUT for AC `level` + 1-bit `sign`!
/// Entry layout: `(skip_bits << 24) | (level << 16) | (signed_coeff as u16 as u32)`, `0` = slow fallback.
/// 7 * 2 KiB = 14 KiB (L1-resident).
const LEVEL_SIGN_LUT: [[u32; 512]; 7] = {
    let mut t = [[0u32; 512]; 7];
    let mut c = 0;
    while c < 7 {
        let cb = AC_CBS[c];
        let mut i = 0u32;
        while i < 512 {
            let (bits, val) = decode_cb_const(cb, i << 23, 8);
            if bits != 0 {
                let level = val + 1;
                if level < 256 {
                    let sign_bit = (i >> (8 - bits)) & 1;
                    let signed = if sign_bit != 0 { -(level as i32) } else { level as i32 } as i16;
                    t[c][i as usize] = ((bits + 1) << 24) | (level << 16) | (signed as u16 as u32);
                }
            }
            i += 1;
        }
        c += 1;
    }
    t
};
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
    ptr: *const u8,
    end: *const u8,
    buf: u64,
    avail: i32,
    _marker: std::marker::PhantomData<&'a [u8]>,
}

impl<'a> Bits<'a> {
    #[inline]
    fn new(d: &'a [u8]) -> Self {
        let ptr = d.as_ptr();
        // SAFETY: `d.len()` stays within the slice allocation.
        let end = unsafe { ptr.add(d.len()) };
        let mut b = Self { ptr, end, buf: 0, avail: 0, _marker: std::marker::PhantomData };
        if d.len() >= 8 {
            // SAFETY: `d.len() >= 8`.
            b.buf = u64::from_be_bytes(unsafe { *(ptr as *const [u8; 8]) });
            b.ptr = unsafe { ptr.add(8) };
            b.avail = 64;
        } else {
            b.refill_tail();
        }
        b
    }

    #[inline(never)]
    fn refill_tail(&mut self) {
        while self.ptr < self.end && self.avail <= 56 {
            // SAFETY: `self.ptr < self.end` and `0 <= 56 - self.avail <= 56`.
            let byte = unsafe { *self.ptr } as u64;
            self.buf |= byte << (56 - self.avail);
            self.avail += 8;
            self.ptr = unsafe { self.ptr.add(1) };
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.avail <= 32 && self.ptr < self.end {
            let rem = self.end as usize - self.ptr as usize;
            if rem >= 4 {
                // SAFETY: `rem >= 4` and `0 <= self.avail <= 32`.
                let w = u32::from_be_bytes(unsafe { *(self.ptr as *const [u8; 4]) }) as u64;
                self.buf |= w << (32 - self.avail);
                self.avail += 32;
                self.ptr = unsafe { self.ptr.add(4) };
            } else {
                self.refill_tail();
            }
        }
    }

    /// Next 32 bits left-aligned in a `u32` without consuming.
    #[inline(always)]
    fn show32(&mut self) -> u32 {
        self.refill();
        (self.buf >> 32) as u32
    }

    /// Next `n` bits (1 to 32) without consuming.
    #[inline(always)]
    fn show(&mut self, n: u32) -> u32 {
        self.refill();
        (self.buf >> (64 - n)) as u32
    }

    #[inline(always)]
    fn skip(&mut self, n: u32) {
        self.buf = if n >= 64 { 0 } else { self.buf << n };
        self.avail -= n as i32;
    }

    #[inline(always)]
    fn left(&self) -> isize {
        self.avail as isize + (self.end as isize - self.ptr as isize) * 8
    }

    #[inline(always)]
    fn bit(&mut self) -> u32 {
        self.refill();
        let b = (self.buf >> 63) as u32;
        self.buf <<= 1;
        self.avail -= 1;
        b
    }

    /// Reads 1 sign bit (`0` or `u32::MAX`) assuming caller already refilled for `<= 31` preceding bits.
    #[inline(always)]
    fn sign_mask_unchecked(&mut self) -> u32 {
        let s = ((self.buf as i64) >> 63) as i32 as u32;
        self.buf <<= 1;
        self.avail -= 1;
        s
    }
}

/// One Rice or exp-Golomb codeword with the codebook `cb` (FFmpeg's DECODE_CODEWORD).
#[inline(always)]
fn codeword(br: &mut Bits, cb: u8) -> Result<u32> {
    let buf = br.show32();
    let switch = (cb & 3) as i32;
    let rice = (cb >> 5) as u32;
    let exp = ((cb >> 2) & 7) as i32;
    let q = (buf | 1).leading_zeros();
    if q as i32 > switch {
        let bits = exp - switch + 2 * q as i32;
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

#[inline(always)]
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
/// Returns a bitmask of which blocks (`0..n <= 32`) received at least one nonzero AC coefficient.
fn decode_acs(br: &mut Bits, blocks: &mut [i16]) -> Result<u32> {
    let n = blocks.len() / 64;
    let log2 = n.ilog2();
    let (mut run, mut level) = (4u32, 2u32);
    let max = 64u32 << log2;
    let mask = n as u32 - 1;
    let mut pos = mask;
    let mut has_ac = 0u32;
    let bp = blocks.as_mut_ptr();
    loop {
        if (br.end as usize - br.ptr as usize) < 4 {
            let left = br.left();
            if left <= 0 || (left < 32 && br.show(left as u32) == 0) {
                break;
            }
        }
        br.refill();
        let r_idx = RUN_CB_IDX[run.min(15) as usize] as usize;
        // SAFETY: `r_idx < 7` and `(br.buf >> 56) < 256`.
        let re = unsafe { *RUN_LUT.get_unchecked(r_idx).get_unchecked((br.buf >> 56) as usize) };
        if re != 0 {
            run = (re >> 4) as u32;
            br.skip((re & 0xF) as u32);
        } else {
            run = codeword(br, RUN_CB[run.min(15) as usize])?;
        }
        pos = pos.wrapping_add(run).wrapping_add(1);
        if pos >= max {
            return Err(bad("an AC run runs past its slice"));
        }
        br.refill();
        let l_idx = LEVEL_CB_IDX[level.min(9) as usize] as usize;
        // SAFETY: `l_idx < 7` and `(br.buf >> 55) < 512`.
        let le = unsafe { *LEVEL_SIGN_LUT.get_unchecked(l_idx).get_unchecked((br.buf >> 55) as usize) };
        let v = if le != 0 {
            level = (le >> 16) & 0xFF;
            br.skip(le >> 24);
            le as i16
        } else {
            level = codeword(br, LEVEL_CB[level.min(9) as usize])?.wrapping_add(1);
            // `codeword` called `show32` (so `avail >= 32` or `ptr == end`) and consumed `<= 31` bits,
            // leaving at least 1 valid bit in `br.buf` for the sign bit without another refill.
            let sign = br.sign_mask_unchecked();
            (level ^ sign).wrapping_sub(sign) as i16
        };
        let blk = (pos & mask) as usize;
        let scan_idx = (pos >> log2) as usize;
        has_ac |= 1u32 << blk;
        // SAFETY: `pos < max == 64 << log2` -> `scan_idx < 64`, `blk < n`, so `(blk << 6) | SCAN[scan_idx] < n * 64 == blocks.len()`.
        unsafe {
            *bp.add((blk << 6) | (*SCAN.get_unchecked(scan_idx) as usize)) = v;
        }
    }
    Ok(has_ac)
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

fn decode_coeffs(d: &[u8], blocks: &mut [i16]) -> Result<u32> {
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
fn scaled(m: &[u8; 64], q: i32, use_avx2: bool) -> [i16; 64] {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        #[target_feature(enable = "avx2")]
        unsafe fn scaled_avx2(m: &[u8; 64], q: i16) -> [i16; 64] {
            use std::arch::x86_64::*;
            let vq = _mm256_set1_epi16(q);
            let mut out = [0i16; 64];
            let mp = m.as_ptr();
            let op = out.as_mut_ptr();
            for i in 0..4 {
                let v = _mm256_cvtepu8_epi16(_mm_loadu_si128(mp.add(i * 16).cast()));
                _mm256_storeu_si256(op.add(i * 16).cast(), _mm256_mullo_epi16(v, vq));
            }
            out
        }
        // SAFETY: caller checked AVX2.
        return unsafe { scaled_avx2(m, q as i16) };
    }
    let _ = use_avx2;
    std::array::from_fn(|i| (m[i] as i32 * q) as i16)
}

/// Write inverse-transformed blocks directly into a plane's little-endian `u16` byte buffer,
/// clearing any block with AC coefficients (`has_ac` bit set) immediately while L1-hot.
/// `plane_ptr` points to the start of the plane (`pw * ph * 2` bytes).
#[allow(clippy::too_many_arguments)]
unsafe fn put_blocks_direct(
    blocks: &mut [i16],
    has_ac: u32,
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
    let n_mbs = blocks.len() / (64 * per);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && !twelve && (mb.0 + n_mbs) * mbw_px <= pw && (mb.1 + 1) * 16 <= ph {
        let is_luma = per == 4;
        // SAFETY: AVX2 checked, interior bounds checked, `blocks.len() == n_mbs * per * 64`.
        let dst_base = unsafe { plane_ptr.add((mb.1 * 16) * stride_bytes + (mb.0 * mbw_px) * 2) };
        unsafe { idct::put_slice_interior_10_avx2(blocks, has_ac, n_mbs, is_luma, qm, dst_base, stride_bytes) };
        return;
    }
    for k in 0..n_mbs {
        for (t, &(dx, dy)) in offs.iter().enumerate() {
            let blk_i = k * per + t;
            let b = blk_i * 64;
            let block: &mut [i16; 64] = (&mut blocks[b..b + 64]).try_into().unwrap();
            let block_has_ac = (has_ac & (1u32 << blk_i)) != 0;
            let (x, y) = ((mb.0 + k) * mbw_px + dx, mb.1 * 16 + dy);
            if x < pw && y < ph {
                if x + 8 <= pw && y + 8 <= ph {
                    // SAFETY: `x + 8 <= pw` and `y + 8 <= ph`, and each macroblock row writes disjoint rows.
                    let dst = unsafe { plane_ptr.add(y * stride_bytes + x * 2) };
                    if block_has_ac {
                        unsafe { idct::put_le_bytes(block, qm, twelve, dst, stride_bytes, use_avx2) };
                    } else {
                        unsafe { idct::put_dc_le_bytes(block[0], qm[0], twelve, dst, stride_bytes, use_avx2) };
                    }
                } else if !block_has_ac {
                    let le = idct::dc_sample(block[0], qm[0], twelve).to_le_bytes();
                    let rw = (pw - x).min(8);
                    let rh = (ph - y).min(8);
                    for ry in 0..rh {
                        let dst_row = unsafe { plane_ptr.add((y + ry) * stride_bytes + x * 2) };
                        for rx in 0..rw {
                            unsafe {
                                *dst_row.add(rx * 2) = le[0];
                                *dst_row.add(rx * 2 + 1) = le[1];
                            }
                        }
                    }
                } else {
                    let mut edge = [0u16; 64];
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
            if block_has_ac {
                idct::clear_block(block, use_avx2);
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

/// Per-worker scratch and cached quantisation matrices for ProRes slice decoding.
struct SliceScratch {
    blocks: [i16; 32 * 64],
    alpha: [u16; 8 * 16 * 16],
    last_q: i32,
    ql: [i16; 64],
    qc: [i16; 64],
}

impl SliceScratch {
    fn new() -> Self {
        Self { blocks: [0; 32 * 64], alpha: [0; 8 * 16 * 16], last_q: -1, ql: [0; 64], qc: [0; 64] }
    }
}

std::thread_local! {
    static PRORES_SCRATCH: std::cell::RefCell<Option<Box<SliceScratch>>> = const { std::cell::RefCell::new(None) };
}

#[allow(clippy::too_many_arguments)]
fn decode_slice_into(
    d: &[u8],
    h: &FrameHeader,
    (x, y, n): (usize, usize, usize),
    views: PlaneViews,
    scratch: &mut SliceScratch,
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
    if q != scratch.last_q {
        scratch.ql = scaled(&h.luma, q, use_avx2);
        scratch.qc = scaled(&h.chroma, q, use_avx2);
        scratch.last_q = q;
    }

    let luma_len = n * 4 * 64;
    let luma_ac = decode_coeffs(yb, &mut scratch.blocks[..luma_len])?;
    // SAFETY: macroblock rows `(y)` write strictly disjoint `[y*16 .. (y+1)*16)` row ranges.
    // `put_blocks_direct` clears every block whose bit in `luma_ac` is set, keeping all AC slots 0.
    unsafe {
        put_blocks_direct(&mut scratch.blocks[..luma_len], luma_ac, &LUMA_BLOCKS, &scratch.ql, h.c444, views.ptrs[0] as *mut u8, views.dims[0].0, views.dims[0].1, (x, y), 16, use_avx2);
    }

    let per = block_offsets(1, h.c444).len();
    let chroma_len = n * per * 64;
    for (p, data) in [(1usize, ub), (2usize, vb)] {
        let chroma_ac = if !data.is_empty() {
            decode_coeffs(data, &mut scratch.blocks[..chroma_len])?
        } else {
            for b in 0..n * per {
                scratch.blocks[b * 64] = 0;
            }
            0
        };
        // SAFETY: macroblock rows `(y)` write strictly disjoint `[y*16 .. (y+1)*16)` row ranges.
        unsafe {
            put_blocks_direct(
                &mut scratch.blocks[..chroma_len],
                chroma_ac,
                block_offsets(p, h.c444),
                &scratch.qc,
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
        scratch.alpha[..a_len].fill(0);
        unpack_alpha(ab, &mut scratch.alpha[..a_len], if h.alpha == 2 { 16 } else { 8 }, if h.c444 { 12 } else { 10 });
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
                let src_row = &scratch.alpha[row * n * 16..row * n * 16 + copy_w];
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
    cap: usize,
}

impl PlanePool {
    fn new(cap: usize) -> Self {
        Self { fmt: None, frames: Vec::new(), cap }
    }

    #[allow(clippy::uninit_vec)]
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
        layout
            .iter()
            .map(|&(pw, ph, b)| {
                let len = pw * ph * b;
                let mut v = Vec::with_capacity(len);
                // SAFETY: `decode_frame_inner` overwrites every sample in planes 0..3 before
                // returning `Ok(VideoFrame)` (and explicitly zeroes plane 3 when alpha is present).
                unsafe { v.set_len(len) };
                v
            })
            .collect()
    }

    fn recycle(&mut self, v: VideoFrame) {
        let key = (v.width, v.height, v.pix_fmt);
        if self.fmt == Some(key) && self.frames.len() < self.cap {
            self.frames.push(v.planes);
        }
    }
}

/// Pre-validated picture header offsets parsed synchronously before dispatching work.
fn parse_picture_header(d: &[u8]) -> Result<(FrameHeader, usize, usize, usize, usize)> {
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
    let pic_off = 8 + h.size;
    Ok((h, mbw, mbh, pic_off, hdr))
}

/// Computes the `(x, n)` slice layout of a single macroblock row into a caller buffer, returning
/// the filled slice count (zero heap allocation for all widths up to 16K).
fn fill_row_slice_layout(mbw: usize, buf: &mut [(usize, usize)]) -> usize {
    let mut count = 0;
    let mut x = 0;
    while x < mbw {
        let mut n = 8;
        while mbw - x < n {
            n >>= 1;
        }
        buf[count] = (x, n);
        count += 1;
        x += n;
    }
    count
}

fn decode_frame_with_header(d: &[u8], parsed: (FrameHeader, usize, usize, usize, usize), pts: i64, pool: Option<&Mutex<PlanePool>>, row_parallel: bool) -> Result<VideoFrame> {
    let (h, mbw, mbh, pic_off, hdr) = parsed;
    let pic = &d[pic_off..];
    let mut row_layout_stack = [(0usize, 0usize); 256];
    let mut row_layout_vec = Vec::new();
    let row_layout: &[(usize, usize)] = if mbw.div_ceil(8) + 4 <= row_layout_stack.len() {
        let n = fill_row_slice_layout(mbw, &mut row_layout_stack);
        &row_layout_stack[..n]
    } else {
        row_layout_vec.resize(mbw.div_ceil(8) + 4, (0, 0));
        let n = fill_row_slice_layout(mbw, &mut row_layout_vec);
        &row_layout_vec[..n]
    };
    let slices_per_row = row_layout.len();
    let total_slices = slices_per_row * mbh;
    let index = hdr;
    if pic.len() < index + 2 * total_slices {
        return Err(bad("the slice table is truncated"));
    }

    let pix_fmt = match (h.c444, h.alpha != 0) {
        (true, false) => PixelFormat::Yuv444p12,
        (false, false) => PixelFormat::Yuv422p10,
        (true, true) => PixelFormat::Yuva444p12,
        (false, true) => PixelFormat::Yuva422p10,
    };
    let layout = pix_fmt.planes(h.width, h.height);
    let mut out = match pool {
        Some(p) => p.lock().unwrap_or_else(PoisonError::into_inner).take(h.width, h.height, pix_fmt),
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

    let workers = if row_parallel { crate::pool::threads().min(mbh).max(1) } else { 1 };
    if workers <= 1 || mbh < 4 {
        let mut at = index + 2 * total_slices;
        PRORES_SCRATCH.with(|cell| -> Result<()> {
            let mut opt = cell.borrow_mut();
            let scratch = opt.get_or_insert_with(|| Box::new(SliceScratch::new()));
            scratch.last_q = -1;
            let mut idx = 0usize;
            for y in 0..mbh {
                for &(x, n) in row_layout {
                    let len = be16(pic, index + 2 * idx)?;
                    if len < 6 || at + len > pic.len() {
                        return Err(bad("a slice runs past the picture"));
                    }
                    decode_slice_into(&pic[at..at + len], &h, (x, y, n), views, scratch, use_avx2)?;
                    at += len;
                    idx += 1;
                }
            }
            Ok(())
        })?;
    } else {
        // Pre-scan per-row byte start offsets on the stack (zero heap alloc up to 512 MB rows / 8K).
        let mut row_starts_stack = [0usize; 512];
        let mut row_starts_vec = Vec::new();
        let row_starts: &mut [usize] = if mbh <= row_starts_stack.len() {
            &mut row_starts_stack[..mbh]
        } else {
            row_starts_vec.resize(mbh, 0);
            &mut row_starts_vec[..mbh]
        };
        let mut at = index + 2 * total_slices;
        let mut idx = 0usize;
        for row_start in row_starts.iter_mut() {
            *row_start = at;
            for _ in 0..slices_per_row {
                let len = be16(pic, index + 2 * idx)?;
                if len < 6 || at + len > pic.len() {
                    return Err(bad("a slice runs past the picture"));
                }
                at += len;
                idx += 1;
            }
        }
        let row_starts: &[usize] = row_starts;
        let next_row = AtomicUsize::new(0);
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        crate::pool::run(workers, |_| {
            PRORES_SCRATCH.with(|cell| {
                let mut opt = cell.borrow_mut();
                let scratch = opt.get_or_insert_with(|| Box::new(SliceScratch::new()));
                scratch.last_q = -1;
                loop {
                    let y = next_row.fetch_add(1, Ordering::Relaxed);
                    if y >= mbh {
                        break;
                    }
                    let mut s_at = row_starts[y];
                    let base_idx = y * slices_per_row;
                    for (s, &(x, n)) in row_layout.iter().enumerate() {
                        let off = index + 2 * (base_idx + s);
                        let len = u16::from_be_bytes([pic[off], pic[off + 1]]) as usize;
                        if let Err(e) = decode_slice_into(&pic[s_at..s_at + len], &h, (x, y, n), views, scratch, use_avx2) {
                            first_err.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
                            return;
                        }
                        s_at += len;
                    }
                }
            });
        });
        if let Some(e) = first_err.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(e);
        }
    }

    Ok(VideoFrame { width: h.width as u32, height: h.height as u32, pix_fmt, pts, planes: out })
}

fn decode_frame_inner(d: &[u8], pts: i64, pool: Option<&Mutex<PlanePool>>, row_parallel: bool) -> Result<VideoFrame> {
    let parsed = parse_picture_header(d)?;
    decode_frame_with_header(d, parsed, pts, pool, row_parallel)
}

/// Decodes one ProRes frame (the packet, from its `icpf` atom on) to 10-bit 4:2:2 or 12-bit 4:4:4.
pub fn decode_frame(d: &[u8], pts: i64) -> Result<VideoFrame> {
    decode_frame_inner(d, pts, None, true)
}

/// Decodes ProRes packets (one frame each) to video frames using zero-copy row-parallel decoding
/// across the persistent codec thread pool (matching `FF_THREAD_SLICE` with 1-frame memory footprint
/// and instant first-frame latency).
pub struct ProResDecoder {
    pool: Mutex<PlanePool>,
}

impl ProResDecoder {
    pub fn new() -> Self {
        Self { pool: Mutex::new(PlanePool::new(4)) }
    }

    /// Synchronous low-delay decoder: outputs each picture on the call that receives its packet.
    pub fn low_delay() -> Self {
        Self::new()
    }
}

impl Default for ProResDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for ProResDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        Ok(vec![Frame::Video(decode_frame_inner(&packet.data, packet.pts, Some(&self.pool), true)?)])
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        Ok(Vec::new())
    }

    fn reset(&mut self) -> bool {
        true
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            self.pool.lock().unwrap_or_else(PoisonError::into_inner).recycle(v);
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
