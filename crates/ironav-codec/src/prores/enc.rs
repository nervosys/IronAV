//! The ProRes encoder: a fast separable 8x8 forward DCT (AVX2 vectorized on x86_64), one fixed
//! quantiser per profile, and the entropy coding of FFmpeg's `prores_ks` (the same DC differences
//! and run/level codewords). The frames carry no quantisation matrices, so the decoder uses flat
//! ones, and each coefficient is the orthonormal transform's divided by the quantiser (by four
//! more at 12 bits, whose samples are four times as large as 10-bit ones).

use super::{block_offsets, mb_width, slices, Profile, DC_CB, FIRST_DC_CB, FRAME_ID, LEVEL_CB, RUN_CB, SCAN};
use ironav_core::{Encoder, Error, Frame, Packet, PixelFormat, Result, StreamParams, VideoFrame};
use std::sync::Mutex;

// Orthonormal 8x8 DCT constants: Ck = cos(k * pi / 16) / 2.
const C1: f32 = 0.490_392_64;
const C2: f32 = 0.461_939_77;
const C3: f32 = 0.415_734_8;
const C4: f32 = 0.353_553_38;
const C5: f32 = 0.277_785_12;
const C6: f32 = 0.191_341_72;
const C7: f32 = 0.097_545_16;

pub struct ProResEncoder {
    profile: Profile,
    width: usize,
    height: usize,
    pix_fmt: PixelFormat,
}

impl ProResEncoder {
    /// An encoder for `params`, a video stream of 4:2:2 10-bit (`yuv422p10le`) for the 4:2:2
    /// profiles, or 4:4:4 at 10 or 12 bits for the 4444 ones.
    pub fn new(params: &StreamParams, profile: Profile) -> Result<Self> {
        let StreamParams::Video { width, height, pix_fmt, .. } = *params else {
            return Err(Error::invalid_arg("the ProRes encoder takes a video stream"));
        };
        let takes = if profile.is_444() { &[PixelFormat::Yuv444p10, PixelFormat::Yuv444p12][..] } else { &[PixelFormat::Yuv422p10][..] };
        if !takes.contains(&pix_fmt) {
            return Err(Error::invalid_arg(format!("ProRes {profile:?} takes {}, not {}", takes[0].name(), pix_fmt.name())));
        }
        if width == 0 || height == 0 || width > 65535 || height > 65535 {
            return Err(Error::invalid_arg("ProRes frames are 1 to 65535 pixels on each side"));
        }
        Ok(Self { profile, width: width as usize, height: height as usize, pix_fmt })
    }

    fn encode_frame(&self, v: &VideoFrame) -> Vec<u8> {
        let (w, h) = (self.width, self.height);
        let (mbw, mbh) = (w.div_ceil(16), h.div_ceil(16));
        let c444 = self.profile.is_444();
        let twelve = c444;
        // 10-bit samples of a 4:4:4 profile go up to 12 bits
        let shift = if twelve && self.pix_fmt == PixelFormat::Yuv444p10 { 2u32 } else { 0u32 };
        let layout = self.pix_fmt.planes(w, h);
        let plane_dims: [(usize, usize); 3] = [
            (layout[0].0, layout[0].1),
            (layout[1].0, layout[1].1),
            (layout[2].0, layout[2].1),
        ];

        let list = slices(mbw, mbh);
        let q = self.profile.qscale();
        let (bias, ks) = if twelve { (2048.0f32, 4.0f32) } else { (512.0f32, 1.0f32) };
        let inv_step = 1.0f32 / (ks * q as f32);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let workers = crate::pool::threads().min(list.len()).max(1);
        let chunk_len = list.len().div_ceil(workers);
        let chunks: Vec<Mutex<(Vec<u16>, Vec<u8>)>> = (0..workers).map(|_| Mutex::new((Vec::new(), Vec::new()))).collect();

        crate::pool::run(workers, |wid| {
            let start = wid * chunk_len;
            let end = (start + chunk_len).min(list.len());
            if start >= end {
                return;
            }
            let mut sizes = Vec::with_capacity(end - start);
            let mut bytes = Vec::with_capacity((end - start) * 2048);
            let mut lv = [0i32; 8 * 4 * 64];
            let mut bw = BitWriter::with_capacity(4096);
            let mut pbufs: [Vec<u8>; 3] = [Vec::with_capacity(2048), Vec::with_capacity(1024), Vec::with_capacity(1024)];

            for &(x, y, n) in &list[start..end] {
                for p in 0..3 {
                    let (pw, ph) = plane_dims[p];
                    encode_plane_into(
                        &v.planes[p],
                        pw,
                        ph,
                        p,
                        c444,
                        (x, y),
                        n,
                        shift,
                        bias,
                        inv_step,
                        use_avx2,
                        &mut lv,
                        &mut bw,
                        &mut pbufs[p],
                    );
                }
                let ys = pbufs[0].len() as u16;
                let us = pbufs[1].len() as u16;
                let slice_len = 6 + pbufs[0].len() + pbufs[1].len() + pbufs[2].len();
                sizes.push(slice_len as u16);
                bytes.push(6 << 3);
                bytes.push(q as u8);
                bytes.extend_from_slice(&ys.to_be_bytes());
                bytes.extend_from_slice(&us.to_be_bytes());
                bytes.extend_from_slice(&pbufs[0]);
                bytes.extend_from_slice(&pbufs[1]);
                bytes.extend_from_slice(&pbufs[2]);
            }
            *chunks[wid].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = (sizes, bytes);
        });

        let mut total_slice_bytes = 0usize;
        let parts: Vec<(Vec<u16>, Vec<u8>)> = chunks
            .into_iter()
            .map(|m| {
                let g = m.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
                total_slice_bytes += g.1.len();
                g
            })
            .collect();

        let header_bytes = 4 + 4 + 20 + 8 + 2 * list.len();
        let mut out = Vec::with_capacity(header_bytes + total_slice_bytes);
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(FRAME_ID);
        // frame header: 20 bytes, with no quantisation matrices
        out.extend_from_slice(&20u16.to_be_bytes());
        out.extend_from_slice(&(c444 as u16).to_be_bytes());
        out.extend_from_slice(b"IRON");
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push(if c444 { 0xC0 } else { 0x80 });
        // reserved, colour primaries, transfer and matrix (unspecified), alpha, reserved, matrix flags
        out.extend_from_slice(&[0; 7]);
        // picture header: 8 bytes, the slice table, then the slices
        let pic = out.len();
        out.push(0x40);
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&(list.len() as u16).to_be_bytes());
        out.push(3 << 4);
        for (sizes, _) in &parts {
            for &sz in sizes {
                out.extend_from_slice(&sz.to_be_bytes());
            }
        }
        for (_, bytes) in &parts {
            out.extend_from_slice(bytes);
        }
        let pic_len = (out.len() - pic) as u32;
        out[pic + 1..pic + 5].copy_from_slice(&pic_len.to_be_bytes());
        let len = out.len() as u32;
        out[..4].copy_from_slice(&len.to_be_bytes());
        out
    }
}

/// Encode one plane of a slice of `n` macroblocks at `(mbx, mby)` directly into `dst`.
#[allow(clippy::too_many_arguments)]
fn encode_plane_into(
    plane: &[u8],
    pw: usize,
    ph: usize,
    plane_idx: usize,
    c444: bool,
    (mbx, mby): (usize, usize),
    n: usize,
    shift: u32,
    bias: f32,
    inv_step: f32,
    use_avx2: bool,
    lv: &mut [i32; 8 * 4 * 64],
    bw: &mut BitWriter,
    dst: &mut Vec<u8>,
) {
    let offs = block_offsets(plane_idx, c444);
    let mbw_px = mb_width(plane_idx, c444);
    let nb = n * offs.len();
    let stride_bytes = pw * 2;
    assert!(plane.len() >= ph * stride_bytes);
    let mut blk = [0u16; 64];

    for k in 0..n {
        for (t, &(dx, dy)) in offs.iter().enumerate() {
            let b = (k * offs.len() + t) * 64;
            let (x0, y0) = ((mbx + k) * mbw_px + dx, mby * 16 + dy);
            let out_blk: &mut [i32; 64] = (&mut lv[b..b + 64]).try_into().unwrap();
            let inside = x0 + 8 <= pw && y0 + 8 <= ph;
            if inside {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: AVX2 verified by caller and `x0 + 8 <= pw`, `y0 + 8 <= ph` guarantee
                    // all 8 rows of 16 bytes lie inside `plane`.
                    unsafe {
                        fdct_quant_avx2_direct(
                            plane.as_ptr().add(y0 * stride_bytes + x0 * 2),
                            stride_bytes,
                            shift,
                            bias,
                            inv_step,
                            out_blk,
                        );
                    }
                    continue;
                }
                for r in 0..8 {
                    let row = &plane[(y0 + r) * stride_bytes + x0 * 2..];
                    for c in 0..8 {
                        blk[r * 8 + c] = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]) << shift;
                    }
                }
            } else {
                for r in 0..8 {
                    let yy = (y0 + r).min(ph - 1);
                    let row = &plane[yy * stride_bytes..];
                    for c in 0..8 {
                        let xx = (x0 + c).min(pw - 1);
                        blk[r * 8 + c] = u16::from_le_bytes([row[xx * 2], row[xx * 2 + 1]]) << shift;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: AVX2 verified by caller; `blk` has 64 contiguous u16 samples.
                    unsafe {
                        fdct_quant_avx2_direct(blk.as_ptr().cast::<u8>(), 16, 0, bias, inv_step, out_blk);
                    }
                    continue;
                }
            }
            fdct_quant_scalar(&blk, bias, inv_step, out_blk);
        }
    }

    bw.reset();
    encode_dcs(bw, &lv[..nb * 64], nb);
    encode_acs(bw, &lv[..nb * 64], nb);
    bw.finish_into(dst);
}

#[inline]
fn dct1d_8(x: [f32; 8]) -> [f32; 8] {
    let s0 = x[0] + x[7];
    let s1 = x[1] + x[6];
    let s2 = x[2] + x[5];
    let s3 = x[3] + x[4];
    let d0 = x[0] - x[7];
    let d1 = x[1] - x[6];
    let d2 = x[2] - x[5];
    let d3 = x[3] - x[4];
    let s03 = s0 - s3;
    let s12 = s1 - s2;
    [
        C4 * (s0 + s1 + s2 + s3),
        C1 * d0 + C3 * d1 + C5 * d2 + C7 * d3,
        C2 * s03 + C6 * s12,
        C3 * d0 - C7 * d1 - C1 * d2 - C5 * d3,
        C4 * (s0 - s1 - s2 + s3),
        C5 * d0 - C1 * d1 + C7 * d2 + C3 * d3,
        C6 * s03 - C2 * s12,
        C7 * d0 - C5 * d1 + C3 * d2 - C1 * d3,
    ]
}

fn fdct_quant_scalar(blk: &[u16; 64], bias: f32, inv_step: f32, out: &mut [i32; 64]) {
    let mut tmp = [0f32; 64];
    for r in 0..8 {
        let mut row = [0f32; 8];
        for c in 0..8 {
            row[c] = blk[r * 8 + c] as f32 - bias;
        }
        tmp[r * 8..r * 8 + 8].copy_from_slice(&dct1d_8(row));
    }
    for u in 0..8 {
        let col = [tmp[u], tmp[8 + u], tmp[16 + u], tmp[24 + u], tmp[32 + u], tmp[40 + u], tmp[48 + u], tmp[56 + u]];
        let res = dct1d_8(col);
        for v in 0..8 {
            out[v * 8 + u] = (res[v] * inv_step).round() as i32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_8x8_ps(r: &mut [std::arch::x86_64::__m256; 8]) {
    use std::arch::x86_64::*;
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);

    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

    r[0] = _mm256_permute2f128_ps::<0x20>(s0, s4);
    r[1] = _mm256_permute2f128_ps::<0x20>(s1, s5);
    r[2] = _mm256_permute2f128_ps::<0x20>(s2, s6);
    r[3] = _mm256_permute2f128_ps::<0x20>(s3, s7);
    r[4] = _mm256_permute2f128_ps::<0x31>(s0, s4);
    r[5] = _mm256_permute2f128_ps::<0x31>(s1, s5);
    r[6] = _mm256_permute2f128_ps::<0x31>(s2, s6);
    r[7] = _mm256_permute2f128_ps::<0x31>(s3, s7);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dct1d_8x8_ps(x: [std::arch::x86_64::__m256; 8], scale: f32) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;
    let c1 = _mm256_set1_ps(C1 * scale);
    let c2 = _mm256_set1_ps(C2 * scale);
    let c3 = _mm256_set1_ps(C3 * scale);
    let c4 = _mm256_set1_ps(C4 * scale);
    let c5 = _mm256_set1_ps(C5 * scale);
    let c6 = _mm256_set1_ps(C6 * scale);
    let c7 = _mm256_set1_ps(C7 * scale);

    let s0 = _mm256_add_ps(x[0], x[7]);
    let s1 = _mm256_add_ps(x[1], x[6]);
    let s2 = _mm256_add_ps(x[2], x[5]);
    let s3 = _mm256_add_ps(x[3], x[4]);
    let d0 = _mm256_sub_ps(x[0], x[7]);
    let d1 = _mm256_sub_ps(x[1], x[6]);
    let d2 = _mm256_sub_ps(x[2], x[5]);
    let d3 = _mm256_sub_ps(x[3], x[4]);

    let s03 = _mm256_sub_ps(s0, s3);
    let s12 = _mm256_sub_ps(s1, s2);
    let y0 = _mm256_mul_ps(c4, _mm256_add_ps(_mm256_add_ps(s0, s3), _mm256_add_ps(s1, s2)));
    let y4 = _mm256_mul_ps(c4, _mm256_sub_ps(_mm256_add_ps(s0, s3), _mm256_add_ps(s1, s2)));
    let y2 = _mm256_add_ps(_mm256_mul_ps(c2, s03), _mm256_mul_ps(c6, s12));
    let y6 = _mm256_sub_ps(_mm256_mul_ps(c6, s03), _mm256_mul_ps(c2, s12));

    let y1 = _mm256_add_ps(
        _mm256_add_ps(_mm256_mul_ps(c1, d0), _mm256_mul_ps(c3, d1)),
        _mm256_add_ps(_mm256_mul_ps(c5, d2), _mm256_mul_ps(c7, d3)),
    );
    let y3 = _mm256_sub_ps(
        _mm256_sub_ps(_mm256_mul_ps(c3, d0), _mm256_mul_ps(c7, d1)),
        _mm256_add_ps(_mm256_mul_ps(c1, d2), _mm256_mul_ps(c5, d3)),
    );
    let y5 = _mm256_add_ps(
        _mm256_sub_ps(_mm256_mul_ps(c5, d0), _mm256_mul_ps(c1, d1)),
        _mm256_add_ps(_mm256_mul_ps(c7, d2), _mm256_mul_ps(c3, d3)),
    );
    let y7 = _mm256_add_ps(
        _mm256_sub_ps(_mm256_mul_ps(c7, d0), _mm256_mul_ps(c5, d1)),
        _mm256_sub_ps(_mm256_mul_ps(c3, d2), _mm256_mul_ps(c1, d3)),
    );
    [y0, y1, y2, y3, y4, y5, y6, y7]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fdct_quant_avx2_direct(
    src: *const u8,
    stride_bytes: usize,
    shift: u32,
    bias: f32,
    inv_step: f32,
    out: &mut [i32; 64],
) {
    use std::arch::x86_64::*;

    let vbias = _mm256_set1_ps(bias);
    let mut r = [_mm256_setzero_ps(); 8];
    for i in 0..8 {
        // SAFETY: caller guarantees 8 rows of 16 bytes at `src + i * stride_bytes`.
        let u16s = unsafe { _mm_loadu_si128(src.add(i * stride_bytes).cast()) };
        let mut i32s = _mm256_cvtepu16_epi32(u16s);
        if shift != 0 {
            i32s = _mm256_slli_epi32::<2>(i32s);
        }
        r[i] = _mm256_sub_ps(_mm256_cvtepi32_ps(i32s), vbias);
    }
    // Pass 1: column 1D DCT (8 columns simultaneously), transpose, Pass 2: row 1D DCT + scale, transpose back.
    let mut t = unsafe { dct1d_8x8_ps(r, 1.0) };
    unsafe { transpose_8x8_ps(&mut t) };
    let mut f = unsafe { dct1d_8x8_ps(t, inv_step) };
    unsafe { transpose_8x8_ps(&mut f) };

    let dp = out.as_mut_ptr();
    for i in 0..8 {
        let q = _mm256_cvtps_epi32(_mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(f[i]));
        // SAFETY: `out` holds 64 `i32`s.
        unsafe { _mm256_storeu_si256(dp.add(i * 8).cast(), q) };
    }
}

/// 64-bit buffered MSB-first bit writer.
struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self { out: Vec::with_capacity(cap), acc: 0, n: 0 }
    }

    fn reset(&mut self) {
        self.out.clear();
        self.acc = 0;
        self.n = 0;
    }

    #[inline]
    fn put(&mut self, bits: u32, v: u32) {
        debug_assert!(bits <= 32);
        if bits == 0 {
            return;
        }
        let mask = if bits == 32 { u64::from(u32::MAX) } else { (1u64 << bits) - 1 };
        self.acc = (self.acc << bits) | (u64::from(v) & mask);
        self.n += bits;
        if self.n >= 32 {
            self.n -= 32;
            self.out.extend_from_slice(&((self.acc >> self.n) as u32).to_be_bytes());
            self.acc &= (1u64 << self.n) - 1;
        }
    }

    #[inline]
    fn put_zeros(&mut self, mut zeros: u32) {
        while zeros >= 32 {
            self.put(32, 0);
            zeros -= 32;
        }
        if zeros > 0 {
            self.put(zeros, 0);
        }
    }

    fn finish_into(&mut self, dst: &mut Vec<u8>) {
        if self.n > 0 {
            let pad = (8 - (self.n & 7)) & 7;
            if pad > 0 {
                self.put(pad, 0);
            }
            while self.n > 0 {
                self.n -= 8;
                self.out.push((self.acc >> self.n) as u8);
                self.acc &= (1u64 << self.n) - 1;
            }
        }
        dst.clear();
        dst.extend_from_slice(&self.out);
    }
}

/// The zigzag code of a signed value, as FFmpeg's MAKE_CODE.
#[inline]
fn make_code(x: i32) -> u32 {
    ((x * 2) ^ (x >> 31)) as u32
}

/// A Rice or exp-Golomb codeword of `val` in codebook `cb` (FFmpeg's encode_vlc_codeword).
#[inline]
fn vlc(bw: &mut BitWriter, cb: u8, val: u32) {
    let switch_bits = (cb & 3) as u32 + 1;
    let rice = (cb >> 5) as u32;
    let exp = ((cb >> 2) & 7) as u32;
    let switch_val = switch_bits << rice;
    if val >= switch_val {
        let v = val + (1 << exp) - switch_val;
        let e = 31 - v.leading_zeros();
        let zeros = e - exp + switch_bits;
        let total = zeros + e + 1;
        if total <= 32 {
            bw.put(total, v);
        } else {
            bw.put_zeros(zeros);
            bw.put(e + 1, v);
        }
    } else {
        let e = val >> rice;
        let total = e + 1 + rice;
        if total <= 32 {
            let rem = if rice > 0 { val & ((1 << rice) - 1) } else { 0 };
            bw.put(total, (1u32 << rice) | rem);
        } else {
            bw.put_zeros(e);
            bw.put(1 + rice, (1u32 << rice) | (val & ((1 << rice) - 1)));
        }
    }
}

fn encode_dcs(bw: &mut BitWriter, lv: &[i32], nb: usize) {
    let mut prev = lv[0];
    vlc(bw, FIRST_DC_CB, make_code(prev));
    let (mut sign, mut cb) = (0i32, 5usize);
    for b in 1..nb {
        let cur = lv[b * 64];
        let delta = cur - prev;
        let new_sign = if delta < 0 { -1 } else { 0 };
        let code = make_code((delta ^ sign) - sign);
        vlc(bw, DC_CB[cb], code);
        cb = code.min(6) as usize;
        sign = new_sign;
        prev = cur;
    }
}

fn encode_acs(bw: &mut BitWriter, lv: &[i32], nb: usize) {
    let (mut prev_run, mut prev_level, mut run) = (4usize, 2usize, 0usize);
    for &s in &SCAN[1..] {
        let off = s as usize;
        for b in 0..nb {
            let level = lv[b * 64 + off];
            if level != 0 {
                let abs = level.unsigned_abs();
                vlc(bw, RUN_CB[prev_run], run as u32);
                vlc(bw, LEVEL_CB[prev_level], abs - 1);
                bw.put(1, (level < 0) as u32);
                prev_run = run.min(15);
                prev_level = abs.min(9) as usize;
                run = 0;
            } else {
                run += 1;
            }
        }
    }
}

impl Encoder for ProResEncoder {
    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>> {
        let Frame::Video(v) = frame else {
            return Err(Error::invalid_input("the ProRes encoder received an audio frame"));
        };
        if (v.width as usize, v.height as usize) != (self.width, self.height) || v.pix_fmt != self.pix_fmt {
            return Err(Error::invalid_input(format!(
                "the ProRes encoder was set up for {}x{} {}, and got {}x{} {}",
                self.width,
                self.height,
                self.pix_fmt.name(),
                v.width,
                v.height,
                v.pix_fmt.name()
            )));
        }
        Ok(vec![Packet { stream: 0, pts: v.pts, duration: 1, data: self.encode_frame(v) }])
    }
}
