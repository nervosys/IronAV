//! Turning a decoded picture into something a screen, a terminal or an agent can use.

use crate::color::{Colorimetry, ToneMap, YuvToRgb};
use ironav_codec::resize_frame;
use ironav_core::{ColorInfo, Decoder, Error, ErrorCode, Frame, HdrMetadata, PixelFormat, Result, SharedVideoFrame, VideoFrame, VideoRgbOutput};
use std::borrow::Cow;
#[cfg(target_arch = "x86_64")]
use std::mem::MaybeUninit;

/// RGB24 pixels of `v`, resized to fit inside `max_w` x `max_h` (aspect kept) when given.
/// Returns `(width, height, rgb)`. Uses BT.709 for HD pictures and BT.601 below, limited range.
///
/// The conversion is integer fixed point (Q16) over row slices, with the chroma terms worked out
/// once per chroma sample; it matches [`rgb_frame_reference`] to within 1 per channel.
pub fn rgb_frame(v: &VideoFrame, max_w: Option<u32>, max_h: Option<u32>) -> (u32, u32, Vec<u8>) {
    rgb_frame_with(v, None, None, max_w, max_h)
}

/// Tell the decoder that the caller consumes RGB24 with the snapshot colour conversion.
pub fn request_rgb_output(decoder: &mut dyn Decoder, max_side: u32, container_color: Option<ColorInfo>) {
    decoder.set_video_rgb_output(VideoRgbOutput {
        max_side,
        container_color,
        coefficients: |height, info| {
            let c = Colorimetry::for_video(height, 8, info, None);
            if c.is_hdr() || c.full_range {
                return None;
            }
            let Fixed { y, rv, gu, gv, bu } = Fixed::new(c);
            Some([y, rv, gu, gv, bu])
        },
    });
}

/// As [`rgb_frame_with`], using the decoded allocation when it already contains the final RGB.
pub fn into_rgb_frame_with(v: VideoFrame, info: Option<ColorInfo>, hdr: Option<HdrMetadata>, max_w: Option<u32>, max_h: Option<u32>) -> (u32, u32, Vec<u8>) {
    let (w, h) = (v.width, v.height);
    if rgb_in_place(&v, max_w, max_h) {
        let mut rgb = v.planes.into_iter().next().expect("RGB24 plane");
        let bytes = w as usize * h as usize * 3;
        assert!(rgb.len() >= bytes, "incomplete RGB24 plane");
        rgb.truncate(bytes);
        return (w, h, rgb);
    }
    rgb_frame_with(&v, info, hdr, max_w, max_h)
}

/// As [`into_rgb_frame_with`], then hands the frame to `decoder` (`Decoder::recycle`) when the RGB did
/// not take its allocation, so that a later picture can be decoded into its buffers.
pub fn into_rgb_frame_recycling(v: VideoFrame, decoder: &mut dyn Decoder, info: Option<ColorInfo>, hdr: Option<HdrMetadata>, max_w: Option<u32>, max_h: Option<u32>) -> (u32, u32, Vec<u8>) {
    if rgb_in_place(&v, max_w, max_h) {
        return into_rgb_frame_with(v, info, hdr, max_w, max_h);
    }
    let rgb = rgb_frame_with(&v, info, hdr, max_w, max_h);
    decoder.recycle(Frame::Video(v));
    rgb
}

/// [`rgb_frame_with`] for a frame whose planes may be shared with its decoder, at full size: 4:2:0
/// and 4:2:2 SDR pictures (8-bit, or 10-bit a multiple of 16 wide) are converted where they are,
/// others from a copy.
pub fn rgb_shared_frame_with(v: &SharedVideoFrame, info: Option<ColorInfo>, hdr: Option<HdrMetadata>) -> (u32, u32, Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    let (w, h) = (v.width as usize, v.height as usize);
    #[cfg(target_arch = "x86_64")]
    let main10 = matches!(v.pix_fmt, PixelFormat::Yuv420p10 | PixelFormat::Yuv422p10) && w.is_multiple_of(16);
    #[cfg(target_arch = "x86_64")]
    if (main10 || matches!(v.pix_fmt, PixelFormat::Yuv420p | PixelFormat::Yuv422p)) && w >= 16 && v.plane_count() == 3 && is_x86_feature_detected!("avx2") {
        let c = Colorimetry::for_video(v.height, v.pix_fmt.bit_depth(), info, hdr);
        if !c.is_hdr() && !c.full_range {
            let k = Fixed::new(Colorimetry { bits: 8, ..c });
            let len = w * h * 3;
            let mut out = Vec::with_capacity(len);
            let planes = [v.plane(0), v.plane(1), v.plane(2)];
            let out_uninit = &mut out.spare_capacity_mut()[..len];
            // SAFETY: AVX2 is present, 10-bit rows are whole 16-pixel blocks, and convert_42x
            // initializes all `len` bytes (including any tail columns).
            unsafe {
                match v.pix_fmt {
                    PixelFormat::Yuv420p => avx2::convert_42x::<false, true>((w, h), planes, &k, out_uninit),
                    PixelFormat::Yuv422p => avx2::convert_42x::<false, false>((w, h), planes, &k, out_uninit),
                    PixelFormat::Yuv420p10 => avx2::convert_42x::<true, true>((w, h), planes, &k, out_uninit),
                    _ => avx2::convert_42x::<true, false>((w, h), planes, &k, out_uninit),
                }
                out.set_len(len);
            }
            return (v.width, v.height, out);
        }
    }
    rgb_frame_with(&v.clone().into_video_frame(), info, hdr, None, None)
}

/// Whether `v` already holds the RGB24 picture wanted, so that its plane can be the result.
fn rgb_in_place(v: &VideoFrame, max_w: Option<u32>, max_h: Option<u32>) -> bool {
    v.pix_fmt == PixelFormat::Rgb24 && v.width != 0 && v.height != 0 && fit(v.width, v.height, max_w, max_h).is_none()
}

/// [`rgb_frame`] with the decoder's colour description: the signalled matrix and range are used,
/// and PQ or HLG pictures are tone mapped to SDR BT.709 (see [`ToneMap`]) in f32 at their full bit
/// depth, from the peak the HDR metadata gives (1000 nits without it). With `None`, or SDR
/// limited-range info, the result is exactly [`rgb_frame`]'s.
pub fn rgb_frame_with(v: &VideoFrame, info: Option<ColorInfo>, hdr: Option<HdrMetadata>, max_w: Option<u32>, max_h: Option<u32>) -> (u32, u32, Vec<u8>) {
    if v.pix_fmt.has_alpha() {
        // the picture shown is the colour alone
        return rgb_frame_with(&without_alpha(v), info, hdr, max_w, max_h);
    }
    let mut src: Cow<VideoFrame> = Cow::Borrowed(v);
    if let Some((w, h)) = fit(v.width, v.height, max_w, max_h) {
        let mut scaled = resize_frame(v, w, h);
        scaled.pts = v.pts;
        src = Cow::Owned(scaled);
    }
    let c = Colorimetry::with_hdr(v, info, hdr);
    // HDR, and full-range pictures (the fixed-point path assumes studio range), take the f32 path.
    let planar = !matches!(src.pix_fmt, PixelFormat::Rgb24 | PixelFormat::Gray8);
    if planar && (c.is_hdr() || c.full_range) {
        let mut out = vec![0u8; src.width as usize * src.height as usize * 3];
        convert_f32(&src, c, &mut out);
        return (src.width, src.height, out);
    }
    let (w, h) = (src.width as usize, src.height as usize);
    let k = Fixed::new(Colorimetry { bits: 8, ..c });
    #[cfg(target_arch = "x86_64")]
    if matches!(src.pix_fmt, PixelFormat::Yuv420p10 | PixelFormat::Yuv422p10) && w >= 16 && w.is_multiple_of(16) && is_x86_feature_detected!("avx2") {
        let len = w * h * 3;
        let mut out = Vec::with_capacity(len);
        // SAFETY: AVX2 is present, whole 16-pixel blocks cover each row, and convert_42x initializes all `len` bytes.
        unsafe {
            if src.pix_fmt == PixelFormat::Yuv420p10 {
                avx2::convert_42x::<true, true>((w, h), [&src.planes[0][..], &src.planes[1], &src.planes[2]], &k, &mut out.spare_capacity_mut()[..len]);
            } else {
                avx2::convert_42x::<true, false>((w, h), [&src.planes[0][..], &src.planes[1], &src.planes[2]], &k, &mut out.spare_capacity_mut()[..len]);
            }
            out.set_len(len);
        }
        return (src.width, src.height, out);
    }
    // High-bit-depth pictures are narrowed to 8 bits first; a screen shows 8 bits anyway.
    if src.pix_fmt.bit_depth() > 8 {
        src = Cow::Owned(match src {
            Cow::Borrowed(v) => ironav_codec::convert_pixel_format_ref(v, PixelFormat::Yuv420p, ironav_codec::Matrix::Bt709),
            Cow::Owned(v) => ironav_codec::convert_pixel_format(v, PixelFormat::Yuv420p, ironav_codec::Matrix::Bt709),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(src.pix_fmt, PixelFormat::Yuv420p | PixelFormat::Yuv422p) && w >= 16 && is_x86_feature_detected!("avx2") {
        let len = w * h * 3;
        let mut out = Vec::with_capacity(len);
        // SAFETY: AVX2 is present and convert_42x initializes all `len` bytes (including any tail columns).
        unsafe {
            if src.pix_fmt == PixelFormat::Yuv420p {
                avx2::convert_42x::<false, true>((w, h), [&src.planes[0][..], &src.planes[1], &src.planes[2]], &k, &mut out.spare_capacity_mut()[..len]);
            } else {
                avx2::convert_42x::<false, false>((w, h), [&src.planes[0][..], &src.planes[1], &src.planes[2]], &k, &mut out.spare_capacity_mut()[..len]);
            }
            out.set_len(len);
        }
        return (w as u32, h as u32, out);
    }
    let mut out = vec![0u8; w * h * 3];
    convert_8bit(&src, &k, &mut out);
    (w as u32, h as u32, out)
}

/// Float conversion at the picture's own bit depth, with tone mapping for PQ and HLG. For snapshots
/// and the CPU fallback; the shader does the same per pixel.
fn convert_f32(src: &VideoFrame, c: Colorimetry, out: &mut [u8]) {
    let (w, h) = (src.width as usize, src.height as usize);
    if w == 0 || h == 0 {
        return;
    }
    let layout = src.pix_fmt.planes(w, h);
    let (cw, ch) = (layout[1].0, layout[1].1);
    let (sx, sy) = (if cw < w { 2 } else { 1 }, if ch < h { 2 } else { 1 });
    let k = YuvToRgb::new(c);
    let tone = c.is_hdr().then(|| ToneMap::new(c));
    let top = ((1u32 << c.bits.clamp(8, 16)) - 1) as f32;
    let sample = |plane: usize, i: usize| -> f32 {
        let p = &src.planes[plane];
        let s = if layout[plane].2 == 2 { u16::from_le_bytes([p[2 * i], p[2 * i + 1]]) } else { u16::from(p[i]) };
        f32::from(s) / top
    };
    for (y, orow) in out.chunks_exact_mut(w * 3).enumerate() {
        for (x, o) in orow.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let ci = (y / sy) * cw + x / sx;
            let mut rgb = k.apply(sample(0, y * w + x), sample(1, ci), sample(2, ci)).map(|v| v.clamp(0.0, 1.0));
            if let Some(t) = &tone {
                rgb = t.apply(rgb);
            }
            *o = rgb.map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
}

/// The YUV to RGB matrix as Q16 integers over raw 8-bit sample differences.
struct Fixed {
    y: i32,
    rv: i32,
    gu: i32,
    gv: i32,
    bu: i32,
}

const Q: i32 = 16;
const HALF: i32 = 1 << (Q - 1);

impl Fixed {
    fn new(c: Colorimetry) -> Self {
        let m = YuvToRgb::new(c).m;
        let q = |x: f32| (f64::from(x) * f64::from(1 << Q)).round() as i32;
        Self { y: q(m[0][0]), rv: q(m[0][2]), gu: q(m[1][1]), gv: q(m[1][2]), bu: q(m[2][1]) }
    }
}

#[inline(always)]
fn clamp8(v: i32) -> u8 {
    (v >> Q).clamp(0, 255) as u8
}

/// Write one pixel from its luma and the chroma terms (already multiplied out).
#[inline(always)]
fn put(o: &mut [u8], k: &Fixed, y: u8, rv: i32, g: i32, bu: i32) {
    let yy = k.y * (i32::from(y) - 16) + HALF;
    o[0] = clamp8(yy + rv);
    o[1] = clamp8(yy + g);
    o[2] = clamp8(yy + bu);
}

fn convert_pairs(k: &Fixed, y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
    for ((o, ys), (&u, &v)) in out.chunks_mut(6).zip(y.chunks(2)).zip(u.iter().zip(v)) {
        let (cb, cr) = (i32::from(u) - 128, i32::from(v) - 128);
        let (rv, g, bu) = (k.rv * cr, k.gu * cb + k.gv * cr, k.bu * cb);
        for (op, &yv) in o.as_chunks_mut::<3>().0.iter_mut().zip(ys) {
            put(op, k, yv, rv, g, bu);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn convert_pairs_uninit(k: &Fixed, y: &[u8], u: &[u8], v: &[u8], out: &mut [MaybeUninit<u8>]) {
    for ((o, ys), (&u, &v)) in out.chunks_mut(6).zip(y.chunks(2)).zip(u.iter().zip(v)) {
        let (cb, cr) = (i32::from(u) - 128, i32::from(v) - 128);
        let (rv, g, bu) = (k.rv * cr, k.gu * cb + k.gv * cr, k.bu * cb);
        for (op, &yv) in o.as_chunks_mut::<3>().0.iter_mut().zip(ys) {
            let yy = k.y * (i32::from(yv) - 16) + HALF;
            op[0].write(clamp8(yy + rv));
            op[1].write(clamp8(yy + g));
            op[2].write(clamp8(yy + bu));
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Fixed, HALF, Q, convert_pairs_uninit};
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    // Three 16-byte chunks of RGB24 span 16 pixels. Each mask selects one channel's
    // contributions to a chunk, with the other byte positions zeroed by PSHUFB.
    const fn rgb_masks() -> [[[i8; 16]; 3]; 3] {
        let mut masks = [[[-1; 16]; 3]; 3];
        let mut byte = 0;
        while byte < 48 {
            masks[byte / 16][byte % 3][byte % 16] = (byte / 3) as i8;
            byte += 1;
        }
        masks
    }

    const MASKS_128: [[[i8; 16]; 3]; 3] = rgb_masks();

    struct Consts {
        c128: __m256i,
        ky: __m256i,
        ky_bias: __m256i,
        krv: __m256i,
        kgu: __m256i,
        kgv: __m256i,
        kbu: __m256i,
        two256: __m256i,
        v255_256: __m256i,
    }

    impl Consts {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn new(k: &Fixed) -> Self {
            Self {
                c128: _mm256_set1_epi32(128),
                ky: _mm256_set1_epi32(k.y),
                ky_bias: _mm256_set1_epi32(HALF.wrapping_sub(k.y.wrapping_mul(16))),
                krv: _mm256_set1_epi32(k.rv),
                kgu: _mm256_set1_epi32(k.gu),
                kgv: _mm256_set1_epi32(k.gv),
                kbu: _mm256_set1_epi32(k.bu),
                two256: _mm256_set1_epi16(2),
                v255_256: _mm256_set1_epi16(255),
            }
        }
    }

    /// Loads 8 chroma pairs (`u`, `v`) and returns `[rv8, g8, bu8]` as 8x `i32` vectors.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn chroma_terms<const MAIN10: bool>(c: &Consts, up: *const u8, vp: *const u8) -> [__m256i; 3] {
        // SAFETY: callers verify `up` and `vp` cover 8 samples (`8 * sample_bytes` bytes).
        let (cb, cr) = unsafe {
            if MAIN10 {
                let two = _mm256_castsi256_si128(c.two256);
                let v255 = _mm256_castsi256_si128(c.v255_256);
                let u = _mm_min_epu16(_mm_srli_epi16::<2>(_mm_adds_epu16(_mm_loadu_si128(up.cast()), two)), v255);
                let v = _mm_min_epu16(_mm_srli_epi16::<2>(_mm_adds_epu16(_mm_loadu_si128(vp.cast()), two)), v255);
                (_mm256_sub_epi32(_mm256_cvtepu16_epi32(u), c.c128), _mm256_sub_epi32(_mm256_cvtepu16_epi32(v), c.c128))
            } else {
                (
                    _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(up.cast())), c.c128),
                    _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(vp.cast())), c.c128),
                )
            }
        };
        let rv8 = _mm256_mullo_epi32(cr, c.krv);
        let g8 = _mm256_add_epi32(_mm256_mullo_epi32(cb, c.kgu), _mm256_mullo_epi32(cr, c.kgv));
        let bu8 = _mm256_mullo_epi32(cb, c.kbu);
        [rv8, g8, bu8]
    }

    /// Loads 16 luma samples and returns `(ya, yb)` scaled as `y * k.y + (HALF - 16 * k.y)`
    /// in the `[0..4 | 8..12]` / `[4..8 | 12..16]` layout matching `unpacklo`/`unpackhi` of `chroma_terms`,
    /// so `_mm256_packus_epi32(a, b)` lands directly in natural pixel order `[0..8 | 8..16]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn luma_scaled<const MAIN10: bool>(c: &Consts, yp: *const u8) -> (__m256i, __m256i) {
        // SAFETY: callers verify `yp` covers 16 samples (`16 * sample_bytes` bytes).
        let (ya, yb) = unsafe {
            if MAIN10 {
                let raw = _mm256_loadu_si256(yp.cast());
                let y16 = _mm256_min_epu16(_mm256_srli_epi16::<2>(_mm256_adds_epu16(raw, c.two256)), c.v255_256);
                let perm = _mm256_permute4x64_epi64::<0xd8>(y16);
                (_mm256_cvtepu16_epi32(_mm256_castsi256_si128(perm)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(perm)))
            } else {
                let raw = _mm_loadu_si128(yp.cast());
                let perm = _mm_shuffle_epi32::<0xd8>(raw);
                (_mm256_cvtepu8_epi32(perm), _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(perm)))
            }
        };
        (
            _mm256_add_epi32(_mm256_mullo_epi32(ya, c.ky), c.ky_bias),
            _mm256_add_epi32(_mm256_mullo_epi32(yb, c.ky), c.ky_bias),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn pack_row_u8(ya: __m256i, yb: __m256i, ch8: __m256i) -> __m128i {
        // unpacklo/hi duplicate the 8 chroma terms to [c0,c0,c1,c1 | c4,c4,c5,c5] and [c2,c2,c3,c3 | c6,c6,c7,c7],
        // matching ya/yb so packus_epi32 lands directly in natural pixel order [0..8 | 8..16].
        let a = _mm256_srai_epi32::<Q>(_mm256_add_epi32(ya, _mm256_unpacklo_epi32(ch8, ch8)));
        let b = _mm256_srai_epi32::<Q>(_mm256_add_epi32(yb, _mm256_unpackhi_epi32(ch8, ch8)));
        let w = _mm256_packus_epi32(a, b);
        _mm_packus_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256::<1>(w))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_rgb16(dst: *mut u8, r: __m128i, g: __m128i, b: __m128i) {
        // SAFETY: caller verified `dst` has 48 writable bytes.
        unsafe {
            for (part, [rm, gm, bm]) in MASKS_128.iter().enumerate() {
                let r = _mm_shuffle_epi8(r, _mm_loadu_si128(rm.as_ptr().cast()));
                let g = _mm_shuffle_epi8(g, _mm_loadu_si128(gm.as_ptr().cast()));
                let b = _mm_shuffle_epi8(b, _mm_loadu_si128(bm.as_ptr().cast()));
                _mm_storeu_si128(dst.add(part * 16).cast(), _mm_or_si128(_mm_or_si128(r, g), b));
            }
        }
    }

    /// Converts one row of `blocks * 16` pixels from `(yp, up, vp)` into `outp`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn convert_row_blocks<const MAIN10: bool>(c: &Consts, yp: *const u8, up: *const u8, vp: *const u8, outp: *mut u8, blocks: usize) {
        let sample_bytes = if MAIN10 { 2 } else { 1 };
        for blk in 0..blocks {
            // SAFETY: caller verified all pointers cover `blocks` 16-pixel blocks.
            unsafe {
                let [rv, gv, bv] = chroma_terms::<MAIN10>(c, up.add(blk * 8 * sample_bytes), vp.add(blk * 8 * sample_bytes));
                let (ya, yb) = luma_scaled::<MAIN10>(c, yp.add(blk * 16 * sample_bytes));
                let r = pack_row_u8(ya, yb, rv);
                let g = pack_row_u8(ya, yb, gv);
                let b = pack_row_u8(ya, yb, bv);
                store_rgb16(outp.add(blk * 48), r, g, b);
            }
        }
    }

    /// The caller has checked AVX2. All reads and writes stay inside exact-sized chunks.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn convert_pairs<const MAIN10: bool>(k: &Fixed, y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
        let sample_bytes = if MAIN10 { 2 } else { 1 };
        let blocks = (y.len() / (16 * sample_bytes)).min(u.len() / (8 * sample_bytes)).min(v.len() / (8 * sample_bytes)).min(out.len() / 48);
        let c = Consts::new(k);
        // SAFETY: `blocks` is bounded by all four slice lengths.
        unsafe { convert_row_blocks::<MAIN10>(&c, y.as_ptr(), u.as_ptr(), v.as_ptr(), out.as_mut_ptr(), blocks) };
    }

    /// Converts a horizontally 2:1 subsampled YUV frame (`VSUB = true` for 4:2:0, `VSUB = false` for
    /// 4:2:2; `MAIN10 = false` for 8-bit, `MAIN10 = true` for 10-bit) to RGB24 into uninitialized
    /// storage, writing rows strictly sequentially to preserve clustered demand-zero page faulting
    /// while computing each chroma pair once per 2 pixels with hoisted constants.
    /// Initializes all `w * h * 3` bytes of `out`.
    ///
    /// SAFETY: the caller checked AVX2; for `MAIN10 = true`, `w` must be a multiple of 16.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn convert_42x<const MAIN10: bool, const VSUB: bool>((w, h): (usize, usize), planes: [&[u8]; 3], k: &Fixed, out: &mut [MaybeUninit<u8>]) {
        if w == 0 || h == 0 {
            return;
        }
        let sample_bytes = if MAIN10 { 2 } else { 1 };
        let cw = w.div_ceil(2);
        let ch = if VSUB { h.div_ceil(2) } else { h };
        let [luma, cb, cr] = planes;
        let y_stride = w * sample_bytes;
        let c_stride = cw * sample_bytes;
        let o_stride = w * 3;
        assert!(luma.len() >= h * y_stride && cb.len() >= ch * c_stride && cr.len() >= ch * c_stride && out.len() >= h * o_stride);
        debug_assert!(!MAIN10 || w.is_multiple_of(16));

        let c = Consts::new(k);
        let blocks = w / 16;
        let vw = blocks * 16;
        let vc = blocks * 8;

        for row in 0..h {
            let y_off = row * y_stride;
            let c_off = (if VSUB { row / 2 } else { row }) * c_stride;
            let o_off = row * o_stride;
            // SAFETY: upfront assertions guarantee all row pointers cover `blocks` 16-pixel blocks.
            unsafe {
                convert_row_blocks::<MAIN10>(
                    &c,
                    luma.as_ptr().add(y_off),
                    cb.as_ptr().add(c_off),
                    cr.as_ptr().add(c_off),
                    out.as_mut_ptr().add(o_off) as *mut u8,
                    blocks,
                );
            }
            if !MAIN10 && vw < w {
                convert_pairs_uninit(k, &luma[y_off + vw..y_off + w], &cb[c_off + vc..c_off + cw], &cr[c_off + vc..c_off + cw], &mut out[o_off + vw * 3..o_off + o_stride]);
            }
        }
    }
}

fn convert_8bit(src: &VideoFrame, k: &Fixed, out: &mut [u8]) {
    let (w, h) = (src.width as usize, src.height as usize);
    if w == 0 || h == 0 {
        return;
    }
    match src.pix_fmt {
        PixelFormat::Rgb24 => out.copy_from_slice(&src.planes[0][..w * h * 3]),
        PixelFormat::Gray8 => {
            for (orow, yrow) in out.chunks_exact_mut(w * 3).zip(src.planes[0].chunks_exact(w)) {
                for (o, &y) in orow.as_chunks_mut::<3>().0.iter_mut().zip(yrow) {
                    o.fill(clamp8(k.y * (i32::from(y) - 16) + HALF));
                }
            }
        }
        fmt => {
            let (sx, sy) = match fmt {
                PixelFormat::Yuv420p => (2, 2),
                PixelFormat::Yuv422p => (2, 1),
                PixelFormat::Yuv440p => (1, 2),
                _ => (1, 1),
            };
            let cw = w.div_ceil(sx);
            let (py, pu, pv) = (&src.planes[0], &src.planes[1], &src.planes[2]);
            #[cfg(target_arch = "x86_64")]
            let vector_width = if sx == 2 && is_x86_feature_detected!("avx2") { w / 16 * 16 } else { 0 };
            #[cfg(not(target_arch = "x86_64"))]
            let vector_width = 0;
            for (y, (orow, yrow)) in out.chunks_exact_mut(w * 3).zip(py.chunks_exact(w)).enumerate() {
                let cy = (y / sy) * cw;
                let (urow, vrow) = (&pu[cy..cy + cw], &pv[cy..cy + cw]);
                if sx == 2 {
                    // Two pixels share each chroma sample.
                    let chroma = vector_width / 2;
                    #[cfg(target_arch = "x86_64")]
                    if vector_width != 0 {
                        // SAFETY: vector_width is nonzero only when AVX2 was detected.
                        unsafe { avx2::convert_pairs::<false>(k, &yrow[..vector_width], &urow[..chroma], &vrow[..chroma], &mut orow[..3 * vector_width]) };
                    }
                    convert_pairs(k, &yrow[vector_width..], &urow[chroma..], &vrow[chroma..], &mut orow[3 * vector_width..]);
                } else {
                    for ((op, &yv), (&u, &v)) in orow.as_chunks_mut::<3>().0.iter_mut().zip(yrow).zip(urow.iter().zip(vrow)) {
                        let (cb, cr) = (i32::from(u) - 128, i32::from(v) - 128);
                        put(op, k, yv, k.rv * cr, k.gu * cb + k.gv * cr, k.bu * cb);
                    }
                }
            }
        }
    }
}

/// The original scalar converter (f32 per pixel, a `match` per pixel). Kept as the reference the
/// fast path is tested against and as the baseline `bench_decode` times; not for use in a player.
#[doc(hidden)]
pub fn rgb_frame_reference(v: &VideoFrame, max_w: Option<u32>, max_h: Option<u32>) -> (u32, u32, Vec<u8>) {
    if v.pix_fmt.has_alpha() {
        return rgb_frame_reference(&without_alpha(v), max_w, max_h);
    }
    let mut scaled;
    let mut src = v;
    if let Some((w, h)) = fit(v.width, v.height, max_w, max_h) {
        scaled = resize_frame(v, w, h);
        scaled.pts = v.pts;
        src = &scaled;
    }
    let narrowed;
    if src.pix_fmt.bit_depth() > 8 {
        narrowed = ironav_codec::convert_pixel_format(src.clone(), PixelFormat::Yuv420p, ironav_codec::Matrix::Bt709);
        src = &narrowed;
    }
    let (w, h) = (src.width as usize, src.height as usize);
    let mut out = vec![0u8; w * h * 3];
    let hd = v.height >= 720;
    let (kr, kb) = if hd { (0.2126, 0.0722) } else { (0.299, 0.114) };
    let kg = 1.0 - kr - kb;
    let layout = src.pix_fmt.planes(w, h);
    let at = |plane: usize, x: usize, y: usize, sub_x: usize, sub_y: usize| -> u8 {
        let pw = layout[plane].0;
        src.planes[plane][(y / sub_y) * pw + x / sub_x]
    };
    let (sx, sy) = match src.pix_fmt {
        PixelFormat::Yuv420p => (2, 2),
        PixelFormat::Yuv422p => (2, 1),
        PixelFormat::Yuv440p => (1, 2),
        _ => (1, 1),
    };
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            match src.pix_fmt {
                PixelFormat::Rgb24 => out[o..o + 3].copy_from_slice(&src.planes[0][o..o + 3]),
                PixelFormat::Gray8 => {
                    let l = (at(0, x, y, 1, 1) as f32 - 16.0) * 255.0 / 219.0;
                    out[o..o + 3].fill(l.clamp(0.0, 255.0) as u8);
                }
                _ => {
                    let yy = (at(0, x, y, 1, 1) as f32 - 16.0) * (255.0 / 219.0);
                    let cb = (at(1, x, y, sx, sy) as f32 - 128.0) * (255.0 / 224.0);
                    let cr = (at(2, x, y, sx, sy) as f32 - 128.0) * (255.0 / 224.0);
                    let r = yy + 2.0 * (1.0 - kr) * cr;
                    let b = yy + 2.0 * (1.0 - kb) * cb;
                    let g = (yy - kr * r - kb * b) / kg;
                    out[o] = r.clamp(0.0, 255.0).round() as u8;
                    out[o + 1] = g.clamp(0.0, 255.0).round() as u8;
                    out[o + 2] = b.clamp(0.0, 255.0).round() as u8;
                }
            }
        }
    }
    (w as u32, h as u32, out)
}

/// The size that fits `w` x `h` in the given limits, or None if it already fits.
fn fit(w: u32, h: u32, max_w: Option<u32>, max_h: Option<u32>) -> Option<(u32, u32)> {
    let sw = max_w.map_or(1.0, |m| m as f64 / w as f64);
    let sh = max_h.map_or(1.0, |m| m as f64 / h as f64);
    let s = sw.min(sh);
    if s >= 1.0 {
        return None;
    }
    Some((((w as f64 * s).round() as u32).max(2) & !1, ((h as f64 * s).round() as u32).max(2) & !1))
}

/// `v` without its alpha: the colour planes of a `Yuva...` frame, or the RGB of an `Rgba` one.
fn without_alpha(v: &VideoFrame) -> VideoFrame {
    ironav_codec::convert_pixel_format(v.clone(), v.pix_fmt.without_alpha(), ironav_codec::Matrix::Bt709)
}

/// A PNG of `v` fitted into `max_w` x `max_h`: RGBA when the picture has an alpha channel (the
/// colour as [`rgb_frame_with`] shows it, the alpha as stored), RGB otherwise. Returns
/// `(width, height, png)`.
pub fn png_frame_with(v: &VideoFrame, info: Option<ColorInfo>, hdr: Option<HdrMetadata>, max_w: Option<u32>, max_h: Option<u32>) -> Result<(u32, u32, Vec<u8>)> {
    if !v.pix_fmt.has_alpha() {
        let (w, h, rgb) = rgb_frame_with(v, info, hdr, max_w, max_h);
        return Ok((w, h, to_png(w, h, &rgb)?));
    }
    // scale first, so the colour and the alpha come from the same pixels
    let scaled = match fit(v.width, v.height, max_w, max_h) {
        Some((w, h)) => resize_frame(v, w, h),
        None => v.clone(),
    };
    let rgba = ironav_codec::convert_pixel_format(scaled.clone(), PixelFormat::Rgba, ironav_codec::Matrix::Bt709);
    let (w, h, mut px) = rgb_frame_with(&scaled, info, hdr, None, None);
    let mut out = vec![0u8; w as usize * h as usize * 4];
    for ((o, c), a) in out.as_chunks_mut::<4>().0.iter_mut().zip(px.as_chunks_mut::<3>().0.iter()).zip(rgba.planes[0].as_chunks::<4>().0) {
        o[..3].copy_from_slice(c);
        o[3] = a[3];
    }
    Ok((w, h, to_png_rgba(w, h, &out)?))
}

/// [`png_frame_with`] without colour information.
pub fn png_frame(v: &VideoFrame, max_w: Option<u32>, max_h: Option<u32>) -> Result<(u32, u32, Vec<u8>)> {
    png_frame_with(v, None, None, max_w, max_h)
}

/// A PNG of straight (not premultiplied) RGBA pixels.
pub fn to_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let fail = |e: png::EncodingError| Error::new(ErrorCode::Internal, format!("png encoding failed: {e}"));
    let mut enc = png::Encoder::new(&mut buf, width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut w = enc.write_header().map_err(fail)?;
    w.write_image_data(rgba).map_err(fail)?;
    w.finish().map_err(fail)?;
    Ok(buf)
}

pub fn to_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let fail = |e: png::EncodingError| Error::new(ErrorCode::Internal, format!("png encoding failed: {e}"));
    let mut enc = png::Encoder::new(&mut buf, width, height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut w = enc.write_header().map_err(fail)?;
    w.write_image_data(rgb).map_err(fail)?;
    w.finish().map_err(fail)?;
    Ok(buf)
}

pub fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironav_core::ColorInfo;

    #[test]
    fn base64_matches_the_rfc_vectors() {
        for (i, o) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foobar", "Zm9vYmFy")] {
            assert_eq!(base64(i.as_bytes()), o);
        }
    }

    #[test]
    fn limited_range_black_white_and_grey_convert_correctly() {
        let mk = |y: u8| VideoFrame { width: 2, height: 2, pix_fmt: PixelFormat::Yuv420p, pts: 0, planes: vec![vec![y; 4], vec![128], vec![128]] };
        assert_eq!(rgb_frame(&mk(16), None, None).2, vec![0; 12]);
        assert_eq!(rgb_frame(&mk(235), None, None).2, vec![255; 12]);
        let g = rgb_frame(&mk(126), None, None).2;
        assert!(g.iter().all(|&v| (v as i32 - 128).abs() <= 1), "{g:?}");
    }

    #[test]
    fn red_in_yuv_comes_out_red() {
        // BT.601 limited-range red is about Y=81 Cb=90 Cr=240.
        let f = VideoFrame { width: 2, height: 2, pix_fmt: PixelFormat::Yuv420p, pts: 0, planes: vec![vec![81; 4], vec![90], vec![240]] };
        let (_, _, p) = rgb_frame(&f, None, None);
        assert!(p[0] > 250 && p[1] < 6 && p[2] < 6, "{:?}", &p[..3]);
    }

    #[test]
    fn large_pictures_are_fitted_and_png_has_a_signature() {
        let f = VideoFrame { width: 64, height: 32, pix_fmt: PixelFormat::Yuv420p, pts: 0, planes: vec![vec![100; 2048], vec![128; 512], vec![128; 512]] };
        let (w, h, rgb) = rgb_frame(&f, Some(16), Some(16));
        assert_eq!((w, h), (16, 8));
        let png = to_png(w, h, &rgb).unwrap();
        assert_eq!(&png[1..4], b"PNG");
    }

    #[test]
    fn ten_bit_pictures_become_the_same_rgb_as_their_eight_bit_version() {
        let words = |v: u16, n: usize| (0..n).flat_map(|_| v.to_le_bytes()).collect::<Vec<u8>>();
        // Studio-range red-ish: Y=81<<2, Cb=90<<2, Cr=240<<2 in 10-bit.
        let ten = VideoFrame { width: 2, height: 2, pix_fmt: PixelFormat::Yuv420p10, pts: 0, planes: vec![words(81 << 2, 4), words(90 << 2, 1), words(240 << 2, 1)] };
        let eight = VideoFrame { width: 2, height: 2, pix_fmt: PixelFormat::Yuv420p, pts: 0, planes: vec![vec![81; 4], vec![90], vec![240]] };
        assert_eq!(rgb_frame(&ten, None, None), rgb_frame(&eight, None, None));
    }

    /// A deterministic pseudo-random picture, so every code path sees varied samples.
    fn noise(w: u32, h: u32, fmt: PixelFormat) -> VideoFrame {
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let planes = fmt.planes(w as usize, h as usize).iter().map(|&(pw, ph, bpp)| (0..pw * ph * bpp).map(|_| next()).collect()).collect();
        VideoFrame { width: w, height: h, pix_fmt: fmt, pts: 0, planes }
    }

    #[test]
    fn the_fixed_point_converter_matches_the_scalar_one_within_one() {
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv422p, PixelFormat::Yuv440p, PixelFormat::Yuv444p, PixelFormat::Gray8, PixelFormat::Rgb24] {
            // SD and HD, even and odd sizes, with and without a downscale.
            for (w, h, fit) in [(64u32, 48u32, None), (33, 17, None), (64, 720, None), (96, 64, Some(40u32))] {
                let f = noise(w, h, fmt);
                let (ow, oh, new) = rgb_frame(&f, fit, fit);
                let (rw, rh, old) = rgb_frame_reference(&f, fit, fit);
                assert_eq!((ow, oh, new.len()), (rw, rh, old.len()), "{fmt:?} {w}x{h}");
                let worst = new.iter().zip(&old).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap();
                assert!(worst <= 1, "{fmt:?} {w}x{h}: worst difference {worst}");
            }
        }
    }

    #[test]
    fn subsampled_conversion_preserves_fixed_point_rounding() {
        for (format, vertical_subsampling) in [(PixelFormat::Yuv420p, 2), (PixelFormat::Yuv422p, 1)] {
            for width in [15, 16, 31, 32, 33, 192] {
                let frame = noise(width, 5, format);
                let chroma_width = width.div_ceil(2) as usize;
                let width = width as usize;
                for matrix in [1, 6, 9] {
                    let info = ColorInfo { primaries: matrix, transfer: 1, matrix, full_range: false };
                    let fixed = Fixed::new(Colorimetry::with_info(&frame, Some(info)));
                    let mut scalar = vec![0; width * 5 * 3];
                    for (row, rgb) in scalar.chunks_exact_mut(width * 3).enumerate() {
                        let start = row / vertical_subsampling * chroma_width;
                        let chroma = start..start + chroma_width;
                        convert_pairs(&fixed, &frame.planes[0][row * width..(row + 1) * width], &frame.planes[1][chroma.clone()], &frame.planes[2][chroma], rgb);
                    }
                    assert_eq!(rgb_frame_with(&frame, Some(info), None, None, None).2, scalar, "{format:?}, width {width}, matrix {matrix}");
                }
            }
        }
    }

    #[test]
    fn high_bit_depth_still_matches_the_scalar_converter() {
        let mut f = noise(32, 32, PixelFormat::Yuv420p10);
        for p in &mut f.planes {
            for c in p.as_chunks_mut::<2>().0.iter_mut() {
                c[1] &= 3; // keep the samples inside 10 bits
            }
        }
        let (_, _, new) = rgb_frame(&f, None, None);
        let (_, _, old) = rgb_frame_reference(&f, None, None);
        assert!(new.iter().zip(&old).all(|(a, b)| (i32::from(*a) - i32::from(*b)).abs() <= 1));
    }

    #[test]
    fn main10_rounding_matches_narrow_then_convert() {
        let edges = [0u16, 1, 2, 3, 63, 64, 65, 1019, 1021, 1022, 1023, u16::MAX];
        for (width, height) in [(16, 5), (32, 7), (33, 5), (1920, 3)] {
            let mut frame = noise(width, height, PixelFormat::Yuv420p10);
            for plane in &mut frame.planes {
                for (i, w) in plane.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let sample = if i.is_multiple_of(3) { edges[(i / 3) % edges.len()] } else { u16::from_le_bytes(*w) & 1023 };
                    *w = sample.to_le_bytes();
                }
            }
            let eight = ironav_codec::convert_pixel_format_ref(&frame, PixelFormat::Yuv420p, ironav_codec::Matrix::Bt709);
            for matrix in [1, 6, 9] {
                let info = ColorInfo { primaries: matrix, transfer: 1, matrix, full_range: false };
                assert_eq!(rgb_frame_with(&frame, Some(info), None, None, None), rgb_frame_with(&eight, Some(info), None, None, None), "{width}x{height}, matrix {matrix}");
            }
        }
    }

    fn grey10(y: u16, c: u16) -> VideoFrame {
        let words = |v: u16, n: usize| (0..n).flat_map(|_| v.to_le_bytes()).collect::<Vec<u8>>();
        VideoFrame { width: 4, height: 4, pix_fmt: PixelFormat::Yuv420p10, pts: 0, planes: vec![words(y, 16), words(c, 4), words(c, 4)] }
    }

    #[test]
    fn without_colour_info_the_output_is_what_it_always_was() {
        for f in [grey10(500, 512), noise(33, 17, PixelFormat::Yuv420p), noise(64, 720, PixelFormat::Yuv422p)] {
            assert_eq!(rgb_frame_with(&f, None, None, None, None), rgb_frame(&f, None, None));
            // SDR limited-range info that matches the size guess changes nothing either.
            let hd = f.height >= 720;
            let info = ColorInfo { primaries: if hd { 1 } else { 6 }, transfer: if hd { 1 } else { 6 }, matrix: if hd { 1 } else { 6 }, full_range: false };
            assert_eq!(rgb_frame_with(&f, Some(info), None, None, None), rgb_frame(&f, None, None));
        }
    }

    #[test]
    fn pq_and_hlg_pictures_are_tone_mapped_in_range() {
        let pq = ColorInfo { primaries: 9, transfer: 16, matrix: 9, full_range: false };
        let hlg = ColorInfo { primaries: 9, transfer: 18, matrix: 9, full_range: false };
        for info in [pq, hlg] {
            let c = Colorimetry::with_info(&grey10(500, 512), Some(info));
            assert!(c.is_hdr());
            // Mid grey (10-bit luma 500, neutral chroma) is a mid grey, neither black nor white.
            let (w, h, out) = rgb_frame_with(&grey10(500, 512), Some(info), None, None, None);
            assert_eq!((w, h, out.len()), (4, 4, 48));
            let px = &out[..3];
            assert!(px.iter().all(|&v| v > 20 && v < 250), "{px:?}");
            assert!(px.iter().all(|&v| (i32::from(v) - i32::from(px[0])).abs() <= 1), "grey stays grey: {px:?}");
            assert_ne!(out, rgb_frame(&grey10(500, 512), None, None).2, "HDR must not take the SDR path");
            // Limited-range black and the nominal peak map to the ends of the range.
            assert_eq!(&rgb_frame_with(&grey10(64, 512), Some(info), None, None, None).2[..3], &[0, 0, 0]);
            let top = rgb_frame_with(&grey10(940, 512), Some(info), None, None, None).2;
            assert!(top[..3].iter().all(|&v| v >= 250), "{:?}", &top[..3]);
        }
        // Brighter input never gives a darker output.
        let mut last = 0;
        for y in (64..=940).step_by(16) {
            let v = rgb_frame_with(&grey10(y, 512), Some(pq), None, None, None).2[0];
            assert!(v >= last, "luma {y}: {v} after {last}");
            last = v;
        }
    }

    #[test]
    fn full_range_info_is_honoured() {
        let f = VideoFrame { width: 2, height: 2, pix_fmt: PixelFormat::Yuv420p, pts: 0, planes: vec![vec![255; 4], vec![128], vec![128]] };
        let full = ColorInfo { primaries: 1, transfer: 1, matrix: 1, full_range: true };
        assert_eq!(rgb_frame_with(&f, Some(full), None, None, None).2, vec![255; 12]);
        let f0 = VideoFrame { planes: vec![vec![0; 4], vec![128], vec![128]], ..f };
        assert_eq!(rgb_frame_with(&f0, Some(full), None, None, None).2, vec![0; 12]);
    }
}
