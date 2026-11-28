//! Lossless video made with FFmpeg's FFV1, HuffYUV, FFVHuff and Ut Video encoders when the test runs, read
//! through the Matroska and AVI readers and decoded by IronAV to the same bytes as FFmpeg's own decode (the
//! formats IronAV decodes to: `yuv420p`, `yuv422p10le`, `rgb24` and so on). The codecs are lossless, so the
//! frames must also be the source's, converted to the same format. FFV1 is checked in versions 0, 1 and 3,
//! with the range coder (default and custom state tables, both context models) and the Golomb-Rice coder,
//! with slices and their CRCs, with key frames and frames that carry the contexts on, in 4:2:0, 4:2:2,
//! 4:4:4 and grey at 8, 10 and 12 bits, in RGB with and without alpha (the alpha planes are compared too: FFmpeg's `rgba` and `yuva...` formats); HuffYUV with each predictor in 4:2:2
//! and RGB; FFVHuff in 4:2:0, 4:2:2, 4:4:4, 10 and 12 bits, grey and planar RGB, with a table per frame;
//! Ut Video with the predictors FFmpeg's encoder has (none, left, median; the gradient predictor is decode-only there, so it has no clip here), slices and interlacing in each of its formats. Also that the stream
//! reports the pixel format its frames have, and that damaged data is an error, not a panic. Skipped
//! without `ffmpeg` on PATH (a case whose encoder FFmpeg lacks is skipped alone).

use ironav_core::{CodecId, Frame, PixelFormat, StreamParams};
use std::path::{Path, PathBuf};
use std::process::Command;

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().map(|s| s.success()).unwrap_or(false)
}

/// The encoders FFmpeg has, or `None` without FFmpeg.
fn encoders() -> Option<String> {
    let o = Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).into_owned())
}

fn scratch(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("lossless-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

const FRAMES: u32 = 10;

struct Case {
    name: &'static str,
    /// The encoder and its options.
    enc: &'static str,
    /// The format the encoder is given.
    pix: &'static str,
    /// The format IronAV decodes to, as FFmpeg names it.
    out: &'static str,
    size: (u32, u32),
    /// Noise on the source, so large differences are coded too.
    noisy: bool,
    codec: CodecId,
    containers: &'static [&'static str],
}

const MKV: &[&str] = &["mkv"];
const BOTH: &[&str] = &["mkv", "avi"];
const S: (u32, u32) = (176, 144);

const fn case(name: &'static str, enc: &'static str, pix: &'static str, out: &'static str, size: (u32, u32), noisy: bool, codec: CodecId, containers: &'static [&'static str]) -> Case {
    Case { name, enc, pix, out, size, noisy, codec, containers }
}

const FFV1: CodecId = CodecId::Ffv1;
const HUFF: CodecId = CodecId::HuffYuv;
const FFVH: CodecId = CodecId::FfvHuff;
const UT: CodecId = CodecId::UtVideo;

fn cases() -> Vec<Case> {
    vec![
        // FFV1
        case("ffv1_v3_range_slices_crc", "-c:v ffv1 -level 3 -slices 4 -slicecrc 1 -coder 1 -context 1", "yuv420p", "yuv420p", S, false, FFV1, BOTH),
        case("ffv1_v3_range_ctx0_noisy", "-c:v ffv1 -level 3 -slices 4 -slicecrc 0 -coder 1 -context 0", "yuv420p", "yuv420p", S, true, FFV1, MKV),
        case("ffv1_v3_custom_table", "-c:v ffv1 -level 3 -slices 4 -slicecrc 1 -coder 2 -context 1", "yuv420p", "yuv420p", S, true, FFV1, MKV),
        case("ffv1_v3_golomb_slices", "-c:v ffv1 -level 3 -slices 4 -slicecrc 1 -coder 0", "yuv420p", "yuv420p", S, false, FFV1, MKV),
        case("ffv1_v3_golomb_noisy", "-c:v ffv1 -level 3 -slices 6 -coder 0", "yuv422p", "yuv422p", S, true, FFV1, MKV),
        case("ffv1_v3_one_slice", "-c:v ffv1 -level 3 -slices 1 -coder 1", "yuv444p", "yuv444p", S, false, FFV1, MKV),
        case("ffv1_v3_inter_frames", "-c:v ffv1 -level 3 -slices 4 -slicecrc 1 -coder 1 -context 1 -g 4", "yuv420p", "yuv420p", S, true, FFV1, MKV),
        case("ffv1_v3_golomb_inter_frames", "-c:v ffv1 -level 3 -slices 4 -coder 0 -g 5", "yuv420p", "yuv420p", S, false, FFV1, MKV),
        case("ffv1_v1_range", "-c:v ffv1 -level 1 -coder 1 -context 1", "yuv420p", "yuv420p", S, false, FFV1, BOTH),
        case("ffv1_v1_range_ctx0", "-c:v ffv1 -level 1 -coder 1 -context 0", "yuv422p", "yuv422p", S, true, FFV1, MKV),
        case("ffv1_v1_golomb", "-c:v ffv1 -level 1 -coder 0", "yuv420p", "yuv420p", S, false, FFV1, BOTH),
        case("ffv1_v1_golomb_noisy", "-c:v ffv1 -level 1 -coder 0", "yuv444p", "yuv444p", S, true, FFV1, MKV),
        case("ffv1_v1_custom_table", "-c:v ffv1 -level 1 -coder 2", "yuv420p", "yuv420p", S, false, FFV1, MKV),
        case("ffv1_v1_inter_frames", "-c:v ffv1 -level 1 -coder 1 -g 5", "yuv420p", "yuv420p", S, true, FFV1, MKV),
        case("ffv1_v0_range", "-c:v ffv1 -level 0 -coder 1", "yuv420p", "yuv420p", S, false, FFV1, BOTH),
        case("ffv1_v0_golomb", "-c:v ffv1 -level 0 -coder 0", "yuv422p", "yuv422p", S, true, FFV1, MKV),
        case("ffv1_v3_odd_size_9_slices", "-c:v ffv1 -level 3 -slices 9 -slicecrc 1 -coder 1", "yuv420p", "yuv420p", (178, 146), false, FFV1, MKV),
        case("ffv1_v3_odd_width_golomb", "-c:v ffv1 -level 3 -slices 4 -coder 0", "yuv422p", "yuv422p", (170, 142), true, FFV1, MKV),
        case("ffv1_v3_yuv422p10", "-c:v ffv1 -level 3 -slices 4 -slicecrc 1 -coder 1 -context 1", "yuv422p10le", "yuv422p10le", S, false, FFV1, MKV),
        case("ffv1_v3_yuv420p10_noisy", "-c:v ffv1 -level 3 -slices 4 -coder 1", "yuv420p10le", "yuv420p10le", S, true, FFV1, MKV),
        case("ffv1_v3_yuv444p10_golomb", "-c:v ffv1 -level 3 -slices 4 -coder 0", "yuv444p10le", "yuv444p10le", S, true, FFV1, MKV),
        case("ffv1_v1_yuv420p10", "-c:v ffv1 -level 1 -coder 1 -context 1", "yuv420p10le", "yuv420p10le", S, false, FFV1, MKV),
        case("ffv1_v3_yuv422p12", "-c:v ffv1 -level 3 -slices 4 -coder 1", "yuv422p12le", "yuv422p12le", S, true, FFV1, MKV),
        case("ffv1_v3_yuv444p12_custom", "-c:v ffv1 -level 3 -slices 4 -coder 2", "yuv444p12le", "yuv444p12le", S, false, FFV1, MKV),
        case("ffv1_v3_gray", "-c:v ffv1 -level 3 -slices 4 -slicecrc 1 -coder 1", "gray", "gray", S, false, FFV1, MKV),
        case("ffv1_v1_gray_golomb", "-c:v ffv1 -level 1 -coder 0", "gray", "gray", S, true, FFV1, MKV),
        case("ffv1_v3_rgb", "-c:v ffv1 -level 3 -slices 4 -slicecrc 1 -coder 1", "bgr0", "rgb24", S, false, FFV1, BOTH),
        case("ffv1_v3_rgb_noisy_golomb", "-c:v ffv1 -level 3 -slices 4 -coder 0", "bgr0", "rgb24", S, true, FFV1, MKV),
        case("ffv1_v1_rgb", "-c:v ffv1 -level 1 -coder 1", "bgr0", "rgb24", S, false, FFV1, MKV),
        case("ffv1_v0_rgb", "-c:v ffv1 -level 0 -coder 1", "bgr0", "rgb24", S, true, FFV1, MKV),
        case("ffv1_v3_rgba", "-c:v ffv1 -level 3 -slices 4 -coder 1", "bgra", "rgba", S, false, FFV1, MKV),
        case("ffv1_v3_rgba_noisy_golomb", "-c:v ffv1 -level 3 -slices 4 -coder 0", "bgra", "rgba", S, true, FFV1, MKV),
        case("ffv1_v1_rgba", "-c:v ffv1 -level 1 -coder 1", "bgra", "rgba", S, false, FFV1, MKV),
        case("ffv1_v0_rgba_noisy", "-c:v ffv1 -level 0 -coder 1", "bgra", "rgba", S, true, FFV1, MKV),
        case("ffv1_v3_yuva420p", "-c:v ffv1 -level 3 -slices 4 -coder 1", "yuva420p", "yuva420p", S, false, FFV1, MKV),
        case("ffv1_v3_yuva422p_noisy", "-c:v ffv1 -level 3 -slices 2 -coder 1", "yuva422p", "yuva422p", S, true, FFV1, MKV),
        case("ffv1_v3_yuva444p_golomb", "-c:v ffv1 -level 3 -slices 4 -coder 0", "yuva444p", "yuva444p", S, true, FFV1, MKV),
        case("ffv1_v1_yuva444p", "-c:v ffv1 -level 1 -coder 1", "yuva444p", "yuva444p", S, false, FFV1, MKV),
        case("ffv1_v3_yuva420p10", "-c:v ffv1 -level 3 -slices 4 -coder 1", "yuva420p10le", "yuva420p10le", S, false, FFV1, MKV),
        case("ffv1_v3_yuva422p10_noisy", "-c:v ffv1 -level 3 -coder 1", "yuva422p10le", "yuva422p10le", S, true, FFV1, MKV),
        case("ffv1_v3_yuva444p10", "-c:v ffv1 -level 3 -slices 2 -coder 1", "yuva444p10le", "yuva444p10le", S, false, FFV1, MKV),
        case("ffv1_v3_yuva444p12", "-c:v ffv1 -level 3 -coder 1", "yuva444p12le", "yuva444p12le", S, false, FFV1, MKV),
        case("ffv1_v3_yuva422p12_golomb", "-c:v ffv1 -level 3 -coder 0", "yuva422p12le", "yuva422p12le", S, true, FFV1, MKV),
        // HuffYUV
        case("huffyuv_yuv422p_left", "-c:v huffyuv -pred left", "yuv422p", "yuv422p", S, false, HUFF, BOTH),
        case("huffyuv_yuv422p_plane", "-c:v huffyuv -pred plane", "yuv422p", "yuv422p", S, true, HUFF, BOTH),
        case("huffyuv_yuv422p_median", "-c:v huffyuv -pred median", "yuv422p", "yuv422p", S, false, HUFF, BOTH),
        case("huffyuv_yuv422p_median_noisy", "-c:v huffyuv -pred median", "yuv422p", "yuv422p", S, true, HUFF, MKV),
        case("huffyuv_rgb24_left", "-c:v huffyuv -pred left", "rgb24", "rgb24", S, false, HUFF, BOTH),
        case("huffyuv_rgb24_plane_noisy", "-c:v huffyuv -pred plane", "rgb24", "rgb24", S, true, HUFF, MKV),
        case("huffyuv_rgb32_left", "-c:v huffyuv -pred left", "rgb32", "rgba", S, false, HUFF, BOTH),
        case("huffyuv_rgb32_plane_noisy", "-c:v huffyuv -pred plane", "rgb32", "rgba", S, true, HUFF, MKV),
        case("huffyuv_yuv422p_tall_interlaced", "-c:v huffyuv -pred plane", "yuv422p", "yuv422p", (64, 304), true, HUFF, MKV),
        case("huffyuv_yuv422p_median_tall", "-c:v huffyuv -pred median", "yuv422p", "yuv422p", (64, 304), false, HUFF, MKV),
        // FFVHuff
        case("ffvhuff_yuv420p_left", "-c:v ffvhuff -pred left", "yuv420p", "yuv420p", S, false, FFVH, BOTH),
        case("ffvhuff_yuv420p_plane", "-c:v ffvhuff -pred plane", "yuv420p", "yuv420p", S, true, FFVH, MKV),
        case("ffvhuff_yuv420p_median", "-c:v ffvhuff -pred median", "yuv420p", "yuv420p", S, false, FFVH, BOTH),
        case("ffvhuff_yuv420p_context", "-c:v ffvhuff -pred median -context 1", "yuv420p", "yuv420p", S, true, FFVH, MKV),
        case("ffvhuff_yuv422p_left_context", "-c:v ffvhuff -pred left -context 1", "yuv422p", "yuv422p", S, false, FFVH, MKV),
        case("ffvhuff_yuv444p_median", "-c:v ffvhuff -pred median", "yuv444p", "yuv444p", S, false, FFVH, MKV),
        case("ffvhuff_yuv444p_plane_noisy", "-c:v ffvhuff -pred plane", "yuv444p", "yuv444p", S, true, FFVH, MKV),
        case("ffvhuff_yuv440p_left", "-c:v ffvhuff -pred left", "yuv440p", "yuv440p", S, false, FFVH, MKV),
        case("ffvhuff_yuv422p10_left", "-c:v ffvhuff -pred left", "yuv422p10le", "yuv422p10le", S, false, FFVH, MKV),
        case("ffvhuff_yuv420p10_median", "-c:v ffvhuff -pred median", "yuv420p10le", "yuv420p10le", S, true, FFVH, MKV),
        case("ffvhuff_yuv444p12_plane", "-c:v ffvhuff -pred plane", "yuv444p12le", "yuv444p12le", S, false, FFVH, MKV),
        case("ffvhuff_gray", "-c:v ffvhuff -pred median", "gray", "gray", S, false, FFVH, MKV),
        case("ffvhuff_gbrp", "-c:v ffvhuff -pred left", "gbrp", "rgb24", S, false, FFVH, MKV),
        case("ffvhuff_yuva420p", "-c:v ffvhuff -pred left", "yuva420p", "yuva420p", S, false, FFVH, MKV),
        case("ffvhuff_yuva444p_median", "-c:v ffvhuff -pred median", "yuva444p", "yuva444p", S, true, FFVH, MKV),
        case("ffvhuff_yuva422p_plane", "-c:v ffvhuff -pred plane", "yuva422p", "yuva422p", S, false, FFVH, MKV),
        case("ffvhuff_yuva444p10_left_context", "-c:v ffvhuff -pred left -context 1", "yuva444p10le", "yuva444p10le", S, false, FFVH, MKV),
        case("ffvhuff_yuva420p10_median", "-c:v ffvhuff -pred median", "yuva420p10le", "yuva420p10le", S, true, FFVH, MKV),
        case("ffvhuff_rgb24_left", "-c:v ffvhuff -pred left", "rgb24", "rgb24", S, true, FFVH, MKV),
        case("ffvhuff_yuv420p_odd_size", "-c:v ffvhuff -pred median", "yuv420p", "yuv420p", (178, 146), false, FFVH, MKV),
        // Ut Video
        case("utvideo_yuv420p_left", "-c:v utvideo -pred left", "yuv420p", "yuv420p", S, false, UT, BOTH),
        case("utvideo_yuv420p_none", "-c:v utvideo -pred none", "yuv420p", "yuv420p", S, true, UT, MKV),
        case("utvideo_yuv420p_median", "-c:v utvideo -pred median", "yuv420p", "yuv420p", S, true, UT, BOTH),
        case("utvideo_yuv422p_median_slices", "-c:v utvideo -pred median -slices 4", "yuv422p", "yuv422p", S, false, UT, BOTH),
        case("utvideo_yuv422p_left_slices", "-c:v utvideo -pred left -slices 4", "yuv422p", "yuv422p", S, false, UT, MKV),
        case("utvideo_yuv444p_median", "-c:v utvideo -pred median", "yuv444p", "yuv444p", S, false, UT, MKV),
        case("utvideo_gbrp_median", "-c:v utvideo -pred median", "gbrp", "rgb24", S, false, UT, BOTH),
        case("utvideo_gbrp_left_noisy", "-c:v utvideo -pred left -slices 2", "gbrp", "rgb24", S, true, UT, MKV),
        case("utvideo_gbrap_median", "-c:v utvideo -pred median", "gbrap", "rgba", S, false, UT, BOTH),
        case("utvideo_gbrap_left_noisy_slices", "-c:v utvideo -pred left -slices 3", "gbrap", "rgba", S, true, UT, MKV),
        case("utvideo_gbrap_none", "-c:v utvideo -pred none", "gbrap", "rgba", S, true, UT, MKV),
        case("utvideo_yuv420p_interlaced_median", "-c:v utvideo -pred median -flags +ildct", "yuv420p", "yuv420p", S, false, UT, MKV),
        case("utvideo_yuv422p_interlaced_median", "-c:v utvideo -pred median -slices 2 -flags +ildct", "yuv422p", "yuv422p", S, true, UT, MKV),
        case("utvideo_yuv420p_odd_size", "-c:v utvideo -pred median -slices 3", "yuv420p", "yuv420p", (178, 146), false, UT, MKV),
        case("utvideo_ulh0_bt709", "-c:v utvideo -pred median -colorspace bt709", "yuv420p", "yuv420p", S, true, UT, BOTH),
        case("utvideo_ulh2_bt709_slices", "-c:v utvideo -pred left -slices 4 -colorspace bt709", "yuv422p", "yuv422p", S, false, UT, MKV),
        case("utvideo_ulh4_bt709", "-c:v utvideo -pred median -colorspace bt709", "yuv444p", "yuv444p", S, false, UT, MKV),
        case("utvideo_yuv444p_flat_plane", "-c:v utvideo -pred left", "yuv444p", "yuv444p", (16, 16), false, UT, MKV),
    ]
}

/// The lavfi source of a case.
fn source(c: &Case) -> String {
    let base = format!("testsrc2=size={}x{}:rate=25", c.size.0, c.size.1);
    let base = if c.noisy { format!("{base},noise=alls=40:allf=t") } else { base };
    // a source with a real alpha channel, a pattern over the whole range (testsrc2 is opaque)
    let depth = if c.pix.contains("12le") { 12 } else if c.pix.contains("10le") { 10 } else { 8 };
    let a = format!("a='(128+127*sin(X/9)*cos(Y/7+T))*{}/256'", 1 << depth);
    if c.pix.starts_with("yuva") {
        format!("{base},format={},geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':{a}", c.pix)
    } else if c.pix == "bgra" || c.pix == "rgb32" || c.pix == "gbrap" {
        format!("{base},format=gbrap,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':{a}")
    } else {
        base
    }
}

fn split(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

/// Encode a case into `container`; the file.
fn encode(dir: &Path, c: &Case, container: &str) -> Option<PathBuf> {
    let file = dir.join(format!("{}.{container}", c.name));
    let src = source(c);
    let n = FRAMES.to_string();
    let mut args = vec!["-f", "lavfi", "-i", &src, "-frames:v", &n];
    args.extend(split(c.enc));
    args.extend(["-pix_fmt", c.pix, file.to_str().unwrap()]);
    ffmpeg(&args).then_some(file)
}

/// FFmpeg's decode of `file` in `out`.
fn reference_decode(dir: &Path, name: &str, file: &Path, out: &str) -> Vec<u8> {
    let raw = dir.join(format!("{name}-{}.raw", file.extension().unwrap().to_str().unwrap()));
    assert!(ffmpeg(&["-i", file.to_str().unwrap(), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", out, raw.to_str().unwrap()]), "decoding {name} with FFmpeg");
    std::fs::read(&raw).unwrap()
}

/// The source frames, as the encoder was given them, converted to `out`.
fn source_frames(dir: &Path, c: &Case) -> Vec<u8> {
    let raw = dir.join(format!("{}-source.raw", c.name));
    let src = source(c);
    let n = FRAMES.to_string();
    let vf = format!("format={}", c.pix);
    assert!(ffmpeg(&["-f", "lavfi", "-i", &src, "-frames:v", &n, "-vf", &vf, "-pix_fmt", c.out, "-f", "rawvideo", raw.to_str().unwrap()]), "making the source of {}", c.name);
    std::fs::read(&raw).unwrap()
}

fn out_format(name: &str) -> PixelFormat {
    match name {
        "yuv420p" => PixelFormat::Yuv420p,
        "yuv422p" => PixelFormat::Yuv422p,
        "yuv444p" => PixelFormat::Yuv444p,
        "yuv440p" => PixelFormat::Yuv440p,
        "yuv420p10le" => PixelFormat::Yuv420p10,
        "yuv422p10le" => PixelFormat::Yuv422p10,
        "yuv444p10le" => PixelFormat::Yuv444p10,
        "yuv420p12le" => PixelFormat::Yuv420p12,
        "yuv422p12le" => PixelFormat::Yuv422p12,
        "yuv444p12le" => PixelFormat::Yuv444p12,
        "gray" => PixelFormat::Gray8,
        "rgb24" => PixelFormat::Rgb24,
        "rgba" => PixelFormat::Rgba,
        "yuva420p" => PixelFormat::Yuva420p,
        "yuva422p" => PixelFormat::Yuva422p,
        "yuva444p" => PixelFormat::Yuva444p,
        "yuva420p10le" => PixelFormat::Yuva420p10,
        "yuva422p10le" => PixelFormat::Yuva422p10,
        "yuva444p10le" => PixelFormat::Yuva444p10,
        "yuva422p12le" => PixelFormat::Yuva422p12,
        "yuva444p12le" => PixelFormat::Yuva444p12,
        other => panic!("{other}"),
    }
}

/// Decode the first video stream of `file` with IronAV: the stream's codec and format, and the frames.
type Decoded = (CodecId, PixelFormat, (u32, u32), Vec<(PixelFormat, Vec<u8>)>);

fn decode(file: &Path) -> Result<Decoded, String> {
    let mut demux = ironav_formats::open_demuxer(file).unwrap();
    let (i, stream) = demux.streams().iter().enumerate().find(|(_, s)| matches!(s.params, StreamParams::Video { .. })).map(|(i, s)| (i, s.clone())).unwrap();
    let StreamParams::Video { width, height, pix_fmt, .. } = stream.params else { unreachable!() };
    let mut dec = ironav_codec::new_decoder_for(&stream).unwrap();
    let mut frames = Vec::new();
    let mut take = |out: Vec<Frame>| {
        for f in out {
            let Frame::Video(v) = f else { panic!("video expected") };
            assert_eq!((v.width, v.height), (width, height));
            frames.push((v.pix_fmt, v.planes.concat()));
        }
    };
    let mut keyframes = 0;
    while let Some(p) = demux.read_packet().unwrap() {
        if p.stream == i {
            if ironav_formats::is_keyframe(stream.codec, &p.data).unwrap_or(true) {
                keyframes += 1;
            }
            take(dec.decode(&p).map_err(|e| format!("{e:?}"))?);
        }
    }
    take(dec.flush().map_err(|e| format!("{e:?}"))?);
    assert!(keyframes >= 1, "no key frame");
    Ok((stream.codec, pix_fmt, (width, height), frames))
}

fn first_difference(got: &[u8], want: &[u8], frame: usize) -> String {
    if got.len() != want.len() {
        return format!("{} bytes against {}", got.len(), want.len());
    }
    let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    format!("frame {frame} differs at byte {at} ({n} bytes differ)")
}

/// One case in each of its containers: how many were checked, and what went wrong.
fn run_case(dir: &Path, enc: &str, c: &Case) -> (usize, Vec<String>) {
    let (mut done, mut failures) = (0, Vec::new());
    let name = c.enc.split_whitespace().nth(1).unwrap();
    if !enc.contains(&format!(" {name} ")) {
        eprintln!("{}: skipped, FFmpeg has no {name} encoder", c.name);
        return (0, failures);
    }
    let mut source = None;
    for &container in c.containers {
        let label = format!("{} ({container})", c.name);
        let Some(file) = encode(dir, c, container) else {
            eprintln!("{label}: skipped, FFmpeg cannot make it");
            continue;
        };
        let want = reference_decode(dir, c.name, &file, c.out);
        let source = source.get_or_insert_with(|| source_frames(dir, c));
        let (codec, stream_fmt, size, frames) = match decode(&file) {
            Ok(d) => d,
            Err(e) => {
                println!("{label}: decode error {e}");
                failures.push(format!("{label}: decode error {e}"));
                continue;
            }
        };
        let fmt = out_format(c.out);
        let frame_bytes = fmt.frame_bytes(c.size.0 as usize, c.size.1 as usize);
        let mut problems = Vec::new();
        if codec != c.codec {
            problems.push(format!("the stream is {codec:?}"));
        }
        if size != c.size {
            problems.push(format!("the size is {size:?}"));
        }
        if stream_fmt != fmt {
            problems.push(format!("the stream says {stream_fmt:?}, not {fmt:?}"));
        }
        if frames.len() != FRAMES as usize {
            problems.push(format!("{} frames", frames.len()));
        }
        if frames.iter().any(|(f, _)| *f != fmt) {
            problems.push("a frame has another format".to_string());
        }
        let got: Vec<u8> = frames.into_iter().flat_map(|(_, d)| d).collect();
        if want.len() != frame_bytes * FRAMES as usize {
            problems.push(format!("FFmpeg's decode is {} bytes, not {}", want.len(), frame_bytes * FRAMES as usize));
        } else if got != want {
            let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
            problems.push(format!("differs from FFmpeg: {}", first_difference(&got[at / frame_bytes * frame_bytes..], &want[at / frame_bytes * frame_bytes..], at / frame_bytes)));
        }
        // a case that sets the colour space has FFmpeg convert the source to it: only FFmpeg's decode is compared
        if !c.enc.contains("-colorspace") {
            if *source != want {
                problems.push("FFmpeg's decode is not the source (the test's own check)".to_string());
            } else if got != *source && problems.is_empty() {
                problems.push("not the source".to_string());
            }
        }
        if problems.is_empty() {
            println!("{label}: {FRAMES} frames, byte-identical to FFmpeg and the source");
            done += 1;
        } else {
            println!("{label}: {problems:?}");
            failures.push(format!("{label}: {problems:?}"));
        }
    }
    (done, failures)
}

#[test]
fn lossless_video_matches_ffmpeg() {
    let Some(enc) = encoders() else {
        eprintln!("skipped: no ffmpeg");
        return;
    };
    let dir = scratch("cases");
    // LOSSLESS_ONLY=text runs the cases whose name has it (for working on one)
    let only = std::env::var("LOSSLESS_ONLY").unwrap_or_default();
    let all: Vec<Case> = cases().into_iter().filter(|c| c.name.contains(&only)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new((0usize, Vec::<String>::new()));
    // the cases are independent, and mostly wait on FFmpeg: several at a time
    std::thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let Some(c) = all.get(i) else { break };
                let (d, f) = run_case(&dir, &enc, c);
                let mut r = results.lock().unwrap();
                r.0 += d;
                r.1.extend(f);
            });
        }
    });
    let (done, failures) = results.into_inner().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(done > 0, "no case ran");
}

/// A damaged FFV1, HuffYUV and Ut Video stream is an error from the decoder (or decodes to something), never a panic.
#[test]
fn damaged_lossless_video_does_not_panic() {
    let Some(enc) = encoders() else {
        eprintln!("skipped: no ffmpeg");
        return;
    };
    let dir = scratch("damage");
    let all = cases();
    for name in ["ffv1_v3_range_slices_crc", "ffv1_v1_golomb", "huffyuv_yuv422p_median", "ffvhuff_yuv420p_context", "utvideo_yuv420p_median"] {
        let c = all.iter().find(|c| c.name == name).unwrap();
        if !enc.contains(&format!(" {} ", c.enc.split_whitespace().nth(1).unwrap())) {
            continue;
        }
        let Some(file) = encode(&dir, c, "mkv") else { continue };
        let mut demux = ironav_formats::open_demuxer(&file).unwrap();
        let stream = demux.streams()[0].clone();
        let mut packets = Vec::new();
        while let Some(p) = demux.read_packet().unwrap() {
            packets.push(p);
        }
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..24 {
            let mut dec = ironav_codec::new_decoder_for(&stream).unwrap();
            for p in &packets {
                let mut p = p.clone();
                match round % 3 {
                    0 => {
                        // flip a few bytes
                        for _ in 0..4 {
                            let at = next() as usize % p.data.len();
                            p.data[at] ^= (next() & 0xFF) as u8 | 1;
                        }
                    }
                    1 => p.data.truncate(next() as usize % p.data.len()),
                    _ => {
                        // zeros in the middle
                        let at = next() as usize % p.data.len();
                        let end = (at + 32).min(p.data.len());
                        p.data[at..end].fill(0);
                    }
                }
                let _ = dec.decode(&p);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn le16(v: &mut Vec<u8>, x: u16) {
    v.extend(x.to_le_bytes());
}

fn le32(v: &mut Vec<u8>, x: u32) {
    v.extend(x.to_le_bytes());
}

fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut v = id.to_vec();
    le32(&mut v, body.len() as u32);
    v.extend(body);
    if body.len() % 2 == 1 {
        v.push(0);
    }
    v
}

fn list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut inner = kind.to_vec();
    inner.extend(body);
    chunk(b"LIST", &inner)
}

/// A one-stream AVI of `packets`, whose bitmap header names `fourcc` and is followed by `extra`.
fn write_avi(path: &Path, fourcc: &[u8; 4], size: (u32, u32), extra: &[u8], packets: &[Vec<u8>]) {
    let mut avih = Vec::new();
    for x in [40_000, 0, 0, 0x10, packets.len() as u32, 0, 1, 1 << 20, size.0, size.1, 0, 0, 0, 0] {
        le32(&mut avih, x);
    }
    let mut strh = b"vidsULY4".to_vec();
    strh[4..8].copy_from_slice(fourcc);
    for x in [0, 0, 0, 1, 25, 0, packets.len() as u32, 1 << 20, u32::MAX, 0] {
        le32(&mut strh, x);
    }
    for x in [0u16, 0, size.0 as u16, size.1 as u16] {
        le16(&mut strh, x);
    }
    let mut strf = Vec::new();
    le32(&mut strf, 40 + extra.len() as u32);
    le32(&mut strf, size.0);
    le32(&mut strf, size.1);
    le16(&mut strf, 1);
    le16(&mut strf, 24);
    strf.extend(fourcc);
    le32(&mut strf, size.0 * size.1 * 3);
    for _ in 0..4 {
        le32(&mut strf, 0);
    }
    strf.extend(extra);
    let strl = [chunk(b"strh", &strh), chunk(b"strf", &strf)].concat();
    let hdrl = [chunk(b"avih", &avih), list(b"strl", &strl)].concat();
    let movi: Vec<u8> = packets.iter().flat_map(|p| chunk(b"00dc", p)).collect();
    let mut body = b"AVI ".to_vec();
    body.extend(list(b"hdrl", &hdrl));
    body.extend(list(b"movi", &movi));
    let mut file = b"RIFF".to_vec();
    le32(&mut file, body.len() as u32);
    file.extend(body);
    std::fs::write(path, file).unwrap();
}

/// FFmpeg's Ut Video encoder has no gradient predictor, but its decoder has. Frames coded with the median
/// predictor are rewritten to say gradient (the residuals are then read as gradient ones, which gives other
/// pictures, the same ones in both decoders), in an AVI written here.
#[test]
fn utvideo_gradient_predictor_matches_ffmpeg() {
    let Some(enc) = encoders() else {
        eprintln!("skipped: no ffmpeg");
        return;
    };
    if !enc.contains(" utvideo ") {
        return;
    }
    let dir = scratch("gradient");
    let all = cases();
    let mut checked = 0;
    for name in ["utvideo_yuv420p_median", "utvideo_yuv422p_median_slices", "utvideo_gbrp_median", "utvideo_yuv444p_median", "utvideo_yuv420p_interlaced_median", "utvideo_ulh0_bt709"] {
        let c = all.iter().find(|c| c.name == name).unwrap();
        let Some(file) = encode(&dir, c, "mkv") else { continue };
        let mut demux = ironav_formats::open_demuxer(&file).unwrap();
        let stream = demux.streams()[0].clone();
        let mut packets = Vec::new();
        while let Some(p) = demux.read_packet().unwrap() {
            let mut d = p.data.to_vec();
            let at = d.len() - 4;
            let info = u32::from_le_bytes(d[at..].try_into().unwrap());
            assert_eq!((info >> 8) & 3, 3, "{name}: the encoder wrote median");
            d[at..].copy_from_slice(&((info & !0x300) | (2 << 8)).to_le_bytes());
            packets.push(d);
        }
        // the stream's codec data is the FourCC, then the container's
        let fourcc: [u8; 4] = stream.extradata[..4].try_into().unwrap();
        let avi = dir.join(format!("{name}-gradient.avi"));
        write_avi(&avi, &fourcc, c.size, &stream.extradata[4..], &packets);
        let want = reference_decode(&dir, name, &avi, c.out);
        let (codec, _, _, frames) = decode(&avi).unwrap();
        assert_eq!(codec, CodecId::UtVideo);
        let got: Vec<u8> = frames.into_iter().flat_map(|(_, d)| d).collect();
        assert_eq!(got.len(), want.len(), "{name}");
        assert!(got == want, "{name}: gradient frames differ from FFmpeg's");
        checked += 1;
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(checked > 0);
}
