//! Pictures with an alpha channel through the engine: ProRes 4444 with alpha and FFV1 in RGBA, written by
//! FFmpeg when the test runs. ProRes' alpha plane is compared with FFmpeg's decode (`yuva444p12le`, byte for
//! byte); the engine's tools (`chunk_media`, `chunk`, a transcode) must take an alpha source and give PNGs that
//! keep the alpha. Skipped when `ffmpeg` is not on the PATH.

use ironav_core::{Frame, PixelFormat, StreamParams};
use ironav_engine::{call_tool, run, Job};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ironav-alpha-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().map(|s| s.success()).unwrap_or(false)
}

/// A lavfi source whose alpha runs over the whole range, in `pix` (a `yuva` format or `gbrap`).
fn source(size: &str, pix: &str) -> String {
    let a = "a='128+127*sin(X/9)*cos(Y/7+T)'";
    if pix.starts_with("yuva") {
        format!("testsrc2=size={size}:rate=25,format={pix},geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':{a}")
    } else {
        format!("testsrc2=size={size}:rate=25,format=gbrap,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':{a}")
    }
}

/// Decode the video stream of `file` with IronAV: every frame.
fn decode(file: &Path) -> (PixelFormat, Vec<ironav_core::VideoFrame>) {
    let mut demux = ironav_formats::open_demuxer(file).unwrap();
    let (i, stream) = demux.streams().iter().enumerate().find(|(_, s)| matches!(s.params, StreamParams::Video { .. })).map(|(i, s)| (i, s.clone())).unwrap();
    let StreamParams::Video { pix_fmt, .. } = stream.params else { unreachable!() };
    let mut dec = ironav_codec::new_decoder_for(&stream).unwrap();
    let mut frames = Vec::new();
    let mut take = |out: Vec<Frame>| {
        for f in out {
            if let Frame::Video(v) = f {
                frames.push(v);
            }
        }
    };
    while let Some(p) = demux.read_packet().unwrap() {
        if p.stream == i {
            take(dec.decode(&p).unwrap());
        }
    }
    take(dec.flush().unwrap());
    (pix_fmt, frames)
}

fn base64_decode(s: &str) -> Vec<u8> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        _ => 63,
    };
    let mut out = Vec::new();
    for c in s.as_bytes().chunks(4) {
        let n = c.iter().take_while(|&&b| b != b'=').fold(0u32, |a, &b| a << 6 | val(b) as u32) << (6 * (4 - c.iter().take_while(|&&b| b != b'=').count()));
        let bytes = c.iter().take_while(|&&b| b != b'=').count() * 6 / 8;
        out.extend_from_slice(&n.to_be_bytes()[1..1 + bytes]);
    }
    out
}

/// The colour type in a PNG's IHDR: 2 is RGB, 6 is RGBA.
fn png_color_type(png: &[u8]) -> u8 {
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    png[25]
}

#[test]
fn prores_4444_alpha_decodes_bit_exactly_in_ironav() {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not on PATH; skipping");
        return;
    }
    let d = scratch("prores");
    // profile (4 is 4444, 5 is 4444 XQ), the bits of the coded alpha
    for (profile, alpha_bits) in [("4", "16"), ("4", "8"), ("5", "16")] {
        let (mov, raw) = (d.join(format!("p{profile}a{alpha_bits}.mov")), d.join(format!("p{profile}a{alpha_bits}.raw")));
        let src = source("130x74", "yuva444p");
        if !ffmpeg(&["-f", "lavfi", "-i", &src, "-frames:v", "4", "-c:v", "prores_ks", "-profile:v", profile, "-alpha_bits", alpha_bits, "-pix_fmt", "yuva444p10le", mov.to_str().unwrap()]) {
            eprintln!("profile {profile}, {alpha_bits}-bit alpha: FFmpeg cannot make it; skipping");
            continue;
        }
        assert!(ffmpeg(&["-i", mov.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", "yuva444p12le", raw.to_str().unwrap()]));
        let (stream_fmt, frames) = decode(&mov);
        assert_eq!(frames.len(), 4);
        assert!(frames.iter().all(|f| f.pix_fmt == PixelFormat::Yuva444p12 && f.planes.len() == 4));
        // the stream's declared format is the colour one (an alpha plane may be absent from some pictures)
        assert!(matches!(stream_fmt, PixelFormat::Yuv444p12 | PixelFormat::Yuva444p12), "{stream_fmt:?}");
        let got: Vec<u8> = frames.iter().flat_map(|f| f.planes.concat()).collect();
        let want = std::fs::read(&raw).unwrap();
        assert_eq!(got.len(), want.len(), "profile {profile}, {alpha_bits}-bit alpha");
        assert!(got == want, "profile {profile}, {alpha_bits}-bit alpha: differs from FFmpeg at byte {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
        // the alpha is not flat: the test is not comparing a plane of one value
        let alpha = &frames[1].planes[3];
        assert!(alpha.chunks(2).map(|w| u16::from_le_bytes([w[0], w[1]])).collect::<std::collections::BTreeSet<_>>().len() > 50);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn alpha_sources_go_through_the_engine() {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not on PATH; skipping");
        return;
    }
    let d = scratch("engine");
    let rgba = d.join("rgba.mkv");
    let prores = d.join("prores.mov");
    let ok1 = ffmpeg(&["-f", "lavfi", "-i", &source("96x64", "gbrap"), "-frames:v", "30", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgra", rgba.to_str().unwrap()]);
    let ok2 = ffmpeg(&["-f", "lavfi", "-i", &source("96x64", "yuva444p"), "-frames:v", "30", "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le", prores.to_str().unwrap()]);
    for (file, ok, fmt) in [(&rgba, ok1, PixelFormat::Rgba), (&prores, ok2, PixelFormat::Yuva444p12)] {
        if !ok {
            eprintln!("{}: FFmpeg cannot make it; skipping", file.display());
            continue;
        }
        let input = file.display().to_string();
        // the frames decode with alpha
        let (_, frames) = decode(file);
        assert_eq!(frames.len(), 30);
        assert!(frames.iter().all(|f| f.pix_fmt == fmt));

        // a PNG of a decoded frame keeps the alpha, and the tools' PNGs too
        let (_, _, png) = ironav_player::png_frame(&frames[5], None, None).unwrap();
        assert_eq!(png_color_type(&png), 6, "{input}");
        let r = call_tool("chunk_media", &json!({ "input": input, "t": 0.2, "t_end": 0.8, "frames": 2, "format": "png" })).unwrap();
        let shots = r["frames"].as_array().unwrap();
        assert_eq!(shots.len(), 2);
        for s in shots {
            assert_eq!(png_color_type(&base64_decode(s["png_base64"].as_str().unwrap())), 6, "{input}: the PNG has alpha");
        }
        // a JPEG has none, and is made all the same
        let r = call_tool("chunk_media", &json!({ "input": input, "t": 0.2, "t_end": 0.8, "frames": 1 })).unwrap();
        assert!(r["frames"][0]["jpeg_base64"].as_str().unwrap().starts_with("/9j/"), "{input}");
        // the analysis path (low-resolution luma, keyframe pictures) takes the frames too
        let r = call_tool("chunk", &json!({ "input": input })).unwrap();
        assert!(r["chunks"].as_array().is_some_and(|c| !c.is_empty()), "{input}: {r}");

        // a transcode (in software, with a format filter, as for any source the encoder cannot take) drops the alpha
        let out = d.join(format!("{}.mp4", file.file_stem().unwrap().to_str().unwrap()));
        let mut job = Job { input: input.clone(), output: out.display().to_string(), hwaccel: "off".into(), ..Job::default() };
        job.video.codec = Some("h264".into());
        job.filters.push(ironav_engine::FilterCall::parse_shorthand("format:pix_fmt=yuv420p").unwrap());
        run(&job, &mut |_| {}).unwrap();
        let (out_fmt, out_frames) = decode(&out);
        assert!(out_fmt == PixelFormat::Yuv420p && out_frames.len() >= 29, "{input}: {out_fmt:?}, {} frames", out_frames.len());
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A 4:2:0 picture with alpha, which decoded as plain 4:2:0 before the alpha formats, is re-encoded
/// with no filter asked for: the plan drops the alpha (no encoder writes it) and says so.
#[test]
fn re_encoding_drops_the_alpha_by_itself() {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not on PATH; skipping");
        return;
    }
    let d = scratch("reencode");
    let src = d.join("yuva.mkv");
    if !ffmpeg(&["-f", "lavfi", "-i", &source("96x64", "yuva420p"), "-frames:v", "12", "-c:v", "ffv1", "-pix_fmt", "yuva420p", src.to_str().unwrap()]) {
        eprintln!("FFmpeg cannot make an FFV1 yuva420p file; skipping");
        return;
    }
    assert_eq!(decode(&src).0, PixelFormat::Yuva420p);
    for (ext, codec) in [("mp4", Some("h264")), ("y4m", None)] {
        let out = d.join(format!("out.{ext}"));
        let mut job = Job { input: src.display().to_string(), output: out.display().to_string(), hwaccel: "off".into(), ..Job::default() };
        job.video.codec = codec.map(Into::into);
        let r = run(&job, &mut |_| {}).unwrap_or_else(|e| panic!("{ext}: {e}"));
        assert!(r.plan.warnings.iter().any(|w| w.contains("alpha")), "{ext}: {:?}", r.plan.warnings);
        if ext == "mp4" {
            let (fmt, frames) = decode(&out);
            assert!(fmt == PixelFormat::Yuv420p && frames.len() == 12, "{fmt:?}, {} frames", frames.len());
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}
