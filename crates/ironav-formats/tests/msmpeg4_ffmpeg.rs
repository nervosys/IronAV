//! MS-MPEG4 version 3 and 2, WMV1 and WMV2 streams made with FFmpeg's `msmpeg4`, `msmpeg4v2`, `wmv1` and
//! `wmv2` encoders, read through the container readers (AVI, Matroska, ASF) and decoded by IronAV to the
//! same bytes as FFmpeg's own decode (`-flags +bitexact -idct simple`): several picture sizes (also ones
//! that are not a whole number of macroblocks), the quantiser range, key frame intervals, and the bit rates
//! that switch WMV1's per-macroblock run-level tables and its inter-intra prediction on and off.
//! Skipped without `ffmpeg` (and these encoders) on PATH.

use ironav_core::{CodecId, Frame, StreamParams};
use std::path::{Path, PathBuf};
use std::process::Command;

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().map(|s| s.success()).unwrap_or(false)
}

/// Whether FFmpeg is there and has the encoders and the muxers these tests use.
fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().is_ok_and(|o| {
        let t = String::from_utf8_lossy(&o.stdout);
        o.status.success() && ["msmpeg4 ", "msmpeg4v2 ", "wmv1 ", "wmv2 "].iter().all(|e| t.lines().any(|l| l.contains(e)))
    })
}

fn scratch(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("msmpeg4-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Case {
    name: &'static str,
    /// The encoder and its options (after `-c:v`).
    enc: &'static [&'static str],
    size: (u32, u32),
    source: &'static str,
    frames: u32,
}

const V3: &[Case] = &[
    Case { name: "qcif_default", enc: &["msmpeg4"], size: (176, 144), source: "testsrc2", frames: 30 },
    Case { name: "cif_q3_g10", enc: &["msmpeg4", "-q:v", "3", "-g", "10"], size: (352, 288), source: "testsrc2", frames: 24 },
    Case { name: "qcif_q1", enc: &["msmpeg4", "-q:v", "1"], size: (176, 144), source: "mandelbrot", frames: 12 },
    Case { name: "qcif_q2_mandel", enc: &["msmpeg4", "-q:v", "2"], size: (176, 144), source: "mandelbrot", frames: 20 },
    Case { name: "qcif_q31", enc: &["msmpeg4", "-q:v", "31", "-g", "8"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "qcif_intra", enc: &["msmpeg4", "-g", "1", "-q:v", "5"], size: (176, 144), source: "testsrc2", frames: 10 },
    Case { name: "odd_size", enc: &["msmpeg4", "-q:v", "6"], size: (330, 186), source: "testsrc2", frames: 24 },
    Case { name: "tiny_size", enc: &["msmpeg4", "-q:v", "4"], size: (50, 38), source: "mandelbrot", frames: 20 },
    Case { name: "long_gop", enc: &["msmpeg4", "-q:v", "8", "-g", "250"], size: (160, 120), source: "testsrc2", frames: 60 },
    Case { name: "q12_g12", enc: &["msmpeg4", "-q:v", "12", "-g", "12"], size: (320, 240), source: "mandelbrot", frames: 30 },
    Case { name: "high_rate", enc: &["msmpeg4", "-b:v", "3M", "-q:v", "2"], size: (320, 240), source: "mandelbrot", frames: 12 },
    Case { name: "four_cif", enc: &["msmpeg4", "-q:v", "10"], size: (704, 576), source: "testsrc2", frames: 4 },
];

const V2: &[Case] = &[
    Case { name: "qcif_default", enc: &["msmpeg4v2"], size: (176, 144), source: "testsrc2", frames: 30 },
    Case { name: "cif_q3_g10", enc: &["msmpeg4v2", "-q:v", "3", "-g", "10"], size: (352, 288), source: "testsrc2", frames: 24 },
    Case { name: "qcif_q1", enc: &["msmpeg4v2", "-q:v", "1"], size: (176, 144), source: "mandelbrot", frames: 12 },
    Case { name: "qcif_q31", enc: &["msmpeg4v2", "-q:v", "31", "-g", "8"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "qcif_intra", enc: &["msmpeg4v2", "-g", "1", "-q:v", "5"], size: (176, 144), source: "testsrc2", frames: 10 },
    Case { name: "odd_size", enc: &["msmpeg4v2", "-q:v", "6"], size: (330, 186), source: "testsrc2", frames: 24 },
    Case { name: "tiny_size", enc: &["msmpeg4v2", "-q:v", "4"], size: (50, 38), source: "mandelbrot", frames: 20 },
    Case { name: "long_gop", enc: &["msmpeg4v2", "-q:v", "8", "-g", "250"], size: (160, 120), source: "testsrc2", frames: 60 },
    Case { name: "q12_mandel", enc: &["msmpeg4v2", "-q:v", "12", "-g", "12"], size: (320, 240), source: "mandelbrot", frames: 30 },
];

const WMV1: &[Case] = &[
    Case { name: "qcif_default", enc: &["wmv1"], size: (176, 144), source: "testsrc2", frames: 30 },
    Case { name: "cif_q3_g10", enc: &["wmv1", "-q:v", "3", "-g", "10"], size: (352, 288), source: "testsrc2", frames: 24 },
    Case { name: "qcif_q1", enc: &["wmv1", "-q:v", "1"], size: (176, 144), source: "mandelbrot", frames: 12 },
    Case { name: "qcif_q31", enc: &["wmv1", "-q:v", "31", "-g", "8"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "qcif_intra", enc: &["wmv1", "-g", "1", "-q:v", "5"], size: (176, 144), source: "testsrc2", frames: 10 },
    Case { name: "odd_size", enc: &["wmv1", "-q:v", "6"], size: (330, 186), source: "testsrc2", frames: 24 },
    Case { name: "tiny_size", enc: &["wmv1", "-q:v", "4"], size: (50, 38), source: "mandelbrot", frames: 20 },
    Case { name: "long_gop", enc: &["wmv1", "-q:v", "8", "-g", "250"], size: (160, 120), source: "testsrc2", frames: 60 },
    // 100 kbit/s: above the per-macroblock table threshold, and small pictures use inter-intra prediction
    Case { name: "inter_intra", enc: &["wmv1", "-b:v", "100k", "-q:v", "6"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "inter_intra_mandel", enc: &["wmv1", "-b:v", "100k", "-q:v", "3", "-g", "12"], size: (176, 144), source: "mandelbrot", frames: 24 },
    // 40 kbit/s: one run-level table per picture
    Case { name: "low_rate", enc: &["wmv1", "-b:v", "40k", "-q:v", "6"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "high_rate", enc: &["wmv1", "-b:v", "3M", "-q:v", "2"], size: (352, 288), source: "mandelbrot", frames: 12 },
];

const WMV2: &[Case] = &[
    Case { name: "qcif_default", enc: &["wmv2"], size: (176, 144), source: "testsrc2", frames: 30 },
    Case { name: "cif_q3_g10", enc: &["wmv2", "-q:v", "3", "-g", "10"], size: (352, 288), source: "testsrc2", frames: 24 },
    Case { name: "qcif_q1", enc: &["wmv2", "-q:v", "1"], size: (176, 144), source: "mandelbrot", frames: 12 },
    Case { name: "qcif_q31", enc: &["wmv2", "-q:v", "31", "-g", "8"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "qcif_intra", enc: &["wmv2", "-g", "1", "-q:v", "5"], size: (176, 144), source: "testsrc2", frames: 10 },
    Case { name: "odd_size", enc: &["wmv2", "-q:v", "6"], size: (330, 186), source: "testsrc2", frames: 24 },
    Case { name: "tiny_size", enc: &["wmv2", "-q:v", "4"], size: (50, 38), source: "mandelbrot", frames: 20 },
    Case { name: "long_gop", enc: &["wmv2", "-q:v", "8", "-g", "250"], size: (160, 120), source: "testsrc2", frames: 60 },
    Case { name: "low_rate", enc: &["wmv2", "-b:v", "40k", "-q:v", "6"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "high_rate", enc: &["wmv2", "-b:v", "3M", "-q:v", "2"], size: (352, 288), source: "mandelbrot", frames: 12 },
    Case { name: "loop_filter", enc: &["wmv2", "-flags", "+loop", "-q:v", "9", "-g", "12"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "loop_filter_odd", enc: &["wmv2", "-flags", "+loop", "-q:v", "14"], size: (330, 186), source: "mandelbrot", frames: 16 },
];

/// Encode `c` into `file` (the extension picks the container).
fn encode(c: &Case, file: &Path) -> bool {
    let src = format!("{}=size={}x{}:rate=25", c.source, c.size.0, c.size.1);
    let n = c.frames.to_string();
    let mut args = vec!["-f", "lavfi", "-i", &src, "-frames:v", &n, "-c:v"];
    args.extend(c.enc);
    args.push(file.to_str().unwrap());
    ffmpeg(&args)
}

/// FFmpeg's decode of `file` to raw 4:2:0 frames.
fn reference(dir: &Path, name: &str, file: &Path) -> Vec<u8> {
    let out = dir.join(format!("{name}-{}.yuv", file.extension().unwrap().to_str().unwrap()));
    assert!(
        ffmpeg(&["-flags", "+bitexact", "-idct", "simple", "-i", file.to_str().unwrap(), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", out.to_str().unwrap()]),
        "decoding {name} with FFmpeg"
    );
    std::fs::read(&out).unwrap()
}

/// Decode the first video stream of `file` with IronAV: the codec, the size, and every frame's planes.
fn decode(file: &Path) -> (CodecId, (u32, u32), Vec<Vec<u8>>) {
    let mut demux = ironav_formats::open_demuxer(file).unwrap();
    let (i, stream) = demux.streams().iter().enumerate().find(|(_, s)| matches!(s.params, StreamParams::Video { .. })).map(|(i, s)| (i, s.clone())).unwrap();
    let StreamParams::Video { width, height, .. } = stream.params else { unreachable!() };
    let mut dec = ironav_codec::new_decoder_for(&stream).unwrap();
    let mut frames = Vec::new();
    let mut take = |out: Vec<Frame>| {
        for f in out {
            let Frame::Video(v) = f else { panic!("video expected") };
            frames.push(v.planes.concat());
        }
    };
    while let Some(p) = demux.read_packet().unwrap() {
        if p.stream == i {
            take(dec.decode(&p).unwrap());
        }
    }
    take(dec.flush().unwrap());
    (stream.codec, (width, height), frames)
}

/// Compare IronAV's frames with FFmpeg's raw ones; the first difference, if any.
fn compare(got: &[Vec<u8>], want: &[u8]) -> Result<(), String> {
    let frame = got.first().map_or(1, |f| f.len());
    if want.len() != frame * got.len() {
        return Err(format!("{} frames of {frame} bytes against {} bytes from FFmpeg", got.len(), want.len()));
    }
    for (i, f) in got.iter().enumerate() {
        let w = &want[i * frame..(i + 1) * frame];
        if let Some(at) = f.iter().zip(w).position(|(a, b)| a != b) {
            let n = f.iter().zip(w).filter(|(a, b)| a != b).count();
            return Err(format!("frame {i} differs at byte {at} ({n} bytes differ)"));
        }
    }
    Ok(())
}

/// Run every case of `cases` through each of `exts`; `codec` is what the reader must report.
fn check(tag: &str, cases: &[Case], exts: &[&str], codec: CodecId) {
    if !have_ffmpeg() {
        eprintln!("skipped: no ffmpeg with the msmpeg4, msmpeg4v2, wmv1 and wmv2 encoders");
        return;
    }
    let dir = scratch(tag);
    let mut failures = Vec::new();
    for c in cases {
        for ext in exts {
            let file = dir.join(format!("{}.{ext}", c.name));
            if !encode(c, &file) {
                failures.push(format!("{}.{ext}: FFmpeg could not encode it", c.name));
                continue;
            }
            let want = reference(&dir, c.name, &file);
            let (got_codec, size, frames) = decode(&file);
            assert_eq!(got_codec, codec, "{}.{ext}", c.name);
            assert_eq!(size, c.size, "{}.{ext}", c.name);
            assert!(frames.len() >= c.frames as usize / 2, "{}.{ext}: only {} frames", c.name, frames.len());
            match compare(&frames, &want) {
                Ok(()) => println!("{}.{ext}: {} frames, byte-identical", c.name, frames.len()),
                Err(e) => failures.push(format!("{}.{ext}: {e}", c.name)),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn msmpeg4_v3_in_avi_matches_ffmpeg() {
    check("v3", V3, &["avi"], CodecId::MsMpeg4V3);
}

#[test]
fn msmpeg4_v3_in_matroska_matches_ffmpeg() {
    let some: Vec<&Case> = V3.iter().filter(|c| matches!(c.name, "qcif_default" | "odd_size")).collect();
    for c in some {
        check("v3-mkv", std::slice::from_ref(c), &["mkv"], CodecId::MsMpeg4V3);
    }
}

#[test]
fn msmpeg4_v2_matches_ffmpeg() {
    check("v2", V2, &["avi"], CodecId::MsMpeg4V2);
}

#[test]
fn msmpeg4_v2_in_matroska_matches_ffmpeg() {
    let some: Vec<&Case> = V2.iter().filter(|c| matches!(c.name, "qcif_default" | "odd_size")).collect();
    for c in some {
        check("v2-mkv", std::slice::from_ref(c), &["mkv"], CodecId::MsMpeg4V2);
    }
}

#[test]
fn wmv1_matches_ffmpeg() {
    check("wmv1", WMV1, &["avi"], CodecId::Wmv1);
}

#[test]
fn wmv1_in_matroska_matches_ffmpeg() {
    let some: Vec<&Case> = WMV1.iter().filter(|c| matches!(c.name, "qcif_default" | "inter_intra")).collect();
    for c in some {
        check("wmv1-mkv", std::slice::from_ref(c), &["mkv"], CodecId::Wmv1);
    }
}

#[test]
fn wmv2_matches_ffmpeg() {
    check("wmv2", WMV2, &["avi"], CodecId::Wmv2);
}

#[test]
fn wmv2_in_matroska_matches_ffmpeg() {
    let some: Vec<&Case> = WMV2.iter().filter(|c| matches!(c.name, "qcif_default" | "odd_size")).collect();
    for c in some {
        check("wmv2-mkv", std::slice::from_ref(c), &["mkv"], CodecId::Wmv2);
    }
}

#[test]
fn msmpeg4_in_asf_matches_ffmpeg() {
    for (tag, cases, codec) in [("v3-asf", V3, CodecId::MsMpeg4V3), ("v2-asf", V2, CodecId::MsMpeg4V2), ("wmv1-asf", WMV1, CodecId::Wmv1), ("wmv2-asf", WMV2, CodecId::Wmv2)] {
        let some: Vec<&Case> = cases.iter().filter(|c| matches!(c.name, "qcif_default" | "odd_size")).collect();
        for c in some {
            check(tag, std::slice::from_ref(c), &["asf"], codec);
        }
    }
}

/// An ASF file with WMA audio beside the video: the video is still bit-exact, and the audio is read.
#[test]
fn msmpeg4_in_asf_with_wma_audio() {
    if !have_ffmpeg() {
        eprintln!("skipped: no ffmpeg with the msmpeg4, msmpeg4v2, wmv1 and wmv2 encoders");
        return;
    }
    let dir = scratch("asf-audio");
    let mut failures = Vec::new();
    for (enc, wma, codec) in [("wmv2", "wmav2", CodecId::Wmv2), ("msmpeg4", "wmav1", CodecId::MsMpeg4V3)] {
        let file = dir.join(format!("{enc}.wmv"));
        let ok = ffmpeg(&[
            "-f", "lavfi", "-i", "testsrc2=size=176x144:rate=25", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-frames:v", "40", "-t", "1.6", "-c:v", enc, "-q:v", "5", "-c:a", wma, "-b:a", "64k",
            file.to_str().unwrap(),
        ]);
        if !ok {
            failures.push(format!("{enc}: FFmpeg could not encode it"));
            continue;
        }
        let want = reference(&dir, enc, &file);
        let (got_codec, _, frames) = decode(&file);
        assert_eq!(got_codec, codec);
        if let Err(e) = compare(&frames, &want) {
            failures.push(format!("{enc}.wmv: {e}"));
        }
        let mut demux = ironav_formats::open_demuxer(&file).unwrap();
        let audio = demux.streams().iter().position(|s| matches!(s.params, StreamParams::Audio { .. })).expect("an audio stream");
        let mut audio_packets = 0;
        while let Some(p) = demux.read_packet().unwrap() {
            audio_packets += (p.stream == audio) as usize;
        }
        assert!(audio_packets > 10, "{enc}: {audio_packets} audio packets");
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{failures:#?}");
}
