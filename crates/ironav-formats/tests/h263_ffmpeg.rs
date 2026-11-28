//! H.263, H.263+ and Sorenson Spark (FLV1) streams made with FFmpeg's `h263`, `h263p` and `flv` encoders,
//! read through the container readers (3GP and MP4, AVI, Matroska, FLV) and decoded by IronAV to the same
//! bytes as FFmpeg's own decode (`-flags +bitexact -idct simple`): the five standard formats and custom
//! sizes (also ones that are not a whole number of macroblocks), the quantiser range, key frame intervals,
//! four vectors per macroblock, group of blocks headers, and the annexes the `h263p` encoder writes
//! (Unrestricted Motion Vector, Advanced Prediction with overlapped motion compensation, Advanced Intra
//! Coding with Modified Quantization, the Deblocking Filter, Alternative Inter VLC, Slice Structured).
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
        o.status.success() && ["h263 ", "h263p ", "flv "].iter().all(|e| t.lines().any(|l| l.contains(e)))
    })
}

fn scratch(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("h263-{tag}-{}", std::process::id()));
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

const H263: &[Case] = &[
    Case { name: "qcif_default", enc: &["h263"], size: (176, 144), source: "testsrc2", frames: 30 },
    Case { name: "cif_q3_g10", enc: &["h263", "-q:v", "3", "-g", "10"], size: (352, 288), source: "testsrc2", frames: 24 },
    Case { name: "cif_mv4", enc: &["h263", "-flags", "+mv4", "-q:v", "8"], size: (352, 288), source: "mandelbrot", frames: 20 },
    Case { name: "subqcif_q12", enc: &["h263", "-q:v", "12"], size: (128, 96), source: "mandelbrot", frames: 24 },
    Case { name: "qcif_gobs", enc: &["h263", "-ps", "300", "-q:v", "6"], size: (176, 144), source: "testsrc2", frames: 20 },
    Case { name: "qcif_intra", enc: &["h263", "-g", "1", "-q:v", "5"], size: (176, 144), source: "testsrc2", frames: 10 },
    Case { name: "qcif_q1", enc: &["h263", "-q:v", "1"], size: (176, 144), source: "mandelbrot", frames: 12 },
    Case { name: "qcif_q31", enc: &["h263", "-q:v", "31", "-g", "8"], size: (176, 144), source: "testsrc2", frames: 24 },
    Case { name: "cif_mv4_gobs", enc: &["h263", "-flags", "+mv4", "-ps", "800", "-q:v", "5"], size: (352, 288), source: "testsrc2", frames: 16 },
    Case { name: "four_cif", enc: &["h263", "-q:v", "10"], size: (704, 576), source: "testsrc2", frames: 4 },
];

const H263P: &[Case] = &[
    Case { name: "custom_plain", enc: &["h263p"], size: (320, 240), source: "testsrc2", frames: 24 },
    Case { name: "custom_aic_loop_umv", enc: &["h263p", "-flags", "+aic+loop", "-umv", "1", "-q:v", "6"], size: (320, 240), source: "testsrc2", frames: 24 },
    Case { name: "custom_aic", enc: &["h263p", "-flags", "+aic", "-q:v", "4"], size: (320, 240), source: "mandelbrot", frames: 16 },
    Case { name: "custom_loop", enc: &["h263p", "-flags", "+loop", "-q:v", "9"], size: (320, 240), source: "testsrc2", frames: 20 },
    Case { name: "custom_umv", enc: &["h263p", "-umv", "1", "-q:v", "5"], size: (320, 240), source: "mandelbrot", frames: 20 },
    Case { name: "custom_aiv", enc: &["h263p", "-aiv", "1", "-q:v", "3"], size: (320, 240), source: "testsrc2", frames: 20 },
    Case { name: "custom_obmc", enc: &["h263p", "-obmc", "1", "-q:v", "6"], size: (320, 240), source: "testsrc2", frames: 20 },
    Case { name: "custom_obmc_mv4", enc: &["h263p", "-obmc", "1", "-flags", "+mv4", "-q:v", "6"], size: (320, 240), source: "mandelbrot", frames: 16 },
    Case { name: "custom_mv4_umv", enc: &["h263p", "-flags", "+mv4", "-umv", "1", "-q:v", "6"], size: (320, 240), source: "mandelbrot", frames: 16 },
    Case { name: "custom_all", enc: &["h263p", "-flags", "+aic+loop+mv4", "-umv", "1", "-obmc", "1", "-aiv", "1", "-q:v", "7"], size: (320, 240), source: "testsrc2", frames: 20 },
    Case { name: "custom_slices", enc: &["h263p", "-structured_slices", "1", "-ps", "400", "-q:v", "6"], size: (320, 240), source: "testsrc2", frames: 16 },
    Case { name: "custom_slices_aic", enc: &["h263p", "-structured_slices", "1", "-ps", "400", "-flags", "+aic+loop", "-q:v", "6"], size: (320, 240), source: "testsrc2", frames: 16 },
    Case { name: "custom_gobs_aic", enc: &["h263p", "-ps", "400", "-flags", "+aic", "-q:v", "6"], size: (320, 240), source: "testsrc2", frames: 16 },
    Case { name: "odd_size_aic_loop_umv", enc: &["h263p", "-flags", "+aic+loop", "-umv", "1", "-q:v", "5"], size: (100, 76), source: "mandelbrot", frames: 20 },
    Case { name: "odd_size_obmc_umv", enc: &["h263p", "-obmc", "1", "-umv", "1", "-q:v", "5"], size: (116, 84), source: "testsrc2", frames: 20 },
    Case { name: "cif_aic_loop", enc: &["h263p", "-flags", "+aic+loop", "-q:v", "8"], size: (352, 288), source: "testsrc2", frames: 12 },
    Case { name: "cif_q31_all", enc: &["h263p", "-flags", "+aic+loop", "-umv", "1", "-q:v", "31"], size: (352, 288), source: "mandelbrot", frames: 12 },
];

const FLV1: &[Case] = &[
    Case { name: "qvga_default", enc: &["flv"], size: (320, 240), source: "testsrc2", frames: 30 },
    Case { name: "qvga_q5_g12", enc: &["flv", "-q:v", "5", "-g", "12"], size: (320, 240), source: "mandelbrot", frames: 30 },
    Case { name: "qvga_mv4", enc: &["flv", "-flags", "+mv4", "-q:v", "6"], size: (320, 240), source: "mandelbrot", frames: 20 },
    Case { name: "odd_size", enc: &["flv", "-q:v", "6"], size: (330, 186), source: "testsrc2", frames: 24 },
    Case { name: "intra_only", enc: &["flv", "-g", "1", "-q:v", "4"], size: (320, 240), source: "testsrc2", frames: 10 },
    Case { name: "q1", enc: &["flv", "-q:v", "1"], size: (160, 120), source: "mandelbrot", frames: 12 },
    Case { name: "q31", enc: &["flv", "-q:v", "31", "-g", "8"], size: (160, 120), source: "testsrc2", frames: 24 },
    Case { name: "cif", enc: &["flv", "-q:v", "9"], size: (352, 288), source: "testsrc2", frames: 16 },
    Case { name: "small", enc: &["flv", "-q:v", "5"], size: (96, 72), source: "mandelbrot", frames: 20 },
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
        eprintln!("skipped: no ffmpeg with the h263, h263p and flv encoders");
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
fn h263_in_3gp_and_avi_matches_ffmpeg() {
    check("h263", H263, &["3gp", "avi"], CodecId::H263);
}

#[test]
fn h263_in_quicktime_and_matroska_matches_ffmpeg() {
    // MP4 has no tag for H.263 (3GP, tested above, has `s263`); QuickTime has `h263`
    let some: Vec<&Case> = H263.iter().filter(|c| matches!(c.name, "qcif_default" | "cif_mv4" | "qcif_gobs")).collect();
    for c in some {
        check("h263-mov", std::slice::from_ref(c), &["mov", "mkv"], CodecId::H263);
    }
}

#[test]
fn h263p_matches_ffmpeg() {
    check("h263p", H263P, &["avi"], CodecId::H263);
}

#[test]
fn h263p_in_matroska_matches_ffmpeg() {
    let some: Vec<&Case> = H263P.iter().filter(|c| matches!(c.name, "custom_all" | "custom_aic_loop_umv" | "odd_size_obmc_umv")).collect();
    for c in some {
        check("h263p-mkv", std::slice::from_ref(c), &["mkv"], CodecId::H263);
    }
}

#[test]
fn flv1_in_flv_matches_ffmpeg() {
    check("flv1", FLV1, &["flv"], CodecId::Flv1);
}

#[test]
fn flv1_in_avi_and_matroska_matches_ffmpeg() {
    let some: Vec<&Case> = FLV1.iter().filter(|c| matches!(c.name, "qvga_default" | "odd_size" | "qvga_mv4")).collect();
    for c in some {
        check("flv1-avi", std::slice::from_ref(c), &["avi", "mkv"], CodecId::Flv1);
    }
}
