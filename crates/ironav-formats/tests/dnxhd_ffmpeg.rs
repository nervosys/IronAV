//! DNxHD and DNxHR made with FFmpeg's `dnxhd` encoder when the test runs, in MOV, Matroska and AVI, read
//! through those readers and decoded by IronAV to the same bytes as FFmpeg's own decode (`-idct simple`, the
//! C transform IronAV matches: on arm64 FFmpeg's default is a NEON one that rounds differently). The DNxHD
//! compression IDs the encoder makes (1235, 1237, 1238, 1241 to 1244, 1250 to 1253, 1258 and 1259: 8 and
//! 10 bits, progressive and interlaced, and the 1440 and 960 wide ones that are scaled up) and DNxHR LB,
//! SQ, HQ, HQX and 444 at sizes that are not multiples of 16, tall enough to need a longer row index, and
//! noisy, so every kind of code is read. Also that the stream reports the codec, size and pixel format its
//! frames have, that every packet is a key frame, that RGB DNxHR 444 (which IronAV has no pixel format for)
//! is an error that says so, and that damaged data is an error, not a panic. Skipped without `ffmpeg` on
//! PATH or without its `dnxhd` encoder.

use ironav_core::{CodecId, Frame, PixelFormat, StreamParams};
use std::path::{Path, PathBuf};
use std::process::Command;

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().map(|s| s.success()).unwrap_or(false)
}

/// Whether FFmpeg and its DNxHD encoder and decoder are there.
fn available() -> bool {
    let lists = |what: &str| Command::new("ffmpeg").args(["-hide_banner", what]).output().is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains(" dnxhd "));
    lists("-encoders") && lists("-decoders")
}

fn scratch(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dnxhd-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Case {
    name: &'static str,
    /// The source's frame rate and size.
    rate: &'static str,
    size: (u32, u32),
    /// The encoder's options (bit rate or profile, and `-flags +ildct` for interlacing).
    enc: &'static str,
    /// The format the encoder is given, and the one IronAV decodes to, as FFmpeg names it.
    pix: &'static str,
    frames: u32,
    /// Noise on the source, so large coefficients and long runs are coded too.
    noisy: bool,
    /// The compression ID the stream must have.
    cid: u32,
    containers: &'static [&'static str],
}

const MOV: &[&str] = &["mov"];
const MKV: &[&str] = &["mkv"];
const ALL: &[&str] = &["mov", "mkv", "avi"];

#[allow(clippy::too_many_arguments)]
const fn case(name: &'static str, rate: &'static str, size: (u32, u32), enc: &'static str, pix: &'static str, frames: u32, noisy: bool, cid: u32, containers: &'static [&'static str]) -> Case {
    Case { name, rate, size, enc, pix, frames, noisy, cid, containers }
}

const P8: &str = "yuv422p";
const P10: &str = "yuv422p10le";

fn cases() -> Vec<Case> {
    vec![
        // DNxHD: 1920x1080
        case("1235_1080p_10bit", "25", (1920, 1080), "-b:v 185M", P10, 2, false, 1235, MOV),
        case("1237_1080p_8bit", "25", (1920, 1080), "-b:v 120M", P8, 2, false, 1237, &["mov", "mkv"]),
        case("1238_1080p_8bit_noisy", "25", (1920, 1080), "-b:v 185M", P8, 2, true, 1238, MKV),
        case("1253_1080p_8bit_low", "25", (1920, 1080), "-b:v 36M", P8, 2, true, 1253, MOV),
        case("1241_1080i_10bit", "25", (1920, 1080), "-b:v 185M -flags +ildct", P10, 2, false, 1241, MOV),
        case("1242_1080i_8bit", "25", (1920, 1080), "-b:v 120M -flags +ildct", P8, 2, true, 1242, &["mov", "mkv"]),
        case("1243_1080i_8bit", "25", (1920, 1080), "-b:v 185M -flags +ildct", P8, 2, false, 1243, MOV),
        // DNxHD: 1440x1080 (1244 and 1259) and the 720p family
        case("1244_1440_1080i", "25", (1440, 1080), "-b:v 120M -flags +ildct", P8, 2, true, 1244, MOV),
        case("1259_1440_1080p", "25", (1440, 1080), "-b:v 63M", P8, 2, false, 1259, MOV),
        case("1250_720p_10bit", "30000/1001", (1280, 720), "-b:v 90M", P10, 2, true, 1250, MOV),
        case("1251_720p_8bit", "30000/1001", (1280, 720), "-b:v 90M", P8, 2, false, 1251, MOV),
        case("1252_720p_8bit_low", "30000/1001", (1280, 720), "-b:v 60M", P8, 2, true, 1252, MKV),
        case("1258_960_720p", "30000/1001", (960, 720), "-b:v 42M", P8, 2, false, 1258, MOV),
        // DNxHR
        case("hr_lb", "25", (320, 180), "-profile:v dnxhr_lb", P8, 4, false, 1274, ALL),
        case("hr_lb_noisy", "25", (256, 144), "-profile:v dnxhr_lb", P8, 4, true, 1274, MKV),
        case("hr_sq", "25", (320, 180), "-profile:v dnxhr_sq", P8, 4, false, 1273, ALL),
        case("hr_sq_odd_size", "25", (258, 122), "-profile:v dnxhr_sq", P8, 4, true, 1273, &["mov", "avi"]),
        case("hr_hq", "25", (320, 180), "-profile:v dnxhr_hq", P8, 4, false, 1272, ALL),
        case("hr_hq_noisy", "25", (256, 120), "-profile:v dnxhr_hq", P8, 4, true, 1272, MOV),
        case("hr_hq_odd_size", "25", (258, 122), "-profile:v dnxhr_hq", P8, 3, true, 1272, MKV),
        case("hr_hqx", "25", (320, 180), "-profile:v dnxhr_hqx", P10, 4, false, 1271, ALL),
        case("hr_hqx_noisy_odd", "25", (262, 126), "-profile:v dnxhr_hqx", P10, 4, true, 1271, &["mov", "mkv"]),
        case("hr_444", "25", (320, 180), "-profile:v dnxhr_444", "yuv444p10le", 4, false, 1270, ALL),
        case("hr_444_noisy_odd", "25", (260, 124), "-profile:v dnxhr_444", "yuv444p10le", 4, true, 1270, &["mov", "mkv"]),
        // taller than 1088 lines: more than 68 macroblock rows, so the row index is longer than 640 bytes
        case("hr_lb_tall", "25", (256, 1104), "-profile:v dnxhr_lb", P8, 2, true, 1274, MOV),
        case("hr_hqx_tall", "25", (256, 1090), "-profile:v dnxhr_hqx", P10, 2, false, 1271, MKV),
        case("hr_hqx_flat", "25", (256, 128), "-profile:v dnxhr_hqx", P10, 2, false, 1271, MOV),
        case("hr_hq_flat", "25", (256, 128), "-profile:v dnxhr_hq", P8, 2, false, 1272, MOV),
        // the smallest picture FFmpeg encodes
        case("hr_smallest", "25", (256, 120), "-profile:v dnxhr_sq", P8, 3, true, 1273, MOV),
    ]
}

fn source(c: &Case) -> String {
    let base = format!("testsrc2=size={}x{}:rate={}", c.size.0, c.size.1, c.rate);
    // a flat picture has only DC coefficients
    if c.name.contains("flat") {
        return format!("color=c=0x406080:size={}x{}:rate={}", c.size.0, c.size.1, c.rate);
    }
    if c.noisy {
        format!("{base},noise=alls=30:allf=t")
    } else {
        base
    }
}

fn encode(dir: &Path, c: &Case, container: &str) -> Option<PathBuf> {
    let file = dir.join(format!("{}.{container}", c.name));
    let src = source(c);
    let n = c.frames.to_string();
    let mut args = vec!["-f", "lavfi", "-i", &src, "-frames:v", &n, "-c:v", "dnxhd"];
    args.extend(c.enc.split_whitespace());
    args.extend(["-pix_fmt", c.pix, file.to_str().unwrap()]);
    ffmpeg(&args).then_some(file)
}

/// FFmpeg's decode of `file`, as raw frames of `pix`.
fn reference_decode(dir: &Path, name: &str, file: &Path, pix: &str) -> Vec<u8> {
    let raw = dir.join(format!("{name}-{}.raw", file.extension().unwrap().to_str().unwrap()));
    assert!(
        ffmpeg(&["-cpuflags", "0", "-flags", "+bitexact", "-idct", "simple", "-i", file.to_str().unwrap(), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix, raw.to_str().unwrap()]),
        "decoding {name} with FFmpeg"
    );
    std::fs::read(&raw).unwrap()
}

fn out_format(name: &str) -> PixelFormat {
    match name {
        "yuv422p" => PixelFormat::Yuv422p,
        "yuv422p10le" => PixelFormat::Yuv422p10,
        "yuv422p12le" => PixelFormat::Yuv422p12,
        "yuv444p10le" => PixelFormat::Yuv444p10,
        "yuv444p12le" => PixelFormat::Yuv444p12,
        other => panic!("{other}"),
    }
}

struct Decoded {
    codec: CodecId,
    pix_fmt: PixelFormat,
    size: (u32, u32),
    cid: Option<u32>,
    frames: Vec<(PixelFormat, Vec<u8>)>,
    every_packet_is_key: bool,
}

/// IronAV's decode of `file`; `legacy_hqx` uses the CID 1241 weights for HQX, as FFmpeg 9.0 and before.
fn decode(file: &Path, legacy_hqx: bool) -> Result<Decoded, String> {
    let mut demux = ironav_formats::open_demuxer(file).map_err(|e| format!("{e:?}"))?;
    let (i, stream) = demux.streams().iter().enumerate().find(|(_, s)| matches!(s.params, StreamParams::Video { .. })).map(|(i, s)| (i, s.clone())).ok_or("no video stream")?;
    let StreamParams::Video { width, height, pix_fmt, .. } = stream.params else { unreachable!() };
    let mut dec: Box<dyn ironav_core::Decoder> = if legacy_hqx { Box::new(ironav_codec::dnxhd::DnxhdDecoder::with_legacy_hqx_weights()) } else { ironav_codec::new_decoder_for(&stream).map_err(|e| format!("{e:?}"))? };
    let (mut frames, mut cid, mut key) = (Vec::new(), None, true);
    while let Some(p) = demux.read_packet().map_err(|e| format!("{e:?}"))? {
        if p.stream != i {
            continue;
        }
        cid = cid.or(ironav_codec::dnxhd::compression_id(&p.data));
        key &= ironav_formats::is_keyframe(stream.codec, &p.data).unwrap_or(true);
        for f in dec.decode(&p).map_err(|e| format!("{e:?}"))? {
            let Frame::Video(v) = f else { panic!("video expected") };
            assert_eq!((v.width, v.height), (width, height));
            frames.push((v.pix_fmt, v.planes.concat()));
        }
    }
    for f in dec.flush().map_err(|e| format!("{e:?}"))? {
        let Frame::Video(v) = f else { panic!("video expected") };
        assert_eq!((v.width, v.height), (width, height));
        frames.push((v.pix_fmt, v.planes.concat()));
    }
    Ok(Decoded { codec: stream.codec, pix_fmt, size: (width, height), cid, frames, every_packet_is_key: key })
}

fn first_difference(got: &[u8], want: &[u8]) -> String {
    let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0);
    format!("byte {at} ({n} bytes differ; {:?} against {:?})", &got[at..(at + 8).min(got.len())], &want[at..(at + 8).min(want.len())])
}

fn run_case(dir: &Path, c: &Case) -> (usize, Vec<String>) {
    let (mut done, mut failures) = (0, Vec::new());
    for &container in c.containers {
        let label = format!("{} ({container})", c.name);
        let Some(file) = encode(dir, c, container) else {
            eprintln!("{label}: skipped, FFmpeg cannot make it");
            continue;
        };
        let want = reference_decode(dir, c.name, &file, c.pix);
        let mut d = match decode(&file, false) {
            Ok(d) => d,
            Err(e) => {
                failures.push(format!("{label}: decode error {e}"));
                continue;
            }
        };
        // FFmpeg corrected CID 1271's weights after 9.0: a file from an older one is compared with the old weights
        let mut legacy = false;
        if d.cid == Some(1271) && d.frames.iter().flat_map(|(_, b)| b.iter()).copied().ne(want.iter().copied()) {
            if let Ok(old) = decode(&file, true) {
                legacy = true;
                d = old;
            }
        }
        let fmt = out_format(c.pix);
        let frame_bytes = fmt.frame_bytes(c.size.0 as usize, c.size.1 as usize);
        let mut problems = Vec::new();
        if d.codec != CodecId::Dnxhd {
            problems.push(format!("the stream is {:?}", d.codec));
        }
        if d.size != c.size {
            problems.push(format!("the size is {:?}", d.size));
        }
        if d.pix_fmt != fmt {
            problems.push(format!("the stream says {:?}, not {fmt:?}", d.pix_fmt));
        }
        if d.cid != Some(c.cid) {
            problems.push(format!("the compression ID is {:?}, not {}", d.cid, c.cid));
        }
        if !d.every_packet_is_key {
            problems.push("a packet is not a key frame".to_string());
        }
        if d.frames.len() != c.frames as usize {
            problems.push(format!("{} frames", d.frames.len()));
        }
        if d.frames.iter().any(|(f, _)| *f != fmt) {
            problems.push("a frame has another format".to_string());
        }
        let got: Vec<u8> = d.frames.into_iter().flat_map(|(_, b)| b).collect();
        if want.len() != frame_bytes * c.frames as usize {
            problems.push(format!("FFmpeg's decode is {} bytes, not {}", want.len(), frame_bytes * c.frames as usize));
        } else if got != want {
            problems.push(format!("differs from FFmpeg at {}", first_difference(&got, &want)));
        }
        if problems.is_empty() {
            println!("{label}: {} frames, byte-identical to FFmpeg{}", c.frames, if legacy { " (the CID 1271 weights of FFmpeg 9.0 and before)" } else { "" });
            done += 1;
        } else {
            println!("{label}: {problems:?}");
            failures.push(format!("{label}: {problems:?}"));
        }
    }
    (done, failures)
}

#[test]
fn dnxhd_matches_ffmpeg() {
    if !available() {
        eprintln!("skipped: no ffmpeg with a dnxhd encoder and decoder");
        return;
    }
    let dir = scratch("cases");
    // DNXHD_ONLY=text runs the cases whose name has it (for working on one)
    let only = std::env::var("DNXHD_ONLY").unwrap_or_default();
    let all: Vec<Case> = cases().into_iter().filter(|c| c.name.contains(&only)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new((0usize, Vec::<String>::new()));
    // the cases are independent, and partly wait on FFmpeg: a few at a time
    std::thread::scope(|s| {
        for _ in 0..3 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let Some(c) = all.get(i) else { break };
                let (d, f) = run_case(&dir, c);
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

/// DNxHR 444 made from RGB (`gbrp10le`) has no colour transform, and IronAV has no planar RGB format at
/// 10 bits: the decoder says so, with an error that names the cause.
#[test]
fn rgb_dnxhr_444_is_refused_clearly() {
    if !available() {
        eprintln!("skipped: no ffmpeg with a dnxhd encoder and decoder");
        return;
    }
    let dir = scratch("rgb");
    let file = dir.join("rgb.mov");
    let ok = ffmpeg(&["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=25", "-frames:v", "2", "-c:v", "dnxhd", "-profile:v", "dnxhr_444", "-pix_fmt", "gbrp10le", file.to_str().unwrap()]);
    if ok {
        let mut demux = ironav_formats::open_demuxer(&file).unwrap();
        let stream = demux.streams()[0].clone();
        let mut dec = ironav_codec::new_decoder_for(&stream).unwrap();
        let p = demux.read_packet().unwrap().unwrap();
        let e = dec.decode(&p).unwrap_err();
        assert_eq!(e.code, ironav_core::ErrorCode::UnsupportedFormat);
        assert!(e.message.contains("RGB"), "{}", e.message);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A damaged DNxHD or DNxHR stream is an error from the decoder (or decodes to something), never a panic.
#[test]
fn damaged_dnxhd_does_not_panic() {
    if !available() {
        eprintln!("skipped: no ffmpeg with a dnxhd encoder and decoder");
        return;
    }
    let dir = scratch("damage");
    let all = cases();
    for name in ["hr_hq_noisy", "hr_hqx_noisy_odd", "hr_444_noisy_odd", "hr_lb_noisy"] {
        let c = all.iter().find(|c| c.name == name).unwrap();
        let Some(file) = encode(&dir, c, "mkv") else { continue };
        let mut demux = ironav_formats::open_demuxer(&file).unwrap();
        let stream = demux.streams()[0].clone();
        let mut packets = Vec::new();
        while let Some(p) = demux.read_packet().unwrap() {
            packets.push(p);
        }
        let mut seed = 777u32;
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
                        for _ in 0..4 {
                            let at = next() as usize % p.data.len();
                            p.data[at] ^= (next() & 0xFF) as u8 | 1;
                        }
                    }
                    1 => p.data.truncate(next() as usize % p.data.len()),
                    _ => {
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
