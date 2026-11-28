//! TTA (True Audio) clips made with FFmpeg's encoder when the test runs, decode through the `.tta`
//! and Matroska readers and IronAV's decoder to exactly what FFmpeg's decoder makes of them: 8, 16 and
//! 24-bit samples, mono, stereo, 3 and 6 channels, several rates, signals with noise, bursts, full-scale
//! squares and silence, over one frame and several (a frame is `256 * rate / 245` samples). Also the
//! duration and times from the seek table, seeking, an ID3v2 tag in front of the file, a password-
//! protected header and damaged files. Skipped without `ffmpeg` on PATH.

use ironav_core::{Demuxer, ErrorCode, Frame, Packet, StreamInfo};
use std::path::{Path, PathBuf};
use std::process::Command;

mod common;

fn ffmpeg(args: &[&str]) -> bool {
    match Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status() {
        Ok(s) if s.success() => true,
        Ok(s) => {
            eprintln!("ffmpeg {args:?} exited with {s}");
            false
        }
        Err(e) => {
            eprintln!("ffmpeg could not run: {e}");
            false
        }
    }
}

fn have_ffmpeg() -> bool {
    common::ffmpeg_version().is_some() || Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success())
}

fn scratch(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("tta-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[derive(Clone, Copy, Debug)]
enum Sig {
    ToneNoise,
    Bursts,
    Square,
    Silence,
}

fn expr(sig: Sig, k: usize) -> String {
    let f = 220 * (k + 1);
    match sig {
        Sig::ToneNoise => format!("0.45*sin(2*PI*{f}*t)+0.25*(random({k})-0.5)+0.1*sin(2*PI*{}*t)", f * 7),
        Sig::Bursts => format!("if(lt(mod(t,0.2),0.07),0.6*sin(2*PI*{f}*t)+0.1*(random({k})-0.5),0)"),
        Sig::Square => format!("if(gt(sin(2*PI*{}*t),0),1,-1)", 30 + 7 * k),
        Sig::Silence => "0".to_string(),
    }
}

#[derive(Clone, Copy, Debug)]
enum Depth {
    U8,
    S16,
    S24,
}

impl Depth {
    fn args(self) -> &'static [&'static str] {
        match self {
            Depth::U8 => &["-sample_fmt", "u8"],
            Depth::S16 => &["-sample_fmt", "s16"],
            Depth::S24 => &["-sample_fmt", "s32"],
        }
    }
    /// FFmpeg's raw format of the decode, and the factor from IronAV's samples to its integers.
    fn raw(self) -> (&'static str, f64) {
        match self {
            Depth::U8 => ("u8", 128.0),
            Depth::S16 => ("s16le", 32768.0),
            Depth::S24 => ("s32le", 2147483648.0),
        }
    }
}

struct Case {
    name: String,
    sig: Sig,
    channels: usize,
    depth: Depth,
    rate: u32,
    seconds: f64,
}

fn layout(channels: usize) -> &'static str {
    match channels {
        1 => "mono",
        2 => "stereo",
        3 => "3.0",
        _ => "5.1",
    }
}

fn encode(dir: &Path, c: &Case) -> Option<PathBuf> {
    let out = dir.join(format!("{}.tta", c.name));
    let exprs: Vec<String> = (0..c.channels).map(|k| expr(c.sig, k)).collect();
    let source = format!("aevalsrc=exprs='{}':s={}:d={}:c={}", exprs.join("|"), c.rate, c.seconds, layout(c.channels));
    let mut args: Vec<&str> = vec!["-f", "lavfi", "-i", &source, "-c:a", "tta"];
    args.extend(c.depth.args());
    args.push(out.to_str().unwrap());
    ffmpeg(&args).then_some(out)
}

/// FFmpeg's decode of `file` to raw integers.
fn reference(dir: &Path, name: &str, file: &Path, depth: Depth) -> Option<Vec<i64>> {
    let (fmt, _) = depth.raw();
    let out = dir.join(format!("{name}.{fmt}"));
    if !ffmpeg(&["-i", file.to_str().unwrap(), "-f", fmt, out.to_str().unwrap()]) {
        return None;
    }
    let bytes = std::fs::read(&out).unwrap();
    Some(match depth {
        Depth::U8 => bytes.iter().map(|&b| b as i64).collect(),
        Depth::S16 => bytes.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as i64).collect(),
        Depth::S24 => bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b) as i64).collect(),
    })
}

/// IronAV's decode of every packet from the demuxer's position, as FFmpeg's integers, and each packet's (pts, duration).
fn decode_all(demux: &mut dyn Demuxer, stream: &StreamInfo, depth: Depth) -> (Vec<i64>, Vec<(i64, i64)>) {
    let mut dec = ironav_codec::new_decoder_for(stream).unwrap();
    let scale = depth.raw().1;
    let (mut out, mut times) = (Vec::new(), Vec::new());
    while let Some(p) = demux.read_packet().unwrap() {
        let p: Packet = p;
        times.push((p.pts, p.duration));
        for f in dec.decode(&p).unwrap() {
            let Frame::Audio(a) = f else { panic!("audio expected") };
            out.extend(a.samples.iter().map(|&s| {
                let v = s * scale;
                assert_eq!(v, v.round(), "a sample is not a whole number of the depth's units");
                if matches!(depth, Depth::U8) { v as i64 + 128 } else { v as i64 }
            }));
        }
    }
    (out, times)
}

fn decode_file(file: &Path, depth: Depth) -> (Vec<i64>, StreamInfo, Vec<(i64, i64)>) {
    let mut demux = ironav_formats::open_demuxer(file).unwrap();
    let stream = demux.streams()[0].clone();
    let (samples, times) = decode_all(demux.as_mut(), &stream, depth);
    (samples, stream, times)
}

fn first_difference(got: &[i64], want: &[i64]) -> Option<usize> {
    (0..got.len().max(want.len())).find(|&i| got.get(i) != want.get(i))
}

fn run_case(dir: &Path, c: &Case) -> (Vec<String>, usize) {
    let (mut failures, mut ran) = (Vec::new(), 0);
    let Some(file) = encode(dir, c) else {
        eprintln!("{:>34}: FFmpeg's encoder refused the case", c.name);
        return (failures, 0);
    };
    let mkv = dir.join(format!("{}.mkv", c.name));
    let have_mkv = ffmpeg(&["-i", file.to_str().unwrap(), "-c", "copy", mkv.to_str().unwrap()]);
    let Some(want) = reference(dir, &c.name, &file, c.depth) else {
        return (vec![format!("{}: FFmpeg could not decode its own clip", c.name)], 0);
    };
    for (kind, path) in [("tta", Some(&file)), ("mkv", have_mkv.then_some(&mkv))] {
        let Some(path) = path else {
            failures.push(format!("{} {kind}: FFmpeg could not remux", c.name));
            continue;
        };
        let (got, stream, times) = decode_file(path, c.depth);
        let ironav_core::StreamParams::Audio { sample_rate, channels } = stream.params else { panic!("audio stream") };
        let mut problems = Vec::new();
        if sample_rate != c.rate || channels as usize != c.channels {
            problems.push(format!("parameters {sample_rate} Hz {channels} ch"));
        }
        if let Some(i) = first_difference(&got, &want) {
            problems.push(format!("first difference at sample {i} (IronAV {} samples, FFmpeg {})", got.len(), want.len()));
        }
        let frames = (got.len() / c.channels) as i64;
        // the .tta reader's times are exact (frame by frame, the last one short); Matroska's follow its
        // timestamps, but the packets still add up to the samples
        let mut next = 0;
        for &(pts, dur) in &times {
            if kind == "tta" && pts != next {
                problems.push(format!("a packet at {pts}, {next} expected"));
                break;
            }
            next = pts + dur;
        }
        if next != frames {
            problems.push(format!("packets add up to {next} frames, {frames} decoded"));
        }
        if stream.duration != Some(frames) {
            problems.push(format!("duration {:?}, {frames} decoded", stream.duration));
        }
        eprintln!("{:>34} {kind:>3}: {} samples {}", c.name, got.len(), if problems.is_empty() { "identical".to_string() } else { problems.join(", ") });
        failures.extend(problems.into_iter().map(|p| format!("{} {kind}: {p}", c.name)));
        ran += 1;
    }
    (failures, ran)
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut add = |sig: Sig, channels: usize, depth: Depth, rate: u32, seconds: f64| {
        let name = format!("{sig:?}_{depth:?}_{channels}ch_{rate}");
        v.push(Case { name, sig, channels, depth, rate, seconds });
    };
    for depth in [Depth::U8, Depth::S16, Depth::S24] {
        // a second or so is one frame; more are several, the last short
        add(Sig::ToneNoise, 2, depth, 44100, 2.5);
        add(Sig::ToneNoise, 1, depth, 22050, 2.3);
        add(Sig::Bursts, 2, depth, 8000, 3.1);
        add(Sig::Square, 1, depth, 16000, 1.2);
        add(Sig::Square, 2, depth, 48000, 0.5);
    }
    // more channels
    for depth in [Depth::S16, Depth::S24] {
        add(Sig::ToneNoise, 3, depth, 22050, 1.3);
        add(Sig::Bursts, 6, depth, 11025, 2.2);
    }
    // silence, and a clip of a few samples
    add(Sig::Silence, 2, Depth::S16, 44100, 1.5);
    add(Sig::Silence, 1, Depth::U8, 8000, 0.5);
    add(Sig::ToneNoise, 2, Depth::S16, 8000, 0.01);
    // exactly a whole number of frames (8000 Hz: 8359 samples a frame is not whole, so 245 Hz-aligned rates)
    add(Sig::ToneNoise, 1, Depth::S16, 24500, 2.0 * 256.0 / 245.0);
    v
}

#[test]
fn tta_matches_ffmpeg() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("cmp");
    let list = cases();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let Some(c) = list.get(i) else { break };
                let r = run_case(&dir, c);
                results.lock().unwrap().push(r);
            });
        }
    });
    let (mut ran, mut failures) = (0, Vec::new());
    for (f, n) in results.into_inner().unwrap() {
        failures.extend(f);
        ran += n;
    }
    eprintln!("{ran} files compared");
    assert!(failures.is_empty(), "differences from FFmpeg: {failures:#?}");
    assert!(ran >= list.len() * 2 * 9 / 10, "too few cases ran ({ran})");
    let _ = std::fs::remove_dir_all(&dir);
}

fn one_file(dir: &Path, name: &str, seconds: f64) -> Option<PathBuf> {
    encode(dir, &Case { name: name.into(), sig: Sig::ToneNoise, channels: 2, depth: Depth::S16, rate: 44100, seconds })
}

#[test]
fn seeking_lands_on_a_frame_and_matches_a_full_read() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("seek");
    let file = one_file(&dir, "seek", 4.0).expect("FFmpeg encodes the file");
    let mkv = dir.join("seek.mkv");
    assert!(ffmpeg(&["-i", file.to_str().unwrap(), "-c", "copy", mkv.to_str().unwrap()]));
    let (full, stream, _) = decode_file(&file, Depth::S16);
    let frame_len = 256 * 44100 / 245;
    assert_eq!(stream.duration, Some(4 * 44100), "duration from the header");
    for path in [&file, &mkv] {
        let mut demux = ironav_formats::open_demuxer(path).unwrap();
        let landed = demux.seek(2.5).unwrap();
        // the frame that holds 2.5 s starts at 2 frames
        assert!((landed - 2.0 * frame_len as f64 / 44100.0).abs() < 0.01 || path == &mkv, "{path:?}: landed at {landed}");
        let (tail, times) = decode_all(demux.as_mut(), &stream, Depth::S16);
        let skipped = full.len() - tail.len();
        assert_eq!(&full[skipped..], &tail[..], "{path:?}: the tail after a seek differs");
        assert_eq!(skipped as i64 / 2, times[0].0, "{path:?}: the first packet's time is the samples skipped");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_id3v2_tag_in_front_is_skipped() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("id3");
    let file = one_file(&dir, "plain", 1.5).expect("FFmpeg encodes the file");
    let bytes = std::fs::read(&file).unwrap();
    // an ID3v2.3 tag with a title frame
    let body = b"\0hello tta\0pad";
    let frame = [b"TIT2".as_slice(), &(body.len() as u32).to_be_bytes(), &[0, 0], body].concat();
    let mut tagged = [b"ID3\x03\0\0".as_slice(), &[0, 0, 0, frame.len() as u8]].concat();
    tagged.extend(&frame);
    tagged.extend(&bytes);
    let tagged_path = dir.join("tagged.tta");
    std::fs::write(&tagged_path, &tagged).unwrap();
    let (a, sa, _) = decode_file(&file, Depth::S16);
    let (b, sb, _) = decode_file(&tagged_path, Depth::S16);
    assert_eq!(a, b);
    assert_eq!(sa.duration, sb.duration);
    // FFmpeg reads it too
    let want = reference(&dir, "tagged", &tagged_path, Depth::S16).expect("FFmpeg reads the tagged file");
    assert_eq!(first_difference(&b, &want), None);
    // and a tag after the frames (an ID3v1 block) changes nothing
    let mut trailed = bytes.clone();
    trailed.extend(b"TAG");
    trailed.extend(vec![0u8; 125]);
    let trailed_path = dir.join("trailed.tta");
    std::fs::write(&trailed_path, &trailed).unwrap();
    assert_eq!(decode_file(&trailed_path, Depth::S16).0, a);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_password_protected_header_is_refused_with_a_clear_error() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("enc");
    let file = one_file(&dir, "enc", 0.5).expect("FFmpeg encodes the file");
    let mut bytes = std::fs::read(&file).unwrap();
    bytes[4] = 2; // the format: encrypted
    let path = dir.join("encrypted.tta");
    std::fs::write(&path, &bytes).unwrap();
    let e = ironav_formats::open_demuxer(&path).err().expect("an error");
    assert_eq!(e.code, ErrorCode::UnsupportedFormat);
    assert!(e.message.contains("password") || e.message.contains("encrypted"), "{}", e.message);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn damaged_files_are_errors_not_panics() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("bad");
    let file = one_file(&dir, "bad", 1.2).expect("FFmpeg encodes the file");
    let bytes = std::fs::read(&file).unwrap();
    // cut at many points, and with flipped bytes in the header, the table and the frames: no panics
    let mut cuts: Vec<usize> = (0..60).collect();
    cuts.extend((60..bytes.len()).step_by(bytes.len() / 40 + 1));
    for (n, cut) in cuts.into_iter().enumerate() {
        let path = dir.join(format!("cut{n}.tta"));
        std::fs::write(&path, &bytes[..cut]).unwrap();
        if let Ok(mut d) = ironav_formats::open_demuxer(&path) {
            let stream = d.streams()[0].clone();
            let mut dec = ironav_codec::new_decoder_for(&stream).unwrap();
            while let Ok(Some(p)) = d.read_packet() {
                let _ = dec.decode(&p);
            }
        }
    }
    for at in [4, 6, 8, 10, 14, 22, 30, 200, 4000] {
        let mut b = bytes.clone();
        let i = at.min(b.len() - 1);
        b[i] ^= 0xA5;
        let path = dir.join(format!("flip{at}.tta"));
        std::fs::write(&path, &b).unwrap();
        if let Ok(mut d) = ironav_formats::open_demuxer(&path) {
            if let Ok(mut dec) = ironav_codec::new_decoder_for(&d.streams()[0].clone()) {
                while let Ok(Some(p)) = d.read_packet() {
                    let _ = dec.decode(&p);
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
