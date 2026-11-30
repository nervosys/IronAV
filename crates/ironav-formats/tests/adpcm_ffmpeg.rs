//! G.711 (A-law, mu-law) and ADPCM (IMA WAV, Microsoft, Yamaha, IMA QuickTime and Flash) clips, made
//! with FFmpeg when the test runs, decode through IronAV's readers and decoders to exactly what
//! FFmpeg's decoder makes of them: the same 16-bit samples, the same count, and times that follow
//! the sample count. WAV, AVI, Matroska, CAF, AIFF-C and FLV, mono and stereo, at several rates; also
//! a file cut in the middle of a block, and seeking. MOV files with `alaw`, `ulaw` and `ima4` sample
//! entries are compared as well. Skipped without `ffmpeg` on PATH.
//!
//! Not covered: RTP (its depacketiser already turns G.711 into PCM), and the 2, 3 and 5-bit IMA WAV
//! forms (FFmpeg has no encoder for them; the decoder is unit-tested only).

use ironav_core::{Demuxer, Frame, Packet, StreamInfo};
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
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("adpcm-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The lavfi expression of channel `k`: a tone and noise, a different tone on each channel.
fn expr(k: usize) -> String {
    let f = 220 * (k + 1);
    format!("0.45*sin(2*PI*{f}*t)+0.25*(random({k})-0.5)+0.1*sin(2*PI*{}*t)", f * 7)
}

struct Case {
    name: String,
    codec: &'static str,
    ext: &'static str,
    channels: usize,
    rate: u32,
    seconds: f64,
    extra: Vec<&'static str>,
}

fn encode(dir: &Path, c: &Case) -> Option<PathBuf> {
    let out = dir.join(format!("{}.{}", c.name, c.ext));
    let exprs: Vec<String> = (0..c.channels).map(expr).collect();
    let layout = if c.channels == 1 { "mono" } else { "stereo" };
    let source = format!("aevalsrc=exprs='{}':s={}:d={}:c={layout}", exprs.join("|"), c.rate, c.seconds);
    let mut args: Vec<&str> = vec!["-f", "lavfi", "-i", &source, "-c:a", c.codec];
    args.extend(&c.extra);
    args.push(out.to_str().unwrap());
    ffmpeg(&args).then_some(out)
}

/// FFmpeg's decode of `file` to interleaved 16-bit samples.
fn reference(dir: &Path, name: &str, file: &Path) -> Option<Vec<i16>> {
    let out = dir.join(format!("{name}.s16le"));
    if !ffmpeg(&["-i", file.to_str().unwrap(), "-f", "s16le", out.to_str().unwrap()]) {
        return None;
    }
    let bytes = std::fs::read(&out).unwrap();
    Some(bytes.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect())
}

/// Every packet of the file: (pts, duration), and the decoded samples with the stream.
fn decode_file(file: &Path) -> (Vec<i16>, StreamInfo, Vec<(i64, i64)>) {
    let mut demux = ironav_formats::open_demuxer(file).unwrap();
    let stream = demux.streams()[0].clone();
    let (samples, times) = decode_all(demux.as_mut(), &stream);
    (samples, stream, times)
}

fn decode_all(demux: &mut dyn Demuxer, stream: &StreamInfo) -> (Vec<i16>, Vec<(i64, i64)>) {
    let mut dec = ironav_codec::new_decoder_for(stream).unwrap();
    let (mut out, mut times) = (Vec::new(), Vec::new());
    while let Some(p) = demux.read_packet().unwrap() {
        let p: Packet = p;
        times.push((p.pts, p.duration));
        for f in dec.decode(&p).unwrap() {
            let Frame::Audio(a) = f else { panic!("audio expected") };
            // the decoders give the 16-bit value over 32768, exactly
            out.extend(a.samples.iter().map(|&s| {
                let v = s * 32768.0;
                assert_eq!(v, v.round(), "a sample is not a whole 16-bit value");
                v as i16
            }));
        }
    }
    (out, times)
}

fn first_difference(got: &[i16], want: &[i16]) -> Option<usize> {
    (0..got.len().max(want.len())).find(|&i| got.get(i) != want.get(i))
}

/// Runs one case: the failures, a report line and whether a file was compared.
fn run_case(dir: &Path, c: &Case) -> (Vec<String>, bool) {
    let Some(file) = encode(dir, c) else {
        eprintln!("{:>34}: FFmpeg could not make the clip", c.name);
        return (Vec::new(), false);
    };
    let Some(want) = reference(dir, &c.name, &file) else {
        return (vec![format!("{}: FFmpeg could not decode its own clip", c.name)], false);
    };
    let (got, stream, times) = decode_file(&file);
    let ironav_core::StreamParams::Audio { sample_rate, channels } = stream.params else { panic!("audio stream") };
    let mut problems = Vec::new();
    // a MOV says its last IMA QuickTime block lasts only as long as the audio does, and IronAV decodes
    // that much; FFmpeg's decode goes on to the end of the block, with samples of padding
    let want = if c.codec == "adpcm_ima_qt" && c.ext == "mov" {
        if want.len() < got.len() || want.len() - got.len() >= 64 * c.channels {
            problems.push(format!("IronAV decoded {} samples, FFmpeg {}", got.len(), want.len()));
        }
        &want[..got.len().min(want.len())]
    } else {
        &want[..]
    };
    if sample_rate != c.rate || channels as usize != c.channels {
        problems.push(format!("parameters {sample_rate} Hz {channels} ch"));
    }
    if let Some(i) = first_difference(&got, want) {
        problems.push(format!("first difference at sample {i} (IronAV {} samples, FFmpeg {})", got.len(), want.len()));
    }
    let frames = (got.len() / c.channels) as i64;
    // timestamps: the packets follow each other, from zero, and count what the decoder makes
    // (FLV and Matroska take their times from the container, in milliseconds, so only the first is checked)
    let container_times = matches!(c.ext, "flv" | "mkv");
    if times.first().is_some_and(|t| t.0 != 0) {
        problems.push(format!("the first packet is at {}", times[0].0));
    }
    if !container_times {
        let mut next = 0;
        for &(pts, dur) in &times {
            if pts != next {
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
    }
    eprintln!("{:>34}: {} samples {}", c.name, got.len(), if problems.is_empty() { "identical".to_string() } else { problems.join(", ") });
    (problems.into_iter().map(|p| format!("{}: {p}", c.name)).collect(), true)
}

/// Whether the local FFmpeg decodes 4-bit IMA WAV with the IMA step arithmetic. Before 8.1 (f11422f1a6,
/// "improve decoding output for 4-bit ADPCM IMA WAV") it used `adpcm_ima_expand_nibble`'s multiply-and-shift
/// approximation, whose samples differ by a little; IronAV decodes as 8.1 and later do.
fn ffmpeg_ima_wav_exact() -> bool {
    common::ffmpeg_at_least(8, 1)
}

fn cases() -> Vec<Case> {
    let ima_wav = ffmpeg_ima_wav_exact();
    let mut v = Vec::new();
    let mut add = |codec: &'static str, ext: &'static str, channels: usize, rate: u32, seconds: f64, extra: &[&'static str]| {
        if codec == "adpcm_ima_wav" && !ima_wav {
            return;
        }
        let name = format!("{codec}_{ext}_{channels}ch_{rate}{}", extra.join("").replace('-', "_"));
        v.push(Case { name, codec, ext, channels, rate, seconds, extra: extra.to_vec() });
    };
    // G.711 in every container that has it
    for codec in ["pcm_alaw", "pcm_mulaw"] {
        for ext in ["wav", "avi", "mkv", "caf", "aiff", "mov"] {
            add(codec, ext, 2, 22050, 0.5, &[]);
            add(codec, ext, 1, 8000, 0.7, &[]);
        }
        add(codec, "flv", 1, 8000, 0.6, &["-ar", "8000"]);
    }
    // ADPCM in the containers of WAVEFORMATEX
    for codec in ["adpcm_ima_wav", "adpcm_ms", "adpcm_yamaha"] {
        for ext in ["wav", "avi", "mkv"] {
            add(codec, ext, 2, 44100, 0.5, &[]);
            add(codec, ext, 1, 22050, 0.9, &[]);
            add(codec, ext, 1, 11025, 0.3, &[]);
        }
    }
    // block sizes
    for bs in ["256", "512", "2048"] {
        add("adpcm_ima_wav", "wav", 2, 44100, 0.4, &["-block_size", bs]);
        add("adpcm_ms", "wav", 1, 22050, 0.4, &["-block_size", bs]);
    }
    // IMA QuickTime in CAF and AIFF-C
    for ext in ["caf", "aiff", "mov"] {
        add("adpcm_ima_qt", ext, 2, 44100, 0.5, &[]);
        add("adpcm_ima_qt", ext, 1, 22050, 0.9, &[]);
    }
    // Flash ADPCM in FLV
    for (ch, rate) in [(1usize, 44100u32), (2, 44100), (1, 22050), (2, 11025), (1, 11025)] {
        add("adpcm_swf", "flv", ch, rate, 0.7, &[]);
    }
    v
}

#[test]
fn adpcm_and_g711_match_ffmpeg() {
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
    for (f, did) in results.into_inner().unwrap() {
        failures.extend(f);
        ran += did as usize;
    }
    eprintln!("{ran} files compared");
    assert!(failures.is_empty(), "differences from FFmpeg: {failures:#?}");
    assert!(ran >= list.len() * 9 / 10, "too few cases ran ({ran} of {})", list.len());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The file cut in the middle of a block: FFmpeg decodes the whole blocks and the cut one as far as it goes.
/// A MOV whose last `ima4` block has its full length in `stts`, its padding cut only by the edit list (as
/// FFmpeg 9.1 writes it; 9.0 shortens the last `stts` entry as well): made from a 9.0-style file by giving
/// the last block its 64 frames back. IronAV decodes as many samples as the edit shows, the same ones.
#[test]
fn an_edit_list_cuts_the_padding_of_the_last_ima4_block() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not on PATH; skipping");
        return;
    }
    let dir = scratch("ima4-elst");
    let mov = dir.join("a.mov");
    assert!(ffmpeg(&["-f", "lavfi", "-i", "sine=f=440:r=22050:d=0.9", "-c:a", "adpcm_ima_qt", mov.to_str().unwrap()]));
    let (want, stream, _) = decode_file(&mov);
    assert_eq!((want.len(), stream.duration), (19845, Some(19845)));
    let mut b = std::fs::read(&mov).unwrap();
    // the edit is taken only when the movie's time scale counts the track's samples exactly, as FFmpeg 9.0 and
    // later write it (22050 here); an older FFmpeg's movie time scale leaves nothing to test
    let timescale = |name: &[u8]| {
        let at = b.windows(4).position(|w| w == name).expect("a header box") + 4;
        let field = if b[at] == 1 { at + 20 } else { at + 12 };
        u32::from_be_bytes(b[field..field + 4].try_into().unwrap())
    };
    let (movie, media) = (timescale(b"mvhd"), timescale(b"mdhd"));
    if movie % media != 0 {
        eprintln!("this FFmpeg writes a movie time scale of {movie} for a track of {media}; skipping");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let at = b.windows(4).position(|w| w == b"stts").expect("an stts box") + 4;
    let entries = u32::from_be_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize;
    let last = at + 8 + (entries - 1) * 8;
    let (count, dur) = (u32::from_be_bytes(b[last..last + 4].try_into().unwrap()), u32::from_be_bytes(b[last + 4..last + 8].try_into().unwrap()));
    if (count, dur) != (1, 19845 % 64) {
        eprintln!("this FFmpeg writes the last block as ({count}, {dur}) already");
    }
    b[last + 4..last + 8].copy_from_slice(&64u32.to_be_bytes());
    let full = dir.join("full.mov");
    std::fs::write(&full, &b).unwrap();
    let (got, stream, times) = decode_file(&full);
    assert_eq!(stream.duration, Some(19845));
    assert_eq!(times.iter().map(|t| t.1).sum::<i64>(), 19845);
    assert_eq!(got.len(), want.len());
    assert!(got == want, "the samples differ at {:?}", first_difference(&got, &want));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_file_cut_in_a_block_decodes_as_ffmpeg_does() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("cut");
    let mut failures = Vec::new();
    for codec in ["adpcm_ima_wav", "adpcm_ms"] {
        if codec == "adpcm_ima_wav" && !ffmpeg_ima_wav_exact() {
            eprintln!("adpcm_ima_wav: not compared, FFmpeg before 8.1 decodes it with an approximation");
            continue;
        }
        for channels in [1usize, 2] {
            let c = Case { name: format!("cut_{codec}_{channels}"), codec, ext: "wav", channels, rate: 22050, seconds: 0.5, extra: vec!["-block_size", "512"] };
            let Some(file) = encode(&dir, &c) else { continue };
            let bytes = std::fs::read(&file).unwrap();
            // the data chunk starts after the header; cut 700 bytes of 512-byte blocks, then a few more
            let data_at = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
            for extra in [200usize, 4 * channels + 3, 7 * channels + 5, 1] {
                let cut = dir.join(format!("{}_{extra}.wav", c.name));
                std::fs::write(&cut, &bytes[..data_at + 512 * 3 + extra]).unwrap();
                let Some(want) = reference(&dir, &format!("{}_{extra}", c.name), &cut) else { continue };
                let (got, _, _) = decode_file(&cut);
                if let Some(i) = first_difference(&got, &want) {
                    failures.push(format!("{codec} {channels} ch, {extra} bytes into a block: difference at {i} (IronAV {} samples, FFmpeg {})", got.len(), want.len()));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Seeking: the packets from a seek decode to the tail of the full decode, for the codecs whose blocks
/// stand alone, and G.711.
#[test]
fn seeking_matches_a_full_decode() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("seek");
    for (codec, ext) in [("adpcm_ima_wav", "wav"), ("adpcm_ms", "wav"), ("pcm_alaw", "wav"), ("pcm_mulaw", "wav"), ("adpcm_ima_wav", "avi"), ("adpcm_ms", "mkv")] {
        let c = Case { name: format!("seek_{codec}_{ext}"), codec, ext, channels: 2, rate: 44100, seconds: 2.0, extra: vec![] };
        let Some(file) = encode(&dir, &c) else { continue };
        let (full, stream, _) = decode_file(&file);
        let mut demux = ironav_formats::open_demuxer(&file).unwrap();
        let landed = demux.seek(1.0).unwrap();
        assert!((0.5..=1.0).contains(&landed), "{codec} {ext}: landed at {landed}");
        let (tail, times) = decode_all(demux.as_mut(), &stream);
        let skipped = full.len() - tail.len();
        assert_eq!(&full[skipped..], &tail[..], "{codec} {ext}: the tail after a seek differs");
        let start = times.first().map_or(0, |t| t.0);
        if ext != "mkv" {
            assert_eq!(start * 2, skipped as i64, "{codec} {ext}: the first packet's time and the samples skipped");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
