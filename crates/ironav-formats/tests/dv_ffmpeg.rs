//! DV made with FFmpeg's `dvvideo` encoder when the test runs, as raw DV (`.dv`), AVI, MOV and Matroska, read
//! through those readers and decoded by IronAV to the same bytes as FFmpeg's own decode (`-idct simple`, the C
//! transform IronAV matches: on arm64 FFmpeg's default is a NEON one that rounds differently). The flavours
//! FFmpeg encodes: DV25 at 4:1:1 (525/60) and at 4:2:0 and 4:1:1 (625/50), DV50 at 4:2:2 (525/60 and 625/50), and
//! DVCPRO HD at 1080i50, 1080i60 and 720p50. Also checked: the frame count and timestamps against ffprobe, the
//! raw DV audio against FFmpeg's s16le decode, that a truncated or damaged file is read without a panic, and
//! that a seek lands on the frame asked for. Skipped without `ffmpeg` on PATH or without its `dvvideo` codec.

use ironav_core::{Frame, Rational, StreamParams};
use std::path::{Path, PathBuf};
use std::process::Command;

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().map(|s| s.success()).unwrap_or(false)
}

/// Whether FFmpeg and its DV encoder and decoder are there.
fn available() -> bool {
    let lists = |what: &str| Command::new("ffmpeg").args(["-hide_banner", what]).output().is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains(" dvvideo "));
    lists("-encoders") && lists("-decoders")
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ironav-dv-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Case {
    name: &'static str,
    size: (u32, u32),
    /// The frame rate, as FFmpeg takes it.
    rate: &'static str,
    /// The pixel format FFmpeg encodes and decodes, which picks the flavour.
    pix: &'static str,
    frames: usize,
}

const CASES: [Case; 8] = [
    Case { name: "dv25_ntsc_411", size: (720, 480), rate: "30000/1001", pix: "yuv411p", frames: 4 },
    Case { name: "dv25_pal_420", size: (720, 576), rate: "25", pix: "yuv420p", frames: 4 },
    Case { name: "dv25_pal_411", size: (720, 576), rate: "25", pix: "yuv411p", frames: 4 },
    Case { name: "dv50_ntsc", size: (720, 480), rate: "30000/1001", pix: "yuv422p", frames: 4 },
    Case { name: "dv50_pal", size: (720, 576), rate: "25", pix: "yuv422p", frames: 4 },
    Case { name: "dvhd_1080i50", size: (1440, 1080), rate: "25", pix: "yuv422p", frames: 4 },
    Case { name: "dvhd_1080i60", size: (1280, 1080), rate: "30000/1001", pix: "yuv422p", frames: 4 },
    Case { name: "dvhd_720p50", size: (960, 720), rate: "50", pix: "yuv422p", frames: 4 },
];

/// Encode `c` as `ext` (a container FFmpeg muxes DV in), with a noisy test picture and a stereo sine.
fn encode(dir: &Path, c: &Case, ext: &str) -> Option<PathBuf> {
    let file = dir.join(format!("{}.{ext}", c.name));
    let video = format!("testsrc2=size={}x{}:rate={},noise=alls=20:allf=t", c.size.0, c.size.1, c.rate);
    let n = c.frames.to_string();
    let ok = ffmpeg(&[
        "-f", "lavfi", "-i", &video, "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-frames:v", &n, "-shortest", "-map", "0:v", "-map", "1:a", "-c:v", "dvvideo", "-pix_fmt", c.pix, "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
        file.to_str()?,
    ]);
    ok.then_some(file)
}

/// FFmpeg's decode of the first video stream of `file`, as raw frames of `pix`.
fn ffmpeg_pictures(file: &Path, pix: &str) -> Vec<u8> {
    let raw = file.with_extension("video.raw");
    let ok = ffmpeg(&[
        "-cpuflags", "0", "-flags", "+bitexact", "-idct", "simple", "-i", file.to_str().unwrap(), "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix,
        raw.to_str().unwrap(),
    ]);
    assert!(ok, "decoding {} with FFmpeg", file.display());
    std::fs::read(raw).unwrap()
}

/// FFmpeg's decode of the first audio stream of `file`, as interleaved stereo s16le.
fn ffmpeg_audio(file: &Path) -> Vec<u8> {
    let raw = file.with_extension("audio.raw");
    let ok = ffmpeg(&["-i", file.to_str().unwrap(), "-map", "0:a:0", "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "2", raw.to_str().unwrap()]);
    assert!(ok, "decoding the audio of {} with FFmpeg", file.display());
    std::fs::read(raw).unwrap()
}

/// The frame times of the first video stream, as ffprobe gives them in seconds.
fn ffprobe_times(file: &Path) -> Option<Vec<f64>> {
    let out = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0"]).arg(file).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.trim().parse().ok()).collect())
}

/// IronAV's decode of the video of `file`: the frames' planes, the packets' timestamps, the stream's time
/// base and its pixel format's name.
struct Decoded {
    pix: String,
    frames: Vec<Vec<u8>>,
    pts: Vec<i64>,
    time_base: Rational,
}

fn decode_video(file: &Path) -> Decoded {
    let mut demux = ironav_formats::open_demuxer(file).expect("the file opens");
    let (i, stream) = demux.streams().iter().enumerate().find(|(_, s)| matches!(s.params, StreamParams::Video { .. })).map(|(i, s)| (i, s.clone())).expect("a video stream");
    let StreamParams::Video { pix_fmt, .. } = stream.params else { unreachable!() };
    let mut dec = ironav_codec::new_decoder_for(&stream).expect("a decoder");
    let (mut frames, mut pts) = (Vec::new(), Vec::new());
    while let Some(p) = demux.read_packet().expect("a packet") {
        if p.stream != i {
            continue;
        }
        pts.push(p.pts);
        for f in dec.decode(&p).expect("a frame") {
            let Frame::Video(v) = f else { panic!("a video frame expected") };
            frames.push(v.planes.concat());
        }
    }
    Decoded { pix: pix_fmt.name().to_string(), frames, pts, time_base: stream.time_base }
}

/// IronAV's audio of `file`: the first audio stream's packets, concatenated, with its rate and channels.
fn audio_of(file: &Path) -> (Vec<u8>, u32, u16) {
    let mut demux = ironav_formats::open_demuxer(file).expect("the file opens");
    let (i, rate, channels) = demux
        .streams()
        .iter()
        .enumerate()
        .find_map(|(i, s)| match s.params {
            StreamParams::Audio { sample_rate, channels } => Some((i, sample_rate, channels)),
            _ => None,
        })
        .expect("an audio stream");
    let mut data = Vec::new();
    while let Some(p) = demux.read_packet().expect("a packet") {
        if p.stream == i {
            data.extend_from_slice(&p.data);
        }
    }
    (data, rate, channels)
}

fn first_difference(got: &[u8], want: &[u8]) -> String {
    let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
    format!("first difference at byte {at} ({n} bytes differ, lengths {} and {})", got.len(), want.len())
}

#[test]
fn dv_matches_ffmpeg_in_every_flavour_and_container() {
    if !available() {
        eprintln!("skipped: no ffmpeg on PATH with the dvvideo codec");
        return;
    }
    let dir = scratch("pictures");
    for c in &CASES {
        for ext in ["dv", "avi", "mov", "mkv"] {
            let label = format!("{} ({ext})", c.name);
            let Some(file) = encode(&dir, c, ext) else {
                // the raw DV muxer takes no 720p (the other containers do)
                assert_eq!(ext, "dv", "{label}: FFmpeg cannot write it");
                eprintln!("{label}: skipped, FFmpeg's DV muxer does not take it");
                continue;
            };
            let want = ffmpeg_pictures(&file, c.pix);
            let got = decode_video(&file);
            assert_eq!(got.pix, c.pix, "{label}: pixel format");
            assert!(!got.frames.is_empty(), "{label}: no frames");
            let got_bytes: Vec<u8> = got.frames.concat();
            assert!(got_bytes == want, "{label}: pictures differ from FFmpeg's: {}", first_difference(&got_bytes, &want));
            // the timestamps: IronAV's packet times against ffprobe's, in seconds
            if let Some(times) = ffprobe_times(&file) {
                assert_eq!(times.len(), got.pts.len(), "{label}: packet count against ffprobe");
                let tb = got.time_base.num as f64 / got.time_base.den as f64;
                for (k, (t, p)) in times.iter().zip(&got.pts).enumerate() {
                    assert!((t - *p as f64 * tb).abs() < 1e-6, "{label}: packet {k} at {} s, ffprobe says {t} s", *p as f64 * tb);
                }
            } else {
                eprintln!("{label}: timestamps not checked, ffprobe is not on PATH");
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn raw_dv_audio_matches_ffmpeg_s16le() {
    if !available() {
        eprintln!("skipped: no ffmpeg on PATH with the dvvideo codec");
        return;
    }
    let dir = scratch("audio");
    for c in &CASES {
        let Some(file) = encode(&dir, c, "dv") else {
            eprintln!("{}: skipped, FFmpeg's DV muxer does not take it", c.name);
            continue;
        };
        let want = ffmpeg_audio(&file);
        let (got, rate, channels) = audio_of(&file);
        assert_eq!((rate, channels), (48000, 2), "{}: the audio's rate and channels", c.name);
        assert!(got == want, "{}: audio differs from FFmpeg's s16le: {}", c.name, first_difference(&got, &want));
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_truncated_or_damaged_dv_file_is_read_without_a_panic() {
    if !available() {
        eprintln!("skipped: no ffmpeg on PATH with the dvvideo codec");
        return;
    }
    let dir = scratch("damaged");
    let c = &CASES[1];
    let whole = encode(&dir, c, "dv").expect("a .dv");
    let bytes = std::fs::read(&whole).unwrap();
    let frame = 144_000;

    // cut in the middle of the third frame: the two whole frames are read, and the end is not an error
    let cut = dir.join("cut.dv");
    std::fs::write(&cut, &bytes[..2 * frame + 1000]).unwrap();
    let mut demux = ironav_formats::open_demuxer(&cut).expect("the cut file opens");
    let mut video = 0;
    while let Some(p) = demux.read_packet().expect("a packet") {
        video += usize::from(p.stream == 0);
    }
    assert_eq!(video, 2, "the two whole frames of a file cut in the third");

    // a frame with its middle smashed: decoding ends in a picture or an error, never a panic
    let mut smashed = bytes.clone();
    for b in &mut smashed[frame + 1000..frame + 6000] {
        *b = 0xaa;
    }
    let bad = dir.join("smashed.dv");
    std::fs::write(&bad, &smashed).unwrap();
    let mut demux = ironav_formats::open_demuxer(&bad).expect("the damaged file opens");
    let mut dec = ironav_codec::new_decoder_for(&demux.streams()[0].clone()).expect("a decoder");
    while let Some(p) = demux.read_packet().expect("a packet") {
        if p.stream == 0 {
            let _ = dec.decode(&p);
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn seeking_a_dv_file_lands_on_the_frame_asked_for() {
    if !available() {
        eprintln!("skipped: no ffmpeg on PATH with the dvvideo codec");
        return;
    }
    let dir = scratch("seek");
    let c = &CASES[1];
    let file = encode(&dir, c, "dv").expect("a .dv");
    let bytes = std::fs::read(&file).unwrap();
    let frame = 144_000;
    let mut demux = ironav_formats::open_demuxer(&file).expect("the file opens");
    // half-way into the third frame: the seek lands on it
    let landed = demux.seek(2.5 / 25.0).expect("a seek");
    assert!((landed - 2.0 / 25.0).abs() < 1e-9, "landed at {landed}");
    let p = demux.read_packet().expect("a packet").expect("a frame after the seek");
    assert_eq!((p.stream, p.pts), (0, 2));
    assert!(p.data == bytes[2 * frame..3 * frame], "the frame read after the seek is frame 2");
    std::fs::remove_dir_all(&dir).ok();
}
