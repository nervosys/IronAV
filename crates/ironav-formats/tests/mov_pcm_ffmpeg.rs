//! PCM and G.711 sound in QuickTime files made by FFmpeg: IronAV reads it in the same packets as FFmpeg
//! (up to 1024 samples of a chunk; a packet a sample would be millions of packets for a film's sound),
//! at the same times, with the same samples. Skipped without `ffmpeg` and `ffprobe` on PATH.

use std::path::{Path, PathBuf};
use std::process::Command;

fn have(tool: &str) -> bool {
    Command::new(tool).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

fn scratch() -> PathBuf {
    let d = std::env::temp_dir().join(format!("ironav-mov-pcm-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().map(|s| s.success()).unwrap_or(false)
}

/// (codec FFmpeg writes, the little-endian form IronAV's packets hold as FFmpeg's `-f` name, or `None`
/// where the packets are the stored bytes)
const CODECS: [(&str, Option<&str>); 8] = [
    ("pcm_s16le", None),
    ("pcm_s16be", Some("s16le")),
    ("pcm_s24be", Some("s24le")),
    ("pcm_s32be", Some("s32le")),
    ("pcm_f32be", Some("f32le")),
    ("pcm_u8", None),
    ("pcm_alaw", None),
    ("pcm_mulaw", None),
];

/// ffprobe's audio packets: (pts, duration, size).
fn ffprobe_packets(file: &Path) -> Vec<(i64, i64, usize)> {
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "packet=pts,duration,size", "-of", "csv=p=0"])
        .arg(file)
        .output()
        .unwrap();
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.trim().split(',').collect();
            (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap())
        })
        .collect()
}

/// The audio as FFmpeg gives it: its stored packets (`-c copy`), or decoded to `format`.
fn ffmpeg_audio(dir: &Path, file: &Path, format: Option<&str>) -> Vec<u8> {
    let out = dir.join("ref.raw");
    let f = file.to_str().unwrap();
    let o = out.to_str().unwrap();
    let ok = match format {
        None => ffmpeg(&["-i", f, "-map", "0:a:0", "-c:a", "copy", "-f", "data", o]),
        Some(fmt) => ffmpeg(&["-i", f, "-map", "0:a:0", "-f", fmt, o]),
    };
    assert!(ok, "FFmpeg reads {f}");
    std::fs::read(&out).unwrap()
}

#[test]
fn quicktime_pcm_is_read_in_ffmpegs_packets() {
    if !have("ffmpeg") || !have("ffprobe") {
        eprintln!("ffmpeg or ffprobe not on PATH; skipping");
        return;
    }
    let dir = scratch();
    for (codec, format) in CODECS {
        for with_video in [false, true] {
            let name = format!("{codec}{}", if with_video { "_av" } else { "" });
            let file = dir.join(format!("{name}.mov"));
            let mut args = vec!["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3"];
            if with_video {
                args.extend_from_slice(&["-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=3", "-c:v", "mjpeg"]);
            }
            args.extend_from_slice(&["-ac", "2", "-c:a", codec, file.to_str().unwrap()]);
            assert!(ffmpeg(&args), "FFmpeg writes {name}");

            let mut d = ironav_formats::open_demuxer(&file).unwrap();
            let s = d.streams().iter().find(|s| matches!(s.params, ironav_core::StreamParams::Audio { .. })).expect("an audio stream").clone();
            let mut got = Vec::new();
            let mut data = Vec::new();
            while let Some(p) = d.read_packet().unwrap() {
                if p.stream == s.index {
                    got.push((p.pts, p.duration, p.data.len()));
                    data.extend_from_slice(&p.data);
                }
            }
            let want = ffprobe_packets(&file);
            assert!(want.len() < 1000, "{name}: FFmpeg gives {} packets", want.len());
            assert_eq!(got, want, "{name}: packets (pts, duration, size) against ffprobe's");
            assert!(data == ffmpeg_audio(&dir, &file, format), "{name}: the samples differ from FFmpeg's");
            assert_eq!(s.duration, Some(got.iter().map(|g| g.1).sum::<i64>()), "{name}: the stream's duration");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
