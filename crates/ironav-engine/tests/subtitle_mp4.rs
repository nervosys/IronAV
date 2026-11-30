//! Text subtitles written to MP4 and MOV as timed text (`mov_text`), as FFmpeg does by default: a SubRip,
//! WebVTT or ASS file converts to an MP4 of one subtitle track, a Matroska file's subtitle rides along with
//! its video, an MP4's timed text is copied, and formats that cannot hold subtitles say so. FFmpeg reads the
//! results back. The FFmpeg checks skip when `ffmpeg` is not on the PATH.

use ironav_core::{CodecId, StreamParams};
use ironav_engine::{run, Job};
use std::path::{Path, PathBuf};
use std::process::Command;

const SRT: &str = "1\n00:00:00,500 --> 00:00:01,500\nfirst <i>cue</i>\n\n\
2\n00:00:02,000 --> 00:00:03,250\n<b>Bold</b> and <i>italic</i>\nsecond line\n\n\
3\n00:00:04,000 --> 00:00:05,000\nCaf\u{e9} \u{2014} na\u{ef}ve \u{65e5}\u{672c}\u{8a9e}\n\n\
4\n00:00:05,000 --> 00:00:06,500\n<u>under</u> plain\n\n\
5\n00:00:08,000 --> 00:00:09,000\nlast\n\n";

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ironav-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn has_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().map(|s| s.success()).unwrap_or(false)
}

fn job(input: &Path, output: &Path) -> Job {
    Job { input: input.to_str().unwrap().into(), output: output.to_str().unwrap().into(), hwaccel: "off".into(), overwrite: true, ..Default::default() }
}

/// (start ms, end ms, plain text) of every cue of the first subtitle stream, from IronAV's reader.
fn cues(path: &Path) -> Vec<(i64, i64, String)> {
    let mut d = ironav_formats::open_demuxer(path).unwrap();
    let s = d.streams().iter().find(|s| s.params == StreamParams::Subtitle).expect("a subtitle stream").clone();
    let ms = |t: i64| (t as f64 * s.time_base.as_f64() * 1000.0).round() as i64;
    let mut out = Vec::new();
    while let Some(p) = d.read_packet().unwrap() {
        if p.stream == s.index {
            out.push((ms(p.pts), ms(p.pts + p.duration), ironav_formats::subtitle::plain_text(s.codec, &p.data)));
        }
    }
    out
}

/// What FFmpeg reads out of `path` as SubRip, as the same triples.
fn ffmpeg_cues(dir: &Path, path: &Path) -> Vec<(i64, i64, String)> {
    let out = dir.join(format!("{}.ref.srt", path.file_name().unwrap().to_string_lossy()));
    assert!(ffmpeg(&["-i", path.to_str().unwrap(), "-map", "0:s:0", "-f", "srt", out.to_str().unwrap()]), "FFmpeg reads {path:?}");
    let text = std::fs::read_to_string(&out).unwrap().replace("\r\n", "\n");
    let ms = |t: &str| {
        let (hms, frac) = t.trim().split_once(',').unwrap();
        let p: Vec<i64> = hms.split(':').map(|x| x.parse().unwrap()).collect();
        ((p[0] * 60 + p[1]) * 60 + p[2]) * 1000 + frac.parse::<i64>().unwrap()
    };
    text.split("\n\n")
        .filter(|b| !b.trim().is_empty())
        .map(|b| {
            let mut lines = b.trim_start_matches('\n').lines();
            lines.next();
            let (a, e) = lines.next().unwrap().split_once("-->").unwrap();
            (ms(a), ms(e), ironav_formats::subtitle::strip_markup(&lines.collect::<Vec<_>>().join("\n")))
        })
        .collect()
}

fn expected() -> Vec<(i64, i64, String)> {
    vec![
        (500, 1500, "first cue".into()),
        (2000, 3250, "Bold and italic\nsecond line".into()),
        (4000, 5000, "Caf\u{e9} \u{2014} na\u{ef}ve \u{65e5}\u{672c}\u{8a9e}".into()),
        (5000, 6500, "under plain".into()),
        (8000, 9000, "last".into()),
    ]
}

#[test]
fn text_subtitle_files_become_timed_text_in_mp4_and_mov() {
    let dir = scratch("subs-files");
    let srt = dir.join("in.srt");
    std::fs::write(&srt, SRT).unwrap();
    let mut inputs = vec![srt.clone()];
    if has_ffmpeg() {
        for ext in ["ass", "vtt"] {
            let f = dir.join(format!("in.{ext}"));
            if ffmpeg(&["-i", srt.to_str().unwrap(), f.to_str().unwrap()]) {
                inputs.push(f);
            }
        }
    }
    for input in &inputs {
        for ext in ["mp4", "mov"] {
            let out = dir.join(format!("out-{}.{ext}", input.extension().unwrap().to_string_lossy()));
            let report = run(&job(input, &out), &mut |_| {}).unwrap_or_else(|e| panic!("{input:?} to {ext}: {e:?}"));
            assert_eq!(report.plan.output.streams.len(), 1);
            assert_eq!(report.plan.output.streams[0].codec, CodecId::MovText);
            assert!(report.plan.warnings.iter().any(|w| w.contains("mov_text")), "{:?}", report.plan.warnings);
            let got = cues(&out);
            assert_eq!(got, expected(), "{input:?} to {ext}");
            if has_ffmpeg() {
                assert_eq!(ffmpeg_cues(&dir, &out), expected(), "FFmpeg reads {out:?}");
                let probe = Command::new("ffprobe").args(["-v", "error", "-show_entries", "stream=codec_name,codec_type", "-of", "csv=p=0"]).arg(&out).output();
                if let Ok(o) = probe {
                    let t = String::from_utf8_lossy(&o.stdout).into_owned();
                    assert!(t.contains("mov_text") && t.contains("subtitle"), "{t}");
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn styling_survives_the_conversion() {
    let dir = scratch("subs-style");
    let srt = dir.join("in.srt");
    std::fs::write(&srt, SRT).unwrap();
    let out = dir.join("out.mp4");
    run(&job(&srt, &out), &mut |_| {}).unwrap();
    let mut d = ironav_formats::open_demuxer(&out).unwrap();
    let s = d.streams()[0].clone();
    let defaults = ironav_formats::movtext::Defaults::from_entry(&s.extradata);
    let mut markup = Vec::new();
    while let Some(p) = d.read_packet().unwrap() {
        markup.push(ironav_formats::movtext::to_markup(&ironav_formats::movtext::parse_sample(&p.data).unwrap(), &defaults));
    }
    assert_eq!(markup[0], "first <i>cue</i>");
    assert_eq!(markup[1], "<b>Bold</b> and <i>italic</i>\nsecond line");
    assert_eq!(markup[3], "<u>under</u> plain");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_matroska_subtitle_rides_with_its_video_into_mp4() {
    if !has_ffmpeg() {
        return;
    }
    let dir = scratch("subs-mkv");
    let srt = dir.join("in.srt");
    std::fs::write(&srt, SRT).unwrap();
    let mkv = dir.join("in.mkv");
    assert!(ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=10", "-f", "lavfi", "-i", "sine=f=330:d=10", "-i", srt.to_str().unwrap(), "-map", "0", "-map", "1", "-map", "2", "-c:v", "mpeg4", "-c:a", "aac", "-c:s",
        "srt", mkv.to_str().unwrap()
    ]));
    let out = dir.join("out.mp4");
    let report = run(&job(&mkv, &out), &mut |_| {}).unwrap();
    let codecs: Vec<CodecId> = report.plan.output.streams.iter().map(|s| s.codec).collect();
    assert_eq!(codecs, vec![CodecId::Mpeg4, CodecId::Aac, CodecId::MovText]);
    assert_eq!(cues(&out), expected());
    assert_eq!(ffmpeg_cues(&dir, &out), expected());
    let d = ironav_formats::open_demuxer(&out).unwrap();
    assert_eq!(d.streams().len(), 3);
    // the file plays through FFmpeg whole
    let ff = dir.join("ffcopy.mp4");
    assert!(ffmpeg(&["-i", out.to_str().unwrap(), "-map", "0", "-c", "copy", ff.to_str().unwrap()]));
    assert_eq!(ffmpeg_cues(&dir, &ff), expected());
    // timed text is copied from one MP4 to another
    let again = dir.join("again.mp4");
    let report = run(&job(&out, &again), &mut |_| {}).unwrap();
    assert_eq!(report.plan.output.streams.len(), 3);
    assert_eq!(cues(&again), expected());
    // a format with no place for subtitles leaves them out, with a warning
    let wav = dir.join("a.mkv");
    let report = run(&job(&out, &wav), &mut |_| {}).unwrap();
    assert!(report.plan.warnings.iter().any(|w| w.contains("Subtitle") && w.contains("dropped")), "{:?}", report.plan.warnings);
    assert!(!report.plan.output.streams.iter().any(|s| s.params == StreamParams::Subtitle));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bitmap_subtitles_are_not_turned_into_text() {
    let dir = scratch("subs-bitmap");
    // a tiny PGS file: a display set that only ends (the segments are not needed to be drawn)
    let mut sup = Vec::new();
    // one segment: "PG", the PTS, the DTS, the type (0x80, end of display set) and an empty body
    sup.extend_from_slice(b"PG");
    sup.extend_from_slice(&90_000u32.to_be_bytes());
    sup.extend_from_slice(&0u32.to_be_bytes());
    sup.push(0x80);
    sup.extend_from_slice(&0u16.to_be_bytes());
    let input = dir.join("in.sup");
    std::fs::write(&input, &sup).unwrap();
    let out = dir.join("out.mp4");
    let e = run(&job(&input, &out), &mut |_| {}).expect_err("a bitmap track has nowhere to go");
    assert!(format!("{e:?}").contains("no input stream"), "{e:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file's text subtitles are written out as SubRip: MP4 timed text (from IronAV and from FFmpeg), and
/// ASS and WebVTT files, give the same cues as the source, and FFmpeg reads the `.srt` the same way.
#[test]
fn text_subtitles_are_written_as_srt() {
    let dir = scratch("subs-to-srt");
    let srt = dir.join("in.srt");
    std::fs::write(&srt, SRT).unwrap();
    let ours = dir.join("ours.mp4");
    run(&job(&srt, &ours), &mut |_| {}).unwrap();
    let mut inputs = vec![ours];
    if has_ffmpeg() {
        for (name, args) in [("ff.mp4", &["-c:s", "mov_text"][..]), ("in.ass", &[][..]), ("in.vtt", &[][..])] {
            let f = dir.join(name);
            let mut a = vec!["-i", srt.to_str().unwrap()];
            a.extend_from_slice(args);
            a.push(f.to_str().unwrap());
            if ffmpeg(&a) {
                inputs.push(f);
            }
        }
    }
    for input in &inputs {
        let out = dir.join(format!("{}.srt", input.file_name().unwrap().to_string_lossy()));
        let report = run(&job(input, &out), &mut |_| {}).unwrap_or_else(|e| panic!("{input:?} to srt: {e:?}"));
        assert_eq!(report.plan.output.streams[0].codec, CodecId::SubRip);
        assert_eq!(cues(&out), expected(), "{input:?} to srt");
        if has_ffmpeg() {
            assert_eq!(ffmpeg_cues(&dir, &out), expected(), "FFmpeg reads the .srt from {input:?}");
        }
    }
    // the markup of a styled cue is kept
    let text = std::fs::read_to_string(dir.join("ours.mp4.srt")).unwrap();
    assert!(text.contains("<b>") && text.contains("<i>"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}
