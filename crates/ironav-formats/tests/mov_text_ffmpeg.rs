//! MP4/MOV timed text (`mov_text`, the `tx3g` sample entry). Clips FFmpeg makes from a SubRip file are
//! read and their cues compared with what FFmpeg reads out of them (`-f srt`): the times and the text,
//! with its bold, italic, underline and colour. Files IronAV writes are read back by FFmpeg and ffprobe.
//! Skipped without `ffmpeg` on PATH.

use ironav_core::{CodecId, Packet, StreamInfo, StreamParams};
use ironav_formats::movtext::{encode_cue, to_markup, parse_sample, Defaults};
use ironav_formats::subtitle::strip_markup;
use std::path::{Path, PathBuf};
use std::process::Command;

const SRT: &str = "1\n00:00:00,500 --> 00:00:01,500\nfirst <i>cue</i>\n\n\
2\n00:00:02,000 --> 00:00:03,250\n<b>Bold</b> and <i>italic</i>\nsecond line\n\n\
3\n00:00:04,000 --> 00:00:05,000\nCaf\u{e9} \u{2014} na\u{ef}ve \u{65e5}\u{672c}\u{8a9e} \u{2713} &amp; <3\n\n\
4\n00:00:05,000 --> 00:00:06,500\n<u>under</u> <font color=\"#ff0000\">red</font> plain\n\n\
5\n00:00:08,000 --> 00:00:09,000\nlast\n\n";

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success())
}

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

fn scratch(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("movtext-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The cues of a SubRip file as FFmpeg writes it: (start ms, end ms, text).
fn parse_srt(text: &str) -> Vec<(i64, i64, String)> {
    let ms = |t: &str| {
        let (hms, frac) = t.trim().split_once(',').unwrap();
        let p: Vec<i64> = hms.split(':').map(|x| x.parse().unwrap()).collect();
        ((p[0] * 60 + p[1]) * 60 + p[2]) * 1000 + frac.parse::<i64>().unwrap()
    };
    let text = text.replace("\r\n", "\n");
    text.split("\n\n")
        .filter(|b| !b.trim().is_empty())
        .map(|b| {
            let mut lines = b.trim_start_matches('\n').lines();
            lines.next().unwrap(); // the number
            let (a, e) = lines.next().unwrap().split_once("-->").unwrap();
            (ms(a), ms(e), lines.collect::<Vec<_>>().join("\n"))
        })
        .collect()
}

/// What FFmpeg reads out of `file` as SubRip.
fn ffmpeg_cues(dir: &Path, file: &Path, map: &str) -> Vec<(i64, i64, String)> {
    let out = dir.join(format!("{}.ref.srt", file.file_stem().unwrap().to_string_lossy()));
    assert!(ffmpeg(&["-i", file.to_str().unwrap(), "-map", map, "-f", "srt", out.to_str().unwrap()]), "FFmpeg reads {file:?}");
    parse_srt(&String::from_utf8(std::fs::read(&out).unwrap()).unwrap())
}

struct Cue {
    start: i64,
    end: i64,
    markup: String,
    plain: String,
}

/// IronAV's cues of the first subtitle stream of `file`.
fn ironav_cues(file: &Path) -> (StreamInfo, Vec<Cue>) {
    let mut d = ironav_formats::open_demuxer(file).unwrap();
    let s = d.streams().iter().find(|s| s.params == StreamParams::Subtitle).unwrap_or_else(|| panic!("a subtitle stream in {:?}", d.streams())).clone();
    assert_eq!(s.codec, CodecId::MovText);
    let defaults = Defaults::from_entry(&s.extradata);
    let ms = |t: i64| (t as f64 * s.time_base.as_f64() * 1000.0).round() as i64;
    let mut cues = Vec::new();
    while let Some(p) = d.read_packet().unwrap() {
        if p.stream != s.index {
            continue;
        }
        let sample = parse_sample(&p.data).expect("a sample");
        cues.push(Cue { start: ms(p.pts), end: ms(p.pts + p.duration), markup: to_markup(&sample, &defaults), plain: ironav_formats::subtitle::plain_text(CodecId::MovText, &p.data) });
    }
    (s, cues)
}

fn compare(label: &str, got: &[Cue], want: &[(i64, i64, String)]) {
    assert_eq!(got.len(), want.len(), "{label}: cue count {:?} / {want:?}", got.iter().map(|c| (c.start, c.end, &c.markup)).collect::<Vec<_>>());
    for (g, w) in got.iter().zip(want) {
        assert_eq!((g.start, g.end), (w.0, w.1), "{label}: times of {:?}", w.2);
        assert_eq!(g.plain, strip_markup(&w.2), "{label}: text");
        assert_eq!(g.markup, w.2, "{label}: markup");
    }
}

#[test]
fn ffmpeg_mov_text_cues_are_read() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("read");
    let srt = dir.join("in.srt");
    std::fs::write(&srt, SRT).unwrap();
    // a subtitle-only MP4, a MOV, and one muxed with video and audio
    let only = dir.join("only.mp4");
    let mov = dir.join("only.mov");
    let both = dir.join("both.mp4");
    assert!(ffmpeg(&["-i", srt.to_str().unwrap(), "-c:s", "mov_text", only.to_str().unwrap()]));
    assert!(ffmpeg(&["-i", srt.to_str().unwrap(), "-c:s", "mov_text", mov.to_str().unwrap()]));
    assert!(ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=10", "-f", "lavfi", "-i", "sine=f=330:d=10", "-i", srt.to_str().unwrap(), "-map", "0", "-map", "1", "-map", "2", "-c:v", "mpeg4", "-c:a", "aac", "-c:s",
        "mov_text", "-shortest", both.to_str().unwrap()
    ]));
    for (name, file, map) in [("only.mp4", &only, "0:s:0"), ("only.mov", &mov, "0:s:0"), ("both.mp4", &both, "0:s:0")] {
        let (s, got) = ironav_cues(file);
        let want = ffmpeg_cues(&dir, file, map);
        eprintln!("{name}: {} cues, extradata {} bytes, time base {:?}", got.len(), s.extradata.len(), s.time_base);
        for c in &got {
            eprintln!("  {} - {} {:?}", c.start, c.end, c.markup);
        }
        compare(name, &got, &want);
        assert_eq!(got.len(), 5, "{name}");
        // the text FFmpeg was given comes back
        assert_eq!(got[0].plain, "first cue");
        assert_eq!(got[1].plain, "Bold and italic\nsecond line");
        assert!(got[2].plain.contains("Caf\u{e9} \u{2014} na\u{ef}ve \u{65e5}\u{672c}\u{8a9e} \u{2713} & <3"), "{}", got[2].plain);
        assert!(got[1].markup.starts_with("<b>Bold</b> and <i>italic</i>"));
    }
    // the muxed file's other streams are still there
    let d = ironav_formats::open_demuxer(&both).unwrap();
    assert_eq!(d.streams().len(), 3);
    assert!(matches!(d.streams()[0].params, StreamParams::Video { .. }) && matches!(d.streams()[1].params, StreamParams::Audio { .. }));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Writes `cues` as a MOV or MP4 track of `mov_text` with IronAV's own writer.
fn write_track(path: &Path, format: &str, source: &Path) -> Vec<Packet> {
    let mut d = ironav_formats::open_demuxer(source).unwrap();
    let s = d.streams()[0].clone();
    let out = StreamInfo { codec: CodecId::MovText, extradata: ironav_formats::movtext::default_entry(), ..s.clone() };
    let mut mux = ironav_formats::create_muxer(path, format).unwrap();
    mux.write_header(std::slice::from_ref(&out)).unwrap();
    let mut written = Vec::new();
    while let Some(p) = d.read_packet().unwrap() {
        if let Some(data) = encode_cue(s.codec, &p.data) {
            let q = Packet { data, ..p };
            mux.write_packet(&q).unwrap();
            written.push(q);
        }
    }
    mux.finish().unwrap();
    written
}

#[test]
fn files_ironav_writes_are_read_by_ffmpeg_and_by_ironav() {
    if !have_ffmpeg() {
        eprintln!("skipped: ffmpeg is not on PATH");
        return;
    }
    let dir = scratch("write");
    let srt = dir.join("in.srt");
    std::fs::write(&srt, SRT).unwrap();
    for format in ["mp4", "mov"] {
        let file = dir.join(format!("ours.{format}"));
        let written = write_track(&file, format, &srt);
        assert_eq!(written.len(), 5);
        // FFmpeg's reading of what we wrote, against the SubRip we started from
        let want_srt = parse_srt(SRT);
        let got = ffmpeg_cues(&dir, &file, "0:s:0");
        assert_eq!(got.len(), want_srt.len(), "{format}: {got:?}");
        for (g, w) in got.iter().zip(&want_srt) {
            assert_eq!((g.0, g.1), (w.0, w.1), "{format}: times of {:?}", w.2);
            assert_eq!(strip_markup(&g.2), strip_markup(&w.2), "{format}: text");
        }
        assert_eq!(got[0].2, "first <i>cue</i>");
        assert_eq!(got[1].2, "<b>Bold</b> and <i>italic</i>\nsecond line");
        assert_eq!(got[3].2, "<u>under</u> <font color=\"#ff0000\">red</font> plain");
        // ffprobe knows the codec and the track as timed text
        let probe = Command::new("ffprobe").args(["-v", "error", "-show_entries", "stream=codec_name,codec_type,codec_tag_string", "-of", "csv=p=0", file.to_str().unwrap()]).output();
        if let Ok(o) = probe {
            let text = String::from_utf8_lossy(&o.stdout).into_owned();
            assert!(text.contains("mov_text") && text.contains("subtitle") && text.contains("tx3g"), "{format}: {text}");
        }
        // and our own reader gets the same cues back, with the gaps left out
        let (_, back) = ironav_cues(&file);
        compare(&format!("ours.{format}"), &back, &got);
        // the samples are the ones we wrote, byte for byte
        let mut d = ironav_formats::open_demuxer(&file).unwrap();
        let mut n = 0;
        while let Some(p) = d.read_packet().unwrap() {
            assert_eq!(p.data, written[n].data, "{format}: sample {n}");
            n += 1;
        }
        assert_eq!(n, 5);
        // FFmpeg can copy it onward
        let copy = dir.join(format!("copy.{format}"));
        assert!(ffmpeg(&["-i", file.to_str().unwrap(), "-map", "0", "-c", "copy", copy.to_str().unwrap()]));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
