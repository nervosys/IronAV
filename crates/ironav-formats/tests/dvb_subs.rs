//! DVB subtitles read from MPEG transport streams and Matroska made by FFmpeg's DVB subtitle encoder (it
//! encodes the PGS bitmaps written here, so the pixels, positions and times are known), and hand-built
//! transport streams with the subtitling descriptor. Skipped without `ffmpeg` on PATH.

use ironav_codec::bitmapsub::testing::*;
use ironav_codec::bitmapsub::{BitmapSubDecoder, SubtitleBitmap};
use ironav_core::{CodecId, Demuxer, StreamParams};
use ironav_formats::{open_demuxer, open_demuxer_lazy};
use std::path::{Path, PathBuf};
use std::process::Command;

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success())
}

fn scratch() -> PathBuf {
    let test = std::thread::current().name().unwrap_or("test").replace("::", "-");
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dvbsubs-{}-{test}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> bool {
    match Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).output() {
        Ok(o) if o.status.success() => true,
        Ok(o) => {
            eprintln!("ffmpeg {args:?}: {}", String::from_utf8_lossy(&o.stderr));
            false
        }
        Err(_) => false,
    }
}

fn path(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn events(d: &mut dyn Demuxer, stream: usize) -> Vec<SubtitleBitmap> {
    let s = d.streams()[stream].clone();
    let mut dec = BitmapSubDecoder::new(s.codec, &s.extradata, s.time_base.as_f64()).expect("a bitmap subtitle codec");
    let mut out = Vec::new();
    while let Some(p) = d.read_packet().unwrap() {
        if p.stream == stream {
            out.extend(dec.push(p.pts, p.duration, &p.data));
        }
    }
    out.extend(dec.finish());
    out
}

fn subtitle_stream(d: &dyn Demuxer) -> usize {
    d.streams().iter().position(|s| s.params == StreamParams::Subtitle && s.codec == CodecId::DvbSub).unwrap_or_else(|| panic!("a DVB subtitle stream in {:?} / {:?}", d.streams(), d.unsupported_streams()))
}

// index, Y, Cr, Cb, alpha
const PALETTE: [[u8; 5]; 4] = [[0, 16, 128, 128, 0], [1, 235, 128, 128, 255], [2, 81, 240, 90, 255], [3, 145, 54, 34, 160]];

fn pixels(w: usize, h: usize, shift: usize) -> Vec<u8> {
    (0..w * h).map(|i| if (i / w + i % w + shift) % 9 < 3 { 0 } else { 1 + ((i % w + shift) / 6 % 3) as u8 }).collect()
}

fn object(x: u16, y: u16, w: u16, h: u16, shift: usize) -> PgsObject {
    PgsObject { id: 1, x, y, w, h, pixels: pixels(w as usize, h as usize, shift), crop: None, forced: false }
}

/// Two subtitles: at 1.0 s to 2.5 s, and at 3.0 s to 4.0 s.
fn pgs_sets() -> Vec<(u32, Vec<Vec<u8>>)> {
    let canvas = (1920, 1080);
    vec![
        (0, pgs_clear_set(canvas)),
        (90_000, pgs_display_set(canvas, 2, &PALETTE, &[object(300, 900, 200, 40, 0)], 0)),
        (225_000, pgs_clear_set(canvas)),
        (270_000, pgs_display_set(canvas, 2, &PALETTE, &[object(500, 120, 90, 32, 4)], 700)),
        (360_000, pgs_clear_set(canvas)),
    ]
}

/// Checks the events against the PGS bitmaps FFmpeg encoded. FFmpeg's CLI writes the times of this route
/// unreliably (the later subtitles get odd times), so only the first event's start is compared.
fn check(ev: &[SubtitleBitmap], what: &str, timing: bool) {
    eprintln!("{what}: {} events", ev.len());
    for e in ev {
        eprintln!("  {:.3} - {:.3} canvas {}x{} rects {:?}", e.start, e.end, e.canvas_w, e.canvas_h, e.rects.iter().map(|r| (r.x, r.y, r.w, r.h, r.palette.len())).collect::<Vec<_>>());
    }
    assert_eq!(ev.len(), 2, "{what}");
    for (n, (e, (start, end, x, y, w, h, shift))) in ev.iter().zip([(1.0, 2.5, 300, 900, 200, 40, 0), (3.0, 4.0, 500, 120, 90, 32, 4)]).enumerate() {
        if timing && n == 0 {
            assert!((e.start - start).abs() < 1e-3, "{what}: start {}", e.start);
        }
        let _ = end;
        let r = &e.rects[0];
        assert_eq!((r.x, r.y, r.w, r.h), (x, y, w, h), "{what}");
        let want = pixels(w as usize, h as usize, shift);
        let diff: Vec<usize> = (0..want.len().max(r.pixels.len())).filter(|&i| r.pixels.get(i) != want.get(i)).collect();
        assert!(diff.is_empty(), "{what}: {} pixels differ, the first at {:?} (width {w}), {} against {}", diff.len(), diff.first().map(|&i| (i % w as usize, i / w as usize)), r.pixels.len(), want.len());
    }
}

#[test]
fn ffmpegs_dvb_subtitles_in_ts_and_matroska() {
    if !ffmpeg_available() {
        return;
    }
    let dir = scratch();
    let sup = dir.join("in.sup");
    std::fs::write(&sup, sup_file(&pgs_sets())).unwrap();
    for ext in ["ts", "mkv"] {
        let out = dir.join(format!("dvb.{ext}"));
        if !run(&["-f", "lavfi", "-i", "color=black:s=320x180:r=10:d=5", "-canvas_size", "1920x1080", "-i", path(&sup), "-map", "0:v", "-map", "1:s", "-c:v", "mpeg2video", "-c:s", "dvbsub", path(&out)]) {
            eprintln!("ffmpeg cannot encode DVB subtitles to {ext}; skipped");
            continue;
        }
        for lazy in [false, true] {
            let mut d = if lazy { open_demuxer_lazy(&out) } else { open_demuxer(&out) }.unwrap();
            let s = subtitle_stream(d.as_ref());
            check(&events(d.as_mut(), s), &format!("{ext} lazy={lazy}"), true);
        }
    }
}

/// MPEG CRC-32 of a PSI section.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04C1_1DB7 } else { crc << 1 };
        }
    }
    crc
}

fn section(body: Vec<u8>) -> Vec<u8> {
    let mut s = body;
    let len = s.len() - 3 + 4;
    s[1] = 0xB0 | (len >> 8) as u8;
    s[2] = len as u8;
    let crc = crc32(&s);
    s.extend_from_slice(&crc.to_be_bytes());
    s
}

/// Transport stream packets of `pid` carrying `payload`, the first with the payload unit start flag.
fn packets(pid: u16, cc: &mut u8, payload: &[u8], out: &mut Vec<u8>) {
    let mut rest = payload;
    let mut first = true;
    while !rest.is_empty() || first {
        let n = rest.len().min(184);
        let mut p = vec![0x47, (if first { 0x40 } else { 0 }) | (pid >> 8) as u8, pid as u8];
        if n < 184 {
            p.push(0x30 | (*cc & 15));
            let af = 183 - n;
            p.push(af as u8);
            if af > 0 {
                p.push(0);
                p.extend(std::iter::repeat_n(0xFF, af - 1));
            }
        } else {
            p.push(0x10 | (*cc & 15));
        }
        p.extend_from_slice(&rest[..n]);
        assert_eq!(p.len(), 188);
        out.extend(p);
        *cc = (*cc + 1) & 15;
        rest = &rest[n..];
        first = false;
    }
}

/// A transport stream of one DVB subtitle stream (PID 0x101, stream type 0x06 with the subtitling descriptor):
/// each `(pts, segments)` is the PES data field of one packet.
fn dvb_ts(sets: &[(u64, Vec<u8>)]) -> Vec<u8> {
    let pat = section(vec![0x00, 0xB0, 0, 0x00, 0x01, 0xC1, 0, 0, 0x00, 0x01, 0xE1, 0x00]);
    let mut pmt = vec![0x02, 0xB0, 0, 0x00, 0x01, 0xC1, 0, 0, 0xE1, 0x01, 0xF0, 0x00, 0x06, 0xE1, 0x01, 0xF0, 10, 0x59, 8];
    pmt.extend_from_slice(b"eng");
    pmt.extend_from_slice(&[0x10, 0, 1, 0, 2]);
    let pmt = section(pmt);
    let mut out = Vec::new();
    let (mut c0, mut c1, mut c2) = (0u8, 0u8, 0u8);
    let psi = |t: &[u8]| {
        let mut v = vec![0];
        v.extend_from_slice(t);
        v
    };
    packets(0, &mut c0, &psi(&pat), &mut out);
    packets(0x100, &mut c1, &psi(&pmt), &mut out);
    for (pts, segments) in sets {
        let data = dvb_pes_data(segments);
        let mut pes = vec![0, 0, 1, 0xBD];
        pes.extend_from_slice(&((data.len() + 8) as u16).to_be_bytes());
        pes.extend_from_slice(&[0x84, 0x80, 5]);
        pes.extend_from_slice(&[0x21 | ((pts >> 29) & 0x0E) as u8, (pts >> 22) as u8, 1 | ((pts >> 14) & 0xFE) as u8, (pts >> 7) as u8, 1 | ((pts << 1) & 0xFE) as u8]);
        pes.extend_from_slice(&data);
        packets(0x101, &mut c2, &pes, &mut out);
        // the tables repeat, as in a broadcast
        packets(0, &mut c0, &psi(&pat), &mut out);
        packets(0x100, &mut c1, &psi(&pmt), &mut out);
    }
    out
}

fn clut(id: u8, depths: u8, n: usize) -> DvbClut {
    let entries = (0..n as u8).map(|i| (i, depths, [40 + (i as u32 * 13 % 200) as u8, 100 + (i as u32 * 7 % 60) as u8, 90 + (i as u32 * 11 % 60) as u8, if i == 0 { 255 } else { (i % 4) * 40 }])).collect();
    DvbClut { id, version: 0, full: true, entries }
}

fn region(id: u8, x: u16, y: u16, w: u16, h: u16, depth: u8, clut: u8) -> DvbRegion {
    let colors = (1usize << depth).min(200);
    let pixels = (0..w as usize * h as usize).map(|i| ((i % w as usize / 3 + (i / w as usize) * 5 + i % w as usize * (i % w as usize) / 7 + id as usize) % colors) as u8).collect();
    DvbRegion { id, x, y, w, h, depth, clut, pixels, fill: Some(0) }
}

fn sets() -> Vec<(u64, Vec<u8>)> {
    let a = region(1, 60, 400, 33, 6, 4, 1);
    let b = region(2, 100, 300, 41, 8, 8, 2);
    let c = region(3, 10, 10, 17, 4, 2, 3);
    vec![
        (90_000, dvb_display_set(1, 0, 2, 3, Some((720, 576)), &[clut(1, 0x40, 16)], &[a], true)),
        (180_000, dvb_display_set(1, 1, 2, 3, Some((720, 576)), &[clut(2, 0x20, 200)], &[b], true)),
        (585_000, dvb_display_set(1, 2, 2, 5, Some((720, 576)), &[clut(3, 0x80, 4)], &[c], true)),
        (630_000, dvb_display_set(1, 3, 2, 5, None, &[], &[], true)),
    ]
}

#[test]
fn a_transport_stream_with_the_subtitling_descriptor() {
    let dir = scratch();
    let ts = dir.join("hand.ts");
    std::fs::write(&ts, dvb_ts(&sets())).unwrap();
    for lazy in [false, true] {
        let mut d = if lazy { open_demuxer_lazy(&ts) } else { open_demuxer(&ts) }.unwrap();
        assert_eq!(d.format_name(), "mpegts");
        assert_eq!(d.streams().len(), 1);
        let s = subtitle_stream(d.as_ref());
        // the descriptor's page ids ride along as the codec's private data
        assert_eq!(d.streams()[s].extradata, vec![0, 1, 0, 2]);
        let ev = events(d.as_mut(), s);
        let times: Vec<(f64, f64)> = ev.iter().map(|e| ((e.start * 1000.0).round() / 1000.0, (e.end * 1000.0).round() / 1000.0)).collect();
        // the first packet's time is the stream's start
        assert_eq!(times, vec![(0.0, 1.0), (1.0, 4.0), (5.5, 6.0)], "lazy={lazy}");
        assert_eq!((ev[0].rects[0].x, ev[0].rects[0].y, ev[0].rects[0].w, ev[0].rects[0].h), (60, 400, 33, 6));
        assert_eq!(ev[0].rects[0].pixels, region(1, 60, 400, 33, 6, 4, 1).pixels);
        assert_eq!(ev[1].rects[0].pixels, region(2, 100, 300, 41, 8, 8, 2).pixels);
        assert_eq!(ev[2].rects[0].pixels, region(3, 10, 10, 17, 4, 2, 3).pixels);
        assert_eq!((ev[0].canvas_w, ev[0].canvas_h), (720, 576));
    }
}

/// FFmpeg's decoding of the same stream, overlaid on black, against ours.
#[test]
fn dvb_pixels_and_colours_match_ffmpegs_rendering() {
    if !ffmpeg_available() {
        return;
    }
    let dir = scratch();
    let ts = dir.join("hand.ts");
    std::fs::write(&ts, dvb_ts(&sets())).unwrap();
    let mut d = open_demuxer(&ts).unwrap();
    let ev = events(d.as_mut(), 0);
    // FFmpeg, like us, takes the first packet's time as the start of the stream
    for (at, event) in [(0.5, 0usize), (2.0, 1), (5.7, 2)] {
        let out = dir.join(format!("render-{at}.rgb"));
        let t = at.to_string();
        let ok = run(&["-f", "lavfi", "-i", "color=black:s=720x576:r=10:d=10", "-i", path(&ts), "-filter_complex", "[0:v][1:s]overlay=format=rgb", "-ss", &t, "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", path(&out)]);
        if !ok {
            eprintln!("ffmpeg cannot render the DVB stream; skipped");
            return;
        }
        let frame = std::fs::read(&out).unwrap();
        assert_eq!(frame.len(), 720 * 576 * 3);
        let r = &ev[event].rects[0];
        let rgba = r.rgba();
        let (mut compared, mut differing) = (0, 0);
        for y in 0..r.h as usize {
            for x in 0..r.w as usize {
                let p = &rgba[(y * r.w as usize + x) * 4..][..4];
                let off = ((r.y as usize + y) * 720 + r.x as usize + x) * 3;
                let expect: Vec<i32> = p[..3].iter().map(|&c| (c as i32 * p[3] as i32 + 127) / 255).collect();
                let got: Vec<i32> = frame[off..off + 3].iter().map(|&c| c as i32).collect();
                compared += 1;
                if expect.iter().zip(&got).any(|(a, b)| (a - b).abs() > 3) {
                    differing += 1;
                    if differing < 6 {
                        eprintln!("t={at} ({x}, {y}): index {} ours {expect:?} ffmpeg {got:?}", r.pixels[y * r.w as usize + x]);
                    }
                }
            }
        }
        assert!(compared > 0 && differing == 0, "t={at}: {differing} of {compared} pixels differ from FFmpeg's rendering");
        // nothing is drawn outside the region
        let (x0, y0, x1, y1) = (r.x as usize, r.y as usize, (r.x + r.w as i32) as usize, (r.y + r.h as i32) as usize);
        let outside = (0..576usize).flat_map(|y| (0..720usize).map(move |x| (x, y))).filter(|&(x, y)| !(x >= x0 && x < x1 && y >= y0 && y < y1)).filter(|&(x, y)| frame[(y * 720 + x) * 3..][..3].iter().any(|&b| b != 0)).count();
        assert_eq!(outside, 0, "t={at}: pixels outside the region");
    }
}
