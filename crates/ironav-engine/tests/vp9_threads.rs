//! VP9 with backward adaptation (`-frame-parallel 0`): each frame's probabilities depend on the
//! symbols of the one before, so frames are read one after another and reconstructed alongside each
//! other. The pictures must be libvpx's, however many threads there are.

use ironav_codec::vp9::Vp9Decoder;
use ironav_core::{Decoder, Frame, Packet, SharedFrame};
use std::process::Command;

/// FFmpeg with libvpx, which these tests use as the reference.
fn ffmpeg_available() -> bool {
    let lists = |what: &str| Command::new("ffmpeg").args(["-hide_banner", what]).output().is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("libvpx-vp9"));
    lists("-encoders") && lists("-decoders")
}

macro_rules! need_ffmpeg {
    () => {
        if !ffmpeg_available() {
            eprintln!("ffmpeg with libvpx not on PATH; skipping");
            return;
        }
    };
}

fn ffmpeg(args: &[&str]) {
    assert!(Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().unwrap().success(), "ffmpeg {args:?}");
}

/// The packets of an IVF file: a 32-byte header, then each packet after a 12-byte header.
fn ivf_packets(b: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = 32;
    while at + 12 <= b.len() {
        let n = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize;
        at += 12;
        out.push(b[at..(at + n).min(b.len())].to_vec());
        at += n;
    }
    out
}

/// `frames` frames of a moving test picture as an adaptive stream's packets, with libvpx's decode.
fn stream(name: &str, size: &str, pix_fmt: &str, frames: &str, args: &[&str]) -> (Vec<Vec<u8>>, Vec<u8>) {
    let d = std::env::temp_dir().join(format!("ironav-vp9-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let (src, raw) = (d.join("src.ivf"), d.join("ref.raw"));
    let input = format!("testsrc2=size={size}:rate=25,noise=alls=8:allf=t");
    let mut enc = vec!["-f", "lavfi", "-i", &input, "-frames:v", frames, "-pix_fmt", pix_fmt, "-c:v", "libvpx-vp9", "-frame-parallel", "0", "-deadline", "good", "-cpu-used", "5", "-crf", "36", "-b:v", "0"];
    enc.extend_from_slice(args);
    enc.push(src.to_str().unwrap());
    ffmpeg(&enc);
    ffmpeg(&["-c:v", "libvpx-vp9", "-i", src.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", pix_fmt, raw.to_str().unwrap()]);
    let out = (ivf_packets(&std::fs::read(&src).unwrap()), std::fs::read(&raw).unwrap());
    let _ = std::fs::remove_dir_all(&d);
    out
}

/// What a decoder makes of `packets`: each picture by its time, and how many errors. It has a minute;
/// frames on threads wait for each other, and must not for ever.
fn decode(name: &str, packets: &[Vec<u8>], threads: usize) -> (Vec<(i64, Vec<u8>)>, usize) {
    let packets = packets.to_vec();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut dec = Vp9Decoder::with_threads(threads);
        let (mut got, mut errors) = (Vec::new(), 0);
        let mut take = |r: ironav_core::Result<Vec<Frame>>| match r {
            Ok(frames) => {
                got.extend(frames.into_iter().filter_map(|f| if let Frame::Video(v) = f { Some((v.pts, v.planes.concat())) } else { None }));
                true
            }
            Err(_) => {
                errors += 1;
                false
            }
        };
        for (t, p) in packets.iter().enumerate() {
            take(dec.decode(&Packet { stream: 0, pts: t as i64, duration: 1, data: p.clone() }));
        }
        for _ in 0..=2 * packets.len() {
            if take(dec.flush()) {
                break;
            }
        }
        let _ = tx.send((got, errors));
    });
    rx.recv_timeout(std::time::Duration::from_secs(60)).unwrap_or_else(|e| panic!("{name} on {threads} threads: {e}"))
}

#[test]
fn adaptive_streams_match_libvpx_on_any_number_of_threads() {
    need_ffmpeg!();
    let cases: [(&str, &str, &str, &[&str]); 5] = [
        ("one-tile", "350x198", "yuv420p", &["-auto-alt-ref", "1", "-lag-in-frames", "12"]),
        ("columns", "1280x720", "yuv420p", &["-tile-columns", "2"]),
        ("rows", "640x360", "yuv420p", &["-tile-columns", "1", "-tile-rows", "1", "-row-mt", "0"]),
        ("segments", "640x360", "yuv420p", &["-aq-mode", "1", "-g", "9"]),
        ("10-bit", "642x362", "yuv420p10le", &["-tile-columns", "1"]),
    ];
    for (name, size, pix_fmt, args) in cases {
        let (packets, want) = stream(name, size, pix_fmt, "24", args);
        for threads in [1, 2, 3, 8, 24] {
            let (got, errors) = decode(name, &packets, threads);
            assert_eq!((got.len(), errors), (24, 0), "{name} on {threads} threads");
            assert!(got.iter().flat_map(|(_, p)| p).eq(want.iter()), "{name} on {threads} threads differs from libvpx");
        }
    }
}

/// Frames that lend the decoder's planes: a picture is stored without padding after its rows when its
/// width allows, also when its chroma ends in half a block (1080, 88 and 376 samples wide).
#[test]
fn lent_frames_of_any_width_match_libvpx() {
    need_ffmpeg!();
    let cases: [(&str, &str, &str, &[&str]); 7] = [
        ("half", "1080x202", "yuv420p", &["-tile-columns", "2"]),
        ("half-parallel", "1080x202", "yuv420p", &["-tile-columns", "2", "-frame-parallel", "1"]),
        ("whole", "720x136", "yuv420p", &["-frame-parallel", "1"]),
        ("narrow", "88x128", "yuv420p", &["-frame-parallel", "1"]),
        ("444", "376x130", "yuv444p", &["-frame-parallel", "1"]),
        ("440", "376x130", "yuv440p", &[]),
        ("padded", "854x130", "yuv420p", &["-frame-parallel", "1"]),
    ];
    for (name, size, pix_fmt, args) in cases {
        let (packets, want) = stream(&format!("lent-{name}"), size, pix_fmt, "24", args);
        for threads in [1, 2, 8] {
            let mut dec = Vp9Decoder::with_threads(threads);
            let mut got = Vec::new();
            for (t, p) in packets.iter().enumerate() {
                got.extend(dec.decode_shared(&Packet { stream: 0, pts: t as i64, duration: 1, data: p.clone() }).unwrap());
            }
            got.extend(dec.flush_shared().unwrap());
            assert_eq!(got.len(), 24, "{name} on {threads} threads");
            let planes = got.iter().flat_map(|f| if let SharedFrame::Video(v) = f { v.planes() } else { Vec::new() });
            assert!(planes.flatten().eq(want.iter()), "{name} on {threads} threads differs from libvpx");
        }
    }
}

/// Damaged packets: every thread count gives the pictures that one thread does, and none waits for ever.
#[test]
fn damaged_adaptive_streams_decode_alike_on_threads() {
    need_ffmpeg!();
    let (packets, _) = stream("damaged", "640x360", "yuv420p", "24", &["-tile-columns", "1", "-aq-mode", "1"]);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as usize % n
    };
    let mut failed = 0;
    for trial in 0..40 {
        let mut bad = packets.clone();
        for _ in 0..1 + random(3) {
            let u = 1 + random(bad.len() - 1);
            // half of the damage in the headers, where it changes what is decoded and how
            let near = if random(2) == 0 { bad[u].len().min(40) } else { bad[u].len() };
            let at = random(near);
            bad[u][at] ^= 1 << random(8);
            if random(4) == 0 {
                let keep = 1 + random(bad[u].len());
                bad[u].truncate(keep);
            }
        }
        let name = format!("damaged trial {trial}");
        let (want, errors) = decode(&name, &bad, 1);
        failed += usize::from(errors > 0);
        for threads in [2, 5, 24] {
            let (got, _) = decode(&name, &bad, threads);
            let times = |v: &[(i64, Vec<u8>)]| v.iter().map(|f| f.0).collect::<Vec<_>>();
            assert_eq!(times(&got), times(&want), "{name} on {threads} threads");
            assert!(got == want, "{name} on {threads} threads: the pictures differ");
        }
    }
    assert!(failed > 0, "no trial damaged anything the decoder noticed");
}
