//! MXF demuxing against FFmpeg: the streams and their parameters match `ffprobe`, the packets match
//! FFmpeg's (payload bytes, sizes, presentation times and key frames), the MPEG-2 and DNxHD pictures
//! decode byte-identically to FFmpeg's decode, seeks land on a key frame at or before the time, and
//! truncated files never panic. Skipped when `ffmpeg` and `ffprobe` are not on PATH.

use ironav_core::{Frame, Packet, StreamInfo, StreamParams};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tool(bin: &str, args: &[&str]) -> bool {
    Command::new(bin).args(args).output().is_ok_and(|o| o.status.success())
}

fn available() -> bool {
    tool("ffmpeg", &["-version"]) && tool("ffprobe", &["-version"])
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ironav-mxf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().is_ok_and(|s| s.success())
}

fn text(file: &Path, args: &[&str]) -> String {
    let out = Command::new("ffprobe").args(["-v", "error"]).args(args).arg(file).output().expect("ffprobe");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// One stream as `ffprobe` shows it: codec, and for video its size and pixel format.
#[derive(Debug, PartialEq)]
struct Probed {
    codec: String,
    kind: String,
    size: Option<(u32, u32)>,
    pix_fmt: String,
    sample_rate: Option<u32>,
    channels: Option<u32>,
}

fn probe_streams(file: &Path) -> Vec<Probed> {
    // key=value lines, a stream starting at its `index` line (the CSV form drops empty fields)
    let mut out: Vec<HashMap<String, String>> = Vec::new();
    for line in text(file, &["-show_entries", "stream=index,codec_name,codec_type,width,height,pix_fmt,sample_rate,channels", "-of", "default=noprint_wrappers=1"]).lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        if k == "index" {
            out.push(HashMap::new());
        }
        if let Some(s) = out.last_mut() {
            s.insert(k.to_string(), v.to_string());
        }
    }
    out.iter()
        .map(|s| {
            let get = |k: &str| s.get(k).cloned().unwrap_or_default();
            let num = |k: &str| s.get(k).and_then(|v| v.parse::<u32>().ok());
            Probed {
                codec: get("codec_name"),
                kind: get("codec_type"),
                size: num("width").zip(num("height")),
                pix_fmt: get("pix_fmt"),
                sample_rate: num("sample_rate"),
                channels: num("channels"),
            }
        })
        .collect()
}

/// One packet as `ffprobe` shows it: stream, presentation time (in the stream's units), size, key flag.
#[derive(Debug)]
struct ProbedPacket {
    stream: usize,
    pts: Option<i64>,
    size: usize,
    key: bool,
}

fn probe_packets(file: &Path) -> Vec<ProbedPacket> {
    text(file, &["-show_entries", "packet=stream_index,pts,size,flags", "-of", "csv=p=0"])
        .lines()
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            ProbedPacket { stream: f[0].parse().unwrap(), pts: f[1].parse().ok(), size: f[2].parse().unwrap(), key: f[3].starts_with('K') }
        })
        .collect()
}

/// FFmpeg's bytes of one stream's packets, concatenated in order.
fn ffmpeg_payload(dir: &Path, file: &Path, stream: usize) -> Vec<u8> {
    let out = dir.join(format!("payload-{stream}.bin"));
    assert!(ffmpeg(&["-i", file.to_str().unwrap(), "-map", &format!("0:{stream}"), "-c", "copy", "-f", "data", out.to_str().unwrap()]), "copying stream {stream}");
    std::fs::read(&out).unwrap()
}

/// Every packet IronAV reads, in order.
fn read_all(file: &Path) -> (Vec<StreamInfo>, Vec<Packet>) {
    let mut d = ironav_formats::open_demuxer(file).unwrap_or_else(|e| panic!("open {}: {e:?}", file.display()));
    let streams = d.streams().to_vec();
    let mut packets = Vec::new();
    while let Some(p) = d.read_packet().unwrap_or_else(|e| panic!("read {}: {e:?}", file.display())) {
        packets.push(p);
    }
    (streams, packets)
}

struct Clip {
    name: &'static str,
    /// The arguments after `-y`: inputs, codecs and the container.
    args: &'static [&'static str],
    /// Whether the clip has a video stream whose decode is compared (MPEG-2 or DNxHD).
    decode: bool,
}

const LAVFI_VIDEO: &str = "testsrc=size=320x240:rate=25";
const LAVFI_AUDIO: &str = "sine=frequency=440:sample_rate=48000";

fn clips() -> Vec<Clip> {
    vec![
        Clip {
            name: "mpeg2-long-gop-pcm16",
            args: &["-f", "lavfi", "-i", LAVFI_VIDEO, "-f", "lavfi", "-i", LAVFI_AUDIO, "-frames:v", "50", "-c:v", "mpeg2video", "-b:v", "4M", "-g", "12", "-bf", "2", "-c:a", "pcm_s16le", "-shortest", "-f", "mxf"],
            decode: true,
        },
        Clip {
            name: "mpeg2-intra-only",
            args: &["-f", "lavfi", "-i", LAVFI_VIDEO, "-frames:v", "25", "-c:v", "mpeg2video", "-g", "1", "-b:v", "4M", "-f", "mxf"],
            decode: true,
        },
        Clip {
            name: "mpeg2-long-gop-pcm24",
            args: &["-f", "lavfi", "-i", LAVFI_VIDEO, "-f", "lavfi", "-i", LAVFI_AUDIO, "-frames:v", "50", "-c:v", "mpeg2video", "-b:v", "4M", "-g", "12", "-bf", "2", "-c:a", "pcm_s24le", "-shortest", "-f", "mxf"],
            decode: true,
        },
        Clip {
            name: "dnxhd-1080i-422",
            args: &["-f", "lavfi", "-i", "testsrc=size=1920x1080:rate=25", "-frames:v", "10", "-c:v", "dnxhd", "-b:v", "36M", "-pix_fmt", "yuv422p", "-f", "mxf"],
            decode: true,
        },
        Clip {
            name: "h264-pcm16",
            args: &["-f", "lavfi", "-i", LAVFI_VIDEO, "-f", "lavfi", "-i", LAVFI_AUDIO, "-frames:v", "50", "-c:v", "libx264", "-g", "12", "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-shortest", "-f", "mxf"],
            decode: false,
        },
        Clip {
            name: "opatom-video",
            args: &["-f", "lavfi", "-i", LAVFI_VIDEO, "-frames:v", "50", "-c:v", "mpeg2video", "-g", "12", "-bf", "2", "-b:v", "4M", "-f", "mxf_opatom"],
            decode: true,
        },
        // D-10 (IMX 50): constant 250000-byte intra frames, interlaced 720x608, and AES3 audio
        Clip {
            name: "d10-imx50",
            args: &[
                "-f", "lavfi", "-i", "testsrc2=size=720x608:rate=25", "-f", "lavfi", "-i", LAVFI_AUDIO, "-frames:v", "25", "-vf", "setfield=tff",
                "-c:v", "mpeg2video", "-pix_fmt", "yuv422p", "-g", "1", "-flags", "+ildct+low_delay", "-intra_dc_precision", "2", "-non_linear_quant", "1",
                "-intra_vlc", "1", "-ps", "1", "-qmin", "1", "-qmax", "28", "-rc_max_vbv_use", "1", "-rc_min_vbv_use", "1", "-b:v", "50M", "-minrate", "50M",
                "-maxrate", "50M", "-bufsize", "2000000", "-rc_init_occupancy", "2000000", "-c:a", "pcm_s16le", "-shortest", "-f", "mxf_d10",
            ],
            decode: true,
        },
        Clip {
            name: "opatom-audio",
            args: &["-f", "lavfi", "-i", LAVFI_AUDIO, "-t", "1", "-c:a", "pcm_s16le", "-f", "mxf_opatom"],
            decode: false,
        },
    ]
}

/// Makes the clip into `dir`, or None (with a note) when FFmpeg cannot write it.
fn make(dir: &Path, c: &Clip) -> Option<PathBuf> {
    let file = dir.join(format!("{}.mxf", c.name));
    let mut args: Vec<&str> = Vec::new();
    args.extend_from_slice(c.args);
    args.push(file.to_str().unwrap());
    if ffmpeg(&args) && file.exists() {
        Some(file)
    } else {
        eprintln!("{}: skipped, FFmpeg cannot make it here", c.name);
        None
    }
}

#[test]
fn mxf_streams_and_packets_match_ffmpeg() {
    if !available() {
        eprintln!("skipped: ffmpeg and ffprobe are not on PATH");
        return;
    }
    let dir = scratch("packets");
    let mut failures = Vec::new();
    let mut checked = 0;
    for c in clips() {
        let Some(file) = make(&dir, &c) else { continue };
        let (streams, packets) = read_all(&file);
        let want_streams = probe_streams(&file);
        if streams.len() != want_streams.len() {
            let unsupported = ironav_formats::open_demuxer(&file).map(|d| d.unsupported_streams()).unwrap_or_default();
            failures.push(format!("{}: {} streams, FFmpeg has {} (left out: {unsupported:?})", c.name, streams.len(), want_streams.len()));
            continue;
        }
        for (i, (s, w)) in streams.iter().zip(&want_streams).enumerate() {
            let codec = s.codec.name();
            if codec != w.codec {
                failures.push(format!("{} stream {i}: codec {codec}, FFmpeg {}", c.name, w.codec));
            }
            match s.params {
                StreamParams::Video { width, height, .. } => {
                    if w.kind != "video" || w.size != Some((width, height)) {
                        failures.push(format!("{} stream {i}: size {width}x{height}, FFmpeg {:?}", c.name, w.size));
                    }
                }
                StreamParams::Audio { sample_rate, channels } => {
                    if w.kind != "audio" || w.sample_rate != Some(sample_rate) || w.channels != Some(channels as u32) {
                        failures.push(format!("{} stream {i}: {sample_rate} Hz x {channels}, FFmpeg {:?}", c.name, w));
                    }
                }
                _ => failures.push(format!("{} stream {i}: not audio or video", c.name)),
            }
        }
        // the packets, per stream: payload, size, presentation time and key frames
        let want_packets = probe_packets(&file);
        for (i, s) in streams.iter().enumerate() {
            let got: Vec<&Packet> = packets.iter().filter(|p| p.stream == i).collect();
            let want: Vec<&ProbedPacket> = want_packets.iter().filter(|p| p.stream == i).collect();
            if got.len() != want.len() {
                failures.push(format!("{} stream {i}: {} packets, FFmpeg {}", c.name, got.len(), want.len()));
                continue;
            }
            let mut mismatch = None;
            for (n, (g, w)) in got.iter().zip(&want).enumerate() {
                if g.data.len() != w.size {
                    mismatch = Some(format!("packet {n} is {} bytes, FFmpeg {}", g.data.len(), w.size));
                    break;
                }
                if w.pts.is_some_and(|p| p != g.pts) {
                    mismatch = Some(format!("packet {n} has pts {}, FFmpeg {:?}", g.pts, w.pts));
                    break;
                }
                if matches!(s.params, StreamParams::Video { .. }) && ironav_formats::is_keyframe(s.codec, &g.data).unwrap_or(false) != w.key {
                    mismatch = Some(format!("packet {n}: key frame flag {}, FFmpeg {}", !w.key, w.key));
                    break;
                }
            }
            if let Some(m) = mismatch {
                failures.push(format!("{} stream {i}: {m}", c.name));
                continue;
            }
            let payload: Vec<u8> = got.iter().flat_map(|p| p.data.iter().copied()).collect();
            if payload != ffmpeg_payload(&dir, &file, i) {
                failures.push(format!("{} stream {i}: payload differs from FFmpeg's", c.name));
                continue;
            }
            checked += 1;
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(checked > 0, "no clip could be made");
    assert!(failures.is_empty(), "MXF differs from FFmpeg:\n{}", failures.join("\n"));
}

/// FFmpeg's decode of `file`'s first video stream, as planar frames of `pix`.
fn ffmpeg_decode(dir: &Path, file: &Path, pix: &str) -> Vec<u8> {
    let raw = dir.join("decode.raw");
    assert!(
        ffmpeg(&["-cpuflags", "0", "-flags", "+bitexact", "-idct", "simple", "-i", file.to_str().unwrap(), "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix, raw.to_str().unwrap()]),
        "decoding {} with FFmpeg",
        file.display()
    );
    std::fs::read(&raw).unwrap()
}

#[test]
fn mxf_video_decodes_like_ffmpeg() {
    if !available() {
        eprintln!("skipped: ffmpeg and ffprobe are not on PATH");
        return;
    }
    let dir = scratch("decode");
    let mut failures = Vec::new();
    let mut done = 0;
    for c in clips().into_iter().filter(|c| c.decode) {
        let Some(file) = make(&dir, &c) else { continue };
        let (streams, packets) = read_all(&file);
        let Some((vi, stream)) = streams.iter().enumerate().find(|(_, s)| matches!(s.params, StreamParams::Video { .. })) else {
            failures.push(format!("{}: no video stream", c.name));
            continue;
        };
        let pix = probe_streams(&file)[vi].pix_fmt.clone();
        let want = ffmpeg_decode(&dir, &file, &pix);
        let mut dec = match ironav_codec::new_decoder_for(stream) {
            Ok(d) => d,
            Err(e) => {
                failures.push(format!("{}: no decoder: {e:?}", c.name));
                continue;
            }
        };
        let mut got = Vec::new();
        let mut frames = 0;
        let collect = |fs: Vec<Frame>, got: &mut Vec<u8>, frames: &mut usize| {
            for f in fs {
                if let Frame::Video(v) = f {
                    *frames += 1;
                    got.extend(v.planes.concat());
                }
            }
        };
        for p in packets.iter().filter(|p| p.stream == vi) {
            match dec.decode(p) {
                Ok(fs) => collect(fs, &mut got, &mut frames),
                Err(e) => {
                    failures.push(format!("{}: decode error {e:?}", c.name));
                    break;
                }
            }
        }
        if let Ok(fs) = dec.flush() {
            collect(fs, &mut got, &mut frames);
        }
        if got == want {
            println!("{}: {frames} frames, byte-identical to FFmpeg", c.name);
            done += 1;
        } else {
            let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            failures.push(format!("{}: {} bytes against FFmpeg's {}, first difference at {at}", c.name, got.len(), want.len()));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(done > 0, "no clip could be decoded");
    assert!(failures.is_empty(), "MXF video differs from FFmpeg:\n{}", failures.join("\n"));
}

#[test]
fn mxf_seeks_land_on_a_key_frame_before_the_time() {
    if !available() {
        eprintln!("skipped: ffmpeg and ffprobe are not on PATH");
        return;
    }
    let dir = scratch("seek");
    let c = &clips()[0];
    let Some(file) = make(&dir, c) else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let (streams, all) = read_all(&file);
    let vi = streams.iter().position(|s| matches!(s.params, StreamParams::Video { .. })).unwrap();
    let codec = streams[vi].codec;
    let rate = match streams[vi].params {
        StreamParams::Video { frame_rate, .. } => frame_rate.num as f64 / frame_rate.den as f64,
        _ => unreachable!(),
    };
    let mut failures = Vec::new();
    for t in [0.0, 0.3, 0.9, 1.0, 1.5, 0.1, 1.9] {
        let mut d = ironav_formats::open_demuxer(&file).unwrap();
        let landed = d.seek(t).unwrap();
        if landed > t + 1e-9 {
            failures.push(format!("seek to {t}: landed at {landed}, after the time"));
        }
        let p = loop {
            match d.read_packet().unwrap() {
                Some(p) if p.stream == vi => break p,
                Some(_) => continue,
                None => panic!("no video after seeking to {t}"),
            }
        };
        let same = all.iter().find(|q| q.stream == vi && q.pts == p.pts).expect("the packet is in the file");
        if same.data != p.data {
            failures.push(format!("seek to {t}: the packet at {} differs", p.pts));
        }
        if !ironav_formats::is_keyframe(codec, &p.data).unwrap_or(false) {
            failures.push(format!("seek to {t}: the packet at {:.2} s is not a key frame", p.pts as f64 / rate));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn truncated_mxf_does_not_panic() {
    if !available() {
        eprintln!("skipped: ffmpeg and ffprobe are not on PATH");
        return;
    }
    let dir = scratch("truncated");
    let mut made = 0;
    for c in clips() {
        let Some(file) = make(&dir, &c) else { continue };
        made += 1;
        let bytes = std::fs::read(&file).unwrap();
        let len = bytes.len();
        for cut in [0, 16, 100, 1000, len / 10, len / 3, len / 2, len * 3 / 4, len - 17, len - 1] {
            let cut_file = dir.join("cut.mxf");
            std::fs::write(&cut_file, &bytes[..cut.min(len)]).unwrap();
            // a file cut short may open with fewer streams or be refused; it must read to its end without a panic
            if let Ok(mut d) = ironav_formats::open_demuxer(&cut_file) {
                let mut n = 0;
                while let Ok(Some(_)) = d.read_packet() {
                    n += 1;
                    assert!(n < 1_000_000, "{} at {cut}: too many packets", c.name);
                }
                let _ = d.seek(0.5);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(made > 0, "no clip could be made");
}
