//! VC-1 played from the containers that carry it: WMV3 (Simple and Main profile) from ASF (`.asf`,
//! `.wmv`), AVI and Matroska, and the Advanced profile (`WVC1`, the `vc-1` MP4 sample entry with its
//! `dvc1` box) from ASF, AVI, Matroska and MP4. Each FATE sample is remuxed by FFmpeg with `-c copy`
//! into each container, then opened with IronAV, decoded, and every frame compared with FFmpeg's
//! reference: `vc1test_smm0005` and `vc1test_smm0015` (WMV3, with B frames and I and P pictures) and
//! `vc1_sa00050` and `vc1_sa10091` (Advanced profile; `SA10091` has slices). Each reference frame's
//! size and Adler-32 of its planar 4:2:0 bytes must match, in order, and the frame counts must agree.
//! The presentation times must be strictly increasing; they are not compared with the references,
//! which count frames, because each container keeps its own time base.
//!
//! The samples are not in the repository: they are read from the directory named by the environment
//! variable `IRONAV_FATE_SAMPLES` (its `vc1` subdirectory). Without the variable, a sample, or an
//! `ffmpeg` on PATH, a test prints why it is skipped and passes.

use ironav_core::{Frame, StreamParams};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The sample `name` in the FATE samples directory, when the environment names one and it has the file.
fn sample(name: &str) -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("IRONAV_FATE_SAMPLES") else {
        eprintln!("skipped: IRONAV_FATE_SAMPLES is not set");
        return None;
    };
    let file = PathBuf::from(dir).join("vc1").join(name);
    if file.is_file() {
        Some(file)
    } else {
        eprintln!("skipped: {} is not there", file.display());
        None
    }
}

/// Whether an `ffmpeg` runs from PATH.
fn have_ffmpeg() -> bool {
    let ok = Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("skipped: ffmpeg is not on PATH");
    }
    ok
}

/// One FATE reference frame: its size and Adler-32.
#[derive(Debug, PartialEq, Eq)]
struct Reference {
    size: usize,
    adler: u32,
}

fn references(name: &str) -> Vec<Reference> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fate").join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            assert_eq!(f.len(), 6, "a reference line: {l}");
            Reference {
                size: f[4].parse().expect("size"),
                adler: u32::from_str_radix(f[5].trim_start_matches("0x"), 16).expect("adler"),
            }
        })
        .collect()
}

/// Adler-32 as FFmpeg's framecrc prints it: from zero, not from zlib's one.
fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (0u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// A scratch directory unique to this process and test, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("ironav-vc1-containers-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("creating the scratch directory");
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Remuxes `input` into `output` with FFmpeg, copying the stream.
fn remux(input: &Path, output: &Path) {
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(input)
        .args(["-c", "copy"])
        .arg(output)
        .output()
        .expect("running ffmpeg");
    assert!(status.status.success(), "ffmpeg could not remux {}: {}", output.display(), String::from_utf8_lossy(&status.stderr));
}

/// Decodes the first video stream of `file`, after a seek to `seek_to` seconds when given: the time the
/// seek landed on, and (presentation time, the frame's planes concatenated) of each frame.
fn decode_video(file: &Path, seek_to: Option<f64>) -> Result<(f64, Vec<(i64, Vec<u8>)>), String> {
    let mut demux = ironav_formats::open_demuxer(file).map_err(|e| format!("open: {e}"))?;
    let streams = demux.streams().to_vec();
    let index = streams.iter().position(|s| matches!(s.params, StreamParams::Video { .. })).ok_or("no video stream")?;
    let mut dec = ironav_codec::new_decoder_for(&streams[index]).map_err(|e| format!("decoder: {e}"))?;
    let landing = match seek_to {
        Some(t) => demux.seek(t).map_err(|e| format!("seek: {e}"))?,
        None => 0.0,
    };
    let mut out = Vec::new();
    let take = |frames: Vec<Frame>, out: &mut Vec<(i64, Vec<u8>)>| {
        for f in frames {
            if let Frame::Video(v) = f {
                out.push((v.pts, v.planes.concat()));
            }
        }
    };
    while let Some(p) = demux.read_packet().map_err(|e| format!("packet: {e}"))? {
        if p.stream != index {
            continue;
        }
        take(dec.decode(&p).map_err(|e| format!("decode: {e}"))?, &mut out);
    }
    take(dec.flush().map_err(|e| format!("flush: {e}"))?, &mut out);
    Ok((landing, out))
}

/// Remuxes the sample into each of the `containers` (file extensions) and checks the decode of each
/// against the FATE reference.
fn check_containers(test: &str, sample_name: &str, reference_name: &str, containers: &[&str]) {
    let Some(input) = sample(sample_name) else { return };
    if !have_ffmpeg() {
        return;
    }
    let refs = references(reference_name);
    assert!(!refs.is_empty(), "the reference has no frames");
    let scratch = Scratch::new(test);
    let stem = Path::new(sample_name).file_stem().and_then(|s| s.to_str()).unwrap_or("sample").to_string();
    for &ext in containers {
        let out = scratch.0.join(format!("{stem}.{ext}"));
        remux(&input, &out);
        let (_, frames) = decode_video(&out, None).unwrap_or_else(|e| panic!("{ext}: {e}"));
        let got: Vec<(usize, u32)> = frames.iter().map(|(_, data)| (data.len(), adler32(data))).collect();
        let want: Vec<(usize, u32)> = refs.iter().map(|r| (r.size, r.adler)).collect();
        let matching = got.iter().zip(&want).take_while(|(g, w)| g == w).count();
        let times: Vec<i64> = frames.iter().map(|f| f.0).collect();
        eprintln!("{sample_name} in {ext}: {matching} of {} reference frames match; decoded {} frames; pts {times:?}", want.len(), got.len());
        assert_eq!(got.len(), want.len(), "{ext}: the frame count (the first {matching} frames match)");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "{ext}: frame {i} (size, Adler-32)");
        }
        for pair in frames.windows(2) {
            assert!(pair[0].0 < pair[1].0, "{ext}: presentation times are not increasing: {} then {}", pair[0].0, pair[1].0);
        }
    }
}

#[test]
fn smm0005_b_frames_decode_from_asf_avi_and_matroska() {
    check_containers("smm0005", "SMM0005.rcv", "vc1test_smm0005", &["asf", "avi", "mkv"]);
}

#[test]
fn smm0015_i_and_p_frames_decode_from_asf_avi_and_matroska() {
    check_containers("smm0015", "SMM0015.rcv", "vc1test_smm0015", &["asf", "avi", "mkv"]);
}

/// A seek in the ASF remux lands on a key frame (WMV3's bitstream does not say which picture is one, so
/// the payload's key-frame bit does), and the frames from there on are the reference's frames from that
/// one on.
#[test]
fn asf_seek_lands_on_a_key_frame_and_decodes_on_from_it() {
    let Some(input) = sample("SMM0015.rcv") else { return };
    if !have_ffmpeg() {
        return;
    }
    let refs = references("vc1test_smm0015");
    let scratch = Scratch::new("seek");
    let out = scratch.0.join("SMM0015.asf");
    remux(&input, &out);
    let (landing, frames) = decode_video(&out, Some(0.5)).unwrap_or_else(|e| panic!("asf: {e}"));
    // the frames are 40 ms apart in this file, so the first one decoded is the frame at the landing time
    let first = (landing * 1000.0 / 40.0).round() as usize;
    eprintln!("asf seek to 0.5 s landed at {landing} s (frame {first}); {} frames decoded after it", frames.len());
    assert!(first < refs.len() && frames.len() == refs.len() - first, "{} frames after frame {first}", frames.len());
    assert_eq!(frames[0].0, (first as i64) * 40, "the first frame is at the landing time");
    for (i, (_, data)) in frames.iter().enumerate() {
        let want = &refs[first + i];
        assert_eq!((data.len(), adler32(data)), (want.size, want.adler), "frame {} after the seek", first + i);
    }
}

/// The Advanced profile (progressive, I and P pictures) from every container: ASF, AVI, Matroska and
/// MP4 (the `vc-1` sample entry with its `dvc1` box).
#[test]
fn sa00050_advanced_profile_decodes_from_asf_avi_matroska_and_mp4() {
    check_containers("sa00050", "SA00050.vc1", "vc1_sa00050", &["asf", "avi", "mkv", "mp4"]);
}

/// The Advanced profile with slices, from every container.
#[test]
fn sa10091_advanced_profile_slices_decode_from_asf_avi_matroska_and_mp4() {
    check_containers("sa10091", "SA10091.vc1", "vc1_sa10091", &["asf", "avi", "mkv", "mp4"]);
}

/// The Advanced profile interlaced (mixed frame and field pictures), from ASF, AVI, Matroska and MP4.
#[test]
fn ilaced_twomv_decodes_from_asf_avi_matroska_and_mp4() {
    check_containers("ilaced_twomv", "ilaced_twomv.vc1", "vc1_ilaced_twomv", &["asf", "avi", "mkv", "mp4"]);
}
