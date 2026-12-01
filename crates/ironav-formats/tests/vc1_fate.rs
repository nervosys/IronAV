//! The VC-1 (WMV3, Simple and Main profile, progressive) decoder against FFmpeg's FATE references
//! for the `vc1test` samples SMM0005 and SMM0015 (`tests/ref/fate/vc1test_smm0005` and
//! `vc1test_smm0015`, copied into `tests/data/fate/`). Each reference line is a frame: its stream,
//! presentation time, decode time, duration, size in bytes and the Adler-32 of the frame's bytes
//! (planar 4:2:0 at the picture size).
//!
//! The samples are not in the repository. They are read from the directory named by the environment
//! variable `IRONAV_FATE_SAMPLES` (its `vc1` subdirectory holds `SMM0005.rcv` and `SMM0015.rcv`);
//! without the variable, or without a file, a test prints why it is skipped and passes.

use ironav_core::Frame;
use std::path::{Path, PathBuf};

/// The samples directory, when the environment names one that holds the file `name`.
fn sample(name: &str) -> Option<PathBuf> {
    let dir = match std::env::var_os("IRONAV_FATE_SAMPLES") {
        Some(d) => PathBuf::from(d),
        None => {
            eprintln!("skipped: IRONAV_FATE_SAMPLES is not set");
            return None;
        }
    };
    let file = dir.join("vc1").join(name);
    if file.is_file() {
        Some(file)
    } else {
        eprintln!("skipped: {} is not there", file.display());
        None
    }
}

/// One FATE reference line: (presentation time, duration, size, Adler-32).
#[derive(Debug, PartialEq, Eq)]
struct Reference {
    pts: i64,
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
                pts: f[1].parse().expect("pts"),
                size: f[4].parse().expect("size"),
                adler: u32::from_str_radix(f[5].trim_start_matches("0x"), 16).expect("adler"),
            }
        })
        .collect()
}

/// Adler-32 of `data`, as FFmpeg's framecrc prints it: `av_adler32_update(0, ...)`, which starts from
/// zero rather than from zlib's one.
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

/// Decodes every picture of the stream in `file`: (presentation time, the frame's bytes). A
/// packet or frame error ends the decode with the error text.
fn decode_all(file: &Path) -> (Vec<(i64, Vec<u8>)>, Option<String>) {
    let mut demux = match ironav_formats::open_demuxer(file) {
        Ok(d) => d,
        Err(e) => return (Vec::new(), Some(format!("open: {e}"))),
    };
    let stream = demux.streams()[0].clone();
    let mut dec = match ironav_codec::new_decoder_for(&stream) {
        Ok(d) => d,
        Err(e) => return (Vec::new(), Some(format!("decoder: {e}"))),
    };
    let mut out = Vec::new();
    let take = |frames: Vec<Frame>, out: &mut Vec<(i64, Vec<u8>)>| {
        for f in frames {
            if let Frame::Video(v) = f {
                out.push((v.pts, v.planes.concat()));
            }
        }
    };
    loop {
        match demux.read_packet() {
            Ok(Some(p)) => match dec.decode(&p) {
                Ok(frames) => take(frames, &mut out),
                Err(e) => return (out, Some(format!("decode: {e}"))),
            },
            Ok(None) => break,
            Err(e) => return (out, Some(format!("packet: {e}"))),
        }
    }
    match dec.flush() {
        Ok(frames) => take(frames, &mut out),
        Err(e) => return (out, Some(format!("flush: {e}"))),
    }
    (out, None)
}

/// Compares the decode of `sample_name` with its reference, frame by frame, and returns the number of
/// leading frames that match in presentation time, size and Adler-32, the number of reference frames,
/// the number of decoded frames, and a report that names the first mismatch and any error that stopped
/// the decode.
fn compare_sample(sample_name: &str, reference_name: &str) -> Option<(usize, usize, usize, String)> {
    let file = sample(sample_name)?;
    let refs = references(reference_name);
    let (frames, error) = decode_all(&file);
    let got: Vec<Reference> = frames.iter().map(|(pts, data)| Reference { pts: *pts, size: data.len(), adler: adler32(data) }).collect();
    let matching = got.iter().zip(&refs).take_while(|(g, r)| g == r).count();
    let mut report = format!("{sample_name}: {matching} of {} reference frames match bit-exactly; decoded {} frames", refs.len(), got.len());
    if let Some(i) = got.iter().zip(&refs).position(|(g, r)| g != r) {
        report.push_str(&format!("; first mismatch at frame {i}: got {:?}, want {:?}", got[i], refs[i]));
    } else if got.len() < refs.len() {
        report.push_str(&format!("; missing frame {}: want {:?}", got.len(), refs[got.len()]));
    }
    if let Some(e) = &error {
        report.push_str(&format!("; stopped with {e}"));
    }
    Some((matching, refs.len(), got.len(), report))
}

/// The leading frames that must match. Each sample's report is printed, with the frames still to
/// match.
fn check_leading(sample_name: &str, reference_name: &str, leading: usize) {
    let Some((matching, total, _, report)) = compare_sample(sample_name, reference_name) else { return };
    eprintln!("{report}");
    assert!(matching >= leading, "{report}");
    assert!(total > 0, "the reference has no frames");
}

/// Every frame of the sample matches its reference, and the decode has no more or fewer frames.
fn check_full(sample_name: &str, reference_name: &str) {
    let Some((matching, total, decoded, report)) = compare_sample(sample_name, reference_name) else { return };
    assert!(matching == total && decoded == total, "{report}");
}

#[test]
fn smm0005_leading_frames_match_fate() {
    check_leading("SMM0005.rcv", "vc1test_smm0005", 24);
}

#[test]
fn smm0015_leading_frames_match_fate() {
    check_leading("SMM0015.rcv", "vc1test_smm0015", 25);
}

#[test]
fn smm0005_frames_match_fate() {
    check_full("SMM0005.rcv", "vc1test_smm0005");
}

#[test]
fn smm0015_frames_match_fate() {
    check_full("SMM0015.rcv", "vc1test_smm0015");
}

#[test]
fn sa00040_frames_match_fate() {
    check_full("SA00040.vc1", "vc1_sa00040");
}

#[test]
fn sa00050_frames_match_fate() {
    check_full("SA00050.vc1", "vc1_sa00050");
}

/// Slices: the P-picture loop filter leaves the edge between two slices alone.
#[test]
fn sa10091_frames_match_fate() {
    check_full("SA10091.vc1", "vc1_sa10091");
}

#[test]
fn sa20021_frames_match_fate() {
    check_full("SA20021.vc1", "vc1_sa20021");
}

/// The interlaced samples are refused with a clear error, before any picture is output.
#[test]
fn interlaced_samples_are_refused() {
    for name in ["SA10143.vc1", "ilaced_twomv.vc1"] {
        let Some(file) = sample(name) else { continue };
        let (frames, error) = decode_all(&file);
        let error = error.unwrap_or_else(|| panic!("{name}: decoded {} frames without an error", frames.len()));
        assert!(error.contains("interlaced"), "{name}: {error}");
    }
}

/// A truncated or damaged file is read and decoded without a panic: the decode stops or continues
/// with whatever it can read, and it always ends.
#[test]
fn truncated_and_damaged_samples_do_not_panic() {
    let dir = std::env::temp_dir().join(format!("ironav-vc1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["SMM0005.rcv", "SA00040.vc1", "SA20021.vc1"] {
        let Some(file) = sample(name) else { continue };
        let bytes = std::fs::read(&file).expect("reading the sample");
        let ext = name.rsplit('.').next().unwrap_or("bin");
        let mut cases: Vec<Vec<u8>> = vec![
            bytes[..0].to_vec(),
            bytes[..3].to_vec(),
            bytes[..24].to_vec(),
            bytes[..40].to_vec(),
            bytes[..bytes.len() / 2].to_vec(),
            bytes[..bytes.len() - 1].to_vec(),
        ];
        for at in [40usize, 200, bytes.len() / 3, bytes.len() / 2] {
            let mut d = bytes.clone();
            for k in 0..16 {
                if let Some(b) = d.get_mut(at + k) {
                    *b ^= 0xA5;
                }
            }
            cases.push(d);
        }
        for (i, case) in cases.iter().enumerate() {
            let path = dir.join(format!("case{i}.{ext}"));
            std::fs::write(&path, case).unwrap();
            // the open, the packets and the decode may each fail; none may panic
            let _ = decode_all(&path);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
