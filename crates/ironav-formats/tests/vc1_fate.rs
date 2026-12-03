//! The VC-1 decoder against FFmpeg's FATE references: the `vc1test` samples SMM0005 and SMM0015
//! (WMV3, Simple and Main profile) and the Advanced profile samples of the `vc1` suite, and the
//! Advanced profile MP4 `isom/vc1-wmapro.ism` (with B pictures; its video is decoded, its WMA Pro
//! audio is not). The references are in `tests/data/fate/`. Each reference line is a frame: its
//! stream, presentation time, decode time, duration, size in bytes and the Adler-32 of the frame's
//! bytes (planar 4:2:0 at the picture size).
//!
//! The samples are not in the repository. They are read from the directory named by the environment
//! variable `IRONAV_FATE_SAMPLES` (its `vc1` subdirectory holds the `vc1` samples, its `isom`
//! subdirectory the ism); without the variable, or without a file, a test prints why it is skipped
//! and passes.

use ironav_core::{FieldOrder, Frame};
use std::path::{Path, PathBuf};

/// The samples directory, when the environment names one that holds the file `name`.
fn sample(name: &str) -> Option<PathBuf> {
    sample_at(&format!("vc1/{name}"))
}

/// The file at `relative` (under the samples directory), when it is there.
fn sample_at(relative: &str) -> Option<PathBuf> {
    let dir = match std::env::var_os("IRONAV_FATE_SAMPLES") {
        Some(d) => PathBuf::from(d),
        None => {
            eprintln!("skipped: IRONAV_FATE_SAMPLES is not set");
            return None;
        }
    };
    let file = dir.join(relative);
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

struct DecodedPicture {
    pts: i64,
    data: Vec<u8>,
    field_order: FieldOrder,
}

/// Decodes the first video stream of `file`. A packet or frame error ends the decode with the error text.
fn decode_all(file: &Path) -> (Vec<DecodedPicture>, Option<String>) {
    let mut demux = match ironav_formats::open_demuxer(file) {
        Ok(d) => d,
        Err(e) => return (Vec::new(), Some(format!("open: {e}"))),
    };
    let Some(stream) = demux.streams().iter().find(|s| s.codec.media_type() == ironav_core::MediaType::Video).cloned() else {
        return (Vec::new(), Some("no video stream".to_string()));
    };
    let index = stream.index;
    let mut dec = match ironav_codec::new_decoder_for(&stream) {
        Ok(d) => d,
        Err(e) => return (Vec::new(), Some(format!("decoder: {e}"))),
    };
    let mut out = Vec::new();
    let take = |frames: Vec<Frame>, orders: Vec<FieldOrder>, out: &mut Vec<DecodedPicture>| {
        for (i, f) in frames.into_iter().enumerate() {
            if let Frame::Video(v) = f {
                out.push(DecodedPicture {
                    pts: v.pts,
                    data: v.planes.concat(),
                    field_order: orders.get(i).copied().unwrap_or_default(),
                });
            }
        }
    };
    loop {
        match demux.read_packet() {
            Ok(Some(p)) if p.stream != index => {}
            Ok(Some(p)) => match dec.decode(&p) {
                Ok(frames) => take(frames, dec.field_orders(), &mut out),
                Err(e) => return (out, Some(format!("decode: {e}"))),
            },
            Ok(None) => break,
            Err(e) => return (out, Some(format!("packet: {e}"))),
        }
    }
    match dec.flush() {
        Ok(frames) => take(frames, dec.field_orders(), &mut out),
        Err(e) => return (out, Some(format!("flush: {e}"))),
    }
    (out, None)
}

/// The result of a comparison: the leading frames that match in presentation time, size and
/// Adler-32, the number of reference frames, the number of decoded frames, whether the presentation
/// times increase, and a report that names the first mismatch and any error that stopped the decode.
struct Comparison {
    matching: usize,
    total: usize,
    decoded: usize,
    increasing: bool,
    /// every decoded frame's presentation time equals the reference's
    same_times: bool,
    field_orders: Vec<FieldOrder>,
    report: String,
}

/// Compares the decode of `file` with the reference `reference_name`, frame by frame.
fn compare_file(file: &Path, label: &str, reference_name: &str) -> Comparison {
    let refs = references(reference_name);
    let (frames, error) = decode_all(file);
    let got: Vec<Reference> = frames.iter().map(|f| Reference { pts: f.pts, size: f.data.len(), adler: adler32(&f.data) }).collect();
    // a frame matches when its size and Adler-32 do: the reference's presentation times are FFmpeg's
    // guesses for a stream with B pictures, and only their order is required here
    let same = |g: &Reference, r: &Reference| g.size == r.size && g.adler == r.adler;
    let matching = got.iter().zip(&refs).take_while(|(g, r)| same(g, r)).count();
    let increasing = frames.windows(2).all(|w| w[0].pts < w[1].pts);
    let same_times = got.len() == refs.len() && got.iter().zip(&refs).all(|(g, r)| g.pts == r.pts);
    let mut report = format!("{label}: {matching} of {} reference frames match bit-exactly; decoded {} frames", refs.len(), got.len());
    if let Some(i) = got.iter().zip(&refs).position(|(g, r)| !same(g, r)) {
        report.push_str(&format!("; first mismatch at frame {i}: got {:?}, want {:?}", got[i], refs[i]));
    } else if got.len() < refs.len() {
        report.push_str(&format!("; missing frame {}: want {:?}", got.len(), refs[got.len()]));
    }
    if !increasing {
        report.push_str("; presentation times do not increase");
    }
    if let Some(e) = &error {
        report.push_str(&format!("; stopped with {e}"));
    }
    if !same_times {
        report.push_str("; presentation times differ from the reference's");
    }
    let field_orders = frames.into_iter().map(|f| f.field_order).collect();
    Comparison { matching, total: refs.len(), decoded: got.len(), increasing, same_times, field_orders, report }
}

/// Compares the decode of the `vc1` sample `sample_name` with its reference, if the sample is there.
fn compare_sample(sample_name: &str, reference_name: &str) -> Option<Comparison> {
    let file = sample(sample_name)?;
    Some(compare_file(&file, sample_name, reference_name))
}

/// The leading frames that must match. Each sample's report is printed, with the frames still to
/// match.
fn check_leading(sample_name: &str, reference_name: &str, leading: usize) {
    let Some(c) = compare_sample(sample_name, reference_name) else { return };
    eprintln!("{}", c.report);
    assert!(c.matching >= leading, "{}", c.report);
    assert!(c.total > 0, "the reference has no frames");
}

impl Comparison {
    /// Checks every frame and presentation time against the reference.
    fn assert_full(&self) {
        assert!(self.matching == self.total && self.decoded == self.total && self.increasing && self.same_times, "{}", self.report);
    }
}

fn check_full(sample_name: &str, reference_name: &str) {
    let Some(c) = compare_sample(sample_name, reference_name) else { return };
    c.assert_full();
}

/// `check_full` for a sample at `relative` under the samples directory, with presentation times
/// required in order only (the ism's come from its fragments, FATE's are FFmpeg's guesses).
fn check_full_at(relative: &str, label: &str, reference_name: &str) {
    let Some(file) = sample_at(relative) else { return };
    let c = compare_file(&file, label, reference_name);
    eprintln!("{}", c.report);
    assert!(c.matching == c.total && c.decoded == c.total && c.increasing, "{}", c.report);
}

/// The Advanced profile MP4 (fragmented, with B pictures; `-an`): its 120 video frames match FATE's
/// `vc1-ism` reference, with presentation times in order.
#[test]
fn ism_video_frames_match_fate() {
    check_full_at("isom/vc1-wmapro.ism", "isom/vc1-wmapro.ism", "vc1-ism");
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

/// Field pictures with B fields: every frame is two field pictures (I/P, P/P, B/B, ...), and all 30
/// frames match FATE's reference bit-exactly, with its presentation times.
#[test]
fn sa10143_frames_match_fate() {
    let Some(c) = compare_sample("SA10143.vc1", "vc1_sa10143") else { return };
    c.assert_full();
    assert_eq!(c.field_orders, vec![FieldOrder::TopFirst; 30]);
}

#[test]
fn sa20021_frames_match_fate() {
    check_full("SA20021.vc1", "vc1_sa20021");
}

/// The interlaced samples are refused with a clear error, before any picture is output.
/// FFmpeg 8's VC-1 parser puts the end-of-sequence marker in a packet of its own, and a stream can
/// carry a packet of headers only: SA10091 fed that way (its headers repeated in a packet of their
/// own, the marker split off the last packet) decodes to the same frames.
#[test]
fn header_only_and_end_of_sequence_packets_decode_the_same() {
    let Some(file) = sample("SA10091.vc1") else { return };
    let (want, error) = decode_all(&file);
    assert!(error.is_none(), "{error:?}");
    let mut demux = ironav_formats::open_demuxer(&file).expect("open");
    let stream = demux.streams()[0].clone();
    let mut packets = Vec::new();
    while let Some(p) = demux.read_packet().expect("packet") {
        packets.push(p);
    }
    let first = packets[0].clone();
    let frame_at = first.data.windows(4).position(|w| w == [0, 0, 1, 0x0D]).expect("a frame start code");
    assert!(frame_at > 0, "the first packet starts with its headers");
    let mut headers = first.clone();
    headers.data = first.data[..frame_at].to_vec();
    let mut fed = vec![headers];
    fed.extend(packets.iter().cloned());
    let mut last = fed.pop().expect("a last packet");
    if last.data.ends_with(&[0, 0, 1, 0x0A]) {
        last.data = last.data[..last.data.len() - 4].to_vec();
    }
    let mut marker = last.clone();
    marker.data = vec![0, 0, 1, 0x0A];
    fed.push(last);
    fed.push(marker);
    let mut dec = ironav_codec::new_decoder_for(&stream).expect("decoder");
    let mut got = Vec::new();
    for p in &fed {
        for f in dec.decode(p).expect("decode") {
            if let Frame::Video(v) = f {
                got.push((v.pts, v.planes.concat()));
            }
        }
    }
    for f in dec.flush().expect("flush") {
        if let Frame::Video(v) = f {
            got.push((v.pts, v.planes.concat()));
        }
    }
    assert_eq!(got.len(), want.len(), "the frame count");
    assert!(got.iter().zip(want).all(|((pts, data), expected)| *pts == expected.pts && *data == expected.data), "the frames differ");
}

/// Whether a packet's frame is a B or BI picture, from the bits after its FRAME start code: for a
/// field-coded frame the FPTYPE (bit 2 of the three set for B fields); for a progressive or frame
/// picture the PTYPE, unary (a run of one bits: 1 B, 3 BI). `None` when the packet has no frame.
fn is_b_packet(data: &[u8]) -> Option<bool> {
    let at = data.windows(4).position(|w| w == [0, 0, 1, 0x0D])? + 4;
    let mut pos = 0usize;
    let mut bit = || {
        let byte = *data.get(at + pos / 8)?;
        let b = (byte >> (7 - pos % 8)) & 1;
        pos += 1;
        Some(b as u32)
    };
    // FCM: 0 progressive, 1 frame, 2 field (the bits 0, 10 and 11)
    let fcm = if bit()? == 0 { 0 } else { bit()? + 1 };
    if fcm == 2 {
        let fptype = (bit()? << 2) | (bit()? << 1) | bit()?;
        return Some(fptype & 4 != 0);
    }
    let mut ones = 0;
    while ones < 4 && bit()? == 1 {
        ones += 1;
    }
    Some(ones == 1 || ones == 3)
}

/// The anchor frames (I and P) of an interlaced sample: B packets are skipped, as FFmpeg's
/// `-skip_frame noref` skips them, and every decoded anchor frame must match FFmpeg's Adler-32s.
fn check_anchors(sample_name: &str, reference_name: &str, expected_count: usize) {
    let Some(file) = sample(sample_name) else { return };
    let refs = references(reference_name);
    let mut demux = ironav_formats::open_demuxer(&file).expect("open");
    let stream = demux.streams().iter().find(|s| s.codec.media_type() == ironav_core::MediaType::Video).cloned().expect("a video stream");
    let index = stream.index;
    let mut dec = ironav_codec::new_decoder_for(&stream).expect("decoder");
    let mut got: Vec<Reference> = Vec::new();
    let mut skipped = 0usize;
    let mut error: Option<String> = None;
    let take = |frames: Vec<Frame>, got: &mut Vec<Reference>| {
        for f in frames {
            if let Frame::Video(v) = f {
                let data = v.planes.concat();
                got.push(Reference { pts: v.pts, size: data.len(), adler: adler32(&data) });
            }
        }
    };
    while let Some(p) = demux.read_packet().expect("packet") {
        if p.stream != index {
            continue;
        }
        if is_b_packet(&p.data) == Some(true) {
            skipped += 1;
            continue;
        }
        match dec.decode(&p) {
            Ok(frames) => take(frames, &mut got),
            Err(e) => {
                error = Some(format!("decode: {e}"));
                break;
            }
        }
    }
    if error.is_none() {
        match dec.flush() {
            Ok(frames) => take(frames, &mut got),
            Err(e) => error = Some(format!("flush: {e}")),
        }
    }
    let matching = got.iter().zip(&refs).take_while(|(g, r)| g.size == r.size && g.adler == r.adler).count();
    let mut report = format!("{sample_name}: {matching} of {} anchor frames match bit-exactly; decoded {} anchor frames; {skipped} B packets skipped", refs.len(), got.len());
    if let Some(i) = got.iter().zip(&refs).position(|(g, r)| !(g.size == r.size && g.adler == r.adler)) {
        report.push_str(&format!("; first mismatch at frame {i}: got {:?}, want {:?}", got[i], refs[i]));
    } else if got.len() < refs.len() {
        report.push_str(&format!("; missing frame {}: want {:?}", got.len(), refs[got.len()]));
    }
    if let Some(e) = &error {
        report.push_str(&format!("; stopped with {e}"));
    }
    eprintln!("{report}");
    assert_eq!(refs.len(), expected_count, "the reference has {expected_count} anchor frames");
    assert!(matching == refs.len() && got.len() == refs.len(), "{report}");
}

/// The anchor frames (I and P) of SA10143, the sample of frames coded as two field pictures: every
/// frame's B fields are left out, as FFmpeg's `-skip_frame noref` leaves them, and the 16 anchor
/// frames must match FFmpeg's Adler-32s, in order. The presentation times are not compared.
#[test]
fn sa10143_anchor_frames_match_ffmpeg() {
    check_anchors("SA10143.vc1", "vc1_sa10143_anchors", 16);
}

/// Interlaced frame pictures mixed with field pictures: I, P and B interlaced frames (FCM FRAME)
/// and P/P, B/B field pairs (FCM FIELD) at 1920x1080. All 13 frames match FATE's reference
/// bit-exactly, with its presentation times and top-field-first metadata.
#[test]
fn ilaced_twomv_frames_match_fate() {
    let Some(c) = compare_sample("ilaced_twomv.vc1", "vc1_ilaced_twomv") else { return };
    c.assert_full();
    assert_eq!(c.field_orders, vec![FieldOrder::TopFirst; 13]);
}

/// The anchor frames (I and P, mixing FCM FRAME and FCM FIELD) of `ilaced_twomv.vc1` match
/// FFmpeg's `-skip_frame noref` reference bit-exactly.
#[test]
fn ilaced_twomv_anchor_frames_match_ffmpeg() {
    check_anchors("ilaced_twomv.vc1", "vc1_ilaced_twomv_anchors", 5);
}

/// A truncated or damaged file is read and decoded without a panic: the decode stops or continues
/// with whatever it can read, and it always ends.
#[test]
fn truncated_and_damaged_samples_do_not_panic() {
    let dir = std::env::temp_dir().join(format!("ironav-vc1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["SMM0005.rcv", "SA00040.vc1", "SA20021.vc1", "SA10143.vc1", "ilaced_twomv.vc1"] {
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
