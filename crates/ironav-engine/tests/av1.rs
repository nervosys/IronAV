//! AV1 key frames, decoded by IronAV's software decoder and compared with libaom: `ffmpeg -c:v
//! libaom-av1` encodes intra-only streams into WebM, Matroska or MP4, and IronAV's decode of each
//! must equal libaom's (`ffmpeg -c:v libaom-av1 -i`) byte for byte. The tests skip when `ffmpeg`
//! is not on the PATH.

use ironav_codec::av1::enc::Av1Encoder;
use ironav_codec::av1::Av1Decoder;
use ironav_core::{Decoder, Frame, Packet, PixelFormat, Rational, StreamParams, VideoFrame};
use ironav_engine::{run, Job};
use std::path::PathBuf;
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ironav-av1-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// FFmpeg with libaom, which these tests use as the reference (Homebrew's FFmpeg, for one, has no libaom).
fn ffmpeg_available() -> bool {
    let lists = |what: &str| Command::new("ffmpeg").args(["-hide_banner", what]).output().is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("libaom-av1"));
    lists("-encoders") && lists("-decoders")
}

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().unwrap().success()
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// The picture data of a Y4M file: the frames without the stream header or the FRAME lines.
fn y4m_payload(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut rest = &b[b.iter().position(|&c| c == b'\n').unwrap() + 1..];
    while rest.starts_with(b"FRAME\n") {
        let next = find(&rest[6..], b"FRAME\n").map_or(rest.len(), |j| 6 + j);
        out.extend_from_slice(&rest[6..next]);
        rest = &rest[next..];
    }
    out
}

/// The post filters libaom leaves on: none unless a test turns deblocking on.
const NO_FILTERS: &str = "enable-cdef=0:enable-restoration=0:loopfilter-control=0";

struct Case<'a> {
    name: &'a str,
    container: &'a str,
    /// The lavfi source.
    src: &'a str,
    pix_fmt: &'a str,
    /// libaom's options after `-aom-params`, and any further encoder arguments.
    params: &'a str,
    args: &'a [&'a str],
    frames: u32,
    /// The key frame interval and libaom's speed.
    gop: &'a str,
    cpu: &'a str,
}

/// Encodes the case, decodes it with IronAV (software) and FFmpeg's libaom, and requires equal
/// pictures. Returns the number of bytes compared.
fn check(c: &Case) -> usize {
    let d = scratch(c.name);
    let src = d.join(format!("src.{}", c.container));
    let raw = d.join("ref.raw");
    let y4m = d.join("out.y4m");
    encode_and_reference(c, &src, &raw);
    let j = Job { input: src.display().to_string(), output: y4m.display().to_string(), hwaccel: "off".into(), ..Job::default() };
    let r = run(&j, &mut |_| {}).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    assert_eq!(r.format, "y4m", "{}", c.name);
    let (got, want) = (y4m_payload(&std::fs::read(&y4m).unwrap()), std::fs::read(&raw).unwrap());
    if got != want {
        let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
        panic!("{}: IronAV decodes libaom's AV1 differently ({} bytes, libaom {}; first difference at byte {i})", c.name, got.len(), want.len());
    }
    let _ = std::fs::remove_dir_all(&d);
    want.len()
}

/// Encodes the case into `src` with libaom and decodes it with libaom into `raw`.
fn encode_and_reference(c: &Case, src: &std::path::Path, raw: &std::path::Path) {
    let n = c.frames.to_string();
    let mut enc = vec!["-f", "lavfi", "-i", c.src, "-frames:v", &n, "-c:v", "libaom-av1", "-g", c.gop, "-cpu-used", c.cpu, "-pix_fmt", c.pix_fmt, "-aom-params", c.params];
    enc.extend_from_slice(c.args);
    enc.push(src.to_str().unwrap());
    assert!(ffmpeg(&enc), "{}: ffmpeg could not encode the stream", c.name);
    assert!(ffmpeg(&["-c:v", "libaom-av1", "-i", src.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", c.pix_fmt, raw.to_str().unwrap()]), "{}: ffmpeg could not decode", c.name);
}

/// The temporal units of an IVF file: a header of the size its bytes 6 and 7 give, then each unit
/// after a 12-byte header.
fn ivf_units(b: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = u16::from_le_bytes([b[6], b[7]]) as usize;
    while at + 12 <= b.len() {
        let n = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize;
        at += 12;
        out.push(b[at..(at + n).min(b.len())].to_vec());
        at += n;
    }
    out
}

/// Tiles on threads: libaom encodes the case into IVF, and IronAV's decoder must equal libaom's
/// decode byte for byte with its tiles on one thread, on four, and on the default number.
/// Returns the number of bytes compared.
fn check_threads(c: &Case) -> usize {
    let d = scratch(c.name);
    let (src, raw) = (d.join("src.ivf"), d.join("ref.raw"));
    encode_and_reference(c, &src, &raw);
    let want = std::fs::read(&raw).unwrap();
    let units = ivf_units(&std::fs::read(&src).unwrap());
    for threads in [1, 4, 0] {
        let mut dec = if threads == 0 { Av1Decoder::new(&[]) } else { Av1Decoder::with_threads(&[], threads) };
        let mut got: Vec<u8> = Vec::new();
        let mut take = |frames: Vec<Frame>| {
            for f in frames {
                let Frame::Video(v) = f else { panic!("{}: no picture", c.name) };
                got.extend(v.planes.iter().flatten());
            }
        };
        for (t, u) in units.iter().enumerate() {
            take(dec.decode(&Packet { stream: 0, pts: t as i64, duration: 1, data: u.clone() }).unwrap_or_else(|e| panic!("{}: {e}", c.name)));
        }
        take(dec.flush().unwrap_or_else(|e| panic!("{}: {e}", c.name)));
        if got != want {
            let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            panic!("{} on {threads} threads (0: the default): IronAV decodes libaom's AV1 differently ({} bytes, libaom {}; first difference at byte {i})", c.name, got.len(), want.len());
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    want.len()
}

fn case<'a>(name: &'a str, src: &'a str, params: &'a str, args: &'a [&'a str]) -> Case<'a> {
    Case { name, container: "webm", src, pix_fmt: "yuv420p", params, args, frames: 2, gop: "1", cpu: "6" }
}

/// An inter-coded case: one key frame, then `frames - 1` inter frames.
fn inter<'a>(name: &'a str, src: &'a str, params: &'a str, args: &'a [&'a str], frames: u32, cpu: &'a str) -> Case<'a> {
    Case { frames, gop: "1000", cpu, ..case(name, src, params, args) }
}

/// The inter tools libaom can turn off, off: single and plain compound prediction only.
const NO_TOOLS: &str = "enable-cdef=0:enable-restoration=0:enable-obmc=0:enable-warped-motion=0:enable-global-motion=0:enable-masked-comp=0:enable-interintra-comp=0:enable-dist-wtd-comp=0:enable-diff-wtd-comp=0:enable-dual-filter=0:enable-ref-frame-mvs=0";

/// The deblocking filter on, CDEF and loop restoration off.
const DEBLOCK: &str = "enable-cdef=0:enable-restoration=0";

/// Every inter tool libaom picks by itself; intra block copy off (cpu-used 2 and below use it).
const TOOLS: &str = "enable-cdef=0:enable-restoration=0:enable-intrabc=0";

/// Every inter tool forced on, for cpu-used 1.
const ALL_TOOLS: &str = "enable-cdef=0:enable-restoration=0:enable-intrabc=0:enable-interintra-comp=1:enable-smooth-interintra=1:enable-interintra-wedge=1:enable-interinter-wedge=1:enable-dist-wtd-comp=1:enable-dual-filter=1";

const P_ONLY: &[&str] = &["-crf", "30", "-lag-in-frames", "0"];
const ALTREF: &[&str] = &["-crf", "30"];

const TESTSRC: &str = "testsrc2=size=128x72:rate=25";

macro_rules! need_ffmpeg {
    () => {
        if !ffmpeg_available() {
            eprintln!("ffmpeg with libaom not on PATH; skipping");
            return;
        }
    };
}

#[test]
fn key_frames_decode_bit_exactly() {
    need_ffmpeg!();
    assert_eq!(check(&case("small", TESTSRC, NO_FILTERS, &["-crf", "30"])), 2 * 128 * 72 * 3 / 2);
    assert_eq!(check(&case("deblocked", TESTSRC, DEBLOCK, &["-crf", "30"])), 2 * 128 * 72 * 3 / 2);
    assert_eq!(check(&case("odd", "testsrc2=size=130x74:rate=25", DEBLOCK, &["-crf", "30"])), 2 * (130 * 74 + 2 * 65 * 37));
    check(&case("mandelbrot", "mandelbrot=size=640x360:rate=25", DEBLOCK, &["-crf", "20"]));
}

#[test]
fn the_quantiser_range_decodes_bit_exactly() {
    need_ffmpeg!();
    for crf in ["0", "10", "40", "55", "63"] {
        check(&case(&format!("crf{crf}"), TESTSRC, DEBLOCK, &["-crf", crf]));
    }
}

#[test]
fn other_bit_depths_and_samplings_decode_bit_exactly() {
    need_ffmpeg!();
    for (name, pix_fmt) in [("10bit", "yuv420p10le"), ("444", "yuv444p"), ("444-10bit", "yuv444p10le"), ("422", "yuv422p"), ("12bit", "yuv420p12le"), ("gray", "gray")] {
        check(&Case { pix_fmt, ..case(name, TESTSRC, DEBLOCK, &["-crf", "30"]) });
    }
}

/// CDEF on (libaom's default) with deblocking, loop restoration off.
const CDEF: &str = "enable-restoration=0";

#[test]
fn cdef_decodes_bit_exactly() {
    need_ffmpeg!();
    check(&case("cdef", TESTSRC, CDEF, &["-crf", "30"]));
    check(&case("cdef-strong", "mandelbrot=size=320x180:rate=25", CDEF, &["-crf", "50"]));
    check(&case("cdef-odd", "testsrc2=size=130x74:rate=25", CDEF, &["-crf", "45"]));
    for (name, pix_fmt) in [("cdef-10bit", "yuv420p10le"), ("cdef-12bit", "yuv420p12le"), ("cdef-444", "yuv444p"), ("cdef-422", "yuv422p10le"), ("cdef-gray", "gray")] {
        check(&Case { pix_fmt, ..case(name, "mandelbrot=size=320x180:rate=25", CDEF, &["-crf", "40"]) });
    }
}

/// Loop restoration on, with deblocking and CDEF. libaom leaves restoration off at `-cpu-used` 6
/// (the speed of the other tests), so these encode at 4; its choice of Wiener, self-guided and
/// switchable filters per unit depends on the content and the quantiser.
const RESTORATION: &str = "enable-cdef=1:enable-restoration=1";

#[test]
fn loop_restoration_decodes_bit_exactly() {
    need_ffmpeg!();
    let big = "mandelbrot=size=1280x720:rate=25";
    check(&case("lr-wiener", big, RESTORATION, &["-crf", "20", "-cpu-used", "4"]));
    check(&case("lr-switchable", big, RESTORATION, &["-crf", "35", "-cpu-used", "4"]));
    check(&case("lr-sgrproj", big, RESTORATION, &["-crf", "50", "-cpu-used", "4"]));
    check(&case("lr-1080p", "testsrc2=size=1920x1080:rate=25", RESTORATION, &["-crf", "25", "-cpu-used", "4"]));
    check(&case("lr-odd", "testsrc2=size=130x74:rate=25", RESTORATION, &["-crf", "40", "-cpu-used", "4"]));
    let mandel = "mandelbrot=size=640x360:rate=25";
    for (name, pix_fmt) in [("lr-10bit", "yuv420p10le"), ("lr-12bit", "yuv420p12le"), ("lr-444", "yuv444p"), ("lr-422", "yuv422p"), ("lr-gray", "gray"), ("lr-444-10bit", "yuv444p10le")] {
        check(&Case { pix_fmt, ..case(name, mandel, RESTORATION, &["-crf", "30", "-cpu-used", "4"]) });
    }
    check(&Case { pix_fmt: "yuv444p10le", ..case("lr-444-10bit-odd", "testsrc2=size=130x74:rate=25", RESTORATION, &["-crf", "40", "-cpu-used", "4"]) });
}

#[test]
fn quantiser_matrices_decode_bit_exactly() {
    need_ffmpeg!();
    let qm = "enable-qm=1:qm-min=0:qm-max=8";
    check(&case("qm", TESTSRC, &format!("{DEBLOCK}:{qm}"), &["-crf", "30"]));
    check(&case("qm-all", "mandelbrot=size=320x180:rate=25", &format!("{CDEF}:enable-qm=1:qm-min=0:qm-max=14"), &["-crf", "20"]));
    check(&Case { pix_fmt: "yuv420p10le", ..case("qm-10bit", "mandelbrot=size=320x180:rate=25", &format!("{CDEF}:{qm}"), &["-crf", "40"]) });
    check(&Case { pix_fmt: "yuv444p", ..case("qm-444", TESTSRC, &format!("{CDEF}:{qm}"), &["-crf", "25"]) });
}

#[test]
fn film_grain_decodes_bit_exactly() {
    need_ffmpeg!();
    for test in [1, 3, 8, 16] {
        check(&case(&format!("grain{test}"), "mandelbrot=size=320x180:rate=25", &format!("{DEBLOCK}:film-grain-test={test}"), &["-crf", "30"]));
    }
    check(&case("grain-odd", "testsrc2=size=131x75:rate=25", &format!("{DEBLOCK}:film-grain-test=5"), &["-crf", "35"]));
    check(&Case { pix_fmt: "yuv420p10le", ..case("grain-10bit", "mandelbrot=size=320x180:rate=25", &format!("{DEBLOCK}:film-grain-test=2"), &["-crf", "30"]) });
    check(&Case { pix_fmt: "yuv444p", ..case("grain-444", TESTSRC, &format!("{DEBLOCK}:film-grain-test=7"), &["-crf", "25"]) });
    check(&Case { pix_fmt: "gray", ..case("grain-gray", TESTSRC, &format!("{DEBLOCK}:film-grain-test=9"), &["-crf", "25"]) });
}

#[test]
fn tiles_decode_bit_exactly() {
    need_ffmpeg!();
    let src = "testsrc2=size=1280x720:rate=25";
    // 4x2 tiles, whose CDFs the frame keeps from tile 6 (context_update_tile_id)
    check(&case("tiles", src, DEBLOCK, &["-crf", "35", "-tile-columns", "2", "-tile-rows", "1"]));
    check(&Case { pix_fmt: "yuv420p10le", ..case("tiles-10bit", src, DEBLOCK, &["-crf", "35", "-tile-columns", "3"]) });
}

#[test]
fn screen_content_and_lossless_decode_bit_exactly() {
    need_ffmpeg!();
    let screen = format!("{DEBLOCK}:tune-content=screen:enable-palette=1");
    check(&case("palette", "testsrc=size=320x180:rate=25", &screen, &["-crf", "30"]));
    check(&case("palette-bars", "smptehdbars=size=320x180:rate=25", &screen, &["-crf", "20"]));
    check(&case("lossless", TESTSRC, "lossless=1", &[]));
    check(&case("lossless-screen", "testsrc=size=320x180:rate=25", "lossless=1:tune-content=screen", &[]));
}

#[test]
fn other_containers_decode_bit_exactly() {
    need_ffmpeg!();
    for container in ["mkv", "mp4"] {
        check(&Case { container, ..case(container, TESTSRC, DEBLOCK, &["-crf", "30"]) });
    }
}

/// Intra block copy: libaom's screen content tools with intrabc on, at cpu-used 2 (the speed that
/// uses it). Every frame is a key frame in the first test; the second adds inter frames after one.
const INTRABC: &str = "enable-cdef=0:enable-restoration=0:tune-content=screen:enable-intrabc=1";

#[test]
fn intra_block_copy_decodes_bit_exactly() {
    need_ffmpeg!();
    let screen = "testsrc=size=320x180:rate=25";
    check(&Case { cpu: "2", ..case("ibc", screen, INTRABC, &["-crf", "30"]) });
    check(&Case { cpu: "2", pix_fmt: "yuv420p10le", ..case("ibc-10bit", screen, INTRABC, &["-crf", "30"]) });
    check(&Case { cpu: "2", pix_fmt: "yuv444p", ..case("ibc-444", screen, INTRABC, &["-crf", "30"]) });
    check(&Case { cpu: "2", ..case("ibc-odd", "testsrc2=size=130x74:rate=25", INTRABC, &["-crf", "30"]) });
    check(&inter("ibc-inter", screen, INTRABC, P_ONLY, 6, "2"));
    check(&Case { pix_fmt: "yuv444p10le", ..inter("ibc-inter-444-10bit", screen, INTRABC, ALTREF, 6, "2") });
}

#[test]
fn p_frames_decode_bit_exactly() {
    need_ffmpeg!();
    check(&inter("p-plain", TESTSRC, NO_TOOLS, P_ONLY, 8, "6"));
    check(&inter("p-tools", TESTSRC, TOOLS, P_ONLY, 8, "6"));
}

#[test]
fn altref_and_hidden_frames_decode_bit_exactly() {
    need_ffmpeg!();
    // altrefs, overlays, show_existing_frame, compound and skip mode
    check(&inter("altref-plain", TESTSRC, NO_TOOLS, ALTREF, 10, "6"));
    check(&inter("altref", TESTSRC, TOOLS, ALTREF, 10, "6"));
}

#[test]
fn encoder_speeds_decode_bit_exactly() {
    need_ffmpeg!();
    let src = "testsrc2=size=160x90:rate=25";
    for cpu in ["8", "4", "2"] {
        check(&inter(&format!("cpu{cpu}"), src, TOOLS, ALTREF, 8, cpu));
        check(&inter(&format!("cpu{cpu}-p"), src, TOOLS, P_ONLY, 6, cpu));
    }
}

#[test]
fn motion_tools_decode_bit_exactly() {
    need_ffmpeg!();
    // a zoom: global and local warp, OBMC, wedges, interintra, switchable filters
    let zoom = "mandelbrot=size=192x108:rate=25:start_scale=3:end_scale=0.3";
    check(&inter("zoom", zoom, ALL_TOOLS, ALTREF, 10, "1"));
    check(&inter("life", "life=size=160x90:rate=25:mold=10:ratio=0.5", TOOLS, ALTREF, 10, "2"));
}

#[test]
fn inter_formats_decode_bit_exactly() {
    need_ffmpeg!();
    for (name, pix_fmt) in [("inter-10bit", "yuv420p10le"), ("inter-12bit", "yuv420p12le"), ("inter-444", "yuv444p"), ("inter-422", "yuv422p"), ("inter-gray", "gray")] {
        check(&Case { pix_fmt, ..inter(name, TESTSRC, TOOLS, ALTREF, 6, "6") });
    }
    assert_eq!(check(&inter("inter-odd", "testsrc2=size=130x74:rate=25", TOOLS, ALTREF, 6, "4")), 6 * (130 * 74 + 2 * 65 * 37));
    for container in ["mkv", "mp4"] {
        check(&Case { container, ..inter(container, TESTSRC, TOOLS, ALTREF, 6, "6") });
    }
}

#[test]
fn post_filters_on_inter_frames_decode_bit_exactly() {
    need_ffmpeg!();
    let src = "testsrc2=size=160x90:rate=25";
    check(&inter("inter-cdef-lr", src, "enable-cdef=1:enable-restoration=1:enable-intrabc=0", ALTREF, 8, "4"));
    check(&inter("inter-qm", src, "enable-intrabc=0:enable-qm=1:qm-min=4:qm-max=10", ALTREF, 6, "6"));
    // grain on inter, hidden and shown-existing frames (libaom always resends the parameters)
    let zoom = "mandelbrot=size=160x90:rate=25:start_scale=3:end_scale=0.3";
    check(&inter("inter-grain", zoom, &format!("{TOOLS}:film-grain-test=1"), ALTREF, 8, "6"));
    check(&inter("inter-grain-p", zoom, &format!("{TOOLS}:film-grain-test=3"), P_ONLY, 6, "6"));
}

#[test]
fn inter_tiles_and_long_streams_decode_bit_exactly() {
    need_ffmpeg!();
    check(&inter("inter-tiles", "testsrc2=size=1280x720:rate=25", TOOLS, &["-crf", "35", "-tile-columns", "2", "-tile-rows", "1"], 4, "6"));
    assert_eq!(check(&inter("long", TESTSRC, TOOLS, ALTREF, 32, "6")), 32 * 128 * 72 * 3 / 2);
    // segmentation, delta q and error resilience
    check(&inter("aq", TESTSRC, &format!("{TOOLS}:aq-mode=1:deltaq-mode=1"), ALTREF, 8, "6"));
    check(&inter("resilient", TESTSRC, &format!("{TOOLS}:error-resilient=1"), P_ONLY, 6, "6"));
}

/// Tiles decoded in parallel: 2x2, 4x1 and 4x2 tile layouts at 720p and 1080p, intra and inter,
/// with CDEF and loop restoration, at 10 bits, at 4:4:4, with 128x128 superblocks, delta q and
/// delta LF, and with palettes; each must decode alike on one thread and on several.
#[test]
fn tiles_on_threads_decode_bit_exactly() {
    need_ffmpeg!();
    let (hd, fhd) = ("testsrc2=size=1280x720:rate=25", "testsrc2=size=1920x1080:rate=25");
    let filters = "enable-cdef=1:enable-restoration=1:enable-intrabc=0";
    let t2x2: &[&str] = &["-crf", "35", "-tiles", "2x2"];
    let t4x1: &[&str] = &["-crf", "35", "-tiles", "4x1"];
    let c2r1: &[&str] = &["-crf", "35", "-tile-columns", "2", "-tile-rows", "1"];
    let ivf = |c: Case<'static>| Case { container: "ivf", ..c };
    check_threads(&ivf(case("mt-key-2x2", hd, filters, t2x2)));
    check_threads(&ivf(inter("mt-inter-2x2", hd, filters, t2x2, 6, "6")));
    check_threads(&ivf(inter("mt-inter-4x1", hd, filters, t4x1, 6, "6")));
    check_threads(&ivf(case("mt-key-1080-c2r1", fhd, filters, c2r1)));
    check_threads(&ivf(inter("mt-inter-1080-c2r1", fhd, filters, c2r1, 4, "6")));
    check_threads(&Case { pix_fmt: "yuv420p10le", ..ivf(inter("mt-inter-10bit", hd, filters, t2x2, 4, "6")) });
    check_threads(&Case { pix_fmt: "yuv444p", ..ivf(inter("mt-inter-444", hd, filters, t2x2, 4, "6")) });
    let deltas = "enable-cdef=1:enable-restoration=1:enable-intrabc=0:sb-size=128:aq-mode=1:deltaq-mode=1:delta-lf-mode=1";
    check_threads(&ivf(inter("mt-sb128-deltas", hd, deltas, t2x2, 4, "6")));
    let screen = "enable-cdef=1:enable-restoration=1:enable-intrabc=0:tune-content=screen:enable-palette=1";
    check_threads(&ivf(inter("mt-palette", "testsrc=size=640x360:rate=25", screen, &["-crf", "30", "-tiles", "2x2"], 4, "6")));
}

/// What a decoder makes of `units`: each picture it gives by its time, and how many errors. It has a
/// minute; frames on threads wait for each other, and must not for ever.
fn decode_within_a_minute(name: &str, units: &[Vec<u8>], threads: usize) -> (Vec<(i64, Vec<u8>)>, usize) {
    let units = units.to_vec();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut dec = Av1Decoder::with_threads(&[], threads);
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
        for (t, u) in units.iter().enumerate() {
            take(dec.decode(&Packet { stream: 0, pts: t as i64, duration: 1, data: u.clone() }));
        }
        // each error a flush gives is one frame's: the rest are still to come
        for _ in 0..=2 * units.len() {
            if take(dec.flush()) {
                break;
            }
        }
        let _ = tx.send((got, errors));
    });
    rx.recv_timeout(std::time::Duration::from_secs(60)).unwrap_or_else(|e| panic!("{name} on {threads} threads: {e}"))
}

/// A stream whose frames predict their motion from each other's, in IVF units.
fn motion_stream(name: &str, tiles: &str) -> Vec<Vec<u8>> {
    let d = scratch(name);
    let (src, raw) = (d.join("src.ivf"), d.join("ref.raw"));
    let args = ["-crf", "38", "-tiles", tiles];
    let c = Case { container: "ivf", ..inter(name, "testsrc2=size=640x360:rate=25,noise=alls=6:allf=t", "enable-ref-frame-mvs=1:enable-intrabc=0", &args, 40, "6") };
    encode_and_reference(&c, &src, &raw);
    let units = ivf_units(&std::fs::read(&src).unwrap());
    let (got, errors) = decode_within_a_minute(name, &units, 1);
    assert_eq!(errors, 0, "{name}");
    let want = std::fs::read(&raw).unwrap();
    assert!(got.iter().flat_map(|(_, p)| p).eq(want.iter()), "{name}: one thread differs from libaom");
    let _ = std::fs::remove_dir_all(&d);
    units
}

/// Frames start parsing while the frames they take their motion from are still being parsed: the
/// pictures must not depend on how many threads there are or on how they happen to run.
#[test]
fn frames_parsed_while_their_references_are_decode_alike() {
    need_ffmpeg!();
    for tiles in ["1x1", "2x2"] {
        let units = motion_stream(&format!("follow-{tiles}"), tiles);
        let want = decode_within_a_minute(tiles, &units, 1);
        for _ in 0..4 {
            for threads in [2, 3, 5, 8, 24] {
                assert!(decode_within_a_minute(tiles, &units, threads) == want, "{tiles} on {threads} threads");
            }
        }
    }
}

/// Damaged frames: every thread count gives the pictures that one thread does, and none waits for
/// ever for a frame that failed.
#[test]
fn damaged_streams_decode_alike_on_threads() {
    need_ffmpeg!();
    for tiles in ["1x1", "2x2"] {
        let units = motion_stream(&format!("damaged-{tiles}"), tiles);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 16) as usize % n
        };
        let mut failed = 0;
        for trial in 0..24 {
            let mut bad = units.clone();
            for _ in 0..1 + random(3) {
                let u = 1 + random(units.len() - 1);
                let at = random(bad[u].len());
                bad[u][at] ^= 1 << random(8);
                if random(4) == 0 {
                    let keep = 1 + random(bad[u].len());
                    bad[u].truncate(keep);
                }
            }
            let name = format!("damaged-{tiles} trial {trial}");
            let (want, errors) = decode_within_a_minute(&name, &bad, 1);
            failed += usize::from(errors > 0);
            for threads in [2, 5, 24] {
                let (got, _) = decode_within_a_minute(&name, &bad, threads);
                let times = |v: &[(i64, Vec<u8>)]| v.iter().map(|f| f.0).collect::<Vec<_>>();
                assert_eq!(times(&got), times(&want), "{name} on {threads} threads");
                assert!(got == want, "{name} on {threads} threads: the pictures differ");
            }
        }
        assert!(failed > 0, "no trial damaged anything the decoder noticed");
    }
}

/// A test picture: a moving gradient with a diagonal edge and a little noise, so that intra and
/// inter blocks of every kind are coded. Frame `t` is the picture moved by `2t` samples.
fn superres_picture(w: usize, h: usize, t: usize) -> VideoFrame {
    let mut seed = 7u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        ((seed >> 16) % 7) as i32 - 3
    };
    let luma: Vec<u8> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w + 2 * t) % w, (i / w + t) % h);
            let v = if x + y > (w + h) / 2 { 210 } else { (x * 2 + y) as i32 } + noise();
            v.clamp(0, 255) as u8
        })
        .collect();
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let chroma = |k: usize| -> Vec<u8> { (0..cw * ch).map(|i| ((i % cw) * 3 + (i / cw) * k + t) as u8).collect() };
    VideoFrame { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, pts: 0, planes: vec![luma, chroma(1), chroma(2)] }
}

/// An IVF file of temporal units (the IVF header, then each unit with its size and timestamp).
fn ivf(w: usize, h: usize, units: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"DKIF".to_vec();
    out.extend([0u8, 0, 32, 0]);
    out.extend(b"AV01");
    out.extend((w as u16).to_le_bytes());
    out.extend((h as u16).to_le_bytes());
    out.extend(25u32.to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend((units.len() as u32).to_le_bytes());
    out.extend(0u32.to_le_bytes());
    for (t, u) in units.iter().enumerate() {
        out.extend((u.len() as u32).to_le_bytes());
        out.extend((t as u64).to_le_bytes());
        out.extend_from_slice(u);
    }
    out
}

/// Superres from IronAV's encoder: `frames` pictures at `w` x `h`, each coded at 1/`denom` of the
/// width (a key frame every `keyint` frames), with CDEF and, if `restoration`, loop restoration.
/// libaom decodes the IVF stream and IronAV decodes the same units; the pictures must be equal.
/// Returns the number of bytes compared.
fn check_superres(name: &str, w: usize, h: usize, denom: u32, frames: usize, keyint: u64, restoration: bool) -> usize {
    let d = scratch(name);
    let path = d.join("superres.ivf");
    let raw = d.join("ref.raw");
    let mut enc = Av1Encoder::new(&StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational { num: 25, den: 1 } }, Some(24), None)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .with_keyint(keyint);
    if denom != 8 {
        enc = enc.with_superres(denom);
    }
    if restoration {
        enc = enc.with_restoration();
    }
    let units: Vec<Vec<u8>> = (0..frames).map(|t| enc.encode_frame(&superres_picture(w, h, t)).unwrap_or_else(|e| panic!("{name}: {e}"))).collect();
    std::fs::write(&path, ivf(w, h, &units)).unwrap();
    assert!(ffmpeg(&["-c:v", "libaom-av1", "-i", path.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", "yuv420p", raw.to_str().unwrap()]), "{name}: ffmpeg could not decode");
    let want = std::fs::read(&raw).unwrap();
    let mut dec = Av1Decoder::new(&[]);
    let mut pictures = Vec::new();
    for (t, u) in units.into_iter().enumerate() {
        pictures.extend(dec.decode(&Packet { stream: 0, pts: t as i64, duration: 1, data: u }).unwrap_or_else(|e| panic!("{name}: {e}")));
    }
    pictures.extend(dec.flush().unwrap_or_else(|e| panic!("{name}: {e}")));
    let mut got: Vec<u8> = Vec::new();
    for f in pictures {
        let Frame::Video(v) = f else { panic!("{name}: no picture") };
        assert_eq!((v.width as usize, v.height as usize), (w, h), "{name}: the output is the upscaled size");
        got.extend(v.planes.iter().flatten());
    }
    if got != want {
        std::fs::write(d.join("ironav.raw"), &got).unwrap();
        let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
        panic!("{name}: IronAV decodes libaom's superres stream differently ({} bytes, libaom {}; first difference at byte {i}); kept in {}", got.len(), want.len(), d.display());
    }
    let _ = std::fs::remove_dir_all(&d);
    want.len()
}

/// The control for the superres tests: the same streams at full width (denominator 8), so that a
/// mismatch in them is a fault in the frame tools rather than in superres.
#[test]
fn superres_control_without_superres_decodes_bit_exactly() {
    need_ffmpeg!();
    for (w, h) in [(352, 288), (177, 99)] {
        check_superres(&format!("sr-off-key-{w}"), w, h, 8, 3, 1, false);
        check_superres(&format!("sr-off-inter-{w}"), w, h, 8, 4, 1000, false);
    }
}

/// Superres at 1/9, 1/12 and 1/16 of the width, 352x288 and an odd 177x99, with CDEF on: key frames
/// only, then key and inter frames (inter prediction from upscaled references).
#[test]
fn superres_decodes_bit_exactly() {
    need_ffmpeg!();
    for denom in [9, 12, 16] {
        for (w, h) in [(352, 288), (177, 99)] {
            check_superres(&format!("sr-key-{denom}-{w}"), w, h, denom, 3, 1, false);
            check_superres(&format!("sr-inter-{denom}-{w}"), w, h, denom, 4, 1000, false);
        }
    }
}

/// Superres with loop restoration: the Wiener filter runs on the upscaled frame, its units are in
/// upscaled coordinates, and the restoration units of a superblock follow the superres mapping.
#[test]
fn superres_with_loop_restoration_decodes_bit_exactly() {
    need_ffmpeg!();
    for denom in [9, 12, 16] {
        for (w, h) in [(352, 288), (177, 99)] {
            check_superres(&format!("sr-lr-key-{denom}-{w}"), w, h, denom, 3, 1, true);
            check_superres(&format!("sr-lr-inter-{denom}-{w}"), w, h, denom, 4, 1000, true);
        }
    }
}
