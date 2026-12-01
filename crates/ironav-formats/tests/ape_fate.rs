//! Monkey's Audio clips from FFmpeg's FATE suite (`lossless-audio/`, found through the environment
//! variable `IRONAV_FATE_SAMPLES`, the directory that holds it) decode through `open_demuxer` and
//! `new_decoder_for` to what FFmpeg's `ape` decoder makes of them: the CRC of FATE's
//! `monkeysaudio.mak` (the crc muxer's Adler-32 over the first 73728 samples of each channel, as
//! s16le), the MD5s of the partial 3.99 file and of the 24-bit file, and the whole decodes of the
//! local ffmpeg when it is on PATH. Also a seek lands on the frame that holds the time asked, and
//! truncated and damaged files never panic. Each test is skipped, with a message, when the samples
//! or ffmpeg are not there.

use ironav_core::{Frame, StreamInfo};
use std::path::{Path, PathBuf};
use std::process::Command;

/// FATE's CRC for each of `luckynight-mac{version}-c{2000,4000}.ape`, cut to 73728 samples a channel.
const CRC_REF: u32 = 0x5d08_c17e;
/// The file versions FATE decodes this way.
const VERSIONS: [&str; 6] = ["380", "388", "389b1", "391b1", "392b2", "394b1"];
/// The MD5 of the s16le output of the partial 3.99 file, and of the s32le output of the 24-bit file (FATE's references).
const REF_399: &str = include_str!("data/fate/lossless-monkeysaudio-399");
const REF_LEGACY: &str = include_str!("data/fate/lossless-monkeysaudio-legacy");

/// The directory holding `lossless-audio/`, or `None` (with a message) when the variable is unset.
fn samples_dir() -> Option<PathBuf> {
    match std::env::var_os("IRONAV_FATE_SAMPLES") {
        Some(d) => Some(PathBuf::from(d).join("lossless-audio")),
        None => {
            eprintln!("skipped: IRONAV_FATE_SAMPLES is not set");
            None
        }
    }
}

/// The path of a sample, or `None` (with a message) when it is missing.
fn sample(name: &str) -> Option<PathBuf> {
    let p = samples_dir()?.join(name);
    if p.exists() {
        Some(p)
    } else {
        eprintln!("skipped: {} is missing", p.display());
        None
    }
}

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success())
}

/// What a file decodes to: the samples interleaved (as IronAV's f64 in [-1, 1)), the layout, and the
/// damaged packets the decoder refused.
struct Decoded {
    samples: Vec<f64>,
    channels: u16,
    bits: u8,
    refused: usize,
}

fn decode(path: &Path) -> Decoded {
    let mut d = ironav_formats::open_demuxer(path).unwrap();
    let stream: StreamInfo = d.streams()[0].clone();
    let mut dec = ironav_codec::new_decoder_for(&stream).unwrap();
    let mut out = Decoded { samples: Vec::new(), channels: stream.params_channels(), bits: stream.bits.unwrap(), refused: 0 };
    loop {
        match d.read_packet() {
            Ok(Some(p)) => match dec.decode(&p) {
                Ok(frames) => {
                    for f in frames {
                        let Frame::Audio(a) = f else { panic!("audio expected") };
                        out.samples.extend(a.samples);
                    }
                }
                Err(_) => out.refused += 1,
            },
            Ok(None) => break,
            // a packet the reader refuses is skipped, as FFmpeg's reader does
            Err(_) => out.refused += 1,
        }
    }
    out
}

/// The output bytes FFmpeg writes for a decode: s16le for 16-bit files, s32le for 24-bit ones (the
/// samples shifted up by eight), as the FATE references are written.
fn pcm_bytes(d: &Decoded) -> Vec<u8> {
    let mut b = Vec::with_capacity(d.samples.len() * 4);
    for &v in &d.samples {
        if d.bits == 24 {
            b.extend(((v * 2147483648.0).round() as i64 as i32).to_le_bytes());
        } else {
            b.extend(((v * 32768.0).round() as i64 as i16).to_le_bytes());
        }
    }
    b
}

/// The format name of the raw output for a decode's depth.
fn raw_format(bits: u8) -> &'static str {
    if bits == 24 {
        "s32le"
    } else {
        "s16le"
    }
}

/// The output FFmpeg writes for a whole file, decoded by the local ffmpeg.
fn ffmpeg_pcm(path: &Path, bits: u8) -> Vec<u8> {
    let out = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(path).args(["-f", raw_format(bits), "-"]).output().expect("ffmpeg runs");
    assert!(out.status.success(), "ffmpeg failed on {}", path.display());
    out.stdout
}

/// Adler-32 with the seed 1, as the crc muxer updates it.
fn adler32(seed: u32, data: &[u8]) -> u32 {
    let (mut a, mut b) = (seed & 0xFFFF, seed >> 16);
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

/// The MD5 digest of `data` in lower-case hex (RFC 1321).
fn md5_hex(data: &[u8]) -> String {
    let s: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    // K[i] = floor(2^32 * |sin(i + 1)|)
    let k: Vec<u32> = (0..64).map(|i| ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32).collect();
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_le_bytes());
    let mut h = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
    for block in msg.as_chunks::<64>().0 {
        let m: Vec<u32> = block.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let [mut a, mut b, mut c, mut d] = h;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let f = f.wrapping_add(a).wrapping_add(k[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(s[i]));
        }
        h = [h[0].wrapping_add(a), h[1].wrapping_add(b), h[2].wrapping_add(c), h[3].wrapping_add(d)];
    }
    h.iter().flat_map(|w| w.to_le_bytes()).map(|b| format!("{b:02x}")).collect()
}

/// The channel count of a stream (a helper so the decode reads the layout from the stream).
trait Channels {
    fn params_channels(&self) -> u16;
}

impl Channels for StreamInfo {
    fn params_channels(&self) -> u16 {
        match self.params {
            ironav_core::StreamParams::Audio { channels, .. } => channels,
            _ => 0,
        }
    }
}

#[test]
fn fate_crc_of_the_luckynight_clips() {
    if samples_dir().is_none() {
        return;
    }
    let have_ff = have_ffmpeg();
    if !have_ff {
        eprintln!("ffmpeg is not on PATH: the whole-file comparison is skipped");
    }
    for version in VERSIONS {
        for level in ["c2000", "c4000"] {
            let name = format!("luckynight-mac{version}-{level}.ape");
            let Some(path) = sample(&name) else { continue };
            // the sample files are cut short: the last frames are refused, as FFmpeg refuses them
            let d = decode(&path);
            let take = (73728 * d.channels as usize).min(d.samples.len());
            let crc = adler32(1, &pcm_bytes(&Decoded { samples: d.samples[..take].to_vec(), channels: d.channels, bits: d.bits, refused: 0 }));
            assert_eq!(crc, CRC_REF, "{name}: CRC of the first 73728 samples");
            if have_ff {
                let want = ffmpeg_pcm(&path, d.bits);
                let got = pcm_bytes(&d);
                let first = got.iter().zip(&want).position(|(a, b)| a != b);
                assert!(got == want, "{name}: the whole decode differs from ffmpeg's: {} bytes against {}, first difference at byte {first:?}", got.len(), want.len());
            }
            eprintln!("{name}: CRC {crc:#010x}, {} samples a channel", d.samples.len() / d.channels as usize);
        }
    }
}

#[test]
fn fate_md5_of_the_partial_399_file() {
    let Some(path) = sample("luckynight-partial.ape") else { return };
    let d = decode(&path);
    let bytes = pcm_bytes(&d);
    assert_eq!(md5_hex(&bytes), REF_399.trim(), "the partial 3.99 file's s16le MD5");
    if have_ffmpeg() {
        assert!(bytes == ffmpeg_pcm(&path, d.bits), "the partial file differs from ffmpeg's decode");
    }
}

#[test]
fn fate_md5_of_the_24_bit_file() {
    let Some(path) = sample("NoLegacy-cut.ape") else { return };
    let d = decode(&path);
    assert_eq!(d.bits, 24);
    let bytes = pcm_bytes(&d);
    assert_eq!(md5_hex(&bytes), REF_LEGACY.trim(), "the 24-bit file's s32le MD5");
    if have_ffmpeg() {
        assert!(bytes == ffmpeg_pcm(&path, d.bits), "the 24-bit file differs from ffmpeg's decode");
    }
}

#[test]
fn a_seek_lands_on_the_frame_and_decodes_on_as_the_whole_does() {
    let Some(path) = sample("luckynight-mac394b1-c2000.ape") else { return };
    let whole = decode(&path);
    let ch = whole.channels as usize;
    let mut d = ironav_formats::open_demuxer(&path).unwrap();
    let stream = d.streams()[0].clone();
    let rate = match stream.params {
        ironav_core::StreamParams::Audio { sample_rate, .. } => sample_rate as f64,
        _ => unreachable!(),
    };
    let mut dec = ironav_codec::new_decoder_for(&stream).unwrap();
    // the sample clips are about three seconds long
    let length = whole.samples.len() as f64 / ch as f64 / rate;
    for seconds in [0.0, 0.5, length * 0.5, length * 0.9] {
        let landed = d.seek(seconds).unwrap();
        assert!(landed <= seconds + 1e-9, "a seek lands at or before the time asked");
        dec.reset();
        let start = (landed * rate).round() as usize * ch;
        let mut got = Vec::new();
        while let Some(p) = d.read_packet().unwrap() {
            // a frame cut short by the end of the file is refused, here as in the whole decode
            if let Ok(frames) = dec.decode(&p) {
                for f in frames {
                    let Frame::Audio(a) = f else { panic!("audio expected") };
                    got.extend(a.samples);
                }
            }
        }
        assert!(got.len() <= whole.samples.len() - start, "seek to {seconds}: more samples than the file holds");
        assert!(got == whole.samples[start..start + got.len()], "seek to {seconds}: the samples after the seek differ from the whole decode");
        assert_eq!(start + got.len(), whole.samples.len(), "seek to {seconds}: the rest of the file");
    }
}

#[test]
fn truncated_and_damaged_files_never_panic() {
    let Some(path) = sample("luckynight-mac380-c2000.ape") else { return };
    let good = std::fs::read(&path).unwrap();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("ape-damage-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = good.len();
    let mut variants: Vec<Vec<u8>> = Vec::new();
    for cut in [0, 1, 3, 4, 6, 7, 8, 20, 52, 76, 100, 1000, n / 3, n / 2, n - 1000, n - 7, n - 1] {
        variants.push(good[..cut.min(n)].to_vec());
    }
    for at in [4, 6, 8, 12, 20, 40, 60, 80, 200, 4000, n / 4, n / 2, 3 * n / 4, n - 16] {
        let mut v = good.clone();
        v[at] ^= 0xFF;
        variants.push(v);
    }
    // a seek table and a frame count claiming billions of entries
    for at in [16, 64] {
        let mut big = good.clone();
        big[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        variants.push(big);
    }
    for (i, v) in variants.iter().enumerate() {
        let p = dir.join(format!("damaged-{i}.ape"));
        std::fs::write(&p, v).unwrap();
        if let Ok(mut d) = ironav_formats::open_demuxer(&p) {
            let stream = d.streams()[0].clone();
            if let Ok(mut dec) = ironav_codec::new_decoder_for(&stream) {
                let mut packets = 0;
                while let Ok(Some(pkt)) = d.read_packet() {
                    let _ = dec.decode(&pkt);
                    packets += 1;
                    if packets > 100_000 {
                        panic!("variant {i}: the reader does not end");
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
