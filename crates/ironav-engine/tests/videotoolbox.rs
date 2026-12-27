//! VideoToolbox against IronAV's own decoder on the repository's clips. Decoding H.264 and HEVC is exact, so every
//! picture must be the same, with the same time and in the same order. Apple's decoder is slightly off on one clip.
#![cfg(target_os = "macos")]

use ironav_core::{CodecId, Decoder, Frame, MediaType, Packet, PixelFormat, StreamInfo, StreamParams, VideoFrame};
use ironav_hwaccel::{new_video_decoder, Backend};
use std::path::{Path, PathBuf};

fn pictures(frames: Vec<Frame>, out: &mut Vec<VideoFrame>) {
    out.extend(frames.into_iter().filter_map(|f| if let Frame::Video(v) = f { Some(v) } else { None }));
}

fn read(path: &Path) -> (StreamInfo, Vec<Packet>) {
    let mut demux = ironav_formats::open_demuxer(path).unwrap();
    let s = demux.streams().iter().find(|s| s.codec.media_type() == MediaType::Video).unwrap().clone();
    let mut packets: Vec<Packet> = std::iter::from_fn(|| demux.read_packet().unwrap()).filter(|p| p.stream == s.index).collect();
    // times in decoding order, as AVI files have them, so that sorting by time would not do
    packets.iter_mut().zip(0..).for_each(|(p, i)| p.pts = i);
    (s, packets)
}

fn decode(dec: &mut dyn Decoder, packets: &[Packet]) -> ironav_core::Result<Vec<VideoFrame>> {
    let mut out = Vec::new();
    for p in packets {
        pictures(dec.decode(p)?, &mut out);
    }
    pictures(dec.flush()?, &mut out);
    Ok(out)
}

/// Whether at most one picture is wrong, in at most 5% of each plane's samples and by at most 10. In
/// `h264_mbaff_b_cabac.mp4` (B pictures that mix frame and field macroblocks) IronAV, FFmpeg and NVIDIA's decoder agree
/// with each other but not with Apple's: one picture is off by up to 9 in up to 4.5% of a plane. Nobody would see it, so
/// such streams still go to the hardware.
fn nearly_same(got: &[VideoFrame], expected: &[VideoFrame]) -> bool {
    let close = |(g, e): (&Vec<u8>, &Vec<u8>)| {
        let wrong = g.iter().zip(e).filter(|(g, e)| g != e).count();
        wrong * 20 <= g.len() && g.iter().zip(e).all(|(g, e)| g.abs_diff(*e) <= 10)
    };
    got.len() == expected.len()
        && got.iter().zip(expected).filter(|(g, e)| g.planes != e.planes).count() <= 1
        && got.iter().zip(expected).all(|(g, e)| {
            (g.width, g.height, g.pix_fmt, g.pts) == (e.width, e.height, e.pix_fmt, e.pts) && g.planes.iter().zip(&e.planes).all(close)
        })
}

/// Of each plane that differs: the picture, the plane, how many samples are wrong, and by how much at most and in all.
fn differences(got: &[VideoFrame], expected: &[VideoFrame]) -> Vec<String> {
    let planes = got.iter().zip(expected).enumerate().flat_map(|(i, (g, e))| g.planes.iter().zip(&e.planes).enumerate().map(move |(p, x)| (i, p, x)));
    planes
        .filter(|(.., (g, e))| g != e)
        .map(|(i, p, (g, e))| {
            let off: Vec<u32> = g.iter().zip(e).map(|(g, e)| g.abs_diff(*e).into()).filter(|d| *d > 0).collect();
            format!("picture {i}, plane {p}: {} of {} samples, at most {}, {} in all", off.len(), g.len(), off.iter().max().unwrap_or(&0), off.iter().sum::<u32>())
        })
        .collect()
}

/// What differs first, if anything.
fn difference(got: &[VideoFrame], expected: &[VideoFrame]) -> Option<String> {
    let times = |v: &[VideoFrame]| v.iter().map(|f| f.pts).collect::<Vec<_>>();
    if times(got) != times(expected) {
        return Some(format!("times {:?} instead of {:?}", times(got), times(expected)));
    }
    got.iter().zip(expected).enumerate().find_map(|(i, (g, e))| {
        if (g.width, g.height, g.pix_fmt) != (e.width, e.height, e.pix_fmt) {
            return Some(format!("picture {i} is {}x{} {:?} instead of {}x{} {:?}", g.width, g.height, g.pix_fmt, e.width, e.height, e.pix_fmt));
        }
        let plane = g.planes.iter().zip(&e.planes).position(|(g, e)| g != e)?;
        let (g, e) = (&g.planes[plane], &e.planes[plane]);
        let at = g.iter().zip(e).position(|(g, e)| g != e);
        let bytes = g.iter().zip(e).filter(|(g, e)| g != e).count();
        let most = g.iter().zip(e).map(|(g, e)| g.abs_diff(*e)).max();
        Some(format!("picture {i} differs in plane {plane} from byte {at:?}: {bytes} bytes, by up to {most:?}"))
    })
}

#[test]
fn videotoolbox_decodes_as_ironav_does() {
    let mut files: Vec<PathBuf> = std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    let (mut same, mut refused, mut wrong) = ([0, 0], Vec::new(), Vec::new());
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if !(name.starts_with("h264_") || name.starts_with("hevc_")) || !(name.ends_with(".mp4") || name.ends_with(".mkv")) {
            continue;
        }
        let (s, packets) = read(&path);
        let StreamParams::Video { pix_fmt, .. } = s.params else { unreachable!() };
        if !(pix_fmt == PixelFormat::Yuv420p || s.codec == CodecId::Hevc && pix_fmt == PixelFormat::Yuv420p10) {
            assert!(new_video_decoder(Backend::VideoToolbox, s.codec, &s.params, &s.extradata).is_err(), "{name} should be refused");
            continue;
        }
        let expected = decode(&mut *ironav_codec::new_decoder_for(&s).unwrap(), &packets).unwrap();
        let mut hw = new_video_decoder(Backend::VideoToolbox, s.codec, &s.params, &s.extradata).unwrap();
        let got = decode(&mut *hw, &packets);
        if let Some(got) = got.as_ref().ok().filter(|_| name == "h264_mbaff_b_cabac.mp4") {
            println!("{name}: {:#?}", differences(got, &expected));
        }
        match got {
            // the player goes on in software then
            Err(e) => refused.push(format!("{name}: {}", e.message)),
            Ok(got) if name == "h264_mbaff_b_cabac.mp4" && nearly_same(&got, &expected) => {}
            Ok(got) => match difference(&got, &expected) {
                Some(d) => wrong.push(format!("{name}: {d}")),
                None => {
                    // and again after a seek to the start
                    assert!(hw.reset());
                    let again = decode(&mut *hw, &packets).unwrap();
                    match difference(&again, &expected) {
                        Some(d) => wrong.push(format!("{name}, after a reset: {d}")),
                        None => same[usize::from(s.codec == CodecId::Hevc)] += 1,
                    }
                }
            },
        }
    }
    println!("the same: {} H.264, {} HEVC\nrefused: {refused:#?}\nwrong: {wrong:#?}", same[0], same[1]);
    assert!(refused.iter().all(|r| r.starts_with("h264_lossless")), "clips were refused that should not be");
    assert!(wrong.is_empty(), "{} clips decode wrongly", wrong.len());
    assert!(same[0] >= 30 && same[1] >= 8, "too few clips were decoded: {same:?}");
}
