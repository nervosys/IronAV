//! `ironav_hwaccel::reorder`, which hardware decoders that give out pictures in decoding order rely on, against real
//! streams: the order it makes and what it takes packets apart into must suit IronAV's own decoder.

use ironav_core::{CodecId, Frame, MediaType, Packet};
use ironav_hwaccel::reorder::{ParameterSets, Reorder};
use std::path::Path;

fn pictures(frames: Vec<Frame>, out: &mut Vec<(i64, Vec<Vec<u8>>)>) {
    out.extend(frames.into_iter().filter_map(|f| if let Frame::Video(v) = f { Some((v.pts, v.planes)) } else { None }));
}

#[test]
fn packets_taken_apart_decode_the_same_and_come_out_in_order() {
    let mut files: Vec<_> = std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    let (mut checked, mut reordered) = (0, 0);
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if !(name.starts_with("h264_") || name.starts_with("hevc_")) || !(name.ends_with(".mp4") || name.ends_with(".mkv")) {
            continue;
        }
        let mut demux = ironav_formats::open_demuxer(&path).unwrap();
        let s = demux.streams().iter().find(|s| s.codec.media_type() == MediaType::Video).unwrap().clone();
        assert!(matches!(s.codec, CodecId::H264 | CodecId::Hevc), "{name}");
        let (mut whole, mut apart) = (ironav_codec::new_decoder_for(&s).unwrap(), ironav_codec::new_decoder_for(&s).unwrap());
        let (mut expected, mut got) = (Vec::new(), Vec::new());
        let (mut sets, mut order, mut run, mut shown) = (ParameterSets::new(s.codec), Reorder::default(), 0, Vec::new());
        let (mut started, mut skip_leading, mut number) = (false, false, 0);
        while let Some(mut p) = demux.read_packet().unwrap() {
            if p.stream != s.index {
                continue;
            }
            // times in decoding order, as AVI files have them, so that sorting by time would not do
            p.pts = number;
            number += 1;
            let parts = sets.split(&p.data);
            assert!(started || parts.key, "{name} starts with a keyframe");
            if parts.key {
                skip_leading = !started || parts.restart;
                started = true;
            }
            if !(skip_leading && parts.leading) {
                run += u64::from(parts.restart);
                order.push(run, parts.order, p.pts);
                shown.extend(std::iter::from_fn(|| order.pop(sets.depth(), None)));
            }
            let mut data = Vec::new();
            for unit in sets.iter().filter(|_| parts.changed).chain(parts.units.iter().copied()) {
                data.extend_from_slice(&[0, 0, 0, 1]);
                data.extend_from_slice(unit);
            }
            pictures(apart.decode(&Packet { data, ..p.clone() }).unwrap(), &mut got);
            pictures(whole.decode(&p).unwrap(), &mut expected);
        }
        assert!(sets.complete(), "{name}");
        shown.extend(std::iter::from_fn(|| order.pop(0, None)));
        pictures(apart.flush().unwrap(), &mut got);
        pictures(whole.flush().unwrap(), &mut expected);
        assert!(!expected.is_empty() && got == expected, "{name} decodes differently");
        assert_eq!(shown, expected.iter().map(|x| x.0).collect::<Vec<_>>(), "{name}, held back {}", sets.depth());
        checked += 1;
        reordered += usize::from(sets.depth() > 0);
    }
    assert!(checked > 40 && reordered > 10, "{checked} files, {reordered} with reordering");
}
