//! TTA (`.tta`, The True Audio): an optional ID3v2 tag, the 22-byte header (`TTA1`, the format, the
//! channels, the bits a sample, the rate, the sample count and a CRC), a seek table (the size of each
//! frame, then a CRC) and the frames. A frame is a second of samples (`256 * rate / 245`, the last
//! holds what is left of the count) and ends in its own CRC; it is a packet, as in FFmpeg's `tta`
//! demuxer, and decodes without the frames before it, so a seek lands on the frame that holds the time
//! asked.
//!
//! The header is the stream's extradata (the decoder reads its fields). The tags after the last frame
//! (APEv2, ID3v1) are not read, and the CRCs are not checked (as FFmpeg does not unless asked).
//! Password-protected streams (format 2) are refused, as are 32-bit samples. A frame cut short by the
//! end of the file is left out.

use crate::mp4demux::{Config, Mp4Demuxer, Sample, TrackInfo};
use ironav_codec::tta::{Header, HEADER_LEN};
use ironav_core::{CodecId, Error, ErrorCode, Rational, Result, StreamInfo, StreamParams};
use std::io::{Read, Seek, SeekFrom};

/// Whether `magic` starts a TTA file: the signature, a format of 1 or 2, and a channel count, bit depth
/// and sample rate that are not zero.
pub fn looks_like_tta(magic: &[u8]) -> bool {
    let u16_at = |at: usize| u16::from_le_bytes([magic[at], magic[at + 1]]);
    magic.len() >= 14 && &magic[..4] == b"TTA1" && matches!(u16_at(4), 1 | 2) && u16_at(6) > 0 && u16_at(8) > 0 && u32::from_le_bytes([magic[10], magic[11], magic[12], magic[13]]) > 0
}

fn bad(msg: &str) -> Error {
    Error::invalid_input(format!("TTA: {msg}"))
}

/// The length of an ID3v2 tag at the start of `head` (its header and footer included), 0 if there is none.
pub fn id3v2_len(head: &[u8]) -> u64 {
    if head.len() >= 10 && &head[..3] == b"ID3" && head[3] != 0xFF && head[6..10].iter().all(|&b| b & 0x80 == 0) {
        let size = head[6..10].iter().fold(0u64, |a, &b| (a << 7) | (b & 0x7F) as u64);
        10 + size + if head[5] & 0x10 != 0 { 10 } else { 0 }
    } else {
        0
    }
}

/// Opens a TTA file for reading.
pub fn open<R: Read + Seek + Send>(mut r: R) -> Result<Mp4Demuxer<R>> {
    let total = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    let mut head = [0u8; 10];
    let got = r.read(&mut head)?;
    let skip = id3v2_len(&head[..got]);
    r.seek(SeekFrom::Start(skip))?;
    let mut hdr = [0u8; HEADER_LEN];
    r.read_exact(&mut hdr).map_err(|_| bad("the file is shorter than its header"))?;
    let h = Header::parse(&hdr)?;
    if h.samples == 0 {
        return Err(bad("the header gives no samples"));
    }
    let frame_len = h.frame_len() as u64;
    let frames = (h.samples as u64).div_ceil(frame_len);
    // the seek table: a size a frame, then a CRC
    let table_end = skip + HEADER_LEN as u64 + 4 * frames + 4;
    if table_end > total {
        return Err(bad("the seek table runs past the end of the file"));
    }
    let mut table = vec![0u8; (4 * frames) as usize];
    r.read_exact(&mut table).map_err(|_| bad("the seek table is cut short"))?;
    let last_len = h.samples as u64 - (frames - 1) * frame_len;
    let mut samples = Vec::with_capacity(frames as usize);
    let mut at = table_end;
    for (i, c) in table.as_chunks::<4>().0.iter().enumerate() {
        let size = u32::from_le_bytes(*c);
        // a frame holds at least its CRC; one that runs past the file is the end of what there is
        if size < 4 || at + size as u64 > total {
            break;
        }
        let duration = if i as u64 + 1 == frames { last_len } else { frame_len };
        samples.push(Sample { stream: 0, sync: true, offset: at, size, dts: i as i64 * frame_len as i64, cts_offset: 0, duration: duration as u32 });
        at += size as u64;
    }
    if samples.is_empty() {
        return Err(Error::new(ErrorCode::InvalidInput, "TTA: the file holds no complete frame"));
    }
    let duration = samples.last().map_or(0, |s| s.dts + s.duration as i64);
    let stream = StreamInfo {
        index: 0,
        codec: CodecId::Tta,
        time_base: Rational::new(1, h.sample_rate as i64),
        duration: Some(duration),
        bits: Some(h.bits.min(255) as u8),
        extradata: hdr.to_vec(),
        lead_in: 0,
        params: StreamParams::Audio { sample_rate: h.sample_rate, channels: h.channels },
    };
    let track = TrackInfo { stream, config: Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 }, convert: false, swap: 0, unwrap: Vec::new(), meta: Default::default() };
    Ok(Mp4Demuxer::from_parts(r, "tta", vec![track], samples))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironav_core::Demuxer;
    use std::io::Cursor;

    fn header(format: u16, channels: u16, bits: u16, rate: u32, samples: u32) -> Vec<u8> {
        let mut h = b"TTA1".to_vec();
        for v in [format, channels, bits] {
            h.extend(v.to_le_bytes());
        }
        h.extend(rate.to_le_bytes());
        h.extend(samples.to_le_bytes());
        h.extend([0; 4]);
        h
    }

    /// A file of 245 Hz mono 16-bit (frames of 256 samples) whose frames are `sizes` bytes each.
    fn file(format: u16, samples: u32, sizes: &[u32], id3: bool) -> Vec<u8> {
        let mut f = Vec::new();
        if id3 {
            f.extend(b"ID3\x04\0\0\0\0\0\x05hello");
        }
        f.extend(header(format, 1, 16, 245, samples));
        for s in sizes {
            f.extend(s.to_le_bytes());
        }
        f.extend([0; 4]);
        for (i, s) in sizes.iter().enumerate() {
            f.extend(vec![i as u8; *s as usize]);
        }
        f
    }

    #[test]
    fn frames_are_packets_with_their_sample_positions() {
        let mut d = open(Cursor::new(file(1, 600, &[10, 20, 30], false))).unwrap();
        let s = d.streams()[0].clone();
        assert_eq!((s.codec, s.duration, s.extradata.len()), (CodecId::Tta, Some(600), 22));
        let mut got = Vec::new();
        while let Some(p) = d.read_packet().unwrap() {
            got.push((p.pts, p.duration, p.data.len(), p.data[0]));
        }
        assert_eq!(got, [(0, 256, 10, 0), (256, 256, 20, 1), (512, 88, 30, 2)]);
    }

    #[test]
    fn an_id3v2_tag_in_front_is_skipped() {
        let mut d = open(Cursor::new(file(1, 300, &[8, 9], true))).unwrap();
        assert_eq!(d.read_packet().unwrap().unwrap().data.len(), 8);
        assert!(looks_like_tta(&file(1, 300, &[8, 9], false)));
        assert!(!looks_like_tta(&file(1, 300, &[8, 9], true)));
    }

    #[test]
    fn seek_lands_on_the_frame() {
        let mut d = open(Cursor::new(file(1, 600, &[10, 20, 30], false))).unwrap();
        let t = d.seek(300.0 / 245.0).unwrap();
        assert_eq!(t, 256.0 / 245.0);
        assert_eq!(d.read_packet().unwrap().unwrap().pts, 256);
    }

    #[test]
    fn an_encrypted_file_is_refused() {
        let e = open(Cursor::new(file(2, 300, &[8, 9], false))).err().unwrap();
        assert_eq!(e.code, ErrorCode::UnsupportedFormat);
    }

    #[test]
    fn a_frame_cut_by_the_end_of_the_file_is_left_out() {
        let mut f = file(1, 600, &[10, 20, 30], false);
        f.truncate(f.len() - 5);
        let d = open(Cursor::new(f)).unwrap();
        assert_eq!(d.streams()[0].duration, Some(512));
    }

    #[test]
    fn damaged_files_are_errors_not_panics() {
        let good = file(1, 600, &[10, 20, 30], true);
        for n in 0..good.len() {
            if let Ok(mut d) = open(Cursor::new(good[..n].to_vec())) {
                while d.read_packet().ok().flatten().is_some() {}
            }
        }
        // a seek table claiming billions of frames
        let mut huge = file(1, 600, &[10], false);
        huge[14..18].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(open(Cursor::new(huge)).is_err());
    }
}
