//! Monkey's Audio (`.ape`): the `MAC ` descriptor and header (the layouts of versions 3.80 to 3.97 and
//! of 3.98 on), the seek table, and the frames. A frame is a packet, as in FFmpeg's `ape` demuxer:
//! eight bytes first, the number of blocks in the frame and its bit skip (each a little-endian 32-bit
//! word), then the frame's bytes. Its timestamp is in samples, so a seek lands on the frame that holds
//! the time asked (every frame starts afresh, so it decodes without those before it).
//!
//! Files before 3.81 carry a table of bit skips after the seek table, which is read into the frames
//! as FFmpeg reads it. The last frame runs to the end of the file less any WAV tail, as FFmpeg makes
//! it, so an APEv2 tag at the end is left inside its bytes (the decoder does not read past the frame's
//! data). A frame cut short by the end of the file is a short packet, which the decoder refuses. The
//! tags are not read: they are not audio, and the decoder does not need them.

use ironav_codec::ape::{EXTRADATA_LEN, PACKET_HEADER_LEN};
use ironav_core::{CodecId, Demuxer, Error, ErrorCode, Packet, Rational, Result, StreamInfo, StreamParams};
use std::io::{Read, Seek, SeekFrom};

/// The oldest and newest file versions the reader takes (FFmpeg's `APE_MIN_VERSION` and `APE_MAX_VERSION`).
const MIN_VERSION: u16 = 3800;
const MAX_VERSION: u16 = 3990;
/// Format flags: a WAV header is stored (and so is not skipped); a peak level and seek elements follow the header;
/// the depth is 8 or 24 bits (16 otherwise).
const FLAG_8_BIT: u16 = 1;
const FLAG_HAS_PEAK_LEVEL: u16 = 4;
const FLAG_24_BIT: u16 = 8;
const FLAG_HAS_SEEK_ELEMENTS: u16 = 16;
const FLAG_CREATE_WAV_HEADER: u16 = 32;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::new(ErrorCode::InvalidInput, format!("APE: {msg}"))
}

/// Whether `magic` starts a Monkey's Audio file: the `MAC ` signature and a version the reader takes.
pub fn looks_like_ape(magic: &[u8]) -> bool {
    magic.len() >= 6 && &magic[..4] == b"MAC " && (MIN_VERSION..=MAX_VERSION).contains(&u16::from_le_bytes([magic[4], magic[5]]))
}

fn read_n<R: Read>(r: &mut R, n: usize) -> std::io::Result<Vec<u8>> {
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn le16<R: Read>(r: &mut R) -> std::io::Result<u16> {
    let b = read_n(r, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn le32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let b = read_n(r, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// One frame of the file: where its bytes are, how many there are (signed, as FFmpeg's are, so a
/// frame that runs backwards is an error when it is read), the blocks it holds and its bit skip.
#[derive(Debug, Clone, Copy)]
struct Frame {
    pos: i64,
    size: i64,
    nblocks: u32,
    skip: u32,
    pts: i64,
}

/// A Monkey's Audio file open for reading.
pub struct ApeDemuxer<R> {
    r: R,
    streams: Vec<StreamInfo>,
    frames: Vec<Frame>,
    next: usize,
    file_size: u64,
    /// set once a frame's read reaches the end of the file: FFmpeg's reader stops there (`avio_feof`)
    ended: bool,
}

/// Opens a Monkey's Audio file: its descriptor, header, seek table and frames.
pub fn open<R: Read + Seek + Send>(mut r: R) -> Result<ApeDemuxer<R>> {
    let file_size = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    let magic = read_n(&mut r, 4).map_err(|_| bad("the file is shorter than its header"))?;
    if magic != b"MAC " {
        return Err(bad("the file does not start with MAC"));
    }
    let version = le16(&mut r).map_err(|_| bad("the file is shorter than its header"))?;
    if !(MIN_VERSION..=MAX_VERSION).contains(&version) {
        return Err(Error::new(ErrorCode::UnsupportedFormat, format!("APE: version {}.{:02} is not supported", version / 1000, (version % 1000) / 10)));
    }
    let short = |_| bad("the header is cut short");

    // the fields FFmpeg reads, in the order it reads them
    let (descriptor_len, mut header_len, seek_len, wav_header_len, wav_tail_len, compression, flags, blocks_per_frame, final_blocks, total_frames, bps, channels, rate);
    if version >= 3980 {
        let _padding = le16(&mut r).map_err(short)?;
        descriptor_len = le32(&mut r).map_err(short)?;
        header_len = le32(&mut r).map_err(short)?;
        seek_len = le32(&mut r).map_err(short)?;
        wav_header_len = le32(&mut r).map_err(short)?;
        let _audio_len = le32(&mut r).map_err(short)?;
        let _audio_len_high = le32(&mut r).map_err(short)?;
        wav_tail_len = le32(&mut r).map_err(short)?;
        let _md5 = read_n(&mut r, 16).map_err(short)?;
        // bytes this version does not know, at the end of the descriptor
        if descriptor_len > 52 {
            r.seek(SeekFrom::Current((descriptor_len - 52) as i64))?;
        }
        compression = le16(&mut r).map_err(short)?;
        flags = le16(&mut r).map_err(short)?;
        blocks_per_frame = le32(&mut r).map_err(short)?;
        final_blocks = le32(&mut r).map_err(short)?;
        total_frames = le32(&mut r).map_err(short)?;
        bps = le16(&mut r).map_err(short)?;
        channels = le16(&mut r).map_err(short)?;
        rate = le32(&mut r).map_err(short)?;
    } else {
        descriptor_len = 0;
        header_len = 32;
        compression = le16(&mut r).map_err(short)?;
        flags = le16(&mut r).map_err(short)?;
        channels = le16(&mut r).map_err(short)?;
        rate = le32(&mut r).map_err(short)?;
        wav_header_len = le32(&mut r).map_err(short)?;
        wav_tail_len = le32(&mut r).map_err(short)?;
        total_frames = le32(&mut r).map_err(short)?;
        final_blocks = le32(&mut r).map_err(short)?;
        if flags & FLAG_HAS_PEAK_LEVEL != 0 {
            let _peak = le32(&mut r).map_err(short)?;
            header_len += 4;
        }
        seek_len = if flags & FLAG_HAS_SEEK_ELEMENTS != 0 {
            let n = le32(&mut r).map_err(short)?;
            header_len += 4;
            n.wrapping_mul(4)
        } else {
            total_frames.wrapping_mul(4)
        };
        bps = if flags & FLAG_8_BIT != 0 {
            8
        } else if flags & FLAG_24_BIT != 0 {
            24
        } else {
            16
        };
        blocks_per_frame = if version >= 3950 {
            73728 * 4
        } else if version >= 3900 || (version >= 3800 && compression >= 4000) {
            73728
        } else {
            9216
        };
        if flags & FLAG_CREATE_WAV_HEADER == 0 {
            r.seek(SeekFrom::Current(wav_header_len as i64))?;
        }
    }
    if total_frames == 0 {
        return Err(bad("no frames in the file"));
    }
    if seek_len / 4 < total_frames {
        return Err(bad("fewer seek entries than frames"));
    }
    let table_end = r.stream_position()?.saturating_add(seek_len as u64);
    if table_end > file_size {
        return Err(bad("the seek table runs past the end of the file"));
    }

    // the first frame starts after the descriptor, the header, the seek table and the WAV header
    let mut first = descriptor_len.wrapping_add(header_len).wrapping_add(seek_len).wrapping_add(wav_header_len);
    if version < 3810 {
        first = first.wrapping_add(total_frames);
    }
    let total = total_frames as usize;
    let mut frames: Vec<Frame> = Vec::with_capacity(total);
    frames.push(Frame { pos: first as i64, size: 0, nblocks: blocks_per_frame, skip: 0, pts: 0 });
    let _first_entry = le32(&mut r).map_err(short)?;
    for _ in 1..total {
        let entry = le32(&mut r).map_err(|_| bad("the seek table is cut short"))?;
        let pos = entry as i64;
        let skip = ((pos - frames[0].pos) & 3) as u32;
        let last = frames.len() - 1;
        frames[last].size = pos - frames[last].pos;
        frames.push(Frame { pos, size: 0, nblocks: blocks_per_frame, skip, pts: 0 });
    }
    // the seek table may hold more entries than frames
    let spare = (seek_len / 4) as i64 - total as i64;
    if spare > 0 {
        r.seek(SeekFrom::Current(spare * 4))?;
    }

    let last = total - 1;
    frames[last].nblocks = final_blocks;
    let mut final_size = 0i64;
    if file_size > 0 {
        final_size = file_size as i64 - frames[last].pos - wav_tail_len as i64;
        final_size -= final_size & 3;
    }
    if file_size == 0 || final_size <= 0 {
        final_size = final_blocks as i64 * 8;
    }
    frames[last].size = final_size;
    for fr in frames.iter_mut() {
        if fr.skip != 0 {
            fr.pos -= fr.skip as i64;
            fr.size += fr.skip as i64;
        }
        if fr.size > i32::MAX as i64 - 3 {
            return Err(bad("a frame is larger than the format allows"));
        }
        fr.size = (fr.size + 3) & !3;
    }
    if version < 3810 {
        // a table of bit skips, one byte a frame, after the seek table
        let bits_table = read_n(&mut r, total).map_err(|_| bad("the bit table is cut short"))?;
        for i in 0..total {
            let bits = bits_table[i] as u32;
            if i > 0 && bits != 0 {
                frames[i - 1].size += 4;
            }
            frames[i].skip = (frames[i].skip << 3).wrapping_add(bits);
        }
    }
    for (i, fr) in frames.iter_mut().enumerate() {
        fr.pts = i as i64 * blocks_per_frame as i64;
    }

    let total_blocks = (total as i64 - 1) * blocks_per_frame as i64 + final_blocks as i64;
    let mut extradata = Vec::with_capacity(EXTRADATA_LEN);
    extradata.extend_from_slice(&version.to_le_bytes());
    extradata.extend_from_slice(&compression.to_le_bytes());
    extradata.extend_from_slice(&flags.to_le_bytes());
    let stream = StreamInfo {
        index: 0,
        codec: CodecId::Ape,
        time_base: Rational::new(1, rate as i64),
        duration: Some(total_blocks),
        bits: Some(bps.min(255) as u8),
        extradata,
        lead_in: 0,
        params: StreamParams::Audio { sample_rate: rate, channels },
    };
    Ok(ApeDemuxer { r, streams: vec![stream], frames, next: 0, file_size, ended: false })
}

impl<R: Read + Seek + Send> ApeDemuxer<R> {
    /// The packet of a frame: its block count and bit skip, then its bytes (fewer if the file ends first).
    fn packet(&mut self, index: usize) -> Result<Packet> {
        let fr = self.frames[index];
        if fr.size <= 0 || fr.size > i32::MAX as i64 - 8 || fr.pos < 0 {
            return Err(bad(format!("frame {index} has an invalid size")));
        }
        let start = fr.pos as u64;
        self.r.seek(SeekFrom::Start(start))?;
        let available = self.file_size.saturating_sub(start).min(fr.size as u64) as usize;
        let mut data = vec![0u8; PACKET_HEADER_LEN + available];
        data[..4].copy_from_slice(&fr.nblocks.to_le_bytes());
        data[4..8].copy_from_slice(&fr.skip.to_le_bytes());
        let mut got = 0;
        while got < available {
            let n = self.r.read(&mut data[PACKET_HEADER_LEN + got..])?;
            if n == 0 {
                break;
            }
            got += n;
        }
        data.truncate(PACKET_HEADER_LEN + got);
        Ok(Packet { stream: 0, pts: fr.pts, duration: fr.nblocks as i64, data })
    }
}

impl<R: Read + Seek + Send> Demuxer for ApeDemuxer<R> {
    fn format_name(&self) -> &'static str {
        "ape"
    }

    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }

    fn read_packet(&mut self) -> Result<Option<Packet>> {
        if self.ended || self.next >= self.frames.len() {
            return Ok(None);
        }
        let index = self.next;
        self.next += 1;
        let fr = self.frames[index];
        if fr.pos as u64 >= self.file_size && fr.pos >= 0 {
            self.ended = true;
            return Ok(None);
        }
        let p = self.packet(index)?;
        if (p.data.len() - PACKET_HEADER_LEN) as i64 != fr.size {
            // the file ends inside this frame: it is the last packet, as FFmpeg's reader makes it
            self.ended = true;
        }
        Ok(Some(p))
    }

    fn seek(&mut self, seconds: f64) -> Result<f64> {
        let rate = match self.streams[0].params {
            StreamParams::Audio { sample_rate, .. } => sample_rate as f64,
            _ => 1.0,
        };
        let target = (seconds.max(0.0) * rate).floor();
        // the last frame that starts at or before the time (the first one when none does)
        let index = self.frames.iter().rposition(|fr| fr.pts as f64 <= target).unwrap_or(0);
        self.next = index;
        self.ended = false;
        Ok(self.frames[index].pts as f64 / rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A version 3.99 file: a 52-byte descriptor, a 24-byte header, a seek table, and frames of `sizes` bytes.
    fn file(blocks: u32, final_blocks: u32, sizes: &[u32]) -> Vec<u8> {
        let mut f = b"MAC ".to_vec();
        f.extend(3990u16.to_le_bytes());
        f.extend([0; 2]);
        f.extend(52u32.to_le_bytes());
        f.extend(24u32.to_le_bytes());
        f.extend(((sizes.len() * 4) as u32).to_le_bytes());
        f.extend([0; 4 * 4]); // wav header, audio length, audio length high, wav tail
        f.extend([0; 16]); // md5
        f.extend(2000u16.to_le_bytes()); // compression: normal
        f.extend(0u16.to_le_bytes()); // flags
        f.extend(blocks.to_le_bytes());
        f.extend(final_blocks.to_le_bytes());
        f.extend((sizes.len() as u32).to_le_bytes());
        f.extend(16u16.to_le_bytes());
        f.extend(2u16.to_le_bytes());
        f.extend(44100u32.to_le_bytes());
        let mut at = f.len() as u32 + sizes.len() as u32 * 4;
        for s in sizes {
            f.extend(at.to_le_bytes());
            at += s;
        }
        for (i, s) in sizes.iter().enumerate() {
            f.extend(vec![i as u8; *s as usize]);
        }
        f
    }

    #[test]
    fn frames_are_packets_with_their_blocks_and_positions() {
        let mut d = open(Cursor::new(file(73728, 1000, &[12, 16, 8]))).unwrap();
        let s = d.streams()[0].clone();
        assert_eq!((s.codec, s.duration, s.extradata.len()), (CodecId::Ape, Some(2 * 73728 + 1000), 6));
        let mut got = Vec::new();
        while let Some(p) = d.read_packet().unwrap() {
            got.push((p.pts, p.duration, p.data.len(), u32::from_le_bytes([p.data[0], p.data[1], p.data[2], p.data[3]]), p.data[8]));
        }
        assert_eq!(got.len(), 3);
        assert_eq!(got[0], (0, 73728, 8 + 12, 73728, 0));
        assert_eq!(got[1], (73728, 73728, 8 + 16, 73728, 1));
        assert_eq!(got[2], (2 * 73728, 1000, 8 + 8, 1000, 2));
    }

    #[test]
    fn the_magic_is_probed() {
        assert!(looks_like_ape(&file(9216, 1, &[8])));
        assert!(!looks_like_ape(b"MAC \x00\x00"));
        assert!(!looks_like_ape(b"RIFF...."));
    }

    #[test]
    fn a_seek_lands_on_the_frame() {
        let mut d = open(Cursor::new(file(1000, 1000, &[8, 8, 8, 8]))).unwrap();
        let t = d.seek(2500.0 / 44100.0).unwrap();
        assert_eq!(t, 2000.0 / 44100.0);
        assert_eq!(d.read_packet().unwrap().unwrap().pts, 2000);
    }

    #[test]
    fn damaged_files_are_errors_not_panics() {
        let good = file(73728, 1000, &[12, 16, 8]);
        for n in 0..good.len() {
            if let Ok(mut d) = open(Cursor::new(good[..n].to_vec())) {
                while d.read_packet().ok().flatten().is_some() {}
            }
        }
        let mut huge = good.clone();
        huge[30..34].copy_from_slice(&u32::MAX.to_le_bytes());
        let _ = open(Cursor::new(huge));
    }
}
