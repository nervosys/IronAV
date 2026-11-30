//! MXF (Material eXchange Format, SMPTE 377M): read only.
//!
//! The file is walked once as KLV packets, from the first partition pack (found within the first
//! 64 KiB, after any run-in) to its end. Partition packs (header, body and footer) are recognised and
//! the packets after them read in file order; the primer pack maps dynamic local tags to their ULs;
//! header metadata sets (the ContentStorage's source packages, their tracks and descriptors) and
//! index table segments are kept; every essence element is recorded with its offset and length.
//! A walk stops at the first packet that runs past the end of the file, so a truncated file yields
//! the complete packets before the cut. Lengths are checked against the file size, sets and element
//! counts are capped, and nothing is allocated for a length that does not fit in the file.
//!
//! Streams come from the file source package's tracks: a track with a track number (the last four
//! bytes of its essence element key) and a descriptor (CDCI, RGBA or MPEG-2 video, or a generic
//! sound, AES3 or Wave descriptor; a multiple descriptor's sub-descriptor linked by track ID). The
//! picture coding UL gives MPEG-2 video (long GOP and D-10 IMX), DNxHD, H.264 (AVC intra and in-band
//! parameter sets) or ProRes; the sound coding UL gives uncompressed PCM of 16 or 24 bits, big or
//! little endian. Other essence is left out and reported as unsupported.
//!
//! Timestamps follow FFmpeg's reading of the index table: an edit unit's TemporalOffset places it
//! for presentation, the DTS is its position in the file plus the largest negative offset, and a
//! frame is a key frame when its flags say it is intra (bits 4 and 5 clear). Without an index, key
//! frames come from the bitstream (the MPEG-2 picture header, the H.264 IDR NAL units), and video
//! frames count from zero. Audio is timed by the samples before it.
//!
//! Seeking uses the byte offsets of the walk, which locate every frame (an index is not needed for
//! that), through the MP4 table reader: it lands on the key frame at or before the time.
//!
//! Not handled: an element of 4 GiB or more (clip-wrapped essence of that size, the stream is left
//! out), AES3 sound outside D-10's frame-wrapped elements, dynamic tags with no static equivalent in the primer, and any codec
//! beyond those above.

use crate::keyframe::is_keyframe;
use crate::mp4demux::{Config, Mp4Demuxer, Sample, TrackInfo, Unwrap};
use ironav_core::{CodecId, Error, ErrorCode, Rational, Result, StreamInfo, StreamParams};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

/// How far into the file the first partition pack is looked for.
const RUN_IN: u64 = 64 << 10;
/// How much of a video element is read to find its key frame, when there is no index.
const PEEK: usize = 4 << 10;
/// The most essence elements walked.
const MAX_ELEMENTS: usize = 1 << 22;
/// The most metadata sets kept, and the most local properties in one set.
const MAX_SETS: usize = 1 << 16;
const MAX_PROPS: usize = 256;
/// The largest metadata set read, and the most metadata bytes kept in all.
const MAX_SET_BYTES: u64 = 4 << 20;
const MAX_META_BYTES: usize = 64 << 20;
/// The most index entries kept.
const MAX_INDEX_ENTRIES: usize = 1 << 22;

/// The first 13 bytes of a partition pack's key; byte 13 is its kind (2 header, 3 body, 4 footer,
/// 5 primer pack, 0x11 random index pack).
const PARTITION: [u8; 13] = [0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01];
/// The first 12 bytes of a generic container essence element's key; the last four are its track number.
const ESSENCE: [u8; 12] = [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01];
/// Bytes 8 to 13 of a header metadata set's key; byte 14 is the set's type.
const SET_TAIL: [u8; 6] = [0x0D, 0x01, 0x01, 0x01, 0x01, 0x01];
/// Bytes 8 to 15 of an index table segment's key.
const INDEX_TAIL: [u8; 8] = [0x0D, 0x01, 0x02, 0x01, 0x01, 0x10, 0x01, 0x00];

/// The set type IronAV gives an index table segment (it has no key type of its own).
const INDEX_SET: u8 = 0x80;
const CONTENT_STORAGE: u8 = 0x18;
const SOURCE_PACKAGE: u8 = 0x37;
const MULTIPLE_DESCRIPTOR: u8 = 0x44;
const TRACK_STATIC: u8 = 0x3A;
const TRACK_GENERIC: u8 = 0x3B;
const CDCI: u8 = 0x28;
const RGBA: u8 = 0x29;
const MPEG2_VIDEO: u8 = 0x51;
const GENERIC_SOUND: u8 = 0x42;
const AES3: u8 = 0x47;
const WAVE: u8 = 0x48;

/// Local tags of the properties read, all static (FFmpeg writes them under their own numbers too).
const INSTANCE_UID: u16 = 0x3C0A;
const CONTENT_PACKAGES: u16 = 0x1901;
const PACKAGE_TRACKS: u16 = 0x4403;
const PACKAGE_DESCRIPTOR: u16 = 0x4701;
const TRACK_ID: u16 = 0x4801;
const TRACK_NUMBER: u16 = 0x4804;
const TRACK_EDIT_RATE: u16 = 0x4B01;
const LINKED_TRACK_ID: u16 = 0x3006;
const SUB_DESCRIPTORS: u16 = 0x3F01;
const PICTURE_CODING: u16 = 0x3201;
const STORED_HEIGHT: u16 = 0x3202;
const STORED_WIDTH: u16 = 0x3203;
const FRAME_LAYOUT: u16 = 0x320C;
const COMPONENT_DEPTH: u16 = 0x3301;
const HORIZONTAL_SUBSAMPLING: u16 = 0x3302;
const VERTICAL_SUBSAMPLING: u16 = 0x3308;
const AUDIO_SAMPLING_RATE: u16 = 0x3D03;
const SOUND_CODING: u16 = 0x3D06;
const CHANNEL_COUNT: u16 = 0x3D07;
const QUANTIZATION_BITS: u16 = 0x3D01;
const INDEX_START: u16 = 0x3F0C;
const INDEX_ENTRIES: u16 = 0x3F0A;
const EDIT_UNIT_BYTES: u16 = 0x3F05;

/// Static local tags and the ULs the primer pack gives them (the version byte is not compared).
/// A dynamic tag (0x8000 and up) that the primer maps to one of these is read as its static tag.
const STATIC_TAGS: &[(u16, [u8; 16])] = &[
    (0x3C0A, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x15, 0x02, 0x00, 0x00, 0x00, 0x00]),
    (0x3B03, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x01, 0x00, 0x00]),
    (0x1901, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x05, 0x01, 0x00, 0x00]),
    (0x4401, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x15, 0x10, 0x00, 0x00, 0x00, 0x00]),
    (0x4403, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x06, 0x05, 0x00, 0x00]),
    (0x4701, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x03, 0x00, 0x00]),
    (0x4801, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x01, 0x07, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00]),
    (0x4804, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x01, 0x04, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00]),
    (0x4B01, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x30, 0x04, 0x05, 0x00, 0x00, 0x00, 0x00]),
    (0x4803, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x04, 0x00, 0x00]),
    (0x0201, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x07, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00]),
    (0x0202, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x02, 0x01, 0x01, 0x03, 0x00, 0x00]),
    (0x1001, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x06, 0x09, 0x00, 0x00]),
    (0x1201, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x03, 0x01, 0x04, 0x00, 0x00]),
    (0x1101, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x03, 0x01, 0x00, 0x00, 0x00]),
    (0x1102, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x03, 0x02, 0x00, 0x00, 0x00]),
    (0x3F01, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x06, 0x01, 0x01, 0x04, 0x06, 0x0B, 0x00, 0x00]),
    (0x3006, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x06, 0x01, 0x01, 0x03, 0x05, 0x00, 0x00, 0x00]),
    (0x3002, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x06, 0x01, 0x02, 0x00, 0x00, 0x00, 0x00]),
    (0x3004, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x01, 0x02, 0x00, 0x00]),
    (0x3201, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x06, 0x01, 0x00, 0x00, 0x00, 0x00]),
    (0x3202, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x02, 0x01, 0x00, 0x00, 0x00]),
    (0x3203, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x02, 0x02, 0x00, 0x00, 0x00]),
    (0x3301, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x05, 0x03, 0x0A, 0x00, 0x00, 0x00]),
    (0x3302, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x05, 0x00, 0x00, 0x00]),
    (0x3308, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x05, 0x01, 0x10, 0x00, 0x00, 0x00]),
    (0x3D01, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x04, 0x02, 0x03, 0x03, 0x04, 0x00, 0x00, 0x00]),
    (0x3D03, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x01, 0x01, 0x01, 0x00, 0x00]),
    (0x3D06, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x02, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00]),
    (0x3D07, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x01, 0x01, 0x04, 0x00, 0x00, 0x00]),
    (0x3F0C, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x07, 0x02, 0x01, 0x03, 0x01, 0x0A, 0x00, 0x00]),
    (0x3F0D, [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x07, 0x02, 0x02, 0x01, 0x01, 0x02, 0x00, 0x00]),
];

/// Whether the first `n` bytes of two ULs agree, the version byte (7) aside, as FFmpeg matches them.
fn same_ul(a: &[u8; 16], b: &[u8; 16], n: usize) -> bool {
    (0..n).all(|i| i == 7 || a[i] == b[i])
}

/// Picture essence coding ULs (matched on the first `len` bytes) and the codec each is.
const PICTURE_CODINGS: &[([u8; 16], usize, CodecId)] = &[
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x01, 0x11, 0x00], 14, CodecId::Mpeg2Video), // MP@ML long GOP
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x01, 0x01], 14, CodecId::Mpeg2Video), // D-10 50 Mbps PAL
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x03, 0x03, 0x00], 14, CodecId::Mpeg2Video), // MP@HL long GOP
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x04, 0x02, 0x00], 14, CodecId::Mpeg2Video), // 422P@HL I-frame
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x71, 0x00, 0x00, 0x00], 13, CodecId::Dnxhd), // SMPTE VC-3
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x03, 0x02, 0x00, 0x00], 14, CodecId::Dnxhd), // SMPTE VC-3
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x02, 0x01, 0x02, 0x04, 0x01, 0x00], 16, CodecId::Dnxhd), // Avid legacy VC-3
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32, 0x00, 0x00], 14, CodecId::H264), // AVC intra
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31, 0x11, 0x01], 14, CodecId::H264), // AVC, in-band parameter sets
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x02, 0x01, 0x02, 0x11, 0x00, 0x00], 14, CodecId::ProRes), // Avid ProRes
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06, 0x00, 0x00], 14, CodecId::ProRes), // Apple ProRes
];

/// Uncompressed sound coding ULs: the codec is PCM of the descriptor's bit depth; `true` is big-endian.
const SOUND_CODINGS: &[([u8; 16], usize, bool)] = &[
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x00, 0x00, 0x00, 0x00], 13, false),
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x7F, 0x00, 0x00, 0x00], 13, false),
    ([0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x07, 0x04, 0x02, 0x02, 0x01, 0x7E, 0x00, 0x00, 0x00], 13, true),
];

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("MXF: {msg}"))
}

/// Whether `magic` starts with an MXF partition pack (a run-in of any length is found by [`probe`]).
fn at_partition(bytes: &[u8]) -> Option<usize> {
    bytes.windows(PARTITION.len()).position(|w| w == PARTITION)
}

/// Whether the file has an MXF partition pack within its first 64 KiB. Leaves the reader at the start.
pub fn probe<R: Read + Seek>(r: &mut R) -> bool {
    let found = find_start(r).ok().flatten().is_some();
    let _ = r.seek(SeekFrom::Start(0));
    found
}

fn find_start<R: Read + Seek>(r: &mut R) -> Result<Option<u64>> {
    r.seek(SeekFrom::Start(0))?;
    let mut head = Vec::new();
    r.by_ref().take(RUN_IN + PARTITION.len() as u64).read_to_end(&mut head)?;
    Ok(at_partition(&head).map(|p| p as u64))
}

fn be32(v: &[u8]) -> Option<u32> {
    v.get(..4).and_then(|b| b.try_into().ok()).map(u32::from_be_bytes)
}

fn at32(v: &[u8], at: usize) -> Option<u32> {
    v.get(at..).and_then(be32)
}

fn be64(v: &[u8]) -> Option<u64> {
    v.get(..8).and_then(|b| b.try_into().ok()).map(u64::from_be_bytes)
}

fn ul16(v: &[u8]) -> Option<[u8; 16]> {
    v.try_into().ok()
}

/// A BER length: its value and the bytes it took, or `None` when it is malformed or cut short.
fn read_ber<R: Read>(r: &mut R) -> Option<(u64, u64)> {
    let mut first = [0u8; 1];
    r.read_exact(&mut first).ok()?;
    if first[0] < 0x80 {
        return Some((first[0] as u64, 1));
    }
    let n = (first[0] & 0x7F) as usize;
    if n == 0 || n > 8 {
        return None;
    }
    let mut v = [0u8; 8];
    r.read_exact(&mut v[8 - n..]).ok()?;
    Some((u64::from_be_bytes(v), 1 + n as u64))
}

/// The local properties of a set: (tag, value) pairs, up to [`MAX_PROPS`].
fn local_props(v: &[u8]) -> Vec<(u16, Vec<u8>)> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 4 <= v.len() && out.len() < MAX_PROPS {
        let tag = u16::from_be_bytes([v[at], v[at + 1]]);
        let len = u16::from_be_bytes([v[at + 2], v[at + 3]]) as usize;
        at += 4;
        let Some(value) = v.get(at..at + len) else { break };
        out.push((tag, value.to_vec()));
        at += len;
    }
    out
}

/// The strong references of a batch (a count, an item size, then the items), each 16 bytes.
fn refs(v: Option<&[u8]>) -> Vec<[u8; 16]> {
    let Some(v) = v else { return Vec::new() };
    if v.len() < 8 {
        return Vec::new();
    }
    let (Some(n), Some(size)) = (be32(v), at32(v, 4)) else { return Vec::new() };
    let size = size as usize;
    if size < 16 {
        return Vec::new();
    }
    let n = (n as usize).min((v.len() - 8) / size);
    (0..n).filter_map(|i| ul16(&v[8 + i * size..8 + i * size + 16])).collect()
}

/// A header metadata set, or an index table segment (`ty` is [`INDEX_SET`]).
#[derive(Default)]
struct Set {
    ty: u8,
    props: Vec<(u16, Vec<u8>)>,
}

impl Set {
    fn get(&self, tag: u16) -> Option<&[u8]> {
        self.props.iter().find(|p| p.0 == tag).map(|p| p.1.as_slice())
    }

    fn u32(&self, tag: u16) -> Option<u32> {
        be32(self.get(tag)?)
    }

    fn uid(&self, tag: u16) -> Option<[u8; 16]> {
        ul16(self.get(tag)?)
    }
}

/// An essence element: where its value is and its track number (the last four bytes of its key).
struct Element {
    track: u32,
    offset: u64,
    len: u64,
}

#[derive(Default)]
struct Walk {
    primer: HashMap<u16, [u8; 16]>,
    sets: Vec<Set>,
    elements: Vec<Element>,
}

/// Moves to `pos` by a relative seek, which a buffered reader serves from its buffer when `pos` is
/// in it: an absolute seek empties the buffer, and the walk would read it again for every packet.
fn goto<R: Seek>(r: &mut R, pos: u64) -> std::io::Result<()> {
    let here = r.stream_position()?;
    if here != pos {
        r.seek_relative(pos as i64 - here as i64)?;
    }
    Ok(())
}

fn read_value<R: Read + Seek>(r: &mut R, at: u64, len: u64) -> Option<Vec<u8>> {
    goto(r, at).ok()?;
    let mut v = vec![0u8; len as usize];
    r.read_exact(&mut v).ok()?;
    Some(v)
}

/// Walks the packets from `start` to the end of the file (or to the first one cut short).
fn walk<R: Read + Seek>(r: &mut R, total: u64, start: u64) -> Walk {
    let mut w = Walk::default();
    let mut meta_bytes = 0usize;
    let mut pos = start;
    while pos.saturating_add(17) <= total {
        if goto(r, pos).is_err() {
            break;
        }
        let mut key = [0u8; 16];
        if r.read_exact(&mut key).is_err() || key[..4] != [0x06, 0x0E, 0x2B, 0x34] {
            break;
        }
        let Some((len, ber)) = read_ber(r) else { break };
        let value = pos + 16 + ber;
        let Some(end) = value.checked_add(len) else { break };
        if end > total {
            break; // cut short: the packets before it are the file
        }
        if key[..13] == PARTITION[..] {
            // a primer pack maps the dynamic tags; the other partition packs need no reading (their
            // metadata and essence follow them in file order)
            if key[13] == 0x05 && len <= MAX_SET_BYTES {
                if let Some(v) = read_value(r, value, len) {
                    read_primer(&mut w.primer, &v);
                }
            }
        } else if key[..12] == ESSENCE {
            if w.elements.len() >= MAX_ELEMENTS {
                break;
            }
            let track = u32::from_be_bytes([key[12], key[13], key[14], key[15]]);
            w.elements.push(Element { track, offset: value, len });
        } else if key[4] == 0x02 && key[5] == 0x53 && (key[8..14] == SET_TAIL || key[8..16] == INDEX_TAIL) {
            let index = key[8..16] == INDEX_TAIL;
            if len <= MAX_SET_BYTES && meta_bytes as u64 + len <= MAX_META_BYTES as u64 && w.sets.len() < MAX_SETS {
                if let Some(v) = read_value(r, value, len) {
                    meta_bytes += v.len();
                    let ty = if index { INDEX_SET } else { key[14] };
                    w.sets.push(Set { ty, props: local_props(&v) });
                }
            }
        }
        pos = end;
    }
    w
}

fn read_primer(primer: &mut HashMap<u16, [u8; 16]>, v: &[u8]) {
    let (Some(n), Some(size)) = (be32(v), at32(v, 4)) else { return };
    if size != 18 {
        return;
    }
    let n = (n as usize).min(v.len().saturating_sub(8) / 18);
    for i in 0..n {
        let at = 8 + i * 18;
        let tag = u16::from_be_bytes([v[at], v[at + 1]]);
        if let Some(ul) = ul16(&v[at + 2..at + 18]) {
            primer.entry(tag).or_insert(ul);
        }
    }
}

/// The static tag whose UL (version byte aside) is `ul`.
fn static_tag(ul: &[u8; 16]) -> Option<u16> {
    STATIC_TAGS.iter().find(|(_, u)| u.iter().zip(ul).enumerate().all(|(i, (a, b))| i == 7 || a == b)).map(|e| e.0)
}

/// The sets by instance UID (the first copy of each: footers repeat the header's metadata).
struct Meta {
    sets: Vec<Set>,
    by_uid: HashMap<[u8; 16], usize>,
}

impl Meta {
    fn new(mut w: Walk) -> (Self, Vec<Element>) {
        let elements = std::mem::take(&mut w.elements);
        for s in &mut w.sets {
            for p in &mut s.props {
                if p.0 >= 0x8000 {
                    if let Some(t) = w.primer.get(&p.0).and_then(static_tag) {
                        p.0 = t;
                    }
                }
            }
        }
        let mut by_uid = HashMap::new();
        for (i, s) in w.sets.iter().enumerate() {
            if let Some(u) = s.uid(INSTANCE_UID) {
                by_uid.entry(u).or_insert(i);
            }
        }
        (Meta { sets: w.sets, by_uid }, elements)
    }

    fn get(&self, uid: &[u8; 16]) -> Option<&Set> {
        self.by_uid.get(uid).map(|&i| &self.sets[i])
    }

    /// The source packages the content storage lists (every source package if none is listed).
    fn source_packages(&self) -> Vec<&Set> {
        let mut out = Vec::new();
        for cs in self.sets.iter().filter(|s| s.ty == CONTENT_STORAGE) {
            for p in refs(cs.get(CONTENT_PACKAGES)).iter().filter_map(|u| self.get(u)) {
                if p.ty == SOURCE_PACKAGE {
                    out.push(p);
                }
            }
        }
        if out.is_empty() {
            out = self.sets.iter().filter(|s| s.ty == SOURCE_PACKAGE).collect();
        }
        out
    }

    /// The descriptors of a source package: its descriptor, or a multiple descriptor's sub-descriptors.
    fn descriptors(&self, pkg: &Set) -> Vec<&Set> {
        let Some(d) = pkg.uid(PACKAGE_DESCRIPTOR).and_then(|u| self.get(&u)) else { return Vec::new() };
        if d.ty == MULTIPLE_DESCRIPTOR {
            refs(d.get(SUB_DESCRIPTORS)).iter().filter_map(|u| self.get(u)).collect()
        } else {
            vec![d]
        }
    }
}

/// What an essence track is decoded as.
enum Kind {
    Video { width: u32, height: u32, config: Config, rate: Rational },
    /// `unit` is the samples in one edit unit (a video frame's worth), which a clip-wrapped sound element is cut into.
    Audio { rate: u32, channels: u16, bits: u8, big: bool, unit: u64 },
}

/// A stream of the file: its track number, codec and parameters.
struct Plan {
    number: u32,
    codec: CodecId,
    kind: Kind,
}

/// The stream a track's descriptor gives, or why the track is left out.
fn plan_track(t: &Set, number: u32, desc: &Set, timeline: Option<(i64, i64)>) -> std::result::Result<Plan, String> {
    let rate = t.get(TRACK_EDIT_RATE).and_then(ratio);
    let Some((num, den)) = rate.filter(|&(n, d)| n > 0 && d > 0) else {
        return Err(format!("track {number} has no edit rate"));
    };
    match desc.ty {
        CDCI | RGBA | MPEG2_VIDEO => {
            let coding = desc.uid(PICTURE_CODING).ok_or_else(|| format!("track {number} has no picture coding"))?;
            let codec = PICTURE_CODINGS
                .iter()
                .find(|(u, n, _)| same_ul(&coding, u, *n))
                .map(|e| e.2)
                .ok_or_else(|| format!("track {number}: picture coding {coding:02x?} is not supported"))?;
            let (Some(width), Some(mut height)) = (desc.u32(STORED_WIDTH), desc.u32(STORED_HEIGHT)) else {
                return Err(format!("track {number} has no picture size"));
            };
            // the stored height is a field's where the fields are stored apart (separate fields, segmented
            // frame): a frame is twice it, as FFmpeg reads it (a single field and mixed fields are left as they are)
            if matches!(desc.get(FRAME_LAYOUT).and_then(|v| v.first()), Some(1 | 4)) {
                height = height.saturating_mul(2);
            }
            let bits = match desc.u32(COMPONENT_DEPTH) {
                Some(10) => 10,
                _ => 8,
            };
            let chroma = match (desc.u32(HORIZONTAL_SUBSAMPLING), desc.u32(VERTICAL_SUBSAMPLING)) {
                (Some(1), Some(1)) => 3,
                (_, Some(1)) => 2,
                _ => 1,
            };
            let config = Config { prefix: Vec::new(), nal_length: if codec == CodecId::H264 { 4 } else { 0 }, bits, chroma };
            Ok(Plan { number, codec, kind: Kind::Video { width, height, config, rate: Rational::new(num, den) } })
        }
        GENERIC_SOUND | AES3 | WAVE => {
            let big = match desc.uid(SOUND_CODING) {
                Some(coding) => SOUND_CODINGS
                    .iter()
                    .find(|(u, n, _)| same_ul(&coding, u, *n))
                    .map(|e| e.2)
                    .ok_or_else(|| format!("track {number}: sound coding {coding:02x?} is not supported"))?,
                // a sound descriptor with no coding is uncompressed little-endian PCM, as FFmpeg writes it
                None => false,
            };
            let bits = desc.u32(QUANTIZATION_BITS).unwrap_or(0);
            let codec = match bits {
                16 => CodecId::PcmS16Le,
                24 => CodecId::PcmS24Le,
                _ => return Err(format!("track {number}: {bits}-bit PCM is not supported")),
            };
            let channels = desc.u32(CHANNEL_COUNT).unwrap_or(0);
            if channels == 0 || channels > 64 {
                return Err(format!("track {number} has no usable channel count"));
            }
            let sr = desc.get(AUDIO_SAMPLING_RATE).and_then(ratio);
            let rate = match sr {
                Some((n, d)) if n > 0 && d > 0 && n % d == 0 => (n / d) as u32,
                _ if den == 1 && num > 0 => num as u32,
                _ => return Err(format!("track {number} has no sample rate")),
            };
            // one edit unit is a timeline frame's worth of samples (the file's own rate is the sample rate, here)
            let (tn, td) = timeline.unwrap_or((num, den));
            let unit = (rate as i64 * td / tn).max(1) as u64;
            Ok(Plan { number, codec, kind: Kind::Audio { rate, channels: channels as u16, bits: bits as u8, big, unit } })
        }
        _ => Err(format!("track {number}: descriptor type {:#04x} is not supported", desc.ty)),
    }
}

/// A rational (numerator, denominator) of two big-endian 32-bit values.
fn ratio(v: &[u8]) -> Option<(i64, i64)> {
    Some((be32(v)? as i64, at32(v, 4)? as i64))
}

/// The plans for the tracks of the file's source packages, one per track number (the first wins).
fn build_plans(meta: &Meta, unsupported: &mut Vec<String>) -> Vec<Plan> {
    // the edit rate of a timeline track (a track with no track number), which sets the sound edit units
    let timeline = meta
        .sets
        .iter()
        .filter(|t| (t.ty == TRACK_GENERIC || t.ty == TRACK_STATIC) && t.get(TRACK_NUMBER).and_then(be32).unwrap_or(0) == 0)
        .find_map(|t| t.get(TRACK_EDIT_RATE).and_then(ratio).filter(|&(n, d)| n > 0 && d > 0));
    let mut out: Vec<Plan> = Vec::new();
    for pkg in meta.source_packages() {
        let descs = meta.descriptors(pkg);
        for t in refs(pkg.get(PACKAGE_TRACKS)).iter().filter_map(|u| meta.get(u)) {
            if t.ty != TRACK_GENERIC && t.ty != TRACK_STATIC {
                continue;
            }
            let Some(number) = t.get(TRACK_NUMBER).and_then(be32).filter(|&n| n != 0) else { continue };
            if out.iter().any(|p| p.number == number) {
                continue;
            }
            let track_id = t.u32(TRACK_ID).unwrap_or(0);
            let desc = descs
                .iter()
                .find(|d| d.u32(LINKED_TRACK_ID) == Some(track_id))
                .copied()
                .or_else(|| (descs.len() == 1).then(|| descs[0]));
            let Some(desc) = desc else {
                unsupported.push(format!("track {number} has no descriptor"));
                continue;
            };
            match plan_track(t, number, desc, timeline) {
                Ok(p) => out.push(p),
                Err(why) => unsupported.push(why),
            }
        }
    }
    out
}

/// The index table: per edit unit, its TemporalOffset and flags, and its byte offset from the start of
/// the essence (or every unit's size, when the table gives a constant edit unit size).
struct Index {
    temporal: Vec<i8>,
    flags: Vec<u8>,
    offsets: Vec<u64>,
    unit: u64,
}

impl Index {
    /// The edit units of a clip-wrapped element of `len` bytes at `base`, as (offset, size) in the file.
    fn cut(&self, base: u64, len: u64) -> Vec<(u64, u64)> {
        (0..self.temporal.len())
            .filter_map(|k| {
                let (off, size) = if self.unit > 0 {
                    (k as u64 * self.unit, self.unit)
                } else {
                    let off = self.offsets[k];
                    let end = self.offsets.get(k + 1).copied().unwrap_or(len);
                    (off, end.saturating_sub(off))
                };
                (off.checked_add(size)? <= len).then_some((base + off, size))
            })
            .collect()
    }
}

/// The index table's entries, in edit-unit order, from the segments in order of their start.
fn index_entries(sets: &[Set]) -> Option<Index> {
    let mut segs: Vec<(u64, &Set)> = sets.iter().filter(|s| s.ty == INDEX_SET).map(|s| (s.get(INDEX_START).and_then(be64).unwrap_or(0), s)).collect();
    segs.sort_by_key(|s| s.0);
    segs.dedup_by_key(|s| s.0);
    let unit = segs.iter().find_map(|(_, s)| s.u32(EDIT_UNIT_BYTES)).unwrap_or(0) as u64;
    let mut ix = Index { temporal: Vec::new(), flags: Vec::new(), offsets: Vec::new(), unit };
    for (_, s) in segs {
        let Some(v) = s.get(INDEX_ENTRIES) else { continue };
        let (Some(n), Some(size)) = (be32(v), at32(v, 4)) else { continue };
        let size = size as usize;
        if size < 11 {
            continue;
        }
        let n = (n as usize).min(v.len().saturating_sub(8) / size);
        for i in 0..n {
            if ix.temporal.len() >= MAX_INDEX_ENTRIES {
                break;
            }
            let at = 8 + i * size;
            ix.temporal.push(v[at] as i8);
            ix.flags.push(v[at + 2]);
            ix.offsets.push(be64(&v[at + 3..at + 11]).unwrap_or(0));
        }
    }
    (!ix.temporal.is_empty()).then_some(ix)
}

/// The DTS and PTS of each edit unit, as FFmpeg derives them from the TemporalOffsets: the DTS of
/// edit unit `k` is `k + first_dts`, and its PTS is `pts[k]`, the edit unit shown at that position.
struct Timing {
    first_dts: i64,
    pts: Vec<Option<usize>>,
    key: Vec<bool>,
}

fn timing(temporal: &[i8], flags: &[u8]) -> Timing {
    let n = temporal.len() as i64;
    let mut max = -128i64;
    for (x, &t) in temporal.iter().enumerate() {
        let disp = x as i64 + t as i64;
        if (0..n).contains(&disp) {
            max = max.max(t as i64);
        }
    }
    let mut pts = vec![None; temporal.len()];
    for (x, &t) in temporal.iter().enumerate() {
        let disp = x as i64 + t as i64;
        if (0..n).contains(&disp) {
            pts[disp as usize] = Some(x);
        }
    }
    Timing { first_dts: -max, pts, key: flags.iter().map(|f| f & 0x30 == 0).collect() }
}

/// Whether an AVC access unit with 4-byte length prefixes holds an IDR slice.
fn avc_has_idr(d: &[u8]) -> bool {
    let mut at = 0usize;
    while at + 5 <= d.len() {
        let n = u32::from_be_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]) as usize;
        at += 4;
        if d[at] & 0x1F == 5 {
            return true;
        }
        at = at.saturating_add(n);
    }
    false
}

/// Whether a frame of `codec` without an index is a key frame, from its first bytes (`annexb`: an H.264
/// frame with start codes, else one with length prefixes).
fn codec_key(codec: CodecId, data: &[u8], annexb: bool) -> bool {
    match codec {
        CodecId::H264 if annexb => is_keyframe(codec, data).unwrap_or(false),
        CodecId::H264 => avc_has_idr(data),
        CodecId::Dnxhd | CodecId::ProRes | CodecId::Mjpeg => true,
        _ => is_keyframe(codec, data).unwrap_or(false),
    }
}

/// Opens an MXF file for reading.
pub fn open<R: Read + Seek + Send>(mut r: R) -> Result<Mp4Demuxer<R>> {
    let total = r.seek(SeekFrom::End(0))?;
    let start = find_start(&mut r)?.ok_or_else(|| bad("no partition pack in the first 64 KiB"))?;
    let walked = walk(&mut r, total, start);
    let (meta, elements) = Meta::new(walked);
    let index = index_entries(&meta.sets);
    let timing = index.as_ref().map(|ix| timing(&ix.temporal, &ix.flags));
    let mut unsupported = Vec::new();
    let plans = build_plans(&meta, &mut unsupported);
    // each plan's elements, in file order
    let mut by_plan: Vec<Vec<&Element>> = plans.iter().map(|_| Vec::new()).collect();
    for e in &elements {
        if let Some(i) = plans.iter().position(|p| p.number == e.track) {
            by_plan[i].push(e);
        }
    }
    let mut tracks = Vec::new();
    let mut samples = Vec::new();
    for (plan, elems) in plans.into_iter().zip(by_plan) {
        // a frame is an element; where one element wraps a whole clip, the index or the edit rate cuts it
        let frames: Vec<(u64, u64)> = match (elems.as_slice(), &plan.kind) {
            ([e], Kind::Video { .. }) => match &index {
                Some(ix) if ix.temporal.len() > 1 => ix.cut(e.offset, e.len),
                _ => vec![(e.offset, e.len)],
            },
            ([e], Kind::Audio { unit, channels, bits, .. }) => {
                let step = (unit * *channels as u64 * (*bits as u64 / 8)).max(1);
                (0..e.len).step_by(step as usize).take(MAX_ELEMENTS + 1).map(|s| (e.offset + s, step.min(e.len - s))).collect()
            }
            _ => elems.iter().map(|e| (e.offset, e.len)).collect(),
        };
        if frames.len() > MAX_ELEMENTS || frames.iter().any(|f| f.1 > u32::MAX as u64) {
            unsupported.push(format!("track {}: a frame is 4 GiB or more, or there are too many", plan.number));
            continue;
        }
        let idx = tracks.len();
        match plan.kind {
            Kind::Video { width, height, config, rate } => {
                let fd = timing.as_ref().map_or(0, |t| t.first_dts);
                // H.264 is length-prefixed in MXF, or Annex B (FFmpeg writes that): the first frame tells
                let annexb = match frames.first() {
                    Some(&(off, _)) if plan.codec == CodecId::H264 => {
                        let mut head = [0u8; 4];
                        goto(&mut r, off)?;
                        let n = r.read(&mut head)?;
                        head[..n].starts_with(&[0, 0, 1]) || head[..n].starts_with(&[0, 0, 0, 1])
                    }
                    _ => false,
                };
                for (k, &(offset, len)) in frames.iter().enumerate() {
                    let dts = k as i64 + fd;
                    let mut cts = 0i64;
                    let mut sync = None;
                    if let Some(t) = timing.as_ref().filter(|t| k < t.key.len()) {
                        cts = t.pts[k].map_or(0, |x| x as i64 - dts);
                        sync = Some(t.key[k]);
                    }
                    let sync = match sync {
                        Some(s) => s,
                        None => {
                            // no index entry for this frame: the bitstream says
                            let mut head = vec![0u8; (len as usize).min(PEEK)];
                            goto(&mut r, offset)?;
                            r.read_exact(&mut head)?;
                            codec_key(plan.codec, &head, annexb)
                        }
                    };
                    samples.push(Sample { stream: idx as u16, sync, offset, size: len as u32, dts, cts_offset: i32::try_from(cts).unwrap_or(0), duration: 1 });
                }
                let stream = StreamInfo {
                    index: idx,
                    codec: plan.codec,
                    time_base: Rational::new(rate.den, rate.num),
                    duration: Some(frames.len() as i64),
                    bits: None,
                    extradata: Vec::new(),
                    lead_in: 0,
                    params: StreamParams::Video { width, height, pix_fmt: config.pix_fmt(), frame_rate: rate },
                };
                let convert = plan.codec == CodecId::H264 && !annexb;
                tracks.push(TrackInfo { stream, config, convert, swap: 0, unwrap: Vec::new(), meta: Default::default() });
            }
            Kind::Audio { rate, channels, bits, big, .. } => {
                // a D-10 AES3 element (item type 0x06, element 0x10) is 8 channels of 32-bit words a sample,
                // after a 4-byte header, whatever the channel count: it is turned into plain PCM as it is read
                let aes3 = plan.number >> 8 == 0x06_01_10;
                if aes3 && channels > 8 {
                    unsupported.push(format!("track {:#010x}: AES3 with {channels} channels (8 at most)", plan.number));
                    continue;
                }
                let block = channels as u64 * (bits as u64 / 8);
                let mut acc = 0i64;
                for &(offset, len) in &frames {
                    let n = if aes3 { len.saturating_sub(4) / 32 } else { len / block };
                    samples.push(Sample { stream: idx as u16, sync: true, offset, size: len as u32, dts: acc, cts_offset: 0, duration: n as u32 });
                    acc += n as i64;
                }
                let stream = StreamInfo {
                    index: idx,
                    codec: plan.codec,
                    time_base: Rational::new(1, rate as i64),
                    duration: Some(acc),
                    bits: Some(bits),
                    extradata: Vec::new(),
                    lead_in: 0,
                    params: StreamParams::Audio { sample_rate: rate, channels },
                };
                let config = Config { prefix: Vec::new(), nal_length: 0, bits: 8, chroma: 1 };
                let swap = if big && !aes3 { bits as usize / 8 } else { 0 };
                let unwrap = if aes3 { vec![Unwrap::Aes3 { channels: channels as usize, bits }] } else { Vec::new() };
                tracks.push(TrackInfo { stream, config, convert: false, swap, unwrap, meta: Default::default() });
            }
        }
    }
    if tracks.is_empty() {
        return Err(Error::new(ErrorCode::UnsupportedCodec, "the MXF holds no essence IronAV decodes").hint("MPEG-2, DNxHD, H.264 and ProRes video and uncompressed 16 and 24-bit PCM are read"));
    }
    Ok(Mp4Demuxer::from_parts(r, "mxf", tracks, samples).with_extras(Vec::new(), Vec::new(), unsupported))
}
