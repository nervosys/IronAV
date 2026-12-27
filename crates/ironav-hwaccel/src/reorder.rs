//! What a decoder that gives out pictures in decoding order (Apple's VideoToolbox) leaves to its caller: reading the
//! parameter sets out of H.264 and HEVC packets, and putting the pictures in the order they are shown.

use ironav_codec::order::PictureOrder;
use ironav_core::CodecId;

/// The units of an Annex B packet, without their start codes.
pub fn units(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = after_start_code(data).unwrap_or(&[]);
    std::iter::from_fn(move || {
        while !rest.is_empty() {
            let end = rest.windows(3).position(|w| w == [0, 0, 1]).unwrap_or(rest.len());
            // zeros before a start code belong to it; a unit never ends in one
            let unit = &rest[..end];
            let unit = &unit[..unit.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)];
            rest = rest.get(end + 3..).unwrap_or(&[]);
            if !unit.is_empty() {
                return Some(unit);
            }
        }
        None
    })
}

fn after_start_code(data: &[u8]) -> Option<&[u8]> {
    data.windows(3).position(|w| w == [0, 0, 1]).map(|i| &data[i + 3..])
}

/// A packet taken apart.
#[derive(Debug, Default)]
pub struct Parts<'a> {
    /// The units with pictures and messages, without parameter sets.
    pub units: Vec<&'a [u8]>,
    /// The packet changed a parameter set.
    pub changed: bool,
    /// Decoding can start here.
    pub key: bool,
    /// No picture from here on is shown before one that came earlier, and `order` starts again.
    pub restart: bool,
    /// Pictures are shown from the lowest of these to the highest.
    pub order: i64,
    /// It may need pictures from before the last keyframe, so after a start there it cannot be decoded (HEVC's RASL).
    pub leading: bool,
}

/// The parameter sets of a stream, as its packets give them.
pub struct ParameterSets {
    codec: CodecId,
    /// In the order VPS, SPS, PPS; by id within a kind.
    sets: Vec<(u8, u32, Vec<u8>)>,
    order: PictureOrder,
    /// The order of the last picture could not be read.
    lost: bool,
}

impl ParameterSets {
    /// For `CodecId::H264` or `CodecId::Hevc`.
    pub fn new(codec: CodecId) -> Self {
        Self { codec, sets: Vec::new(), order: PictureOrder::new(codec).expect("H.264 or HEVC"), lost: false }
    }

    pub fn iter(&self) -> impl Iterator<Item = &[u8]> {
        self.sets.iter().map(|s| s.2.as_slice())
    }

    /// Whether there is one of each kind.
    pub fn complete(&self) -> bool {
        let kinds: &[u8] = if self.codec == CodecId::Hevc { &[0, 1, 2] } else { &[1, 2] };
        kinds.iter().all(|k| self.sets.iter().any(|s| s.0 == *k))
    }

    /// Takes `data` apart, keeping its parameter sets.
    pub fn split<'a>(&mut self, data: &'a [u8]) -> Parts<'a> {
        let mut parts = Parts::default();
        // Files may be entered at pictures that are only intra coded.
        let (mut intra, mut first) = (None, None);
        for unit in units(data) {
            let kind = if self.codec == CodecId::Hevc {
                match unit[0] >> 1 & 0x3f {
                    32 => 0,
                    33 => 1,
                    34 => 2,
                    // an access unit delimiter
                    35 => continue,
                    // the end of a sequence or the stream
                    36 | 37 => {
                        self.order.end_of_sequence();
                        continue;
                    }
                    t => {
                        parts.key |= (16..=21).contains(&t);
                        if t < 32 {
                            first = first.or(Some(unit));
                        }
                        parts.leading |= matches!(t, 8 | 9);
                        parts.units.push(unit);
                        continue;
                    }
                }
            } else {
                match unit[0] & 0x1f {
                    7 => 1,
                    8 => 2,
                    9..=11 => continue,
                    t => {
                        if matches!(t, 1 | 2) {
                            intra = Some(intra.unwrap_or(true) && intra_slice(unit));
                        }
                        parts.key |= t == 5;
                        if matches!(t, 1 | 2 | 5) {
                            first = first.or(Some(unit));
                        }
                        parts.units.push(unit);
                        continue;
                    }
                }
            };
            self.order.parameter_set(unit);
            let id = set_id(self.codec, kind, unit);
            let at = self.sets.partition_point(|s| (s.0, s.1) < (kind, id));
            match self.sets.get_mut(at) {
                Some(s) if (s.0, s.1) == (kind, id) => {
                    if s.2 != unit {
                        s.2 = unit.to_vec();
                        parts.changed = true;
                    }
                }
                _ => {
                    self.sets.insert(at, (kind, id, unit.to_vec()));
                    parts.changed = true;
                }
            }
        }
        parts.key |= intra == Some(true);
        if let Some(unit) = first {
            let order = self.order.picture(unit);
            // one of unknown order stays between those before it and those after it
            parts.restart = std::mem::replace(&mut self.lost, order.is_none()) || order.is_none_or(|o| o.1);
            parts.order = order.map_or(0, |o| o.0);
        }
        parts
    }

    /// How many pictures may have to be held back until an earlier one comes.
    pub fn depth(&self) -> usize {
        self.order.depth().min(16)
    }

    /// Forgets the pictures so far, as before a seek, but not the parameter sets.
    pub fn restart(&mut self) {
        self.order.end_of_sequence();
    }
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn u(&mut self, n: usize) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            let byte = *self.data.get(self.at / 8)?;
            v = v << 1 | u32::from(byte >> (7 - self.at % 8) & 1);
            self.at += 1;
        }
        Some(v)
    }

    /// An Exp-Golomb number.
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.u(1)? == 0 {
            zeros += 1;
        }
        (zeros < 32).then_some(())?;
        Some(((1u64 << zeros) - 1) as u32 + self.u(zeros)?)
    }
}

/// Whether an H.264 slice is an I or SI one.
fn intra_slice(unit: &[u8]) -> bool {
    let payload = plain(&unit[1..unit.len().min(16)]);
    let mut b = Bits { data: &payload, at: 0 };
    b.ue().and_then(|_| b.ue()).is_some_and(|t| matches!(t % 5, 2 | 4))
}

/// The id of a VPS (kind 0), SPS (1) or PPS (2).
fn set_id(codec: CodecId, kind: u8, unit: &[u8]) -> u32 {
    let hevc = codec == CodecId::Hevc;
    let payload = plain(unit.get(if hevc { 2 } else { 1 }..).unwrap_or(&[]));
    let mut b = Bits { data: &payload, at: 0 };
    let id = match (hevc, kind) {
        (true, 0) => b.u(4),
        (true, 1) => hevc_sps_id(&mut b),
        // after the profile, the constraints and the level
        (false, 1) => b.u(24).and_then(|_| b.ue()),
        _ => b.ue(),
    };
    id.unwrap_or(0)
}

/// An HEVC SPS has its id after the profiles and levels of its sub-layers.
fn hevc_sps_id(b: &mut Bits) -> Option<u32> {
    b.u(4)?;
    let layers = b.u(3)? as usize;
    b.at += 1 + 96;
    let present: Vec<(u32, u32)> = (0..layers).map(|_| Some((b.u(1)?, b.u(1)?))).collect::<Option<_>>()?;
    if layers > 0 {
        b.at += 2 * (8 - layers);
    }
    b.at += present.iter().map(|(profile, level)| (88 * profile + 8 * level) as usize).sum::<usize>();
    b.ue()
}

/// `unit` without the bytes that keep start codes from appearing in it.
fn plain(unit: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(unit.len());
    let mut zeros = 0;
    for &b in unit {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// Pictures on their way from decoding order to the order they are shown.
#[derive(Debug)]
pub struct Reorder<T> {
    held: Vec<(u64, i64, T)>,
}

impl<T> Default for Reorder<T> {
    fn default() -> Self {
        Self { held: Vec::new() }
    }
}

impl<T> Reorder<T> {
    /// `run` counts the [restarts](Parts::restart) before the picture.
    pub fn push(&mut self, run: u64, order: i64, picture: T) {
        self.held.push((run, order, picture));
    }

    /// The next picture to show, once no earlier one can come any more: `depth` is what
    /// [`ParameterSets::depth`] says, or 0 at the end of the stream. `coming` is the run and order of the earliest
    /// picture still being decoded.
    pub fn pop(&mut self, depth: usize, coming: Option<(u64, i64)>) -> Option<T> {
        let newest = self.held.iter().map(|h| h.0).max()?;
        let (at, first) = self.held.iter().enumerate().min_by_key(|(_, h)| (h.0, h.1)).map(|(i, h)| (i, (h.0, h.1)))?;
        let turn = (first.0 < newest || self.held.len() > depth) && coming.is_none_or(|c| first < c);
        turn.then(|| self.held.swap_remove(at).2)
    }

    pub fn clear(&mut self) {
        self.held.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_come_apart_at_start_codes_of_both_lengths() {
        let data = [0, 0, 0, 1, 0x67, 1, 0, 0, 1, 0x68, 2, 0, 0, 0, 0, 1, 0x65, 9, 0, 0, 3];
        assert_eq!(units(&data).collect::<Vec<_>>(), [&[0x67, 1][..], &[0x68, 2], &[0x65, 9, 0, 0, 3]]);
        assert_eq!(units(&[]).count() + units(&[1, 2, 3]).count() + units(&[0, 0, 1]).count(), 0);
    }

    #[test]
    fn parameter_sets_are_kept_and_changes_are_noticed() {
        let mut p = ParameterSets::new(CodecId::H264);
        // a PPS has its id first: 1 is id 0, 010 is id 1
        let first = [0, 0, 1, 0x67, 66, 0, 30, 0x80, 0, 0, 1, 0x68, 0x80, 0, 0, 1, 0x65, 1];
        let parts = p.split(&first);
        assert!(parts.changed && parts.key && p.complete());
        assert_eq!(parts.units, [&[0x65, 1][..]]);
        assert!(!p.split(&first).changed);
        assert!(p.split(&[0, 0, 1, 0x68, 0x40]).changed);
        assert_eq!(p.iter().count(), 3, "one more PPS");
        let parts = p.split(&[0, 0, 1, 0x68, 0x41]);
        assert!(parts.changed && !parts.key);
        assert_eq!(p.iter().count(), 3, "that PPS replaced");
    }

    #[test]
    fn pictures_leave_in_order_and_a_restart_lets_all_before_it_go() {
        let mut r = Reorder::default();
        let mut out = Vec::new();
        for (run, pts) in [(0, 0), (0, 4), (0, 2), (0, 1), (0, 3), (1, 0), (1, 1)] {
            r.push(run, pts, pts);
            while let Some(pts) = r.pop(2, None) {
                out.push(pts);
            }
        }
        assert_eq!(out, [0, 1, 2, 3, 4]);
        assert_eq!(std::iter::from_fn(|| r.pop(0, None)).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn a_picture_waits_for_an_earlier_one_still_being_decoded() {
        let mut r = Reorder::default();
        r.push(0, 5, 'a');
        r.push(0, 6, 'b');
        assert!(r.pop(0, Some((0, 4))).is_none());
        assert_eq!(r.pop(0, Some((0, 6))), Some('a'));
        assert_eq!(r.pop(0, Some((1, 0))), Some('b'), "the next run's order starts over");
    }

    #[test]
    fn decoding_starts_at_intra_pictures_too() {
        let mut p = ParameterSets::new(CodecId::H264);
        // first_mb 0, then slice_type 7 (I) or 5 (P)
        assert!(p.split(&[0, 0, 1, 0x41, 0x88, 0x80]).key);
        assert!(!p.split(&[0, 0, 1, 0x41, 0x98, 0x80]).key);
        assert!(!p.split(&[0, 0, 1, 0x41, 0x88, 0x80, 0, 0, 1, 0x41, 0x98, 0x80]).key);
        let mut p = ParameterSets::new(CodecId::Hevc);
        let cra = p.split(&[0, 0, 1, 21 << 1, 1, 1]);
        assert!(cra.key && !cra.leading);
        assert!(p.split(&[0, 0, 1, 8 << 1, 1, 1]).leading);
    }

    #[test]
    fn damaged_sets_are_read_without_trouble() {
        let mut seed = 1u32;
        for codec in [CodecId::H264, CodecId::Hevc] {
            for len in 0..200 {
                let mut data = vec![0, 0, 1, if codec == CodecId::Hevc { 33 << 1 } else { 0x67 }];
                data.extend((0..len).map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                }));
                let mut p = ParameterSets::new(codec);
                p.split(&data);
                assert!(p.depth() <= 16);
            }
        }
    }
}
