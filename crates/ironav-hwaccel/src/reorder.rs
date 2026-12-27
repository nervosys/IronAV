//! What a decoder that gives out pictures in decoding order (Apple's VideoToolbox) leaves to its caller: reading the
//! parameter sets out of H.264 and HEVC packets, and putting the pictures in the order they are shown.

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
    /// No picture from here on is shown before one that came earlier.
    pub restart: bool,
    /// It may need pictures from before the last keyframe, so after a start there it cannot be decoded (HEVC's RASL).
    pub leading: bool,
}

/// The parameter sets of a stream, as its packets give them.
#[derive(Debug)]
pub struct ParameterSets {
    codec: CodecId,
    /// In the order VPS, SPS, PPS; by id within a kind.
    sets: Vec<(u8, u32, Vec<u8>)>,
}

impl ParameterSets {
    /// For `CodecId::H264` or `CodecId::Hevc`.
    pub fn new(codec: CodecId) -> Self {
        Self { codec, sets: Vec::new() }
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
        let mut intra = None;
        for unit in units(data) {
            let kind = if self.codec == CodecId::Hevc {
                match unit[0] >> 1 & 0x3f {
                    32 => 0,
                    33 => 1,
                    34 => 2,
                    // access unit delimiters, and ends of sequence and stream
                    35..=37 => continue,
                    t => {
                        parts.key |= (16..=21).contains(&t);
                        parts.restart |= matches!(t, 19 | 20);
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
                        parts.restart |= t == 5;
                        parts.units.push(unit);
                        continue;
                    }
                }
            };
            let id = self.id(kind, unit);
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
        parts
    }

    fn id(&self, kind: u8, unit: &[u8]) -> u32 {
        let hevc = self.codec == CodecId::Hevc;
        let payload = plain(unit.get(if hevc { 2 } else { 1 }..).unwrap_or(&[]));
        let mut b = Bits::new(&payload);
        let id = match (hevc, kind) {
            (true, 0) => b.u(4),
            (true, 1) => hevc_profile(&mut b).and_then(|_| b.ue()),
            (false, 1) => b.u(24).and_then(|_| b.ue()),
            _ => b.ue(),
        };
        id.unwrap_or(0)
    }

    /// How many pictures may have to be held back until an earlier one comes: the most that any of the stream's
    /// sequence parameter sets asks for.
    pub fn depth(&self) -> usize {
        let of = |sps: &[u8]| if self.codec == CodecId::Hevc { hevc_depth(sps) } else { h264_depth(sps) };
        self.sets.iter().filter(|s| s.0 == 1).map(|s| of(&s.2).unwrap_or(16)).max().unwrap_or(0).min(16)
    }
}

/// Whether an H.264 slice is an I or SI one.
fn intra_slice(unit: &[u8]) -> bool {
    let payload = plain(&unit[1..unit.len().min(16)]);
    let mut b = Bits::new(&payload);
    b.ue().and_then(|_| b.ue()).is_some_and(|t| matches!(t % 5, 2 | 4))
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

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn u(&mut self, n: usize) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            let byte = *self.data.get(self.at / 8)?;
            v = v << 1 | u32::from(byte >> (7 - self.at % 8) & 1);
            self.at += 1;
        }
        Some(v)
    }

    fn flag(&mut self) -> Option<bool> {
        Some(self.u(1)? == 1)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        self.at += n;
        (self.at <= self.data.len() * 8).then_some(())
    }

    /// An Exp-Golomb number; a signed one is read the same way when its value does not matter.
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
        }
        if zeros > 31 {
            return None;
        }
        Some((1 << zeros) - 1 + self.u(zeros)?)
    }
}

/// Reads a sequence parameter set up to its id; returns max_sub_layers_minus1.
fn hevc_profile(b: &mut Bits) -> Option<u32> {
    b.skip(4)?;
    let layers = b.u(3)?;
    b.skip(1 + 96)?;
    let present: Vec<(bool, bool)> = (0..layers).map(|_| Some((b.flag()?, b.flag()?))).collect::<Option<_>>()?;
    if layers > 0 {
        b.skip(2 * (8 - layers as usize))?;
    }
    for (profile, level) in present {
        b.skip(88 * usize::from(profile) + 8 * usize::from(level))?;
    }
    Some(layers)
}

/// sps_max_num_reorder_pics of the highest sub-layer.
fn hevc_depth(sps: &[u8]) -> Option<usize> {
    let payload = plain(sps.get(2..)?);
    let b = &mut Bits::new(&payload);
    let layers = hevc_profile(b)?;
    b.ue()?;
    if b.ue()? == 3 {
        b.skip(1)?;
    }
    b.ue()?;
    b.ue()?;
    if b.flag()? {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    for _ in 0..3 {
        b.ue()?;
    }
    let first = if b.flag()? { 0 } else { layers };
    let mut depth = 0;
    for _ in first..=layers {
        b.ue()?;
        depth = b.ue()?;
        b.ue()?;
    }
    Some(depth as usize)
}

/// max_num_reorder_frames, or the most the level allows if the stream does not say.
fn h264_depth(sps: &[u8]) -> Option<usize> {
    let payload = plain(sps.get(1..)?);
    let b = &mut Bits::new(&payload);
    let (profile, constraints, level) = (b.u(8)?, b.u(8)?, b.u(8)?);
    b.ue()?;
    if matches!(profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        let chroma = b.ue()?;
        if chroma == 3 {
            b.skip(1)?;
        }
        b.ue()?;
        b.ue()?;
        b.skip(1)?;
        if b.flag()? {
            for i in 0..if chroma == 3 { 12 } else { 8 } {
                if b.flag()? {
                    scaling_list(b, if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    b.ue()?;
    let order = b.ue()?;
    match order {
        0 => _ = b.ue()?,
        1 => {
            b.skip(1)?;
            b.ue()?;
            b.ue()?;
            for _ in 0..b.ue()?.min(255) {
                b.ue()?;
            }
        }
        _ => {}
    }
    b.ue()?;
    b.skip(1)?;
    let width = b.ue()? + 1;
    let map_units = b.ue()? + 1;
    let frames_only = b.flag()?;
    if !frames_only {
        b.skip(1)?;
    }
    b.skip(1)?;
    if b.flag()? {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    if order == 2 {
        // the order of decoding is the order of showing
        return Some(0);
    }
    if b.flag()? {
        if let Some(depth) = h264_vui_depth(b)? {
            return Some(depth);
        }
    }
    if constraints & 0x10 != 0 && matches!(profile, 44 | 86 | 100 | 110 | 122 | 244) {
        // only intra pictures
        return Some(0);
    }
    let blocks = match level {
        // level 1b of the older profiles
        11 if constraints & 0x10 != 0 => 396,
        ..=10 => 396,
        11 => 900,
        12..=20 => 2376,
        21 => 4752,
        22..=30 => 8100,
        31 => 18000,
        32 => 20480,
        40 | 41 => 32768,
        42 => 34816,
        50 => 110_400,
        51 | 52 => 184_320,
        _ => 696_320,
    };
    let picture = u64::from(width).saturating_mul(u64::from(map_units)).saturating_mul(if frames_only { 1 } else { 2 });
    Some((blocks / picture.max(1)).min(16) as usize)
}

fn scaling_list(b: &mut Bits, size: usize) -> Option<()> {
    let (mut last, mut next) = (8i32, 8i32);
    for _ in 0..size {
        if next != 0 {
            let v = b.ue()?;
            let delta = if v & 1 == 1 { (v / 2 + 1) as i32 } else { -((v / 2) as i32) };
            next = last.wrapping_add(delta) & 0xff;
        }
        if next != 0 {
            last = next;
        }
    }
    Some(())
}

/// Reads the usability information to its end; the outer `None` is for one cut short.
fn h264_vui_depth(b: &mut Bits) -> Option<Option<usize>> {
    if b.flag()? && b.u(8)? == 255 {
        b.skip(32)?;
    }
    if b.flag()? {
        b.skip(1)?;
    }
    if b.flag()? {
        b.skip(4)?;
        if b.flag()? {
            b.skip(24)?;
        }
    }
    if b.flag()? {
        b.ue()?;
        b.ue()?;
    }
    if b.flag()? {
        b.skip(65)?;
    }
    let mut hrd = false;
    for _ in 0..2 {
        if b.flag()? {
            hrd = true;
            let count = b.ue()?.min(31) + 1;
            b.skip(8)?;
            for _ in 0..count {
                b.ue()?;
                b.ue()?;
                b.skip(1)?;
            }
            b.skip(20)?;
        }
    }
    if hrd {
        b.skip(1)?;
    }
    b.skip(1)?;
    if !b.flag()? {
        return Some(None);
    }
    b.skip(1)?;
    for _ in 0..4 {
        b.ue()?;
    }
    Some(Some(b.ue()? as usize))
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
    pub fn push(&mut self, run: u64, pts: i64, picture: T) {
        self.held.push((run, pts, picture));
    }

    /// The next picture to show, once no earlier one can come any more: `depth` is what
    /// [`ParameterSets::depth`] says, or 0 at the end of the stream. `coming` is the run and time of the earliest
    /// picture still being decoded.
    pub fn pop(&mut self, depth: usize, coming: Option<(u64, i64)>) -> Option<(i64, T)> {
        let newest = self.held.iter().map(|h| h.0).max()?;
        let (at, first) = self.held.iter().enumerate().min_by_key(|(_, h)| (h.0, h.1)).map(|(i, h)| (i, (h.0, h.1)))?;
        let turn = (first.0 < newest || self.held.len() > depth) && coming.is_none_or(|c| first < c);
        turn.then(|| {
            let (_, pts, picture) = self.held.swap_remove(at);
            (pts, picture)
        })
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
        assert!(parts.changed && parts.key && parts.restart && p.complete());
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
            r.push(run, pts, ());
            while let Some((pts, ())) = r.pop(2, None) {
                out.push(pts);
            }
        }
        assert_eq!(out, [0, 1, 2, 3, 4]);
        assert_eq!(std::iter::from_fn(|| r.pop(0, None)).map(|p| p.0).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn a_picture_waits_for_an_earlier_one_still_being_decoded() {
        let mut r = Reorder::default();
        r.push(0, 5, ());
        r.push(0, 6, ());
        assert!(r.pop(0, Some((0, 4))).is_none());
        assert_eq!(r.pop(0, Some((0, 6))), Some((5, ())));
        assert_eq!(r.pop(0, Some((1, 0))), Some((6, ())), "the next run's times start over");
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
        assert!(cra.key && !cra.restart && !cra.leading);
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
