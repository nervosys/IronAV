use super::*;

/// A range encoder: FFmpeg's `put_rac` and `ff_rac_terminate`, to make streams to decode.
struct Enc {
    low: i32,
    range: i32,
    out: Vec<u8>,
    outstanding_count: i32,
    outstanding_byte: i32,
    t: Tables,
}

impl Enc {
    fn new() -> Enc {
        Enc { low: 0, range: 0xFF00, out: Vec::new(), outstanding_count: 0, outstanding_byte: -1, t: Tables::standard() }
    }
    fn renorm(&mut self) {
        if (self.low - 0xFF01) as u32 >= (0x10000 - 0xFF01) as u32 {
            let mask = (self.low - 0xFF01) >> 31;
            if self.outstanding_byte >= 0 {
                self.out.push((self.outstanding_byte + 1 + mask) as u8);
            }
            for _ in 0..self.outstanding_count {
                self.out.push(mask as u8);
            }
            self.outstanding_count = 0;
            self.outstanding_byte = self.low >> 8;
        } else {
            self.outstanding_count += 1;
        }
        self.low = (self.low & 0xFF) << 8;
        self.range <<= 8;
    }
    fn put(&mut self, state: &mut u8, bit: bool) {
        let range1 = (self.range * *state as i32) >> 8;
        if !bit {
            self.range -= range1;
            *state = self.t.zero[*state as usize];
        } else {
            self.low += self.range - range1;
            self.range = range1;
            *state = self.t.one[*state as usize];
        }
        if self.range < 0x100 {
            self.renorm();
        }
    }
    fn symbol(&mut self, st: &mut [u8; 32], v: i32, signed: bool) {
        if v == 0 {
            self.put(&mut st[0], true);
            return;
        }
        self.put(&mut st[0], false);
        let a = v.unsigned_abs();
        let e = 31 - a.leading_zeros() as usize;
        for i in 0..e {
            self.put(&mut st[1 + i.min(9)], true);
        }
        self.put(&mut st[1 + e.min(9)], false);
        for i in (0..e).rev() {
            self.put(&mut st[22 + i.min(9)], (a >> i) & 1 != 0);
        }
        if signed {
            self.put(&mut st[11 + e.min(10)], v < 0);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        self.range = 0xFF;
        self.low += 0xFF;
        self.renorm();
        self.range = 0xFF;
        self.renorm();
        self.out
    }
}

#[test]
fn symbols_survive_the_range_coder() {
    let values = [0, 1, -1, 2, -2, 5, 100, -255, 0, 0, 3, 1000, -70000, 7];
    let mut enc = Enc::new();
    let mut st = [128u8; 32];
    for &v in &values {
        enc.symbol(&mut st, v, true);
    }
    let mut bytes = enc.finish();
    bytes.extend([0; 4]);
    let t = Tables::standard();
    let mut rac = Rac::new(&bytes, &t).unwrap();
    let mut st = [128u8; 32];
    for &v in &values {
        assert_eq!(rac.symbol(&mut st, true).unwrap(), v);
    }
}

#[test]
fn the_standard_tables_move_towards_certainty() {
    let t = Tables::standard();
    // a 1 makes the next 1 likelier, and a 0 the next 0
    for s in 8..=248 {
        assert!(t.one[s] as usize >= s, "state {s}");
        assert!(t.zero[s] as usize <= s, "state {s}");
    }
    assert!(t.one[128] > 128 && t.zero[128] < 128);
}

#[test]
fn golomb_codes_read_with_the_escape() {
    // 3 with k = 1: "0 1 1": one zero, then the one, then 1 bit
    let mut b = Bits { d: &[0b0110_0000, 0, 0, 0, 0], pos: 0 };
    assert_eq!(b.ur_golomb(1, 8), (1 << 1) + 1);
    assert_eq!(b.pos, 3);
    // k = 0: unary
    let mut b = Bits { d: &[0b0001_0000, 0, 0, 0, 0], pos: 0 };
    assert_eq!(b.ur_golomb(0, 8), 3);
    // twelve zeros then the escape: 8 bits of 0xAB, plus 11
    let mut b = Bits { d: &[0, 0b0000_1010, 0b1011_0000, 0, 0, 0], pos: 0 };
    assert_eq!(b.ur_golomb(2, 8), 0xAB + 11);
    assert_eq!(b.pos, 20);
}

#[test]
fn a_vlc_state_adapts() {
    let mut s = VlcState::INIT;
    for _ in 0..20 {
        s.update(3);
    }
    assert!(s.bias > 0 || s.drift != 0);
    assert!(s.count as usize <= 128);
    assert_eq!(fold(0x1FF, 9), -1);
    assert_eq!(fold(0xFF, 8), -1);
    assert_eq!(fold(5, 10), 5);
}

#[test]
fn crc_of_a_message_and_its_crc_is_zero() {
    let msg = b"FFV1 slice";
    let crc = crc32(0, msg);
    let mut full = msg.to_vec();
    full.extend(crc.to_be_bytes());
    assert_eq!(crc32(0, &full), 0);
    assert_eq!(crc32_fast(0, &full), 0);
    assert_eq!(crc32(0x7a8c4079, &full), crc32_fast(0x7a8c4079, &full));
}

/// A version 1 key frame of a grey picture, range coded with one context, built by hand: the
/// predictor is the median of left, top and left plus top minus top-left, with the decoder's
/// edge rules (the sample left of a line is the first of the line above).
fn grey_frame(w: usize, h: usize, pix: &[u8]) -> Vec<u8> {
    let mut e = Enc::new();
    let mut key = 128u8;
    e.put(&mut key, true);
    let mut st = [128u8; 32];
    e.symbol(&mut st, 1, false); // version
    e.symbol(&mut st, 1, false); // range coder
    e.symbol(&mut st, 0, false); // YUV
    e.symbol(&mut st, 8, false); // bits
    e.put(&mut st[0], false); // no chroma planes
    e.symbol(&mut st, 0, false);
    e.symbol(&mut st, 0, false);
    e.put(&mut st[0], false); // no alpha
    // five quantisation tables of one level each: one run of 128
    for _ in 0..5 {
        let mut qs = [128u8; 32];
        e.symbol(&mut qs, 127, false);
    }
    let mut state = [128u8; 32];
    let at = |x: isize, y: isize| -> i32 { if y < 0 { 0 } else { pix[y as usize * w + x as usize] as i32 } };
    for y in 0..h as isize {
        for x in 0..w as isize {
            let t = at(x, y - 1);
            let l = if x == 0 { first_of_line(pix, w, y - 1) } else { at(x - 1, y) };
            let lt = if x == 0 { first_of_line(pix, w, y - 2) } else { at(x - 1, y - 1) };
            let p = median(l, l + t - lt, t);
            let v = pix[y as usize * w + x as usize] as i32;
            e.symbol(&mut state, ((v - p) << 24) >> 24, true);
        }
    }
    let mut out = e.finish();
    out.extend([0; 4]);
    out
}

/// The first sample of line `y`, zero before the picture: what the decoder takes as the sample left of the next line.
fn first_of_line(pix: &[u8], w: usize, y: isize) -> i32 {
    if y < 0 {
        0
    } else {
        pix[y as usize * w] as i32
    }
}

#[test]
fn a_hand_made_version_1_grey_frame_decodes() {
    let (w, h) = (16usize, 6usize);
    let pix: Vec<u8> = (0..w * h).map(|i| (i * 7 % 251) as u8).collect();
    let data = grey_frame(w, h, &pix);
    let mut d = Ffv1Decoder::with_size(&[], w, h).unwrap();
    let f = d.decode(&Packet { stream: 0, pts: 5, duration: 1, data }).unwrap();
    let Frame::Video(v) = &f[0] else { panic!() };
    assert_eq!((v.pix_fmt, v.pts), (PixelFormat::Gray8, 5));
    assert_eq!(v.planes[0], pix);
}

#[test]
fn keyframes_are_told_by_the_first_bit() {
    assert_eq!(is_keyframe(&[0x00, 0x00]), Some(false));
    assert_eq!(is_keyframe(&[0xC0, 0x00]), Some(true));
    assert_eq!(is_keyframe(&[0x7F, 0x80]), Some(true));
    assert_eq!(is_keyframe(&[0x7F, 0x7F]), Some(false));
    assert_eq!(is_keyframe(&[1]), None);
}

#[test]
fn a_frame_before_a_key_frame_is_an_error_and_garbage_does_not_panic() {
    let mut d = Ffv1Decoder::with_size(&[], 16, 16).unwrap();
    assert!(d.decode(&Packet { stream: 0, pts: 0, duration: 1, data: vec![0, 0, 0, 0] }).is_err());
    for n in 0..64u32 {
        let data: Vec<u8> = (0..200u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(n.wrapping_mul(40503)) >> 13) as u8 | 0x80).collect();
        let _ = d.decode(&Packet { stream: 0, pts: 0, duration: 1, data });
    }
}
