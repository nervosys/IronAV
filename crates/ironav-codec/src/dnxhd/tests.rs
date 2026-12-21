use super::*;

/// Bits, most significant first.
#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    n: usize,
}

impl Writer {
    fn put(&mut self, bits: u32, value: u32) {
        for i in (0..bits).rev() {
            if self.n.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if (value >> i) & 1 != 0 {
                *self.bytes.last_mut().unwrap() |= 0x80 >> (self.n % 8);
            }
            self.n += 1;
        }
    }
}

/// One coding unit of flat pictures (every coefficient but the DC zero): `blocks` blocks a macroblock.
fn unit(cid_no: u32, depth: u8, w: usize, h_field: usize, mb_height: usize, flags5: u8, is_444: bool, act: bool, size: usize) -> Vec<u8> {
    let cid = CIDS.iter().find(|c| c.cid == cid_no).unwrap();
    let hr = (1270..=1274).contains(&cid_no);
    let mb_width = w.div_ceil(16);
    let mut rows = Vec::new();
    for _ in 0..mb_height {
        let mut wr = Writer::default();
        for _ in 0..mb_width {
            wr.put(11, 1);
            wr.put(1, act as u32);
            for _ in 0..8 + 4 * is_444 as usize {
                wr.put(cid.dc_bits[0] as u32, cid.dc_codes[0] as u32);
                wr.put(cid.ac_bits[cid.eob_index] as u32, cid.ac_codes[cid.eob_index] as u32);
            }
        }
        while wr.bytes.len() % 4 != 0 {
            wr.bytes.push(0);
        }
        rows.push(wr.bytes);
    }
    let data_offset = if mb_height > 68 { 0x170 + 4 * mb_height } else { 0x280 };
    let mut buf = vec![0u8; data_offset];
    buf[2..4].copy_from_slice(&(data_offset as u16).to_be_bytes());
    buf[4] = if hr { 3 } else { 1 };
    buf[5] = flags5;
    buf[0x18..0x1a].copy_from_slice(&(h_field as u16).to_be_bytes());
    buf[0x1a..0x1c].copy_from_slice(&(w as u16).to_be_bytes());
    buf[0x21] = match depth {
        8 => 0x38,
        10 => 0x58,
        _ => 0x78,
    };
    buf[0x28..0x2c].copy_from_slice(&cid_no.to_be_bytes());
    buf[0x2c] = ((is_444 as u8) << 6) | act as u8;
    buf[0x16c..0x16e].copy_from_slice(&(mb_height as u16).to_be_bytes());
    let mut off = 0u32;
    for (i, r) in rows.iter().enumerate() {
        buf[0x170 + 4 * i..0x174 + 4 * i].copy_from_slice(&off.to_be_bytes());
        off += r.len() as u32;
        buf.extend_from_slice(r);
    }
    if buf.len() < size {
        buf.resize(size, 0);
    }
    buf
}

fn flat(f: &VideoFrame, p: usize) -> Option<u16> {
    let sz = if f.pix_fmt.bit_depth() > 8 { 2 } else { 1 };
    let mut it = f.planes[p].chunks(sz).map(|c| if sz == 2 { u16::from_le_bytes([c[0], c[1]]) } else { c[0] as u16 });
    let first = it.next()?;
    it.all(|v| v == first).then_some(first)
}

#[test]
fn every_code_decodes_to_its_symbol() {
    for cid in CIDS.iter() {
        let t = Tables::new(cid, if cid.bit_depth == 0 { 10 } else { cid.bit_depth });
        for i in 0..257usize {
            let bits = cid.ac_bits[i] as u32;
            if bits == 0 {
                continue;
            }
            let mut w = Writer::default();
            w.put(bits, cid.ac_codes[i] as u32);
            let mut br = Bits::new(&w.bytes);
            assert_eq!(t.ac.get(&mut br).unwrap(), pack_ac_sym(cid, i), "cid {} ac {i}", cid.cid);
            assert_eq!(br.pos(w.bytes.len()), bits as usize);
        }
        for i in 0..62usize {
            let mut w = Writer::default();
            w.put(cid.run_bits[i] as u32, cid.run_codes[i] as u32);
            let mut br = Bits::new(&w.bytes);
            assert_eq!(t.run.get(&mut br).unwrap(), cid.run[i] as u32, "cid {} run {i}", cid.cid);
        }
    }
}

#[test]
fn header_prefixes() {
    assert!(is_frame(&[0, 0, 2, 0x80, 1]));
    assert!(is_frame(&[0, 0, 2, 0x80, 2]));
    assert!(is_frame(&[0, 0, 2, 0x80, 3]));
    assert!(!is_frame(&[0, 0, 2, 0x80, 3 + 1]));
    assert!(!is_frame(&[0, 0, 1, 0xb3, 1]));
    assert!(!is_frame(&[0, 0]));
}

#[test]
fn a_flat_8_bit_dnxhd_frame_is_mid_grey() {
    let pkt = unit(1237, 8, 1920, 1080, 68, 1, false, false, 606208);
    assert_eq!(probe(&pkt), Some((1920, 1080, PixelFormat::Yuv422p)));
    let f = DnxhdDecoder::new().decode_frame(&pkt, 7).unwrap();
    assert_eq!((f.width, f.height, f.pix_fmt, f.pts), (1920, 1080, PixelFormat::Yuv422p, 7));
    assert_eq!(f.planes.iter().map(Vec::len).collect::<Vec<_>>(), vec![1920 * 1080, 960 * 1080, 960 * 1080]);
    assert_eq!(flat(&f, 0), Some(128));
    assert_eq!(flat(&f, 1), Some(128));
}

#[test]
fn a_flat_10_bit_dnxhd_frame() {
    let pkt = unit(1250, 10, 1280, 720, 45, 1, false, false, 458752);
    let mut d = DnxhdDecoder::new();
    let f = d.decode_frame(&pkt, 0).unwrap();
    assert_eq!((f.width, f.height, f.pix_fmt), (1280, 720, PixelFormat::Yuv422p10));
    assert_eq!(flat(&f, 0), Some(512));
    assert_eq!(d.field_orders(), vec![FieldOrder::Progressive]);
}

#[test]
fn dnxhr_sizes_come_from_the_header() {
    let pkt = unit(1274, 8, 40, 24, 2, 1, false, false, 0);
    let f = DnxhdDecoder::new().decode_frame(&pkt, 0).unwrap();
    assert_eq!((f.width, f.height, f.pix_fmt), (40, 24, PixelFormat::Yuv422p));
    assert_eq!(f.planes[1].len(), 20 * 24);
    assert_eq!(flat(&f, 0), Some(128));
    let pkt = unit(1271, 10, 33, 17, 2, 1, false, false, 0);
    let f = DnxhdDecoder::new().decode_frame(&pkt, 0).unwrap();
    assert_eq!((f.width, f.height, f.pix_fmt), (33, 17, PixelFormat::Yuv422p10));
    assert_eq!(f.planes[1].len(), 17 * 17 * 2);
    assert_eq!(flat(&f, 0), Some(512));
    let pkt = unit(1271, 12, 33, 17, 2, 1, false, false, 0);
    let f = DnxhdDecoder::new().decode_frame(&pkt, 0).unwrap();
    assert_eq!(f.pix_fmt, PixelFormat::Yuv422p12);
    assert_eq!(flat(&f, 0), Some(2048));
}

#[test]
fn dnxhr_444_needs_the_colour_transform() {
    let pkt = unit(1270, 10, 48, 32, 2, 1, true, true, 0);
    let f = DnxhdDecoder::new().decode_frame(&pkt, 0).unwrap();
    assert_eq!((f.pix_fmt, f.planes[1].len()), (PixelFormat::Yuv444p10, 48 * 32 * 2));
    assert_eq!(flat(&f, 2), Some(512));
    let pkt = unit(1270, 10, 48, 32, 2, 1, true, false, 0);
    let e = DnxhdDecoder::new().decode_frame(&pkt, 0).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedFormat);
}

#[test]
fn interlaced_frames_are_two_fields() {
    let mut pkt = unit(1242, 8, 1920, 540, 34, 2, false, false, 303104);
    pkt.extend(unit(1242, 8, 1920, 540, 34, 3, false, false, 303104));
    let mut d = DnxhdDecoder::new();
    let f = d.decode_frame(&pkt, 0).unwrap();
    assert_eq!((f.width, f.height), (1920, 1080));
    assert_eq!(flat(&f, 0), Some(128));
    assert_eq!(d.field_orders(), vec![FieldOrder::TopFirst]);
    // a lone field is an error
    assert!(DnxhdDecoder::new().decode_frame(&pkt[..303104], 0).is_err());
}

#[test]
fn bad_packets_are_errors() {
    let mut d = DnxhdDecoder::new();
    assert!(d.decode_frame(&[0; 100], 0).is_err());
    assert!(d.decode_frame(&[0x55; 700], 0).is_err());
    let mut pkt = unit(1237, 8, 1920, 1080, 68, 1, false, false, 606208);
    pkt[0x28..0x2c].copy_from_slice(&9999u32.to_be_bytes());
    assert_eq!(d.decode_frame(&pkt, 0).unwrap_err().code, ErrorCode::UnsupportedFormat);
    let mut pkt = unit(1237, 8, 1920, 1080, 68, 1, false, false, 606208);
    pkt[0x21] = 0x58; // 10 bits for an 8-bit CID
    assert!(d.decode_frame(&pkt, 0).is_err());
    // garbage in the rows is an error or at worst a picture, never a panic
    let mut pkt = unit(1274, 8, 40, 24, 2, 1, false, false, 0);
    for b in pkt[0x280..].iter_mut() {
        *b = 0xff;
    }
    let _ = DnxhdDecoder::new().decode_frame(&pkt, 0);
}
