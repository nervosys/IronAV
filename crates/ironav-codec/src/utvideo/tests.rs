use super::*;

fn stream(fourcc: &[u8; 4], w: u32, h: u32, flags: u32) -> StreamInfo {
    let mut extra = vec![0u8; 16];
    extra[8..12].copy_from_slice(&4u32.to_le_bytes());
    extra[12..16].copy_from_slice(&flags.to_le_bytes());
    StreamInfo {
        index: 0,
        codec: ironav_core::CodecId::UtVideo,
        time_base: ironav_core::Rational::new(1, 25),
        duration: None,
        bits: None,
        extradata: extradata(*fourcc, &extra),
        lead_in: 0,
        params: StreamParams::Video { width: w, height: h, pix_fmt: PixelFormat::Yuv420p, frame_rate: ironav_core::Rational::new(25, 1) },
    }
}

#[test]
fn fourccs_name_the_formats() {
    assert_eq!(pixel_format(*b"ULY0"), Some(PixelFormat::Yuv420p));
    assert_eq!(pixel_format(*b"ULH2"), Some(PixelFormat::Yuv422p));
    assert_eq!(pixel_format(*b"ULY4"), Some(PixelFormat::Yuv444p));
    assert_eq!(pixel_format(*b"ULRA"), Some(PixelFormat::Rgb24));
    assert!(!is_supported_fourcc(*b"UQY2"));
    assert!(!is_supported_fourcc(*b"UMY2"));
}

#[test]
fn single_symbol_codes_fill_the_plane() {
    assert!(build_huff(&[1u8; 256]).is_err(), "256 codes of one bit cannot be a code");
    let mut lens = [255u8; 256];
    lens[7] = 0;
    assert!(matches!(build_huff(&lens), Ok(Code::Fill(7))));
    assert!(build_huff(&[255u8; 256]).is_err());
}

#[test]
fn codes_run_longest_first_with_symbols_descending() {
    // two symbols of length 1: the higher symbol takes the first (zero) code
    let mut lens = [255u8; 256];
    lens[3] = 1;
    lens[9] = 1;
    let Ok(Code::Vlc(v)) = build_huff(&lens) else { panic!() };
    let mut gb = Bits { d: &[0b0100_0000], pos: 0 };
    assert_eq!(v.read(&mut gb).unwrap(), 9);
    assert_eq!(v.read(&mut gb).unwrap(), 3);
}

/// A 2x2 ULY4 frame of one slice where every plane's lengths say two symbols of one bit: symbol 0 is
/// the zero bit, symbol 1 the one bit (the lower symbol takes the later code).
fn tiny_frame(pred: u32, bits: &[u8]) -> Vec<u8> {
    let mut f = Vec::new();
    for _ in 0..3 {
        let mut lens = [255u8; 256];
        lens[0] = 1;
        lens[1] = 1;
        f.extend_from_slice(&lens);
        // one slice: four bytes of data (one word)
        f.extend_from_slice(&4u32.to_le_bytes());
        let mut word = 0u32;
        for (i, &b) in bits.iter().enumerate() {
            word |= (b as u32) << (31 - i);
        }
        f.extend_from_slice(&word.to_le_bytes());
    }
    f.extend_from_slice(&(pred << 8).to_le_bytes());
    f
}

#[test]
fn a_hand_made_left_predicted_frame_decodes() {
    // codes: symbol 1 is "0", symbol 0 is "1" (descending from the left); bits 0,0,1,0 are the symbols 1,1,0,1
    let data = tiny_frame(PRED_LEFT, &[0, 0, 1, 0]);
    let mut d = UtVideoDecoder::new(&stream(b"ULY4", 2, 2, 0)).unwrap();
    let f = d.decode(&Packet { stream: 0, pts: 3, duration: 1, data }).unwrap();
    let Frame::Video(v) = &f[0] else { panic!() };
    assert_eq!((v.pix_fmt, v.pts), (PixelFormat::Yuv444p, 3));
    // left prediction starts from 0x80 and continues through the lines: 81, 82, 82, 83
    assert_eq!(v.planes[0], vec![0x81, 0x82, 0x82, 0x83]);
}

#[test]
fn bad_frames_are_errors_not_panics() {
    let mut d = UtVideoDecoder::new(&stream(b"ULY4", 2, 2, 0)).unwrap();
    assert!(d.decode(&Packet { stream: 0, pts: 0, duration: 1, data: vec![0; 10] }).is_err());
    for n in 0..16u32 {
        let data: Vec<u8> = (0..900u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(n) >> 11) as u8).collect();
        let _ = d.decode(&Packet { stream: 0, pts: 0, duration: 1, data });
    }
    let mut s = stream(b"ULY0", 4, 4, 0);
    s.extradata.truncate(10);
    assert!(UtVideoDecoder::new(&s).is_err());
    assert!(UtVideoDecoder::new(&stream(b"UQY2", 4, 4, 0)).is_err());
}
