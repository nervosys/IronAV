use super::*;

#[test]
fn run_length_tables_expand() {
    // 5 with length 3, then 0 with an explicit run of 200 of length 9, then 2 with length 1
    let src = [0b1010_0011u8, 9, 200, 0b0100_0001];
    let mut dst = vec![0u8; 5 + 200 + 2];
    // the 9-length run is introduced by a zero repeat count
    let src = [src[0], 0b0000_1001, 200, src[3]];
    assert_eq!(read_len_table(&mut dst, &src).unwrap(), 4);
    assert_eq!(&dst[..5], &[3; 5]);
    assert_eq!(dst[5], 9);
    assert_eq!(dst[204], 9);
    assert_eq!(&dst[205..], &[1, 1]);
    assert!(read_len_table(&mut [0u8; 4], &[0b0000_0001]).is_err());
}

#[test]
fn canonical_codes_are_prefix_free_and_complete_tables_only() {
    // lengths 1, 2, 3, 3: the codes count up from the longest
    let len = [1u8, 2, 3, 3];
    let bits = generate_bits(&len).unwrap();
    assert_eq!(bits, vec![1, 1, 0, 1]);
    let v = Vlc::new(&len, &bits);
    // 1 -> symbol 0; 01 -> 1; 000 -> 2; 001 -> 3
    let mut gb = Bits { d: &[0b1010_0000, 0b1000_0000], pos: 0 };
    let got: Vec<u32> = (0..4).map(|_| v.read(&mut gb).unwrap()).collect();
    assert_eq!(got, vec![0, 1, 2, 3]);
    // an incomplete table is refused
    assert!(generate_bits(&[1, 3]).is_err());
}

#[test]
fn long_codes_come_from_the_slow_table() {
    // 13 codes of length 14 .. build lengths: one symbol each of 1..=13 then two of 14 (a complete code)
    let mut len: Vec<u8> = (1..=13).collect();
    len.push(14);
    len.push(14);
    let bits = generate_bits(&len).unwrap();
    let v = Vlc::new(&len, &bits);
    for (sym, (&l, &code)) in len.iter().zip(&bits).enumerate() {
        let word = (code as u64) << (40 - l as u32);
        let bytes: Vec<u8> = (0..5).map(|i| (word >> (32 - 8 * i)) as u8).collect();
        let mut gb = Bits { d: &bytes, pos: 0 };
        assert_eq!(v.read(&mut gb).unwrap(), sym as u32);
        assert_eq!(gb.pos, l as usize);
    }
}

#[test]
fn left_and_median_prediction() {
    let mut d = vec![0u16; 8];
    let acc = left_pred(&mut d, 0, &[10, 250, 3], 0, 255);
    assert_eq!(&d[..3], &[10, 4, 7]);
    assert_eq!(acc, 7);
    // median: row above 5, 6, 7 and zero differences: the prediction is the median of left, top, left + top - top-left
    let mut d = vec![5u16, 6, 7, 0, 0, 0];
    let (mut l, mut lt) = (5, 5);
    median_pred(&mut d, 3, 0, &[0, 0, 0], &mut l, &mut lt, 255);
    assert_eq!(&d[3..], &[5, 6, 7]);
    assert_eq!((l, lt), (7, 7));
    let mut d = vec![1u16, 2, 0, 0];
    add_rows(&mut d, 2, 0, 2, 255);
    assert_eq!(&d[2..], &[1, 2]);
}

/// A version 3 grey frame with every symbol 8 bits long, the left predictor, in the word order the format has.
#[test]
fn a_hand_made_version_3_grey_frame_decodes() {
    let (w, h) = (8usize, 3usize);
    // codec data: method 0 (left), 8 bits, no chroma, version 3; one table of 256 symbols of length 8
    let mut extra = vec![0u8, 0x70, 0, 1];
    extra.extend([8, 128, 8, 128]);
    let diffs: Vec<u8> = (0..w * h).map(|i| (i * 37 % 251) as u8).collect();
    let mut stream = diffs.clone();
    while !stream.len().is_multiple_of(4) {
        stream.push(0);
    }
    for c in stream.as_chunks_mut::<4>().0 {
        c.reverse();
    }
    let mut d = HuffYuvDecoder::with_size(&extra, w, h).unwrap();
    let f = d.decode(&Packet { stream: 0, pts: 9, duration: 1, data: stream }).unwrap();
    let Frame::Video(v) = &f[0] else { panic!() };
    assert_eq!((v.pix_fmt, v.pts), (PixelFormat::Gray8, 9));
    // each line continues the running sum, as FFmpeg's left prediction does
    let mut want = Vec::new();
    let mut acc = 0u8;
    for row in diffs.chunks(w) {
        // each line's accumulator starts from the last of the line before; the first line from 0
        for &x in row {
            acc = acc.wrapping_add(x);
            want.push(acc);
        }
    }
    assert_eq!(v.planes[0], want);
}

#[test]
fn old_style_streams_and_bad_data_are_errors_not_panics() {
    assert!(HuffYuvDecoder::with_size(&[], 16, 16).is_err());
    assert!(HuffYuvDecoder::with_size(&[0, 16, 0, 0], 16, 16).is_err());
    let mut extra = vec![0u8, 0x70, 0, 1];
    extra.extend([8, 128, 8, 128]);
    let mut d = HuffYuvDecoder::with_size(&extra, 16, 16).unwrap();
    assert!(d.decode(&Packet { stream: 0, pts: 0, duration: 1, data: vec![0; 3] }).is_err());
    for n in 0..16u32 {
        let data: Vec<u8> = (0..300u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(n) >> 11) as u8).collect();
        let _ = d.decode(&Packet { stream: 0, pts: 0, duration: 1, data });
    }
}
