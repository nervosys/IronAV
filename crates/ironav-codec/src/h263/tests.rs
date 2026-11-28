use super::*;

/// An MSB-first bit writer for the streams the tests make.
#[derive(Default)]
struct W {
    bytes: Vec<u8>,
    n: usize,
}

impl W {
    fn put(&mut self, bits: u32, v: u32) -> &mut Self {
        for i in (0..bits).rev() {
            if self.n.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if (v >> i) & 1 != 0 {
                *self.bytes.last_mut().unwrap() |= 0x80 >> (self.n % 8);
            }
            self.n += 1;
        }
        self
    }
}

/// A baseline H.263 picture of `format` (1 = sub-QCIF: 8 by 6 macroblocks) in which every macroblock
/// is skipped (P) or an intra macroblock of flat `dc` (I), with a group of blocks header per row.
fn flat_picture(format: u32, intra: bool, dc: u32, mbw: usize, mbh: usize, qscale: u32) -> Vec<u8> {
    let mut w = W::default();
    w.put(22, 0x20).put(8, 0).put(1, 1).put(1, 0).put(3, 0).put(3, format).put(1, !intra as u32);
    w.put(4, 0).put(5, qscale).put(1, 0).put(1, 0); // UMV, SAC, AP, PB off; QUANT; CPM; PEI
    for row in 0..mbh {
        if row > 0 {
            w.put(17, 1).put(5, row as u32).put(2, 0).put(5, qscale);
        }
        for _ in 0..mbw {
            if intra {
                w.put(1, 1).put(4, 3); // MCBPC: intra, no chroma; CBPY: no luma
                for _ in 0..6 {
                    w.put(8, dc);
                }
            } else {
                w.put(1, 1); // COD: skipped
            }
        }
    }
    w.bytes
}

fn pkt(data: Vec<u8>, pts: i64) -> Packet {
    Packet { stream: 0, pts, duration: 1, data }
}

fn luma(f: &Frame) -> &[u8] {
    match f {
        Frame::Video(v) => &v.planes[0],
        _ => panic!("video expected"),
    }
}

#[test]
fn flat_intra_then_skipped_picture() {
    let mut d = H263Decoder::new(false);
    let out = d.decode(&pkt(flat_picture(1, true, 100, 8, 6, 10), 0)).unwrap();
    assert_eq!(out.len(), 1);
    let Frame::Video(v) = &out[0] else { panic!() };
    assert_eq!((v.width, v.height, v.pix_fmt), (128, 96, PixelFormat::Yuv420p));
    assert_eq!(v.planes[1].len(), 64 * 48);
    // DC 100 is 800 after the intra DC scale, and 100 after the IDCT
    assert!(v.planes.iter().all(|p| p.iter().all(|&s| s == 100)));
    let out = d.decode(&pkt(flat_picture(1, false, 0, 8, 6, 10), 1)).unwrap();
    assert_eq!(out.len(), 1);
    assert!(luma(&out[0]).iter().all(|&s| s == 100));
}

#[test]
fn first_picture_without_a_reference_is_gray() {
    let mut d = H263Decoder::new(false);
    let out = d.decode(&pkt(flat_picture(1, false, 0, 8, 6, 10), 0)).unwrap();
    // FFmpeg's stand-in reference has luma 16 and chroma 128
    let Frame::Video(v) = &out[0] else { panic!() };
    assert!(v.planes[0].iter().all(|&s| s == 16) && v.planes[1].iter().all(|&s| s == 128));
}

#[test]
fn flv_picture_header() {
    let mut w = W::default();
    w.put(17, 1).put(5, 0).put(8, 0).put(3, 3).put(2, 0).put(1, 0).put(5, 8).put(1, 0);
    for _ in 0..99 {
        w.put(1, 1).put(4, 3);
        for _ in 0..6 {
            w.put(8, 128);
        }
    }
    let mut d = H263Decoder::new(true);
    let out = d.decode(&pkt(w.bytes, 0)).unwrap();
    let Frame::Video(v) = &out[0] else { panic!() };
    assert_eq!((v.width, v.height), (176, 144));
    assert!(v.planes[0].iter().all(|&s| s == 128));
}

#[test]
fn a_disposable_picture_is_not_a_reference_and_the_second_one_is_dropped() {
    let flv_p = |kind: u32, mbs: usize| {
        let mut w = W::default();
        w.put(17, 1).put(5, 0).put(8, 0).put(3, 3).put(2, kind).put(1, 0).put(5, 8).put(1, 0);
        for _ in 0..mbs {
            w.put(1, 1);
        }
        w.bytes
    };
    let mut intra = W::default();
    intra.put(17, 1).put(5, 0).put(8, 0).put(3, 3).put(2, 0).put(1, 0).put(5, 8).put(1, 0);
    for _ in 0..99 {
        intra.put(1, 1).put(4, 3);
        for _ in 0..6 {
            intra.put(8, 128);
        }
    }
    let mut d = H263Decoder::new(true);
    assert_eq!(d.decode(&pkt(intra.bytes, 0)).unwrap().len(), 1);
    // FFmpeg's last_pic is still empty after the first picture, so a disposable second one is dropped
    assert_eq!(d.decode(&pkt(flv_p(2, 99), 1)).unwrap().len(), 0);
    assert_eq!(d.decode(&pkt(flv_p(1, 99), 2)).unwrap().len(), 1);
    assert_eq!(d.decode(&pkt(flv_p(2, 99), 3)).unwrap().len(), 1);
}

#[test]
fn obmc_weights_sum_to_eight_everywhere() {
    let (a, b, c, d, e) = ([100u8; 64], [100u8; 64], [100u8; 64], [100u8; 64], [100u8; 64]);
    let mut dst = [0u8; 64];
    put_obmc(&mut dst, 8, &a, &b, &c, &d, &e);
    assert!(dst.iter().all(|&v| v == 100));
}

#[test]
fn chroma_rounding_matches_the_standard_table() {
    assert_eq!(round_chroma(0), 0);
    assert_eq!(round_chroma(3), 1);
    assert_eq!(round_chroma(7), 1);
    assert_eq!(round_chroma(8), 1);
    assert_eq!(round_chroma(-1), 0);
    assert_eq!(round_chroma(14), 2);
}

#[test]
fn mba_lengths() {
    assert_eq!(mba_length(48), 6);
    assert_eq!(mba_length(99), 7);
    assert_eq!(mba_length(396), 9);
    assert_eq!(mba_length(1584), 11);
}

#[test]
fn unsupported_and_damaged_pictures_are_errors() {
    let mut d = H263Decoder::new(false);
    assert!(d.decode(&pkt(vec![], 0)).is_err());
    assert!(d.decode(&pkt(vec![0, 0, 0, 0, 0, 0, 0, 0], 0)).is_err());
    // a PB picture
    let mut w = W::default();
    w.put(22, 0x20).put(8, 0).put(1, 1).put(1, 0).put(3, 0).put(3, 2).put(1, 0).put(2, 0).put(1, 0).put(1, 1).put(5, 8).put(1, 0).put(1, 0);
    w.put(32, 0);
    let e = d.decode(&pkt(w.bytes, 0)).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedFormat);
}

#[test]
fn garbage_never_panics() {
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as u8
    };
    for flv in [false, true] {
        let mut d = H263Decoder::new(flv);
        let good = if flv {
            let mut w = W::default();
            w.put(17, 1).put(5, 1).put(8, 0).put(3, 3).put(2, 0).put(1, 0).put(5, 8).put(1, 0);
            w.bytes
        } else {
            flat_picture(1, true, 128, 8, 6, 8)[..12].to_vec()
        };
        for _ in 0..300 {
            let mut data = good.clone();
            data.extend((0..rnd() as usize * 4).map(|_| rnd()));
            let _ = d.decode(&pkt(data, 0));
        }
    }
}
