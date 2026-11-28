use super::*;
use crate::mpeg4::mc::Plane;
use ironav_core::{PixelFormat, Rational};

fn stream(codec: CodecId, width: u32, height: u32, extradata: Vec<u8>) -> StreamInfo {
    StreamInfo {
        index: 0,
        codec,
        time_base: Rational::new(1, 25),
        duration: None,
        bits: None,
        extradata,
        lead_in: 0,
        params: StreamParams::Video { width, height, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) },
    }
}

fn pkt(data: Vec<u8>) -> Packet {
    Packet { stream: 0, pts: 0, duration: 1, data }
}

/// A bit stream of `(width, value)` fields.
fn bits(fields: &[(u32, u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut n = 0usize;
    for &(w, v) in fields {
        for i in (0..w).rev() {
            if n.is_multiple_of(8) {
                out.push(0);
            }
            if (v >> i) & 1 != 0 {
                *out.last_mut().unwrap() |= 0x80 >> (n % 8);
            }
            n += 1;
        }
    }
    out
}

#[test]
fn version_1_and_other_codecs_are_refused() {
    let e = MsMpeg4Decoder::new(&stream(CodecId::MsMpeg4V1, 64, 48, vec![])).err().unwrap();
    assert_eq!(e.code, ErrorCode::UnsupportedFormat);
    assert!(e.message.contains("version 1"));
    assert!(MsMpeg4Decoder::new(&stream(CodecId::H264, 64, 48, vec![])).is_err());
    assert!(MsMpeg4Decoder::new(&stream(CodecId::MsMpeg4V3, 0, 48, vec![])).is_err());
    assert!(MsMpeg4Decoder::new(&stream(CodecId::MsMpeg4V3, 64, 48, vec![])).is_ok());
    assert!(MsMpeg4Decoder::new(&stream(CodecId::Wmv2, 64, 48, vec![0; 4])).is_ok());
}

#[test]
fn key_frames_from_the_picture_type() {
    // MS-MPEG4 and WMV1: two bits, 0 for intra
    assert_eq!(is_key_frame(&[0x00, 0x10], false), Some(true));
    assert_eq!(is_key_frame(&[0x40, 0x10], false), Some(false));
    // WMV2: one bit
    assert_eq!(is_key_frame(&[0x00], true), Some(true));
    assert_eq!(is_key_frame(&[0x80], true), Some(false));
    assert_eq!(is_key_frame(&[], true), None);
}

#[test]
fn a_wmv2_picture_whose_skip_map_skips_everything_is_dropped() {
    // 32x32: two macroblocks a side; a P picture, quantiser 5, a skip map by columns, both columns skipped
    let mut d = MsMpeg4Decoder::new(&stream(CodecId::Wmv2, 32, 32, vec![0; 4])).unwrap();
    let data = bits(&[(1, 1), (5, 5), (2, 3), (2, 3), (16, 0)]);
    assert!(d.decode(&pkt(data)).unwrap().is_empty());
}

#[test]
fn wmv2_j_pictures_are_refused_with_a_clear_error() {
    // the extradata's J type bit (bit 19) is set; an intra picture then starts with the J bit
    let mut d = MsMpeg4Decoder::new(&stream(CodecId::Wmv2, 32, 32, vec![0, 0, 0x10, 0])).unwrap();
    let data = bits(&[(1, 0), (7, 0), (5, 5), (1, 1), (32, 0), (32, 0)]);
    let e = d.decode(&pkt(data)).err().unwrap();
    assert_eq!(e.code, ErrorCode::UnsupportedFormat);
    assert!(e.message.contains("IntraX8"), "{}", e.message);
}

#[test]
fn damaged_data_is_an_error_and_never_a_panic() {
    let mut seed = 0x1234_5678u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as u8
    };
    for (codec, extra) in [(CodecId::MsMpeg4V2, vec![]), (CodecId::MsMpeg4V3, vec![]), (CodecId::Wmv1, vec![]), (CodecId::Wmv2, vec![0x4A, 0xB5, 0x10, 0x00]), (CodecId::Wmv2, vec![0, 0, 0, 0])] {
        let mut d = MsMpeg4Decoder::new(&stream(codec, 50, 38, extra)).unwrap();
        for round in 0..300 {
            let len = [0usize, 1, 2, 5, 40, 200, 1000][round % 7];
            let mut data: Vec<u8> = (0..len).map(|_| next()).collect();
            // half of the pictures start as intra ones
            if round % 2 == 0 && !data.is_empty() {
                data[0] &= if codec == CodecId::Wmv2 { 0x7F } else { 0x3F };
            }
            let _ = d.decode(&pkt(data));
        }
    }
}

#[test]
fn the_code_tables_are_prefix_codes_and_decode_to_their_symbols() {
    let m = MsTables::new();
    for (v, name) in [(&M::RL0_VLC[..], "rl0"), (&M::RL1_VLC[..], "rl1"), (&M::RL2_VLC[..], "rl2"), (&M::RL4_VLC[..], "rl4")] {
        let mut kraft = 0f64;
        for p in v.chunks(2) {
            assert!(p[1] > 0 && p[1] <= 24, "{name}");
            kraft += 0.5f64.powi(p[1] as i32);
        }
        assert!(kraft <= 1.0 + 1e-9, "{name}: Kraft sum {kraft}");
    }
    for (i, t) in [&M::MB_NON_INTRA2[..], &M::MB_NON_INTRA3[..], &M::MB_NON_INTRA4[..], &M::MB_NON_INTRA[..]].into_iter().enumerate() {
        for (sym, p) in t.chunks(2).enumerate() {
            let (code, len) = (p[0], p[1]);
            if len == 0 {
                continue;
            }
            let data = bits(&[(len, code), (32, 0)]);
            let mut br = Bits::new(&data);
            assert_eq!(m.mb_non_intra[i].read(&mut br), Some(sym as u32), "table {i} symbol {sym}");
            assert_eq!(br.left(), (data.len() * 8) as isize - len as isize);
        }
    }
}

#[test]
fn svlc_reads_short_and_long_codes() {
    // lengths 1, 2, 3, 14 and 20: codes 0, 10, 110, then two long ones under 111
    let codes = [(0u32, 1u32, 0u32), (0b10, 2, 1), (0b110, 3, 2), (0b11_1000_0000_0001, 14, 3), (0b1111_0000_0000_0000_0001, 20, 4)];
    let t = Svlc::new(codes.iter().copied());
    for (code, len, sym) in codes {
        let data = bits(&[(len, code), (32, 0)]);
        let mut br = Bits::new(&data);
        assert_eq!(t.read(&mut br), Some(sym));
        assert_eq!(br.left(), (data.len() * 8) as isize - len as isize);
    }
    // a code that is in no table
    let data = bits(&[(24, 0xFFFFFF)]);
    assert_eq!(t.read(&mut Bits::new(&data)), None);
}

#[test]
fn wmv2_idct_of_a_dc_block_is_flat_and_the_abt_ones_too() {
    let mut b = [0i16; 64];
    b[0] = 8 * 64;
    let mut dst = [0u8; 64];
    wmv2::put(&mut b, &mut dst, 8);
    assert!(dst.iter().all(|&v| v == dst[0]) && (dst[0] as i32 - 64).abs() <= 1, "{dst:?}");
    let mut b = [0i16; 64];
    b[0] = 8 * 20;
    let mut dst = [100u8; 64];
    wmv2::add(&mut b, &mut dst, 8);
    assert!(dst.iter().all(|&v| v == dst[0]) && dst[0] > 100);
    // 8x4 and 4x8: a DC coefficient lifts its half evenly
    let mut b = [0i16; 64];
    b[0] = 64;
    let mut dst = [50u8; 64];
    wmv2::idct84_add(&mut b, &mut dst, 8);
    let top = dst[0];
    assert!(top > 50 && dst[..32].iter().all(|&v| v == top) && dst[32..].iter().all(|&v| v == 50), "{dst:?}");
    let mut b = [0i16; 64];
    b[0] = 64;
    let mut dst = [50u8; 64];
    wmv2::idct48_add(&mut b, &mut dst, 8);
    let left = dst[0];
    assert!(left > 50);
    for r in 0..8 {
        assert!(dst[r * 8..r * 8 + 4].iter().all(|&v| v == left), "{dst:?}");
        assert!(dst[r * 8 + 4..r * 8 + 8].iter().all(|&v| v == 50), "{dst:?}");
    }
}

#[test]
fn mspel_of_a_flat_plane_is_flat_and_a_whole_sample_vector_copies() {
    let (w, h) = (32usize, 32usize);
    let flat = vec![77u8; w * h];
    let p = Plane { d: &flat, stride: w, w: w as i32, h: h as i32 };
    for dxy in 0..8 {
        let mut out = [0u8; 64];
        wmv2::mspel8(&mut out, 8, &p, 4, 4, dxy);
        assert!(out.iter().all(|&v| v == 77), "dxy {dxy}");
    }
    let ramp: Vec<u8> = (0..w * h).map(|i| ((i % w) * 5 + (i / w) * 3) as u8).collect();
    let p = Plane { d: &ramp, stride: w, w: w as i32, h: h as i32 };
    let mut out = [0u8; 64];
    wmv2::mspel8(&mut out, 8, &p, 8, 8, 0);
    for r in 0..8 {
        assert_eq!(&out[r * 8..r * 8 + 8], &ramp[(8 + r) * w + 8..(8 + r) * w + 16]);
    }
    // the half sample filter reproduces the midpoints of a linear ramp
    wmv2::mspel8(&mut out, 8, &p, 8, 8, 2);
    for r in 0..8 {
        for c in 0..8 {
            let a = ramp[(8 + r) * w + 8 + c] as i32;
            let b = ramp[(8 + r) * w + 9 + c] as i32;
            assert!((out[r * 8 + c] as i32 - (a + b + 1) / 2).abs() <= 1);
        }
    }
}

#[test]
fn the_loop_filter_leaves_flat_areas_and_smooths_a_small_step() {
    let mut plane = vec![100u8; 16 * 16];
    wmv2::edge(&mut plane, 16, 8, 0, true, 10);
    wmv2::edge(&mut plane, 16, 0, 8, false, 10);
    assert!(plane.iter().all(|&v| v == 100));
    // a step of 6 across the edge at row 8 is softened; a huge one is left alone
    for (step, softened) in [(6u8, true), (120, false)] {
        let mut plane = vec![100u8; 16 * 16];
        for v in &mut plane[8 * 16..] {
            *v = 100 + step;
        }
        wmv2::edge(&mut plane, 16, 8, 0, true, 10);
        let changed = plane[7 * 16] != 100 || plane[8 * 16] != 100 + step;
        assert_eq!(changed, softened, "step {step}");
    }
}
