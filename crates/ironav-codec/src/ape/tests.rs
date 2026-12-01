use super::*;
use ironav_core::{CodecId, Rational};

fn stream(extradata: Vec<u8>, bits: Option<u8>, channels: u16) -> StreamInfo {
    StreamInfo { index: 0, codec: CodecId::Ape, time_base: Rational::new(1, 44100), duration: None, bits, extradata, lead_in: 0, params: StreamParams::Audio { sample_rate: 44100, channels } }
}

fn extra(version: u16, level: u16, flags: u16) -> Vec<u8> {
    Extra { version, level, flags }.to_bytes().to_vec()
}

#[test]
fn the_extradata_is_checked() {
    assert_eq!(Extra::parse(&extra(3990, 2000, 0)).unwrap(), Extra { version: 3990, level: 2000, flags: 0 });
    assert!(Extra::parse(&extra(3990, 2500, 0)).is_err(), "levels are multiples of 1000");
    assert!(Extra::parse(&extra(3990, 6000, 0)).is_err());
    assert!(Extra::parse(&extra(3990, 0, 0)).is_err());
    assert!(Extra::parse(&extra(3920, 5000, 0)).is_err(), "insane is from 3.93 on");
    assert!(Extra::parse(&[0; 5]).is_err());
}

#[test]
fn depth_comes_from_the_flags() {
    assert_eq!((depth_of_flags(0), depth_of_flags(1), depth_of_flags(8), depth_of_flags(4)), (16, 8, 24, 16));
}

#[test]
fn a_decoder_needs_a_depth_it_knows() {
    assert!(ApeDecoder::new(&stream(extra(3990, 2000, 0), Some(16), 2)).is_ok());
    assert!(ApeDecoder::new(&stream(extra(3990, 2000, 0), Some(32), 2)).is_err());
    assert!(ApeDecoder::new(&stream(extra(3990, 2000, 0), None, 2)).is_err());
    assert!(ApeDecoder::new(&stream(extra(3990, 2000, 0), Some(16), 3)).is_err());
}

#[test]
fn damaged_packets_are_errors_not_panics() {
    // a block count of 0, a huge block count, short packets, and noise of every length
    let mut d = ApeDecoder::new(&stream(extra(3990, 2000, 0), Some(16), 2)).unwrap();
    let mut huge = vec![0xFF; 64];
    huge[..4].copy_from_slice(&u32::MAX.to_le_bytes());
    for data in [vec![], vec![0; 7], vec![0; 8], huge, vec![0xA5; 300]] {
        let p = Packet { stream: 0, pts: 0, duration: 0, data };
        let _ = d.decode(&p);
    }
    let mut x: u32 = 1;
    for len in 0..200usize {
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            data.push((x >> 16) as u8);
        }
        if len >= 8 {
            data[..4].copy_from_slice(&((len as u32 % 40) + 1).to_le_bytes());
            data[4..8].copy_from_slice(&0u32.to_le_bytes());
        }
        let p = Packet { stream: 0, pts: 0, duration: 0, data };
        let _ = d.decode(&p);
    }
}
