use super::*;
use ironav_core::{CodecId, Rational};

fn header(format: u16, channels: u16, bits: u16, rate: u32, samples: u32) -> Vec<u8> {
    let mut h = b"TTA1".to_vec();
    for v in [format, channels, bits] {
        h.extend(v.to_le_bytes());
    }
    h.extend(rate.to_le_bytes());
    h.extend(samples.to_le_bytes());
    h.extend([0; 4]); // the header's CRC, which is not checked
    h
}

fn stream(extradata: Vec<u8>, rate: u32, channels: u16) -> StreamInfo {
    StreamInfo { index: 0, codec: CodecId::Tta, time_base: Rational::new(1, rate as i64), duration: None, bits: None, extradata, lead_in: 0, params: StreamParams::Audio { sample_rate: rate, channels } }
}

fn packet(data: Vec<u8>) -> Packet {
    Packet { stream: 0, pts: 0, duration: 0, data }
}

#[test]
fn the_header_is_checked() {
    let h = Header::parse(&header(1, 2, 16, 44100, 1000)).unwrap();
    assert_eq!((h.channels, h.bits, h.sample_rate, h.samples, h.frame_len()), (2, 16, 44100, 1000, 46080));
    assert_eq!(Header::parse(&header(2, 2, 16, 44100, 1)).unwrap_err().code, ErrorCode::UnsupportedFormat, "encrypted");
    assert!(Header::parse(&header(3, 2, 16, 44100, 1)).is_err());
    assert!(Header::parse(&header(1, 0, 16, 44100, 1)).is_err());
    assert!(Header::parse(&header(1, 17, 16, 44100, 1)).is_err());
    assert!(Header::parse(&header(1, 2, 16, 0, 1)).is_err());
    assert_eq!(Header::parse(&header(1, 2, 32, 44100, 1)).unwrap_err().code, ErrorCode::UnsupportedCodec);
    assert!(Header::parse(&header(1, 2, 16, 44100, 1)[..21]).is_err());
    let mut wrong = header(1, 2, 16, 44100, 1);
    wrong[0] = b'X';
    assert!(Header::parse(&wrong).is_err());
}

#[test]
fn the_decoder_refuses_an_encrypted_stream() {
    let e = TtaDecoder::new(&stream(header(2, 2, 16, 44100, 100), 44100, 2)).err().expect("an error");
    assert_eq!(e.code, ErrorCode::UnsupportedFormat);
    assert!(e.message.contains("password"), "{}", e.message);
}

#[test]
fn zero_bits_are_silence_in_every_depth() {
    for (bits, channels) in [(8u16, 1u16), (16, 1), (16, 2), (24, 2), (16, 3)] {
        // 245 Hz makes a frame 256 samples; the coded zeros cost at most 11 bits a sample
        let mut d = TtaDecoder::new(&stream(header(1, channels, bits, 245, 256), 245, channels)).unwrap();
        let data = vec![0u8; 256 * channels as usize * 11 / 8 + 8];
        let frames = d.decode(&packet(data)).unwrap();
        let Frame::Audio(a) = &frames[0] else { panic!("audio") };
        assert_eq!(a.samples.len(), 256 * channels as usize, "{bits} bits {channels} channels");
        assert!(a.samples.iter().all(|&s| s == 0.0));
    }
}

#[test]
fn a_cut_frame_is_an_error() {
    let mut d = TtaDecoder::new(&stream(header(1, 1, 16, 245, 256), 245, 1)).unwrap();
    assert!(d.decode(&packet(vec![0u8; 8])).is_err());
    assert!(d.decode(&packet(Vec::new())).is_err());
}

#[test]
fn the_last_frame_is_the_samples_that_are_left() {
    // 300 samples: a frame of 256 and a last frame of 44, whose data ends four bytes (the CRC) after its samples
    let mut d = TtaDecoder::new(&stream(header(1, 1, 16, 245, 300), 245, 1)).unwrap();
    // coded zeros: 11 bits a sample at most; the decoder stops at 44 samples when 4 bytes are left
    let mut needed = 0usize;
    let mut k = 10;
    let mut sum = shift_16(10);
    for _ in 0..44 {
        needed += 1 + k;
        sum = sum.wrapping_sub(sum >> 4);
        if k > 0 && sum < shift_16(k) {
            k -= 1;
        }
    }
    let data = vec![0u8; needed.div_ceil(8) + 4];
    let frames = d.decode(&packet(data)).unwrap();
    let Frame::Audio(a) = &frames[0] else { panic!("audio") };
    assert_eq!(a.samples.len(), 44);
}

#[test]
fn garbage_never_panics() {
    let mut seed = 0x9E37_79B9u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for (bits, channels) in [(8u16, 1u16), (16, 2), (24, 6), (16, 16)] {
        let mut d = TtaDecoder::new(&stream(header(1, channels, bits, 8000, 100_000), 8000, channels)).unwrap();
        for len in [0usize, 4, 100, 3000, 20000] {
            let data: Vec<u8> = (0..len).map(|_| next()).collect();
            let _ = d.decode(&packet(data));
        }
    }
}
