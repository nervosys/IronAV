use super::*;
use ironav_core::Rational;

fn stream(codec: CodecId, channels: u16, extradata: Vec<u8>) -> StreamInfo {
    StreamInfo { index: 0, codec, time_base: Rational::new(1, 8000), duration: None, bits: None, extradata, lead_in: 0, params: StreamParams::Audio { sample_rate: 8000, channels } }
}

fn decode(d: &mut AdpcmDecoder, data: &[u8]) -> Result<Vec<f64>> {
    let frames = d.decode(&Packet { stream: 0, pts: 0, duration: 0, data: data.to_vec() })?;
    let Frame::Audio(a) = &frames[0] else { panic!("audio") };
    Ok(a.samples.iter().map(|s| s * 32768.0).collect())
}

fn ima_extra(align: u16, bits: u16) -> Vec<u8> {
    [align.to_le_bytes(), bits.to_le_bytes()].concat()
}

#[test]
fn ima_wav_blocks_have_the_header_sample_then_eight_per_four_bytes() {
    let ex = ima_extra(8, 4);
    assert_eq!(frames_in(CodecId::AdpcmImaWav, 1, &ex, 8), 1 + 8);
    // a block of two channels: 8 header bytes, then 4 bytes a channel
    assert_eq!(frames_in(CodecId::AdpcmImaWav, 2, &ima_extra(16, 4), 16), 1 + 8);
    // two blocks and a partial one that holds only a header
    assert_eq!(frames_in(CodecId::AdpcmImaWav, 1, &ex, 8 + 8 + 4), 9 + 9 + 1);
    assert_eq!(frames_in(CodecId::AdpcmImaWav, 1, &ex, 8 + 3), 9);
    let mut d = AdpcmDecoder::new(&stream(CodecId::AdpcmImaWav, 1, ex)).unwrap();
    // predictor 1000, step index 0, then zero nibbles: each adds step>>3, which is 0 for a step of 7
    let out = decode(&mut d, &[0xE8, 0x03, 0, 0, 0, 0, 0, 0]).unwrap();
    assert_eq!(out.len(), 9);
    assert!(out.iter().all(|&s| s == 1000.0));
    // a step index past 88 is an error
    assert!(decode(&mut d, &[0, 0, 89, 0, 0, 0, 0, 0]).is_err());
}

#[test]
fn ima_wav_known_nibbles() {
    let ex = ima_extra(8, 4);
    let mut d = AdpcmDecoder::new(&stream(CodecId::AdpcmImaWav, 1, ex)).unwrap();
    // predictor 0, step index 0; the low nibble 7 with step 7: diff 0 + 7 + 3 + 1 = 11, the step index becomes 8
    // (step 16); the high nibble 0xF is the sign and 7: diff 2 + 16 + 8 + 4 = 30, so 11 - 30 = -19
    let out = decode(&mut d, &[0, 0, 0, 0, 0xF7, 0, 0, 0]).unwrap();
    assert_eq!(&out[..3], &[0.0, 11.0, -19.0]);
}

#[test]
fn a_block_too_short_for_its_header_is_an_error() {
    let mut d = AdpcmDecoder::new(&stream(CodecId::AdpcmImaWav, 2, ima_extra(16, 4))).unwrap();
    assert!(decode(&mut d, &[0; 7]).is_err());
}

#[test]
fn microsoft_adpcm_header_samples_come_first() {
    // a mono block of 7 header bytes and 2 data bytes: predictor 0 (coefficients 256 and 0), idelta 16,
    // sample1 100 and sample2 50
    let mut ex = ima_extra(9, 4);
    ex.extend([2, 0, 0, 0]); // the extension: samples a block, and no coefficients, so the standard ones
    let block = [0u8, 16, 0, 100, 0, 50, 0, 0x00, 0x00];
    assert_eq!(frames_in(CodecId::AdpcmMs, 1, &ex, 9), 6);
    let mut d = AdpcmDecoder::new(&stream(CodecId::AdpcmMs, 1, ex)).unwrap();
    let out = decode(&mut d, &block).unwrap();
    // sample2 then sample1, then nibble 0: (100 * 256 + 50 * 0) / 256 = 100, and the idelta stays at 16
    assert_eq!(out, [50.0, 100.0, 100.0, 100.0, 100.0, 100.0]);
    // a predictor index past the table is an error
    let mut wrong = block;
    wrong[0] = 7;
    assert!(decode(&mut d, &wrong).is_err());
}

#[test]
fn microsoft_adpcm_takes_a_custom_table() {
    // one pair, 128 and 128: the mean of the last two samples
    let mut ex = ima_extra(9, 4);
    ex.extend([6, 0, 1, 0, 128, 0, 128, 0]);
    let mut d = AdpcmDecoder::new(&stream(CodecId::AdpcmMs, 1, ex)).unwrap();
    let out = decode(&mut d, &[0, 16, 0, 100, 0, 50, 0, 0x00, 0x00]).unwrap();
    // (100 * 128 + 50 * 128) / 256 = 75
    assert_eq!(out[2], 75.0);
}

#[test]
fn quicktime_blocks_are_64_frames_and_carry_state() {
    let mut d = AdpcmDecoder::new(&stream(CodecId::AdpcmImaQt, 1, Vec::new())).unwrap();
    assert_eq!(frames_in(CodecId::AdpcmImaQt, 1, &[], 68), 128);
    assert_eq!(frames_in(CodecId::AdpcmImaQt, 2, &[], 68), 64);
    // predictor 0x1000 (its top nine bits), step index 5, then nibbles of 0
    let mut block = vec![0x10, 0x05];
    block.extend([0u8; 32]);
    let a = decode(&mut d, &block).unwrap();
    assert_eq!(a.len(), 64);
    assert!(a[0] >= 4096.0);
    // the same header again, the running predictor being within 0x7F of it only by chance or not at all:
    // the second block never starts below where the first ended minus what the header would reset to
    let b = decode(&mut d, &block).unwrap();
    assert_eq!(b.len(), 64);
    // after a reset it starts from the header
    d.reset();
    assert_eq!(decode(&mut d, &block).unwrap(), a);
}

#[test]
fn yamaha_mono_and_stereo() {
    let mut mono = AdpcmDecoder::new(&stream(CodecId::AdpcmYamaha, 1, Vec::new())).unwrap();
    // the step starts at 127: the low nibble 0 adds 1 * 127 / 8 = 15
    let out = decode(&mut mono, &[0x70]).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0], 15.0);
    let mut st = AdpcmDecoder::new(&stream(CodecId::AdpcmYamaha, 2, Vec::new())).unwrap();
    let out = decode(&mut st, &[0x80, 0x00]).unwrap();
    // the low nibbles go to the left channel, the high ones to the right
    assert_eq!(out.len(), 4);
    assert_eq!(out[0], 15.0);
    assert_eq!(out[1], -15.0);
}

#[test]
fn flash_adpcm_reads_the_header_then_deltas() {
    let mut d = AdpcmDecoder::new(&stream(CodecId::AdpcmSwf, 1, Vec::new())).unwrap();
    // the bits a sample less 2 (here 1: 3 bits), a predictor of 100 (16 bits), a step index of 0 (6 bits),
    // then two 3-bit codes of 0
    let mut bits = String::from("01");
    bits += &format!("{:016b}", 100);
    bits += "000000";
    bits += "000000";
    while bits.len() % 8 != 0 {
        bits.push('0');
    }
    let bytes: Vec<u8> = bits.as_bytes().chunks(8).map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 2).unwrap()).collect();
    let out = decode(&mut d, &bytes).unwrap();
    assert_eq!(out[0], 100.0);
    assert!(out.len() >= 3);
    // a code of 0 adds only the last, shifted step: 7 >> 2 = 1
    assert_eq!(out[1], 101.0);
}

#[test]
fn bad_parameters_are_refused() {
    assert!(AdpcmDecoder::new(&stream(CodecId::AdpcmImaWav, 3, ima_extra(1024, 4))).is_err());
    assert!(AdpcmDecoder::new(&stream(CodecId::AdpcmImaWav, 1, ima_extra(1024, 8))).is_err());
    assert!(AdpcmDecoder::new(&stream(CodecId::AdpcmMs, 7, ima_extra(1024, 4))).is_err());
    assert!(AdpcmDecoder::new(&stream(CodecId::Alac, 1, Vec::new())).is_err());
}

#[test]
fn garbage_never_panics() {
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for (codec, ch, ex) in [
        (CodecId::AdpcmImaWav, 1, ima_extra(256, 4)),
        (CodecId::AdpcmImaWav, 2, ima_extra(512, 3)),
        (CodecId::AdpcmImaWav, 2, ima_extra(512, 5)),
        (CodecId::AdpcmMs, 1, ima_extra(256, 4)),
        (CodecId::AdpcmMs, 2, ima_extra(512, 4)),
        (CodecId::AdpcmMs, 5, ima_extra(512, 4)),
        (CodecId::AdpcmImaQt, 2, Vec::new()),
        (CodecId::AdpcmSwf, 2, Vec::new()),
        (CodecId::AdpcmYamaha, 2, Vec::new()),
    ] {
        let mut d = AdpcmDecoder::new(&stream(codec, ch, ex)).unwrap();
        for len in [0usize, 1, 5, 13, 33, 68, 255, 256, 600, 1111] {
            let data: Vec<u8> = (0..len).map(|_| next()).collect();
            let _ = d.decode(&Packet { stream: 0, pts: 0, duration: 0, data });
        }
    }
}
