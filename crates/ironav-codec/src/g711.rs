//! G.711: A-law and mu-law, one byte a sample, decoded to 16-bit linear PCM through 256-entry tables
//! built as FFmpeg's `pcm_alaw` and `pcm_mulaw` decoders build them. There is no state: a packet is
//! any whole number of sample frames.

use ironav_core::{AudioFrame, CodecId, Decoder, Error, Frame, Packet, Result, StreamInfo, StreamParams};

/// The 16-bit linear value of an A-law byte.
fn alaw(a: u8) -> i16 {
    let a = a ^ 0x55;
    let t = (a & 0x0F) as i32;
    let seg = ((a & 0x70) >> 4) as u32;
    let t = if seg != 0 { (t + t + 1 + 32) << (seg + 2) } else { (t + t + 1) << 3 };
    (if a & 0x80 != 0 { t } else { -t }) as i16
}

/// The 16-bit linear value of a mu-law byte.
fn ulaw(u: u8) -> i16 {
    const BIAS: i32 = 0x84;
    let u = !u;
    let t = (((u & 0x0F) as i32) << 3) + BIAS;
    let t = t << ((u & 0x70) >> 4);
    (if u & 0x80 != 0 { BIAS - t } else { t - BIAS }) as i16
}

/// Decodes `pcm_alaw` and `pcm_mulaw` packets to interleaved samples.
pub struct G711Decoder {
    table: [i16; 256],
    sample_rate: u32,
    channels: u16,
}

impl G711Decoder {
    pub fn new(s: &StreamInfo) -> Result<Self> {
        let StreamParams::Audio { sample_rate, channels } = s.params else {
            return Err(Error::invalid_input("G.711: not an audio stream"));
        };
        if channels == 0 {
            return Err(Error::invalid_input("G.711: the stream has no channels"));
        }
        let f: fn(u8) -> i16 = match s.codec {
            CodecId::PcmAlaw => alaw,
            CodecId::PcmMulaw => ulaw,
            c => return Err(Error::invalid_input(format!("G.711 cannot decode {}", c.name()))),
        };
        let mut table = [0i16; 256];
        for (i, t) in table.iter_mut().enumerate() {
            *t = f(i as u8);
        }
        Ok(Self { table, sample_rate, channels })
    }
}

impl Decoder for G711Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let d = &packet.data;
        if !d.len().is_multiple_of(self.channels as usize) {
            return Err(Error::invalid_input(format!("G.711 packet of {} bytes is not a whole number of {}-channel frames", d.len(), self.channels)));
        }
        let samples = d.iter().map(|&b| self.table[b as usize] as f64 / 32768.0).collect();
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: self.sample_rate, channels: self.channels, pts: packet.pts, samples })])
    }

    fn reset(&mut self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        // the ends and the middle of both laws, as in ITU-T G.711
        assert_eq!(alaw(0xD5), 8);
        assert_eq!(alaw(0x55), -8);
        assert_eq!(alaw(0xAA), 32256);
        assert_eq!(alaw(0x2A), -32256);
        assert_eq!(ulaw(0xFF), 0);
        assert_eq!(ulaw(0x7F), 0);
        assert_eq!(ulaw(0x80), 32124);
        assert_eq!(ulaw(0x00), -32124);
    }

    #[test]
    fn tables_are_odd_symmetric() {
        for i in 0..128u8 {
            // A-law bytes differ in the sign bit; the magnitudes match
            assert_eq!(alaw(i ^ 0x80) as i32, -(alaw(i) as i32), "alaw {i}");
            assert_eq!(ulaw(i ^ 0x80) as i32 + ulaw(i) as i32, 0, "ulaw {i}");
        }
    }
}
