use super::bits::BitReader;
use super::crc::crc16;
use super::header::{parse_header, Assignment, HeaderError};
use ironav_core::{AudioFrame, Decoder, Error, Frame, Packet, Result};

fn bad(msg: &str) -> Error {
    Error::invalid_input(format!("FLAC: {msg}"))
}

/// One decoded frame: per-channel integer samples at `bits_per_sample`.
pub struct Decoded {
    pub channels: Vec<Vec<i64>>,
    pub bits_per_sample: u32,
    pub sample_rate: Option<u32>,
}

/// Decode one complete FLAC frame (header through CRC-16) into reusable channel buffers.
fn decode_frame_into(data: &[u8], default_bps: u32, chans: &mut Vec<Vec<i64>>) -> Result<(u32, Option<u32>, usize)> {
    let h = parse_header(data).map_err(|e| match e {
        HeaderError::Incomplete => bad("truncated frame header"),
        HeaderError::Invalid(m) => bad(m),
    })?;
    if data.len() < h.len + 2 {
        return Err(bad("frame too short"));
    }
    let body_end = data.len() - 2;
    if crc16(&data[..body_end]) != u16::from_be_bytes([data[body_end], data[body_end + 1]]) {
        return Err(bad("frame CRC-16 mismatch (corrupt data)"));
    }
    let bps = h.bits_per_sample.map(u32::from).unwrap_or(default_bps);
    if !(4..=32).contains(&bps) {
        return Err(bad("unsupported bits per sample"));
    }
    let n = h.block_size as usize;
    let mut br = BitReader::new(&data[h.len..body_end]);
    let nch = h.assignment.channels();
    if chans.len() < nch {
        chans.resize_with(nch, || Vec::with_capacity(n));
    } else {
        chans.truncate(nch);
    }
    for (ch, out) in chans.iter_mut().enumerate() {
        let side = match h.assignment {
            Assignment::LeftSide => ch == 1,
            Assignment::SideRight => ch == 0,
            Assignment::MidSide => ch == 1,
            Assignment::Independent(_) => false,
        };
        out.resize(n, 0);
        decode_subframe_into(&mut br, n, bps + side as u32, out)?;
    }
    match h.assignment {
        Assignment::Independent(_) => {}
        Assignment::LeftSide => {
            let (left, right) = chans.split_at_mut(1);
            for (l, r) in left[0].iter().zip(&mut right[0]) {
                *r = *l - *r;
            }
        }
        Assignment::SideRight => {
            let (left, right) = chans.split_at_mut(1);
            for (l, r) in left[0].iter_mut().zip(&right[0]) {
                *l += *r;
            }
        }
        Assignment::MidSide => {
            let (left, right) = chans.split_at_mut(1);
            for (l, r) in left[0].iter_mut().zip(&mut right[0]) {
                let side = *r;
                let mid = (*l << 1) | (side & 1);
                *l = (mid + side) >> 1;
                *r = (mid - side) >> 1;
            }
        }
    }
    Ok((bps, h.sample_rate, n))
}

/// Decode one complete FLAC frame (header through CRC-16). `default_bps` is STREAMINFO's depth,
/// used when the frame header defers to it.
pub fn decode_frame(data: &[u8], default_bps: u32) -> Result<Decoded> {
    let mut chans = Vec::new();
    let (bps, sample_rate, _) = decode_frame_into(data, default_bps, &mut chans)?;
    Ok(Decoded { channels: chans, bits_per_sample: bps, sample_rate })
}

fn decode_subframe_into(br: &mut BitReader, n: usize, bps: u32, out: &mut [i64]) -> Result<()> {
    if br.read(1)? != 0 {
        return Err(bad("subframe padding bit set"));
    }
    let kind = br.read(6)?;
    let wasted = if br.read(1)? == 1 { br.read_unary()? + 1 } else { 0 };
    if wasted >= bps {
        return Err(bad("wasted bits exceed sample size"));
    }
    let eff = bps - wasted;
    match kind {
        0 => {
            let v = br.read_signed(eff)?;
            out.fill(v);
        }
        1 => {
            for s in out.iter_mut() {
                *s = br.read_signed(eff)?;
            }
        }
        8..=12 => {
            let order = (kind - 8) as usize;
            if order > n {
                return Err(bad("predictor order exceeds block size"));
            }
            for s in out.iter_mut().take(order) {
                *s = br.read_signed(eff)?;
            }
            read_residual(br, n, order, out)?;
            restore_fixed(out, order);
        }
        32..=63 => {
            let order = (kind - 31) as usize;
            if order > n {
                return Err(bad("predictor order exceeds block size"));
            }
            for s in out.iter_mut().take(order) {
                *s = br.read_signed(eff)?;
            }
            let precision = br.read(4)? + 1;
            if precision == 16 {
                return Err(bad("invalid LPC precision"));
            }
            let shift = br.read_signed(5)?;
            if shift < 0 {
                return Err(bad("negative LPC shift"));
            }
            let mut coefs = [0i64; 32];
            for c in coefs.iter_mut().take(order) {
                *c = br.read_signed(precision)?;
            }
            read_residual(br, n, order, out)?;
            restore_lpc(out, &coefs[..order], shift as u32);
        }
        _ => return Err(bad("reserved subframe type")),
    }
    if wasted > 0 {
        for s in out.iter_mut() {
            *s <<= wasted;
        }
    }
    Ok(())
}

/// Unrolled LPC restoration for common orders 1..=12, keeping coefficients and history in registers.
fn restore_lpc(out: &mut [i64], coefs: &[i64], shift: u32) {
    let n = out.len();
    let order = coefs.len();
    macro_rules! lpc_order {
        ($ord:expr, [$($j:expr),*]) => {{
            let mut s = [0i64; $ord];
            for k in 0..$ord {
                s[k] = out[$ord - 1 - k];
            }
            for v in &mut out[$ord..n] {
                let mut sum = 0i64;
                $(sum += coefs[$j] * s[$j];)*
                let cur = *v + (sum >> shift);
                *v = cur;
                for k in (1..$ord).rev() {
                    s[k] = s[k - 1];
                }
                s[0] = cur;
            }
        }};
    }
    match order {
        1 => lpc_order!(1, [0]),
        2 => lpc_order!(2, [0, 1]),
        3 => lpc_order!(3, [0, 1, 2]),
        4 => lpc_order!(4, [0, 1, 2, 3]),
        5 => lpc_order!(5, [0, 1, 2, 3, 4]),
        6 => lpc_order!(6, [0, 1, 2, 3, 4, 5]),
        7 => lpc_order!(7, [0, 1, 2, 3, 4, 5, 6]),
        8 => lpc_order!(8, [0, 1, 2, 3, 4, 5, 6, 7]),
        9 => lpc_order!(9, [0, 1, 2, 3, 4, 5, 6, 7, 8]),
        10 => lpc_order!(10, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        11 => lpc_order!(11, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        12 => lpc_order!(12, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        _ => {
            for i in order..n {
                let mut sum = 0i64;
                for (j, &c) in coefs.iter().enumerate() {
                    sum += c * out[i - 1 - j];
                }
                out[i] += sum >> shift;
            }
        }
    }
}

fn read_residual(br: &mut BitReader, n: usize, order: usize, out: &mut [i64]) -> Result<()> {
    let method = br.read(2)?;
    if method > 1 {
        return Err(bad("reserved residual coding method"));
    }
    let param_bits = 4 + method;
    let escape = (1u32 << param_bits) - 1;
    let porder = br.read(4)?;
    let parts = 1usize << porder;
    if !n.is_multiple_of(parts) || (n >> porder) < order {
        return Err(bad("invalid residual partition order"));
    }
    let psize = n >> porder;
    let mut idx = order;
    for p in 0..parts {
        let count = if p == 0 { psize - order } else { psize };
        let k = br.read(param_bits)?;
        if k == escape {
            let bits = br.read(5)?;
            for dst in &mut out[idx..idx + count] {
                *dst = br.read_signed(bits)?;
            }
        } else {
            for dst in &mut out[idx..idx + count] {
                *dst = br.read_rice_signed(k)?;
            }
        }
        idx += count;
    }
    Ok(())
}

fn restore_fixed(out: &mut [i64], order: usize) {
    let n = out.len();
    match order {
        0 => {}
        1 => (1..n).for_each(|i| out[i] += out[i - 1]),
        2 => (2..n).for_each(|i| out[i] += 2 * out[i - 1] - out[i - 2]),
        3 => (3..n).for_each(|i| out[i] += 3 * out[i - 1] - 3 * out[i - 2] + out[i - 3]),
        _ => (4..n).for_each(|i| out[i] += 4 * out[i - 1] - 6 * out[i - 2] + 4 * out[i - 3] - out[i - 4]),
    }
}

/// Packet-level decoder: each packet is exactly one FLAC frame.
pub struct FlacDecoder {
    sample_rate: u32,
    channels: u16,
    default_bps: u32,
    chans: Vec<Vec<i64>>,
}

impl FlacDecoder {
    pub fn new(sample_rate: u32, channels: u16, bits: Option<u8>) -> Self {
        Self { sample_rate, channels, default_bps: bits.unwrap_or(16) as u32, chans: Vec::new() }
    }
}

impl Decoder for FlacDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let (bps, sr, n) = decode_frame_into(&packet.data, self.default_bps, &mut self.chans)?;
        let nch = self.chans.len();
        if nch != self.channels as usize {
            return Err(bad("frame channel count differs from the stream's"));
        }
        let scale = 1.0 / (1u64 << (bps - 1)) as f64;
        let mut samples = Vec::with_capacity(n * nch);
        if nch == 2 {
            let (l, r) = (&self.chans[0][..n], &self.chans[1][..n]);
            for (&a, &b) in l.iter().zip(r) {
                samples.push(a as f64 * scale);
                samples.push(b as f64 * scale);
            }
        } else if nch == 1 {
            for &a in &self.chans[0][..n] {
                samples.push(a as f64 * scale);
            }
        } else {
            for i in 0..n {
                for ch in &self.chans {
                    samples.push(ch[i] as f64 * scale);
                }
            }
        }
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: sr.unwrap_or(self.sample_rate), channels: self.channels, pts: packet.pts, samples })])
    }
}
