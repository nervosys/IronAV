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

/// Decode one complete FLAC frame (header through CRC-16) into reusable `i32` channel buffers
/// (valid whenever `bps <= 24`; returns `Ok(None)` if `bps > 24` so caller uses the `i64` path).
fn decode_frame_into_i32(data: &[u8], default_bps: u32, chans: &mut Vec<Vec<i32>>) -> Result<Option<(u32, Option<u32>, usize)>> {
    let h = parse_header(data).map_err(|e| match e {
        HeaderError::Incomplete => bad("truncated frame header"),
        HeaderError::Invalid(m) => bad(m),
    })?;
    if data.len() < h.len + 2 {
        return Err(bad("frame too short"));
    }
    let bps = h.bits_per_sample.map(u32::from).unwrap_or(default_bps);
    if !(4..=32).contains(&bps) {
        return Err(bad("unsupported bits per sample"));
    }
    if bps > 24 {
        return Ok(None);
    }
    let body_end = data.len() - 2;
    if crc16(&data[..body_end]) != u16::from_be_bytes([data[body_end], data[body_end + 1]]) {
        return Err(bad("frame CRC-16 mismatch (corrupt data)"));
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
        decode_subframe_into_i32(&mut br, n, bps + side as u32, out)?;
    }
    match h.assignment {
        Assignment::Independent(_) => {}
        Assignment::LeftSide => {
            let (left, right) = chans.split_at_mut(1);
            for (l, r) in left[0].iter().zip(&mut right[0]) {
                *r = l.wrapping_sub(*r);
            }
        }
        Assignment::SideRight => {
            let (left, right) = chans.split_at_mut(1);
            for (l, r) in left[0].iter_mut().zip(&right[0]) {
                *l = l.wrapping_add(*r);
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
    Ok(Some((bps, h.sample_rate, n)))
}

/// Decode one complete FLAC frame (header through CRC-16) into reusable `i64` channel buffers.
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

fn decode_subframe_into_i32(br: &mut BitReader, n: usize, bps: u32, out: &mut [i32]) -> Result<()> {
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
            let v = br.read_signed(eff)? as i32;
            out.fill(v);
        }
        1 => {
            for s in out.iter_mut() {
                *s = br.read_signed(eff)? as i32;
            }
        }
        8..=12 => {
            let order = (kind - 8) as usize;
            if order > n {
                return Err(bad("predictor order exceeds block size"));
            }
            for s in out.iter_mut().take(order) {
                *s = br.read_signed(eff)? as i32;
            }
            read_residual_i32(br, n, order, out)?;
            restore_fixed_i32(out, order);
        }
        32..=63 => {
            let order = (kind - 31) as usize;
            if order > n {
                return Err(bad("predictor order exceeds block size"));
            }
            for s in out.iter_mut().take(order) {
                *s = br.read_signed(eff)? as i32;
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
            read_residual_i32(br, n, order, out)?;
            restore_lpc_i32(out, &coefs[..order], shift as u32);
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

/// Unrolled LPC restoration over `i32` samples with `i64` accumulation; splits `coefs[0] * s[0]`
/// out last so all older taps compute off the loop-carried dependency chain.
fn restore_lpc_i32(out: &mut [i32], coefs: &[i64], shift: u32) {
    let n = out.len();
    let order = coefs.len();
    macro_rules! lpc_order {
        ($ord:expr, [$($j:expr),*]) => {{
            let mut c = [0i64; $ord];
            c.copy_from_slice(&coefs[..$ord]);
            let mut s = [0i64; $ord];
            for k in 0..$ord {
                s[k] = out[$ord - 1 - k] as i64;
            }
            let c0 = c[0];
            for v in &mut out[$ord..n] {
                #[allow(unused_mut)]
                let mut partial = 0i64;
                $(partial += c[$j] * s[$j];)*
                let cur = *v as i64 + ((partial + c0 * s[0]) >> shift);
                *v = cur as i32;
                for k in (1..$ord).rev() {
                    s[k] = s[k - 1];
                }
                s[0] = cur;
            }
        }};
    }
    match order {
        1 => lpc_order!(1, []),
        2 => lpc_order!(2, [1]),
        3 => lpc_order!(3, [1, 2]),
        4 => lpc_order!(4, [1, 2, 3]),
        5 => lpc_order!(5, [1, 2, 3, 4]),
        6 => lpc_order!(6, [1, 2, 3, 4, 5]),
        7 => lpc_order!(7, [1, 2, 3, 4, 5, 6]),
        8 => lpc_order!(8, [1, 2, 3, 4, 5, 6, 7]),
        9 => lpc_order!(9, [1, 2, 3, 4, 5, 6, 7, 8]),
        10 => lpc_order!(10, [1, 2, 3, 4, 5, 6, 7, 8, 9]),
        11 => lpc_order!(11, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        12 => lpc_order!(12, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        _ => {
            for i in order..n {
                let mut sum = 0i64;
                for (j, &c) in coefs.iter().enumerate() {
                    sum += c * out[i - 1 - j] as i64;
                }
                out[i] = (out[i] as i64 + (sum >> shift)) as i32;
            }
        }
    }
}

/// Unrolled LPC restoration for common orders 1..=12, splitting `coefs[0] * s[0]` last.
fn restore_lpc(out: &mut [i64], coefs: &[i64], shift: u32) {
    let n = out.len();
    let order = coefs.len();
    macro_rules! lpc_order {
        ($ord:expr, [$($j:expr),*]) => {{
            let mut c = [0i64; $ord];
            c.copy_from_slice(&coefs[..$ord]);
            let mut s = [0i64; $ord];
            for k in 0..$ord {
                s[k] = out[$ord - 1 - k];
            }
            let c0 = c[0];
            for v in &mut out[$ord..n] {
                #[allow(unused_mut)]
                let mut partial = 0i64;
                $(partial += c[$j] * s[$j];)*
                let cur = *v + ((partial + c0 * s[0]) >> shift);
                *v = cur;
                for k in (1..$ord).rev() {
                    s[k] = s[k - 1];
                }
                s[0] = cur;
            }
        }};
    }
    match order {
        1 => lpc_order!(1, []),
        2 => lpc_order!(2, [1]),
        3 => lpc_order!(3, [1, 2]),
        4 => lpc_order!(4, [1, 2, 3]),
        5 => lpc_order!(5, [1, 2, 3, 4]),
        6 => lpc_order!(6, [1, 2, 3, 4, 5]),
        7 => lpc_order!(7, [1, 2, 3, 4, 5, 6]),
        8 => lpc_order!(8, [1, 2, 3, 4, 5, 6, 7]),
        9 => lpc_order!(9, [1, 2, 3, 4, 5, 6, 7, 8]),
        10 => lpc_order!(10, [1, 2, 3, 4, 5, 6, 7, 8, 9]),
        11 => lpc_order!(11, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        12 => lpc_order!(12, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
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

fn read_residual_i32(br: &mut BitReader, n: usize, order: usize, out: &mut [i32]) -> Result<()> {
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
                *dst = br.read_signed(bits)? as i32;
            }
        } else {
            br.read_rice_partition_i32(k, &mut out[idx..idx + count])?;
        }
        idx += count;
    }
    Ok(())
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
            br.read_rice_partition_i64(k, &mut out[idx..idx + count])?;
        }
        idx += count;
    }
    Ok(())
}

fn restore_fixed_i32(out: &mut [i32], order: usize) {
    let n = out.len();
    match order {
        0 => {}
        1 => (1..n).for_each(|i| out[i] = out[i].wrapping_add(out[i - 1])),
        2 => (2..n).for_each(|i| out[i] = out[i].wrapping_add(2i32.wrapping_mul(out[i - 1]).wrapping_sub(out[i - 2]))),
        3 => (3..n).for_each(|i| out[i] = out[i].wrapping_add(3i32.wrapping_mul(out[i - 1]).wrapping_sub(3i32.wrapping_mul(out[i - 2])).wrapping_add(out[i - 3]))),
        _ => (4..n).for_each(|i| {
            out[i] = out[i].wrapping_add(
                4i32.wrapping_mul(out[i - 1])
                    .wrapping_sub(6i32.wrapping_mul(out[i - 2]))
                    .wrapping_add(4i32.wrapping_mul(out[i - 3]))
                    .wrapping_sub(out[i - 4]),
            )
        }),
    }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_stereo_s16_avx2(left: &[i32], right: &[i32], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = left.len();
    let lp = left.as_ptr();
    let rp = right.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and `dst.len() == n * 4`.
        unsafe {
            let l = _mm256_loadu_si256(lp.add(i).cast());
            let r = _mm256_loadu_si256(rp.add(i).cast());
            let lo = _mm256_unpacklo_epi32(l, r);
            let hi = _mm256_unpackhi_epi32(l, r);
            let packed = _mm256_packs_epi32(lo, hi);
            _mm256_storeu_si256(dp.add(i * 4).cast(), packed);
        }
        i += 8;
    }
    while i < n {
        let l = (left[i] as i16).to_le_bytes();
        let r = (right[i] as i16).to_le_bytes();
        dst[i * 4] = l[0];
        dst[i * 4 + 1] = l[1];
        dst[i * 4 + 2] = r[0];
        dst[i * 4 + 3] = r[1];
        i += 1;
    }
}

fn pack_pcm_s16_le(chans: &[Vec<i32>], n: usize, bps: u32) -> Vec<u8> {
    let nch = chans.len();
    let mut out = vec![0u8; n * nch * 2];
    if bps == 16 {
        if nch == 2 {
            #[cfg(target_arch = "x86_64")]
            if n >= 8 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked above; `out.len() == n * 4`.
                unsafe { pack_stereo_s16_avx2(&chans[0][..n], &chans[1][..n], &mut out) };
                return out;
            }
            for i in 0..n {
                let l = (chans[0][i] as i16).to_le_bytes();
                let r = (chans[1][i] as i16).to_le_bytes();
                out[i * 4] = l[0];
                out[i * 4 + 1] = l[1];
                out[i * 4 + 2] = r[0];
                out[i * 4 + 3] = r[1];
            }
            return out;
        }
        let mut p = 0;
        for i in 0..n {
            for ch in chans {
                let b = (ch[i] as i16).to_le_bytes();
                out[p] = b[0];
                out[p + 1] = b[1];
                p += 2;
            }
        }
        return out;
    }
    // Generic bit depth scaling matching `i64 -> f64 * (1/(1<<(bps-1))) -> PcmS16Le`.
    let scale = 32768.0 / (1u64 << (bps - 1)) as f64;
    let mut p = 0;
    for i in 0..n {
        for ch in chans {
            let v = (ch[i] as f64 * scale).round().clamp(-32768.0, 32767.0) as i16;
            let b = v.to_le_bytes();
            out[p] = b[0];
            out[p + 1] = b[1];
            p += 2;
        }
    }
    out
}

/// Decode a batch of FLAC packets directly to interleaved 16-bit little-endian PCM packets in
/// parallel across the persistent codec thread pool (zero intermediate `f64` allocations).
pub fn decode_batch_to_pcm_s16_le(packets: &[Packet], default_bps: u32, expected_channels: u16) -> Result<Vec<Packet>> {
    use std::sync::Mutex;
    if packets.is_empty() {
        return Ok(Vec::new());
    }
    let decode_one = |pkt: &Packet| -> Result<Packet> {
        std::thread_local! {
            static CHANS: std::cell::RefCell<Vec<Vec<i32>>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        CHANS.with(|cell| {
            let mut chans = cell.borrow_mut();
            if let Some((bps, _sr, n)) = decode_frame_into_i32(&pkt.data, default_bps, &mut chans)? {
                if chans.len() != expected_channels as usize {
                    return Err(bad("frame channel count differs from the stream's"));
                }
                let data = pack_pcm_s16_le(&chans, n, bps);
                return Ok(Packet { stream: 0, pts: pkt.pts, duration: n as i64, data });
            }
            // Rare >24-bit FLAC fallback
            let mut chans64 = Vec::new();
            let (bps, _sr, n) = decode_frame_into(&pkt.data, default_bps, &mut chans64)?;
            if chans64.len() != expected_channels as usize {
                return Err(bad("frame channel count differs from the stream's"));
            }
            let scale = 32768.0 / (1u64 << (bps - 1)) as f64;
            let mut data = Vec::with_capacity(n * chans64.len() * 2);
            for i in 0..n {
                for ch in &chans64 {
                    let v = (ch[i] as f64 * scale).round().clamp(-32768.0, 32767.0) as i16;
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            Ok(Packet { stream: 0, pts: pkt.pts, duration: n as i64, data })
        })
    };

    if packets.len() == 1 || crate::pool::threads() <= 1 {
        return packets.iter().map(decode_one).collect();
    }
    let results: Vec<Mutex<Option<Result<Packet>>>> = (0..packets.len()).map(|_| Mutex::new(None)).collect();
    crate::pool::run(packets.len(), |i| {
        let r = decode_one(&packets[i]);
        *results[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(r);
    });
    let mut out = Vec::with_capacity(packets.len());
    for slot in results {
        out.push(slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner).expect("decoded")?);
    }
    Ok(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stereo_i32_to_f64_avx2(left: &[i32], right: &[i32], scale: f64, out: &mut Vec<f64>) {
    use std::arch::x86_64::*;
    let n = left.len();
    out.clear();
    out.reserve(n * 2);
    let lp = left.as_ptr();
    let rp = right.as_ptr();
    let dp = out.as_mut_ptr();
    let vscale = _mm256_set1_pd(scale);
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and `out.capacity() >= n * 2`.
        unsafe {
            let l4 = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_loadu_si128(lp.add(i).cast())), vscale);
            let r4 = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_loadu_si128(rp.add(i).cast())), vscale);
            // Interleave [L0,R0,L1,R1] and [L2,R2,L3,R3]
            let lo = _mm256_unpacklo_pd(l4, r4); // [L0, R0 | L2, R2]
            let hi = _mm256_unpackhi_pd(l4, r4); // [L1, R1 | L3, R3]
            let out0 = _mm256_permute2f128_pd::<0x20>(lo, hi); // [L0, R0, L1, R1]
            let out1 = _mm256_permute2f128_pd::<0x31>(lo, hi); // [L2, R2, L3, R3]
            _mm256_storeu_pd(dp.add(i * 2), out0);
            _mm256_storeu_pd(dp.add(i * 2 + 4), out1);
        }
        i += 4;
    }
    // SAFETY: `i * 2` elements were initialized above.
    unsafe { out.set_len(i * 2) };
    while i < n {
        out.push(left[i] as f64 * scale);
        out.push(right[i] as f64 * scale);
        i += 1;
    }
}

/// Packet-level decoder: each packet is exactly one FLAC frame.
pub struct FlacDecoder {
    sample_rate: u32,
    channels: u16,
    default_bps: u32,
    chans32: Vec<Vec<i32>>,
    chans64: Vec<Vec<i64>>,
    pool: Vec<Vec<f64>>,
}

impl FlacDecoder {
    pub fn new(sample_rate: u32, channels: u16, bits: Option<u8>) -> Self {
        Self {
            sample_rate,
            channels,
            default_bps: bits.unwrap_or(16) as u32,
            chans32: Vec::new(),
            chans64: Vec::new(),
            pool: Vec::new(),
        }
    }
}

impl Decoder for FlacDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        if let Some((bps, sr, n)) = decode_frame_into_i32(&packet.data, self.default_bps, &mut self.chans32)? {
            let nch = self.chans32.len();
            if nch != self.channels as usize {
                return Err(bad("frame channel count differs from the stream's"));
            }
            let scale = 1.0 / (1u64 << (bps - 1)) as f64;
            let mut samples = self.pool.pop().unwrap_or_else(|| Vec::with_capacity(n * nch));
            samples.clear();
            if nch == 2 {
                #[cfg(target_arch = "x86_64")]
                if n >= 4 && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { stereo_i32_to_f64_avx2(&self.chans32[0][..n], &self.chans32[1][..n], scale, &mut samples) };
                } else {
                    samples.reserve(n * 2);
                    for (&a, &b) in self.chans32[0][..n].iter().zip(&self.chans32[1][..n]) {
                        samples.push(a as f64 * scale);
                        samples.push(b as f64 * scale);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    samples.reserve(n * 2);
                    for (&a, &b) in self.chans32[0][..n].iter().zip(&self.chans32[1][..n]) {
                        samples.push(a as f64 * scale);
                        samples.push(b as f64 * scale);
                    }
                }
            } else if nch == 1 {
                samples.reserve(n);
                for &a in &self.chans32[0][..n] {
                    samples.push(a as f64 * scale);
                }
            } else {
                samples.reserve(n * nch);
                for i in 0..n {
                    for ch in &self.chans32 {
                        samples.push(ch[i] as f64 * scale);
                    }
                }
            }
            return Ok(vec![Frame::Audio(AudioFrame { sample_rate: sr.unwrap_or(self.sample_rate), channels: self.channels, pts: packet.pts, samples })]);
        }

        let (bps, sr, n) = decode_frame_into(&packet.data, self.default_bps, &mut self.chans64)?;
        let nch = self.chans64.len();
        if nch != self.channels as usize {
            return Err(bad("frame channel count differs from the stream's"));
        }
        let scale = 1.0 / (1u64 << (bps - 1)) as f64;
        let mut samples = self.pool.pop().unwrap_or_else(|| Vec::with_capacity(n * nch));
        samples.clear();
        samples.reserve(n * nch);
        if nch == 2 {
            let (l, r) = (&self.chans64[0][..n], &self.chans64[1][..n]);
            for (&a, &b) in l.iter().zip(r) {
                samples.push(a as f64 * scale);
                samples.push(b as f64 * scale);
            }
        } else if nch == 1 {
            for &a in &self.chans64[0][..n] {
                samples.push(a as f64 * scale);
            }
        } else {
            for i in 0..n {
                for ch in &self.chans64 {
                    samples.push(ch[i] as f64 * scale);
                }
            }
        }
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: sr.unwrap_or(self.sample_rate), channels: self.channels, pts: packet.pts, samples })])
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Audio(a) = frame {
            if self.pool.len() < 8 {
                self.pool.push(a.samples);
            }
        }
    }
}
