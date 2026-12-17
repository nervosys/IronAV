//! Bit-level reading of H.264 NAL units: emulation-prevention removal and Exp-Golomb codes.

use ironav_core::{Error, Result};

/// Find the next index `p >= start` (with `p >= 2`) where `d[p - 2] == 0 && d[p - 1] == 0 && d[p] == target`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_00_target_avx2(d: &[u8], start: usize, target: u8) -> Option<usize> {
    use std::arch::x86_64::*;

    let len = d.len();
    let ptr = d.as_ptr();
    let zero = _mm256_setzero_si256();
    let vt = _mm256_set1_epi8(target as i8);
    let mut i = start.max(2);
    while i + 32 <= len {
        // SAFETY: `i >= 2` and `i + 32 <= len`.
        unsafe {
            let cur = _mm256_loadu_si256(ptr.add(i).cast());
            let eq_t = _mm256_cmpeq_epi8(cur, vt);
            let mt = _mm256_movemask_epi8(eq_t) as u32;
            if mt != 0 {
                let prev1 = _mm256_loadu_si256(ptr.add(i - 1).cast());
                let prev2 = _mm256_loadu_si256(ptr.add(i - 2).cast());
                let z1 = _mm256_cmpeq_epi8(prev1, zero);
                let z2 = _mm256_cmpeq_epi8(prev2, zero);
                let m = mt & (_mm256_movemask_epi8(_mm256_and_si256(z1, z2)) as u32);
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
            }
        }
        i += 32;
    }
    while i < len {
        if d[i] == target && d[i - 1] == 0 && d[i - 2] == 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_00_target(d: &[u8], start: usize, target: u8) -> Option<usize> {
    let mut i = start.max(2);
    #[cfg(target_arch = "x86_64")]
    if d.len().saturating_sub(i) >= 32 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above.
        return unsafe { find_00_target_avx2(d, i, target) };
    }
    while i < d.len() {
        if d[i] == target && d[i - 1] == 0 && d[i - 2] == 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// One NAL unit's payload with the 0x000003 emulation-prevention bytes taken out.
pub fn unescape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut pos = 0usize;
    let mut scan = 2usize;
    while let Some(p) = find_00_target(nal, scan, 3) {
        out.extend_from_slice(&nal[pos..p]);
        pos = p + 1;
        // Next possible `0x00 0x00 0x03` needs two new zeros after `p`.
        scan = p + 3;
    }
    out.extend_from_slice(&nal[pos..]);
    out
}

/// Splits an Annex B byte stream into NAL units (without start codes). Trailing zero bytes
/// before the next start code belong to the stream, not to the NAL unit, and are dropped.
pub fn split_annexb(d: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut scan = 2usize;
    while let Some(p) = find_00_target(d, scan, 1) {
        starts.push(p + 1);
        scan = p + 3;
    }
    let mut out = Vec::with_capacity(starts.len());
    for (n, &s) in starts.iter().enumerate() {
        let mut e = if n + 1 < starts.len() { starts[n + 1] - 3 } else { d.len() };
        while e > s && d[e - 1] == 0 {
            e -= 1;
        }
        if e > s {
            out.push(&d[s..e]);
        }
    }
    out
}

pub struct BitReader<'a> {
    d: &'a [u8],
    pos: usize,
}

#[cold]
#[inline(never)]
fn eod() -> Error {
    Error::invalid_input("H.264 data ends in the middle of a syntax element")
}

impl<'a> BitReader<'a> {
    pub fn new(d: &'a [u8]) -> Self {
        Self { d, pos: 0 }
    }

    #[inline(always)]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline(always)]
    pub fn bits_left(&self) -> usize {
        (self.d.len() * 8).saturating_sub(self.pos)
    }

    #[inline(always)]
    pub fn bit(&mut self) -> Result<u32> {
        let byte = *self.d.get(self.pos >> 3).ok_or_else(eod)?;
        let b = (byte >> (7 - (self.pos & 7))) & 1;
        self.pos += 1;
        Ok(b as u32)
    }

    #[inline(always)]
    pub fn flag(&mut self) -> Result<bool> {
        Ok(self.bit()? == 1)
    }

    #[inline(always)]
    pub fn bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.pos + n as usize > self.d.len() * 8 {
            return Err(eod());
        }
        let v = self.peek(n);
        self.pos += n as usize;
        Ok(v)
    }

    /// The next `n` bits (at most 32) without consuming them; bits past the end read as zero.
    #[inline(always)]
    pub fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let byte = self.pos >> 3;
        let bit = (self.pos & 7) as u32;
        if byte + 8 <= self.d.len() {
            // SAFETY: `byte + 8 <= self.d.len()`. `bit <= 7` and `n <= 32`, so `bit + n <= 39 <= 64`.
            let w = u64::from_be_bytes(unsafe { *(self.d.as_ptr().add(byte) as *const [u8; 8]) });
            return ((w << bit) >> (64 - n)) as u32;
        }
        self.peek_slow(n)
    }

    #[cold]
    #[inline(never)]
    fn peek_slow(&self, n: u32) -> u32 {
        let mut v = 0u32;
        for k in 0..n as usize {
            let p = self.pos + k;
            let b = self.d.get(p >> 3).map_or(0, |&byte| (byte >> (7 - (p & 7))) & 1);
            v = (v << 1) | b as u32;
        }
        v
    }

    #[inline(always)]
    pub fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    #[inline(always)]
    pub fn ue(&mut self) -> Result<u32> {
        let byte = self.pos >> 3;
        let bit = (self.pos & 7) as u32;
        if byte + 8 <= self.d.len() {
            // SAFETY: `byte + 8 <= self.d.len()`.
            let w = u64::from_be_bytes(unsafe { *(self.d.as_ptr().add(byte) as *const [u8; 8]) }) << bit;
            let lz = w.leading_zeros();
            if lz <= 27 && 2 * lz < 64 - bit {
                self.pos += (2 * lz + 1) as usize;
                if lz == 0 {
                    return Ok(0);
                }
                let suffix = ((w << (lz + 1)) >> (64 - lz)) as u32;
                return Ok((1u32 << lz) - 1 + suffix);
            }
        }
        self.ue_slow()
    }

    #[cold]
    #[inline(never)]
    fn ue_slow(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 32 {
                return Err(Error::invalid_input("H.264 Exp-Golomb code is too long"));
            }
        }
        if zeros == 32 {
            return Ok(u32::MAX);
        }
        Ok(((1u64 << zeros) - 1 + self.bits(zeros)? as u64) as u32)
    }

    #[inline(always)]
    pub fn se(&mut self) -> Result<i32> {
        let k = self.ue()? as i64;
        Ok(if k & 1 == 1 { ((k + 1) >> 1) as i32 } else { -((k >> 1) as i32) })
    }

    /// Truncated Exp-Golomb with range `max` (te(v)): one inverted bit when the range is 1.
    #[inline(always)]
    pub fn te(&mut self, max: u32) -> Result<u32> {
        if max > 1 {
            self.ue()
        } else {
            Ok(1 - self.bit()?)
        }
    }

    #[allow(dead_code)]
    pub fn byte_aligned(&self) -> bool {
        self.pos & 7 == 0
    }

    pub fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }

    /// Whether any payload remains before the trailing stop bit (more_rbsp_data()).
    pub fn more_rbsp_data(&self) -> bool {
        let mut last = self.d.len();
        while last > 0 && self.d[last - 1] == 0 {
            last -= 1;
        }
        if last == 0 {
            return false;
        }
        let b = self.d[last - 1];
        let stop = last * 8 - 1 - b.trailing_zeros() as usize;
        self.pos < stop
    }

    #[allow(dead_code)]
    pub fn data(&self) -> &'a [u8] {
        self.d
    }
}
