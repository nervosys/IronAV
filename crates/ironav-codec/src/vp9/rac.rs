//! The VP8/VP9 boolean (range) decoder.

use std::sync::Arc;

pub struct Rac {
    buf: Arc<[u8]>,
    pos: usize,
    end: usize,
    value: u64,
    count: i32,
    range: u32,
}

const LOTS_OF_BITS: i32 = 0x4000_0000;

/// Renormalization left-shift count for `range` in `1..=255` (`7 - floor(log2(range))`).
const NORM_SHIFT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut r = 1usize;
    while r < 256 {
        t[r] = (r as u32).leading_zeros() as u8 - 24;
        r += 1;
    }
    t
};

impl Rac {
    /// Starts decoding `buf`; the caller reads the marker bit.
    pub fn new(buf: &[u8]) -> Option<Self> {
        if buf.is_empty() {
            return None;
        }
        Self::from_arc(Arc::from(buf), 0, buf.len())
    }

    /// Starts decoding `buf[start..end]` without copying tile bytes.
    pub fn from_arc(buf: Arc<[u8]>, start: usize, end: usize) -> Option<Self> {
        if start >= end || end > buf.len() {
            return None;
        }
        let mut r = Rac { buf, pos: start, end, value: 0, count: -8, range: 255 };
        r.fill();
        Some(r)
    }

    #[cold]
    #[inline(never)]
    fn fill(&mut self) {
        let mut shift = 64 - 8 - (self.count + 8);
        if self.pos + 8 <= self.end && shift >= 48 {
            let raw = u64::from_be_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
            if shift == 56 {
                self.value |= raw;
                self.pos += 8;
                self.count += 64;
            } else {
                self.value |= (raw >> 8) << (shift - 48);
                self.pos += 7;
                self.count += 56;
            }
            return;
        }
        while shift >= 0 {
            if self.pos >= self.end {
                self.count += LOTS_OF_BITS;
                break;
            }
            self.count += 8;
            self.value |= (self.buf[self.pos] as u64) << shift;
            self.pos += 1;
            shift -= 8;
        }
    }

    #[inline(always)]
    pub fn get(&mut self, prob: u8) -> bool {
        let split = (self.range * prob as u32 + (256 - prob as u32)) >> 8;
        if self.count < 0 {
            self.fill();
        }
        let big = (split as u64) << 56;
        let bit = self.value >= big;
        if bit {
            self.range -= split;
            self.value -= big;
        } else {
            self.range = split;
        }
        let shift = NORM_SHIFT[(self.range & 255) as usize] as u32;
        self.range <<= shift;
        self.value <<= shift;
        self.count -= shift as i32;
        bit
    }

    #[inline(always)]
    pub fn bit(&mut self) -> bool {
        let split = (self.range + 1) >> 1;
        if self.count < 0 {
            self.fill();
        }
        let big = (split as u64) << 56;
        let bit = self.value >= big;
        if bit {
            self.range -= split;
            self.value -= big;
        } else {
            self.range = split;
        }
        // `self.range` was in `128..=255`, so `split` and `range - split` are in `64..=128`: shift is strictly 0 or 1.
        let shift = u32::from(self.range < 128);
        self.range <<= shift;
        self.value <<= shift;
        self.count -= shift as i32;
        bit
    }

    pub fn uint(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit() as u32;
        }
        v
    }

    /// Walks a tree stored as `[child; 2]` pairs where non-positive entries are negated leaves.
    #[inline]
    pub fn tree(&mut self, tree: &[[i8; 2]], probs: &[u8]) -> usize {
        let mut i = 0usize;
        loop {
            let n = tree[i][self.get(probs[i]) as usize];
            if n <= 0 {
                return (-n) as usize;
            }
            i = n as usize;
        }
    }
}
