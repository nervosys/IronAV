//! The CABAC arithmetic decoding engine (ITU-T H.264 9.3.1.2 and 9.3.3.2).

use super::tables::{CABAC_INIT_I, CABAC_INIT_PB, LPS_RANGE};

/// State transition after coding the least probable symbol.
pub(crate) const TRANS_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33,
    34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// The next state (pStateIdx * 2 + valMPS) after an MPS (`.0`) or an LPS (`.1`), for each state.
pub(crate) const NEXT: [[u8; 2]; 128] = {
    let mut t = [[0u8; 2]; 128];
    let mut s = 0;
    while s < 128 {
        let (p, mps) = (s >> 1, s & 1);
        let np = if p < 62 { p + 1 } else { p };
        let nmps = if p == 0 { 1 - mps } else { mps };
        t[s] = [((np << 1) | mps) as u8, ((TRANS_LPS[p] as usize) << 1 | nmps) as u8];
        s += 1;
    }
    t
};

/// Flat 256-entry LPS range table indexed by `((state & !1) << 1) | ((range >> 6) & 3)`.
pub(crate) const LPS_FLAT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut p = 0;
    while p < 64 {
        let mut q = 0;
        while q < 4 {
            t[p * 4 + q] = LPS_RANGE[p][q];
            q += 1;
        }
        p += 1;
    }
    t
};

/// Renormalization left-shift count for LPS range values `1..=255` (`8 - floor(log2(r))`),
/// replacing `leading_zeros()` (slow `bsr + xor + cmov` on x86-64 without `lzcnt`).
pub(crate) const LPS_SHIFT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut r = 1usize;
    while r < 256 {
        t[r] = (r as u32).leading_zeros() as u8 - 23;
        r += 1;
    }
    t
};

/// Left-aligned 64-bit CABAC arithmetic decoder: the 9-bit `codIOffset` sits at bits `62..=54`
/// (with bit 63 as a 1-bit overflow guard for `bypass`), followed by `k` look-ahead bits below
/// bit 54. Comparing against `range` uses the constant shift `<< 54`, and MPS/LPS decoding is
/// branchless with unified `leading_zeros` renormalization.
const SHIFT: u32 = 54;

pub struct Cabac<'a> {
    d: &'a [u8],
    /// Index of the next byte to load into `value` (it may run past the end: zeros are read).
    next: usize,
    range: u32,
    value: u64,
    k: u32,
    /// Per context: pStateIdx * 2 + valMPS.
    state: [u8; 1024],
}

impl<'a> Cabac<'a> {
    /// Starts decoding at byte `start` of `d` with the contexts initialised for a slice.
    pub fn new(d: &'a [u8], start: usize, intra: bool, init_idc: usize, slice_qp: i32) -> Self {
        let mut c = Cabac { d, next: start, range: 0, value: 0, k: 0, state: [0; 1024] };
        let qp = slice_qp.clamp(0, 51);
        for i in 0..1024 {
            let [m, n] = if intra { CABAC_INIT_I[i] } else { CABAC_INIT_PB[init_idc][i] };
            let pre = (((m as i32 * qp) >> 4) + n as i32).clamp(1, 126);
            c.state[i] = if pre <= 63 { ((63 - pre) << 1) as u8 } else { (((pre - 64) << 1) | 1) as u8 };
        }
        c.init_engine();
        c
    }

    fn init_engine(&mut self) {
        self.range = 510;
        self.value = 0;
        self.k = 0;
        self.refill();
        // Put the first 9 bits in bits 62..=54 (codIOffset) and leave 23 look-ahead bits below.
        self.value <<= 9;
        self.k -= 9;
    }

    /// Loads four more bytes below the `9 + k` valid bits (requires `k <= 22`).
    #[inline(never)]
    fn refill(&mut self) {
        let w = match self.d.get(self.next..self.next + 4) {
            Some(b) => u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            None => {
                let mut b = [0u8; 4];
                for (i, v) in b.iter_mut().enumerate() {
                    *v = self.d.get(self.next + i).copied().unwrap_or(0);
                }
                u32::from_be_bytes(b)
            }
        };
        self.next += 4;
        self.value |= (w as u64) << (22 - self.k);
        self.k += 32;
    }

    #[inline(always)]
    pub fn decision(&mut self, ctx: usize) -> u32 {
        if self.k < 8 {
            self.refill();
        }
        debug_assert!(ctx < 1024);
        let slot = &mut self.state[ctx & 1023];
        let s = (*slot & 127) as usize;
        let lps = LPS_FLAT[((s & !1) << 1) | (((self.range >> 6) & 3) as usize)] as u32;
        let rmps = self.range - lps;
        let scaled = (rmps as u64) << SHIFT;
        // Branchless CMOV decode: eliminates ~20% unpredictable LPS branch mispredictions.
        let is_lps = usize::from(self.value >= scaled);
        let mps_shift = u32::from(rmps < 256);
        let lps_shift = LPS_SHIFT[lps as usize] as u32;
        let (new_val, new_rng, shift) = if is_lps == 0 {
            (self.value, rmps, mps_shift)
        } else {
            (self.value - scaled, lps, lps_shift)
        };
        *slot = NEXT[s][is_lps];
        self.range = new_rng << shift;
        self.value = new_val << shift;
        self.k -= shift;
        ((s as u32) & 1) ^ (is_lps as u32)
    }

    #[inline(always)]
    pub fn bypass(&mut self) -> u32 {
        if self.k < 8 {
            self.refill();
        }
        self.value <<= 1;
        self.k -= 1;
        let scaled = (self.range as u64) << SHIFT;
        let bit = u32::from(self.value >= scaled);
        self.value -= scaled & 0u64.wrapping_sub(u64::from(bit));
        bit
    }

    #[inline(always)]
    pub fn bypass_bits(&mut self, mut n: u32) -> u32 {
        let mut out = 0u32;
        let scaled = (self.range as u64) << SHIFT;
        while n > 0 {
            let chunk = n.min(22);
            if self.k < chunk {
                self.refill();
            }
            let mut v = self.value;
            for _ in 0..chunk {
                v <<= 1;
                let bit = u32::from(v >= scaled);
                v -= scaled & 0u64.wrapping_sub(u64::from(bit));
                out = (out << 1) | bit;
            }
            self.value = v;
            self.k -= chunk;
            n -= chunk;
        }
        out
    }

    pub fn terminate(&mut self) -> u32 {
        if self.k < 8 {
            self.refill();
        }
        self.range -= 2;
        if self.value >= (self.range as u64) << SHIFT {
            1
        } else {
            let shift = u32::from(self.range < 256);
            self.range <<= shift;
            self.value <<= shift;
            self.k -= shift;
            0
        }
    }

    /// After a terminate bin of 1 (I_PCM or the end of the slice): the byte where raw data resumes.
    /// The decoder has read exactly as many bits as the encoder's flush wrote, the last of them
    /// being the final 1 bit, so the next byte boundary at or after the read position is it.
    pub fn pcm_byte_pos(&self) -> usize {
        (self.next * 8 - self.k as usize).div_ceil(8)
    }

    pub fn data(&self) -> &'a [u8] {
        self.d
    }

    pub fn restart_at(&mut self, byte: usize) {
        self.next = byte;
        self.init_engine();
    }

    #[allow(dead_code)]
    pub fn bit_pos(&self) -> usize {
        self.next * 8 - self.k as usize
    }
}
