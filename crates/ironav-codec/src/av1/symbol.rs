//! The symbol decoder of the tile data (spec section 8.2) and the adaptive CDF contexts it reads.
//! A CDF is stored as in `cdf_tables.rs`: the inverse of the spec's cumulative values, the last
//! symbol's entry implied, and the adaptation counter in the final element.

use super::cdf_tables::*;

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;

/// `(icdf * r) >> 15` in each lane, for `icdf` a multiple of 64 up to 32768 and `r` the range
/// with its low byte cleared: the spec's `((rng >> 8) * (f >> 6)) >> 1`, as one `pmulhuw` of
/// `icdf << 1` by `r`. The shift wraps a default CDF's 32768 to 0, whose exact product is `r`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn scale_icdf(icdf: std::arch::x86_64::__m128i, r: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let p = _mm_mulhi_epu16(_mm_slli_epi16::<1>(icdf), r);
    let full = _mm_and_si128(_mm_cmpeq_epi16(icdf, _mm_set1_epi16(0x8000u16 as i16)), r);
    _mm_or_si128(p, full)
}

pub struct SymbolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    dif: u64,
    rng: u32,
    cnt: i32,
    /// Whether CDFs adapt (disable_cdf_update is 0).
    pub adapt: bool,
}

impl<'a> SymbolDecoder<'a> {
    /// init_symbol over a tile's bytes using a single 64-bit `dif` window (inverted bitstream
    /// lookahead in the low 48 bits, AV1 `SymbolValue` in bits 63..48).
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = SymbolDecoder { data, pos: 0, dif: 0, rng: 1 << 15, cnt: -16, adapt: true };
        d.refill();
        d.dif <<= 15;
        d.cnt -= 15;
        d
    }

    #[cold]
    #[inline(never)]
    fn refill(&mut self) {
        let w = if let Some(b) = self.data.get(self.pos..self.pos + 4) {
            self.pos += 4;
            (!u32::from_be_bytes([b[0], b[1], b[2], b[3]])) as u64
        } else {
            let mut b = [0u8; 4];
            let rem = self.data.len().saturating_sub(self.pos);
            b[..rem].copy_from_slice(&self.data[self.pos..]);
            self.pos = self.data.len();
            (!u32::from_be_bytes(b)) as u64
        };
        self.dif |= w << (-self.cnt);
        self.cnt += 32;
    }

    #[inline(always)]
    fn renorm(&mut self) {
        let d = self.rng.leading_zeros() - 16;
        self.rng <<= d;
        self.dif <<= d;
        self.cnt -= d as i32;
        if self.cnt < 0 {
            self.refill();
        }
    }

    /// read_symbol with a stored CDF of `icdf.len()` symbols, without adaptation.
    #[inline(always)]
    fn decode(&mut self, icdf: &[u16]) -> usize {
        let n = icdf.len() as u32;
        let r8 = self.rng >> 8;
        let val = (self.dif >> 48) as u32;
        if n == 2 {
            let f = icdf[0] as u32;
            let cur = ((r8 * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
            let cur_w = (cur as u64) << 48;
            let sym = if self.dif >= cur_w {
                self.rng -= cur;
                self.dif -= cur_w;
                0
            } else {
                self.rng = cur;
                1
            };
            self.renorm();
            return sym;
        }
        if n == 3 {
            let c0 = ((r8 * ((icdf[0] as u32) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB * 2;
            let c0_w = (c0 as u64) << 48;
            if self.dif >= c0_w {
                self.rng -= c0;
                self.dif -= c0_w;
                self.renorm();
                return 0;
            }
            let c1 = ((r8 * ((icdf[1] as u32) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
            let c1_w = (c1 as u64) << 48;
            let sym = if self.dif >= c1_w {
                self.rng = c0 - c1;
                self.dif -= c1_w;
                1
            } else {
                self.rng = c1;
                2
            };
            self.renorm();
            return sym;
        }
        let mut cur = self.rng;
        let mut prev;
        let mut sym = 0u32;
        loop {
            prev = cur;
            let f = if sym + 1 < n { icdf[sym as usize] as u32 } else { 0 };
            cur = ((r8 * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB * (n - sym - 1);
            if val >= cur {
                break;
            }
            sym += 1;
        }
        self.rng = prev - cur;
        self.dif -= (cur as u64) << 48;
        self.renorm();
        sym as usize
    }

    /// Direct 2-symbol fast entry point with branchless decode and fused CDF update.
    #[inline(always)]
    pub fn symbol2(&mut self, cdf: &mut [u16; 2]) -> usize {
        let f = cdf[0] as u32;
        let v = (((self.rng >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
        let vw = (v as u64) << 48;
        let sym = usize::from(self.dif < vw);
        if sym == 1 {
            self.rng = v;
        } else {
            self.rng -= v;
            self.dif -= vw;
        }
        self.renorm();
        if self.adapt {
            let count = cdf[1];
            let rate = 4 + (count >> 4) as u32;
            cdf[1] = count + u16::from(count < 32);
            cdf[0] = if sym == 0 {
                (f - (f >> rate)) as u16
            } else {
                (f + ((32768 - f) >> rate)) as u16
            };
        }
        sym
    }

    /// Direct 3-symbol fast entry point with fused CDF update.
    #[inline(always)]
    pub fn symbol3(&mut self, cdf: &mut [u16; 3]) -> usize {
        let r8 = self.rng >> 8;
        let f0 = cdf[0] as u32;
        let c0 = ((r8 * (f0 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB * 2;
        let c0_w = (c0 as u64) << 48;
        let sym = if self.dif >= c0_w {
            self.rng -= c0;
            self.dif -= c0_w;
            0
        } else {
            let f1 = cdf[1] as u32;
            let c1 = ((r8 * (f1 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
            let c1_w = (c1 as u64) << 48;
            if self.dif >= c1_w {
                self.rng = c0 - c1;
                self.dif -= c1_w;
                1
            } else {
                self.rng = c1;
                2
            }
        };
        self.renorm();
        if self.adapt {
            let count = cdf[2];
            let rate = 4 + (count >> 4) as u32;
            cdf[2] = count + u16::from(count < 32);
            let f1 = cdf[1] as u32;
            cdf[0] = if sym == 0 { (f0 - (f0 >> rate)) as u16 } else { (f0 + ((32768 - f0) >> rate)) as u16 };
            cdf[1] = if sym <= 1 { (f1 - (f1 >> rate)) as u16 } else { (f1 + ((32768 - f1) >> rate)) as u16 };
        }
        sym
    }

    /// Fused SSE2 symbol decode + optional CDF update for 4-symbol CDFs (`coeff_base`, `coeff_br`,
    /// `mv.fr`, `mv.joint`, etc.) handling ALL `u16` CDF entries including `0x8000`, written back
    /// by a single store.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn symbol4_sse2(&mut self, cdf: &mut [u16]) -> usize {
        use std::arch::x86_64::*;
        let v = _mm_loadl_epi64(cdf.as_ptr().cast());
        let mask_lo3 = _mm_set_epi16(0, 0, 0, 0, 0, 0xFFC0u16 as i16, 0xFFC0u16 as i16, 0xFFC0u16 as i16);
        let icdf = _mm_and_si128(v, mask_lo3);
        let r = _mm_set1_epi16((self.rng & 0xFF00) as i16);
        let prod = scale_icdf(icdf, r);
        let cur = _mm_add_epi16(prod, _mm_set_epi16(0, 0, 0, 0, 0, 4, 8, 12));
        let vval = _mm_set1_epi16((self.dif >> 48) as i16);
        let cmp = _mm_cmpeq_epi16(_mm_subs_epu16(cur, vval), _mm_setzero_si128());
        let sym = ((_mm_movemask_epi8(cmp) as u32).trailing_zeros() >> 1) as usize;
        // Extract `cur[sym]` and `cur[sym - 1]` directly via GPR register shift (zero stack spill!).
        let c64 = _mm_cvtsi128_si64(cur) as u64;
        let cur_val = ((c64 >> (sym << 4)) & 0xFFFF) as u32;
        let prev_val = if sym == 0 { self.rng } else { ((c64 >> ((sym - 1) << 4)) & 0xFFFF) as u32 };
        self.rng = prev_val - cur_val;
        self.dif -= (cur_val as u64) << 48;
        self.renorm();
        if self.adapt {
            let count = cdf[3];
            let rate = 5 + (count >> 4) as i32;
            let vrate = _mm_cvtsi32_si128(rate);
            let v32768 = _mm_set1_epi16(0x8000u16 as i16);
            let umask = _mm_cmpgt_epi16(_mm_set1_epi16(sym as i16), _mm_set_epi16(7, 6, 5, 4, 3, 2, 1, 0));
            let v_inc = _mm_add_epi16(v, _mm_srl_epi16(_mm_sub_epi16(v32768, v), vrate));
            let v_dec = _mm_sub_epi16(v, _mm_srl_epi16(v, vrate));
            let v_new = _mm_or_si128(_mm_and_si128(umask, v_inc), _mm_andnot_si128(umask, v_dec));
            // The count goes into lane 3 so the CDF is written by one store: the next symbol on
            // this CDF (often the very next) then loads it forwarded from that store, where a
            // separate `cdf[3]` store would make its 8-byte load wait for both to commit.
            let v_new = _mm_insert_epi16::<3>(v_new, (count + (count < 32) as u16) as i32);
            _mm_storel_epi64(cdf.as_mut_ptr().cast(), v_new);
        }
        sym
    }

    /// Fused SSE2 symbol decode + optional CDF update for 8-symbol CDFs (`compound_mode`,
    /// `eob128`, `partition_w128`, `seg_tree`, etc.) handling ALL `u16` entries without stack spill.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn symbol8_sse2(&mut self, cdf: &mut [u16]) -> usize {
        use std::arch::x86_64::*;
        let v = _mm_loadu_si128(cdf.as_ptr().cast());
        let mask_lo7 = _mm_set_epi16(0, 0xFFC0u16 as i16, 0xFFC0u16 as i16, 0xFFC0u16 as i16, 0xFFC0u16 as i16, 0xFFC0u16 as i16, 0xFFC0u16 as i16, 0xFFC0u16 as i16);
        let icdf = _mm_and_si128(v, mask_lo7);
        let r = _mm_set1_epi16((self.rng & 0xFF00) as i16);
        let prod = scale_icdf(icdf, r);
        let cur = _mm_add_epi16(prod, _mm_set_epi16(0, 4, 8, 12, 16, 20, 24, 28));
        let vval = _mm_set1_epi16((self.dif >> 48) as i16);
        let cmp = _mm_cmpeq_epi16(_mm_subs_epu16(cur, vval), _mm_setzero_si128());
        let sym = ((_mm_movemask_epi8(cmp) as u32).trailing_zeros() >> 1) as usize;
        let lo64 = _mm_cvtsi128_si64(cur) as u64;
        let hi64 = _mm_cvtsi128_si64(_mm_srli_si128::<8>(cur)) as u64;
        let cur_val = (if sym < 4 { lo64 >> (sym << 4) } else { hi64 >> ((sym - 4) << 4) } & 0xFFFF) as u32;
        let prev_val = if sym == 0 {
            self.rng
        } else if sym <= 4 {
            ((lo64 >> ((sym - 1) << 4)) & 0xFFFF) as u32
        } else {
            ((hi64 >> ((sym - 5) << 4)) & 0xFFFF) as u32
        };
        self.rng = prev_val - cur_val;
        self.dif -= (cur_val as u64) << 48;
        self.renorm();
        if self.adapt {
            let count = cdf[7];
            let rate = 5 + (count >> 4) as i32;
            let vrate = _mm_cvtsi32_si128(rate);
            let v32768 = _mm_set1_epi16(0x8000u16 as i16);
            let umask = _mm_cmpgt_epi16(_mm_set1_epi16(sym as i16), _mm_set_epi16(7, 6, 5, 4, 3, 2, 1, 0));
            let v_inc = _mm_add_epi16(v, _mm_srl_epi16(_mm_sub_epi16(v32768, v), vrate));
            let v_dec = _mm_sub_epi16(v, _mm_srl_epi16(v, vrate));
            let v_new = _mm_or_si128(_mm_and_si128(umask, v_inc), _mm_andnot_si128(umask, v_dec));
            // one store, the count in lane 7 (see `symbol4_sse2`)
            let v_new = _mm_insert_epi16::<7>(v_new, (count + (count < 32) as u16) as i32);
            _mm_storeu_si128(cdf.as_mut_ptr().cast(), v_new);
        }
        sym
    }

    /// Fused SSE2 symbol decode + optional CDF update for CDFs of 5 to 7 symbols. The CDF is
    /// loaded and stored in the same pieces, so that a load soon after the store is forwarded.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn symbol5to7_sse2<const N: usize>(&mut self, cdf: &mut [u16; N]) -> usize {
        use std::arch::x86_64::*;
        let v = _mm_unpacklo_epi64(_mm_loadl_epi64(cdf.as_ptr().cast()), load_tail(cdf, 4));
        let cur = _mm_and_si128(self.bounds::<N>(v, 0), first_lanes(N - 1));
        let vval = _mm_set1_epi16((self.dif >> 48) as i16);
        let m = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_subs_epu16(cur, vval), _mm_setzero_si128())) as u32;
        let sym = (m.trailing_zeros() >> 1) as usize;
        let mut b = [self.rng as u16; 9];
        _mm_storeu_si128(b.as_mut_ptr().add(1).cast(), cur);
        self.take(b[sym & 7] as u32, b[(sym & 7) + 1] as u32);
        if self.adapt {
            let count = cdf[N - 1];
            let new = with_count(adapted(v, sym, 0, 5 + (count >> 4) as i32), N - 1, count);
            _mm_storel_epi64(cdf.as_mut_ptr().cast(), new);
            store_tail(cdf, 4, _mm_srli_si128::<8>(new));
        }
        sym
    }

    /// The same for CDFs of 9 to 16 symbols.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn symbol9to16_sse2<const N: usize>(&mut self, cdf: &mut [u16; N]) -> usize {
        use std::arch::x86_64::*;
        let (v0, v1) = (_mm_loadu_si128(cdf.as_ptr().cast()), load_tail(cdf, 8));
        let cur0 = self.bounds::<N>(v0, 0);
        let cur1 = _mm_and_si128(self.bounds::<N>(v1, 8), first_lanes(N - 9));
        let (vval, zero) = (_mm_set1_epi16((self.dif >> 48) as i16), _mm_setzero_si128());
        let hit = |cur| _mm_cmpeq_epi16(_mm_subs_epu16(cur, vval), zero);
        let sym = (_mm_movemask_epi8(_mm_packs_epi16(hit(cur0), hit(cur1))) as u32).trailing_zeros() as usize;
        let mut b = [self.rng as u16; 17];
        _mm_storeu_si128(b.as_mut_ptr().add(1).cast(), cur0);
        _mm_storeu_si128(b.as_mut_ptr().add(9).cast(), cur1);
        self.take(b[sym & 15] as u32, b[(sym & 15) + 1] as u32);
        if self.adapt {
            let count = cdf[N - 1];
            let rate = 5 + (count >> 4) as i32;
            _mm_storeu_si128(cdf.as_mut_ptr().cast(), adapted(v0, sym, 0, rate));
            store_tail(cdf, 8, with_count(adapted(v1, sym, 8, rate), N - 9, count));
        }
        sym
    }

    /// The bounds of the symbols from `first` on, for their CDF entries `v`; what is in the lanes
    /// from the last symbol's on is to be ignored.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn bounds<const N: usize>(&self, v: std::arch::x86_64::__m128i, first: usize) -> std::arch::x86_64::__m128i {
        use std::arch::x86_64::*;
        let min = _mm_add_epi16(_mm_set1_epi16((EC_MIN_PROB as usize * (N - 1)) as i16 - (EC_MIN_PROB as usize * first) as i16), _mm_set_epi16(-28, -24, -20, -16, -12, -8, -4, 0));
        let icdf = _mm_and_si128(v, _mm_set1_epi16(0xFFC0u16 as i16));
        _mm_add_epi16(scale_icdf(icdf, _mm_set1_epi16((self.rng & 0xFF00) as i16)), min)
    }

    /// Narrows the range to between two bounds.
    #[inline(always)]
    fn take(&mut self, prev: u32, cur: u32) {
        self.rng = prev - cur;
        self.dif -= (cur as u64) << 48;
        self.renorm();
    }

    /// Direct 4-symbol fast entry point (avoids length dispatch in `coeffs()`).
    #[inline(always)]
    pub fn symbol4(&mut self, cdf: &mut [u16; 4]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 is baseline on x86_64 and `cdf.len() == 4`.
            unsafe { self.symbol4_sse2(cdf) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        self.symbol(cdf)
    }

    /// read_symbol with adaptation of the CDF.
    #[inline]
    pub fn symbol(&mut self, cdf: &mut [u16]) -> usize {
        let n = cdf.len();
        if n == 2 {
            return self.symbol2((&mut cdf[..2]).try_into().unwrap());
        }
        if n == 3 {
            return self.symbol3((&mut cdf[..3]).try_into().unwrap());
        }
        #[cfg(target_arch = "x86_64")]
        {
            if n == 4 {
                // SAFETY: SSE2 is baseline on x86_64; `cdf.len() == 4`.
                return unsafe { self.symbol4_sse2(cdf) };
            }
            if n == 8 {
                // SAFETY: SSE2 is baseline on x86_64; `cdf.len() == 8`.
                return unsafe { self.symbol8_sse2(cdf) };
            }
            macro_rules! sized {
                ($($f:ident: $($n:literal)*;)*) => {
                    match n {
                        // SAFETY: SSE2 is baseline on x86_64.
                        $($($n => return unsafe { self.$f::<$n>((&mut cdf[..$n]).try_into().unwrap()) },)*)*
                        _ => {}
                    }
                };
            }
            sized!(symbol5to7_sse2: 5 6 7; symbol9to16_sse2: 9 10 11 12 13 14 15 16;);
        }
        let sym = self.decode(cdf);
        if self.adapt {
            update_cdf(cdf, sym);
        }
        sym
    }

    /// A bool with probability 1/2 (read_bool).
    #[inline(always)]
    pub fn bool(&mut self) -> bool {
        let cur = ((self.rng & 0xFF00) >> 1) + EC_MIN_PROB;
        let cur_w = (cur as u64) << 48;
        let ret = self.dif < cur_w;
        if ret {
            self.rng = cur;
        } else {
            self.rng -= cur;
            self.dif -= cur_w;
        }
        self.renorm();
        ret
    }

    /// A value of `n` bits, most significant first (L(n)).
    #[inline(always)]
    pub fn literal(&mut self, n: u32) -> u32 {
        let mut x = 0;
        for _ in 0..n {
            x = (x << 1) | self.bool() as u32;
        }
        x
    }

    /// NS(n) read through literal bits.
    #[inline]
    pub fn ns(&mut self, n: u32) -> u32 {
        let w = 32 - n.leading_zeros();
        let m = (1u32 << w) - n;
        let v = self.literal(w - 1);
        if v < m {
            return v;
        }
        let extra = self.literal(1);
        (v << 1) - m + extra
    }

    /// A value of `n` bits with a probability given by a single stored CDF entry (used for the
    /// split-or-partition decisions at frame edges).
    #[inline]
    pub fn bool_with_prob(&mut self, icdf0: u16) -> bool {
        let cur = (((self.rng >> 8) * ((icdf0 as u32) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
        let cur_w = (cur as u64) << 48;
        let ret = self.dif < cur_w;
        if ret {
            self.rng = cur;
        } else {
            self.rng -= cur;
            self.dif -= cur_w;
        }
        self.renorm();
        ret
    }
}

/// The elements of `cdf` from `from` on, fewer than 9 of them, in the low lanes, the others 0.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_tail<const N: usize>(cdf: &[u16; N], from: usize) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let n = N - from;
    if n == 8 {
        return _mm_loadu_si128(cdf[from..].as_ptr().cast());
    }
    let (mut at, mut tail) = (from + (n & 4), 0u64);
    if n & 2 != 0 {
        tail = cdf[at..][..2].as_ptr().cast::<u32>().read_unaligned() as u64;
        at += 2;
    }
    if n & 1 != 0 {
        tail |= (cdf[at] as u64) << (16 * (n & 2));
    }
    let tail = _mm_cvtsi64_si128(tail as i64);
    if n & 4 != 0 {
        _mm_unpacklo_epi64(_mm_loadl_epi64(cdf[from..][..4].as_ptr().cast()), tail)
    } else {
        tail
    }
}

/// Stores what `load_tail` loads, in the same pieces.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store_tail<const N: usize>(cdf: &mut [u16; N], from: usize, v: std::arch::x86_64::__m128i) {
    use std::arch::x86_64::*;
    let n = N - from;
    if n == 8 {
        return _mm_storeu_si128(cdf[from..].as_mut_ptr().cast(), v);
    }
    let (mut at, mut tail) = (from, v);
    if n & 4 != 0 {
        _mm_storel_epi64(cdf[at..][..4].as_mut_ptr().cast(), v);
        at += 4;
        tail = _mm_srli_si128::<8>(v);
    }
    let mut tail = _mm_cvtsi128_si64(tail) as u64;
    if n & 2 != 0 {
        cdf[at..][..2].as_mut_ptr().cast::<u32>().write_unaligned(tail as u32);
        at += 2;
        tail >>= 32;
    }
    if n & 1 != 0 {
        cdf[at] = tail as u16;
    }
}

/// A mask of the first `n` lanes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn first_lanes(n: usize) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    _mm_cmpgt_epi16(_mm_set1_epi16(n as i16), _mm_set_epi16(7, 6, 5, 4, 3, 2, 1, 0))
}

/// `v` with the adaptation counter after `count` in lane `lane`: written with the entries, as a
/// store of its own would keep the next load of the CDF from being forwarded.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn with_count(v: std::arch::x86_64::__m128i, lane: usize, count: u16) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let at = _mm_cmpeq_epi16(_mm_set1_epi16(lane as i16), _mm_set_epi16(7, 6, 5, 4, 3, 2, 1, 0));
    let next = _mm_set1_epi16((count + (count < 32) as u16) as i16);
    _mm_or_si128(_mm_and_si128(at, next), _mm_andnot_si128(at, v))
}

/// The CDF entries `v`, those of the symbols from `first` on, adapted after symbol `sym` was read.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn adapted(v: std::arch::x86_64::__m128i, sym: usize, first: usize, rate: i32) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let vrate = _mm_cvtsi32_si128(rate);
    let below = _mm_cmpgt_epi16(_mm_set1_epi16(sym as i16 - first as i16), _mm_set_epi16(7, 6, 5, 4, 3, 2, 1, 0));
    let inc = _mm_add_epi16(v, _mm_srl_epi16(_mm_sub_epi16(_mm_set1_epi16(0x8000u16 as i16), v), vrate));
    let dec = _mm_sub_epi16(v, _mm_srl_epi16(v, vrate));
    _mm_or_si128(_mm_and_si128(below, inc), _mm_andnot_si128(below, dec))
}

/// The adaptation of a CDF after symbol `sym` was read.
#[inline(always)]
pub(crate) fn update_cdf(cdf: &mut [u16], sym: usize) {
    let n = cdf.len();
    let count = cdf[n - 1];
    let rate = 3 + (count >> 4) as u32 + (n >> 1).min(2) as u32;
    cdf[n - 1] = count + (count < 32) as u16;
    if n == 2 {
        let v = &mut cdf[0];
        if sym == 0 {
            *v -= *v >> rate;
        } else {
            *v += (32768 - *v) >> rate;
        }
        return;
    }
    let m = n - 1;
    let split = sym.min(m);
    for v in &mut cdf[..split] {
        *v += (32768 - *v) >> rate;
    }
    for v in &mut cdf[split..m] {
        *v -= *v >> rate;
    }
}

/// The CDFs of one motion vector component.
#[derive(Clone)]
pub struct MvComp {
    pub sign: [u16; 2],
    pub class: [u16; 11],
    pub class0: [u16; 2],
    pub class0_fr: [[u16; 4]; 2],
    pub class0_hp: [u16; 2],
    pub fr: [u16; 4],
    pub hp: [u16; 2],
    pub bits: [[u16; 2]; 10],
}

/// The motion vector CDFs of one MV context.
#[derive(Clone)]
pub struct MvCdfs {
    pub joint: [u16; 4],
    pub comp: [MvComp; 2],
}

impl MvCdfs {
    fn new() -> MvCdfs {
        let c = MvComp {
            sign: default_mv_sign_cdf,
            class: default_mv_class_cdf,
            class0: default_mv_class0_cdf,
            class0_fr: default_mv_class0_fr_cdf,
            class0_hp: default_mv_class0_hp_cdf,
            fr: default_mv_fr_cdf,
            hp: default_mv_hp_cdf,
            bits: default_mv_bits_cdf,
        };
        MvCdfs { joint: default_mv_joint_cdf, comp: [c.clone(), c] }
    }
}

impl Counted for MvCdfs {
    fn clear_counts(&mut self) {
        self.joint.clear_counts();
        for c in self.comp.iter_mut() {
            c.sign.clear_counts();
            c.class.clear_counts();
            c.class0.clear_counts();
            c.class0_fr.clear_counts();
            c.class0_hp.clear_counts();
            c.fr.clear_counts();
            c.hp.clear_counts();
            c.bits.clear_counts();
        }
    }
}

/// Every adaptive CDF of a tile. Intra frames use the first group, inter frames all of them.
#[derive(Clone)]
pub struct Cdfs {
    pub kf_y_mode: [[[u16; INTRA_MODES]; KF_MODE_CONTEXTS]; KF_MODE_CONTEXTS],
    pub angle_delta: [[u16; 2 * MAX_ANGLE_DELTA + 1]; DIRECTIONAL_MODES],
    pub uv_mode: [[u16; INTRA_MODES]; INTRA_MODES],
    pub uv_mode_cfl: [[u16; UV_INTRA_MODES]; INTRA_MODES],
    pub partition_w8: [[u16; 4]; PARTITION_TYPES],
    pub partition: [[u16; EXT_PARTITION_TYPES]; 3 * PARTITION_TYPES],
    pub partition_w128: [[u16; 8]; PARTITION_TYPES],
    pub intra_tx_1: [[[u16; 7]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
    pub intra_tx_2: [[[u16; 5]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
    pub cfl_sign: [u16; CFL_JOINT_SIGNS],
    pub cfl_alpha: [[u16; CFL_ALPHABET_SIZE]; CFL_ALPHA_CONTEXTS],
    pub palette_y_size: [[u16; PALETTE_SIZES]; PALETTE_BSIZE_CTXS],
    pub palette_uv_size: [[u16; PALETTE_SIZES]; PALETTE_BSIZE_CTXS],
    pub palette_y_mode: [[[u16; 2]; PALETTE_Y_MODE_CONTEXTS]; PALETTE_BSIZE_CTXS],
    pub palette_uv_mode: [[u16; 2]; PALETTE_UV_MODE_CONTEXTS],
    pub palette_y_color: [[[u16; PALETTE_COLORS]; PALETTE_COLOR_INDEX_CONTEXTS]; PALETTE_SIZES],
    pub palette_uv_color: [[[u16; PALETTE_COLORS]; PALETTE_COLOR_INDEX_CONTEXTS]; PALETTE_SIZES],
    pub intrabc: [u16; 2],
    pub filter_intra_mode: [u16; FILTER_INTRA_MODES],
    pub filter_intra: [[u16; 2]; BLOCK_SIZES_ALL],
    pub skip: [[u16; 2]; SKIP_CONTEXTS],
    pub delta_q: [u16; DELTA_Q_PROBS + 1],
    pub delta_lf_multi: [[u16; DELTA_LF_PROBS + 1]; FRAME_LF_COUNT],
    pub delta_lf: [u16; DELTA_LF_PROBS + 1],
    pub seg_tree: [u16; MAX_SEGMENTS],
    pub spatial_seg: [[u16; MAX_SEGMENTS]; SPATIAL_PREDICTION_PROBS],
    pub tx_size_8x8: [[u16; MAX_TX_DEPTH]; TX_SIZE_CONTEXTS],
    pub tx_size: [[[u16; MAX_TX_DEPTH + 1]; TX_SIZE_CONTEXTS]; BIG_TX_CATS],
    pub switchable_restore: [u16; RESTORE_SWITCHABLE_TYPES],
    pub wiener: [u16; 2],
    pub sgrproj: [u16; 2],
    pub dc_sign: [[[u16; 2]; DC_SIGN_CONTEXTS]; PLANE_TYPES],
    pub txb_skip: [[[u16; 2]; TXB_SKIP_CONTEXTS]; TX_SIZES],
    pub eob_extra: [[[[u16; 2]; EOB_COEF_CONTEXTS]; PLANE_TYPES]; TX_SIZES],
    pub eob16: [[[u16; 5]; 2]; PLANE_TYPES],
    pub eob32: [[[u16; 6]; 2]; PLANE_TYPES],
    pub eob64: [[[u16; 7]; 2]; PLANE_TYPES],
    pub eob128: [[[u16; 8]; 2]; PLANE_TYPES],
    pub eob256: [[[u16; 9]; 2]; PLANE_TYPES],
    pub eob512: [[[u16; 10]; 2]; PLANE_TYPES],
    pub eob1024: [[[u16; 11]; 2]; PLANE_TYPES],
    pub coeff_base_eob: [[[[u16; 3]; SIG_COEF_CONTEXTS_EOB]; PLANE_TYPES]; TX_SIZES],
    pub coeff_base: [[[[u16; 4]; SIG_COEF_CONTEXTS]; PLANE_TYPES]; TX_SIZES],
    pub coeff_br: [[[[u16; BR_CDF_SIZE]; LEVEL_CONTEXTS]; PLANE_TYPES]; TX_SIZES],
    pub y_mode: [[u16; INTRA_MODES]; BLOCK_SIZE_GROUPS],
    pub inter_tx_1: [[u16; 16]; TX_SIZE_SQR_CONTEXTS],
    pub inter_tx_2: [[u16; 12]; TX_SIZE_SQR_CONTEXTS],
    pub inter_tx_3: [[u16; 2]; TX_SIZE_SQR_CONTEXTS],
    pub interp_filter: [[u16; 3]; 16],
    pub newmv: [[u16; 2]; 6],
    pub zeromv: [[u16; 2]; 2],
    pub refmv: [[u16; 2]; 6],
    pub drl: [[u16; 2]; 3],
    pub compound_mode: [[u16; 8]; 8],
    pub interintra: [[u16; 2]; BLOCK_SIZE_GROUPS],
    pub interintra_mode: [[u16; 4]; BLOCK_SIZE_GROUPS],
    pub wedge_interintra: [[u16; 2]; BLOCK_SIZES_ALL],
    pub compound_type: [[u16; 2]; BLOCK_SIZES_ALL],
    pub wedge_idx: [[u16; 16]; BLOCK_SIZES_ALL],
    pub motion_mode: [[u16; 3]; BLOCK_SIZES_ALL],
    pub obmc: [[u16; 2]; BLOCK_SIZES_ALL],
    pub intra_inter: [[u16; 2]; 4],
    pub comp_mode: [[u16; 2]; 5],
    pub comp_ref_type: [[u16; 2]; 5],
    pub uni_comp_ref: [[[u16; 2]; 3]; 3],
    pub single_ref: [[[u16; 2]; 6]; 3],
    pub comp_ref: [[[u16; 2]; 3]; 3],
    pub comp_bwdref: [[[u16; 2]; 2]; 3],
    pub txfm_partition: [[u16; 2]; 21],
    pub skip_mode: [[u16; 2]; 3],
    pub compound_idx: [[u16; 2]; 6],
    pub comp_group_idx: [[u16; 2]; 6],
    pub segment_pred: [[u16; 2]; 3],
    /// By MV context: 0 inter prediction, 1 intra block copy.
    pub mv: [MvCdfs; 2],
}

/// The quantiser context of the coefficient CDFs for a base quantiser index.
pub fn coeff_qctx(base_q_idx: i32) -> usize {
    match base_q_idx {
        ..=20 => 0,
        21..=60 => 1,
        61..=120 => 2,
        _ => 3,
    }
}

impl Cdfs {
    /// The default CDFs for a frame whose base quantiser index is `base_q_idx` (init_non_coeff_cdfs
    /// and init_coeff_cdfs).
    pub fn new(base_q_idx: i32) -> Box<Cdfs> {
        let q = coeff_qctx(base_q_idx);
        Box::new(Cdfs {
            kf_y_mode: default_kf_y_mode_cdf,
            angle_delta: default_angle_delta_cdf,
            uv_mode: default_uv_mode_cdf,
            uv_mode_cfl: default_uv_mode_cfl_cdf,
            partition_w8: default_partition_w8_cdf,
            partition: default_partition_cdf,
            partition_w128: default_partition_w128_cdf,
            intra_tx_1: default_intra_tx_1_cdf,
            intra_tx_2: default_intra_tx_2_cdf,
            cfl_sign: default_cfl_sign_cdf,
            cfl_alpha: default_cfl_alpha_cdf,
            palette_y_size: default_palette_y_size_cdf,
            palette_uv_size: default_palette_uv_size_cdf,
            palette_y_mode: default_palette_y_mode_cdfs,
            palette_uv_mode: default_palette_uv_mode_cdfs,
            palette_y_color: default_palette_y_color_index_cdf,
            palette_uv_color: default_palette_uv_color_index_cdf,
            intrabc: default_intrabc_cdf,
            filter_intra_mode: default_filter_intra_mode_cdf,
            filter_intra: default_filter_intra_cdfs,
            skip: default_skip_cdfs,
            delta_q: default_delta_q_cdf,
            delta_lf_multi: default_delta_lf_multi_cdf,
            delta_lf: default_delta_lf_cdf,
            seg_tree: default_seg_tree_cdf,
            spatial_seg: default_spatial_pred_seg_tree_cdf,
            tx_size_8x8: default_tx_size_8x8_cdf,
            tx_size: default_tx_size_cdf,
            switchable_restore: default_switchable_restore_cdf,
            wiener: default_wiener_restore_cdf,
            sgrproj: default_sgrproj_restore_cdf,
            dc_sign: av1_default_dc_sign_cdfs[q],
            txb_skip: av1_default_txb_skip_cdfs[q],
            eob_extra: av1_default_eob_extra_cdfs[q],
            eob16: av1_default_eob_multi16_cdfs[q],
            eob32: av1_default_eob_multi32_cdfs[q],
            eob64: av1_default_eob_multi64_cdfs[q],
            eob128: av1_default_eob_multi128_cdfs[q],
            eob256: av1_default_eob_multi256_cdfs[q],
            eob512: av1_default_eob_multi512_cdfs[q],
            eob1024: av1_default_eob_multi1024_cdfs[q],
            coeff_base_eob: av1_default_coeff_base_eob_multi_cdfs[q],
            coeff_base: av1_default_coeff_base_multi_cdfs[q],
            coeff_br: av1_default_coeff_lps_multi_cdfs[q],
            y_mode: default_if_y_mode_cdf,
            inter_tx_1: default_inter_tx_1_cdf,
            inter_tx_2: default_inter_tx_2_cdf,
            inter_tx_3: default_inter_tx_3_cdf,
            interp_filter: default_switchable_interp_cdf,
            newmv: default_newmv_cdf,
            zeromv: default_zeromv_cdf,
            refmv: default_refmv_cdf,
            drl: default_drl_cdf,
            compound_mode: default_compound_mode_cdf,
            interintra: default_interintra_cdf,
            interintra_mode: default_interintra_mode_cdf,
            wedge_interintra: default_wedge_interintra_cdf,
            compound_type: default_compound_type_cdf,
            wedge_idx: default_wedge_idx_cdf,
            motion_mode: default_motion_mode_cdf,
            obmc: default_obmc_cdf,
            intra_inter: default_intra_inter_cdf,
            comp_mode: default_comp_mode_cdf,
            comp_ref_type: default_comp_ref_type_cdf,
            uni_comp_ref: default_uni_comp_ref_cdf,
            single_ref: default_single_ref_cdf,
            comp_ref: default_comp_ref_cdf,
            comp_bwdref: default_comp_bwdref_cdf,
            txfm_partition: default_txfm_partition_cdf,
            skip_mode: default_skip_mode_cdfs,
            compound_idx: default_compound_idx_cdfs,
            comp_group_idx: default_comp_group_idx_cdfs,
            segment_pred: default_segment_pred_cdf,
            mv: [MvCdfs::new(), MvCdfs::new()],
        })
    }

    /// Zeroes every adaptation counter, as a frame's saved CDFs are stored.
    pub fn clear_counts(&mut self) {
        macro_rules! clear {
            ($($f:ident),*) => { $(self.$f.clear_counts();)* };
        }
        clear!(kf_y_mode, angle_delta, uv_mode, uv_mode_cfl, partition_w8, partition, partition_w128, intra_tx_1, intra_tx_2, cfl_sign, cfl_alpha);
        clear!(palette_y_size, palette_uv_size, palette_y_mode, palette_uv_mode, intrabc, filter_intra_mode, filter_intra, skip, delta_q, delta_lf_multi);
        clear!(delta_lf, seg_tree, spatial_seg, tx_size_8x8, tx_size, switchable_restore, wiener, sgrproj, dc_sign, txb_skip, eob_extra, eob16, eob32);
        clear!(eob64, eob128, eob256, eob512, eob1024, coeff_base_eob, coeff_base, coeff_br);
        clear!(y_mode, inter_tx_1, inter_tx_2, inter_tx_3, interp_filter, newmv, zeromv, refmv, drl, compound_mode, interintra, interintra_mode);
        clear!(wedge_interintra, compound_type, wedge_idx, motion_mode, obmc, intra_inter, comp_mode, comp_ref_type, uni_comp_ref, single_ref);
        clear!(comp_ref, comp_bwdref, txfm_partition, skip_mode, compound_idx, comp_group_idx, segment_pred, mv);
        // a palette colour CDF of n symbols keeps its counter at n - 1
        for (i, (y, uv)) in self.palette_y_color.iter_mut().zip(self.palette_uv_color.iter_mut()).enumerate() {
            for c in y.iter_mut().chain(uv.iter_mut()) {
                c[i + 1] = 0;
            }
        }
    }
}

trait Counted {
    fn clear_counts(&mut self);
}

impl<const N: usize> Counted for [u16; N] {
    fn clear_counts(&mut self) {
        self[N - 1] = 0;
    }
}

impl<T: Counted, const M: usize> Counted for [T; M] {
    fn clear_counts(&mut self) {
        self.iter_mut().for_each(Counted::clear_counts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_symbol(d: &mut SymbolDecoder, cdf: &mut [u16]) -> usize {
        let sym = d.decode(cdf);
        if d.adapt {
            update_cdf(cdf, sym);
        }
        sym
    }

    #[test]
    fn sse2_symbol_and_update_match_scalar() {
        let mut state = 0x51A7_E91Bu32;
        let mut next = || -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let bytes: Vec<u8> = (0..16384).map(|_| (next() >> 24) as u8).collect();
        for &adapt in &[false, true] {
            let mut a = SymbolDecoder::new(&bytes);
            let mut b = SymbolDecoder::new(&bytes);
            a.adapt = adapt;
            b.adapt = adapt;
            for n in 2..=16usize {
                let mut cdf_a = vec![0u16; n];
                let step = 32768 / n;
                for k in 0..n - 1 {
                    cdf_a[k] = (32768 - (k + 1) * step) as u16;
                }
                let mut cdf_b = cdf_a.clone();
                for step_i in 0..64 {
                    let sa = a.symbol(&mut cdf_a);
                    let sb = ref_symbol(&mut b, &mut cdf_b);
                    assert_eq!(sa, sb, "n={n} adapt={adapt} step={step_i}");
                    assert_eq!(cdf_a, cdf_b, "cdf mismatch n={n} adapt={adapt} step={step_i}");
                    assert_eq!((a.rng, a.dif, a.cnt), (b.rng, b.dif, b.cnt));
                }
            }
            // 4-symbol CDFs of every shape, including a default's 32768, adapted as they are used,
            // through `symbol4`.
            for round in 0..200 {
                let mut e = [next() & 0x7FFF, next() & 0x7FFF, next() & 0x7FFF];
                e.sort_unstable_by(|x, y| y.cmp(x));
                if round % 7 == 0 {
                    e[0] = 32768;
                }
                let mut cdf_a = [e[0] as u16, e[1] as u16, e[2] as u16, (next() % 33) as u16];
                let mut cdf_b = cdf_a;
                for step_i in 0..16 {
                    let sa = a.symbol4(&mut cdf_a);
                    let sb = ref_symbol(&mut b, &mut cdf_b);
                    assert_eq!(sa, sb, "symbol4 round={round} adapt={adapt} step={step_i}");
                    assert_eq!(cdf_a, cdf_b, "symbol4 cdf round={round} adapt={adapt} step={step_i}");
                    assert_eq!((a.rng, a.dif, a.cnt), (b.rng, b.dif, b.cnt));
                }
            }
            // CDFs of the other sizes in every shape too, a default's 32768 included
            for round in 0..600 {
                let n = 5 + round % 12;
                let mut e: Vec<u16> = (1..n).map(|_| (next() >> 8) as u16 & 0x7FFF).collect();
                e.sort_unstable_by(|x, y| y.cmp(x));
                if round % 7 == 0 {
                    e[0] = 32768;
                }
                e.push((next() >> 8) as u16 % 33);
                let (mut cdf_a, mut cdf_b) = (e.clone(), e);
                for step_i in 0..16 {
                    let sa = a.symbol(&mut cdf_a);
                    let sb = ref_symbol(&mut b, &mut cdf_b);
                    assert_eq!(sa, sb, "n={n} round={round} adapt={adapt} step={step_i}");
                    assert_eq!(cdf_a, cdf_b, "cdf n={n} round={round} adapt={adapt} step={step_i}");
                    assert_eq!((a.rng, a.dif, a.cnt), (b.rng, b.dif, b.cnt));
                }
            }
            // Edge case: entry == 32768 and entry == 0, plus end-of-tile drain.
            let short = &bytes[..5];
            let mut sa = SymbolDecoder::new(short);
            let mut sb = SymbolDecoder::new(short);
            let mut c1 = [32768u16, 16384, 0, 0];
            let mut c2 = c1;
            for _ in 0..40 {
                assert_eq!(sa.symbol(&mut c1), ref_symbol(&mut sb, &mut c2));
                assert_eq!(c1, c2);
            }
        }
    }
}
