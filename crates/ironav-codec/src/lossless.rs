//! What the Huffman based lossless video decoders (HuffYUV, Ut Video) share: a bit reader and a prefix code reader.

use ironav_core::{Error, Result};

pub(crate) const FAST_BITS: u32 = 12;

/// Most significant bit first, zeros after the end.
pub(crate) struct Bits<'a> {
    pub d: &'a [u8],
    pub pos: usize,
}

impl<'a> Bits<'a> {
    pub fn peek32(&self) -> u32 {
        let byte = self.pos >> 3;
        let mut v = 0u64;
        for i in 0..5 {
            v = v << 8 | *self.d.get(byte + i).unwrap_or(&0) as u64;
        }
        (v >> (8 - (self.pos & 7))) as u32
    }
    pub fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.pos += n as usize;
        v
    }
}

/// A prefix code: a table for the first 12 bits, and the longer codes by length.
pub(crate) struct Vlc {
    fast: Vec<u32>,
    /// `slow[len - FAST_BITS - 1]`: the `(code, symbol)` pairs of that length, sorted by code.
    slow: Vec<Vec<(u32, u16)>>,
}

impl Vlc {
    /// `len[s]` and `bits[s]`: the length and code of symbol `s`; a length of zero leaves the symbol out.
    pub fn new(len: &[u8], bits: &[u32]) -> Vlc {
        let mut fast = vec![0u32; 1 << FAST_BITS];
        let mut slow: Vec<Vec<(u32, u16)>> = vec![Vec::new(); 32 - FAST_BITS as usize];
        for (sym, (&l, &code)) in len.iter().zip(bits).enumerate() {
            let l = l as u32;
            if l == 0 || l > 32 {
                continue;
            }
            if l <= FAST_BITS {
                let start = (code << (FAST_BITS - l)) as usize;
                let n = 1usize << (FAST_BITS - l);
                for e in fast.iter_mut().skip(start).take(n) {
                    *e = (sym as u32) << 8 | l;
                }
            } else {
                slow[(l - FAST_BITS - 1) as usize].push((code, sym as u16));
            }
        }
        for s in slow.iter_mut() {
            s.sort_unstable();
        }
        Vlc { fast, slow }
    }

    pub fn read(&self, gb: &mut Bits) -> Result<u32> {
        let w = gb.peek32();
        let e = self.fast[(w >> (32 - FAST_BITS)) as usize];
        if e != 0 {
            gb.pos += (e & 0xFF) as usize;
            return Ok(e >> 8);
        }
        for (i, s) in self.slow.iter().enumerate() {
            if s.is_empty() {
                continue;
            }
            let l = FAST_BITS + 1 + i as u32;
            let code = w >> (32 - l);
            if let Ok(at) = s.binary_search_by_key(&code, |&(c, _)| c) {
                gb.pos += l as usize;
                return Ok(s[at].1 as u32);
            }
        }
        Err(Error::invalid_input("a code is not in the table"))
    }
}

/// The bytes of `d` with each 32-bit word's bytes reversed (a final partial word is padded with zeros):
/// both codecs store their bits as little-endian words that are read most significant bit first.
pub(crate) fn swap_words(d: &[u8]) -> Vec<u8> {
    let mut v = d.to_vec();
    while !v.len().is_multiple_of(4) {
        v.push(0);
    }
    for c in v.as_chunks_mut::<4>().0 {
        c.reverse();
    }
    v
}
