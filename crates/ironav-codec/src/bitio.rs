use ironav_core::{Error, Result};

#[cold]
#[inline(never)]
fn eof() -> Error {
    Error::invalid_input("frame ends unexpectedly")
}

/// 64-bit register-cached MSB-first bit reader over a byte slice.
pub struct BitReader<'a> {
    data: &'a [u8],
    off: usize,
    buf: u64,
    avail: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        let mut r = Self { data, off: 0, buf: 0, avail: 0 };
        r.refill();
        r
    }

    #[inline]
    fn refill(&mut self) {
        if self.avail >= 32 {
            return;
        }
        let rem = self.data.len() - self.off;
        if rem >= 4 {
            // SAFETY: `rem >= 4` guarantees `self.off + 4 <= self.data.len()`.
            let w = unsafe { u32::from_be_bytes(*(self.data.as_ptr().add(self.off) as *const [u8; 4])) } as u64;
            self.buf |= w << (32 - self.avail);
            self.off += 4;
            self.avail += 32;
        } else {
            while self.off < self.data.len() && self.avail <= 56 {
                self.buf |= (self.data[self.off] as u64) << (56 - self.avail);
                self.off += 1;
                self.avail += 8;
            }
        }
    }

    /// Read `n` (0..=32) bits.
    #[inline]
    pub fn read(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.avail < n {
            self.refill();
            if self.avail < n {
                return Err(eof());
            }
        }
        let v = (self.buf >> (64 - n)) as u32;
        self.buf <<= n;
        self.avail -= n;
        Ok(v)
    }

    /// The next `n` (0..=32) bits without consuming them; bits past the end read as zero.
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.avail >= n {
            return (self.buf >> (64 - n)) as u32;
        }
        let mut c = Self { data: self.data, off: self.off, buf: self.buf, avail: self.avail };
        c.refill();
        (c.buf >> (64 - n)) as u32
    }

    /// Read up to 33 bits as an unsigned value.
    #[inline]
    pub fn read_u64(&mut self, n: u32) -> Result<u64> {
        if n <= 32 {
            Ok(self.read(n)? as u64)
        } else {
            let hi = self.read(n - 32)? as u64;
            Ok((hi << 32) | self.read(32)? as u64)
        }
    }

    /// Read an `n`-bit two's-complement value.
    #[inline]
    pub fn read_signed(&mut self, n: u32) -> Result<i64> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read_u64(n)?;
        let shift = 64 - n;
        Ok(((v << shift) as i64) >> shift)
    }

    /// Count zero bits up to and including the next one bit; returns the zero count.
    #[inline]
    pub fn read_unary(&mut self) -> Result<u32> {
        let mut count = 0u32;
        loop {
            if self.avail < 32 {
                self.refill();
            }
            if self.avail == 0 {
                return Err(eof());
            }
            if self.buf != 0 {
                let lz = self.buf.leading_zeros();
                let step = lz + 1;
                if step > self.avail {
                    return Err(eof());
                }
                count += lz;
                self.buf = if step >= 64 { 0 } else { self.buf << step };
                self.avail -= step;
                return Ok(count);
            }
            count += self.avail;
            self.avail = 0;
        }
    }

    /// Read one Rice-coded signed residual (unary quotient + `k`-bit remainder, zigzag-decoded).
    #[inline]
    pub fn read_rice_signed(&mut self, k: u32) -> Result<i64> {
        if self.avail < 32 {
            self.refill();
        }
        if self.buf != 0 {
            let lz = self.buf.leading_zeros();
            let total = lz + 1 + k;
            if total <= self.avail {
                let rem = if k > 0 { (self.buf << (lz + 1)) >> (64 - k) } else { 0 };
                self.buf <<= total;
                self.avail -= total;
                let u = ((lz as u64) << k) | rem;
                return Ok((u >> 1) as i64 ^ -((u & 1) as i64));
            }
        }
        self.read_rice_signed_slow(k)
    }

    #[cold]
    #[inline(never)]
    fn read_rice_signed_slow(&mut self, k: u32) -> Result<i64> {
        let q = self.read_unary()? as u64;
        let r = if k > 0 { self.read(k)? as u64 } else { 0 };
        let u = (q << k) | r;
        Ok((u >> 1) as i64 ^ -((u & 1) as i64))
    }

    /// Decode an entire Rice partition into `dst` (`i32`), keeping reader state in CPU registers
    /// and specializing `k == 0` vs `k > 0` once outside the loop.
    #[inline]
    pub fn read_rice_partition_i32(&mut self, k: u32, dst: &mut [i32]) -> Result<()> {
        let ptr = self.data.as_ptr();
        let len = self.data.len();
        let mut off = self.off;
        let mut buf = self.buf;
        let mut avail = self.avail;

        if k == 0 {
            for slot in dst.iter_mut() {
                if avail < 32 && off + 4 <= len {
                    // SAFETY: `off + 4 <= len`.
                    let w = unsafe { u32::from_be_bytes(*(ptr.add(off) as *const [u8; 4])) } as u64;
                    buf |= w << (32 - avail);
                    off += 4;
                    avail += 32;
                }
                if buf != 0 {
                    let lz = buf.leading_zeros();
                    let total = lz + 1;
                    if total <= avail {
                        buf <<= total;
                        avail -= total;
                        let u = lz as u64;
                        *slot = ((u >> 1) as i64 ^ -((u & 1) as i64)) as i32;
                        continue;
                    }
                }
                self.off = off;
                self.buf = buf;
                self.avail = avail;
                *slot = self.read_rice_signed_slow(0)? as i32;
                off = self.off;
                buf = self.buf;
                avail = self.avail;
            }
        } else {
            let rshift = 64 - k;
            for slot in dst.iter_mut() {
                if avail < 32 && off + 4 <= len {
                    // SAFETY: `off + 4 <= len`.
                    let w = unsafe { u32::from_be_bytes(*(ptr.add(off) as *const [u8; 4])) } as u64;
                    buf |= w << (32 - avail);
                    off += 4;
                    avail += 32;
                }
                if buf != 0 {
                    let lz = buf.leading_zeros();
                    let total = lz + 1 + k;
                    if total <= avail {
                        let rem = (buf << (lz + 1)) >> rshift;
                        buf <<= total;
                        avail -= total;
                        let u = ((lz as u64) << k) | rem;
                        *slot = ((u >> 1) as i64 ^ -((u & 1) as i64)) as i32;
                        continue;
                    }
                }
                self.off = off;
                self.buf = buf;
                self.avail = avail;
                *slot = self.read_rice_signed_slow(k)? as i32;
                off = self.off;
                buf = self.buf;
                avail = self.avail;
            }
        }
        self.off = off;
        self.buf = buf;
        self.avail = avail;
        Ok(())
    }

    /// Decode an entire Rice partition into `dst` (`i64`) with register-cached reader state.
    #[inline]
    pub fn read_rice_partition_i64(&mut self, k: u32, dst: &mut [i64]) -> Result<()> {
        let ptr = self.data.as_ptr();
        let len = self.data.len();
        let mut off = self.off;
        let mut buf = self.buf;
        let mut avail = self.avail;

        if k == 0 {
            for slot in dst.iter_mut() {
                if avail < 32 && off + 4 <= len {
                    let w = unsafe { u32::from_be_bytes(*(ptr.add(off) as *const [u8; 4])) } as u64;
                    buf |= w << (32 - avail);
                    off += 4;
                    avail += 32;
                }
                if buf != 0 {
                    let lz = buf.leading_zeros();
                    let total = lz + 1;
                    if total <= avail {
                        buf <<= total;
                        avail -= total;
                        let u = lz as u64;
                        *slot = (u >> 1) as i64 ^ -((u & 1) as i64);
                        continue;
                    }
                }
                self.off = off;
                self.buf = buf;
                self.avail = avail;
                *slot = self.read_rice_signed_slow(0)?;
                off = self.off;
                buf = self.buf;
                avail = self.avail;
            }
        } else {
            let rshift = 64 - k;
            for slot in dst.iter_mut() {
                if avail < 32 && off + 4 <= len {
                    let w = unsafe { u32::from_be_bytes(*(ptr.add(off) as *const [u8; 4])) } as u64;
                    buf |= w << (32 - avail);
                    off += 4;
                    avail += 32;
                }
                if buf != 0 {
                    let lz = buf.leading_zeros();
                    let total = lz + 1 + k;
                    if total <= avail {
                        let rem = (buf << (lz + 1)) >> rshift;
                        buf <<= total;
                        avail -= total;
                        let u = ((lz as u64) << k) | rem;
                        *slot = (u >> 1) as i64 ^ -((u & 1) as i64);
                        continue;
                    }
                }
                self.off = off;
                self.buf = buf;
                self.avail = avail;
                *slot = self.read_rice_signed_slow(k)?;
                off = self.off;
                buf = self.buf;
                avail = self.avail;
            }
        }
        self.off = off;
        self.buf = buf;
        self.avail = avail;
        Ok(())
    }

    pub fn bit_pos(&self) -> usize {
        self.off * 8 - self.avail as usize
    }
}

/// MSB-first bit writer.
#[derive(Default)]
pub struct BitWriter {
    pub bytes: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self { bytes: Vec::with_capacity(cap), acc: 0, nbits: 0 }
    }

    /// Continue writing bit-packed data directly onto the end of an existing byte-aligned `Vec<u8>`.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self { bytes, acc: 0, nbits: 0 }
    }

    /// Write the low `n` (0..=32) bits of `v`.
    #[inline]
    pub fn write(&mut self, v: u64, n: u32) {
        debug_assert!(n <= 32);
        if n == 0 {
            return;
        }
        self.acc = (self.acc << n) | (v & ((1u64 << n) - 1));
        self.nbits += n;
        // Hand finished bytes over four at a time; at most 31 bits stay behind.
        if self.nbits >= 32 {
            self.nbits -= 32;
            self.bytes.extend_from_slice(&((self.acc >> self.nbits) as u32).to_be_bytes());
            self.acc &= (1u64 << self.nbits) - 1;
        }
    }

    #[inline]
    pub fn write_signed(&mut self, v: i64, n: u32) {
        self.write(v as u64, n);
    }

    /// `q` zero bits followed by a one bit.
    #[inline]
    pub fn write_unary(&mut self, mut q: u64) {
        while q >= 31 {
            self.write(0, 31);
            q -= 31;
        }
        self.write(1, q as u32 + 1);
    }

    /// Encode an entire Rice partition of signed `i32` residuals with register-local bit accumulation.
    #[inline]
    pub fn write_rice_partition_i32(&mut self, res: &[i32], k: u32) {
        let mask = (1u64 << k) - 1;
        let one_k = 1u64 << k;
        let mut acc = self.acc;
        let mut nbits = self.nbits;
        for &v in res {
            let v64 = v as i64;
            let u = ((v64 << 1) ^ (v64 >> 63)) as u64;
            let q = u >> k;
            let total = q + 1 + k as u64;
            if total <= 32 {
                let bits = total as u32;
                // `nbits <= 31` and `bits <= 32` -> `nbits + bits <= 63 < 64`.
                acc = (acc << bits) | (one_k | (u & mask));
                nbits += bits;
                if nbits >= 32 {
                    nbits -= 32;
                    self.bytes.extend_from_slice(&((acc >> nbits) as u32).to_be_bytes());
                    acc &= (1u64 << nbits) - 1;
                }
            } else {
                self.acc = acc;
                self.nbits = nbits;
                self.write_unary(q);
                self.write(u & mask, k);
                acc = self.acc;
                nbits = self.nbits;
            }
        }
        self.acc = acc;
        self.nbits = nbits;
    }

    /// Pad with zero bits to a byte boundary.
    pub fn align(&mut self) {
        self.write(0, (8 - self.nbits % 8) % 8);
        while self.nbits > 0 {
            self.nbits -= 8;
            self.bytes.push((self.acc >> self.nbits) as u8);
            self.acc &= (1u64 << self.nbits) - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_read_roundtrip() {
        let mut w = BitWriter::new();
        w.write(0b101, 3);
        w.write_signed(-5, 7);
        w.write_unary(70);
        w.write(0xABCDE, 20);
        w.write_signed(-1_000_000_000, 32);
        w.align();
        let mut r = BitReader::new(&w.bytes);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert_eq!(r.read_signed(7).unwrap(), -5);
        assert_eq!(r.read_unary().unwrap(), 70);
        assert_eq!(r.read(20).unwrap(), 0xABCDE);
        assert_eq!(r.read_signed(32).unwrap(), -1_000_000_000);
        assert!(r.read(32).is_err());
    }
}
