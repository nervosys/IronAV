use ironav_core::{Error, Result};

fn eof() -> Error {
    Error::invalid_input("frame ends unexpectedly")
}

/// 64-bit register-cached MSB-first bit reader over a byte slice.
pub struct BitReader<'a> {
    data: &'a [u8],
    off: usize,
    buf: u64,
    avail: u32,
    pos: usize,
    end: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        let mut r = Self { data, off: 0, buf: 0, avail: 0, pos: 0, end: data.len() * 8 };
        r.refill();
        r
    }

    #[inline]
    fn refill(&mut self) {
        if self.avail >= 32 {
            return;
        }
        let rem = self.data.len().saturating_sub(self.off);
        if rem >= 4 {
            let w = u32::from_be_bytes(self.data[self.off..self.off + 4].try_into().unwrap()) as u64;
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
        let nu = n as usize;
        if self.pos + nu > self.end {
            return Err(eof());
        }
        if self.avail < n {
            self.refill();
        }
        let v = (self.buf >> (64 - n)) as u32;
        self.buf = if n >= 64 { 0 } else { self.buf << n };
        self.avail -= n;
        self.pos += nu;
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
        let mut c = Self { data: self.data, off: self.off, buf: self.buf, avail: self.avail, pos: self.pos, end: self.end };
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
            if self.pos >= self.end {
                return Err(eof());
            }
            if self.avail < 32 {
                self.refill();
            }
            if self.buf != 0 {
                let lz = self.buf.leading_zeros();
                let step = lz + 1;
                if self.pos + lz as usize >= self.end {
                    return Err(eof());
                }
                count += lz;
                self.buf = if step >= 64 { 0 } else { self.buf << step };
                self.avail -= step;
                self.pos += step as usize;
                return Ok(count);
            }
            let step = self.avail;
            if step == 0 || self.pos + step as usize >= self.end {
                return Err(eof());
            }
            count += step;
            self.avail = 0;
            self.pos += step as usize;
        }
    }

    /// Read one Rice-coded signed residual (unary quotient + `k`-bit remainder, zigzag-decoded).
    #[inline]
    pub fn read_rice_signed(&mut self, k: u32) -> Result<i64> {
        if self.avail < 32 {
            self.refill();
        }
        // Fast path: quotient + 1 + k fits inside the currently buffered register bits.
        if self.buf != 0 {
            let lz = self.buf.leading_zeros();
            let total = lz + 1 + k;
            if total <= self.avail {
                let rem = if k > 0 { (self.buf << (lz + 1)) >> (64 - k) } else { 0 };
                self.buf = if total >= 64 { 0 } else { self.buf << total };
                self.avail -= total;
                self.pos += total as usize;
                let u = ((lz as u64) << k) | rem;
                return Ok((u >> 1) as i64 ^ -((u & 1) as i64));
            }
        }
        let q = self.read_unary()? as u64;
        let r = if k > 0 { self.read(k)? as u64 } else { 0 };
        let u = (q << k) | r;
        Ok((u >> 1) as i64 ^ -((u & 1) as i64))
    }

    pub fn bit_pos(&self) -> usize {
        self.pos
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

    /// Write the low `n` (0..=32) bits of `v`.
    #[inline]
    pub fn write(&mut self, v: u64, n: u32) {
        debug_assert!(n <= 32);
        if n == 0 {
            return;
        }
        self.acc = (self.acc << n) | (v & ((1u64 << n) - 1));
        self.nbits += n;
        // Hand finished bytes over four at a time; at most 7 bits stay behind.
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
