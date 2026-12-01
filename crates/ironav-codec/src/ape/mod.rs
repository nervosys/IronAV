//! Monkey's Audio (APE): lossless 8, 16 and 24-bit audio, mono or stereo, decoded as FFmpeg's `ape`
//! decoder does, sample for sample. Every file version FFmpeg reads (3.80 to 3.99) is here: the
//! old Rice-coded entropy stage (before 3.86 and from 3.86 to 3.89), the range coder of 3.90 and on
//! (its symbol models of 3.97 and 3.98), the first predictors (before 3.93), the 32-bit predictor of
//! 3.93 to 3.949 and the 64-bit one with its interim pass of 3.95 and on; the four compression
//! levels 2000 to 5000 and the fast one, 1000, with their long filters and adaptive filters.
//!
//! A packet is a frame, as FFmpeg's demuxer makes it: the number of blocks (samples a channel) and
//! the bit skip, each a little-endian 32-bit word, then the frame's bytes. A frame longer than
//! 4608 blocks (from 3.93 on) is decoded in pieces, each one a decoded output frame, as FFmpeg does.
//! Frames are independent of one another except for the interim-mode switch of 24-bit files, which
//! persists across frames as in FFmpeg. The CRC is not checked, as FFmpeg does not unless asked.
//!
//! The output is interleaved f64 in [-1, 1): 8-bit samples as unsigned bytes, 16-bit as integers,
//! 24-bit as FFmpeg's 32-bit samples (the 24-bit value shifted up by eight), so each is exact.
//! A damaged frame is refused (an error, as FFmpeg's decoder reports one, with the frames of the
//! same packet that were decoded before the damage kept); a frame whose range coder runs past its
//! data is an error too.

use ironav_core::{AudioFrame, Decoder, Error, ErrorCode, Frame, Packet, Result, StreamInfo, StreamParams};

/// The bytes of a packet's header: the block count, then the bit skip, both little-endian 32-bit.
pub const PACKET_HEADER_LEN: usize = 8;

/// The bytes of the stream's extradata: the file version, the compression level and the format
/// flags, each a little-endian 16-bit value (as FFmpeg's demuxer writes them).
pub const EXTRADATA_LEN: usize = 6;

/// The most blocks a frame may hold. A real frame holds at most 4 * 73728; a larger count is damage.
pub const MAX_BLOCKS: u32 = 1 << 20;

/// The most blocks decoded per output frame from file version 3.93 on (FFmpeg's default `max_samples`).
const BLOCKS_PER_LOOP: u32 = 4608;

const MAX_CHANNELS: u16 = 2;
const HISTORY_SIZE: usize = 512;
const PREDICTOR_SIZE: usize = 50;
const YDELAYA: usize = 18 + 8 * 4;
const YDELAYB: usize = 18 + 8 * 3;
const XDELAYA: usize = 18 + 8 * 2;
const XDELAYB: usize = 18 + 8;
const YADAPTCOEFFSA: usize = 18;
const XADAPTCOEFFSA: usize = 14;
const YADAPTCOEFFSB: usize = 10;
const XADAPTCOEFFSB: usize = 5;
const MODEL_ELEMENTS: i32 = 64;
const MIN_CACHE_BITS: u32 = 25;
/// FFmpeg's `AVERROR_INVALIDDATA`, which its Rice decoders store as a sample when a code is out of range.
const AVERROR_INVALIDDATA: i32 = -1094995529;

const FRAMECODE_STEREO_SILENCE: u32 = 3;
const FRAMECODE_PSEUDO_STEREO: u32 = 4;

/// Filter orders and fraction bits by compression level (index: level / 1000).
const FILTER_ORDERS: [[usize; 3]; 5] = [[0, 0, 0], [16, 0, 0], [64, 0, 0], [32, 256, 0], [16, 256, 1280]];
const FILTER_FRACBITS: [[u32; 3]; 5] = [[0, 0, 0], [11, 0, 0], [11, 0, 0], [10, 13, 0], [11, 13, 15]];

const COUNTS_3970: [u16; 22] = [0, 14824, 28224, 39348, 47855, 53994, 58171, 60926, 62682, 63786, 64463, 64878, 65126, 65276, 65365, 65419, 65450, 65469, 65480, 65487, 65491, 65493];
const COUNTS_DIFF_3970: [u16; 21] = [14824, 13400, 11124, 8507, 6139, 4177, 2755, 1756, 1104, 677, 415, 248, 150, 89, 54, 31, 19, 11, 7, 4, 2];
const COUNTS_3980: [u16; 22] = [0, 19578, 36160, 48417, 56323, 60899, 63265, 64435, 64971, 65232, 65351, 65416, 65447, 65466, 65476, 65482, 65485, 65488, 65490, 65491, 65492, 65493];
const COUNTS_DIFF_3980: [u16; 21] = [19578, 16582, 12257, 7906, 4576, 2366, 1170, 536, 261, 119, 65, 31, 19, 10, 6, 3, 3, 2, 1, 1, 1];

const INITIAL_COEFFS_FAST_3320: [u32; 1] = [375];
const INITIAL_COEFFS_A_3800: [u32; 3] = [64, 115, 64];
const INITIAL_COEFFS_B_3800: [u32; 2] = [740, 0];
const INITIAL_COEFFS_3930: [i32; 4] = [360, 317, -109, 98];

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("APE: {msg}"))
}

fn apesign(x: i32) -> i32 {
    (x < 0) as i32 - (x > 0) as i32
}

/// `get_k`: the bit length of a sum (0 for 0).
fn get_k(ksum: u32) -> u32 {
    if ksum == 0 {
        0
    } else {
        32 - ksum.leading_zeros()
    }
}

/// The fields of the extradata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extra {
    pub version: u16,
    pub level: u16,
    pub flags: u16,
}

impl Extra {
    /// Parses and checks the extradata.
    pub fn parse(b: &[u8]) -> Result<Extra> {
        if b.len() != EXTRADATA_LEN {
            return Err(bad("the extradata is not 6 bytes"));
        }
        let e = Extra { version: u16::from_le_bytes([b[0], b[1]]), level: u16::from_le_bytes([b[2], b[3]]), flags: u16::from_le_bytes([b[4], b[5]]) };
        if !e.level.is_multiple_of(1000) || !(1000..=5000).contains(&e.level) {
            return Err(bad(format!("compression level {} is not one there is", e.level)));
        }
        if e.version < 3930 && e.level == 5000 {
            return Err(bad(format!("compression level {} is not in version {}", e.level, e.version)));
        }
        Ok(e)
    }

    /// The extradata bytes for these fields.
    pub fn to_bytes(self) -> [u8; EXTRADATA_LEN] {
        let (v, l, f) = (self.version.to_le_bytes(), self.level.to_le_bytes(), self.flags.to_le_bytes());
        [v[0], v[1], l[0], l[1], f[0], f[1]]
    }
}

/// The sample depth the format flags give: 8 (flag 1), 24 (flag 8) or else 16, as FFmpeg's demuxer does.
pub fn depth_of_flags(flags: u16) -> u16 {
    if flags & 1 != 0 {
        8
    } else if flags & 8 != 0 {
        24
    } else {
        16
    }
}

/// The range decoder's state (FFmpeg's `APERangecoder`).
#[derive(Clone, Copy, Default)]
struct Rc {
    low: u32,
    range: u32,
    help: u32,
    buffer: u32,
}

/// An adaptive Rice parameter (`APERice`).
#[derive(Clone, Copy, Default)]
struct Rice {
    k: u32,
    ksum: u32,
}

fn update_rice(r: &mut Rice, x: u32) {
    let lim = if r.k != 0 { 1u32.wrapping_shl(r.k + 4) } else { 0 };
    r.ksum = r.ksum.wrapping_add(x.wrapping_add(1) / 2).wrapping_sub(r.ksum.wrapping_add(16) >> 5);
    if r.ksum < lim {
        r.k -= 1;
    } else if r.k < 24 && r.ksum >= 1u32 << (r.k + 5) {
        r.k += 1;
    }
}

/// The folding of a coded value to a signed one: 0, -1, 1, -2, ... to 1, 2, ... as FFmpeg does.
fn unfold(x: u32) -> i32 {
    ((x >> 1) ^ ((x & 1).wrapping_sub(1))).wrapping_add(1) as i32
}

/// The folding of a signed value, as the old Rice decoder does it (its shift is arithmetic).
fn unfold_signed(v: i32) -> i32 {
    ((v >> 1) ^ ((v & 1) - 1)).wrapping_add(1)
}

/// The predictor state of files before 3.93 (`APEPredictor`).
#[derive(Clone, Copy)]
struct Pred32 {
    buf: usize,
    last_a: [i32; 2],
    filter_a: [i32; 2],
    filter_b: [i32; 2],
    coeffs_a: [[u32; 4]; 2],
    coeffs_b: [[u32; 5]; 2],
    hist: [i32; HISTORY_SIZE + PREDICTOR_SIZE],
    sample_pos: u32,
}

/// The 64-bit predictor state of files from 3.93 on (`APEPredictor64`).
#[derive(Clone, Copy)]
struct Pred64 {
    buf: usize,
    last_a: [i64; 2],
    filter_a: [i64; 2],
    filter_b: [i64; 2],
    coeffs_a: [[u64; 4]; 2],
    coeffs_b: [[u64; 5]; 2],
    hist: [i64; HISTORY_SIZE + PREDICTOR_SIZE],
}

/// `filter_fast_3320`.
fn fast_3320(p: &mut Pred32, decoded: i32, f: usize, da: usize) -> i32 {
    let b = p.buf;
    p.hist[b + da] = p.last_a[f];
    if p.sample_pos < 3 {
        p.last_a[f] = decoded;
        p.filter_a[f] = decoded;
        return decoded;
    }
    let pa = p.hist[b + da].wrapping_mul(2).wrapping_sub(p.hist[b + da - 1]);
    p.last_a[f] = decoded.wrapping_add(pa.wrapping_mul(p.coeffs_a[f][0] as i32) >> 9);
    if (decoded ^ pa) > 0 {
        p.coeffs_a[f][0] = p.coeffs_a[f][0].wrapping_add(1);
    } else {
        p.coeffs_a[f][0] = p.coeffs_a[f][0].wrapping_sub(1);
    }
    p.filter_a[f] = p.filter_a[f].wrapping_add(p.last_a[f]);
    p.filter_a[f]
}

/// `filter_3800`.
#[allow(clippy::too_many_arguments)]
fn filter_3800(p: &mut Pred32, decoded: i32, f: usize, da: usize, db: usize, start: u32, shift: u32) -> i32 {
    let b = p.buf;
    p.hist[b + da] = p.last_a[f];
    p.hist[b + db] = p.filter_b[f];
    if p.sample_pos < start {
        let pa = decoded.wrapping_add(p.filter_a[f]);
        p.last_a[f] = decoded;
        p.filter_b[f] = decoded;
        p.filter_a[f] = pa;
        return pa;
    }
    let (ha, hb) = (&p.hist, &p.hist);
    let d2 = ha[b + da];
    let d1 = ha[b + da].wrapping_sub(ha[b + da - 1]).wrapping_mul(2);
    let d0 = ha[b + da].wrapping_add(ha[b + da - 2].wrapping_sub(ha[b + da - 1]).wrapping_mul(8));
    let d3 = hb[b + db].wrapping_mul(2).wrapping_sub(hb[b + db - 1]);
    let d4 = hb[b + db];

    let ca = p.coeffs_a[f];
    let pa = (d0 as u32).wrapping_mul(ca[0]).wrapping_add((d1 as u32).wrapping_mul(ca[1])).wrapping_add((d2 as u32).wrapping_mul(ca[2])) as i32;

    let sign = apesign(decoded);
    p.coeffs_a[f][0] = p.coeffs_a[f][0].wrapping_add((((d0 >> 30) & 2) - 1).wrapping_mul(sign) as u32);
    p.coeffs_a[f][1] = p.coeffs_a[f][1].wrapping_add((((d1 >> 28) & 8) - 4).wrapping_mul(sign) as u32);
    p.coeffs_a[f][2] = p.coeffs_a[f][2].wrapping_add((((d2 >> 28) & 8) - 4).wrapping_mul(sign) as u32);

    let cb = p.coeffs_b[f];
    let pb = (d3 as u32).wrapping_mul(cb[0]).wrapping_sub((d4 as u32).wrapping_mul(cb[1])) as i32;
    p.last_a[f] = decoded.wrapping_add(pa >> 11);
    let sign = apesign(p.last_a[f]);
    p.coeffs_b[f][0] = p.coeffs_b[f][0].wrapping_add((((d3 >> 29) & 4) - 2).wrapping_mul(sign) as u32);
    p.coeffs_b[f][1] = p.coeffs_b[f][1].wrapping_sub((((d4 >> 30) & 2) - 1).wrapping_mul(sign) as u32);

    p.filter_b[f] = p.last_a[f].wrapping_add((pb >> shift) as u32 as i32);
    p.filter_a[f] = p.filter_b[f].wrapping_add(((p.filter_a[f] as u32).wrapping_mul(31) as i32) >> 5);
    p.filter_a[f]
}

/// `long_filter_high_3800`, over the whole buffer.
fn long_filter_high_3800(buffer: &mut [i32], order: usize, shift: u32) {
    let length = buffer.len();
    if order >= length {
        return;
    }
    let mut coeffs = [0i32; 256];
    let mut delay = [0i32; 512];
    let mut dp = 0usize;
    delay[..order].copy_from_slice(&buffer[..order]);
    for i in order..length {
        let mut dotprod: i32 = 0;
        let sign = apesign(buffer[i]);
        if sign == 1 {
            for j in 0..order {
                dotprod = dotprod.wrapping_add(delay[dp + j].wrapping_mul(coeffs[j]));
                coeffs[j] = coeffs[j].wrapping_add((delay[dp + j] >> 31) | 1);
            }
        } else if sign == -1 {
            for j in 0..order {
                dotprod = dotprod.wrapping_add(delay[dp + j].wrapping_mul(coeffs[j]));
                coeffs[j] = coeffs[j].wrapping_sub((delay[dp + j] >> 31) | 1);
            }
        } else {
            for j in 0..order {
                dotprod = dotprod.wrapping_add(delay[dp + j].wrapping_mul(coeffs[j]));
            }
        }
        buffer[i] = buffer[i].wrapping_sub((dotprod >> shift) as u32 as i32);
        dp += 1;
        delay[dp + order - 1] = buffer[i];
        if dp == 256 {
            delay.copy_within(256..512, 0);
            dp = 0;
        }
    }
}

/// `long_filter_ehigh_3830`, over the whole buffer.
fn long_filter_ehigh_3830(buffer: &mut [i32]) {
    let mut delay = [0i32; 8];
    let mut coeffs = [0u32; 8];
    for x in buffer.iter_mut() {
        let mut dotprod: i32 = 0;
        let sign = apesign(*x);
        for j in (0..8).rev() {
            dotprod = dotprod.wrapping_add(delay[j].wrapping_mul(coeffs[j] as i32));
            coeffs[j] = coeffs[j].wrapping_add((((delay[j] >> 31) | 1).wrapping_mul(sign)) as u32);
        }
        for j in (1..8).rev() {
            delay[j] = delay[j - 1];
        }
        delay[0] = *x;
        *x = x.wrapping_sub((dotprod >> 9) as u32 as i32);
    }
}

/// `predictor_update_3930`.
fn update_3930(p: &mut Pred32, decoded: i32, f: usize, da: usize) -> i32 {
    let b = p.buf;
    p.hist[b + da] = p.last_a[f];
    let d0 = p.hist[b + da] as u32;
    let d1 = (p.hist[b + da] as u32).wrapping_sub(p.hist[b + da - 1] as u32);
    let d2 = (p.hist[b + da - 1] as u32).wrapping_sub(p.hist[b + da - 2] as u32);
    let d3 = (p.hist[b + da - 2] as u32).wrapping_sub(p.hist[b + da - 3] as u32);
    let c = p.coeffs_a[f];
    let pa = d0.wrapping_mul(c[0]).wrapping_add(d1.wrapping_mul(c[1])).wrapping_add(d2.wrapping_mul(c[2])).wrapping_add(d3.wrapping_mul(c[3])) as i32;
    p.last_a[f] = decoded.wrapping_add(pa >> 9);
    p.filter_a[f] = p.last_a[f].wrapping_add(((p.filter_a[f] as u32).wrapping_mul(31) as i32) >> 5);
    let sign = apesign(decoded);
    let s = |d: u32| (((d as i32) < 0) as i32 * 2 - 1).wrapping_mul(sign) as u32;
    p.coeffs_a[f][0] = p.coeffs_a[f][0].wrapping_add(s(d0));
    p.coeffs_a[f][1] = p.coeffs_a[f][1].wrapping_add(s(d1));
    p.coeffs_a[f][2] = p.coeffs_a[f][2].wrapping_add(s(d2));
    p.coeffs_a[f][3] = p.coeffs_a[f][3].wrapping_add(s(d3));
    p.filter_a[f]
}

/// `predictor_update_filter` (the 64-bit predictor of 3.95 and on). `interim` is the path with
/// the wider prediction (`interim_mode >= 1`).
#[allow(clippy::too_many_arguments)]
fn update_filter(p: &mut Pred64, decoded: i32, f: usize, da: usize, db: usize, aa: usize, ab: usize, interim: bool) -> i32 {
    let b = p.buf;
    p.hist[b + da] = p.last_a[f];
    p.hist[b + aa] = apesign(p.hist[b + da] as i32) as i64;
    p.hist[b + da - 1] = p.hist[b + da].wrapping_sub(p.hist[b + da - 1]);
    p.hist[b + aa - 1] = apesign(p.hist[b + da - 1] as i32) as i64;

    let c = p.coeffs_a[f];
    let h = |i: usize| p.hist[b + i] as u64;
    let pa = h(da).wrapping_mul(c[0]).wrapping_add(h(da - 1).wrapping_mul(c[1])).wrapping_add(h(da - 2).wrapping_mul(c[2])).wrapping_add(h(da - 3).wrapping_mul(c[3])) as i64;

    // a scaled first-order filter compression of the other filter's output
    let other = p.filter_a[f ^ 1];
    p.hist[b + db] = other.wrapping_sub((p.filter_b[f].wrapping_mul(31)) >> 5);
    p.hist[b + ab] = apesign(p.hist[b + db] as i32) as i64;
    p.hist[b + db - 1] = p.hist[b + db].wrapping_sub(p.hist[b + db - 1]);
    p.hist[b + ab - 1] = apesign(p.hist[b + db - 1] as i32) as i64;
    p.filter_b[f] = other;

    let cb = p.coeffs_b[f];
    let hb = |i: usize| p.hist[b + i] as u64;
    let pb = hb(db).wrapping_mul(cb[0]).wrapping_add(hb(db - 1).wrapping_mul(cb[1])).wrapping_add(hb(db - 2).wrapping_mul(cb[2])).wrapping_add(hb(db - 3).wrapping_mul(cb[3])).wrapping_add(hb(db - 4).wrapping_mul(cb[4])) as i64;

    if !interim {
        let pa32 = pa as i32;
        let pb32 = pb as i32;
        let s = (pa32 as i64 + ((pb32 as i64) >> 1)) as i32;
        p.last_a[f] = (decoded as u32).wrapping_add((s >> 10) as u32) as i32 as i64;
    } else {
        p.last_a[f] = (decoded as i64).wrapping_add((((pa as u64).wrapping_add((pb >> 1) as u64)) as i64) >> 10);
    }
    p.filter_a[f] = p.last_a[f].wrapping_add((p.filter_a[f].wrapping_mul(31)) >> 5);

    let sign = apesign(decoded) as i64;
    for k in 0..4 {
        p.coeffs_a[f][k] = p.coeffs_a[f][k].wrapping_add((p.hist[b + aa - k].wrapping_mul(sign)) as u64);
    }
    for k in 0..5 {
        p.coeffs_b[f][k] = p.coeffs_b[f][k].wrapping_add((p.hist[b + ab - k].wrapping_mul(sign)) as u64);
    }
    p.filter_a[f] as i32
}

/// One adaptive NN filter's state for one channel: its delay and adaptation positions in the
/// level's buffer, and the running average of the residual (`APEFilter`).
#[derive(Clone, Copy, Default)]
struct Chan {
    delay: usize,
    adapt: usize,
    avg: u32,
}

/// One filter level of a compression level: its order, its fraction bits and the buffer both
/// channels' filters live in.
struct Level {
    order: usize,
    fracbits: u32,
    buf: Vec<i16>,
    ch: [Chan; 2],
}

impl Level {
    fn new(order: usize, fracbits: u32) -> Level {
        let span = 3 * order + HISTORY_SIZE;
        let mut l = Level { order, fracbits, buf: vec![0; 2 * span], ch: [Chan::default(); 2] };
        l.reset();
        l
    }

    /// `init_filter`: the coefficients and history of both channels start at zero.
    fn reset(&mut self) {
        self.buf.fill(0);
        let span = 3 * self.order + HISTORY_SIZE;
        for (i, c) in self.ch.iter_mut().enumerate() {
            let base = i * span;
            *c = Chan { delay: base + 3 * self.order, adapt: base + 2 * self.order, avg: 0 };
        }
    }
}

/// `do_apply_filter` for one channel: `data` is filtered in place, and the filter's history and
/// adaptation are updated.
fn apply_chan(buf: &mut [i16], ch: &mut Chan, base: usize, order: usize, fracbits: u32, version: u32, data: &mut [i32]) {
    let hist = base + order;
    let span_end = hist + HISTORY_SIZE + 2 * order;
    for x in data.iter_mut() {
        let mul = apesign(*x);
        let (c, d, a) = (base, ch.delay - order, ch.adapt - order);
        let mut res: u32 = 0;
        for k in 0..order {
            let v1 = buf[c + k] as i32;
            res = res.wrapping_add((v1 * buf[d + k] as i32) as u32);
            buf[c + k] = (v1 + mul * buf[a + k] as i32) as i16;
        }
        // round the scalar product to the fraction bits, then add the sample back
        let mut r = ((res as i32 as i64 + (1i64 << (fracbits - 1))) >> fracbits) as i32;
        r = (r as u32).wrapping_add(*x as u32) as i32;
        *x = r;

        buf[ch.delay] = r.clamp(-32768, 32767) as i16;
        ch.delay += 1;

        if version < 3980 {
            buf[ch.adapt] = if r == 0 { 0 } else { ((r >> 28) & 8) - 4 } as i16;
            buf[ch.adapt - 4] >>= 1;
            buf[ch.adapt - 8] >>= 1;
        } else {
            let absres = r.unsigned_abs();
            if absres != 0 {
                let avg = ch.avg;
                let s = (absres as i64 > avg as i64 * 3) as u32 + (absres > avg.wrapping_add(avg / 3)) as u32;
                buf[ch.adapt] = (apesign(r) * (8i32 << s)) as i16;
            } else {
                buf[ch.adapt] = 0;
            }
            ch.avg = ch.avg.wrapping_add((absres.wrapping_sub(ch.avg) as i32 / 16) as u32);
            buf[ch.adapt - 1] >>= 1;
            buf[ch.adapt - 2] >>= 1;
            buf[ch.adapt - 8] >>= 1;
        }
        ch.adapt += 1;

        if ch.delay == span_end {
            buf.copy_within(ch.delay - 2 * order..ch.delay, hist);
            ch.delay = hist + 2 * order;
            ch.adapt = hist + order;
        }
    }
}

/// The Monkey's Audio decoder. It holds what FFmpeg's `APEContext` holds, and each packet is a frame.
pub struct ApeDecoder {
    sample_rate: u32,
    channels: usize,
    bps: u16,
    version: u32,
    level: u32,
    /// the stereo interim switch of 24-bit files; it persists across frames, as in FFmpeg
    interim_mode: i32,
    pred32: Pred32,
    pred64: Pred64,
    levels: Vec<Level>,
    // the frame in hand
    data: Vec<u8>,
    ptr: usize,
    bitpos: usize,
    rc: Rc,
    rice: [Rice; 2],
    frameflags: u32,
    samples: u32,
    error: bool,
    dec: [Vec<i32>; 2],
    interim: [Vec<i32>; 2],
    /// a frame's samples are returned in pieces of this many blocks (`max_samples`)
    blocks_per_loop: u32,
}

impl ApeDecoder {
    /// A decoder for a stream whose extradata is the file's fields (see [`Extra`]).
    pub fn new(s: &StreamInfo) -> Result<Self> {
        let e = Extra::parse(&s.extradata)?;
        let (sample_rate, channels) = match s.params {
            StreamParams::Audio { sample_rate, channels } => (sample_rate, channels),
            _ => return Err(bad("the stream is not audio")),
        };
        if channels == 0 || channels > MAX_CHANNELS {
            return Err(bad(format!("{channels} channels (mono and stereo are supported)")));
        }
        let bps = match s.bits {
            Some(b @ (8 | 16 | 24)) => b as u16,
            other => return Err(Error::new(ErrorCode::UnsupportedCodec, format!("APE: {other:?} bits a sample is not supported (8, 16 and 24 are)"))),
        };
        let fset = (e.level / 1000 - 1) as usize;
        let mut levels = Vec::new();
        for i in 0..3 {
            if FILTER_ORDERS[fset][i] == 0 {
                break;
            }
            levels.push(Level::new(FILTER_ORDERS[fset][i], FILTER_FRACBITS[fset][i]));
        }
        let mut d = Self {
            sample_rate,
            channels: channels as usize,
            bps,
            version: e.version as u32,
            level: e.level as u32,
            interim_mode: if bps == 24 { -1 } else { 0 },
            pred32: Pred32 { buf: 0, last_a: [0; 2], filter_a: [0; 2], filter_b: [0; 2], coeffs_a: [[0; 4]; 2], coeffs_b: [[0; 5]; 2], hist: [0; HISTORY_SIZE + PREDICTOR_SIZE], sample_pos: 0 },
            pred64: Pred64 { buf: 0, last_a: [0; 2], filter_a: [0; 2], filter_b: [0; 2], coeffs_a: [[0; 4]; 2], coeffs_b: [[0; 5]; 2], hist: [0; HISTORY_SIZE + PREDICTOR_SIZE] },
            levels,
            data: Vec::new(),
            ptr: 0,
            bitpos: 0,
            rc: Rc::default(),
            rice: [Rice::default(); 2],
            frameflags: 0,
            samples: 0,
            error: false,
            dec: [Vec::new(), Vec::new()],
            interim: [Vec::new(), Vec::new()],
            blocks_per_loop: BLOCKS_PER_LOOP,
        };
        d.reset_predictors();
        Ok(d)
    }

    fn reset_predictors(&mut self) {
        // as init_predictor_decoder: the history's first entries and the coefficients set here are
        // cleared or set, the rest keep what they held
        let v = self.version;
        let level = self.level;
        let p = &mut self.pred32;
        p.hist[..PREDICTOR_SIZE].fill(0);
        p.buf = 0;
        if v < 3930 {
            if level == 1000 {
                p.coeffs_a[0][0] = INITIAL_COEFFS_FAST_3320[0];
                p.coeffs_a[1][0] = INITIAL_COEFFS_FAST_3320[0];
            } else {
                p.coeffs_a[0][..3].copy_from_slice(&INITIAL_COEFFS_A_3800);
                p.coeffs_a[1][..3].copy_from_slice(&INITIAL_COEFFS_A_3800);
            }
        } else {
            for (i, c) in INITIAL_COEFFS_3930.iter().enumerate() {
                p.coeffs_a[0][i] = *c as u32;
                p.coeffs_a[1][i] = *c as u32;
            }
        }
        p.coeffs_b = [[0; 5]; 2];
        if v < 3930 {
            p.coeffs_b[0][..2].copy_from_slice(&INITIAL_COEFFS_B_3800);
            p.coeffs_b[1][..2].copy_from_slice(&INITIAL_COEFFS_B_3800);
        }
        p.filter_a = [0; 2];
        p.filter_b = [0; 2];
        p.last_a = [0; 2];
        p.sample_pos = 0;

        let q = &mut self.pred64;
        q.hist[..PREDICTOR_SIZE].fill(0);
        q.buf = 0;
        if v >= 3930 {
            for (i, c) in INITIAL_COEFFS_3930.iter().enumerate() {
                q.coeffs_a[0][i] = *c as i64 as u64;
                q.coeffs_a[1][i] = *c as i64 as u64;
            }
        }
        q.coeffs_b = [[0; 5]; 2];
        q.filter_a = [0; 2];
        q.filter_b = [0; 2];
        q.last_a = [0; 2];
    }

    // ----- the bit reader and the range decoder, over the frame's bytes -----

    fn bits_left(&self) -> u64 {
        (self.data.len() as u64 * 8).saturating_sub(self.bitpos as u64)
    }

    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v: u64 = 0;
        let mut left = n;
        while left > 0 {
            let byte = self.data.get(self.bitpos >> 3).copied().unwrap_or(0) as u32;
            let off = (self.bitpos & 7) as u32;
            let avail = 8 - off;
            let take = avail.min(left);
            let bits = (byte >> (avail - take)) & ((1 << take) - 1);
            v = (v << take) | bits as u64;
            self.bitpos += take as usize;
            left -= take;
        }
        v as u32
    }

    /// `get_unary(gb, 1, get_bits_left(gb))` on the frame's bits.
    fn get_unary(&mut self) -> u32 {
        let len = self.bits_left();
        let mut i = 0u64;
        while i < len && self.get_bits(1) != 1 {
            i += 1;
        }
        i as u32
    }

    fn rc_start(&mut self) {
        self.rc.buffer = self.data.get(self.ptr).copied().unwrap_or(0) as u32;
        self.ptr += 1;
        self.rc.low = self.rc.buffer >> (8 - 7);
        self.rc.range = 1 << 7;
    }

    fn rc_normalize(&mut self) {
        while self.rc.range <= 1 << 23 {
            if self.rc.range == 0 {
                self.error = true;
                return;
            }
            self.rc.buffer <<= 8;
            if self.ptr < self.data.len() {
                self.rc.buffer = self.rc.buffer.wrapping_add(self.data[self.ptr] as u32);
                self.ptr += 1;
            } else {
                self.error = true;
            }
            self.rc.low = (self.rc.low << 8) | ((self.rc.buffer >> 1) & 0xFF);
            self.rc.range <<= 8;
        }
    }

    fn rc_culfreq(&mut self, tot_f: u32) -> u32 {
        self.rc_normalize();
        if tot_f == 0 {
            self.error = true;
            return 0;
        }
        self.rc.help = self.rc.range / tot_f;
        if self.rc.help == 0 {
            self.error = true;
            return 0;
        }
        self.rc.low / self.rc.help
    }

    fn rc_culshift(&mut self, shift: u32) -> u32 {
        self.rc_normalize();
        self.rc.help = self.rc.range >> shift;
        if self.rc.help == 0 {
            self.error = true;
            return 0;
        }
        self.rc.low / self.rc.help
    }

    fn rc_update(&mut self, sy_f: u32, lt_f: u32) {
        self.rc.low = self.rc.low.wrapping_sub(self.rc.help.wrapping_mul(lt_f));
        self.rc.range = self.rc.help.wrapping_mul(sy_f);
    }

    fn rc_bits(&mut self, n: u32) -> u32 {
        let sym = self.rc_culshift(n);
        self.rc_update(1, sym);
        sym
    }

    /// `range_get_symbol`: a symbol of a model, with the escape of the top symbols.
    fn rc_symbol(&mut self, counts: &[u16], diffs: &[u16]) -> i32 {
        let cf = self.rc_culshift(16) as i32;
        if cf > 65492 {
            let symbol = cf - 65535 + 63;
            self.rc_update(1, cf as u32);
            if cf > 65535 {
                self.error = true;
            }
            return symbol;
        }
        let mut s = 0usize;
        while s + 1 < counts.len() && counts[s + 1] as i32 <= cf {
            s += 1;
        }
        self.rc_update(diffs[s] as u32, counts[s] as u32);
        s as i32
    }

    // ----- the entropy stage -----

    /// `get_rice_ook`: an unmodelled Rice code.
    fn get_rice_ook(&mut self, k: u32) -> u32 {
        let mut x = self.get_unary();
        if k != 0 {
            x = (x << k) | self.get_bits(k);
        }
        x
    }

    /// `decode_array_0000`: the file versions before 3.86, which code blocks in runs of 5, 64 and the rest.
    /// The values are folded as signed ints, as FFmpeg does here.
    fn decode_array_0000(&mut self, which: usize, n: usize) {
        let mut vals = vec![0i32; n];
        let mut ksum: u32 = 0;
        let mut i = 0usize;
        while i < n.min(5) {
            vals[i] = self.get_rice_ook(10) as i32;
            ksum = ksum.wrapping_add(vals[i] as u32);
            i += 1;
        }
        if n > 5 {
            let mut k = get_k(ksum / 10);
            if k >= 24 {
                self.dec[which][..n].copy_from_slice(&vals);
                return;
            }
            while i < n.min(64) {
                vals[i] = self.get_rice_ook(k) as i32;
                ksum = ksum.wrapping_add(vals[i] as u32);
                k = get_k(ksum / (((i + 1) * 2) as u32));
                i += 1;
                if k >= 24 {
                    self.dec[which][..n].copy_from_slice(&vals);
                    return;
                }
            }
            if n > 64 {
                k = get_k(ksum >> 7);
                let mut ksummax: u32 = 1u32.wrapping_shl(k + 7);
                let mut ksummin: u32 = if k != 0 { 1u32.wrapping_shl(k + 6) } else { 0 };
                while i < n {
                    if self.bits_left() < 1 {
                        self.error = true;
                        return;
                    }
                    vals[i] = self.get_rice_ook(k) as i32;
                    ksum = ksum.wrapping_add((vals[i] as u32).wrapping_sub(vals[i - 64] as u32));
                    while ksum < ksummin {
                        k -= 1;
                        ksummin = if k != 0 { ksummin >> 1 } else { 0 };
                        ksummax >>= 1;
                    }
                    while ksum >= ksummax {
                        k += 1;
                        if k > 24 {
                            self.dec[which][..n].copy_from_slice(&vals);
                            return;
                        }
                        ksummax <<= 1;
                        ksummin = if ksummin != 0 { ksummin << 1 } else { 128 };
                    }
                    i += 1;
                }
            }
        }
        for v in vals.iter_mut() {
            *v = unfold_signed(*v);
        }
        self.dec[which][..n].copy_from_slice(&vals);
    }

    /// `ape_decode_value_3860`.
    fn value_3860(&mut self, which: usize) -> i32 {
        let mut overflow = self.get_unary();
        let mut rice = self.rice[which];
        if self.version > 3880 {
            while overflow >= 16 {
                overflow -= 16;
                rice.k += 4;
            }
        }
        let x: u32 = if rice.k == 0 {
            overflow
        } else if rice.k <= MIN_CACHE_BITS {
            (overflow << rice.k).wrapping_add(self.get_bits(rice.k))
        } else {
            self.error = true;
            self.rice[which] = rice;
            return AVERROR_INVALIDDATA;
        };
        rice.ksum = rice.ksum.wrapping_add(x.wrapping_sub((rice.ksum.wrapping_add(8)) >> 4));
        let lim = if rice.k != 0 { 1u32.wrapping_shl(rice.k + 4) } else { 0 };
        if rice.ksum < lim {
            rice.k -= 1;
        } else if rice.ksum >= 1u32.wrapping_shl(rice.k + 5) && rice.k < 24 {
            rice.k += 1;
        }
        self.rice[which] = rice;
        unfold(x)
    }

    /// `ape_decode_value_3900`.
    fn value_3900(&mut self, which: usize) -> i32 {
        let mut overflow = self.rc_symbol(&COUNTS_3970, &COUNTS_DIFF_3970);
        let mut rice = self.rice[which];
        let tmpk: i32;
        if overflow == MODEL_ELEMENTS - 1 {
            tmpk = self.rc_bits(5) as i32;
            overflow = 0;
        } else {
            tmpk = if rice.k < 1 { 0 } else { (rice.k - 1) as i32 };
        }
        let mut x: u32;
        if tmpk <= 16 || self.version < 3910 {
            if tmpk > 23 {
                return AVERROR_INVALIDDATA;
            }
            x = self.rc_bits(tmpk as u32);
        } else if tmpk <= 31 {
            x = self.rc_bits(16);
            x |= self.rc_bits((tmpk - 16) as u32) << 16;
        } else {
            return AVERROR_INVALIDDATA;
        }
        x = x.wrapping_add((overflow as u32).wrapping_shl(tmpk as u32));
        update_rice(&mut rice, x);
        self.rice[which] = rice;
        unfold(x)
    }

    /// `ape_decode_value_3990`.
    fn value_3990(&mut self, which: usize) -> i32 {
        let mut rice = self.rice[which];
        let pivot = (rice.ksum >> 5).max(1);
        let mut overflow = self.rc_symbol(&COUNTS_3980, &COUNTS_DIFF_3980) as u32;
        if overflow == (MODEL_ELEMENTS - 1) as u32 {
            overflow = self.rc_bits(16) << 16;
            overflow |= self.rc_bits(16);
        }
        let base: u32;
        if pivot < 0x10000 {
            base = self.rc_culfreq(pivot);
            self.rc_update(1, base);
        } else {
            let mut base_hi = pivot as i32;
            let mut bbits = 0u32;
            while base_hi & !0xFFFF != 0 {
                base_hi >>= 1;
                bbits += 1;
            }
            let hi = self.rc_culfreq((base_hi + 1) as u32);
            self.rc_update(1, hi);
            let lo = self.rc_culfreq(1u32.wrapping_shl(bbits));
            self.rc_update(1, lo);
            base = hi.wrapping_shl(bbits).wrapping_add(lo);
        }
        let x = base.wrapping_add(overflow.wrapping_mul(pivot));
        update_rice(&mut rice, x);
        self.rice[which] = rice;
        unfold(x)
    }

    fn entropy_mono(&mut self, n: usize) {
        let v = self.version;
        if v < 3860 {
            self.decode_array_0000(0, n);
        } else if v < 3900 {
            for i in 0..n {
                let x = self.value_3860(0);
                if self.error {
                    return;
                }
                self.dec[0][i] = x;
            }
        } else if v < 3990 {
            for i in 0..n {
                self.dec[0][i] = self.value_3900(0);
            }
        } else {
            for i in 0..n {
                self.dec[0][i] = self.value_3990(0);
            }
        }
    }

    fn entropy_stereo(&mut self, n: usize) {
        let v = self.version;
        if v < 3860 {
            self.decode_array_0000(0, n);
            if self.error {
                return;
            }
            self.decode_array_0000(1, n);
        } else if v < 3900 {
            for i in 0..n {
                self.dec[0][i] = self.value_3860(0);
                if self.error {
                    return;
                }
            }
            for i in 0..n {
                self.dec[1][i] = self.value_3860(1);
                if self.error {
                    return;
                }
            }
        } else if v < 3930 {
            for i in 0..n {
                self.dec[0][i] = self.value_3900(0);
            }
            self.rc_normalize();
            // because of some implementation peculiarities the stream backs up one byte here
            self.ptr = self.ptr.saturating_sub(1);
            self.rc_start();
            for i in 0..n {
                self.dec[1][i] = self.value_3900(1);
            }
        } else if v < 3990 {
            for i in 0..n {
                self.dec[0][i] = self.value_3900(0);
                self.dec[1][i] = self.value_3900(1);
            }
        } else {
            for i in 0..n {
                self.dec[0][i] = self.value_3990(0);
                self.dec[1][i] = self.value_3990(1);
            }
        }
    }

    // ----- the frame -----

    /// `init_entropy_decoder` and `init_predictor_decoder` and the filters, for a new frame.
    fn init_frame(&mut self) -> Result<()> {
        let data_end = self.data.len() as i64;
        let crc: u32;
        if self.version >= 3900 {
            if data_end - (self.ptr as i64) < 6 {
                return Err(bad("the frame header is cut short"));
            }
            crc = u32::from_be_bytes(self.data[self.ptr..self.ptr + 4].try_into().expect("4 bytes"));
            self.ptr += 4;
        } else {
            crc = self.get_bits(32);
        }
        self.frameflags = 0;
        if self.version > 3820 && crc & 0x8000_0000 != 0 {
            if data_end - (self.ptr as i64) < 6 {
                return Err(bad("the frame flags are cut short"));
            }
            self.frameflags = u32::from_be_bytes(self.data[self.ptr..self.ptr + 4].try_into().expect("4 bytes"));
            self.ptr += 4;
        }
        self.rice = [Rice { k: 10, ksum: (1 << 10) * 16 }; 2];
        if self.version >= 3900 {
            // the first byte of the range coder's input is ignored
            self.ptr += 1;
            self.rc_start();
        }
        self.reset_predictors();
        for l in &mut self.levels {
            l.reset();
        }
        Ok(())
    }

    /// `ape_unpack_mono`.
    fn unpack_mono(&mut self, n: usize) {
        if self.frameflags & FRAMECODE_STEREO_SILENCE != 0 {
            return;
        }
        self.entropy_mono(n);
        if self.error {
            return;
        }
        let mut d0 = std::mem::take(&mut self.dec[0]);
        self.predict_mono(&mut d0);
        self.dec[0] = d0;
        if self.channels == 2 {
            self.dec[1] = self.dec[0].clone();
        }
    }

    /// `ape_unpack_stereo`.
    fn unpack_stereo(&mut self, n: usize) {
        if self.frameflags & FRAMECODE_STEREO_SILENCE == FRAMECODE_STEREO_SILENCE {
            return;
        }
        self.entropy_stereo(n);
        if self.error {
            return;
        }
        let mut d0 = std::mem::take(&mut self.dec[0]);
        let mut d1 = std::mem::take(&mut self.dec[1]);
        self.predict_stereo(&mut d0, &mut d1);
        for (l, r) in d0.iter_mut().zip(d1.iter_mut()) {
            let left = (*r as u32).wrapping_sub((*l / 2) as u32) as i32;
            let right = left.wrapping_add(*l);
            *l = left;
            *r = right;
        }
        self.dec[0] = d0;
        self.dec[1] = d1;
    }

    fn apply_levels(&mut self, d0: &mut [i32], d1: Option<&mut [i32]>) {
        let version = self.version;
        let mut d1 = d1;
        for l in self.levels.iter_mut() {
            let Level { order, fracbits, buf, ch } = l;
            apply_chan(buf, &mut ch[0], 0, *order, *fracbits, version, d0);
            if let Some(d1) = d1.as_deref_mut() {
                let span = 3 * *order + HISTORY_SIZE;
                apply_chan(buf, &mut ch[1], span, *order, *fracbits, version, d1);
            }
        }
    }

    fn predict_mono(&mut self, d0: &mut [i32]) {
        let v = self.version;
        if v < 3930 {
            predict_3800_mono(&mut self.pred32, self.level, v, d0);
        } else {
            self.apply_levels(d0, None);
            if v < 3950 {
                predict_3930_mono(&mut self.pred32, d0);
            } else {
                predict_3950_mono(&mut self.pred64, d0);
            }
        }
    }

    fn predict_stereo(&mut self, d0: &mut [i32], d1: &mut [i32]) {
        let v = self.version;
        if v < 3930 {
            predict_3800_stereo(&mut self.pred32, self.level, v, d0, d1);
        } else {
            self.apply_levels(d0, Some(d1));
            if v < 3950 {
                predict_3930_stereo(&mut self.pred32, d0, d1);
            } else {
                self.predict_3950_stereo(d0, d1);
            }
        }
    }

    /// `predictor_decode_stereo_3950`: a 24-bit frame is run twice when the first pass overflows.
    fn predict_3950_stereo(&mut self, d0: &mut [i32], d1: &mut [i32]) {
        let n = d0.len();
        let mut num_passes = 1;
        let mut i0 = std::mem::take(&mut self.interim[0]);
        let mut i1 = std::mem::take(&mut self.interim[1]);
        let mut p_interim: Option<Pred64> = None;
        if self.interim_mode == -1 {
            p_interim = Some(self.pred64);
            num_passes = 2;
            i0[..n].copy_from_slice(&d0[..n]);
            i1[..n].copy_from_slice(&d1[..n]);
        }
        for pass in 0..num_passes {
            let mode = self.interim_mode > 0 || pass != 0;
            let (dec0, dec1): (&mut [i32], &mut [i32]) = if pass != 0 { (&mut i0[..n], &mut i1[..n]) } else { (&mut *d0, &mut *d1) };
            let p: &mut Pred64 = if pass != 0 { p_interim.as_mut().expect("the interim predictor") } else { &mut self.pred64 };
            p.buf = 0;
            for i in 0..n {
                let a0 = update_filter(p, dec0[i], 0, YDELAYA, YDELAYB, YADAPTCOEFFSA, YADAPTCOEFFSB, mode);
                let a1 = update_filter(p, dec1[i], 1, XDELAYA, XDELAYB, XADAPTCOEFFSA, XADAPTCOEFFSB, mode);
                dec0[i] = a0;
                dec1[i] = a1;
                if num_passes > 1 {
                    let left = a1.wrapping_sub(a0 / 2);
                    let right = left.wrapping_add(a0);
                    let neg_abs = |x: i32| {
                        let m = if x < 0 { x.wrapping_neg() } else { x };
                        m.wrapping_neg()
                    };
                    if neg_abs(left).min(neg_abs(right)) < -(1 << 23) {
                        self.interim_mode = if mode { 0 } else { 1 };
                        break;
                    }
                }
                p.buf += 1;
                if p.buf == HISTORY_SIZE {
                    p.hist.copy_within(HISTORY_SIZE..HISTORY_SIZE + PREDICTOR_SIZE, 0);
                    p.buf = 0;
                }
            }
        }
        if num_passes > 1 && self.interim_mode > 0 {
            d0[..n].copy_from_slice(&i0[..n]);
            d1[..n].copy_from_slice(&i1[..n]);
            self.pred64 = p_interim.expect("the interim predictor");
            self.pred64.buf = 0;
        }
        self.interim = [i0, i1];
    }

    /// Decodes one frame's samples: the blocks in pieces of at most `blocks_per_loop`, each piece
    /// as interleaved integers.
    fn decode_frame(&mut self, packet: &[u8]) -> Result<Vec<Vec<i32>>> {
        if packet.len() < PACKET_HEADER_LEN {
            return Err(bad("the packet is too small"));
        }
        let whole = packet.len() & !3;
        let buf_size = whole + if self.version < 3950 { 2 } else { 0 };
        // the words are byte-swapped, as FFmpeg does, and the bits are then read most significant first
        let mut data = vec![0u8; buf_size];
        for (dst, src) in data[..whole].as_chunks_mut::<4>().0.iter_mut().zip(packet[..whole].as_chunks::<4>().0) {
            *dst = [src[3], src[2], src[1], src[0]];
        }
        self.data = data;
        self.ptr = 0;
        let data_end = buf_size as i64;

        let nblocks = u32::from_be_bytes([self.data[0], self.data[1], self.data[2], self.data[3]]);
        let offset = u32::from_be_bytes([self.data[4], self.data[5], self.data[6], self.data[7]]);
        self.ptr = 8;
        if self.version >= 3900 {
            if offset > 3 {
                return Err(bad("the frame's offset is out of range"));
            }
            if data_end - (self.ptr as i64) < offset as i64 {
                return Err(bad("the packet is too small for its offset"));
            }
            self.ptr += offset as usize;
            self.bitpos = self.ptr * 8;
        } else {
            self.bitpos = 8 * 8 + if self.version > 3800 { offset as usize * 8 } else { offset as usize };
        }
        if nblocks == 0 || nblocks > MAX_BLOCKS {
            return Err(bad(format!("{nblocks} blocks in a frame")));
        }
        self.init_frame()?;
        self.samples = nblocks;

        let mut out = Vec::new();
        while self.samples > 0 {
            let n = if self.version < 3930 { self.samples } else { self.samples.min(self.blocks_per_loop) };
            match self.decode_piece(n as usize) {
                Ok(v) => out.push(v),
                Err(e) => {
                    self.samples = 0;
                    if out.is_empty() {
                        return Err(e);
                    }
                    break;
                }
            }
            self.samples -= n;
        }
        Ok(out)
    }

    /// One piece of `n` blocks, as interleaved integers at this depth.
    fn decode_piece(&mut self, n: usize) -> Result<Vec<i32>> {
        self.dec = [vec![0; n], vec![0; n]];
        if self.interim_mode < 0 {
            self.interim = [vec![0; n], vec![0; n]];
        }
        self.error = false;
        if self.channels == 1 || self.frameflags & FRAMECODE_PSEUDO_STEREO != 0 {
            self.unpack_mono(n);
        } else {
            self.unpack_stereo(n);
        }
        if self.error {
            return Err(bad("the frame is damaged"));
        }
        let mut out = Vec::with_capacity(n * self.channels);
        for i in 0..n {
            for ch in 0..self.channels {
                out.push(self.dec[ch][i]);
            }
        }
        Ok(out)
    }
}

fn predict_3800_mono(p: &mut Pred32, level: u32, version: u32, d0: &mut [i32]) {
    let n = d0.len();
    let (mut start, mut shift) = (4u32, 10u32);
    if level == 3000 {
        start = 16;
        long_filter_high_3800(d0, 16, 9);
    } else if level == 4000 {
        let mut order = 128usize;
        let mut shift2 = 11u32;
        if version >= 3830 {
            order <<= 1;
            shift += 1;
            shift2 += 1;
            if n > order {
                long_filter_ehigh_3830(&mut d0[order..]);
            }
        }
        start = order as u32;
        long_filter_high_3800(d0, order, shift2);
    }
    for i in 0..n {
        d0[i] = if level == 1000 { fast_3320(p, d0[i], 0, YDELAYA) } else { filter_3800(p, d0[i], 0, YDELAYA, YDELAYB, start, shift) };
        p.buf += 1;
        p.sample_pos = p.sample_pos.wrapping_add(1);
        if p.buf == HISTORY_SIZE {
            p.hist.copy_within(HISTORY_SIZE..HISTORY_SIZE + PREDICTOR_SIZE, 0);
            p.buf = 0;
        }
    }
}

fn predict_3800_stereo(p: &mut Pred32, level: u32, version: u32, d0: &mut [i32], d1: &mut [i32]) {
    let n = d0.len();
    let (mut start, mut shift) = (4u32, 10u32);
    if level == 3000 {
        start = 16;
        long_filter_high_3800(d0, 16, 9);
        long_filter_high_3800(d1, 16, 9);
    } else if level == 4000 {
        let mut order = 128usize;
        let mut shift2 = 11u32;
        if version >= 3830 {
            order <<= 1;
            shift += 1;
            shift2 += 1;
            if n > order {
                long_filter_ehigh_3830(&mut d0[order..]);
                long_filter_ehigh_3830(&mut d1[order..]);
            }
        }
        start = order as u32;
        long_filter_high_3800(d0, order, shift2);
        long_filter_high_3800(d1, order, shift2);
    }
    for i in 0..n {
        let x = d0[i];
        let y = d1[i];
        if level == 1000 {
            d0[i] = fast_3320(p, y, 0, YDELAYA);
            d1[i] = fast_3320(p, x, 1, XDELAYA);
        } else {
            d0[i] = filter_3800(p, y, 0, YDELAYA, YDELAYB, start, shift);
            d1[i] = filter_3800(p, x, 1, XDELAYA, XDELAYB, start, shift);
        }
        p.buf += 1;
        p.sample_pos = p.sample_pos.wrapping_add(1);
        if p.buf == HISTORY_SIZE {
            p.hist.copy_within(HISTORY_SIZE..HISTORY_SIZE + PREDICTOR_SIZE, 0);
            p.buf = 0;
        }
    }
}

fn predict_3930_mono(p: &mut Pred32, d0: &mut [i32]) {
    for x in d0.iter_mut() {
        *x = update_3930(p, *x, 0, YDELAYA);
        p.buf += 1;
        if p.buf == HISTORY_SIZE {
            p.hist.copy_within(HISTORY_SIZE..HISTORY_SIZE + PREDICTOR_SIZE, 0);
            p.buf = 0;
        }
    }
}

fn predict_3930_stereo(p: &mut Pred32, d0: &mut [i32], d1: &mut [i32]) {
    for i in 0..d0.len() {
        let y = d1[i];
        let x = d0[i];
        d0[i] = update_3930(p, y, 0, YDELAYA);
        d1[i] = update_3930(p, x, 1, XDELAYA);
        p.buf += 1;
        if p.buf == HISTORY_SIZE {
            p.hist.copy_within(HISTORY_SIZE..HISTORY_SIZE + PREDICTOR_SIZE, 0);
            p.buf = 0;
        }
    }
}

/// `predictor_decode_mono_3950`, which keeps its last prediction in the frame between calls.
fn predict_3950_mono(p: &mut Pred64, d0: &mut [i32]) {
    let mut current_a = p.last_a[0] as i32;
    for x in d0.iter_mut() {
        let a = *x;
        let b = p.buf;
        p.hist[b + YDELAYA] = current_a as i64;
        p.hist[b + YDELAYA - 1] = p.hist[b + YDELAYA].wrapping_sub(p.hist[b + YDELAYA - 1]);
        let c = p.coeffs_a[0];
        let h = |i: usize| p.hist[b + i] as u64;
        let pa = h(YDELAYA).wrapping_mul(c[0]).wrapping_add(h(YDELAYA - 1).wrapping_mul(c[1])).wrapping_add(h(YDELAYA - 2).wrapping_mul(c[2])).wrapping_add(h(YDELAYA - 3).wrapping_mul(c[3]));
        let prediction_a = pa as i64 as i32;
        current_a = (a as i64 as u64).wrapping_add((prediction_a >> 10) as i64 as u64) as i32;

        p.hist[b + YADAPTCOEFFSA] = apesign(p.hist[b + YDELAYA] as i32) as i64;
        p.hist[b + YADAPTCOEFFSA - 1] = apesign(p.hist[b + YDELAYA - 1] as i32) as i64;
        let sign = apesign(a) as i64;
        for k in 0..4 {
            p.coeffs_a[0][k] = p.coeffs_a[0][k].wrapping_add((p.hist[b + YADAPTCOEFFSA - k].wrapping_mul(sign)) as u64);
        }
        p.buf += 1;
        if p.buf == HISTORY_SIZE {
            p.hist.copy_within(HISTORY_SIZE..HISTORY_SIZE + PREDICTOR_SIZE, 0);
            p.buf = 0;
        }
        p.filter_a[0] = (current_a as i64 as u64).wrapping_add(((p.filter_a[0].wrapping_mul(31)) >> 5) as u64) as i64;
        *x = p.filter_a[0] as i32;
    }
    p.last_a[0] = current_a as i64;
}

impl Decoder for ApeDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let pieces = self.decode_frame(&packet.data)?;
        let mut frames = Vec::with_capacity(pieces.len());
        let mut pts = packet.pts;
        for ints in pieces {
            let blocks = ints.len() / self.channels;
            let samples: Vec<f64> = match self.bps {
                8 => ints.iter().map(|&v| ((v as u8).wrapping_add(0x80) as f64 - 128.0) / 128.0).collect(),
                16 => ints.iter().map(|&v| v as i16 as f64 / 32768.0).collect(),
                _ => ints.iter().map(|&v| v.wrapping_mul(256) as f64 / 2147483648.0).collect(),
            };
            frames.push(Frame::Audio(AudioFrame { sample_rate: self.sample_rate, channels: self.channels as u16, pts, samples }));
            pts += blocks as i64;
        }
        Ok(frames)
    }

    /// Frames are independent of one another (the interim switch aside, which FFmpeg keeps too).
    fn reset(&mut self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests;
