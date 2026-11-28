//! FFV1 video decoder (RFC 9043): versions 0, 1 and 3.
//!
//! A translation of FFmpeg's `ffv1dec.c`, `ffv1dec_template.c`, `ffv1_parse.c`, `ffv1.c` and
//! `rangecoder.c` to the same results bit for bit. Both entropy coders are read: the range coder
//! (coder 1 with the default state transition table, coder 2 with a custom one sent in the header,
//! with the context model of either quantisation table set and the initial states a header may
//! give) and the Golomb-Rice coder (coder 0, with its run mode). Version 3 streams are read slice by
//! slice, on several threads, with each slice's header and, when the stream has them, its CRC.
//!
//! Colour: YUV 4:2:0, 4:2:2, 4:4:0 and 4:4:4 at 8, 10 and 12 bits, grey at 8 bits, and RGB at 8 bits
//! (the reversible colour transform), all with or without an alpha plane. The alpha plane is
//! delivered: `Rgba` for RGB and the `Yuva...` formats for YUV (4:2:0 at 8 and 10 bits, 4:2:2 and 4:4:4
//! at 8, 10 and 12 bits, as FFmpeg has them); alpha with grey, with 4:4:0 and with 4:2:0 at 12 bits, which
//! no pixel format here holds, is decoded to keep the entropy coder in step and dropped.
//! RGB comes out as `Rgb24`.
//!
//! Not decoded: version 2 (experimental) and 4, grey and RGB above 8 bits, other bit depths (9, 14,
//! 16), floating point, Bayer data and the formats IronAV has no pixel format for (4:1:1, 4:1:0);
//! each is refused with an error. A damaged slice (its CRC does not match) is an error, where FFmpeg
//! would conceal it with the previous picture.
//!
//! The container gives the codec data: the version 3 configuration record in Matroska's
//! `CodecPrivate`, or in an AVI's bitmap header after its 40 bytes; versions 0 and 1 have none and
//! carry their parameters in each key frame.

use ironav_core::{Decoder, Error, ErrorCode, Frame, Packet, PixelFormat, Result, StreamInfo, StreamParams, VideoFrame};

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("FFV1: {msg}"))
}

fn unsupported(msg: impl std::fmt::Display) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, format!("FFV1: {msg}"))
}

/// The most slices a stream may have, and the most pixels in a picture, so a damaged header cannot
/// ask for a huge allocation.
const MAX_SLICES: usize = 1024;
const MAX_PIXELS: u64 = 1 << 28;

/// Run lengths of the Golomb-Rice coder's run mode, as `log2`.
#[rustfmt::skip]
const LOG2_RUN: [u8; 41] = [
    0,  0,  0,  0,  1,  1,  1,  1,
    2,  2,  2,  2,  3,  3,  3,  3,
    4,  4,  5,  5,  6,  6,  7,  7,
    8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
    24,
];

// ---------------------------------------------------------------------------------------------
// the range coder

/// The state transition tables of the range coder: the next state after a 1 and after a 0.
#[derive(Clone)]
struct Tables {
    one: [u8; 256],
    zero: [u8; 256],
}

impl Tables {
    /// FFmpeg's `ff_build_rac_states`.
    fn build(factor: i64, max_p: i32) -> Tables {
        let one = 1i64 << 32;
        let mut t = Tables { one: [0; 256], zero: [0; 256] };
        let mut last_p8 = 0i32;
        let mut p = one / 2;
        for _ in 0..128 {
            let mut p8 = ((256 * p + one / 2) >> 32) as i32;
            if p8 <= last_p8 {
                p8 = last_p8 + 1;
            }
            if last_p8 != 0 && last_p8 < 256 && p8 <= max_p {
                t.one[last_p8 as usize] = p8 as u8;
            }
            p += ((one - p) * factor + one / 2) >> 32;
            last_p8 = p8;
        }
        for i in (256 - max_p)..=max_p {
            if t.one[i as usize] != 0 {
                continue;
            }
            let mut p = (i as i64 * one + 128) >> 8;
            p += ((one - p) * factor + one / 2) >> 32;
            let mut p8 = ((256 * p + one / 2) >> 32) as i32;
            if p8 <= i {
                p8 = i + 1;
            }
            if p8 > max_p {
                p8 = max_p;
            }
            t.one[i as usize] = p8 as u8;
        }
        for i in 1..255 {
            t.zero[i] = (256 - t.one[256 - i] as i32) as u8;
        }
        t
    }

    /// The tables every stream starts from (`0.05 * 2^32`, 248).
    fn standard() -> Tables {
        Tables::build((0.05 * (1u64 << 32) as f64) as i64, 256 - 8)
    }
}

/// A range decoder over one slice's bytes.
struct Rac<'a> {
    low: i32,
    range: i32,
    data: &'a [u8],
    pos: usize,
    end: usize,
    overread: i32,
    t: Tables,
}

impl<'a> Rac<'a> {
    fn new(data: &'a [u8], t: &Tables) -> Result<Rac<'a>> {
        if data.len() < 2 {
            return Err(bad("a slice is shorter than the range coder's start"));
        }
        let mut c = Rac { low: (data[0] as i32) << 8 | data[1] as i32, range: 0xFF00, data, pos: 2, end: data.len(), overread: 0, t: t.clone() };
        if c.low >= 0xFF00 {
            c.low = 0xFF00;
            c.end = c.pos;
        }
        Ok(c)
    }

    fn refill(&mut self) {
        self.range <<= 8;
        self.low <<= 8;
        if self.pos < self.end {
            self.low += self.data[self.pos] as i32;
            self.pos += 1;
        } else {
            self.overread += 1;
        }
    }

    fn get(&mut self, state: &mut u8) -> bool {
        let range1 = (self.range * *state as i32) >> 8;
        self.range -= range1;
        if self.low < self.range {
            *state = self.t.zero[*state as usize];
            if self.range < 0x100 {
                self.refill();
            }
            false
        } else {
            self.low -= self.range;
            *state = self.t.one[*state as usize];
            self.range = range1;
            if self.range < 0x100 {
                self.refill();
            }
            true
        }
    }

    /// FFmpeg's `get_symbol_inline`: an Exp-Golomb like number whose bits are all range coded.
    fn symbol(&mut self, st: &mut [u8; 32], signed: bool) -> Result<i32> {
        if self.get(&mut st[0]) {
            return Ok(0);
        }
        let mut e = 0usize;
        while self.get(&mut st[1 + e.min(9)]) {
            e += 1;
            if e > 31 {
                return Err(bad("a range coded number is too long"));
            }
        }
        let mut a = 1u32;
        for i in (0..e).rev() {
            a = a.wrapping_add(a).wrapping_add(self.get(&mut st[22 + i.min(9)]) as u32);
        }
        let neg = signed && self.get(&mut st[11 + e.min(10)]);
        Ok(if neg { (a as i32).wrapping_neg() } else { a as i32 })
    }
}

// ---------------------------------------------------------------------------------------------
// the Golomb-Rice coder

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    /// The next 32 bits, zeros after the end.
    fn peek32(&self) -> u32 {
        let byte = self.pos >> 3;
        let mut v = 0u64;
        for i in 0..5 {
            v = v << 8 | *self.d.get(byte + i).unwrap_or(&0) as u64;
        }
        (v >> (8 - (self.pos & 7))) as u32
    }
    fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.pos += n as usize;
        v
    }
    fn left(&self) -> i64 {
        self.d.len() as i64 * 8 - self.pos as i64
    }

    /// FFmpeg's `get_ur_golomb` with a limit of 12.
    fn ur_golomb(&mut self, k: u32, esc_len: u32) -> u32 {
        const LIMIT: u32 = 12;
        let buf = self.peek32();
        let z = buf.leading_zeros();
        if z < LIMIT {
            self.pos += (z + 1 + k) as usize;
            // the bits after the leading one: k of them
            let rest = if k == 0 { 0 } else { (buf << (z + 1)) >> (32 - k) };
            (z << k) + rest
        } else {
            self.pos += LIMIT as usize;
            let v = self.get(esc_len);
            v + LIMIT - 1
        }
    }
}

#[derive(Clone, Copy)]
struct VlcState {
    error_sum: u32,
    drift: i16,
    bias: i8,
    count: u8,
}

impl VlcState {
    const INIT: VlcState = VlcState { error_sum: 4, drift: 0, bias: 0, count: 1 };

    fn update(&mut self, v: i32) {
        let mut drift = self.drift as i32;
        let mut count = self.count as i32;
        self.error_sum = self.error_sum.wrapping_add(v.unsigned_abs());
        drift += v;
        if count == 128 {
            count >>= 1;
            drift >>= 1;
            self.error_sum >>= 1;
        }
        count += 1;
        if drift <= -count {
            self.bias = (self.bias as i32 - 1).max(-128) as i8;
            drift = (drift + count).max(-count + 1);
        } else if drift > 0 {
            self.bias = (self.bias as i32 + 1).min(127) as i8;
            drift = (drift - count).min(0);
        }
        self.drift = drift as i16;
        self.count = count as u8;
    }
}

/// Sign extension from `bits` bits.
fn fold(v: i32, bits: u32) -> i32 {
    let s = 32 - bits;
    (v << s) >> s
}

fn vlc_symbol(gb: &mut Bits, st: &mut VlcState, bits: u32) -> i32 {
    let mut i = st.count as u32;
    let mut k = 0u32;
    while i < st.error_sum && k < 32 {
        k += 1;
        i += i;
    }
    if k > bits {
        k = bits;
    }
    let u = gb.ur_golomb(k, bits);
    let mut v = (u >> 1) as i32 ^ -((u & 1) as i32);
    v ^= (2 * st.drift as i32 + st.count as i32) >> 31;
    let ret = fold(v.wrapping_add(st.bias as i32), bits);
    st.update(v);
    ret
}

// ---------------------------------------------------------------------------------------------
// the configuration

const AC_GOLOMB_RICE: i32 = 0;
const AC_RANGE_CUSTOM_TAB: i32 = 2;

type QuantTable = [[i16; 256]; 5];

/// The parameters a stream's configuration record or key frame header gives.
#[derive(Clone)]
struct Config {
    version: u32,
    micro: u32,
    ac: i32,
    state_transition: [u8; 256],
    colorspace: i32,
    bits: u32,
    chroma_planes: bool,
    hshift: u32,
    vshift: u32,
    transparency: bool,
    num_h: usize,
    num_v: usize,
    quant: Vec<QuantTable>,
    context_count: Vec<usize>,
    initial: Vec<Option<Vec<[u8; 32]>>>,
    ec: i32,
    crcref: u32,
    plane_count: usize,
}

impl Config {
    fn new() -> Config {
        let t = Tables::standard();
        Config {
            version: 0,
            micro: 0,
            ac: 0,
            state_transition: t.one,
            colorspace: 0,
            bits: 8,
            chroma_planes: true,
            hshift: 0,
            vshift: 0,
            transparency: false,
            num_h: 1,
            num_v: 1,
            quant: Vec::new(),
            context_count: Vec::new(),
            initial: Vec::new(),
            ec: 0,
            crcref: 0,
            plane_count: 0,
        }
    }

    fn combined_version(&self) -> u32 {
        if self.version >= 2 {
            self.version << 16 | self.micro
        } else {
            0
        }
    }

    /// The format of the pictures, or why they cannot be decoded.
    fn pixel_format(&self) -> Result<PixelFormat> {
        let bps = if self.bits == 0 { 8 } else { self.bits };
        match self.colorspace {
            0 => {
                if !self.chroma_planes {
                    return if bps <= 8 { Ok(PixelFormat::Gray8) } else { Err(unsupported(format!("grey at {bps} bits"))) };
                }
                let base = match (self.hshift, self.vshift) {
                    (0, 0) => PixelFormat::Yuv444p,
                    (0, 1) => PixelFormat::Yuv440p,
                    (1, 0) => PixelFormat::Yuv422p,
                    (1, 1) => PixelFormat::Yuv420p,
                    (h, v) => return Err(unsupported(format!("chroma subsampled by {h} and {v} bits"))),
                };
                let depth = if bps <= 8 { 8 } else { bps as u8 };
                let base = base.with_depth(depth).ok_or_else(|| unsupported(format!("YUV at {bps} bits")))?;
                Ok(if self.transparency { base.with_alpha().unwrap_or(base) } else { base })
            }
            1 => {
                if self.hshift != 0 || self.vshift != 0 {
                    return Err(bad("chroma subsampling in the RGB colorspace"));
                }
                if bps <= 8 {
                    Ok(if self.transparency { PixelFormat::Rgba } else { PixelFormat::Rgb24 })
                } else {
                    Err(unsupported(format!("RGB at {bps} bits")))
                }
            }
            2 => Err(unsupported("Bayer data")),
            c => Err(unsupported(format!("colorspace {c}"))),
        }
    }
}

fn read_quant_table(c: &mut Rac, table: &mut [i16; 256], scale: i32) -> Result<i32> {
    let mut state = [128u8; 32];
    let mut i = 0usize;
    let mut v = 0i32;
    while i < 128 {
        let len = (c.symbol(&mut state, false)? as u32).wrapping_add(1) as usize;
        if len == 0 || len > 128 - i {
            return Err(bad("a quantisation table is malformed"));
        }
        for _ in 0..len {
            table[i] = scale.wrapping_mul(v) as i16;
            i += 1;
        }
        v += 1;
    }
    for i in 1..128 {
        table[256 - i] = -table[i];
    }
    table[128] = -table[127];
    Ok(2 * v - 1)
}

/// The five quantisation tables of a set, and the number of contexts they make.
fn read_quant_tables(c: &mut Rac) -> Result<(Box<QuantTable>, usize)> {
    let mut q: Box<QuantTable> = Box::new([[0; 256]; 5]);
    let mut count = 1i64;
    for i in 0..5 {
        let ret = read_quant_table(c, &mut q[i], count as i32)?;
        count *= ret as i64;
        if count > 32768 {
            return Err(bad("a quantisation table set makes too many contexts"));
        }
    }
    Ok((q, ((count + 1) / 2) as usize))
}

/// CRC-32 (the MPEG-2 one: polynomial 0x04C11DB7, most significant bit first, no final inversion)
/// from `init`.
fn crc32(init: u32, data: &[u8]) -> u32 {
    let mut crc = init;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04C1_1DB7 } else { crc << 1 };
        }
    }
    crc
}

/// The CRC lookup table, built once.
fn crc_table() -> &'static [u32; 256] {
    static T: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            *e = crc32(0, &[i as u8]);
        }
        t
    })
}

fn crc32_fast(init: u32, data: &[u8]) -> u32 {
    let t = crc_table();
    let mut crc = init;
    for &b in data {
        crc = (crc << 8) ^ t[((crc >> 24) as u8 ^ b) as usize];
    }
    crc
}

/// Reads the configuration record (version 3) from the container's codec data.
fn read_extra_header(extra: &[u8], width: usize, height: usize) -> Result<Config> {
    let t = Tables::standard();
    let mut c = Rac::new(extra, &t)?;
    let mut f = Config::new();
    let mut state = [128u8; 32];
    f.version = c.symbol(&mut state, false)? as u32;
    if f.version < 2 {
        return Err(bad("invalid version in the global header"));
    }
    if f.version > 3 {
        return Err(unsupported(format!("version {}", f.version)));
    }
    if f.version == 2 {
        return Err(unsupported("version 2 (experimental)"));
    }
    c.end = c.end.saturating_sub(4);
    f.micro = c.symbol(&mut state, false)? as u32;
    if f.micro > 65535 {
        return Err(bad("invalid micro version"));
    }
    f.ac = c.symbol(&mut state, false)?;
    if f.ac == AC_RANGE_CUSTOM_TAB {
        for i in 1..256 {
            let v = c.symbol(&mut state, true)?.wrapping_add(t.one[i] as i32);
            f.state_transition[i] = v as u8;
        }
    } else {
        f.state_transition = t.one;
    }
    f.colorspace = c.symbol(&mut state, false)?;
    f.bits = c.symbol(&mut state, false)? as u32;
    f.chroma_planes = c.get(&mut state[0]);
    f.hshift = c.symbol(&mut state, false)? as u32;
    f.vshift = c.symbol(&mut state, false)? as u32;
    f.transparency = c.get(&mut state[0]);
    f.plane_count = 1 + 1 + f.transparency as usize;
    f.num_h = (c.symbol(&mut state, false)? as i64 + 1) as usize;
    f.num_v = (c.symbol(&mut state, false)? as i64 + 1) as usize;
    if f.hshift > 4 || f.vshift > 4 {
        return Err(bad("invalid chroma shift"));
    }
    if f.num_h > width || f.num_h == 0 || f.num_v > height || f.num_v == 0 {
        return Err(bad("invalid slice count"));
    }
    if f.num_h > MAX_SLICES / f.num_v {
        return Err(unsupported("so many slices"));
    }
    let n = c.symbol(&mut state, false)?;
    if n <= 0 || n > 8 {
        return Err(bad("invalid quantisation table count"));
    }
    for _ in 0..n {
        let (q, cc) = read_quant_tables(&mut c)?;
        f.quant.push(*q);
        f.context_count.push(cc);
    }
    let mut state2 = [[128u8; 32]; 32];
    for i in 0..n as usize {
        let mut init = vec![[128u8; 32]; f.context_count[i]];
        if c.get(&mut state[0]) {
            for j in 0..f.context_count[i] {
                for k in 0..32 {
                    let pred = if j > 0 { init[j - 1][k] as i32 } else { 128 };
                    init[j][k] = (pred + c.symbol(&mut state2[k], true)?) as u8;
                }
            }
            f.initial.push(Some(init));
        } else {
            f.initial.push(None);
        }
    }
    f.ec = c.symbol(&mut state, false)?;
    if f.ec >= 2 {
        f.crcref = 0x7a8c_4079;
    }
    if f.micro >= 3 {
        let _intra = c.symbol(&mut state, false)?;
    }
    if extra.len() < 4 || crc32_fast(f.crcref, extra) != f.crcref {
        return Err(bad("the configuration record's CRC does not match"));
    }
    Ok(f)
}

// ---------------------------------------------------------------------------------------------
// slices

#[derive(Clone, Default)]
struct PlaneState {
    qt: usize,
    cc: usize,
    states: Vec<[u8; 32]>,
    vlc: Vec<VlcState>,
}

/// What persists in a slice from one frame to the next: the adaptive states of its planes.
#[derive(Clone, Default)]
struct SliceState {
    planes: Vec<PlaneState>,
}

/// A decoded slice: its place in the picture and its planes' samples.
struct SliceOut {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    /// One plane each of Y, Cb, Cr (or grey, or R, G, B), each `plane_w * plane_h` samples, then the alpha
    /// plane if the picture format has one.
    planes: Vec<Vec<u16>>,
}

fn ceil_shift(v: usize, s: u32) -> usize {
    (v + (1 << s) - 1) >> s
}

fn median(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

/// Decodes one slice.
struct SliceDec<'a, 'b> {
    cfg: &'a Config,
    rac: Rac<'b>,
    gb: Bits<'b>,
    golomb: bool,
    run_index: usize,
    planes: &'a mut Vec<PlaneState>,
}

impl SliceDec<'_, '_> {
    fn input_end(&self) -> Result<()> {
        let end = if self.golomb { self.gb.left() < 1 } else { self.rac.overread > 2 };
        if end {
            return Err(bad("the slice ends early"));
        }
        Ok(())
    }

    /// One line of one plane. `cur` and `prev` hold the line and the one above it, each from index 3.
    fn line(&mut self, w: usize, cur: &mut [i32], prev: &[i32], pi: usize, bits: u32) -> Result<()> {
        if bits == 0 {
            cur[3..3 + w].fill(0);
            return Ok(());
        }
        self.input_end()?;
        let cfg = self.cfg;
        let qt = self.planes[pi].qt;
        let q: &QuantTable = &cfg.quant[qt];
        let five = q[3][127] != 0 || q[4][127] != 0;
        let mask = (1u32 << bits) - 1;
        let mut run_count = 0i32;
        let mut run_mode = 0;
        let mut run_index = self.run_index;
        let mut x = 0usize;
        while x < w {
            if x & 1023 == 0 {
                self.input_end()?;
            }
            let i = 3 + x;
            let (l, lt, t, rt) = (cur[i - 1], prev[i - 1], prev[i], prev[i + 1]);
            let mut context = q[0][((l - lt) & 255) as usize] as i32 + q[1][((lt - t) & 255) as usize] as i32 + q[2][((t - rt) & 255) as usize] as i32;
            if five {
                // the buffer being filled still holds the line two above this one
                let (tt, ll) = (cur[i], cur[i - 2]);
                context += q[3][((ll - l) & 255) as usize] as i32 + q[4][((tt - t) & 255) as usize] as i32;
            }
            let sign = context < 0;
            if sign {
                context = -context;
            }
            let context = context as usize;
            let p = &mut self.planes[pi];
            if context >= p.cc {
                return Err(bad("a context is out of range"));
            }
            let mut diff;
            if !self.golomb {
                diff = self.rac.symbol(&mut p.states[context], true)?;
            } else {
                if context == 0 && run_mode == 0 {
                    run_mode = 1;
                }
                if run_mode != 0 {
                    if run_count == 0 && run_mode == 1 {
                        if self.gb.get(1) != 0 {
                            run_count = 1 << LOG2_RUN[run_index];
                            if x as i64 + run_count as i64 <= w as i64 {
                                run_index += 1;
                            }
                        } else {
                            run_count = if LOG2_RUN[run_index] != 0 { self.gb.get(LOG2_RUN[run_index] as u32) as i32 } else { 0 };
                            run_index = run_index.saturating_sub(1);
                            run_mode = 2;
                        }
                        if run_index >= LOG2_RUN.len() {
                            return Err(bad("a run is too long"));
                        }
                    }
                    if cur[3 + x - 1] == prev[3 + x - 1] {
                        while run_count > 1 && w - x > 1 {
                            cur[3 + x] = prev[3 + x];
                            x += 1;
                            run_count -= 1;
                        }
                    } else {
                        while run_count > 1 && w - x > 1 {
                            let j = 3 + x;
                            cur[j] = median(cur[j - 1], cur[j - 1] + prev[j] - prev[j - 1], prev[j]);
                            x += 1;
                            run_count -= 1;
                        }
                    }
                    run_count -= 1;
                    if run_count < 0 {
                        run_mode = 0;
                        run_count = 0;
                        diff = vlc_symbol(&mut self.gb, &mut p.vlc[context], bits);
                        if diff >= 0 {
                            diff += 1;
                        }
                    } else {
                        diff = 0;
                    }
                } else {
                    diff = vlc_symbol(&mut self.gb, &mut p.vlc[context], bits);
                }
            }
            if sign {
                diff = diff.wrapping_neg();
            }
            let j = 3 + x;
            let pred = median(cur[j - 1], cur[j - 1] + prev[j] - prev[j - 1], prev[j]);
            cur[j] = (pred.wrapping_add(diff) as u32 & mask) as i32;
            x += 1;
        }
        self.run_index = run_index;
        Ok(())
    }

    /// One plane of `w` by `h` samples.
    fn plane(&mut self, w: usize, h: usize, pi: usize, bits: u32, out: &mut [u16]) -> Result<()> {
        let mut a = vec![0i32; w + 6];
        let mut b = vec![0i32; w + 6];
        self.run_index = 0;
        // `b` is the line being decoded, `a` the one above it
        for y in 0..h {
            std::mem::swap(&mut a, &mut b);
            b[2] = a[3];
            a[3 + w] = a[3 + w - 1];
            self.line(w, &mut b, &a, pi, bits)?;
            for x in 0..w {
                out[y * w + x] = b[3 + x] as u16;
            }
        }
        Ok(())
    }

    /// An RGB picture: the planes G, B and R (and alpha) are coded line by line in turn, as
    /// differences from G after the reversible colour transform.
    fn rgb(&mut self, w: usize, h: usize, out: &mut [Vec<u16>]) -> Result<()> {
        let planes = 3 + self.cfg.transparency as usize;
        let bps = if self.cfg.bits == 0 { 8 } else { self.cfg.bits };
        let offset = 1i32 << bps;
        // an RCT, and a bit more than needed in the first plane and the alpha: this is how versions before 4 coded it
        let bits = bps + 1;
        let mut rows: Vec<[Vec<i32>; 2]> = (0..planes).map(|_| [vec![0i32; w + 6], vec![0i32; w + 6]]).collect();
        self.run_index = 0;
        for y in 0..h {
            for (p, pair) in rows.iter_mut().enumerate() {
                let [a, b] = pair;
                std::mem::swap(a, b);
                b[2] = a[3];
                a[3 + w] = a[3 + w - 1];
                self.line(w, b, a, p.div_ceil(2), bits)?;
            }
            for x in 0..w {
                let mut g = rows[0][1][3 + x];
                let mut b = rows[1][1][3 + x];
                let mut r = rows[2][1][3 + x];
                b -= offset;
                r -= offset;
                g -= (b + r) >> 2;
                b += g;
                r += g;
                // R, G, B
                out[0][y * w + x] = r as u16 & 0xFF;
                out[1][y * w + x] = g as u16 & 0xFF;
                out[2][y * w + x] = b as u16 & 0xFF;
                if planes == 4 {
                    out[3][y * w + x] = rows[3][1][3 + x] as u16 & 0xFF;
                }
            }
        }
        Ok(())
    }
}

/// The geometry of one slice.
#[derive(Clone, Copy)]
struct Place {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// Reads a version 3 slice header; the place of the slice in the picture. Sets the planes' quantisation
/// table sets.
fn read_slice_header(cfg: &Config, rac: &mut Rac, width: usize, height: usize, planes: &mut [PlaneState]) -> Result<Place> {
    let mut state = [128u8; 32];
    let sx = rac.symbol(&mut state, false)? as i64;
    let sy = rac.symbol(&mut state, false)? as i64;
    let sw = rac.symbol(&mut state, false)? as i64 + 1;
    let sh = rac.symbol(&mut state, false)? as i64 + 1;
    if sx < 0 || sy < 0 || sw <= 0 || sh <= 0 {
        return Err(bad("a slice header is invalid"));
    }
    let (nh, nv) = (cfg.num_h as i64, cfg.num_v as i64);
    if sx > nh - sw || sy > nv - sh {
        return Err(bad("a slice lies outside the picture (1)"));
    }
    let coord = |size: usize, s: i64, n: i64| (size as i64 * s / n) as usize;
    let x = coord(width, sx, nh);
    let y = coord(height, sy, nv);
    let w = coord(width, sx + sw, nh) - x;
    let h = coord(height, sy + sh, nv) - y;
    if w == 0 || h == 0 {
        return Err(bad("a slice is empty"));
    }
    for p in planes.iter_mut().take(cfg.plane_count) {
        let idx = rac.symbol(&mut state, false)?;
        if idx < 0 || idx as usize >= cfg.quant.len() {
            return Err(bad("a quantisation table index is out of range"));
        }
        p.qt = idx as usize;
        p.cc = cfg.context_count[idx as usize];
    }
    // picture structure and sample aspect ratio, which IronAV's frames do not carry
    for _ in 0..3 {
        rac.symbol(&mut state, false)?;
    }
    Ok(Place { x, y, w, h })
}

struct Job<'a> {
    state: &'a mut SliceState,
    rac: Rac<'a>,
    /// The bytes of the slice, from its first (the Golomb-Rice coder's bits start inside them).
    bytes: &'a [u8],
    place: Option<Place>,
}

fn decode_slice(cfg: &Config, key: bool, width: usize, height: usize, mut job: Job) -> Result<SliceOut> {
    // the custom state transitions are in force for the slice header too
    if cfg.ac == AC_RANGE_CUSTOM_TAB {
        for j in 1..256 {
            job.rac.t.one[j] = cfg.state_transition[j];
            job.rac.t.zero[256 - j] = (256 - job.rac.t.one[j] as i32) as u8;
        }
    }
    let planes = &mut job.state.planes;
    let place = match job.place {
        Some(p) => p,
        None => read_slice_header(cfg, &mut job.rac, width, height, planes)?,
    };
    // allocate and (on a key frame) reset the adaptive states
    for p in planes.iter_mut().take(cfg.plane_count) {
        if cfg.ac != AC_GOLOMB_RICE {
            if p.states.len() < p.cc {
                p.states.resize(p.cc, [128; 32]);
            }
            if key {
                match cfg.initial.get(p.qt).and_then(|i| i.as_ref()) {
                    Some(init) => p.states[..p.cc].copy_from_slice(&init[..p.cc]),
                    None => p.states[..p.cc].fill([128; 32]),
                }
            }
        } else {
            if p.vlc.len() < p.cc {
                p.vlc.resize(p.cc, VlcState::INIT);
            }
            if key {
                p.vlc[..p.cc].fill(VlcState::INIT);
            }
        }
    }
    let golomb = cfg.ac == AC_GOLOMB_RICE;
    let mut gb = Bits { d: &[], pos: 0 };
    if golomb {
        if cfg.combined_version() >= 0x30002 {
            job.rac.get(&mut 129);
        }
        let skip = if cfg.version > 2 || (place.x == 0 && place.y == 0) { job.rac.pos.saturating_sub(1) } else { 0 };
        let end = job.rac.end.min(job.bytes.len());
        gb = Bits { d: &job.bytes[skip.min(end)..end], pos: 0 };
    }
    let (x, y, w, h) = (place.x, place.y, place.w, place.h);
    let mut dec = SliceDec { cfg, rac: job.rac, gb, golomb, run_index: 0, planes };
    let bps = if cfg.bits == 0 { 8 } else { cfg.bits };
    let mut out = Vec::new();
    if cfg.colorspace == 0 {
        let bits = if bps <= 8 { 8 } else { bps };
        let mut y_plane = vec![0u16; w * h];
        dec.plane(w, h, 0, bits, &mut y_plane)?;
        out.push(y_plane);
        if cfg.chroma_planes {
            let (cw, ch) = (ceil_shift(w, cfg.hshift), ceil_shift(h, cfg.vshift));
            for _ in 0..2 {
                let mut c = vec![0u16; cw * ch];
                dec.plane(cw, ch, 1, bits, &mut c)?;
                out.push(c);
            }
        }
        if cfg.transparency {
            let mut a = vec![0u16; w * h];
            dec.plane(w, h, 2, bits, &mut a)?;
            if cfg.pixel_format().is_ok_and(PixelFormat::has_alpha) {
                out.push(a);
            }
        }
    } else {
        out = vec![vec![0u16; w * h]; 3 + cfg.transparency as usize];
        dec.rgb(w, h, &mut out)?;
    }
    Ok(SliceOut { x, y, w, h, planes: out })
}

// ---------------------------------------------------------------------------------------------
// the decoder

/// An FFV1 decoder.
pub struct Ffv1Decoder {
    width: usize,
    height: usize,
    cfg: Config,
    /// Whether the configuration came from the codec data (version 3), not from key frames.
    from_extra: bool,
    standard: Tables,
    slices: Vec<SliceState>,
    slice_count: usize,
    key_ok: bool,
    threads: usize,
}

/// Whether a packet is a key frame: the first bit the range coder decodes.
pub fn is_keyframe(data: &[u8]) -> Option<bool> {
    let [a, b, ..] = *data else { return None };
    Some(((a as i32) << 8 | b as i32) >= 0x7F80)
}

impl Ffv1Decoder {
    pub fn new(s: &StreamInfo) -> Result<Ffv1Decoder> {
        let StreamParams::Video { width, height, .. } = s.params else { return Err(bad("not a video stream")) };
        Self::with_size(&s.extradata, width as usize, height as usize)
    }

    fn with_size(extra: &[u8], width: usize, height: usize) -> Result<Ffv1Decoder> {
        if width == 0 || height == 0 || width as u64 * height as u64 > MAX_PIXELS {
            return Err(bad("the picture size is not usable"));
        }
        let (cfg, from_extra) = if extra.is_empty() { (Config::new(), false) } else { (read_extra_header(extra, width, height)?, true) };
        if from_extra {
            cfg.pixel_format()?;
        }
        Ok(Ffv1Decoder {
            width,
            height,
            cfg,
            from_extra,
            standard: Tables::standard(),
            slices: Vec::new(),
            slice_count: 0,
            key_ok: false,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()).min(16),
        })
    }

    /// The pixel format a stream decodes to, from its codec data, or for versions 0 and 1 from its
    /// first packet.
    pub fn probe_format(extra: &[u8], first: &[u8], width: u32, height: u32) -> Option<PixelFormat> {
        let mut d = Self::with_size(extra, width as usize, height as usize).ok()?;
        if !d.from_extra {
            let mut rac = Rac::new(first, &d.standard).ok()?;
            if !rac.get(&mut 128) {
                return None;
            }
            d.read_key_header(&mut rac).ok()?;
        }
        d.cfg.pixel_format().ok()
    }

    /// The parameters in a version 0 or 1 key frame, then (for every version) the slice layout.
    fn read_key_header(&mut self, rac: &mut Rac) -> Result<()> {
        if !self.from_extra {
            let mut state = [128u8; 32];
            let mut f = Config::new();
            let v = rac.symbol(&mut state, false)?;
            if !(0..2).contains(&v) {
                return Err(bad(format!("invalid version {v} in a version 0 or 1 header")));
            }
            f.version = v as u32;
            f.ac = rac.symbol(&mut state, false)?;
            if f.ac == AC_RANGE_CUSTOM_TAB {
                let t = &self.standard;
                for i in 1..256 {
                    let st = rac.symbol(&mut state, true)?.wrapping_add(t.one[i] as i32);
                    if !(1..=255).contains(&st) {
                        return Err(bad("invalid state transition"));
                    }
                    f.state_transition[i] = st as u8;
                }
            } else if !(0..=1).contains(&f.ac) {
                return Err(bad(format!("unknown coder {}", f.ac)));
            }
            f.colorspace = rac.symbol(&mut state, false)?;
            f.bits = if f.version > 0 { rac.symbol(&mut state, false)? as u32 } else { 8 };
            f.chroma_planes = rac.get(&mut state[0]);
            f.hshift = rac.symbol(&mut state, false)? as u32;
            f.vshift = rac.symbol(&mut state, false)? as u32;
            f.transparency = rac.get(&mut state[0]);
            if f.hshift > 4 || f.vshift > 4 {
                return Err(bad("invalid chroma shift"));
            }
            f.plane_count = 2 + f.transparency as usize;
            f.pixel_format()?;
            let (q, cc) = read_quant_tables(rac)?;
            f.quant = vec![*q];
            f.context_count = vec![cc];
            f.initial = vec![None];
            self.cfg = f;
            self.slice_count = 1;
        } else {
            self.cfg.pixel_format()?;
            // version 3: the slices are counted from their trailers when the frame is split
            self.slice_count = 0;
        }
        // fresh adaptive states for every slice
        let n = self.cfg.num_h * self.cfg.num_v;
        self.slices = (0..n)
            .map(|_| {
                let mut s = SliceState::default();
                for i in 0..self.cfg.plane_count {
                    let mut p = PlaneState::default();
                    if !self.from_extra {
                        p.cc = self.cfg.context_count[0];
                        p.qt = 0;
                    }
                    let _ = i;
                    s.planes.push(p);
                }
                s
            })
            .collect();
        Ok(())
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<VideoFrame> {
        let mut rac = Rac::new(data, &self.standard)?;
        let key = rac.get(&mut 128);
        if key {
            self.key_ok = false;
            self.read_key_header(&mut rac)?;
            self.key_ok = true;
        } else if !self.key_ok {
            return Err(bad("a frame that is not a key frame comes before any key frame"));
        }
        let cfg = &self.cfg;
        let (width, height) = (self.width, self.height);
        let trailer = 3 + 5 * (cfg.ec != 0) as usize;

        // where each slice lies in the packet
        let mut spans: Vec<(usize, usize)> = Vec::new(); // (start, length)
        if cfg.version > 2 {
            if key {
                // count the slices from the end
                let mut p = data.len();
                let mut n = 0;
                while n < MAX_SLICES && trailer < p {
                    let size = (data[p - trailer] as usize) << 16 | (data[p - trailer + 1] as usize) << 8 | data[p - trailer + 2] as usize;
                    if size + trailer > p {
                        break;
                    }
                    p -= size + trailer;
                    n += 1;
                }
                self.slice_count = n;
            }
            let count = self.slice_count;
            if count == 0 || count > self.slices.len() {
                return Err(bad(format!("slice count {count} is invalid")));
            }
            let mut end = data.len();
            spans = vec![(0, 0); count];
            for i in (0..count).rev() {
                if trailer > end {
                    return Err(bad("the slice pointer chain is broken"));
                }
                let len = ((data[end - trailer] as usize) << 16 | (data[end - trailer + 1] as usize) << 8 | data[end - trailer + 2] as usize) + trailer;
                if len > end {
                    return Err(bad("the slice pointer chain is broken"));
                }
                // the first slice starts the packet whatever the chain says, as FFmpeg has it
                spans[i] = (if i == 0 { 0 } else { end - len }, len);
                end -= len;
            }
            if cfg.ec != 0 {
                for (i, &(s, l)) in spans.iter().enumerate() {
                    if crc32_fast(cfg.crcref, &data[s..s + l]) != cfg.crcref {
                        return Err(bad(format!("the CRC of slice {i} does not match")));
                    }
                }
            }
        } else {
            spans.push((0, data.len()));
        }

        // a range coder for each slice: the first continues the one that read the key bit and the header
        let mut jobs: Vec<Job> = Vec::new();
        let mut rac0 = Some(rac);
        for (i, (st, &(start, len))) in self.slices.iter_mut().zip(&spans).enumerate() {
            let bytes = &data[start..start + len];
            let r = if i == 0 {
                let mut r = rac0.take().unwrap();
                r.end = len;
                r
            } else {
                Rac::new(bytes, &self.standard)?
            };
            let place = (cfg.version <= 2).then_some(Place { x: 0, y: 0, w: width, h: height });
            jobs.push(Job { state: st, rac: r, bytes, place });
        }

        let outs: Vec<Result<SliceOut>> = if jobs.len() > 1 && self.threads > 1 {
            let per = jobs.len().div_ceil(self.threads);
            let mut results: Vec<Option<Result<SliceOut>>> = Vec::new();
            results.resize_with(jobs.len(), || None);
            std::thread::scope(|sc| {
                let mut handles = Vec::new();
                let mut it = jobs.into_iter();
                loop {
                    let group: Vec<Job> = it.by_ref().take(per).collect();
                    if group.is_empty() {
                        break;
                    }
                    handles.push(sc.spawn(move || group.into_iter().map(|j| decode_slice(cfg, key, width, height, j)).collect::<Vec<_>>()));
                }
                let mut at = 0;
                for h in handles {
                    for r in h.join().unwrap_or_else(|_| vec![Err(bad("a slice thread panicked"))]) {
                        results[at] = Some(r);
                        at += 1;
                    }
                }
            });
            results.into_iter().map(|r| r.unwrap_or_else(|| Err(bad("a slice was lost")))).collect()
        } else {
            jobs.into_iter().map(|j| decode_slice(cfg, key, width, height, j)).collect()
        };

        // assemble the picture
        let fmt = cfg.pixel_format()?;
        let dims = fmt.planes(width, height);
        let mut planes: Vec<Vec<u8>> = dims.iter().map(|&(w, h, b)| vec![0u8; w * h * b]).collect();
        let (hs, vs) = if cfg.colorspace == 0 { (cfg.hshift, cfg.vshift) } else { (0, 0) };
        for o in outs {
            let o = o?;
            if o.x + o.w > width || o.y + o.h > height {
                return Err(bad("a slice lies outside the picture (2)"));
            }
            if matches!(fmt, PixelFormat::Rgb24 | PixelFormat::Rgba) {
                let (r, g, b) = (&o.planes[0], &o.planes[1], &o.planes[2]);
                let bpp = if fmt == PixelFormat::Rgba { 4 } else { 3 };
                for yy in 0..o.h {
                    let row = ((o.y + yy) * width + o.x) * bpp;
                    for xx in 0..o.w {
                        let i = yy * o.w + xx;
                        planes[0][row + xx * bpp] = r[i] as u8;
                        planes[0][row + xx * bpp + 1] = g[i] as u8;
                        planes[0][row + xx * bpp + 2] = b[i] as u8;
                        if bpp == 4 {
                            planes[0][row + xx * bpp + 3] = o.planes[3][i] as u8;
                        }
                    }
                }
                continue;
            }
            for (pi, src) in o.planes.iter().enumerate() {
                // the luma and the alpha plane are full size
                let (sw, sh, px, py) = if pi == 0 || pi == 3 {
                    (o.w, o.h, o.x, o.y)
                } else {
                    (ceil_shift(o.w, hs), ceil_shift(o.h, vs), o.x >> hs, o.y >> vs)
                };
                let (pw, ph, bpp) = dims[pi];
                if px + sw > pw || py + sh > ph {
                    return Err(bad("a slice lies outside the picture (3)"));
                }
                let dst = &mut planes[pi];
                for yy in 0..sh {
                    let srow = &src[yy * sw..(yy + 1) * sw];
                    let at = ((py + yy) * pw + px) * bpp;
                    if bpp == 1 {
                        for (d, &s) in dst[at..at + sw].iter_mut().zip(srow) {
                            *d = s as u8;
                        }
                    } else {
                        for (d, &s) in dst[at..at + sw * 2].as_chunks_mut::<2>().0.iter_mut().zip(srow) {
                            *d = s.to_le_bytes();
                        }
                    }
                }
            }
        }
        Ok(VideoFrame { width: width as u32, height: height as u32, pix_fmt: fmt, pts: 0, planes })
    }
}

impl Decoder for Ffv1Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        if packet.data.is_empty() {
            return Ok(Vec::new());
        }
        let mut v = self.decode_frame(&packet.data)?;
        v.pts = packet.pts;
        Ok(vec![Frame::Video(v)])
    }

    fn reset(&mut self) -> bool {
        self.key_ok = false;
        true
    }
}

#[cfg(test)]
mod tests;
