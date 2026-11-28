//! ADPCM decoders: IMA ADPCM in WAV form (`adpcm_ima_wav`, 2 to 5 bits a sample) and in QuickTime form
//! (`adpcm_ima_qt`, `ima4`), Microsoft ADPCM (`adpcm_ms`), Flash's (`adpcm_swf`) and Yamaha's
//! (`adpcm_yamaha`), as FFmpeg's `adpcm.c` decodes them, to 16-bit samples.
//!
//! A packet holds whole blocks. The block length comes from the stream's `extradata`, in the form
//! [`wave_extradata`] makes from a WAVEFORMATEX: the block alignment and the bits a sample as 16-bit
//! little-endian numbers, then the format's extension (the samples a block holds, and for Microsoft
//! ADPCM the coefficient table). IMA QuickTime (blocks of 34 bytes a channel), Flash and Yamaha ADPCM
//! need no extradata. A packet longer than a block is decoded a block at a time, and a last block
//! cut short is decoded as far as it goes, as FFmpeg's ADPCM parser and decoder do together; one too
//! short for its header is dropped.
//!
//! IMA QuickTime and Yamaha ADPCM carry their state from packet to packet; the others restart at each block.

use ironav_core::{AudioFrame, CodecId, Decoder, Error, Frame, Packet, Result, StreamInfo, StreamParams};

const STEP: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371,
    408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132,
    7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];
const INDEX4: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];
const INDEX2: [i32; 4] = [-1, 2, -1, 2];
const INDEX3: [i32; 8] = [-1, -1, 1, 2, -1, -1, 1, 2];
const INDEX5: [i32; 32] = [-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 6, 8, 10, 13, 16, -1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 6, 8, 10, 13, 16];
/// The bytes of a sub-block of 2, 3, 4 and 5-bit IMA WAV samples (a channel's) and the samples it holds.
const IMA_BLOCK_BYTES: [usize; 4] = [4, 12, 4, 20];
const IMA_BLOCK_SAMPLES: [usize; 4] = [16, 32, 8, 32];
const MS_ADAPT: [i32; 16] = [230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230];
/// Microsoft ADPCM's standard coefficient pairs, in 256ths.
const MS_COEFS: [(i32, i32); 7] = [(256, 0), (512, -256), (0, 0), (192, 64), (240, 0), (460, -208), (392, -232)];
const YAMAHA_DIFF: [i32; 16] = [1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15];
const YAMAHA_SCALE: [i32; 16] = [230, 230, 230, 230, 307, 409, 512, 614, 230, 230, 230, 230, 307, 409, 512, 614];
const SWF_INDEX: [&[i32]; 4] = [&[-1, 2], &[-1, -1, 2, 4], &[-1, -1, -1, -1, 2, 4, 6, 8], &[-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 6, 8, 10, 13, 16]];

/// The most pairs a Microsoft ADPCM coefficient table may have.
const MAX_COEFS: usize = 256;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!("ADPCM: {msg}"))
}

/// The extradata of a stream from the body of a WAVEFORMATEX (from `wFormatTag` on): the block
/// alignment and the bits a sample, then what follows `cbSize`.
pub fn wave_extradata(fmt: &[u8]) -> Vec<u8> {
    if fmt.len() < 16 {
        return Vec::new();
    }
    let mut v = Vec::new();
    v.extend_from_slice(&fmt[12..14]);
    v.extend_from_slice(&fmt[14..16]);
    if fmt.len() >= 18 {
        let cb = u16::from_le_bytes([fmt[16], fmt[17]]) as usize;
        v.extend_from_slice(fmt.get(18..18 + cb).unwrap_or(&fmt[18..]));
    }
    v
}

/// Whether `codec` is one of the ADPCM codecs of this module.
pub fn is_adpcm(codec: CodecId) -> bool {
    kind_of(codec).is_some()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    ImaWav,
    Ms,
    ImaQt,
    Swf,
    Yamaha,
}

fn kind_of(codec: CodecId) -> Option<Kind> {
    Some(match codec {
        CodecId::AdpcmImaWav => Kind::ImaWav,
        CodecId::AdpcmMs => Kind::Ms,
        CodecId::AdpcmImaQt => Kind::ImaQt,
        CodecId::AdpcmSwf => Kind::Swf,
        CodecId::AdpcmYamaha => Kind::Yamaha,
        _ => return None,
    })
}

/// What the extradata says of the format.
struct Format {
    kind: Kind,
    channels: usize,
    /// Bytes a block, 0 for none (the packet is one block).
    block_align: usize,
    bits: usize,
    /// Microsoft ADPCM's coefficient pairs, in 256ths.
    coefs: Vec<(i32, i32)>,
}

impl Format {
    fn new(codec: CodecId, channels: u16, extradata: &[u8]) -> Result<Self> {
        let kind = kind_of(codec).ok_or_else(|| bad(format!("{} is not an ADPCM codec", codec.name())))?;
        let channels = channels as usize;
        let max = if kind == Kind::Ms { 6 } else { 2 };
        if channels == 0 || channels > max {
            return Err(bad(format!("{channels} channels (1 to {max} are decoded)")));
        }
        let word = |at: usize| extradata.get(at..at + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]) as usize);
        let mut f = Format { kind, channels, block_align: word(0), bits: word(2), coefs: Vec::new() };
        match kind {
            Kind::ImaWav => {
                if !(2..=5).contains(&f.bits) {
                    return Err(bad(format!("IMA WAV with {} bits a sample (2 to 5 are decoded)", f.bits)));
                }
            }
            Kind::Ms => {
                // the extension: samples a block, the number of coefficient pairs, the pairs
                let n = word(6);
                if n > 0 && n <= MAX_COEFS && extradata.len() >= 8 + n * 4 {
                    let s = |at: usize| i16::from_le_bytes([extradata[at], extradata[at + 1]]) as i32;
                    f.coefs = (0..n).map(|i| (s(8 + i * 4), s(10 + i * 4))).collect();
                } else {
                    f.coefs = MS_COEFS.to_vec();
                }
            }
            Kind::ImaQt => f.block_align = 34 * channels,
            Kind::Swf | Kind::Yamaha => f.block_align = 0,
        }
        Ok(f)
    }

    /// The frames (samples of a channel) in a block of `bytes`; 0 when it is too short to decode.
    /// (Flash ADPCM packs its count in its data, and is not counted here.)
    fn block_frames(&self, bytes: usize) -> usize {
        let ch = self.channels;
        match self.kind {
            Kind::ImaWav => {
                if bytes < 4 * ch {
                    return 0;
                }
                1 + (bytes - 4 * ch) / (IMA_BLOCK_BYTES[self.bits - 2] * ch) * IMA_BLOCK_SAMPLES[self.bits - 2]
            }
            Kind::Ms => {
                // the header is 7 bytes a channel
                if bytes < 7 * ch {
                    return 0;
                }
                (bytes - 6 * ch) * 2 / ch
            }
            Kind::ImaQt => {
                if bytes < 34 * ch {
                    0
                } else {
                    64
                }
            }
            Kind::Yamaha => bytes * 2 / ch,
            Kind::Swf => 0,
        }
    }

    /// The pieces a packet of `len` bytes is decoded in.
    fn chunk(&self, len: usize) -> usize {
        match self.block_align {
            0 => len.max(1),
            a => a,
        }
    }
}

/// The frames a packet of `bytes` bytes decodes to (0 for Flash ADPCM, whose count is in its data),
/// for container readers that give packets their times from the sample count.
pub fn frames_in(codec: CodecId, channels: u16, extradata: &[u8], bytes: usize) -> usize {
    let Ok(f) = Format::new(codec, channels, extradata) else { return 0 };
    let step = f.chunk(bytes);
    let mut total = 0;
    let mut at = 0;
    while at < bytes {
        let n = step.min(bytes - at);
        total += f.block_frames(n);
        at += n;
    }
    total
}

#[derive(Clone, Copy, Default)]
struct Chan {
    predictor: i32,
    step_index: i32,
    /// Yamaha's step
    step: i32,
}

#[derive(Clone, Copy, Default)]
struct MsChan {
    c1: i32,
    c2: i32,
    idelta: i32,
    s1: i32,
    s2: i32,
}

fn clip16(v: i32) -> i32 {
    v.clamp(-32768, 32767)
}

/// IMA ADPCM's step (a nibble of 4 bits), as `ff_adpcm_ima_qt_expand_nibble`.
fn ima_nibble(c: &mut Chan, nibble: i32) -> i16 {
    let step = STEP[c.step_index as usize];
    let idx = (c.step_index + INDEX4[nibble as usize]).clamp(0, 88);
    let mut diff = step >> 3;
    if nibble & 4 != 0 {
        diff += step;
    }
    if nibble & 2 != 0 {
        diff += step >> 1;
    }
    if nibble & 1 != 0 {
        diff += step >> 2;
    }
    let p = if nibble & 8 != 0 { c.predictor - diff } else { c.predictor + diff };
    c.predictor = clip16(p);
    c.step_index = idx;
    c.predictor as i16
}

/// A sample of `bps` bits (2 to 5) of IMA WAV, as `adpcm_ima_wav_expand_nibble`.
fn ima_bits(c: &mut Chan, nibble: i32, bps: usize) -> i16 {
    let shift = bps - 1;
    let table: &[i32] = match bps {
        2 => &INDEX2,
        3 => &INDEX3,
        4 => &INDEX4,
        _ => &INDEX5,
    };
    let step = STEP[c.step_index as usize];
    let idx = (c.step_index + table[nibble as usize]).clamp(0, 88);
    let sign = nibble & (1 << shift) != 0;
    let delta = nibble & ((1 << shift) - 1);
    let mut diff = step >> shift;
    for i in 0..shift {
        if delta & (1 << i) != 0 {
            diff += step >> (shift - 1 - i);
        }
    }
    let p = if sign { c.predictor - diff } else { c.predictor + diff };
    c.predictor = clip16(p);
    c.step_index = idx;
    c.predictor as i16
}

/// Reads fields of bits least significant first, from a block of bytes.
struct BitsLe<'a> {
    d: &'a [u8],
    pos: usize,
}

impl BitsLe<'_> {
    fn get(&mut self, n: usize) -> i32 {
        let mut v = 0i32;
        for i in 0..n {
            let byte = self.d.get(self.pos >> 3).copied().unwrap_or(0);
            v |= (((byte >> (self.pos & 7)) & 1) as i32) << i;
            self.pos += 1;
        }
        v
    }
}

/// Reads fields of bits most significant first.
struct BitsBe<'a> {
    d: &'a [u8],
    pos: usize,
}

impl BitsBe<'_> {
    fn get(&mut self, n: usize) -> i32 {
        let mut v = 0i32;
        for _ in 0..n {
            let byte = self.d.get(self.pos >> 3).copied().unwrap_or(0);
            v = v << 1 | ((byte >> (7 - (self.pos & 7))) & 1) as i32;
            self.pos += 1;
        }
        v
    }
    fn get_signed(&mut self, n: usize) -> i32 {
        let v = self.get(n);
        (v << (32 - n)) >> (32 - n)
    }
}

fn s16(d: &[u8], at: usize) -> i32 {
    i16::from_le_bytes([d[at], d[at + 1]]) as i32
}

/// Decodes ADPCM packets to interleaved samples.
pub struct AdpcmDecoder {
    f: Format,
    sample_rate: u32,
    st: [Chan; 8],
    /// The stream's packet durations are in samples (its time base is 1/rate), so a packet that lasts
    /// less than the frames it decodes to has padding at its end, which is cut off.
    in_samples: bool,
}

impl AdpcmDecoder {
    pub fn new(s: &StreamInfo) -> Result<Self> {
        let StreamParams::Audio { sample_rate, channels } = s.params else {
            return Err(bad("not an audio stream"));
        };
        let in_samples = s.time_base.num == 1 && s.time_base.den == sample_rate as i64;
        Ok(Self { f: Format::new(s.codec, channels, &s.extradata)?, sample_rate, st: [Chan::default(); 8], in_samples })
    }

    /// IMA ADPCM in WAV form: a header of a predictor and a step index a channel, then groups of
    /// samples a channel at a time.
    fn ima_wav(&mut self, d: &[u8], nb: usize, planes: &mut [Vec<i16>]) -> Result<()> {
        let ch = self.f.channels;
        for i in 0..ch {
            let c = &mut self.st[i];
            c.predictor = s16(d, i * 4);
            planes[i][0] = c.predictor as i16;
            c.step_index = d[i * 4 + 2] as i32;
            if c.step_index > 88 {
                return Err(bad(format!("step_index[{i}] = {}", c.step_index)));
            }
        }
        let bits = self.f.bits;
        if bits != 4 {
            let spb = IMA_BLOCK_SAMPLES[bits - 2];
            let bs = IMA_BLOCK_BYTES[bits - 2];
            let mut temp = [0u8; 20];
            for n in 0..(nb - 1) / spb {
                for i in 0..ch {
                    for (j, t) in temp.iter_mut().take(bs).enumerate() {
                        *t = d[4 * ch + bs * n * ch + (j % 4) + (j / 4) * (ch * 4) + i * 4];
                    }
                    let mut g = BitsLe { d: &temp[..bs], pos: 0 };
                    for m in 0..spb {
                        let nib = g.get(bits);
                        planes[i][1 + n * spb + m] = ima_bits(&mut self.st[i], nib, bits);
                    }
                }
            }
        } else {
            let mut pos = 4 * ch;
            for n in 0..(nb - 1) / 8 {
                for i in 0..ch {
                    for m in (0..8).step_by(2) {
                        let v = d[pos] as i32;
                        pos += 1;
                        planes[i][1 + n * 8 + m] = ima_nibble(&mut self.st[i], v & 15);
                        planes[i][2 + n * 8 + m] = ima_nibble(&mut self.st[i], v >> 4);
                    }
                }
            }
        }
        Ok(())
    }

    /// IMA ADPCM, QuickTime: 34 bytes a channel, a 9-bit predictor with a 7-bit step index, then 64 samples.
    fn ima_qt(&mut self, d: &[u8], planes: &mut [Vec<i16>]) -> Result<()> {
        let mut pos = 0;
        for (ch, plane) in planes.iter_mut().enumerate() {
            let head = i16::from_be_bytes([d[pos], d[pos + 1]]) as i32;
            pos += 2;
            let step_index = head & 0x7F;
            let predictor = head & !0x7F;
            let cs = &mut self.st[ch];
            // a predictor within 0x7F of the running one, with the same step index, keeps the running one
            if !(cs.step_index == step_index && (predictor - cs.predictor).abs() <= 0x7F) {
                cs.step_index = step_index;
                cs.predictor = predictor;
            }
            if cs.step_index > 88 {
                return Err(bad(format!("step_index[{ch}] = {}", cs.step_index)));
            }
            for m in (0..64).step_by(2) {
                let v = d[pos] as i32;
                pos += 1;
                plane[m] = ima_nibble(cs, v & 15);
                plane[m + 1] = ima_nibble(cs, v >> 4);
            }
        }
        Ok(())
    }

    /// Microsoft ADPCM: a header a channel (all channels' fields grouped for one or two channels), then nibbles.
    fn ms(&mut self, d: &[u8], nb: usize, planes: &mut [Vec<i16>]) -> Result<()> {
        let ch = self.f.channels;
        let coefs = &self.f.coefs;
        // the coefficient pair a block's predictor index selects
        let pair = |i: i32, ch: usize| coefs.get(i as usize).copied().ok_or_else(|| bad(format!("block_predictor[{ch}] = {i}")));
        let nibble = |c: &mut MsChan, nib: i32| -> i16 {
            let mut p = ((c.s1 as i64 * c.c1 as i64 + c.s2 as i64 * c.c2 as i64) / 256) as i32;
            p = p.wrapping_add((if nib & 8 != 0 { nib - 16 } else { nib }).wrapping_mul(c.idelta));
            c.s2 = c.s1;
            c.s1 = clip16(p);
            c.idelta = (MS_ADAPT[nib as usize].wrapping_mul(c.idelta)) >> 8;
            c.idelta = c.idelta.clamp(16, i32::MAX / 768);
            c.s1 as i16
        };
        let mut chans = [MsChan::default(); 6];
        if ch > 2 {
            let mut pos = 0;
            for (i, plane) in planes.iter_mut().enumerate() {
                let (c1, c2) = pair(d[pos] as i32, i)?;
                let c = &mut chans[i];
                *c = MsChan { c1, c2, idelta: s16(d, pos + 1), s1: s16(d, pos + 3), s2: s16(d, pos + 5) };
                pos += 7;
                plane[0] = c.s2 as i16;
                plane[1] = c.s1 as i16;
                for n in 0..(nb - 2) >> 1 {
                    let byte = d[pos] as i32;
                    pos += 1;
                    plane[2 + n * 2] = nibble(c, byte >> 4);
                    plane[3 + n * 2] = nibble(c, byte & 15);
                }
            }
        } else {
            let st = ch == 2;
            let mut pos = 0;
            for (i, c) in chans.iter_mut().enumerate().take(ch) {
                let (c1, c2) = pair(d[pos] as i32, i)?;
                c.c1 = c1;
                c.c2 = c2;
                pos += 1;
            }
            for c in chans.iter_mut().take(ch) {
                c.idelta = s16(d, pos);
                pos += 2;
            }
            for c in chans.iter_mut().take(ch) {
                c.s1 = s16(d, pos);
                pos += 2;
            }
            for c in chans.iter_mut().take(ch) {
                c.s2 = s16(d, pos);
                pos += 2;
            }
            for i in 0..ch {
                planes[i][0] = chans[i].s2 as i16;
                planes[i][1] = chans[i].s1 as i16;
            }
            // mono: two samples of the one channel a byte; stereo: one of each
            let mut at = 2;
            for _ in 0..(nb - 2) >> (1 - st as usize) {
                let byte = d[pos] as i32;
                pos += 1;
                if st {
                    planes[0][at] = nibble(&mut chans[0], byte >> 4);
                    planes[1][at] = nibble(&mut chans[1], byte & 15);
                    at += 1;
                } else {
                    planes[0][at] = nibble(&mut chans[0], byte >> 4);
                    planes[0][at + 1] = nibble(&mut chans[0], byte & 15);
                    at += 2;
                }
            }
        }
        Ok(())
    }

    /// Yamaha ADPCM: nibbles, the low one first; stereo alternates channels a nibble at a time.
    fn yamaha(&mut self, d: &[u8]) -> Vec<i16> {
        let ch = self.f.channels;
        let mut out = Vec::with_capacity(d.len() * 2);
        let expand = |c: &mut Chan, nib: usize| -> i16 {
            if c.step == 0 {
                c.predictor = 0;
                c.step = 127;
            }
            c.predictor = clip16(c.predictor + c.step * YAMAHA_DIFF[nib] / 8);
            c.step = ((c.step * YAMAHA_SCALE[nib]) >> 8).clamp(127, 24576);
            c.predictor as i16
        };
        for &b in d {
            let (lo, hi) = ((b & 15) as usize, (b >> 4) as usize);
            out.push(expand(&mut self.st[0], lo));
            out.push(expand(&mut self.st[usize::from(ch == 2)], hi));
        }
        out
    }

    /// Flash ADPCM: a packet is bit-packed, MSB first: the bits a sample, then blocks of up to 4096
    /// frames, each starting with a 16-bit predictor and a 6-bit step index a channel.
    fn swf(&mut self, d: &[u8]) -> Vec<i16> {
        let ch = self.f.channels;
        let mut out = Vec::new();
        let mut g = BitsBe { d, pos: 0 };
        let nb_bits = g.get(2) as usize + 2;
        let table = SWF_INDEX[nb_bits - 2];
        let k0 = 1 << (nb_bits - 2);
        let signmask = 1 << (nb_bits - 1);
        let size = d.len() * 8;
        while g.pos + 22 * ch <= size {
            for i in 0..ch {
                self.st[i].predictor = g.get_signed(16);
                self.st[i].step_index = g.get(6);
                out.push(self.st[i].predictor as i16);
            }
            let mut count = 0;
            while g.pos + nb_bits * ch <= size && count < 4095 {
                for i in 0..ch {
                    let delta = g.get(nb_bits);
                    let c = &mut self.st[i];
                    let mut step = STEP[(c.step_index as usize).min(88)];
                    let mut vpdiff = 0;
                    let mut k = k0;
                    loop {
                        if delta & k != 0 {
                            vpdiff += step;
                        }
                        step >>= 1;
                        k >>= 1;
                        if k == 0 {
                            break;
                        }
                    }
                    vpdiff += step;
                    if delta & signmask != 0 {
                        c.predictor -= vpdiff;
                    } else {
                        c.predictor += vpdiff;
                    }
                    c.step_index = (c.step_index + table[(delta & !signmask) as usize]).clamp(0, 88);
                    c.predictor = clip16(c.predictor);
                    out.push(c.predictor as i16);
                }
                count += 1;
            }
        }
        out
    }

    fn decode_packet(&mut self, d: &[u8]) -> Result<Vec<i16>> {
        let ch = self.f.channels;
        match self.f.kind {
            Kind::Yamaha => return Ok(self.yamaha(d)),
            Kind::Swf => {
                if d.is_empty() {
                    return Err(bad("empty packet"));
                }
                return Ok(self.swf(d));
            }
            _ => {}
        }
        let step = self.f.chunk(d.len());
        let mut out = Vec::new();
        let mut at = 0;
        while at < d.len() {
            let n = step.min(d.len() - at);
            let block = &d[at..at + n];
            at += n;
            let nb = self.f.block_frames(n);
            if nb == 0 {
                continue; // too short to hold a header
            }
            let mut planes = vec![vec![0i16; nb]; ch];
            match self.f.kind {
                Kind::ImaWav => self.ima_wav(block, nb, &mut planes)?,
                Kind::ImaQt => self.ima_qt(block, &mut planes)?,
                _ => self.ms(block, nb, &mut planes)?,
            }
            for k in 0..nb {
                for p in &planes {
                    out.push(p[k]);
                }
            }
        }
        if out.is_empty() {
            return Err(bad(format!("a packet of {} bytes holds no whole block header", d.len())));
        }
        Ok(out)
    }
}

impl Decoder for AdpcmDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let mut pcm = self.decode_packet(&packet.data)?;
        let ch = self.f.channels;
        if self.in_samples && packet.duration > 0 && (packet.duration as usize) < pcm.len() / ch {
            pcm.truncate(packet.duration as usize * ch);
        }
        let samples = pcm.iter().map(|&s| s as f64 / 32768.0).collect();
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: self.sample_rate, channels: self.f.channels as u16, pts: packet.pts, samples })])
    }

    /// Forgets the state QuickTime IMA and Yamaha ADPCM carry between packets.
    fn reset(&mut self) -> bool {
        self.st = [Chan::default(); 8];
        true
    }
}

#[cfg(test)]
mod tests;
