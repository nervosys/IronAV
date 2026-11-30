//! Writers of PGS display sets and DVD subpackets, for tests of the decoders and of the readers and
//! players that feed them. They write what the decoders read, with a known bitmap and palette.

/// One PGS segment: its type, a 16-bit length and the body.
pub fn pgs_segment(kind: u8, body: &[u8]) -> Vec<u8> {
    let mut s = vec![kind];
    s.extend_from_slice(&(body.len() as u16).to_be_bytes());
    s.extend_from_slice(body);
    s
}

/// The run-length coding of PGS objects for `pixels` (palette indices), `w` by `h`.
pub fn pgs_rle(pixels: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in pixels.chunks(w).take(h) {
        let mut x = 0;
        while x < w {
            let c = row[x];
            let n = row[x..].iter().take_while(|&&p| p == c).count().min(16383);
            match (c, n) {
                (c, 1) if c != 0 => out.push(c),
                (0, n) if n < 64 => out.extend_from_slice(&[0, n as u8]),
                (0, n) => out.extend_from_slice(&[0, 0x40 | (n >> 8) as u8, n as u8]),
                (c, n) if n < 64 => out.extend_from_slice(&[0, 0x80 | n as u8, c]),
                (c, n) => out.extend_from_slice(&[0, 0xC0 | (n >> 8) as u8, n as u8, c]),
            }
            x += n;
        }
        out.extend_from_slice(&[0, 0]);
    }
    out
}

/// An object to show: its id, position and its pixels (palette indices, `w * h`).
pub struct PgsObject {
    pub id: u16,
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
    pub pixels: Vec<u8>,
    /// Crop the object to this (x, y, w, h), or show all of it.
    pub crop: Option<[u16; 4]>,
    pub forced: bool,
}

/// The segments of a display set on a `canvas`: PCS, WDS, PDS (entries are index, Y, Cr, Cb, alpha),
/// the objects as ODS segments (their RLE data cut every `chunk` bytes, if that is not 0) and END.
/// `state` is the composition state (0 normal, 1 acquisition point, 2 epoch start).
pub fn pgs_display_set(canvas: (u16, u16), state: u8, palette: &[[u8; 5]], objects: &[PgsObject], chunk: usize) -> Vec<Vec<u8>> {
    let mut pcs = Vec::new();
    pcs.extend_from_slice(&canvas.0.to_be_bytes());
    pcs.extend_from_slice(&canvas.1.to_be_bytes());
    pcs.extend_from_slice(&[0x10, 0, 1, state << 6, 0, 0, objects.len() as u8]);
    for o in objects {
        pcs.extend_from_slice(&o.id.to_be_bytes());
        pcs.push(0);
        pcs.push(if o.crop.is_some() { 0x80 } else { 0 } | if o.forced { 0x40 } else { 0 });
        pcs.extend_from_slice(&o.x.to_be_bytes());
        pcs.extend_from_slice(&o.y.to_be_bytes());
        if let Some(c) = o.crop {
            c.iter().for_each(|v| pcs.extend_from_slice(&v.to_be_bytes()));
        }
    }
    let mut segments = vec![pgs_segment(0x16, &pcs)];
    if let Some(o) = objects.first() {
        let mut wds = vec![1, 0];
        [o.x, o.y, o.w, o.h].iter().for_each(|v| wds.extend_from_slice(&v.to_be_bytes()));
        segments.push(pgs_segment(0x17, &wds));
        let mut pds = vec![0, 0];
        palette.iter().for_each(|e| pds.extend_from_slice(e));
        segments.push(pgs_segment(0x14, &pds));
    }
    for o in objects {
        let rle = pgs_rle(&o.pixels, o.w as usize, o.h as usize);
        let size = if chunk == 0 { rle.len().max(1) } else { chunk };
        let mut parts: Vec<&[u8]> = rle.chunks(size).collect();
        if parts.is_empty() {
            parts.push(&[]);
        }
        let last = parts.len() - 1;
        for (i, part) in parts.iter().enumerate() {
            let mut ods = o.id.to_be_bytes().to_vec();
            ods.push(0);
            ods.push(if i == 0 { 0x80 } else { 0 } | if i == last { 0x40 } else { 0 });
            if i == 0 {
                ods.extend_from_slice(&((rle.len() + 4) as u32).to_be_bytes()[1..]);
                ods.extend_from_slice(&o.w.to_be_bytes());
                ods.extend_from_slice(&o.h.to_be_bytes());
            }
            ods.extend_from_slice(part);
            segments.push(pgs_segment(0x15, &ods));
        }
    }
    segments.push(pgs_segment(0x80, &[]));
    segments
}

/// A display set with no objects, which clears the screen.
pub fn pgs_clear_set(canvas: (u16, u16)) -> Vec<Vec<u8>> {
    pgs_display_set(canvas, 0, &[], &[], 0)
}

/// A `.sup` file: each display set (a list of segments) with its time on the 90 kHz clock, every
/// segment behind its own `PG` header.
pub fn sup_file(sets: &[(u32, Vec<Vec<u8>>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (pts, segments) in sets {
        for s in segments {
            out.extend_from_slice(b"PG");
            out.extend_from_slice(&pts.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(s);
        }
    }
    out
}

/// A DVD subpacket for a `w` by `h` picture of 2-bit pixels at (`x`, `y`) with the four colours' palette
/// indices and alphas, shown from the packet's time (`start` date) and, if `stop` is given, until that
/// date (both in 1024/90000 s after the packet's time).
#[allow(clippy::too_many_arguments)]
pub fn dvd_spu(x: u16, y: u16, w: u16, h: u16, pixels: &[u8], colormap: [u8; 4], alpha: [u8; 4], start: u16, stop: Option<u16>) -> Vec<u8> {
    let field = |first: usize| {
        let mut bits: Vec<u8> = Vec::new();
        let mut nibbles = Vec::new();
        for row in (first..h as usize).step_by(2) {
            let line = &pixels[row * w as usize..(row + 1) * w as usize];
            let mut i = 0;
            while i < line.len() {
                let c = line[i] & 3;
                let n = line[i..].iter().take_while(|&&p| p & 3 == c).count();
                if i + n == line.len() {
                    nibbles.extend_from_slice(&[0, 0, 0, c]);
                } else {
                    let n = n.min(255);
                    let v = ((n as u16) << 2) | c as u16;
                    let digits = if n < 4 { 1 } else if n < 16 { 2 } else if n < 64 { 3 } else { 4 };
                    for d in (0..digits).rev() {
                        nibbles.push(((v >> (4 * d)) & 15) as u8);
                    }
                    i += n;
                    continue;
                }
                i += n;
            }
            if nibbles.len() % 2 == 1 {
                nibbles.push(0);
            }
        }
        for p in nibbles.chunks(2) {
            bits.push(p[0] << 4 | p[1]);
        }
        bits
    };
    let (f1, f2) = (field(0), field(1));
    let off1 = 4usize;
    let off2 = off1 + f1.len();
    let cmd = off2 + f2.len();
    let mut seq = Vec::new();
    let next = if stop.is_some() { cmd + 24 } else { cmd };
    seq.extend_from_slice(&start.to_be_bytes());
    seq.extend_from_slice(&(next as u16).to_be_bytes());
    seq.push(0x01);
    seq.extend_from_slice(&[0x03, colormap[3] << 4 | colormap[2], colormap[1] << 4 | colormap[0]]);
    seq.extend_from_slice(&[0x04, alpha[3] << 4 | alpha[2], alpha[1] << 4 | alpha[0]]);
    let (x2, y2) = (x + w - 1, y + h - 1);
    seq.extend_from_slice(&[0x05, (x >> 4) as u8, ((x & 15) << 4) as u8 | (x2 >> 8) as u8, x2 as u8, (y >> 4) as u8, ((y & 15) << 4) as u8 | (y2 >> 8) as u8, y2 as u8]);
    seq.push(0x06);
    seq.extend_from_slice(&(off1 as u16).to_be_bytes());
    seq.extend_from_slice(&(off2 as u16).to_be_bytes());
    seq.push(0xFF);
    assert_eq!(seq.len(), 24);
    if let Some(stop) = stop {
        seq.extend_from_slice(&stop.to_be_bytes());
        seq.extend_from_slice(&((cmd + 24) as u16).to_be_bytes());
        seq.extend_from_slice(&[0x02, 0xFF]);
    }
    let mut spu = Vec::new();
    spu.extend_from_slice(&((cmd + seq.len()) as u16).to_be_bytes());
    spu.extend_from_slice(&(cmd as u16).to_be_bytes());
    spu.extend_from_slice(&f1);
    spu.extend_from_slice(&f2);
    spu.extend_from_slice(&seq);
    spu
}

/// One DVB subtitle segment: `0x0F`, its type, the page id, the length and the body.
pub fn dvb_segment(kind: u8, page: u16, body: &[u8]) -> Vec<u8> {
    let mut s = vec![0x0F, kind];
    s.extend_from_slice(&page.to_be_bytes());
    s.extend_from_slice(&(body.len() as u16).to_be_bytes());
    s.extend_from_slice(body);
    s
}

/// A bit writer, most significant bit first.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitWriter {
    fn put(&mut self, value: u32, n: usize) {
        for i in (0..n).rev() {
            if self.bits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if (value >> i) & 1 != 0 {
                *self.bytes.last_mut().unwrap() |= 0x80 >> (self.bits % 8);
            }
            self.bits += 1;
        }
    }
}

/// The pixel data sub-block of one line of `row` in `bpp` bits (2, 4 or 8) with run-length codes: the data
/// type, the codes and the end of the string, then the `0xF0` that ends the line.
pub fn dvb_line(row: &[u8], bpp: u8) -> Vec<u8> {
    let mut w = BitWriter::default();
    let mut out = vec![match bpp {
        2 => 0x10,
        4 => 0x11,
        _ => 0x12,
    }];
    let mut i = 0;
    while i < row.len() {
        let c = row[i];
        let mut n = row[i..].iter().take_while(|&&p| p == c).count();
        i += n;
        while n > 0 {
            match bpp {
                2 => {
                    let k = if n >= 29 {
                        n.min(284)
                    } else if n >= 12 {
                        n.min(27)
                    } else if n >= 3 {
                        n.min(10)
                    } else {
                        n
                    };
                    match (k, c) {
                        (1, 0) => w.put(0b0001, 4),
                        (1, c) => w.put(c as u32, 2),
                        (2, 0) => w.put(0b000001, 6),
                        (2, c) => w.put(((c as u32) << 2) | c as u32, 4),
                        (k, c) if k >= 29 => {
                            w.put(0b000011, 6);
                            w.put(k as u32 - 29, 8);
                            w.put(c as u32, 2);
                        }
                        (k, c) if k >= 12 => {
                            w.put(0b000010, 6);
                            w.put(k as u32 - 12, 4);
                            w.put(c as u32, 2);
                        }
                        (k, c) => {
                            w.put(0b001, 3);
                            w.put(k as u32 - 3, 3);
                            w.put(c as u32, 2);
                        }
                    }
                    n -= k;
                }
                4 => {
                    let k = if n >= 25 {
                        n.min(280)
                    } else if n >= 9 {
                        n.min(24)
                    } else if c == 0 && n >= 3 {
                        n.min(9)
                    } else if n >= 4 {
                        n.min(7)
                    } else {
                        n.min(2)
                    };
                    match (k, c) {
                        (1, 0) => w.put(0b0000_1100, 8),
                        (2, 0) => w.put(0b0000_1101, 8),
                        (1, c) => w.put(c as u32, 4),
                        (2, c) => w.put(((c as u32) << 4) | c as u32, 8),
                        (k, 0) if k <= 9 => {
                            w.put(0, 5);
                            w.put(k as u32 - 2, 3);
                        }
                        (k, c) if k >= 25 => {
                            w.put(0b0000_1111, 8);
                            w.put(k as u32 - 25, 8);
                            w.put(c as u32, 4);
                        }
                        (k, c) if k >= 9 => {
                            w.put(0b0000_1110, 8);
                            w.put(k as u32 - 9, 4);
                            w.put(c as u32, 4);
                        }
                        (k, c) => {
                            w.put(0b00_0010, 6);
                            w.put(k as u32 - 4, 2);
                            w.put(c as u32, 4);
                        }
                    }
                    n -= k;
                }
                _ => {
                    let k = n.min(127);
                    match (k, c) {
                        (1, c) if c != 0 => w.put(c as u32, 8),
                        (k, 0) => {
                            w.put(0, 8);
                            w.put(k as u32, 8);
                        }
                        (k, c) if k < 3 => (0..k).for_each(|_| w.put(c as u32, 8)),
                        (k, c) => {
                            w.put(0, 8);
                            w.put(0x80 | k as u32, 8);
                            w.put(c as u32, 8);
                        }
                    }
                    n -= k;
                }
            }
        }
    }
    // the end of the string
    match bpp {
        2 => w.put(0, 6),
        4 => w.put(0, 8),
        _ => w.put(0, 16),
    }
    out.extend_from_slice(&w.bytes);
    out.push(0xF0);
    out
}

/// A region of a DVB display set: where it goes, how big it is, its depth in bits (2, 4 or 8), its CLUT,
/// and its pixels (palette indices, `w * h`, drawn as one object at its top left corner).
#[derive(Clone)]
pub struct DvbRegion {
    pub id: u8,
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
    pub depth: u8,
    pub clut: u8,
    pub pixels: Vec<u8>,
    /// Fill the region with this index before drawing, or `None` for no fill.
    pub fill: Option<u8>,
}

/// A CLUT: entries of an index, the depths it is for (bit 0x80: 2-bit, 0x40: 4-bit, 0x20: 8-bit) and the
/// colour as Y, Cr, Cb and transparency (0 is opaque, 255 clear); written in the full range form, or packed
/// in 16 bits (with Y to 6 bits, Cr and Cb to 4, T to 2) when `full` is false.
#[derive(Clone)]
pub struct DvbClut {
    pub id: u8,
    pub version: u8,
    pub full: bool,
    pub entries: Vec<(u8, u8, [u8; 4])>,
}

/// The segments of a display set on a page: the display definition (if `display` is given as width and
/// height), the page composition (`state`: 0 normal, 1 acquisition point, 2 mode change; `timeout` in
/// seconds), the CLUTs, the regions with their objects, and the end of the display set (left out if
/// `end` is false).
#[allow(clippy::too_many_arguments)]
pub fn dvb_display_set(page: u16, version: u8, state: u8, timeout: u8, display: Option<(u16, u16)>, cluts: &[DvbClut], regions: &[DvbRegion], end: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some((w, h)) = display {
        let mut d = vec![0u8];
        d.extend_from_slice(&(w - 1).to_be_bytes());
        d.extend_from_slice(&(h - 1).to_be_bytes());
        out.extend(dvb_segment(0x14, page, &d));
    }
    let mut p = vec![timeout, (version << 4) | (state << 2) | 3];
    for r in regions {
        p.push(r.id);
        p.push(0xFF);
        p.extend_from_slice(&r.x.to_be_bytes());
        p.extend_from_slice(&r.y.to_be_bytes());
    }
    out.extend(dvb_segment(0x10, page, &p));
    for c in cluts {
        let mut b = vec![c.id, (c.version << 4) | 0x0F];
        for &(index, depths, [y, cr, cb, t]) in &c.entries {
            b.push(index);
            b.push(depths | 0x1E | c.full as u8);
            if c.full {
                b.extend_from_slice(&[y, cr, cb, t]);
            } else {
                b.push((y & 0xFC) | (cr >> 6));
                b.push((((cr >> 4) & 3) << 6) | ((cb >> 4) << 2) | (t >> 6));
            }
        }
        out.extend(dvb_segment(0x12, page, &b));
    }
    for r in regions {
        let mut b = vec![r.id, (version << 4) | if r.fill.is_some() { 8 } else { 0 } | 7];
        b.extend_from_slice(&r.w.to_be_bytes());
        b.extend_from_slice(&r.h.to_be_bytes());
        let code = match r.depth {
            2 => 1,
            4 => 2,
            _ => 3,
        };
        b.push((code << 5) | (code << 2) | 3);
        b.push(r.clut);
        let fill = r.fill.unwrap_or(0);
        b.push(if r.depth == 8 { fill } else { 0 });
        b.push(match r.depth {
            4 => (fill << 4) | 3,
            2 => (fill << 2) | 3,
            _ => 3,
        });
        b.extend_from_slice(&(r.id as u16).to_be_bytes()); // the object's id is the region's
        b.extend_from_slice(&[0, 0, 0, 0]); // at (0, 0)
        out.extend(dvb_segment(0x11, page, &b));
    }
    for r in regions {
        let rows: Vec<&[u8]> = r.pixels.chunks(r.w as usize).collect();
        let field = |first: usize| -> Vec<u8> { rows.iter().skip(first).step_by(2).flat_map(|row| dvb_line(row, r.depth)).collect() };
        let (top, bottom) = (field(0), field(1));
        let mut b = (r.id as u16).to_be_bytes().to_vec();
        b.push(1); // coding by pixels
        b.extend_from_slice(&(top.len() as u16).to_be_bytes());
        b.extend_from_slice(&(bottom.len() as u16).to_be_bytes());
        b.extend_from_slice(&top);
        b.extend_from_slice(&bottom);
        out.extend(dvb_segment(0x13, page, &b));
    }
    if end {
        out.extend(dvb_segment(0x80, page, &[]));
    }
    out
}

/// A PES data field of a transport stream: the data identifier and stream id, the segments, and the end marker.
pub fn dvb_pes_data(segments: &[u8]) -> Vec<u8> {
    let mut d = vec![0x20, 0x00];
    d.extend_from_slice(segments);
    d.push(0xFF);
    d
}
