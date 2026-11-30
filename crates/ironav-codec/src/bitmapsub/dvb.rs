//! DVB subtitles (ETSI EN 300 743; `dvb_subtitle`), as `dvbsubdec.c` of FFmpeg reads them.
//!
//! A packet is the data field of one PES packet (MPEG-TS stream type 0x06 with the subtitling descriptor)
//! or of one Matroska block (`S_DVBSUB`): segments, each `0x0F`, a type, a 16-bit page id and a length. A
//! packet that still has the `0x20 0x00` header of the PES data field is accepted, and so is the `0xFF`
//! that ends it. The segments of a display set: page composition (0x10: which regions go where, a time-out,
//! and a state that may reset everything the decoder holds), region composition (0x11: a region's size, depth,
//! CLUT, and the objects in it), CLUT definition (0x12), object data (0x13: pixels in 2, 4 or 8-bit
//! run-length codes, the top field and the bottom field of the lines), display definition (0x14: the size of
//! the display, and the window the regions are placed in) and end of display set (0x80). Segments of every
//! page id are used.
//!
//! The pictures are the regions as they are when the display set ends, each a bitmap of the region's size
//! at its place on the display, with the palette of its CLUT (the default CLUT of the standard if the stream
//! has none). Pixels are drawn into the region the way the standard says: a region is filled when it is new or
//! says so, and objects are drawn over what is there. The `non-modifying colour` flag is read as the standard
//! reads it (a pixel of index 1 leaves the region's pixel as it is), and a CLUT entry flagged for several
//! depths is set in each, where FFmpeg sets the lowest only. An event shows from the packet's time for the page
//! time-out, or until the next display set. Display sets with no region to draw end the event before them.

use super::{yuv_to_rgb, SubRect, SubtitleBitmap, MAX_DIM};
use std::sync::Arc;

const PAGE: u8 = 0x10;
const REGION: u8 = 0x11;
const CLUT: u8 = 0x12;
const OBJECT: u8 = 0x13;
const DISPLAY: u8 = 0x14;
const END: u8 = 0x80;

/// The most pixels one region holds (the limit FFmpeg sets), and all the regions together.
const MAX_REGION_PIXELS: usize = 320 * 1024 * 8 / 2;
const MAX_TOTAL_PIXELS: usize = 16 << 20;
/// How long an event stays when nothing ends it and the page has no time-out, in seconds.
const HOLD: f64 = 10.0;

type Palette<const N: usize> = [[u8; 4]; N];

struct Clut {
    id: u8,
    version: i16,
    c4: Palette<4>,
    c16: Palette<16>,
    c256: Palette<256>,
}

/// The default CLUT of the standard (and of FFmpeg's decoder) for each depth.
fn default_clut(id: u8) -> Clut {
    let c4 = [[0, 0, 0, 0], [255, 255, 255, 255], [0, 0, 0, 255], [127, 127, 127, 255]];
    let mut c16 = [[0u8; 4]; 16];
    for (i, e) in c16.iter_mut().enumerate().skip(1) {
        let hi = if i < 8 { 255 } else { 127 };
        *e = [if i & 1 != 0 { hi } else { 0 }, if i & 2 != 0 { hi } else { 0 }, if i & 4 != 0 { hi } else { 0 }, 255];
    }
    let mut c256 = [[0u8; 4]; 256];
    for (i, e) in c256.iter_mut().enumerate().skip(1) {
        let bit = |m: usize, v: u8| if i & m != 0 { v } else { 0 };
        *e = if i < 8 {
            [bit(1, 255), bit(2, 255), bit(4, 255), 63]
        } else {
            match i & 0x88 {
                0x00 => [bit(1, 85) + bit(0x10, 170), bit(2, 85) + bit(0x20, 170), bit(4, 85) + bit(0x40, 170), 255],
                0x08 => [bit(1, 85) + bit(0x10, 170), bit(2, 85) + bit(0x20, 170), bit(4, 85) + bit(0x40, 170), 127],
                0x80 => [127 + bit(1, 43) + bit(0x10, 85), 127 + bit(2, 43) + bit(0x20, 85), 127 + bit(4, 43) + bit(0x40, 85), 255],
                _ => [bit(1, 43) + bit(0x10, 85), bit(2, 43) + bit(0x20, 85), bit(4, 43) + bit(0x40, 85), 255],
            }
        };
    }
    Clut { id, version: -1, c4, c16, c256 }
}

/// An object placed in a region.
struct Placed {
    object: u16,
    x: usize,
    y: usize,
}

struct Region {
    id: u8,
    w: usize,
    h: usize,
    depth: u8,
    clut: u8,
    bg: u8,
    pixels: Vec<u8>,
    /// Something was drawn in it (only a region with a picture is shown).
    dirty: bool,
    objects: Vec<Placed>,
}

struct Shown {
    id: u8,
    x: i32,
    y: i32,
}

struct Display {
    w: u32,
    h: u32,
    x: i32,
    y: i32,
    version: u8,
}

/// A bit reader that reads zeros past its end, and counts the bits it was asked for.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn get(&mut self, n: usize) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            let byte = self.data.get(self.pos >> 3).copied().unwrap_or(0);
            v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1) as u32;
            self.pos += 1;
        }
        v
    }
    fn done(&self) -> bool {
        self.pos >= self.data.len() * 8
    }
    fn bytes(&self) -> usize {
        (self.pos + 7) >> 3
    }
}

/// Where the pixels of a string go: into `row` from `x`, with the colour mapped, and a run that stays out
/// of the row's end. A pixel of index 1 in a non-modifying object leaves the pixel alone.
struct Pen<'a> {
    row: &'a mut [u8],
    x: usize,
    non_mod: bool,
    map: Option<&'a [u8]>,
}

impl Pen<'_> {
    fn full(&self) -> bool {
        self.x >= self.row.len()
    }
    fn mapped(&self, c: u8) -> u8 {
        self.map.map_or(c, |m| m[c as usize])
    }
    /// `n` pixels of colour `c`.
    fn run(&mut self, n: usize, c: u8) {
        if self.non_mod && c == 1 {
            self.x += n;
            return;
        }
        let v = self.mapped(c);
        for _ in 0..n {
            if self.x >= self.row.len() {
                break;
            }
            self.row[self.x] = v;
            self.x += 1;
        }
    }
    /// `n` pixels of colour 0, which a non-modifying object does draw.
    fn zeros(&mut self, n: usize) {
        let v = self.mapped(0);
        for _ in 0..n {
            if self.x >= self.row.len() {
                break;
            }
            self.row[self.x] = v;
            self.x += 1;
        }
    }
}

/// A string of 2-bit pixel codes; returns the position after it and the bytes it used.
fn string2(pen: &mut Pen, src: &[u8]) -> usize {
    let mut b = Bits { data: src, pos: 0 };
    while !b.done() && !pen.full() {
        let c = b.get(2) as u8;
        if c != 0 {
            pen.run(1, c);
        } else if b.get(1) == 1 {
            let n = b.get(3) as usize + 3;
            let c = b.get(2) as u8;
            pen.run(n, c);
        } else if b.get(1) == 0 {
            match b.get(2) {
                2 => {
                    let n = b.get(4) as usize + 12;
                    let c = b.get(2) as u8;
                    pen.run(n, c);
                }
                3 => {
                    let n = b.get(8) as usize + 29;
                    let c = b.get(2) as u8;
                    pen.run(n, c);
                }
                1 => pen.zeros(2),
                _ => return b.bytes().min(src.len()),
            }
        } else {
            pen.zeros(1);
        }
    }
    b.get(6);
    b.bytes().min(src.len())
}

/// A string of 4-bit pixel codes.
fn string4(pen: &mut Pen, src: &[u8]) -> usize {
    let mut b = Bits { data: src, pos: 0 };
    while !b.done() && !pen.full() {
        let c = b.get(4) as u8;
        if c != 0 {
            pen.run(1, c);
        } else if b.get(1) == 0 {
            let n = b.get(3) as usize;
            if n == 0 {
                return b.bytes().min(src.len());
            }
            pen.zeros(n + 2);
        } else if b.get(1) == 0 {
            let n = b.get(2) as usize + 4;
            let c = b.get(4) as u8;
            pen.run(n, c);
        } else {
            match b.get(2) {
                2 => {
                    let n = b.get(4) as usize + 9;
                    let c = b.get(4) as u8;
                    pen.run(n, c);
                }
                3 => {
                    let n = b.get(8) as usize + 25;
                    let c = b.get(4) as u8;
                    pen.run(n, c);
                }
                1 => pen.zeros(2),
                _ => pen.zeros(1),
            }
        }
    }
    b.get(8);
    b.bytes().min(src.len())
}

/// A string of 8-bit pixel codes.
fn string8(pen: &mut Pen, src: &[u8]) -> usize {
    let mut at = 0;
    let next = |at: &mut usize| {
        let v = src.get(*at).copied();
        *at += 1;
        v.unwrap_or(0)
    };
    while at < src.len() && !pen.full() {
        let c = next(&mut at);
        if c != 0 {
            pen.run(1, c);
        } else {
            let b = next(&mut at);
            let n = (b & 0x7F) as usize;
            if b & 0x80 == 0 {
                if n == 0 {
                    return at.min(src.len());
                }
                pen.zeros(n);
            } else {
                let c = next(&mut at);
                pen.run(n, c);
            }
        }
    }
    // the end of the line: a zero, and a second one some encoders add
    next(&mut at);
    if src.get(at).is_some_and(|&b| b == 0) {
        at += 1;
    }
    at.min(src.len())
}

/// Decodes a DVB subtitle stream: feed it packets in order.
pub struct DvbSubDecoder {
    tick: f64,
    /// The version of the page composition last taken, and its time-out in seconds.
    version: Option<u8>,
    time_out: u8,
    page: Vec<Shown>,
    regions: Vec<Region>,
    cluts: Vec<Clut>,
    display: Option<Display>,
    /// The event on screen: its end is the time-out, or the next display set if that comes first.
    open: Option<SubtitleBitmap>,
}

impl DvbSubDecoder {
    /// A decoder for a stream whose ticks are `tick` seconds long. The track's private data (the page ids of
    /// its descriptor) is not needed: every page is decoded.
    pub fn new(_extradata: &[u8], tick: f64) -> Self {
        DvbSubDecoder { tick, version: None, time_out: 0, page: Vec::new(), regions: Vec::new(), cluts: Vec::new(), display: None, open: None }
    }

    /// One packet at `pts` ticks. Returns the events that ended with it.
    pub fn push(&mut self, pts: i64, data: &[u8]) -> Vec<SubtitleBitmap> {
        let mut done = Vec::new();
        let mut data = data;
        if data.len() > 2 && data[0] == 0x20 && data[1] == 0x00 {
            data = &data[2..];
        }
        let start = pts as f64 * self.tick;
        let (mut got_page, mut got_region, mut got_object, mut got_end) = (false, false, false, false);
        let mut at = 0;
        while data.len() - at >= 6 && data[at] == 0x0F {
            let kind = data[at + 1];
            let len = u16::from_be_bytes([data[at + 4], data[at + 5]]) as usize;
            let Some(body) = data.get(at + 6..at + 6 + len) else { return done };
            let ok = match kind {
                PAGE => {
                    got_page = true;
                    self.page_segment(body)
                }
                REGION => {
                    got_region = true;
                    self.region_segment(body)
                }
                CLUT => {
                    self.clut_segment(body);
                    true
                }
                OBJECT => {
                    got_object = true;
                    self.object_segment(body)
                }
                DISPLAY => self.display_segment(body),
                END => {
                    got_end = true;
                    self.show(start, &mut done);
                    true
                }
                _ => true,
            };
            if !ok {
                return done;
            }
            at += 6 + len;
        }
        // some streams send no end-of-display segment; with a page, a region and an object there is a display set
        if got_page && got_region && got_object && !got_end {
            self.show(start, &mut done);
        }
        done
    }

    /// The end of the stream: the event still on screen, for its time-out.
    pub fn finish(&mut self) -> Vec<SubtitleBitmap> {
        self.open.take().into_iter().collect()
    }

    fn page_segment(&mut self, b: &[u8]) -> bool {
        let (Some(&timeout), Some(&flags)) = (b.first(), b.get(1)) else { return false };
        let (version, state) = (flags >> 4, (flags >> 2) & 3);
        if self.version == Some(version) {
            return true;
        }
        self.time_out = timeout;
        self.version = Some(version);
        if state == 1 || state == 2 {
            self.regions.clear();
            self.cluts.clear();
        }
        self.page.clear();
        let mut i = 2;
        while i + 6 <= b.len() {
            let id = b[i];
            if self.page.iter().any(|s| s.id == id) {
                break; // a region listed twice: the rest is dropped
            }
            let x = u16::from_be_bytes([b[i + 2], b[i + 3]]) as i32;
            let y = u16::from_be_bytes([b[i + 4], b[i + 5]]) as i32;
            self.page.push(Shown { id, x, y });
            i += 6;
        }
        true
    }

    fn region_segment(&mut self, b: &[u8]) -> bool {
        if b.len() < 10 {
            return false;
        }
        let id = b[0];
        let fill = (b[1] >> 3) & 1 != 0;
        let (w, h) = (u16::from_be_bytes([b[2], b[3]]) as usize, u16::from_be_bytes([b[4], b[5]]) as usize);
        if w == 0 || h == 0 || w > MAX_DIM as usize || h > MAX_DIM as usize || w * h > MAX_REGION_PIXELS {
            self.regions.retain(|r| r.id != id);
            return false;
        }
        let held: usize = self.regions.iter().filter(|r| r.id != id).map(|r| r.pixels.len()).sum();
        if held + w * h > MAX_TOTAL_PIXELS {
            return false;
        }
        let depth = match (b[6] >> 2) & 7 {
            1 => 2,
            2 => 4,
            3 => 8,
            _ => 4,
        };
        let clut = b[7];
        let bg = match depth {
            8 => b[8],
            4 => (b[9] >> 4) & 15,
            _ => (b[9] >> 2) & 3,
        };
        let slot = match self.regions.iter().position(|r| r.id == id) {
            Some(i) => i,
            None => {
                self.regions.push(Region { id, w: 0, h: 0, depth, clut, bg, pixels: Vec::new(), dirty: false, objects: Vec::new() });
                self.regions.len() - 1
            }
        };
        let r = &mut self.regions[slot];
        let mut fill = fill;
        if r.w * r.h != w * h || r.pixels.len() != w * h {
            r.pixels = vec![0; w * h];
            fill = true;
            r.dirty = false;
        }
        (r.w, r.h, r.depth, r.clut, r.bg) = (w, h, depth, clut, bg);
        if fill {
            r.pixels.fill(bg);
        }
        r.objects.clear();
        let mut i = 10;
        while i + 6 <= b.len() {
            let object = u16::from_be_bytes([b[i], b[i + 1]]);
            let kind = b[i + 2] >> 6;
            let x = (u16::from_be_bytes([b[i + 2], b[i + 3]]) & 0xFFF) as usize;
            let y = (u16::from_be_bytes([b[i + 4], b[i + 5]]) & 0xFFF) as usize;
            i += 6;
            if kind == 1 || kind == 2 {
                i += 2; // the foreground and background codes of a character object
            }
            if x >= w || y >= h {
                continue;
            }
            r.objects.push(Placed { object, x, y });
        }
        true
    }

    fn clut_segment(&mut self, b: &[u8]) {
        let (Some(&id), Some(&flags)) = (b.first(), b.get(1)) else { return };
        let version = (flags >> 4) as i16;
        let slot = match self.cluts.iter().position(|c| c.id == id) {
            Some(i) => i,
            None => {
                self.cluts.push(default_clut(id));
                self.cluts.len() - 1
            }
        };
        let clut = &mut self.cluts[slot];
        if clut.version == version {
            return;
        }
        clut.version = version;
        let mut i = 2;
        while i + 2 <= b.len() {
            let (entry, flags) = (b[i] as usize, b[i + 1]);
            let (y, cr, cb, t, used) = if flags & 1 != 0 {
                let Some(e) = b.get(i + 2..i + 6) else { break };
                (e[0], e[1], e[2], e[3], 6)
            } else {
                let Some(e) = b.get(i + 2..i + 4) else { break };
                (e[0] & 0xFC, (((e[0] & 3) << 2) | ((e[1] >> 6) & 3)) << 4, (e[1] << 2) & 0xF0, (e[1] << 6) & 0xC0, 4)
            };
            i += used;
            let t = if y == 0 { 255 } else { t };
            let [r, g, bl] = yuv_to_rgb(y, cb, cr, false);
            let rgba = [r, g, bl, 255 - t];
            if flags & 0x80 != 0 && entry < 4 {
                clut.c4[entry] = rgba;
            }
            if flags & 0x40 != 0 && entry < 16 {
                clut.c16[entry] = rgba;
            }
            if flags & 0x20 != 0 {
                clut.c256[entry] = rgba;
            }
        }
    }

    fn object_segment(&mut self, b: &[u8]) -> bool {
        if b.len() < 3 {
            return false;
        }
        let id = u16::from_be_bytes([b[0], b[1]]);
        let method = (b[2] >> 2) & 3;
        let non_mod = (b[2] >> 1) & 1 != 0;
        if method != 0 {
            return false; // text objects and progressive coding are not decoded
        }
        if b.len() < 7 {
            return false;
        }
        let (top, bottom) = (u16::from_be_bytes([b[3], b[4]]) as usize, u16::from_be_bytes([b[5], b[6]]) as usize);
        let fields = &b[7..];
        if top + bottom > fields.len() {
            return false;
        }
        let top_data = &fields[..top];
        let bottom_data = if bottom > 0 { &fields[top..top + bottom] } else { top_data };
        for r in &mut self.regions {
            for k in 0..r.objects.len() {
                if r.objects[k].object != id {
                    continue;
                }
                let (x, y) = (r.objects[k].x, r.objects[k].y);
                block(r, x, y, top_data, 0, non_mod);
                block(r, x, y, bottom_data, 1, non_mod);
            }
        }
        true
    }

    fn display_segment(&mut self, b: &[u8]) -> bool {
        if b.len() < 5 {
            return false;
        }
        let version = b[0] >> 4;
        if self.display.as_ref().is_some_and(|d| d.version == version) {
            return true;
        }
        let (w, h) = (u16::from_be_bytes([b[1], b[2]]) as u32 + 1, u16::from_be_bytes([b[3], b[4]]) as u32 + 1);
        let mut d = Display { w, h, x: 0, y: 0, version };
        if b[0] & 8 != 0 {
            if b.len() < 13 {
                return false;
            }
            let v = |i: usize| u16::from_be_bytes([b[i], b[i + 1]]) as i32;
            (d.x, d.y) = (v(5), v(9));
        }
        self.display = Some(d);
        true
    }

    /// The end of a display set: the regions as they stand are the picture, from `start` for the time-out.
    fn show(&mut self, start: f64, done: &mut Vec<SubtitleBitmap>) {
        let (cw, ch, ox, oy) = self.display.as_ref().map_or((720, 576, 0, 0), |d| (d.w.min(MAX_DIM), d.h.min(MAX_DIM), d.x, d.y));
        let mut rects = Vec::new();
        let fallback = default_clut(0);
        for s in &self.page {
            let Some(r) = self.regions.iter().find(|r| r.id == s.id).filter(|r| r.dirty) else { continue };
            let clut = self.cluts.iter().find(|c| c.id == r.clut).unwrap_or(&fallback);
            let palette: Arc<[[u8; 4]]> = match r.depth {
                2 => clut.c4.to_vec().into(),
                8 => clut.c256.to_vec().into(),
                _ => clut.c16.to_vec().into(),
            };
            rects.push(SubRect { x: s.x.saturating_add(ox), y: s.y.saturating_add(oy), w: r.w as u32, h: r.h as u32, forced: false, pixels: r.pixels.clone(), palette });
        }
        if let Some(mut previous) = self.open.take() {
            previous.end = previous.end.min(start).max(previous.start);
            done.push(previous);
        }
        if !rects.is_empty() {
            let end = start + if self.time_out > 0 { self.time_out as f64 } else { HOLD };
            self.open = Some(SubtitleBitmap { start, end, canvas_w: cw, canvas_h: ch, rects });
        }
    }
}

/// The pixel data sub-blocks of one field of an object, drawn into `region` at (`x0`, `y0`) from line
/// `field` on, every other line.
fn block(region: &mut Region, x0: usize, y0: usize, data: &[u8], field: usize, non_mod: bool) {
    let mut map2to4 = [0x0u8, 0x7, 0x8, 0xF];
    let mut map2to8 = [0x00u8, 0x77, 0x88, 0xFF];
    let mut map4to8: [u8; 16] = std::array::from_fn(|i| (i * 17) as u8);
    let (w, h) = (region.w, region.h);
    region.dirty = true;
    let (mut x, mut y) = (x0, y0 + field);
    let mut at = 0;
    while at < data.len() {
        let t = data[at];
        if (t != 0xF0 && x >= w) || y >= h {
            return;
        }
        at += 1;
        let rest = &data[at..];
        let row = &mut region.pixels[y * w..(y + 1) * w];
        match t {
            0x10 => {
                let map: Option<&[u8]> = match region.depth {
                    8 => Some(&map2to8),
                    4 => Some(&map2to4),
                    _ => None,
                };
                let mut pen = Pen { row, x, non_mod, map };
                at += string2(&mut pen, rest);
                x = pen.x;
            }
            0x11 => {
                if region.depth < 4 {
                    return;
                }
                let map: Option<&[u8]> = if region.depth == 8 { Some(&map4to8) } else { None };
                let mut pen = Pen { row, x, non_mod, map };
                at += string4(&mut pen, rest);
                x = pen.x;
            }
            0x12 => {
                if region.depth < 8 {
                    return;
                }
                let mut pen = Pen { row, x, non_mod, map: None };
                at += string8(&mut pen, rest);
                x = pen.x;
            }
            0x20 => {
                let Some(m) = rest.get(..2) else { return };
                map2to4 = [m[0] >> 4, m[0] & 15, m[1] >> 4, m[1] & 15];
                at += 2;
            }
            0x21 => {
                let Some(m) = rest.get(..4) else { return };
                map2to8.copy_from_slice(m);
                at += 4;
            }
            0x22 => {
                let Some(m) = rest.get(..16) else { return };
                map4to8.copy_from_slice(m);
                at += 16;
            }
            0xF0 => {
                x = x0;
                y += 2;
            }
            _ => {}
        }
    }
}
