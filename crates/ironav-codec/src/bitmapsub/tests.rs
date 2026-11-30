use super::testing::*;
use super::*;

const TICK: f64 = 1.0 / 90_000.0;
// index, Y, Cr, Cb, alpha
const PALETTE: [[u8; 5]; 3] = [[0, 16, 128, 128, 0], [1, 235, 128, 128, 255], [2, 81, 240, 90, 128]];

fn bitmap(w: usize, h: usize) -> Vec<u8> {
    (0..w * h).map(|i| if (i / w + i % w) % 7 < 3 { 0 } else { 1 + ((i % w) / 5 % 2) as u8 }).collect()
}

fn object(id: u16, x: u16, y: u16, w: u16, h: u16) -> PgsObject {
    PgsObject { id, x, y, w, h, pixels: bitmap(w as usize, h as usize), crop: None, forced: false }
}

fn decode(sets: &[(i64, Vec<Vec<u8>>)]) -> Vec<SubtitleBitmap> {
    let mut d = PgsDecoder::new(TICK);
    let mut out = Vec::new();
    for (pts, segments) in sets {
        out.extend(d.push(*pts, &segments.concat()));
    }
    out.extend(d.finish());
    out
}

#[test]
fn pgs_pixels_and_timing_round_trip() {
    let o = object(1, 100, 900, 40, 6);
    let expect = o.pixels.clone();
    let set = pgs_display_set((1920, 1080), 2, &PALETTE, &[o], 0);
    let events = decode(&[(90_000, set), (270_000, pgs_clear_set((1920, 1080)))]);
    assert_eq!(events.len(), 1);
    let e = &events[0];
    assert_eq!((e.start, e.end, e.canvas_w, e.canvas_h), (1.0, 3.0, 1920, 1080));
    let r = &e.rects[0];
    assert_eq!((r.x, r.y, r.w, r.h), (100, 900, 40, 6));
    assert_eq!(r.pixels, expect);
    // HD sizes use BT.709: white stays white, and the transparent entry keeps its alpha
    let rgba = r.rgba();
    let at = |i: usize| &rgba[i * 4..i * 4 + 4];
    for (i, &p) in expect.iter().enumerate() {
        match p {
            0 => assert_eq!(at(i)[3], 0),
            1 => assert_eq!(at(i), [255, 255, 255, 255]),
            _ => assert_eq!(at(i)[3], 128),
        }
    }
    // Y 81, Cr 240, Cb 90 is a saturated red in either matrix
    assert!(r.palette[2][0] > 200 && r.palette[2][1] < 60 && r.palette[2][2] < 60, "{:?}", r.palette[2]);
}

#[test]
fn pgs_colours_follow_the_picture_height() {
    let pal = [[1u8, 100, 160, 100, 255]];
    let color = |h: u16| {
        let set = pgs_display_set((1280, h), 2, &pal, &[object(1, 0, 0, 4, 2)], 0);
        decode(&[(0, set)])[0].rects[0].palette[1]
    };
    assert_eq!(color(576), [super::yuv_to_rgb(100, 100, 160, false)[0], super::yuv_to_rgb(100, 100, 160, false)[1], super::yuv_to_rgb(100, 100, 160, false)[2], 255]);
    assert_ne!(color(576), color(1080));
    let [r, g, b] = super::yuv_to_rgb(100, 100, 160, true);
    assert_eq!(color(1080), [r, g, b, 255]);
}

#[test]
fn pgs_objects_split_over_segments_and_back_to_back_sets() {
    let a = object(1, 10, 20, 30, 12);
    let b = object(2, 50, 60, 20, 8);
    let (pa, pb) = (a.pixels.clone(), b.pixels.clone());
    let set1 = pgs_display_set((1920, 1080), 2, &PALETTE, &[a], 5);
    let set2 = pgs_display_set((1920, 1080), 0, &PALETTE, &[b], 3);
    let events = decode(&[(0, set1), (90_000, set2)]);
    assert_eq!(events.len(), 2);
    assert_eq!((events[0].start, events[0].end), (0.0, 1.0));
    assert_eq!(events[0].rects[0].pixels, pa);
    assert_eq!(events[1].rects[0].pixels, pb);
    assert_eq!(events[1].end, 1.0 + 10.0, "the last event is held for a while when nothing clears it");
}

#[test]
fn pgs_two_objects_in_one_composition_and_forced_flags() {
    let mut a = object(1, 10, 20, 8, 4);
    a.forced = true;
    let b = object(2, 100, 200, 6, 6);
    let set = pgs_display_set((720, 480), 2, &PALETTE, &[a, b], 0);
    let events = decode(&[(0, set), (45_000, pgs_clear_set((720, 480)))]);
    assert_eq!(events[0].rects.len(), 2);
    assert_eq!(events[0].rects.iter().map(|r| r.forced).collect::<Vec<_>>(), vec![true, false]);
    assert_eq!(events[0].end, 0.5);
}

#[test]
fn pgs_cropping_cuts_the_object() {
    let mut o = object(1, 100, 100, 20, 10);
    let full = o.pixels.clone();
    o.crop = Some([4, 2, 8, 5]);
    let set = pgs_display_set((1920, 1080), 2, &PALETTE, &[o], 0);
    let r = decode(&[(0, set)]).remove(0).rects.remove(0);
    assert_eq!((r.x, r.y, r.w, r.h), (104, 102, 8, 5));
    for y in 0..5 {
        assert_eq!(&r.pixels[y * 8..y * 8 + 8], &full[(y + 2) * 20 + 4..(y + 2) * 20 + 12]);
    }
}

#[test]
fn pgs_a_missing_palette_or_object_shows_nothing() {
    // objects with no palette segment: the composition is dropped
    let mut set = pgs_display_set((720, 480), 2, &PALETTE, &[object(1, 0, 0, 4, 4)], 0);
    set.remove(2); // PDS
    assert!(decode(&[(0, set)]).is_empty());
    // a composition naming an object that was never sent
    let mut set = pgs_display_set((720, 480), 2, &PALETTE, &[object(1, 0, 0, 4, 4)], 0);
    set.remove(3); // ODS
    assert!(decode(&[(0, set)]).is_empty());
}

#[test]
fn pgs_rle_cannot_write_past_the_bitmap() {
    // a run longer than the bitmap is ignored and the missing pixels make the object unusable
    let mut set = pgs_display_set((720, 480), 2, &PALETTE, &[object(1, 0, 0, 4, 2)], 0);
    let ods = set.iter().position(|s| s[0] == 0x15).unwrap();
    let rle = [0u8, 0x7F, 1, 0, 0];
    let mut body = vec![0, 1, 0, 0xC0, 0, 0, (rle.len() + 4) as u8, 0, 4, 0, 2];
    body.extend_from_slice(&rle);
    set[ods] = pgs_segment(0x15, &body);
    assert!(decode(&[(0, set)]).is_empty());
}

#[test]
fn pgs_garbage_and_truncation_never_panic() {
    let a = object(1, 10, 20, 30, 12);
    let good: Vec<u8> = pgs_display_set((1920, 1080), 2, &PALETTE, &[a], 11).concat();
    let mut seed = 0x1234_5678u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    for cut in 0..good.len() {
        let mut d = PgsDecoder::new(TICK);
        d.push(0, &good[..cut]);
        d.push(1, &good);
        d.finish();
    }
    for _ in 0..2000 {
        let mut bad = good.clone();
        for _ in 0..1 + next() % 6 {
            let i = next() as usize % bad.len();
            bad[i] = next() as u8;
        }
        let mut d = PgsDecoder::new(TICK);
        d.push(0, &bad);
        d.push(1, &good);
        d.push(2, &pgs_clear_set((1920, 1080)).concat());
        d.finish();
    }
    // huge declared sizes
    let mut d = PgsDecoder::new(TICK);
    let mut set = pgs_display_set((65535, 65535), 2, &PALETTE, &[], 0).concat();
    set.extend_from_slice(&[0x15, 0, 11, 0, 1, 0, 0x80, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 1]);
    assert!(d.push(0, &set).is_empty());
}

fn spu_pixels(w: usize, h: usize) -> Vec<u8> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if (4..w - 4).contains(&x) && (3..h - 3).contains(&y) {
                1 + ((x / 3 + y) % 3) as u8
            } else {
                0
            }
        })
        .collect()
}

#[test]
fn dvd_pixels_colours_and_timing_round_trip() {
    let (w, h) = (40usize, 14usize);
    let pixels = spu_pixels(w, h);
    let spu = dvd_spu(100, 380, w as u16, h as u16, &pixels, [0, 1, 2, 3], [0, 15, 15, 8], 0, Some(88));
    let idx = b"size: 720x576\npalette: 000000, ff0000, 00ff00, 0000ff, 111111, 222222, 333333, 444444, 555555, 666666, 777777, 888888, 999999, aaaaaa, bbbbbb, cccccc\n";
    let mut d = DvdSubDecoder::new(idx, 1.0 / 1000.0);
    let events = d.push(2000, 0, &spu);
    assert_eq!(events.len(), 1);
    let e = &events[0];
    assert_eq!((e.canvas_w, e.canvas_h), (720, 576));
    assert!((e.start - 2.0).abs() < 1e-9 && (e.end - 3.001).abs() < 1e-9, "{} {}", e.start, e.end);
    let r = &e.rects[0];
    // the outer transparent border is cropped away
    assert_eq!((r.x, r.y, r.w, r.h), (104, 383, 32, 8));
    assert_eq!(r.palette.as_ref(), &[[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 136]]);
    for y in 0..8 {
        for x in 0..32 {
            assert_eq!(r.pixels[y * 32 + x], pixels[(y + 3) * w + x + 4], "({x}, {y})");
        }
    }
}

#[test]
fn dvd_without_a_palette_guesses_white_levels_and_without_a_stop_uses_the_duration() {
    let (w, h) = (16usize, 6usize);
    let pixels = spu_pixels(w, h + 2);
    let spu = dvd_spu(0, 0, w as u16, (h + 2) as u16, &pixels, [0, 1, 2, 3], [0, 15, 15, 15], 0, None);
    let mut d = DvdSubDecoder::new(b"", 1.0 / 1000.0);
    let e = d.push(1000, 1500, &spu).remove(0);
    assert_eq!((e.canvas_w, e.canvas_h), (720, 480));
    assert_eq!((e.start, e.end), (1.0, 2.5));
    // three opaque colours: 0x00, 0x80, 0xff in turn
    assert_eq!(e.rects[0].palette.as_ref(), &[[0, 0, 0, 0], [0, 0, 0, 255], [128, 128, 128, 255], [255, 255, 255, 255]]);
}

#[test]
fn dvd_an_all_transparent_picture_shows_nothing() {
    let pixels = vec![0u8; 16 * 4];
    let spu = dvd_spu(0, 0, 16, 4, &pixels, [0, 1, 2, 3], [0, 15, 15, 15], 0, None);
    assert!(DvdSubDecoder::new(b"", 0.001).push(0, 0, &spu).is_empty());
}

#[test]
fn dvd_garbage_and_truncation_never_panic() {
    let pixels = spu_pixels(40, 14);
    let good = dvd_spu(100, 380, 40, 14, &pixels, [0, 1, 2, 3], [0, 15, 15, 8], 0, Some(88));
    let mut seed = 0x9E37_79B9u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    let mut d = DvdSubDecoder::new(b"palette: zz, 1", 0.001);
    for cut in 0..good.len() {
        d.push(0, 0, &good[..cut]);
    }
    for _ in 0..4000 {
        let mut bad = good.clone();
        for _ in 0..1 + next() % 6 {
            let i = next() as usize % bad.len();
            bad[i] = next() as u8;
        }
        d.push(0, 0, &bad);
    }
    // an HD packet with a huge area and no data behind it
    let mut hd = vec![0, 0, 0, 40, 0, 0, 0, 12, 0, 0];
    hd.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 20, 0x05, 0x00, 0x0F, 0xFF, 0x00, 0x0F, 0xFF, 0x86, 0, 0, 0, 30, 0, 0, 0, 31, 0xFF]);
    assert!(d.push(0, 0, &hd).is_empty());
}

#[test]
fn the_decoder_for_a_codec() {
    assert!(BitmapSubDecoder::new(CodecId::HdmvPgs, b"", TICK).is_some());
    assert!(BitmapSubDecoder::new(CodecId::DvdSub, b"", TICK).is_some());
    assert!(BitmapSubDecoder::new(CodecId::DvbSub, b"", TICK).is_some());
    assert!(BitmapSubDecoder::new(CodecId::SubRip, b"", TICK).is_none());
}

// ---- DVB subtitles ----

fn dvb_decode(sets: &[(i64, Vec<u8>)]) -> Vec<SubtitleBitmap> {
    let mut d = DvbSubDecoder::new(b"", TICK);
    let mut out = Vec::new();
    for (pts, data) in sets {
        out.extend(d.push(*pts, data));
    }
    out.extend(d.finish());
    out
}

/// Y, Cr, Cb and transparency of palette entry `i` of a test CLUT.
fn dvb_color(i: u8) -> [u8; 4] {
    [16 + (i % 40) * 5, 100 + (i % 7) * 12, 90 + (i % 5) * 16, if i == 0 { 255 } else { (i % 3) * 60 }]
}

fn dvb_clut(id: u8, depths: u8, n: usize, full: bool) -> DvbClut {
    DvbClut { id, version: 0, full, entries: (0..n as u8).map(|i| (i, depths, dvb_color(i))).collect() }
}

/// A picture whose rows hold runs of many lengths (to use every run code), over `colors` indices.
fn dvb_pixels(w: usize, h: usize, colors: usize, shift: usize) -> Vec<u8> {
    const RUNS: [usize; 14] = [1, 2, 3, 5, 9, 10, 11, 12, 24, 27, 28, 29, 40, 130];
    let mut out = Vec::new();
    for y in 0..h {
        let mut row = Vec::new();
        let mut k = y + shift;
        while row.len() < w {
            let n = RUNS[k % RUNS.len()];
            let c = ((k * 7 + y) % colors) as u8;
            row.extend(std::iter::repeat_n(c, n.min(w - row.len())));
            k += 1;
        }
        out.extend(row);
    }
    out
}

fn dvb_region(id: u8, x: u16, y: u16, w: u16, h: u16, depth: u8, clut: u8) -> DvbRegion {
    let colors = (1usize << depth).min(200);
    DvbRegion { id, x, y, w, h, depth, clut, pixels: dvb_pixels(w as usize, h as usize, colors, id as usize), fill: Some(0) }
}

/// The colour a full range CLUT entry (Y, Cr, Cb, T) stands for.
fn rgba_of(c: [u8; 4]) -> [u8; 4] {
    let [y, cr, cb, t] = c;
    let [r, g, b] = yuv_to_rgb(y, cb, cr, false);
    [r, g, b, if y == 0 { 0 } else { 255 - t }]
}

#[test]
fn dvb_pixels_palettes_and_timing_round_trip_at_every_depth() {
    for depth in [2u8, 4, 8] {
        for wrapped in [false, true] {
            let r = dvb_region(1, 60, 400, 331, 13, depth, 5);
            let n = (1usize << depth).min(200);
            let flags = match depth {
                2 => 0x80,
                4 => 0x40,
                _ => 0x20,
            };
            let clut = dvb_clut(5, flags, n, true);
            let set = dvb_display_set(1, 0, 2, 4, Some((1280, 720)), &[clut], std::slice::from_ref(&r), true);
            let data = if wrapped { dvb_pes_data(&set) } else { set };
            let events = dvb_decode(&[(180_000, data)]);
            assert_eq!(events.len(), 1, "depth {depth}");
            let e = &events[0];
            assert!((e.start - 2.0).abs() < 1e-9 && (e.end - 6.0).abs() < 1e-9, "depth {depth}: {} to {}", e.start, e.end);
            assert_eq!((e.canvas_w, e.canvas_h), (1280, 720));
            let g = &e.rects[0];
            assert_eq!((g.x, g.y, g.w, g.h), (60, 400, 331, 13), "depth {depth}");
            assert_eq!(g.pixels, r.pixels, "depth {depth}: pixels");
            assert_eq!(g.palette.len(), 1 << depth);
            for i in 0..n {
                assert_eq!(g.palette[i], rgba_of(dvb_color(i as u8)), "depth {depth}: entry {i}");
            }
        }
    }
}

#[test]
fn dvb_packed_clut_entries_and_transparency() {
    let r = dvb_region(1, 0, 0, 8, 2, 4, 1);
    // packed entries keep Y to 6 bits, Cr and Cb to 4 and T to 2; Y of zero is clear whatever T says
    let mut clut = dvb_clut(1, 0x40, 16, false);
    clut.entries[3].2 = [0, 128, 128, 0];
    clut.entries[4].2 = [0x80, 0x90, 0x70, 0xC0];
    let events = dvb_decode(&[(0, dvb_display_set(1, 0, 2, 3, None, &[clut], &[r], true))]);
    let p = &events[0].rects[0].palette;
    assert_eq!(p[3][3], 0);
    assert_eq!(p[4], {
        let [r, g, b] = yuv_to_rgb(0x80, 0x70, 0x90, false);
        [r, g, b, 255 - 0xC0]
    });
    // the canvas is the standard's default without a display definition
    assert_eq!((events[0].canvas_w, events[0].canvas_h), (720, 576));
}

#[test]
fn dvb_without_a_clut_uses_the_default_ones() {
    for (depth, entries) in [(2u8, vec![(0usize, [0, 0, 0, 0]), (1, [255, 255, 255, 255]), (3, [127, 127, 127, 255])]), (4, vec![(1, [255, 0, 0, 255]), (7, [255, 255, 255, 255]), (9, [127, 0, 0, 255])]), (8, vec![(1, [255, 0, 0, 63]), (0x10, [170, 0, 0, 255]), (0x18, [170, 0, 0, 127]), (0x80, [127, 127, 127, 255]), (0x88, [0, 0, 0, 255])])] {
        let r = dvb_region(1, 5, 6, 20, 4, depth, 9);
        let events = dvb_decode(&[(0, dvb_display_set(1, 0, 2, 3, None, &[], &[r], true))]);
        let p = &events[0].rects[0].palette;
        for (i, want) in entries {
            assert_eq!(p[i], want, "depth {depth} entry {i}");
        }
    }
}

#[test]
fn dvb_events_end_at_the_time_out_the_next_set_or_a_clear() {
    let region = |x| dvb_region(1, x, 100, 40, 8, 4, 1);
    let clut = dvb_clut(1, 0x40, 16, true);
    let set = |version, timeout, x| dvb_display_set(1, version, 2, timeout, None, std::slice::from_ref(&clut), &[region(x)], true);
    let clear = |version| dvb_display_set(1, version, 2, 5, None, &[], &[], true);
    let events = dvb_decode(&[
        (90_000, set(0, 3, 10)),    // 1 s, would last until 4 s
        (270_000, set(1, 5, 20)),   // 3 s: replaces the first; would last until 8 s
        (360_000, clear(2)),        // 4 s: clears it
        (900_000, set(3, 2, 30)),   // 10 s, until 12 s
        (1_080_000, set(4, 0, 40)), // 12 s, no time-out: until the next set
        (1_260_000, set(5, 4, 50)), // 14 s, until 18 s; the stream ends
    ]);
    let times: Vec<(f64, f64)> = events.iter().map(|e| (e.start, e.end)).collect();
    assert_eq!(times, vec![(1.0, 3.0), (3.0, 4.0), (10.0, 12.0), (12.0, 14.0), (14.0, 18.0)]);
    assert_eq!(events.iter().map(|e| e.rects[0].x).collect::<Vec<_>>(), vec![10, 20, 30, 40, 50]);
}

#[test]
fn dvb_a_repeated_page_version_changes_nothing_and_a_mode_change_forgets_regions() {
    let clut = dvb_clut(1, 0x40, 16, true);
    let a = dvb_region(1, 10, 10, 30, 6, 4, 1);
    let first = dvb_display_set(1, 0, 2, 5, None, std::slice::from_ref(&clut), std::slice::from_ref(&a), true);
    // the same version again, naming no region: ignored, so the first page still stands
    let again = dvb_display_set(1, 0, 0, 5, None, &[], &[], true);
    let events = dvb_decode(&[(0, first.clone()), (90_000, again)]);
    assert_eq!(events.len(), 2);
    assert_eq!((events[0].start, events[0].end, events[1].start), (0.0, 1.0, 1.0));
    assert_eq!(events[1].rects[0].pixels, a.pixels);
    // a normal page keeps the region that is not redefined (here the page lists it again, in a new place)
    let mut moved = dvb_segment(0x10, 1, &[5, 0x13, 1, 0xFF, 0, 50, 0, 60]);
    moved.extend(dvb_segment(0x80, 1, &[]));
    let events = dvb_decode(&[(0, first.clone()), (90_000, moved)]);
    assert_eq!((events[1].rects[0].x, events[1].rects[0].y), (50, 60));
    assert_eq!(events[1].rects[0].pixels, a.pixels);
    // a mode change drops the regions: a page naming one that was not sent again shows nothing
    let page = dvb_segment(0x10, 1, &[5, 0x1B, 1, 0xFF, 0, 50, 0, 60]);
    let mut changed = page;
    changed.extend(dvb_segment(0x80, 1, &[]));
    let events = dvb_decode(&[(0, first), (90_000, changed)]);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].end, 1.0);
}

#[test]
fn dvb_objects_are_drawn_over_a_region_that_is_not_refilled() {
    let clut = dvb_clut(1, 0x40, 16, true);
    let base = dvb_region(1, 0, 0, 16, 4, 4, 1);
    let first = dvb_display_set(1, 0, 2, 9, None, std::slice::from_ref(&clut), std::slice::from_ref(&base), true);
    // the same region again, with no fill and other pixels: the new ones are drawn on the old ones; index 0
    // is drawn too (it is not transparent to the drawing, only to the picture)
    let mut next = base.clone();
    next.fill = None;
    next.pixels = (0..16 * 4).map(|i| if i % 16 < 8 { 15 } else { 0 }).collect();
    let second = dvb_display_set(1, 1, 0, 9, None, &[], std::slice::from_ref(&next), true);
    let events = dvb_decode(&[(0, first), (90_000, second)]);
    assert_eq!(events[1].rects[0].pixels, next.pixels);
    // a fill with no object leaves the region blank: nothing is shown for a region nothing was drawn in
    let mut blank = base.clone();
    blank.fill = Some(3);
    let mut set = dvb_display_set(1, 0, 2, 9, None, &[], std::slice::from_ref(&blank), true);
    // drop the object segment (the fourth segment type 0x13)
    let mut pos = 0;
    let mut kept = Vec::new();
    while pos < set.len() {
        let len = 6 + u16::from_be_bytes([set[pos + 4], set[pos + 5]]) as usize;
        if set[pos + 1] != 0x13 {
            kept.extend_from_slice(&set[pos..pos + len]);
        }
        pos += len;
    }
    set = kept;
    assert!(dvb_decode(&[(0, set)]).is_empty());
}

#[test]
fn dvb_the_non_modifying_colour_flag_leaves_pixels_of_index_one() {
    let clut = dvb_clut(1, 0x40, 16, true);
    let mut base = dvb_region(1, 0, 0, 12, 4, 4, 1);
    base.pixels = vec![7; 48];
    let first = dvb_display_set(1, 0, 2, 9, None, std::slice::from_ref(&clut), std::slice::from_ref(&base), true);
    let mut over = base.clone();
    over.fill = None;
    over.pixels = (0..48).map(|i| [1u8, 2, 0, 1, 9, 9][i % 6]).collect();
    let mut second = dvb_display_set(1, 1, 0, 9, None, &[], std::slice::from_ref(&over), true);
    // set the flag in the object segment
    let mut pos = 0;
    while pos < second.len() {
        let len = 6 + u16::from_be_bytes([second[pos + 4], second[pos + 5]]) as usize;
        if second[pos + 1] == 0x13 {
            second[pos + 6 + 2] |= 2;
        }
        pos += len;
    }
    let events = dvb_decode(&[(0, first), (90_000, second)]);
    let want: Vec<u8> = (0..48).map(|i| match [1u8, 2, 0, 1, 9, 9][i % 6] {
        1 => 7,
        c => c,
    }).collect();
    assert_eq!(events[1].rects[0].pixels, want);
}

#[test]
fn dvb_pixel_codes_are_mapped_to_the_depth_of_the_region() {
    // a 2-bit string in a 4-bit region (default map 0, 7, 8, 15) and in an 8-bit one (0, 0x77, 0x88, 0xFF); a
    // 4-bit string in an 8-bit region (index times 17)
    let object = |kind: u8, codes: &[u8]| {
        let mut line = vec![kind];
        line.extend_from_slice(codes);
        line.push(0xF0);
        let mut b = vec![0, 1, 1, 0, line.len() as u8, 0, 0];
        b.extend_from_slice(&line);
        b
    };
    let run = |depth: u8, kind: u8, codes: &[u8], w: u16| {
        let r = DvbRegion { id: 1, x: 0, y: 0, w, h: 1, depth, clut: 1, pixels: vec![0; w as usize], fill: Some(0) };
        let mut set = dvb_display_set(1, 0, 2, 5, None, &[], &[r], false);
        // replace the object segment with the hand-written one
        let mut pos = 0;
        let mut out = Vec::new();
        while pos < set.len() {
            let len = 6 + u16::from_be_bytes([set[pos + 4], set[pos + 5]]) as usize;
            if set[pos + 1] == 0x13 {
                out.extend(dvb_segment(0x13, 1, &object(kind, codes)));
            } else {
                out.extend_from_slice(&set[pos..pos + len]);
            }
            pos += len;
        }
        set = out;
        set.extend(dvb_segment(0x80, 1, &[]));
        dvb_decode(&[(0, set)]).remove(0).rects.remove(0).pixels
    };
    // 2-bit codes: "00 01" (one pixel of 0), "01", "10", "11", then the end of the string "00 00 00"
    let codes = [0b0001_0110, 0b1100_0000];
    assert_eq!(run(4, 0x10, &codes, 4), vec![0, 7, 8, 15]);
    assert_eq!(run(8, 0x10, &codes, 4), vec![0, 0x77, 0x88, 0xFF]);
    // 4-bit codes 1 and 2, then the end of the string "0000 0 000"
    assert_eq!(run(8, 0x11, &[0x12, 0x00], 2), vec![0x11, 0x22]);
}

#[test]
fn dvb_two_regions_a_display_window_and_a_missing_end_segment() {
    let clut = dvb_clut(1, 0x40, 16, true);
    let a = dvb_region(1, 100, 50, 24, 4, 4, 1);
    let b = dvb_region(2, 300, 400, 10, 5, 4, 1);
    // display definition with a window starting at (40, 30): the regions go inside it
    let mut set = Vec::new();
    let mut dds = vec![0x08];
    for v in [1919u16, 1079, 40, 1879, 30, 1049] {
        dds.extend_from_slice(&v.to_be_bytes());
    }
    set.extend(dvb_segment(0x14, 1, &dds));
    set.extend(dvb_display_set(1, 0, 2, 5, None, &[clut], &[a.clone(), b.clone()], false));
    let events = dvb_decode(&[(0, set)]);
    assert_eq!(events.len(), 1);
    assert_eq!((events[0].canvas_w, events[0].canvas_h), (1920, 1080));
    let r = &events[0].rects;
    assert_eq!(r.len(), 2);
    assert_eq!((r[0].x, r[0].y, r[0].pixels.clone()), (140, 80, a.pixels));
    assert_eq!((r[1].x, r[1].y, r[1].pixels.clone()), (340, 430, b.pixels));
}

#[test]
fn dvb_garbage_and_truncation_never_panic() {
    let clut = dvb_clut(1, 0x40, 16, true);
    let regions = [dvb_region(1, 10, 20, 61, 9, 4, 1), dvb_region(2, 0, 0, 40, 6, 2, 1), dvb_region(3, 5, 5, 33, 5, 8, 2)];
    let good = dvb_pes_data(&dvb_display_set(1, 0, 2, 5, Some((720, 576)), &[clut, dvb_clut(2, 0x20, 60, true)], &regions, true));
    let mut seed = 0x1357_9BDFu32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    for cut in 0..good.len() {
        let mut d = DvbSubDecoder::new(b"", TICK);
        d.push(0, &good[..cut]);
        d.push(1, &good);
        d.finish();
    }
    for _ in 0..3000 {
        let mut bad = good.clone();
        for _ in 0..1 + next() % 8 {
            let i = next() as usize % bad.len();
            bad[i] = next() as u8;
        }
        let mut d = DvbSubDecoder::new(b"", TICK);
        d.push(0, &bad);
        d.push(1, &good);
        d.push(2, &dvb_display_set(1, 3, 0, 1, None, &[], &[], true));
        d.finish();
    }
    // a region as large as the format allows, and one that is not
    let mut d = DvbSubDecoder::new(b"", TICK);
    let mut seg = vec![1, 0x0F];
    seg.extend_from_slice(&0xFFFFu16.to_be_bytes());
    seg.extend_from_slice(&0xFFFFu16.to_be_bytes());
    seg.extend_from_slice(&[0x24, 1, 0, 0, 0, 0]);
    assert!(d.push(0, &dvb_segment(0x11, 1, &seg)).is_empty());
}
