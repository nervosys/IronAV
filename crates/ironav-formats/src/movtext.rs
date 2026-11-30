//! 3GPP timed text (`mov_text`, the `tx3g` sample entry of MP4 and MOV, and QuickTime's `text`): the
//! samples of a subtitle track, read to text with its styling and written from SubRip, WebVTT and ASS
//! cues.
//!
//! A sample is a 16-bit big-endian length, that many bytes of UTF-8 text, and then optional boxes: `styl`
//! (runs of characters with bold, italic, underline and a colour), `hlit` and `hclr` (a highlighted
//! range and its colour), and `twrp`, `dlay`, `tbox`, `blnk` (wrapping, karaoke delay, text box, blinking:
//! parsed past, not shown). A sample of length zero ends the cue before it. Positions are in characters.
//! The text with its styling is turned into the markup the other subtitle codecs use (`<b>`, `<i>`,
//! `<u>`, `<font color="#rrggbb">`), and cues of those codecs are turned into samples (FFmpeg's
//! `movtextdec.c` and `movtextenc.c` are the reference). Sample data is untrusted: nothing here reads
//! past a box or panics.

use crate::subtitle::{ass_event_text, entity_char, MAX_CUE_BYTES};
use ironav_core::CodecId;

pub const BOLD: u8 = 1;
pub const ITALIC: u8 = 2;
pub const UNDERLINE: u8 = 4;

/// The bytes of a `tx3g` entry (after its 8-byte sample entry header) up to the end of the default
/// style record: display flags, justification, background colour, text box, style record.
const ENTRY_FIXED: usize = 30;
const DEFAULT_SIZE: u8 = 16;

/// A run of characters (`start` up to `end`, in characters) with its own style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    pub start: u16,
    pub end: u16,
    pub flags: u8,
    /// Red, green, blue and alpha (255 is opaque).
    pub color: [u8; 4],
}

/// One sample: the text and the style boxes that follow it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Sample {
    pub text: String,
    pub runs: Vec<Run>,
    /// The highlighted range of characters (`hlit`) and its colour (`hclr`).
    pub highlight: Option<(u16, u16)>,
    pub highlight_color: Option<[u8; 4]>,
}

/// The default style of a track: the style record of its `tx3g` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Defaults {
    pub flags: u8,
    pub color: [u8; 4],
}

impl Default for Defaults {
    fn default() -> Self {
        Defaults { flags: 0, color: [255; 4] }
    }
}

impl Defaults {
    /// The defaults of a `tx3g` entry's body (the bytes after the 8 every sample entry starts with);
    /// a short or empty entry gives plain white text.
    pub fn from_entry(entry: &[u8]) -> Self {
        match entry.get(..ENTRY_FIXED) {
            Some(e) => Defaults { flags: e[24] & 7, color: [e[26], e[27], e[28], e[29]] },
            None => Defaults::default(),
        }
    }
}

/// A `tx3g` entry body for new tracks, as FFmpeg writes it for SubRip: centred at the bottom, white
/// 16-point text on an opaque black background, and a font table of one font, `Arial`.
pub fn default_entry() -> Vec<u8> {
    let mut e = Vec::new();
    e.extend_from_slice(&0u32.to_be_bytes()); // display flags
    e.extend_from_slice(&[0x01, 0xFF]); // horizontal and vertical justification
    e.extend_from_slice(&[0, 0, 0, 255]); // background colour, black
    e.extend_from_slice(&[0; 8]); // text box
    e.extend_from_slice(&[0, 0, 0, 0]); // start and end character
    e.extend_from_slice(&1u16.to_be_bytes()); // font id
    e.push(0); // face style
    e.push(DEFAULT_SIZE);
    e.extend_from_slice(&[255; 4]); // text colour
    e.extend_from_slice(&18u32.to_be_bytes());
    e.extend_from_slice(b"ftab");
    e.extend_from_slice(&1u16.to_be_bytes());
    e.extend_from_slice(&1u16.to_be_bytes());
    e.push(5);
    e.extend_from_slice(b"Arial");
    e
}

fn be16(d: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*d.get(at)?, *d.get(at + 1)?]))
}

/// Reads a sample. `None` if it is too short to have a length field; an empty text is a sample with an
/// empty `text`.
pub fn parse_sample(data: &[u8]) -> Option<Sample> {
    let len = be16(data, 0)? as usize;
    let end = (2 + len).min(data.len());
    let mut s = Sample { text: String::from_utf8_lossy(&data[2..end]).into_owned(), ..Default::default() };
    let mut at = end;
    // a box is 8 bytes or more; 1 in the size field means the true size follows as 64 bits
    while data.len().saturating_sub(at) >= 8 {
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as u64;
        let kind: [u8; 4] = data[at + 4..at + 8].try_into().unwrap();
        let (hdr, size) = if size == 1 {
            let Some(b) = data.get(at + 8..at + 16) else { break };
            (16u64, u64::from_be_bytes(b.try_into().unwrap()))
        } else {
            (8, size)
        };
        if size < hdr {
            break;
        }
        let body_at = at + hdr as usize;
        let Some(body) = data.get(body_at..).filter(|b| b.len() as u64 >= size - hdr).map(|b| &b[..(size - hdr) as usize]) else { break };
        match &kind {
            b"styl" => {
                let n = be16(body, 0).unwrap_or(0) as usize;
                if 2 + n * 12 <= body.len() {
                    let mut runs: Vec<Run> = Vec::new();
                    let mut ok = true;
                    for i in 0..n {
                        let r = &body[2 + i * 12..2 + i * 12 + 12];
                        let run = Run { start: u16::from_be_bytes([r[0], r[1]]), end: u16::from_be_bytes([r[2], r[3]]), flags: r[6] & 7, color: [r[8], r[9], r[10], r[11]] };
                        if run.end < run.start || runs.last().is_some_and(|l| run.start < l.end) {
                            ok = false;
                            break;
                        }
                        if run.start != run.end {
                            runs.push(run);
                        }
                    }
                    if ok {
                        s.runs = runs;
                    }
                }
            }
            b"hlit" if body.len() >= 4 => s.highlight = Some((be16(body, 0).unwrap_or(0), be16(body, 2).unwrap_or(0))),
            b"hclr" if body.len() >= 4 => s.highlight_color = Some([body[0], body[1], body[2], body[3]]),
            _ => {}
        }
        at = body_at + body.len();
    }
    Some(s)
}

/// The sample's text with its styling as markup (`<b>`, `<i>`, `<u>`, `<font color>`), against the track's
/// defaults: a colour is written only where it differs from the default, and the highlighted range
/// takes its `hclr` colour. The text is as it is in the sample (FFmpeg writes it so too), so a `<` or
/// `&` in it is read as markup or an entity by whatever reads the result.
pub fn to_markup(s: &Sample, defaults: &Defaults) -> String {
    type Look = (u8, [u8; 3]);
    let attr = |i: usize| -> Look {
        let i = i.min(u16::MAX as usize) as u16;
        let (mut flags, mut color) = (defaults.flags, defaults.color);
        if let Some(r) = s.runs.iter().find(|r| r.start <= i && i < r.end) {
            (flags, color) = (r.flags, r.color);
        }
        if let (Some((a, b)), Some(c)) = (s.highlight, s.highlight_color) {
            if a <= i && i < b {
                color = c;
            }
        }
        (flags, [color[0], color[1], color[2]])
    };
    let plain = [defaults.color[0], defaults.color[1], defaults.color[2]];
    let mut out = String::with_capacity(s.text.len() + 16);
    let mut open: Option<Look> = None;
    let close = |out: &mut String, open: &mut Option<Look>| {
        if let Some((flags, color)) = open.take() {
            if color != plain {
                out.push_str("</font>");
            }
            for (bit, tag) in [(UNDERLINE, "</u>"), (ITALIC, "</i>"), (BOLD, "</b>")] {
                if flags & bit != 0 {
                    out.push_str(tag);
                }
            }
        }
    };
    for (i, c) in s.text.chars().enumerate() {
        if c == '\r' {
            continue;
        }
        let a = attr(i);
        if open != Some(a) {
            close(&mut out, &mut open);
            for (bit, tag) in [(BOLD, "<b>"), (ITALIC, "<i>"), (UNDERLINE, "<u>")] {
                if a.0 & bit != 0 {
                    out.push_str(tag);
                }
            }
            if a.1 != plain {
                out.push_str(&format!("<font color=\"#{:02x}{:02x}{:02x}\">", a.1[0], a.1[1], a.1[2]));
            }
            open = Some(a);
        }
        out.push(c);
    }
    close(&mut out, &mut open);
    out
}

/// The text of a sample to show: its markup stripped.
pub fn plain_text(data: &[u8]) -> String {
    match parse_sample(&data[..data.len().min(MAX_CUE_BYTES * 8)]) {
        Some(s) => crate::subtitle::strip_markup(&to_markup(&s, &Defaults::default())),
        None => String::new(),
    }
}

/// How a character is styled while a cue is read.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Attr {
    flags: u8,
    color: Option<[u8; 3]>,
}

/// The `#rrggbb` (or `#rgb`) colour of an HTML colour value.
fn html_color(v: &str) -> Option<[u8; 3]> {
    let h = v.trim().trim_matches(|c| c == '"' || c == '\'').strip_prefix('#')?;
    let n = u32::from_str_radix(h, 16).ok()?;
    match h.len() {
        6 => Some([(n >> 16) as u8, (n >> 8) as u8, n as u8]),
        3 => Some([((n >> 8) & 15) as u8 * 17, ((n >> 4) & 15) as u8 * 17, (n & 15) as u8 * 17]),
        _ => None,
    }
}

/// One ASS override block's tags (the text between `{` and `}`) applied to a style.
fn ass_tags(block: &str, cur: &mut Attr, base: Attr) {
    let digits = |rest: &str| (!rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())).then(|| rest.parse::<u32>().unwrap_or(0));
    let set = |cur: &mut Attr, bit: u8, on: bool| cur.flags = if on { cur.flags | bit } else { cur.flags & !bit };
    for tag in block.split('\\').skip(1) {
        if tag == "r" {
            *cur = base;
        } else if let Some(rest) = tag.strip_prefix('b') {
            match digits(rest) {
                Some(v) => set(cur, BOLD, v == 1 || v >= 600),
                None if rest.is_empty() => set(cur, BOLD, false),
                None => {}
            }
        } else if let Some(v) = tag.strip_prefix('i').and_then(digits) {
            set(cur, ITALIC, v != 0);
        } else if let Some(v) = tag.strip_prefix('u').and_then(digits) {
            set(cur, UNDERLINE, v != 0);
        } else if let Some(rest) = tag.strip_prefix("1c").or_else(|| tag.strip_prefix('c')) {
            if let Some(h) = rest.strip_prefix("&H").map(|h| h.trim_end_matches('&')).filter(|h| !h.is_empty() && h.len() <= 6) {
                if let Ok(n) = u32::from_str_radix(h, 16) {
                    cur.color = Some([n as u8, (n >> 8) as u8, (n >> 16) as u8]);
                }
            } else if rest.is_empty() {
                cur.color = None;
            }
        }
    }
}

/// The styled characters of a cue's text: HTML-style tags (`<b>`, `<i>`, `<u>`, `<font color>`) and ASS
/// override blocks (`{\b1}`, `{\i1}`, `{\u1}`, `{\1c&HBBGGRR&}`, `{\r}`) set the style, other tags and
/// blocks are dropped, `\N` is a line break, entities are decoded, and each line is trimmed.
fn styled_chars(text: &str) -> Vec<(char, Attr)> {
    let chars: Vec<char> = text.chars().collect();
    let base = Attr { flags: 0, color: None };
    let (mut cur, mut colors) = (base, Vec::<Option<[u8; 3]>>::new());
    let mut out: Vec<(char, Attr)> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '{' if chars.get(i + 1) == Some(&'\\') => match chars[i..].iter().take(512).position(|&c| c == '}') {
                Some(n) => {
                    let block: String = chars[i + 1..i + n].iter().collect();
                    ass_tags(&block, &mut cur, base);
                    i += n;
                }
                None => out.push((c, cur)),
            },
            '<' if chars.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic() || *c == '/' || *c == '!') || is_timestamp(&chars[i..]) => match chars[i..].iter().take(256).position(|&c| c == '>') {
                Some(n) => {
                    let tag: String = chars[i + 1..i + n].iter().collect();
                    let (closing, body) = match tag.strip_prefix('/') {
                        Some(b) => (true, b),
                        None => (false, tag.as_str()),
                    };
                    let name = body.split(|c: char| c.is_whitespace() || c == '.').next().unwrap_or("").to_ascii_lowercase();
                    let bit = match name.as_str() {
                        "b" => BOLD,
                        "i" => ITALIC,
                        "u" => UNDERLINE,
                        _ => 0,
                    };
                    if bit != 0 {
                        cur.flags = if closing { cur.flags & !bit } else { cur.flags | bit };
                    } else if name == "font" {
                        if closing {
                            cur.color = colors.pop().unwrap_or(None);
                        } else {
                            colors.push(cur.color);
                            let value = body.find("color").map(|p| body[p + 5..].trim_start()).and_then(|r| r.strip_prefix('=')).map(|v| v.trim_start());
                            let value = value.map(|v| match v.chars().next() {
                                Some(q @ ('"' | '\'')) => v[1..].split(q).next().unwrap_or(""),
                                _ => v.split(char::is_whitespace).next().unwrap_or(""),
                            });
                            if let Some(c) = value.and_then(html_color) {
                                cur.color = Some(c);
                            }
                        }
                    }
                    i += n;
                }
                None => out.push((c, cur)),
            },
            '&' => {
                let rest: String = chars[i + 1..].iter().take(11).collect();
                match rest.find(';').and_then(|e| entity_char(&rest[..e]).map(|ch| (ch, e))) {
                    Some((ch, e)) => {
                        out.push((ch, cur));
                        i += rest[..e].chars().count() + 1;
                    }
                    None => out.push((c, cur)),
                }
            }
            '\\' if matches!(chars.get(i + 1), Some('N' | 'n')) => {
                out.push(('\n', cur));
                i += 1;
            }
            '\\' if chars.get(i + 1) == Some(&'h') => {
                out.push((' ', cur));
                i += 1;
            }
            c if c.is_control() && c != '\n' && c != '\t' => {}
            c => out.push((c, cur)),
        }
        i += 1;
    }
    // each line trimmed, blank lines at the ends dropped
    let mut lines: Vec<Vec<(char, Attr)>> = out.split(|(c, _)| *c == '\n').map(|l| l.to_vec()).collect();
    for l in &mut lines {
        while l.last().is_some_and(|(c, _)| c.is_whitespace()) {
            l.pop();
        }
        let lead = l.iter().take_while(|(c, _)| c.is_whitespace()).count();
        l.drain(..lead);
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    let first = lines.iter().position(|l| !l.is_empty()).unwrap_or(lines.len());
    let mut joined = Vec::new();
    for (n, l) in lines.iter().skip(first).enumerate() {
        if n > 0 {
            joined.push(('\n', l.first().map_or(base, |x| x.1)));
        }
        joined.extend_from_slice(l);
    }
    joined
}

fn is_timestamp(c: &[char]) -> bool {
    c.iter().skip(1).take(14).position(|&x| x == '>').is_some_and(|n| n > 0 && c[1..=n].iter().all(|x| x.is_ascii_digit() || *x == ':' || *x == '.'))
}

/// A `tx3g` sample for one cue of a text subtitle codec (SubRip, WebVTT, ASS or `mov_text` itself, which
/// is copied). Empty text gives `None`: a cue that shows nothing is not a cue.
pub fn encode_cue(codec: CodecId, data: &[u8]) -> Option<Vec<u8>> {
    if codec == CodecId::MovText {
        return Some(data.to_vec());
    }
    let text = String::from_utf8_lossy(&data[..data.len().min(MAX_CUE_BYTES * 2)]);
    let text = if codec == CodecId::Ass { ass_event_text(&text) } else { &text };
    let mut chars = styled_chars(text);
    // the length field is 16 bits
    let mut bytes = 0;
    let keep = chars
        .iter()
        .take_while(|(c, _)| {
            bytes += c.len_utf8();
            bytes <= u16::MAX as usize
        })
        .count();
    chars.truncate(keep);
    if chars.is_empty() {
        return None;
    }
    let plain = Attr { flags: 0, color: None };
    let mut runs: Vec<Run> = Vec::new();
    let mut n = 0;
    while n < chars.len() && n < u16::MAX as usize {
        let a = chars[n].1;
        let m = n + chars[n..].iter().take_while(|(_, b)| *b == a).count();
        if a != plain {
            let c = a.color.unwrap_or([255; 3]);
            runs.push(Run { start: n as u16, end: m.min(u16::MAX as usize) as u16, flags: a.flags, color: [c[0], c[1], c[2], 255] });
        }
        n = m;
    }
    let text: String = chars.iter().map(|(c, _)| *c).collect();
    let mut out = (text.len() as u16).to_be_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    if !runs.is_empty() {
        out.extend_from_slice(&(10 + 12 * runs.len() as u32).to_be_bytes());
        out.extend_from_slice(b"styl");
        out.extend_from_slice(&(runs.len() as u16).to_be_bytes());
        for r in &runs {
            out.extend_from_slice(&r.start.to_be_bytes());
            out.extend_from_slice(&r.end.to_be_bytes());
            out.extend_from_slice(&1u16.to_be_bytes()); // font id
            out.push(r.flags);
            out.push(DEFAULT_SIZE);
            out.extend_from_slice(&r.color);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_is_text_and_a_style_box() {
        let mut d = vec![0, 11];
        d.extend_from_slice(b"hello world");
        d.extend_from_slice(&[0, 0, 0, 22, b's', b't', b'y', b'l', 0, 1, 0, 0, 0, 5, 0, 1, 3, 18, 255, 0, 0, 255]);
        let s = parse_sample(&d).unwrap();
        assert_eq!(s.text, "hello world");
        assert_eq!(s.runs, vec![Run { start: 0, end: 5, flags: BOLD | ITALIC, color: [255, 0, 0, 255] }]);
        assert_eq!(to_markup(&s, &Defaults::default()), "<b><i><font color=\"#ff0000\">hello</font></i></b> world");
        assert_eq!(plain_text(&d), "hello world");
    }

    #[test]
    fn empty_and_damaged_samples_do_not_panic() {
        assert_eq!(parse_sample(&[0, 0]).unwrap().text, "");
        assert!(parse_sample(&[0]).is_none());
        assert_eq!(plain_text(&[0, 200, b'a']), "a");
        // a style box longer than the sample, a 64-bit size cut short
        let mut d = vec![0, 1, b'x'];
        d.extend_from_slice(&[0, 0, 1, 0, b's', b't', b'y', b'l', 0, 1]);
        assert!(parse_sample(&d).unwrap().runs.is_empty());
        let mut d = vec![0, 1, b'x', 0, 0, 0, 1, b'h', b'l', b'i', b't'];
        d.extend_from_slice(&[0; 4]);
        assert_eq!(parse_sample(&d).unwrap().highlight, None);
        for n in 0..40 {
            let junk: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            let _ = plain_text(&junk);
        }
    }

    #[test]
    fn highlight_takes_its_colour() {
        let mut d = vec![0, 3, b'a', b'b', b'c'];
        d.extend_from_slice(&[0, 0, 0, 12, b'h', b'l', b'i', b't', 0, 1, 0, 2]);
        d.extend_from_slice(&[0, 0, 0, 12, b'h', b'c', b'l', b'r', 0, 255, 0, 255]);
        let s = parse_sample(&d).unwrap();
        assert_eq!(to_markup(&s, &Defaults::default()), "a<font color=\"#00ff00\">b</font>c");
    }

    #[test]
    fn cues_are_written_and_read_back() {
        let sample = encode_cue(CodecId::SubRip, "Caf\u{e9} <i>au</i> <b>lait</b> &amp; <u>c</u>\nsecond <font color=\"#00ff00\">line</font>".as_bytes()).unwrap();
        let s = parse_sample(&sample).unwrap();
        assert_eq!(s.text, "Caf\u{e9} au lait & c\nsecond line");
        assert_eq!(s.runs.iter().map(|r| (r.start, r.end, r.flags)).collect::<Vec<_>>(), vec![(5, 7, ITALIC), (8, 12, BOLD), (15, 16, UNDERLINE), (24, 28, 0)]);
        assert_eq!(s.runs[3].color, [0, 255, 0, 255]);
        assert_eq!(plain_text(&sample), "Caf\u{e9} au lait & c\nsecond line");
        let ass = encode_cue(CodecId::Ass, b"0,0,Default,,0,0,0,,{\\i1}Top{\\i0}\\Nbottom {\\b1}bold{\\r}").unwrap();
        let s = parse_sample(&ass).unwrap();
        assert_eq!(s.text, "Top\nbottom bold");
        assert_eq!(s.runs.iter().map(|r| (r.start, r.end, r.flags)).collect::<Vec<_>>(), vec![(0, 3, ITALIC), (11, 15, BOLD)]);
        assert!(encode_cue(CodecId::SubRip, b"  <i> </i> ").is_none());
    }

    #[test]
    fn the_default_entry_has_a_style_record() {
        let e = default_entry();
        assert_eq!(e.len(), 48);
        assert_eq!(Defaults::from_entry(&e), Defaults::default());
    }
}
