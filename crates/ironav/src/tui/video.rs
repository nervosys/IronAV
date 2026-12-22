//! Terminal video & audio rendering for the IronAV TUI.
//!
//! Renders decoded [`TimedFrame`]s directly inside terminals using seven switchable renderers:
//! - [`VideoRenderer::HalfBlock`]: 1×2 vertical sub-pixels per cell via `▀` (`fg` top, `bg` bottom);
//!   the fewest bytes per frame, and the `auto` choice in IronTerminal (`TERM_PROGRAM=IronTerminal`).
//! - [`VideoRenderer::Quadrant`]: 2×2 sub-pixels per cell via Unicode quadrant blocks (`▘▝▀▖▌▞▛▗▚▐▜▄▙▟█`)
//!   using exact minimum-squared-error bipartitioning of the 4 RGB quadrants.
//! - [`VideoRenderer::Braille`]: 2×4 (8 sub-pixels per cell) via Unicode Braille (`U+2800..U+28FF`).
//! - [`VideoRenderer::Ascii`]: true-color luminance ramp (` .:-=+*#%@`).
//! - [`VideoRenderer::Sixel`]: pixel-exact Sixel graphics (Windows Terminal, WezTerm, xterm, foot, Konsole).
//! - [`VideoRenderer::Kitty`]: pixel-exact Kitty Graphics Protocol (Kitty, Ghostty, WezTerm).
//! - [`VideoRenderer::ITerm2`]: pixel-exact iTerm2 Inline Images (`OSC 1337`; iTerm2, Warp, WezTerm, Tabby).
//!
//! The text renderers keep a cell as it is on screen while its colours stay within a few levels of it
//! (see `HOLD_LEVELS`), so a terminal is sent only the cells that visibly change.

use ironav_player::{base64, rgb_frame_with, to_png, Player, SpectrumFrame, TimedFrame};
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use serde_json::Value;
use std::io::Write;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VideoRenderer {
    #[default]
    HalfBlock,
    Quadrant,
    Braille,
    Ascii,
    Sixel,
    Kitty,
    ITerm2,
}

impl VideoRenderer {
    pub fn name(self) -> &'static str {
        match self {
            Self::HalfBlock => "half-block",
            Self::Quadrant => "quadrant",
            Self::Braille => "braille",
            Self::Ascii => "ascii",
            Self::Sixel => "sixel",
            Self::Kitty => "kitty",
            Self::ITerm2 => "iterm2",
        }
    }

    pub fn is_pixel_protocol(self) -> bool {
        matches!(self, Self::Sixel | Self::Kitty | Self::ITerm2)
    }

    /// Best-effort terminal capability detection for `--renderer auto`.
    /// Inside `tmux` or `screen`, defaults to true-color `Quadrant` because raw pixel protocols
    /// require explicit `allow-passthrough`; users can still force `--renderer sixel|kitty|iterm2`.
    pub fn detect() -> Self {
        let term = std::env::var("TERM").unwrap_or_default().to_ascii_lowercase();
        if std::env::var_os("TMUX").is_some() || term.starts_with("tmux") || term.starts_with("screen") {
            return Self::Quadrant;
        }
        let prog = std::env::var("TERM_PROGRAM").unwrap_or_default().to_ascii_lowercase();
        // IronTerminal (xterm.js) has no image protocol; it draws block elements itself, exactly, and
        // half-blocks send the fewest bytes per frame. Checked before WT_SESSION, which it inherits when
        // started from Windows Terminal and would otherwise pick sixel.
        if prog == "ironterminal" {
            return Self::HalfBlock;
        }
        let lc_term = std::env::var("LC_TERMINAL").unwrap_or_default().to_ascii_lowercase();
        if std::env::var_os("KITTY_WINDOW_ID").is_some()
            || term.contains("kitty")
            || term.contains("ghostty")
            || prog.contains("ghostty")
            || prog.contains("wezterm")
        {
            return Self::Kitty;
        }
        if prog.contains("iterm") || lc_term.contains("iterm") || prog.contains("warp") {
            return Self::ITerm2;
        }
        if std::env::var_os("WT_SESSION").is_some()
            || std::env::var_os("KONSOLE_VERSION").is_some()
            || term.contains("sixel")
            || term.contains("foot")
            || term.contains("mlterm")
            || prog.contains("mintty")
        {
            return Self::Sixel;
        }
        Self::Quadrant
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::detect()),
            "half" | "half-block" | "halfblock" => Some(Self::HalfBlock),
            "quad" | "quadrant" => Some(Self::Quadrant),
            "braille" => Some(Self::Braille),
            "ascii" => Some(Self::Ascii),
            "sixel" => Some(Self::Sixel),
            "kitty" => Some(Self::Kitty),
            "iterm" | "iterm2" | "osc1337" => Some(Self::ITerm2),
            _ => None,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::HalfBlock => Self::Quadrant,
            Self::Quadrant => Self::Braille,
            Self::Braille => Self::Ascii,
            Self::Ascii => Self::Sixel,
            Self::Sixel => Self::Kitty,
            Self::Kitty => Self::ITerm2,
            Self::ITerm2 => Self::HalfBlock,
        }
    }
}

/// A deferred pixel-protocol graphic frame (Kitty or Sixel) emitted to stdout right after
/// Ratatui flushes its cell diff.
pub struct PendingGraphic {
    pub renderer: VideoRenderer,
    pub area: Rect,
    pub frame: Arc<TimedFrame>,
    pub frame_key: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VideoScale {
    /// Preserve aspect ratio inside the canvas (letterboxed/pillarboxed).
    #[default]
    Fit,
    /// Preserve aspect ratio and center-crop to fill 100% of the terminal canvas.
    Fill,
}

impl VideoScale {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fit => "fit",
            Self::Fill => "fill",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Fit => Self::Fill,
            Self::Fill => Self::Fit,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fit" | "letterbox" | "contain" => Some(Self::Fit),
            "fill" | "crop" | "cover" | "zoom" => Some(Self::Fill),
            _ => None,
        }
    }
}

/// Caches the last RGB-converted and scaled video frame plus pixel-protocol overlay state.
#[derive(Default)]
pub struct VideoCache {
    pub scale: VideoScale,
    key: Option<(usize, u32, u32, VideoScale)>,
    w: u32,
    h: u32,
    rgb: Vec<u8>,
    last_graphic: Option<(usize, Rect, VideoRenderer, VideoScale)>,
    kitty_active: bool,
    cell_graphic_area: Option<Rect>,
    held: HeldCells,
}

/// How far (in 8-bit levels, per channel) a text cell's colours may move before it is redrawn.
///
/// The terminal only receives cells that differ from the last drawn frame, but in video nearly every
/// cell differs by a level or two every frame, so without this nearly the whole picture was sent each
/// frame: about 40 bytes of truecolor escapes per cell. Keeping a cell's previous colours while the new
/// ones are within this distance leaves most of a frame unchanged, so it is not sent at all; the error
/// it shows is bounded by this distance, as it is measured against what is on screen, not the last frame.
const HOLD_LEVELS: u8 = 6;

/// The text cells of the last picture drawn, to hold cells that barely changed (see [`HOLD_LEVELS`]).
#[derive(Default)]
struct HeldCells {
    key: Option<(u16, u16, u16, u16, VideoRenderer)>,
    cells: Vec<(char, Color, Color)>,
}

impl HeldCells {
    /// Starts a picture of `cols` x `rows` cells at `(x0, y0)`; a different place, size or renderer
    /// forgets what was held.
    fn start(&mut self, x0: u16, y0: u16, cols: u16, rows: u16, renderer: VideoRenderer) {
        let key = Some((x0, y0, cols, rows, renderer));
        if self.key != key {
            self.key = key;
            self.cells.clear();
            self.cells.resize(cols as usize * rows as usize, ('\0', Color::Reset, Color::Reset));
        }
    }

    /// The cell to draw at index `i` for a new `(ch, fg, bg)`: the held one when it shows the same
    /// glyph in colours within [`HOLD_LEVELS`], else the new one, which is then held.
    fn hold(&mut self, i: usize, ch: char, fg: Color, bg: Color) -> (char, Color, Color) {
        let Some(old) = self.cells.get_mut(i) else { return (ch, fg, bg) };
        if old.0 == ch && near(old.1, fg) && near(old.2, bg) {
            return *old;
        }
        *old = (ch, fg, bg);
        *old
    }
}

fn near(a: Color, b: Color) -> bool {
    match (a, b) {
        (Color::Rgb(r0, g0, b0), Color::Rgb(r1, g1, b1)) => {
            r0.abs_diff(r1) <= HOLD_LEVELS && g0.abs_diff(g1) <= HOLD_LEVELS && b0.abs_diff(b1) <= HOLD_LEVELS
        }
        _ => a == b,
    }
}

/// Aspect-preserving center-crop + bilinear resample of an RGB24 buffer to fill `(dst_w, dst_h)` exactly.
pub fn fill_crop_rgb(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let (dst_w, dst_h) = (dst_w.max(2), dst_h.max(2));
    if src_w == 0 || src_h == 0 {
        return vec![0u8; dst_w as usize * dst_h as usize * 3];
    }
    let src_ar = src_w as f64 / src_h as f64;
    let dst_ar = dst_w as f64 / dst_h as f64;
    let (crop_w, crop_h, ox, oy) = if src_ar > dst_ar {
        let cw = (src_h as f64 * dst_ar).clamp(1.0, src_w as f64);
        (cw, src_h as f64, (src_w as f64 - cw) * 0.5, 0.0)
    } else {
        let ch = (src_w as f64 / dst_ar).clamp(1.0, src_h as f64);
        (src_w as f64, ch, 0.0, (src_h as f64 - ch) * 0.5)
    };
    let mut out = vec![0u8; dst_w as usize * dst_h as usize * 3];
    let sw = src_w as usize;
    let max_x = src_w.saturating_sub(1) as usize;
    let max_y = src_h.saturating_sub(1) as usize;
    let max_xf = max_x as f64;
    let max_yf = max_y as f64;
    for y in 0..dst_h as usize {
        let fy = (oy + (y as f64 + 0.5) * crop_h / dst_h as f64 - 0.5).clamp(0.0, max_yf);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(max_y);
        let ty = fy - y0 as f64;
        let row0 = y0 * sw * 3;
        let row1 = y1 * sw * 3;
        let dst_row = y * dst_w as usize * 3;
        for x in 0..dst_w as usize {
            let fx = (ox + (x as f64 + 0.5) * crop_w / dst_w as f64 - 0.5).clamp(0.0, max_xf);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(max_x);
            let tx = fx - x0 as f64;
            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;
            let i00 = row0 + x0 * 3;
            let i10 = row0 + x1 * 3;
            let i01 = row1 + x0 * 3;
            let i11 = row1 + x1 * 3;
            let di = dst_row + x * 3;
            for c in 0..3 {
                let v = src[i00 + c] as f64 * w00
                    + src[i10 + c] as f64 * w10
                    + src[i01 + c] as f64 * w01
                    + src[i11 + c] as f64 * w11;
                out[di + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

impl VideoCache {
    pub fn with_scale(scale: VideoScale) -> Self {
        Self { scale, ..Default::default() }
    }

    fn get<'a>(&'a mut self, fr: &Arc<TimedFrame>, max_w: u32, max_h: u32) -> (u32, u32, &'a [u8]) {
        let ptr = Arc::as_ptr(fr) as usize;
        let max_w = max_w.max(2);
        let max_h = max_h.max(2);
        let scale = self.scale;
        if self.key != Some((ptr, max_w, max_h, scale)) {
            let (w, h, rgb) = match scale {
                VideoScale::Fit => rgb_frame_with(&fr.frame, fr.color, fr.hdr, Some(max_w), Some(max_h)),
                VideoScale::Fill => {
                    let cap_w = (max_w.saturating_mul(2)).max(64);
                    let cap_h = (max_h.saturating_mul(2)).max(64);
                    let (sw, sh, srgb) = rgb_frame_with(&fr.frame, fr.color, fr.hdr, Some(cap_w), Some(cap_h));
                    (max_w, max_h, fill_crop_rgb(&srgb, sw, sh, max_w, max_h))
                }
            };
            self.key = Some((ptr, max_w, max_h, scale));
            self.w = w;
            self.h = h;
            self.rgb = rgb;
        }
        (self.w, self.h, &self.rgb)
    }

    pub fn clear(&mut self) {
        self.key = None;
        self.rgb.clear();
        self.last_graphic = None;
        self.held = HeldCells::default();
    }

    /// Clear any active Kitty, Sixel, or iTerm2 graphics placement from the terminal.
    pub fn clear_terminal_graphics(&mut self, out: &mut impl Write) -> std::io::Result<()> {
        let mut flushed = false;
        if self.kitty_active {
            out.write_all(KITTY_CLEAR)?;
            self.kitty_active = false;
            flushed = true;
        }
        if let Some(area) = self.cell_graphic_area.take() {
            erase_rect(area, out)?;
            flushed = true;
        }
        if flushed {
            out.flush()?;
        }
        self.last_graphic = None;
        Ok(())
    }

    /// Emit a deferred Sixel, Kitty, or iTerm2 image directly into `pending.area`, skipping redundant writes
    /// if the exact same frame, area, and renderer are already on screen.
    pub fn flush_graphic(&mut self, pending: Option<&PendingGraphic>, out: &mut impl Write) -> std::io::Result<()> {
        let Some(p) = pending else {
            return self.clear_terminal_graphics(out);
        };
        if p.area.width == 0 || p.area.height == 0 {
            return self.clear_terminal_graphics(out);
        }
        let sig = (p.frame_key, p.area, p.renderer, self.scale);
        if self.last_graphic == Some(sig) {
            return Ok(());
        }
        if self.kitty_active && p.renderer != VideoRenderer::Kitty {
            out.write_all(KITTY_CLEAR)?;
            self.kitty_active = false;
        }
        if let Some(prev) = self.cell_graphic_area {
            if !matches!(p.renderer, VideoRenderer::Sixel | VideoRenderer::ITerm2) {
                erase_rect(prev, out)?;
                self.cell_graphic_area = None;
            }
        }
        let (cell_w, cell_h) = terminal_cell_pixels();
        let (cap_w, cap_h) = match p.renderer {
            VideoRenderer::Sixel => (960u32, 540u32),
            VideoRenderer::Kitty | VideoRenderer::ITerm2 => (1280u32, 720u32),
            _ => return Ok(()),
        };
        let (canvas_w, canvas_h) = (p.area.width as u32 * cell_w, p.area.height as u32 * cell_h);
        let (max_w, max_h) = if self.scale == VideoScale::Fill {
            // Fill crops to the box, so the box must keep the canvas's shape: scale both sides by one factor,
            // or a wide canvas is filled with a crop to the cap's 16:9.
            let k = (cap_w as f64 / canvas_w.max(1) as f64).min(cap_h as f64 / canvas_h.max(1) as f64).min(1.0);
            ((canvas_w as f64 * k) as u32, (canvas_h as f64 * k) as u32)
        } else {
            // Fit places the picture inside the box: each side capped on its own lets it use the whole cap.
            (canvas_w.min(cap_w), canvas_h.min(cap_h))
        };
        let (max_w, max_h) = (max_w.max(16), max_h.max(16));
        let prev_area = self.cell_graphic_area.take();
        let (w, h, rgb) = self.get(&p.frame, max_w, max_h);
        let cols = (w.div_ceil(cell_w) as u16).clamp(1, p.area.width);
        let rows = (h.div_ceil(cell_h) as u16).clamp(1, p.area.height);
        let x0 = p.area.x + p.area.width.saturating_sub(cols) / 2;
        let y0 = p.area.y + p.area.height.saturating_sub(rows) / 2;
        let drawn = Rect::new(x0, y0, cols, rows);
        // Sixel/iTerm2 pixels stay until overwritten, and ratatui thinks those cells are already blank: when the
        // new picture covers a different box (Fill to Fit, a new aspect ratio, a resize), erase the old one first.
        if let Some(prev) = prev_area.filter(|&prev| prev != drawn) {
            erase_rect(prev, out)?;
        }

        let payload = match p.renderer {
            VideoRenderer::Sixel => encode_sixel_placement(rgb, w, h, x0, y0),
            VideoRenderer::Kitty => encode_kitty_placement(rgb, w, h, x0, y0, cols, rows),
            VideoRenderer::ITerm2 => encode_iterm2_placement(rgb, w, h, x0, y0, cols, rows),
            _ => return Ok(()),
        };
        if p.renderer == VideoRenderer::Kitty {
            self.kitty_active = true;
        } else if matches!(p.renderer, VideoRenderer::Sixel | VideoRenderer::ITerm2) {
            self.cell_graphic_area = Some(drawn);
        }
        out.write_all(&payload)?;
        out.flush()?;
        self.last_graphic = Some(sig);
        Ok(())
    }
}

pub const KITTY_CLEAR: &[u8] = b"\x1b_Ga=d,d=i,i=1,q=2\x1b\\";

/// Overwrite a rectangular cell region with reset-colored spaces to erase residual Sixel pixels.
fn erase_rect(area: Rect, out: &mut impl Write) -> std::io::Result<()> {
    if area.width == 0 || area.height == 0 {
        return Ok(());
    }
    let blank = " ".repeat(area.width as usize);
    out.write_all(b"\x1b7\x1b[0m")?;
    for row in area.y..area.y + area.height {
        write!(out, "\x1b[{};{}H{blank}", row + 1, area.x + 1)?;
    }
    out.write_all(b"\x1b8")
}

fn terminal_cell_pixels() -> (u32, u32) {
    if let Ok(ws) = ratatui::crossterm::terminal::window_size() {
        if ws.width > 0 && ws.height > 0 && ws.columns > 0 && ws.rows > 0 {
            let cw = (ws.width as u32 / ws.columns as u32).clamp(4, 32);
            let ch = (ws.height as u32 / ws.rows as u32).clamp(8, 64);
            return (cw, ch);
        }
    }
    (8, 16)
}

/// Encode an RGB24 frame into a cursor-positioned Kitty Graphics Protocol byte stream
/// using 4096-byte base64 chunks and image id `1` (replaces in-place with zero flicker).
pub fn encode_kitty_placement(rgb: &[u8], w: u32, h: u32, x0: u16, y0: u16, cols: u16, rows: u16) -> Vec<u8> {
    let b64 = base64(rgb);
    let bytes = b64.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() + 256);
    // Save cursor, move to 1-based (row, col).
    let _ = write!(out, "\x1b7\x1b[{};{}H", y0 + 1, x0 + 1);
    const CHUNK: usize = 4096;
    if bytes.is_empty() {
        let _ = write!(out, "\x1b_Ga=T,f=24,s={w},v={h},c={cols},r={rows},i=1,q=2,C=1,m=0;\x1b\\");
    } else {
        for (idx, chunk) in bytes.chunks(CHUNK).enumerate() {
            let more = usize::from((idx + 1) * CHUNK < bytes.len());
            if idx == 0 {
                let _ = write!(out, "\x1b_Ga=T,f=24,s={w},v={h},c={cols},r={rows},i=1,q=2,C=1,m={more};");
            } else {
                let _ = write!(out, "\x1b_Gm={more};");
            }
            out.extend_from_slice(chunk);
            out.extend_from_slice(b"\x1b\\");
        }
    }
    out.extend_from_slice(b"\x1b8");
    out
}

/// Encode an RGB24 frame into a cursor-positioned iTerm2 Inline Image (`OSC 1337`) stream
/// using IronAV's fast PNG encoder (supported by iTerm2, Warp, WezTerm, Tabby).
pub fn encode_iterm2_placement(rgb: &[u8], w: u32, h: u32, x0: u16, y0: u16, cols: u16, rows: u16) -> Vec<u8> {
    let Ok(png) = to_png(w, h, rgb) else { return Vec::new() };
    let b64 = base64(&png);
    let mut out = Vec::with_capacity(b64.len() + 128);
    let _ = write!(
        out,
        "\x1b7\x1b[{};{}H\x1b]1337;File=inline=1;size={};width={cols};height={rows};preserveAspectRatio=1:{b64}\x07\x1b8",
        y0 + 1,
        x0 + 1,
        png.len(),
    );
    out
}

/// Encode an RGB24 frame into a cursor-positioned 6×6×6 palette Sixel DCS stream
/// with lightweight 2×2 Bayer dithering, single-pass O(W×H) band indexing, and RLE.
pub fn encode_sixel_placement(rgb: &[u8], w: u32, h: u32, x0: u16, y0: u16) -> Vec<u8> {
    const BAYER: [i16; 4] = [-16, 8, 16, -8];
    let (wu, hu) = (w as usize, h as usize);
    let mut out = Vec::with_capacity(wu * hu / 2 + 2048);
    let _ = write!(out, "\x1b7\x1b[{};{}H\x1bP0;1q\"1;1;{w};{h}", y0 + 1, x0 + 1);

    // Quantize all pixels once into a 6×6×6 cube (indices 0..216) and track used palette registers.
    let mut indices = vec![0u8; wu * hu];
    let mut used = [false; 216];
    for y in 0..hu {
        let by = (y & 1) << 1;
        for x in 0..wu {
            let i = (y * wu + x) * 3;
            let d = BAYER[by | (x & 1)];
            let qr = ((rgb[i] as i16 + d).clamp(0, 255) as u16 * 5 + 127) / 255;
            let qg = ((rgb[i + 1] as i16 + d).clamp(0, 255) as u16 * 5 + 127) / 255;
            let qb = ((rgb[i + 2] as i16 + d).clamp(0, 255) as u16 * 5 + 127) / 255;
            let c = (qr * 36 + qg * 6 + qb) as u8;
            indices[y * wu + x] = c;
            used[c as usize] = true;
        }
    }

    // Emit palette declarations only for colors present in this frame.
    for (c, &is_used) in used.iter().enumerate() {
        if !is_used {
            continue;
        }
        let r = (c / 36) * 20;
        let g = ((c / 6) % 6) * 20;
        let b = (c % 6) * 20;
        let _ = write!(out, "#{c};2;{r};{g};{b}");
    }

    // Single-pass sparse accumulator per 6-row Sixel band.
    let mut slot_of = [u16::MAX; 216];
    let mut active: Vec<u8> = Vec::with_capacity(64);
    let mut masks: Vec<u8> = Vec::new();
    let mut band_y = 0usize;
    while band_y < hu {
        active.clear();
        let rows = (hu - band_y).min(6);
        for dy in 0..rows {
            let row = &indices[(band_y + dy) * wu..(band_y + dy + 1) * wu];
            let bit = 1u8 << dy;
            for (x, &c) in row.iter().enumerate() {
                let mut s = slot_of[c as usize];
                if s == u16::MAX {
                    s = active.len() as u16;
                    slot_of[c as usize] = s;
                    active.push(c);
                    masks.resize((s as usize + 1) * wu, 0);
                }
                masks[s as usize * wu + x] |= bit;
            }
        }

        for (slot, &c) in active.iter().enumerate() {
            let row_masks = &masks[slot * wu..(slot + 1) * wu];
            let Some(last) = row_masks.iter().rposition(|&m| m != 0) else { continue };
            let _ = write!(out, "#{c}");
            let mut x = 0usize;
            while x <= last {
                let m = row_masks[x];
                let mut run = 1usize;
                while x + run <= last && row_masks[x + run] == m {
                    run += 1;
                }
                let ch = (m + 63) as char;
                if run >= 4 {
                    let _ = write!(out, "!{run}{ch}");
                } else {
                    for _ in 0..run {
                        out.push(ch as u8);
                    }
                }
                x += run;
            }
            if slot + 1 < active.len() {
                out.push(b'$');
            }
        }

        for &c in &active {
            slot_of[c as usize] = u16::MAX;
        }
        masks.clear();
        band_y += 6;
        if band_y < hu {
            out.push(b'-');
        }
    }

    out.extend_from_slice(b"\x1b\\\x1b8");
    out
}

const QUADRANTS: [char; 16] = [
    ' ', '▘', '▝', '▀',
    '▖', '▌', '▞', '▛',
    '▗', '▚', '▐', '▜',
    '▄', '▙', '▟', '█',
];

// Unicode Braille 2×4 dot bit weights: row-major [r0c0, r0c1, r1c0, r1c1, r2c0, r2c1, r3c0, r3c1].
const BRAILLE_BITS: [u8; 8] = [0x01, 0x08, 0x02, 0x10, 0x04, 0x20, 0x40, 0x80];
const ASCII_RAMP: &[u8] = b" .:-=+*#%@";
const BAR_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

#[inline]
fn sample_rgb(rgb: &[u8], w: u32, h: u32, x: u32, y: u32) -> [u8; 3] {
    let x = x.min(w.saturating_sub(1));
    let y = y.min(h.saturating_sub(1));
    let i = (y * w + x) as usize * 3;
    [rgb[i], rgb[i + 1], rgb[i + 2]]
}

#[inline]
fn avg2(a: [u8; 3], b: [u8; 3]) -> [u8; 3] {
    [
        ((a[0] as u16 + b[0] as u16) / 2) as u8,
        ((a[1] as u16 + b[1] as u16) / 2) as u8,
        ((a[2] as u16 + b[2] as u16) / 2) as u8,
    ]
}

#[inline]
fn luma(c: [u8; 3]) -> u32 {
    (c[0] as u32 * 2126 + c[1] as u32 * 7152 + c[2] as u32 * 722) / 10000
}

/// Optimal 2-color partition of 4 quadrant pixels `[tl, tr, bl, br]` into `(glyph, fg, bg)`.
#[inline]
fn best_quadrant(p: [[u8; 3]; 4]) -> (char, Color, Color) {
    let mut best_err = u64::MAX;
    let mut best_mask = 0usize;
    let mut best_fg = [0u8; 3];
    let mut best_bg = [0u8; 3];

    // Bit 3 (bottom-right) is fixed in background; masks 0..8 cover every unique bipartition.
    for mask in 0usize..8 {
        let mut fg_sum = [0u32; 3];
        let mut bg_sum = [0u32; 3];
        let mut fg_n = 0u32;
        let mut bg_n = 0u32;
        for (i, c) in p.iter().enumerate() {
            if (mask & (1 << i)) != 0 {
                fg_sum[0] += c[0] as u32;
                fg_sum[1] += c[1] as u32;
                fg_sum[2] += c[2] as u32;
                fg_n += 1;
            } else {
                bg_sum[0] += c[0] as u32;
                bg_sum[1] += c[1] as u32;
                bg_sum[2] += c[2] as u32;
                bg_n += 1;
            }
        }
        let bg = [(bg_sum[0] / bg_n) as u8, (bg_sum[1] / bg_n) as u8, (bg_sum[2] / bg_n) as u8];
        let fg = if mask == 0 {
            bg
        } else {
            [(fg_sum[0] / fg_n) as u8, (fg_sum[1] / fg_n) as u8, (fg_sum[2] / fg_n) as u8]
        };
        let mut err = 0u64;
        for (i, c) in p.iter().enumerate() {
            let r = if (mask & (1 << i)) != 0 { fg } else { bg };
            let dr = c[0] as i64 - r[0] as i64;
            let dg = c[1] as i64 - r[1] as i64;
            let db = c[2] as i64 - r[2] as i64;
            err += (dr * dr + dg * dg + db * db) as u64;
        }
        if err < best_err {
            best_err = err;
            best_mask = mask;
            best_fg = fg;
            best_bg = bg;
            if err == 0 {
                break;
            }
        }
    }

    let ch = if best_mask == 0 { '█' } else { QUADRANTS[best_mask] };
    let fg = if best_mask == 0 { best_bg } else { best_fg };
    (ch, Color::Rgb(fg[0], fg[1], fg[2]), Color::Rgb(best_bg[0], best_bg[1], best_bg[2]))
}

/// Partition 8 pixels (2 cols × 4 rows) into one true-color Braille character (`U+2800..U+28FF`).
#[inline]
fn best_braille(p: [[u8; 3]; 8]) -> (char, Color, Color) {
    let mut lumas = [0u32; 8];
    let mut sum_l = 0u32;
    for i in 0..8 {
        lumas[i] = luma(p[i]);
        sum_l += lumas[i];
    }
    let avg = sum_l / 8;
    let mut mask = 0u8;
    let (mut fg_sum, mut bg_sum) = ([0u32; 3], [0u32; 3]);
    let (mut fg_n, mut bg_n) = (0u32, 0u32);
    for i in 0..8 {
        if lumas[i] >= avg {
            mask |= BRAILLE_BITS[i];
            fg_sum[0] += p[i][0] as u32;
            fg_sum[1] += p[i][1] as u32;
            fg_sum[2] += p[i][2] as u32;
            fg_n += 1;
        } else {
            bg_sum[0] += p[i][0] as u32;
            bg_sum[1] += p[i][1] as u32;
            bg_sum[2] += p[i][2] as u32;
            bg_n += 1;
        }
    }
    let fg = Color::Rgb(
        fg_sum[0].checked_div(fg_n).unwrap_or(0) as u8,
        fg_sum[1].checked_div(fg_n).unwrap_or(0) as u8,
        fg_sum[2].checked_div(fg_n).unwrap_or(0) as u8,
    );
    let bg = if mask == 0xFF {
        fg
    } else {
        Color::Rgb(
            bg_sum[0].checked_div(bg_n).unwrap_or(0) as u8,
            bg_sum[1].checked_div(bg_n).unwrap_or(0) as u8,
            bg_sum[2].checked_div(bg_n).unwrap_or(0) as u8,
        )
    };
    let ch = char::from_u32(0x2800 + mask as u32).unwrap_or('⣿');
    (ch, fg, bg)
}

/// Draw a decoded video frame centered inside `area` using `renderer`.
/// Returns `Some(PendingGraphic)` when `renderer` uses a pixel protocol (`Sixel` or `Kitty`)
/// so the caller can flush it after Ratatui finishes diffing the cell buffer.
pub fn draw_video(f: &mut Frame, fr: &Arc<TimedFrame>, cache: &mut VideoCache, renderer: VideoRenderer, area: Rect) -> Option<PendingGraphic> {
    if area.width == 0 || area.height == 0 {
        return None;
    }
    let buf = f.buffer_mut();
    // Taken out while the picture borrows the cache, and put back below.
    let mut held = std::mem::take(&mut cache.held);
    let pending = draw_cells(buf, fr, cache, &mut held, renderer, area);
    cache.held = held;
    pending
}

fn draw_cells(buf: &mut Buffer, fr: &Arc<TimedFrame>, cache: &mut VideoCache, held: &mut HeldCells, renderer: VideoRenderer, area: Rect) -> Option<PendingGraphic> {
    match renderer {
        VideoRenderer::Sixel | VideoRenderer::Kitty | VideoRenderer::ITerm2 => {
            // Clear the video region so stale Unicode glyphs do not bleed through pixel overlays.
            for y in area.y..area.y + area.height {
                for x in area.x..area.x + area.width {
                    if let Some(cell) = buf.cell_mut((x, y)) {
                        cell.set_char(' ').set_fg(Color::Reset).set_bg(Color::Reset);
                    }
                }
            }
            Some(PendingGraphic {
                renderer,
                area,
                frame_key: Arc::as_ptr(fr) as usize,
                frame: Arc::clone(fr),
            })
        }
        VideoRenderer::HalfBlock => {
            let (mw, mh) = (area.width as u32, area.height as u32 * 2);
            let (w, h, rgb) = cache.get(fr, mw, mh);
            let (cols, rows) = ((w as u16).min(area.width), (h as u16).div_ceil(2).min(area.height));
            let (x0, y0) = (area.x + area.width.saturating_sub(cols) / 2, area.y + area.height.saturating_sub(rows) / 2);
            held.start(x0, y0, cols, rows, renderer);
            for cy in 0..rows {
                for cx in 0..cols {
                    let top = sample_rgb(rgb, w, h, cx as u32, cy as u32 * 2);
                    let bot = sample_rgb(rgb, w, h, cx as u32, cy as u32 * 2 + 1);
                    let (ch, fg, bg) = held.hold(cy as usize * cols as usize + cx as usize, '▀', Color::Rgb(top[0], top[1], top[2]), Color::Rgb(bot[0], bot[1], bot[2]));
                    if let Some(cell) = buf.cell_mut((x0 + cx, y0 + cy)) {
                        cell.set_char(ch).set_fg(fg).set_bg(bg);
                    }
                }
            }
            None
        }
        VideoRenderer::Quadrant => {
            // Supersample 2x horizontally and 4x vertically per cell so 2x2 quadrants keep exact 1:2 cell aspect ratio.
            let (mw, mh) = (area.width as u32 * 2, area.height as u32 * 4);
            let (w, h, rgb) = cache.get(fr, mw, mh);
            let (cols, rows) = ((w as u16).div_ceil(2).min(area.width), (h as u16).div_ceil(4).min(area.height));
            let (x0, y0) = (area.x + area.width.saturating_sub(cols) / 2, area.y + area.height.saturating_sub(rows) / 2);
            held.start(x0, y0, cols, rows, renderer);
            for cy in 0..rows {
                let py = cy as u32 * 4;
                for cx in 0..cols {
                    let px = cx as u32 * 2;
                    let tl = avg2(sample_rgb(rgb, w, h, px, py), sample_rgb(rgb, w, h, px, py + 1));
                    let tr = avg2(sample_rgb(rgb, w, h, px + 1, py), sample_rgb(rgb, w, h, px + 1, py + 1));
                    let bl = avg2(sample_rgb(rgb, w, h, px, py + 2), sample_rgb(rgb, w, h, px, py + 3));
                    let br = avg2(sample_rgb(rgb, w, h, px + 1, py + 2), sample_rgb(rgb, w, h, px + 1, py + 3));
                    let (ch, fg, bg) = best_quadrant([tl, tr, bl, br]);
                    let (ch, fg, bg) = held.hold(cy as usize * cols as usize + cx as usize, ch, fg, bg);
                    if let Some(cell) = buf.cell_mut((x0 + cx, y0 + cy)) {
                        cell.set_char(ch).set_fg(fg).set_bg(bg);
                    }
                }
            }
            None
        }
        VideoRenderer::Braille => {
            // 2×4 sub-pixels per 1:2 terminal cell => exact 1:1 square sub-pixels!
            let (mw, mh) = (area.width as u32 * 2, area.height as u32 * 4);
            let (w, h, rgb) = cache.get(fr, mw, mh);
            let (cols, rows) = ((w as u16).div_ceil(2).min(area.width), (h as u16).div_ceil(4).min(area.height));
            let (x0, y0) = (area.x + area.width.saturating_sub(cols) / 2, area.y + area.height.saturating_sub(rows) / 2);
            held.start(x0, y0, cols, rows, renderer);
            for cy in 0..rows {
                let py = cy as u32 * 4;
                for cx in 0..cols {
                    let px = cx as u32 * 2;
                    let dots = [
                        sample_rgb(rgb, w, h, px, py),
                        sample_rgb(rgb, w, h, px + 1, py),
                        sample_rgb(rgb, w, h, px, py + 1),
                        sample_rgb(rgb, w, h, px + 1, py + 1),
                        sample_rgb(rgb, w, h, px, py + 2),
                        sample_rgb(rgb, w, h, px + 1, py + 2),
                        sample_rgb(rgb, w, h, px, py + 3),
                        sample_rgb(rgb, w, h, px + 1, py + 3),
                    ];
                    let (ch, fg, bg) = best_braille(dots);
                    let (ch, fg, bg) = held.hold(cy as usize * cols as usize + cx as usize, ch, fg, bg);
                    if let Some(cell) = buf.cell_mut((x0 + cx, y0 + cy)) {
                        cell.set_char(ch).set_fg(fg).set_bg(bg);
                    }
                }
            }
            None
        }
        VideoRenderer::Ascii => {
            let (mw, mh) = (area.width as u32, area.height as u32 * 2);
            let (w, h, rgb) = cache.get(fr, mw, mh);
            let (cols, rows) = ((w as u16).min(area.width), (h as u16).div_ceil(2).min(area.height));
            let (x0, y0) = (area.x + area.width.saturating_sub(cols) / 2, area.y + area.height.saturating_sub(rows) / 2);
            held.start(x0, y0, cols, rows, renderer);
            for cy in 0..rows {
                for cx in 0..cols {
                    let c = avg2(sample_rgb(rgb, w, h, cx as u32, cy as u32 * 2), sample_rgb(rgb, w, h, cx as u32, cy as u32 * 2 + 1));
                    let l = luma(c) as f32;
                    let idx = ((l / 255.0) * (ASCII_RAMP.len() - 1) as f32).round() as usize;
                    let ch = ASCII_RAMP[idx.min(ASCII_RAMP.len() - 1)] as char;
                    let (ch, fg, bg) = held.hold(cy as usize * cols as usize + cx as usize, ch, Color::Rgb(c[0], c[1], c[2]), Color::Rgb(c[0] / 8, c[1] / 8, c[2] / 8));
                    if let Some(cell) = buf.cell_mut((x0 + cx, y0 + cy)) {
                        cell.set_char(ch).set_fg(fg).set_bg(bg);
                    }
                }
            }
            None
        }
    }
}

/// Overlay active subtitle lines centered near the bottom of the terminal video canvas.
pub fn draw_subtitle_overlay(f: &mut Frame, lines: &[&str], area: Rect) {
    if lines.is_empty() || area.width < 6 || area.height < 2 {
        return;
    }
    let shown: Vec<&str> = lines.iter().copied().take(3).collect();
    let h = shown.len() as u16;
    let y = area.y + area.height.saturating_sub(h + 1);
    let styled: Vec<Line> = shown
        .into_iter()
        .map(|s| {
            Line::from(Span::styled(
                format!(" {s} "),
                Style::new().fg(Color::White).bg(Color::Rgb(16, 16, 20)).add_modifier(Modifier::BOLD),
            ))
            .centered()
        })
        .collect();
    f.render_widget(Paragraph::new(styled), Rect { x: area.x, y, width: area.width, height: h });
}

fn band_color(norm: f32) -> Color {
    if norm > 0.8 {
        Color::Rgb(248, 81, 73)
    } else if norm > 0.55 {
        Color::Rgb(249, 115, 22)
    } else if norm > 0.3 {
        Color::Rgb(210, 180, 40)
    } else {
        Color::Rgb(56, 189, 248)
    }
}

/// Render an audio-only spectrum analyzer + level meter directly in the terminal.
pub fn draw_audio_visualizer(f: &mut Frame, pl: &Player, status: &Value, spectrum: &mut Vec<SpectrumFrame>, area: Rect) {
    if area.width < 4 || area.height < 3 {
        return;
    }
    pl.audio_spectrum(spectrum);
    let level = status["audio"]["level"].as_f64().unwrap_or(0.0).clamp(0.0, 1.0);
    let name = status["path"].as_str().unwrap_or("");
    let meta = format!(
        "{} · {} Hz · {} ch · {}",
        status["audio"]["codec"].as_str().unwrap_or("audio"),
        status["audio"]["sample_rate"],
        status["audio"]["channels"],
        status["audio"]["device"].as_str().unwrap_or("")
    );

    if let Some(latest) = spectrum.last() {
        let compact = area.height <= 8;
        let (plot_y, bar_h, meter_y) = if compact {
            let meter_w = area.width.saturating_sub(meta.len() as u16 + 8).min(24) as usize;
            let n = (level.sqrt() * meter_w as f64).round() as usize;
            let meter: String = (0..meter_w).map(|i| if i < n { '█' } else { '░' }).collect();
            let header = Line::from(vec![
                Span::styled(" ♪ ", Style::new().fg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD)),
                Span::styled(meta, Style::new().fg(Color::DarkGray)),
                Span::raw("  "),
                Span::styled(meter, Style::new().fg(Color::Green)),
            ])
            .centered();
            f.render_widget(Paragraph::new(header), Rect { x: area.x, y: area.y, width: area.width, height: 1 });
            (area.y + 1, area.height.saturating_sub(1).max(1), area.y + area.height)
        } else {
            let bar_h = area.height.saturating_sub(5).clamp(2, 18);
            let header_y = area.y + area.height.saturating_sub(bar_h + 4) / 2;
            f.render_widget(
                Paragraph::new(vec![
                    Line::from(Span::styled(name, Style::new().fg(Color::White).add_modifier(Modifier::BOLD))).centered(),
                    Line::from(Span::styled(meta, Style::new().fg(Color::DarkGray))).centered(),
                ]),
                Rect { x: area.x, y: header_y, width: area.width, height: 2 },
            );
            (header_y + 2, bar_h, header_y + 2 + bar_h + 1)
        };
        let cols = (area.width.saturating_sub(4) as usize).min(latest.bands.len()).max(1);
        let x0 = area.x + area.width.saturating_sub(cols as u16) / 2;
        let buf = f.buffer_mut();
        for c in 0..cols {
            let b_idx = c * latest.bands.len() / cols;
            let norm = latest.bands[b_idx] as f32 / 255.0;
            let total_eighths = (norm * bar_h as f32 * 8.0).round() as usize;
            for row in 0..bar_h as usize {
                let row_from_bottom = bar_h as usize - 1 - row;
                let row_eighths = total_eighths.saturating_sub(row_from_bottom * 8).min(8);
                if row_eighths == 0 {
                    continue;
                }
                let ch = BAR_BLOCKS[row_eighths - 1];
                let row_norm = (row_from_bottom as f32 + 1.0) / bar_h as f32;
                if let Some(cell) = buf.cell_mut((x0 + c as u16, plot_y + row as u16)) {
                    cell.set_char(ch).set_fg(band_color(row_norm));
                }
            }
        }
        if meter_y < area.y + area.height {
            let w = area.width.saturating_sub(8) as usize;
            let n = (level.sqrt() * w as f64).round() as usize;
            let meter: String = (0..w).map(|i| if i < n { '█' } else { '░' }).collect();
            f.render_widget(
                Paragraph::new(Line::from(Span::styled(meter, Style::new().fg(Color::Green))).centered()),
                Rect { x: area.x, y: meter_y, width: area.width, height: 1 },
            );
        }
        return;
    }

    let w = area.width.saturating_sub(8) as usize;
    let n = (level.sqrt() * w as f64).round() as usize;
    let meter: String = (0..w).map(|i| if i < n { '█' } else { '░' }).collect();
    let lines = vec![
        Line::from(name.to_string()).centered(),
        Line::from(meta).centered(),
        Line::from(""),
        Line::from(Span::styled(meter, Style::new().fg(Color::Green))).centered(),
    ];
    let y = area.y + area.height.saturating_sub(lines.len() as u16) / 2;
    f.render_widget(Paragraph::new(lines), Rect { y, height: area.height.saturating_sub(y - area.y), ..area });
}

#[cfg(test)]
mod tests {
    #[test]
    fn cells_that_barely_change_are_not_sent_again() {
        use ironav_core::{PixelFormat, VideoFrame};
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Count(Arc<AtomicUsize>);
        impl Write for Count {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.fetch_add(b.len(), Ordering::Relaxed);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        // A 40x10-cell canvas showing a 40x20 picture, so it is drawn unscaled.
        let (w, h) = (40u32, 20u32);
        let picture = |shift: u8| {
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    rgb.extend([(x * 6) as u8 + shift, (y * 12) as u8 + shift, 100 + shift]);
                }
            }
            Arc::new(TimedFrame { time: 0.0, frame: VideoFrame { width: w, height: h, pix_fmt: PixelFormat::Rgb24, pts: 0, planes: vec![rgb] }, color: None, hdr: None })
        };
        let sent = Arc::new(AtomicUsize::new(0));
        let area = Rect::new(0, 0, 40, 10);
        let mut term = ratatui::Terminal::with_options(
            ratatui::backend::CrosstermBackend::new(Count(sent.clone())),
            ratatui::TerminalOptions { viewport: ratatui::Viewport::Fixed(area) },
        )
        .unwrap();
        let mut cache = VideoCache::default();
        let mut draw = |pic: &Arc<TimedFrame>| {
            let before = sent.load(Ordering::Relaxed);
            let done = term.draw(|f| { draw_video(f, pic, &mut cache, VideoRenderer::HalfBlock, area); }).unwrap();
            (sent.load(Ordering::Relaxed) - before, done.buffer[(5, 3)].fg)
        };
        // All three stay alive: the cache knows a picture by its address, which a dropped one would hand on.
        let pictures = [picture(0), picture(3), picture(20)];
        let (first, fg) = draw(&pictures[0]);
        assert_eq!(fg, Color::Rgb(30, 72, 100));
        // Every level moved by 3: nothing is redrawn, and the screen keeps the colours it shows.
        let (small, fg) = draw(&pictures[1]);
        assert!(small * 20 < first, "a change within the hold sent {small} of {first} bytes");
        assert_eq!(fg, Color::Rgb(30, 72, 100));
        // Moved by 20 from what is on screen: every cell is redrawn.
        let (large, fg) = draw(&pictures[2]);
        assert!(large * 2 > first, "a visible change sent only {large} of {first} bytes");
        assert_eq!(fg, Color::Rgb(50, 92, 120));
    }

    use super::*;

    #[test]
    fn sixel_and_kitty_encoders_emit_valid_protocol_streams() {
        // 16×12 RGB image: top 6 rows pure red, bottom 6 rows pure blue.
        let (w, h) = (16u32, 12u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for _ in 0..w {
                if y < 6 {
                    rgb.extend_from_slice(&[255, 0, 0]);
                } else {
                    rgb.extend_from_slice(&[0, 0, 255]);
                }
            }
        }

        let sixel = String::from_utf8(encode_sixel_placement(&rgb, w, h, 4, 2)).unwrap();
        assert!(sixel.starts_with("\x1b7\x1b[3;5H\x1bP0;1q\"1;1;16;12"), "{sixel}");
        assert!(sixel.contains(";2;100;0;0"), "red register declared: {sixel}");
        assert!(sixel.contains(";2;0;0;100"), "blue register declared: {sixel}");
        assert!(sixel.contains("!16~"), "full 6-row solid band RLE encoded as !16~: {sixel}");
        assert!(sixel.ends_with("\x1b\\\x1b8"));

        let kitty = String::from_utf8(encode_kitty_placement(&rgb, w, h, 4, 2, 2, 1)).unwrap();
        assert!(kitty.starts_with("\x1b7\x1b[3;5H\x1b_Ga=T,f=24,s=16,v=12,c=2,r=1,i=1,q=2,C=1,m=0;"), "{kitty}");
        assert!(kitty.ends_with("\x1b\\\x1b8"));

        let iterm = String::from_utf8(encode_iterm2_placement(&rgb, w, h, 4, 2, 2, 1)).unwrap();
        assert!(iterm.starts_with("\x1b7\x1b[3;5H\x1b]1337;File=inline=1;size="), "{iterm}");
        assert!(iterm.contains(";width=2;height=1;preserveAspectRatio=1:iVBORw0KGgo"), "base64 PNG header present: {iterm}");
        assert!(iterm.ends_with("\x07\x1b8"));

        // VideoScale::Fill center-crops cleanly to exact target dimensions with bilinear smoothing
        let cropped = fill_crop_rgb(&rgb, w, h, 24, 8);
        assert_eq!(cropped.len(), 24 * 8 * 3);
        // Top row of wide center-crop samples from the top half (red), bottom row from bottom half (blue)
        assert_eq!(&cropped[0..3], &[255, 0, 0]);
        assert_eq!(&cropped[(24 * 7) * 3..(24 * 7) * 3 + 3], &[0, 0, 255]);
        // Bilinear interpolation produces smooth intermediate values between black and white pixels
        let grad = [0u8, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255];
        let smooth = fill_crop_rgb(&grad, 2, 2, 4, 4);
        let c1 = smooth[3];
        let c2 = smooth[6];
        assert!(c1 > 20 && c1 < 120 && c2 > 135 && c2 < 235, "expected smooth bilinear ramp, got c1={c1} c2={c2}");
    }
    #[test]
    fn sixel_pictures_are_erased_when_their_box_changes_and_fill_takes_the_canvas_shape() {
        use ironav_core::{PixelFormat, VideoFrame};
        let frame = |w: u32, h: u32| {
            let (cw, ch) = (w.div_ceil(2) as usize, h.div_ceil(2) as usize);
            Arc::new(TimedFrame {
                time: 0.0,
                frame: VideoFrame { width: w, height: h, pix_fmt: PixelFormat::Yuv420p, pts: 0, planes: vec![vec![120; (w * h) as usize], vec![128; cw * ch], vec![128; cw * ch]] },
                color: None,
                hdr: None,
            })
        };
        let erases = |out: &[u8]| out.windows(6).any(|w| w == b"\x1b7\x1b[0m");
        let raster = |out: &[u8]| -> (u32, u32) {
            let s = String::from_utf8_lossy(out);
            let rest = &s[s.find("\"1;1;").expect("sixel raster attributes") + 5..];
            let mut it = rest.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).map(|t| t.parse().unwrap());
            (it.next().unwrap(), it.next().unwrap())
        };
        let (cell_w, cell_h) = terminal_cell_pixels();
        // A box about as tall as it is wide, in pixels, so a 16:9 picture letterboxes when fitted.
        let area = Rect::new(0, 0, 40, (40 * cell_w / cell_h) as u16);
        let pic = frame(64, 36);
        let mut cache = VideoCache { scale: VideoScale::Fill, ..VideoCache::default() };
        let pending = |key| PendingGraphic { renderer: VideoRenderer::Sixel, area, frame: pic.clone(), frame_key: key };

        let mut out = Vec::new();
        cache.flush_graphic(Some(&pending(1)), &mut out).unwrap();
        assert!(!erases(&out), "nothing to erase before the first picture");
        out.clear();
        cache.flush_graphic(Some(&pending(2)), &mut out).unwrap();
        assert!(!erases(&out), "a new frame in the same box is drawn over the old one, without a flicker");
        cache.scale = VideoScale::Fit;
        out.clear();
        cache.flush_graphic(Some(&pending(2)), &mut out).unwrap();
        assert!(erases(&out), "Fill to Fit shrinks the picture: the old one must be erased from the bars");

        // Fill on a canvas past the 960x540 Sixel cap keeps the canvas's shape, not the cap's 16:9.
        let wide = Rect::new(0, 0, (2400 / cell_w) as u16, (800 / cell_h) as u16);
        let mut cache = VideoCache { scale: VideoScale::Fill, ..VideoCache::default() };
        out.clear();
        cache.flush_graphic(Some(&PendingGraphic { renderer: VideoRenderer::Sixel, area: wide, frame: pic.clone(), frame_key: 1 }), &mut out).unwrap();
        let (w, h) = raster(&out);
        let canvas = (wide.width as u32 * cell_w) as f64 / (wide.height as u32 * cell_h) as f64;
        assert!(((w as f64 / h as f64) - canvas).abs() < 0.1, "fill raster {w}x{h} should have the canvas's {canvas:.2}:1 shape");
        assert!(w <= 960 && h <= 540, "still within the Sixel cap: {w}x{h}");

        // Fit on the same wide canvas uses the whole cap: a large 16:9 picture (Fit never enlarges a small one)
        // is not shrunk to the canvas's height ratio.
        let mut cache = VideoCache { scale: VideoScale::Fit, ..VideoCache::default() };
        out.clear();
        cache.flush_graphic(Some(&PendingGraphic { renderer: VideoRenderer::Sixel, area: wide, frame: frame(1920, 1080), frame_key: 1 }), &mut out).unwrap();
        let (w, h) = raster(&out);
        assert!(w >= 900 && (w as f64 / h as f64 - 16.0 / 9.0).abs() < 0.1, "fit raster {w}x{h} should be a full-width 16:9 picture");
    }
}

