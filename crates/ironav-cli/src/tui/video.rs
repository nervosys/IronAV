//! Terminal video & audio rendering for the IronAV TUI.
//!
//! Renders decoded [`TimedFrame`]s directly inside any true-color terminal using three
//! switchable renderers (all aspect-ratio accurate for ~1:2 terminal cells):
//! - [`VideoRenderer::HalfBlock`]: 1×2 vertical sub-pixels per cell via `▀` (`fg` top, `bg` bottom).
//! - [`VideoRenderer::Quadrant`]: 2×2 sub-pixels per cell via Unicode quadrant blocks (`▘▝▀▖▌▞▛▗▚▐▜▄▙▟█`)
//!   using exact minimum-squared-error bipartitioning of the 4 RGB quadrants.
//! - [`VideoRenderer::Ascii`]: true-color luminance ramp (` .:-=+*#%@`).

use ironav_player::{rgb_frame_with, Player, SpectrumFrame, TimedFrame};
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use serde_json::Value;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VideoRenderer {
    #[default]
    HalfBlock,
    Quadrant,
    Ascii,
}

impl VideoRenderer {
    pub fn name(self) -> &'static str {
        match self {
            Self::HalfBlock => "half-block",
            Self::Quadrant => "quadrant",
            Self::Ascii => "ascii",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "half" | "half-block" | "halfblock" => Some(Self::HalfBlock),
            "quad" | "quadrant" => Some(Self::Quadrant),
            "ascii" => Some(Self::Ascii),
            _ => None,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::HalfBlock => Self::Quadrant,
            Self::Quadrant => Self::Ascii,
            Self::Ascii => Self::HalfBlock,
        }
    }
}

/// Caches the last RGB-converted and scaled video frame so redraws of the same frame
/// at the same canvas size perform zero scaling or YUV→RGB work.
#[derive(Default)]
pub struct VideoCache {
    key: Option<(usize, u32, u32)>,
    w: u32,
    h: u32,
    rgb: Vec<u8>,
}

impl VideoCache {
    fn get<'a>(&'a mut self, fr: &Arc<TimedFrame>, max_w: u32, max_h: u32) -> (u32, u32, &'a [u8]) {
        let ptr = Arc::as_ptr(fr) as usize;
        let max_w = max_w.max(2);
        let max_h = max_h.max(2);
        if self.key != Some((ptr, max_w, max_h)) {
            let (w, h, rgb) = rgb_frame_with(&fr.frame, fr.color, fr.hdr, Some(max_w), Some(max_h));
            self.key = Some((ptr, max_w, max_h));
            self.w = w;
            self.h = h;
            self.rgb = rgb;
        }
        (self.w, self.h, &self.rgb)
    }

    pub fn clear(&mut self) {
        self.key = None;
        self.rgb.clear();
    }
}

const QUADRANTS: [char; 16] = [
    ' ', '▘', '▝', '▀',
    '▖', '▌', '▞', '▛',
    '▗', '▚', '▐', '▜',
    '▄', '▙', '▟', '█',
];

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

/// Draw a decoded video frame centered inside `area` using `renderer`.
pub fn draw_video(f: &mut Frame, fr: &Arc<TimedFrame>, cache: &mut VideoCache, renderer: VideoRenderer, area: Rect) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let buf = f.buffer_mut();
    match renderer {
        VideoRenderer::HalfBlock => {
            let (mw, mh) = (area.width as u32, area.height as u32 * 2);
            let (w, h, rgb) = cache.get(fr, mw, mh);
            let (cols, rows) = ((w as u16).min(area.width), (h as u16).div_ceil(2).min(area.height));
            let (x0, y0) = (area.x + area.width.saturating_sub(cols) / 2, area.y + area.height.saturating_sub(rows) / 2);
            for cy in 0..rows {
                for cx in 0..cols {
                    let top = sample_rgb(rgb, w, h, cx as u32, cy as u32 * 2);
                    let bot = sample_rgb(rgb, w, h, cx as u32, cy as u32 * 2 + 1);
                    if let Some(cell) = buf.cell_mut((x0 + cx, y0 + cy)) {
                        cell.set_char('▀')
                            .set_fg(Color::Rgb(top[0], top[1], top[2]))
                            .set_bg(Color::Rgb(bot[0], bot[1], bot[2]));
                    }
                }
            }
        }
        VideoRenderer::Quadrant => {
            // Supersample 2x horizontally and 4x vertically per cell so 2x2 quadrants keep exact 1:2 cell aspect ratio.
            let (mw, mh) = (area.width as u32 * 2, area.height as u32 * 4);
            let (w, h, rgb) = cache.get(fr, mw, mh);
            let (cols, rows) = ((w as u16).div_ceil(2).min(area.width), (h as u16).div_ceil(4).min(area.height));
            let (x0, y0) = (area.x + area.width.saturating_sub(cols) / 2, area.y + area.height.saturating_sub(rows) / 2);
            for cy in 0..rows {
                let py = cy as u32 * 4;
                for cx in 0..cols {
                    let px = cx as u32 * 2;
                    let tl = avg2(sample_rgb(rgb, w, h, px, py), sample_rgb(rgb, w, h, px, py + 1));
                    let tr = avg2(sample_rgb(rgb, w, h, px + 1, py), sample_rgb(rgb, w, h, px + 1, py + 1));
                    let bl = avg2(sample_rgb(rgb, w, h, px, py + 2), sample_rgb(rgb, w, h, px, py + 3));
                    let br = avg2(sample_rgb(rgb, w, h, px + 1, py + 2), sample_rgb(rgb, w, h, px + 1, py + 3));
                    let (ch, fg, bg) = best_quadrant([tl, tr, bl, br]);
                    if let Some(cell) = buf.cell_mut((x0 + cx, y0 + cy)) {
                        cell.set_char(ch).set_fg(fg).set_bg(bg);
                    }
                }
            }
        }
        VideoRenderer::Ascii => {
            let (mw, mh) = (area.width as u32, area.height as u32 * 2);
            let (w, h, rgb) = cache.get(fr, mw, mh);
            let (cols, rows) = ((w as u16).min(area.width), (h as u16).div_ceil(2).min(area.height));
            let (x0, y0) = (area.x + area.width.saturating_sub(cols) / 2, area.y + area.height.saturating_sub(rows) / 2);
            for cy in 0..rows {
                for cx in 0..cols {
                    let c = avg2(sample_rgb(rgb, w, h, cx as u32, cy as u32 * 2), sample_rgb(rgb, w, h, cx as u32, cy as u32 * 2 + 1));
                    let luma = 0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32;
                    let idx = ((luma / 255.0) * (ASCII_RAMP.len() - 1) as f32).round() as usize;
                    let ch = ASCII_RAMP[idx.min(ASCII_RAMP.len() - 1)] as char;
                    if let Some(cell) = buf.cell_mut((x0 + cx, y0 + cy)) {
                        cell.set_char(ch)
                            .set_fg(Color::Rgb(c[0], c[1], c[2]))
                            .set_bg(Color::Rgb(c[0] / 8, c[1] / 8, c[2] / 8));
                    }
                }
            }
        }
    }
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
        let bar_h = area.height.saturating_sub(5).clamp(2, 18);
        let header_y = area.y + area.height.saturating_sub(bar_h + 4) / 2;
        f.render_widget(
            Paragraph::new(vec![
                Line::from(Span::styled(name, Style::new().fg(Color::White).add_modifier(Modifier::BOLD))).centered(),
                Line::from(Span::styled(meta, Style::new().fg(Color::DarkGray))).centered(),
            ]),
            Rect { x: area.x, y: header_y, width: area.width, height: 2 },
        );
        let plot_y = header_y + 2;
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
        let meter_y = plot_y + bar_h + 1;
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
