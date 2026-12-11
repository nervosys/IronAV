//! `ironav play`: the terminal player. On a terminal it is a full-screen TUI that draws the
//! picture with half-block characters in true colour; otherwise it is a JSON-lines
//! conversation, one command per stdin line and one JSON envelope per reply on stdout, which is
//! what an agent drives.

use crate::tui::video::{
    draw_audio_visualizer, draw_subtitle_overlay, draw_video, PendingGraphic, VideoCache, VideoRenderer, VideoScale,
};
use ironav_core::{Error, ErrorCode, Result};
use ironav_engine::desktop::Link;
use ironav_player::{base64, to_png, OpenOptions, Player, SpectrumFrame, State, SubtitleTrack, TimedFrame};
use serde_json::{json, Value};
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct PlayArgs {
    pub path: String,
    pub opts: OpenOptions,
    pub renderer: VideoRenderer,
    pub scale: VideoScale,
    /// Optional external subtitle file (`.srt`, `.vtt`, `.ass`, `.ssa`, `.sup`).
    pub subtitle: Option<String>,
    /// `Some(true)` forces the TUI, `Some(false)` forces JSON lines.
    pub tui: Option<bool>,
    /// JSON mode: keep playing to the end after stdin closes instead of exiting.
    pub until_end: bool,
    /// Optional loopback MCP attach listener in TUI mode (`--mcp` / `--mcp-file`).
    pub enable_mcp: bool,
    pub mcp_file: Option<PathBuf>,
}

pub fn run(a: PlayArgs) -> Result<()> {
    let interactive = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    match a.tui.unwrap_or(interactive) {
        true if interactive => tui(a),
        true => Err(Error::invalid_arg("--tui needs a terminal on stdin and stdout").hint("drop --tui to use the JSON-lines mode")),
        false => json_lines(a),
    }
}

fn envelope(r: Result<Value>) -> Value {
    match r {
        Ok(v) => json!({ "ok": true, "result": v }),
        Err(e) => json!({ "ok": false, "error": e }),
    }
}

/// Parse one `ironav play --json` stdin line: JSON object (`{"cmd":"seek","to":5}`),
/// bare command (`pause`), `key=value` (`seek to=5`), or 1-arg shortcut (`seek 5`, `rate 2`).
fn parse_json_line(line: &str) -> Result<Value> {
    if line.starts_with('{') {
        let v: Value = serde_json::from_str(line)
            .map_err(|e| Error::invalid_arg(format!("not valid JSON: {e}")).hint("send one JSON object per line, e.g. {\"cmd\":\"status\"}"))?;
        if !v.is_object() {
            return Err(Error::invalid_arg("command JSON must be an object"));
        }
        return Ok(v);
    }
    let mut words = line.split_whitespace();
    let cmd = words.next().unwrap_or_default();
    let mut obj = json!({ "cmd": cmd });
    let rest: Vec<&str> = words.collect();
    if rest.len() == 1 && !rest[0].contains('=') {
        let val = serde_json::from_str::<Value>(rest[0]).unwrap_or_else(|_| json!(rest[0]));
        let key = match cmd {
            "seek" => "to",
            "seek_by" => "delta",
            "rate" | "volume" => "value",
            "mute" | "loop" => "on",
            _ => return Err(Error::invalid_arg(format!("'{}' is not key=value", rest[0]))),
        };
        obj[key] = val;
        return Ok(obj);
    }
    for w in rest {
        let Some((k, raw)) = w.split_once('=') else {
            return Err(Error::invalid_arg(format!("'{w}' is not key=value")));
        };
        obj[k] = serde_json::from_str::<Value>(raw).unwrap_or_else(|_| json!(raw));
    }
    Ok(obj)
}

fn json_lines(a: PlayArgs) -> Result<()> {
    let pl = Player::open(&a.path, &a.opts)?;
    let mut out = std::io::stdout().lock();
    let mut first = pl.status();
    first["event"] = json!("opened");
    writeln!(out, "{}", envelope(Ok(first)))?;
    out.flush()?;
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let reply = match parse_json_line(line) {
            Err(e) => envelope(Err(e)),
            Ok(r) if matches!(r.get("cmd").and_then(Value::as_str), Some("quit" | "stop" | "exit")) => {
                writeln!(out, "{}", envelope(Ok(json!({ "stopped": true }))))?;
                return Ok(());
            }
            Ok(r) => envelope(pl.command(&r)),
        };
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    if a.until_end {
        while !matches!(pl.state(), State::Ended | State::Error) {
            std::thread::sleep(Duration::from_millis(20));
        }
        writeln!(out, "{}", envelope(Ok(pl.status())))?;
    }
    Ok(())
}

// ---- the terminal UI ------------------------------------------------------------------------

use ironav_player::AudioMode;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

struct Ui {
    msg: Option<(String, Instant)>,
    cache: VideoCache,
    renderer: VideoRenderer,
    last_frame: Option<Arc<TimedFrame>>,
    pending_graphic: Option<PendingGraphic>,
    pending_osc52: Option<String>,
    subtitles: Option<SubtitleTrack>,
    sub_track_idx: Option<usize>,
    sub_label: String,
    spectrum: Vec<SpectrumFrame>,
    video: Rect,
    bar: Rect,
    link: Option<Link>,
    mcp_file: Option<PathBuf>,
    mcp_file_written: bool,
}

impl Default for Ui {
    fn default() -> Self {
        Self {
            msg: None,
            cache: VideoCache::default(),
            renderer: VideoRenderer::HalfBlock,
            last_frame: None,
            pending_graphic: None,
            pending_osc52: None,
            subtitles: None,
            sub_track_idx: None,
            sub_label: String::new(),
            spectrum: Vec::new(),
            video: Rect::default(),
            bar: Rect::default(),
            link: None,
            mcp_file: None,
            mcp_file_written: false,
        }
    }
}

impl Ui {
    fn toggle_mcp(&mut self, pl: &Arc<Player>) {
        if self.link.take().is_some() {
            if self.mcp_file_written {
                if let Some(p) = &self.mcp_file {
                    let _ = std::fs::remove_file(p);
                }
                self.mcp_file_written = false;
            }
            self.msg = Some(("MCP off".into(), Instant::now()));
            return;
        }
        match Link::start(Arc::new(|| {})) {
            Ok(l) => {
                l.set_player(Some(pl));
                let port = l.port();
                if let Some(p) = &self.mcp_file {
                    if write_private_mcp(p, &l.mcp_config("ironav-play")).is_ok() {
                        self.mcp_file_written = true;
                    }
                }
                self.link = Some(l);
                self.msg = Some((format!("MCP on :{port}"), Instant::now()));
            }
            Err(e) => self.msg = Some((format!("MCP error: {}", e.message), Instant::now())),
        }
    }

    fn cycle_subtitles(&mut self, pl: &Player) {
        let tracks: Vec<usize> = pl.subtitle_tracks().iter().map(|s| s.index).collect();
        if tracks.is_empty() {
            if self.subtitles.take().is_some() {
                self.sub_label.clear();
                self.msg = Some(("subtitles off".into(), Instant::now()));
            } else {
                self.msg = Some(("no embedded subtitles (pass --sub FILE)".into(), Instant::now()));
            }
            return;
        }
        let next = match self.sub_track_idx {
            None => Some(0),
            Some(i) if i + 1 < tracks.len() => Some(i + 1),
            Some(_) => None,
        };
        match next {
            None => {
                self.subtitles = None;
                self.sub_track_idx = None;
                self.sub_label.clear();
                self.msg = Some(("subtitles off".into(), Instant::now()));
            }
            Some(slot) => {
                let idx = tracks[slot];
                let cancel = AtomicBool::new(false);
                match SubtitleTrack::load(Path::new(&pl.info().path), Some(idx), &cancel) {
                    Ok(tr) => {
                        self.subtitles = Some(tr);
                        self.sub_track_idx = Some(slot);
                        self.sub_label = format!("#{idx}");
                        self.msg = Some((format!("subtitles #{idx}"), Instant::now()));
                    }
                    Err(e) => self.msg = Some((format!("subtitles failed: {}", e.message), Instant::now())),
                }
            }
        }
    }

    fn flush_osc52(&mut self, out: &mut impl Write) -> std::io::Result<()> {
        if let Some(text) = self.pending_osc52.take() {
            let b64 = base64(text.as_bytes());
            write!(out, "\x1b]52;c;{b64}\x07")?;
            out.flush()?;
        }
        Ok(())
    }
}

fn write_private_mcp(path: &std::path::Path, cfg: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(cfg)?;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)?.write_all(text.as_bytes())?;
    Ok(())
}

fn fmt_time(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

fn tui(a: PlayArgs) -> Result<()> {
    let pl = Arc::new(Player::open(&a.path, &a.opts)?);
    if !pl.has_video() && pl.has_audio() {
        pl.set_audio_visualization(true);
    }
    let mut ui = Ui {
        renderer: a.renderer,
        cache: VideoCache::with_scale(a.scale),
        mcp_file: a.mcp_file.clone(),
        ..Default::default()
    };
    if let Some(sub_path) = &a.subtitle {
        ironav_engine::policy::check_read(sub_path)?;
        let cancel = AtomicBool::new(false);
        ui.subtitles = Some(SubtitleTrack::load(Path::new(sub_path), None, &cancel)?);
        ui.sub_label = Path::new(sub_path).file_name().and_then(|n| n.to_str()).unwrap_or(sub_path).to_string();
    }
    if a.enable_mcp || a.mcp_file.is_some() {
        let l = Link::start(Arc::new(|| {}))?;
        l.set_player(Some(&pl));
        if let Some(p) = &a.mcp_file {
            write_private_mcp(p, &l.mcp_config("ironav-play"))?;
            ui.mcp_file_written = true;
        }
        ui.link = Some(l);
    }
    let mut term = ratatui::init();
    let _ = ratatui::crossterm::execute!(std::io::stdout(), ratatui::crossterm::event::EnableMouseCapture);
    let result = (|| -> Result<()> {
        loop {
            term.draw(|f| draw(f, &pl, &mut ui))?;
            let _ = ui.cache.flush_graphic(ui.pending_graphic.as_ref(), &mut std::io::stdout());
            let _ = ui.flush_osc52(&mut std::io::stdout());
            if event::poll(Duration::from_millis(16))? {
                match event::read()? {
                    Event::Key(k) if k.kind != KeyEventKind::Release => {
                        if key(&pl, &mut ui, k.code, k.modifiers) {
                            return Ok(());
                        }
                    }
                    Event::Mouse(m) => match m.kind {
                        MouseEventKind::Down(MouseButton::Left) | MouseEventKind::Drag(MouseButton::Left)
                            if ui.bar.width > 0
                                && m.row == ui.bar.y
                                && m.column >= ui.bar.x
                                && m.column < ui.bar.x + ui.bar.width =>
                        {
                            if let Some(d) = pl.info().duration {
                                pl.seek((m.column - ui.bar.x) as f64 / ui.bar.width as f64 * d);
                            }
                        }
                        MouseEventKind::Down(MouseButton::Left)
                            if ui.video.width > 0
                                && ui.video.height > 0
                                && m.column >= ui.video.x
                                && m.column < ui.video.x + ui.video.width
                                && m.row >= ui.video.y
                                && m.row < ui.video.y + ui.video.height =>
                        {
                            pl.toggle();
                        }
                        MouseEventKind::ScrollUp => {
                            let v = (pl.volume() + 0.05).min(2.0);
                            pl.set_volume(v);
                            ui.msg = Some((format!("volume {}%", (v * 100.0).round()), Instant::now()));
                        }
                        MouseEventKind::ScrollDown => {
                            let v = (pl.volume() - 0.05).max(0.0);
                            pl.set_volume(v);
                            ui.msg = Some((format!("volume {}%", (v * 100.0).round()), Instant::now()));
                        }
                        _ => {}
                    },
                    Event::Resize(_, _) => ui.cache.clear(),
                    _ => {}
                }
            }
        }
    })();
    ui.link = None;
    if ui.mcp_file_written {
        if let Some(p) = &a.mcp_file {
            let _ = std::fs::remove_file(p);
        }
    }
    let _ = ui.cache.clear_terminal_graphics(&mut std::io::stdout());
    let _ = ratatui::crossterm::execute!(std::io::stdout(), ratatui::crossterm::event::DisableMouseCapture);
    ratatui::restore();
    result
}

/// Handle a key; true means quit.
fn key(pl: &Arc<Player>, ui: &mut Ui, code: KeyCode, mods: KeyModifiers) -> bool {
    let say = |ui: &mut Ui, m: String| ui.msg = Some((m, Instant::now()));
    let vol = |pl: &Player| pl.status()["volume"].as_f64().unwrap_or(1.0) as f32;
    match code {
        KeyCode::Char('q') | KeyCode::Esc => return true,
        KeyCode::Char('c') if mods.contains(KeyModifiers::CONTROL) => return true,
        KeyCode::Char(' ') | KeyCode::Char('k') => pl.toggle(),
        KeyCode::Left => pl.seek_by(-5.0),
        KeyCode::Right => pl.seek_by(5.0),
        KeyCode::Char('j') => pl.seek_by(-10.0),
        KeyCode::Char('l') => pl.seek_by(10.0),
        KeyCode::Char(',') => {
            pl.pause();
            let fps = pl.info().video.as_ref().map(|v| v.fps).filter(|f| *f > 0.0).unwrap_or(24.0);
            pl.seek((pl.position() - 1.0 / fps).max(0.0));
        }
        KeyCode::Char('.') => {
            pl.pause();
            let fps = pl.info().video.as_ref().map(|v| v.fps).filter(|f| *f > 0.0).unwrap_or(24.0);
            pl.seek(pl.position() + 1.0 / fps);
        }
        KeyCode::Home => pl.seek(0.0),
        KeyCode::Up | KeyCode::Char('+') | KeyCode::Char('=') => {
            let v = (vol(pl) + 0.05).min(2.0);
            pl.set_volume(v);
            say(ui, format!("volume {}%", (v * 100.0).round()));
        }
        KeyCode::Down | KeyCode::Char('-') => {
            let v = (vol(pl) - 0.05).max(0.0);
            pl.set_volume(v);
            say(ui, format!("volume {}%", (v * 100.0).round()));
        }
        KeyCode::Char('m') => {
            let on = !pl.status()["muted"].as_bool().unwrap_or(false);
            pl.set_muted(on);
            say(ui, if on { "muted".into() } else { "unmuted".into() });
        }
        KeyCode::Char('r') => {
            let on = !pl.status()["looping"].as_bool().unwrap_or(false);
            pl.set_looping(on);
            say(ui, format!("repeat {}", if on { "on" } else { "off" }));
        }
        KeyCode::Char('v') => {
            ui.renderer = ui.renderer.next();
            ui.cache.clear();
            say(ui, format!("renderer {}", ui.renderer.name()));
        }
        KeyCode::Char('z') => {
            ui.cache.scale = ui.cache.scale.toggle();
            ui.cache.clear();
            say(ui, format!("scale {}", ui.cache.scale.name()));
        }
        KeyCode::Char('u') => ui.cycle_subtitles(pl),
        KeyCode::Char('M') => ui.toggle_mcp(pl),
        KeyCode::Char('y') => {
            if let Some(l) = &ui.link {
                ui.pending_osc52 = Some(serde_json::to_string_pretty(&l.mcp_config("ironav-play")).unwrap_or_default());
                say(ui, "copied MCP config via OSC 52".into());
            } else {
                ui.pending_osc52 = Some(serde_json::to_string_pretty(&pl.status()).unwrap_or_default());
                say(ui, "copied status JSON via OSC 52".into());
            }
        }
        KeyCode::Char('[') => {
            let r = (pl.playback_rate().abs() / 1.5).clamp(0.5, 4.0);
            let _ = pl.play_at_rate(if pl.playback_rate() < 0.0 { -r } else { r });
            say(ui, format!("rate {:.1}×", pl.playback_rate()));
        }
        KeyCode::Char(']') => {
            let r = (pl.playback_rate().abs() * 1.5).clamp(0.5, 4.0);
            let _ = pl.play_at_rate(if pl.playback_rate() < 0.0 { -r } else { r });
            say(ui, format!("rate {:.1}×", pl.playback_rate()));
        }
        KeyCode::Char('s') => {
            let name = format!("ironav-{}.png", pl.position() as u64);
            let m = match ironav_engine::policy::check_write(&name)
                .and_then(|()| pl.snapshot_png(None, None))
                .and_then(|(_, _, png)| std::fs::write(&name, png).map_err(Error::from))
            {
                Ok(()) => format!("saved {name}"),
                Err(e) => e.message,
            };
            say(ui, m);
        }
        KeyCode::Char(c @ '0'..='9') => {
            if let Some(d) = pl.info().duration {
                pl.seek(d * (c as u8 - b'0') as f64 / 10.0);
            }
        }
        _ => {}
    }
    false
}

fn draw(f: &mut Frame, pl: &Player, ui: &mut Ui) {
    let [video, info, bar, help] = Layout::vertical([Constraint::Min(1), Constraint::Length(1), Constraint::Length(1), Constraint::Length(1)]).areas(f.area());
    let st = pl.status();
    let state = pl.state();
    let pos = pl.position();

    ui.video = video;
    ui.pending_graphic = None;
    if pl.has_video() {
        if let Some(fr) = pl.frame() {
            ui.last_frame = Some(fr);
        }
        let sub_lines: Vec<String> = ui
            .subtitles
            .as_ref()
            .map(|tr| {
                let (cue, _) = tr.at(pos);
                cue.lines().map(str::to_string).collect()
            })
            .unwrap_or_default();
        let (video_canvas, sub_strip) = if ui.renderer.is_pixel_protocol() && !sub_lines.is_empty() && video.height >= 4 {
            let strip_h = sub_lines.len().min(2) as u16;
            let [vc, sc] = Layout::vertical([Constraint::Min(2), Constraint::Length(strip_h)]).areas(video);
            (vc, Some(sc))
        } else {
            (video, None)
        };
        if let Some(fr) = &ui.last_frame {
            ui.pending_graphic = draw_video(f, fr, &mut ui.cache, ui.renderer, video_canvas);
        }
        if let Some(sc) = sub_strip {
            let text: Vec<Line> = sub_lines
                .iter()
                .take(sc.height as usize)
                .map(|l| Line::from(Span::styled(format!(" {l} "), Style::new().fg(Color::Yellow).bg(Color::Black).add_modifier(Modifier::BOLD))).centered())
                .collect();
            f.render_widget(Paragraph::new(text).style(Style::new().bg(Color::Black)), sc);
        } else if !ui.renderer.is_pixel_protocol() && !sub_lines.is_empty() {
            let refs: Vec<&str> = sub_lines.iter().map(String::as_str).collect();
            draw_subtitle_overlay(f, &refs, video);
        }
    } else {
        draw_audio_visualizer(f, pl, &st, &mut ui.spectrum, video);
    }

    let dur = pl.info().duration;
    let icon = match state {
        State::Playing => "▶",
        State::Paused => "⏸",
        State::Buffering => "…",
        State::Ended => "■",
        State::Error => "✖",
    };
    let mut line = vec![
        Span::styled(format!(" {icon} "), Style::new().add_modifier(Modifier::BOLD)),
        Span::raw(format!("{} / {}", fmt_time(pos), dur.map_or("?".into(), fmt_time))),
        Span::raw(format!("  vol {}%{}", (st["volume"].as_f64().unwrap_or(1.0) * 100.0).round(), if st["muted"] == true { " (muted)" } else { "" })),
        Span::styled(
            if ui.cache.scale == VideoScale::Fill {
                format!("  [{}·fill]", ui.renderer.name())
            } else {
                format!("  [{}]", ui.renderer.name())
            },
            Style::new().fg(Color::Cyan),
        ),
    ];
    if let Some(l) = &ui.link {
        line.push(Span::styled(format!("  MCP :{}", l.port()), Style::new().fg(Color::Green).add_modifier(Modifier::BOLD)));
    }
    if !ui.sub_label.is_empty() {
        line.push(Span::styled(format!("  sub:{}", ui.sub_label), Style::new().fg(Color::Yellow)));
    }
    let rate = pl.playback_rate();
    if (rate - 1.0).abs() > 1e-3 {
        line.push(Span::styled(format!("  {rate:.1}×"), Style::new().fg(Color::Cyan)));
    }
    if let Some(v) = st["video"].as_object() {
        line.push(Span::raw(format!("   {} {}x{} via {}  {} dropped", v["codec"].as_str().unwrap_or(""), v["width"], v["height"], v["decoder"].as_str().unwrap_or(""), v["frames_skipped"])));
    }
    if st["looping"] == true {
        line.push(Span::raw("   repeat"));
    }
    if let Some((m, t)) = &ui.msg {
        if t.elapsed() < Duration::from_secs(2) {
            line.push(Span::styled(format!("   {m}"), Style::new().fg(Color::Yellow)));
        }
    }
    if let Some(e) = st["error"]["message"].as_str() {
        line.push(Span::styled(format!("   {e}"), Style::new().fg(Color::Red)));
    }
    f.render_widget(Paragraph::new(Line::from(line)), info);

    ui.bar = bar;
    let frac = dur.filter(|d| *d > 0.0).map_or(0.0, |d| (pos / d).clamp(0.0, 1.0));
    let filled = (frac * bar.width as f64).round() as usize;
    let track: String = (0..bar.width as usize).map(|i| if i < filled { '━' } else { '─' }).collect();
    f.render_widget(Paragraph::new(track).style(Style::new().fg(Color::Cyan)), bar);

    let warn = st["warnings"].as_array().and_then(|w| w.first()).and_then(Value::as_str).unwrap_or("");
    let text = if warn.is_empty() { " space play  ←/→ 5s  ,/. step  [/] rate  v render  z zoom  u sub  M mcp  y copy  s snap  q quit".to_string() } else { format!(" ! {warn}") };
    f.render_widget(Paragraph::new(text).style(Style::new().fg(Color::DarkGray)), help);
}

/// Parse `ironav play` arguments (after the word `play`).
pub fn parse(a: &mut crate::Args) -> Result<PlayArgs> {
    let mut opts = OpenOptions::default();
    if let Some(m) = a.flag(&["--audio"])? {
        opts.audio = match m.as_str() {
            "auto" => AudioMode::Auto,
            "silent" | "none" => AudioMode::Silent,
            "off" => AudioMode::Off,
            other => return Err(Error::new(ErrorCode::InvalidArgument, format!("unknown --audio '{other}'")).alternatives(["auto", "silent", "off"])),
        };
    }
    if let Some(h) = a.flag(&["--hwaccel"])? {
        opts.hwaccel = h;
    }
    let num = |name: &str, v: Option<String>| -> Result<Option<f64>> {
        v.map(|s| s.parse::<f64>().map_err(|_| Error::invalid_arg(format!("{name} must be a number, got '{s}'")))).transpose()
    };
    if let Some(s) = num("--start", a.flag(&["--start", "-ss"])?)? {
        opts.start = s;
    }
    if let Some(v) = num("--volume", a.flag(&["--volume"])?)? {
        opts.volume = v as f32;
    }
    opts.looping = a.switch(&["--loop"]);
    opts.autoplay = !a.switch(&["--paused"]);
    let renderer = match a.flag(&["--renderer"])? {
        Some(r) => VideoRenderer::parse(&r).ok_or_else(|| {
            Error::invalid_arg(format!("unknown --renderer '{r}'"))
                .alternatives(["auto", "half", "quadrant", "braille", "ascii", "sixel", "kitty", "iterm2"])
        })?,
        None => VideoRenderer::HalfBlock,
    };
    let scale = match a.flag(&["--scale", "--zoom"])? {
        Some(s) => VideoScale::parse(&s).ok_or_else(|| Error::invalid_arg(format!("unknown --scale '{s}'")).alternatives(["fit", "fill"]))?,
        None => VideoScale::Fit,
    };
    let subtitle = a.flag(&["--sub", "--subtitle"])?;
    let tui = if a.switch(&["--tui"]) { Some(true) } else if a.switch(&["--json"]) { Some(false) } else { None };
    let until_end = a.switch(&["--until-end"]);
    let mcp_file = a.flag(&["--mcp-file"])?.map(PathBuf::from);
    let enable_mcp = a.switch(&["--mcp"]) || mcp_file.is_some();
    let path = a.positional("file to play")?;
    if let Some(extra) = a.rest.first() {
        return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
    }
    Ok(PlayArgs { path, opts, renderer, scale, subtitle, tui, until_end, enable_mcp, mcp_file })
}

#[allow(dead_code)]
fn _png_is_used(w: u32, h: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    to_png(w, h, rgb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn y4m() -> String {
        let p = std::env::temp_dir().join(format!("ironav-tui-{}.y4m", std::process::id()));
        let mut f = b"YUV4MPEG2 W64 H48 F10:1 Ip C420jpeg\n".to_vec();
        for _ in 0..20 {
            f.extend(b"FRAME\n");
            f.extend(vec![81u8; 64 * 48]); // red-ish
            f.extend(vec![90u8; 32 * 24]);
            f.extend(vec![240u8; 32 * 24]);
        }
        std::fs::write(&p, f).unwrap();
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn the_screen_shows_the_picture_and_the_transport_line_and_keys_drive_the_player() {
        let opts = OpenOptions { audio: AudioMode::Off, autoplay: false, ..Default::default() };
        let pl = Arc::new(Player::open(&y4m(), &opts).unwrap());
        let mut term = Terminal::new(TestBackend::new(110, 14)).unwrap();
        let mut ui = Ui::default();
        let t = Instant::now();
        let screen = loop {
            term.draw(|f| draw(f, &pl, &mut ui)).unwrap();
            let b = term.backend().buffer().clone();
            if b.content().iter().any(|c| c.symbol() == "▀") || t.elapsed() > Duration::from_secs(5) {
                break b;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        let reds = screen.content().iter().filter(|c| c.symbol() == "▀" && matches!(c.fg, Color::Rgb(r, g, b) if r > 240 && g < 15 && b < 15)).count();
        assert!(reds > 100, "the red picture is drawn in true colour, got {reds} red cells");
        let text: String = screen.content().iter().map(|c| c.symbol()).collect();
        assert!(text.contains("0:00 / 0:02"), "{text}");
        assert!(text.contains("quit"), "the key help is visible");

        assert!(!key(&pl, &mut ui, KeyCode::Char(' '), KeyModifiers::NONE), "space does not quit");
        assert!(pl.status()["state"] != "paused", "space starts playback");
        assert!(!key(&pl, &mut ui, KeyCode::Char('.'), KeyModifiers::NONE), "dot steps one frame");
        assert!(!key(&pl, &mut ui, KeyCode::Char('v'), KeyModifiers::NONE), "v cycles video renderer");
        assert_eq!(ui.renderer, VideoRenderer::Quadrant);
        assert!(!key(&pl, &mut ui, KeyCode::Char('z'), KeyModifiers::NONE), "z toggles fit/fill scale");
        assert_eq!(ui.cache.scale, VideoScale::Fill);
        assert!(!key(&pl, &mut ui, KeyCode::Char('M'), KeyModifiers::NONE), "M toggles MCP attach");
        assert!(ui.link.is_some());
        assert!(!key(&pl, &mut ui, KeyCode::Char('y'), KeyModifiers::NONE), "y queues OSC 52 copy");
        let mut osc = Vec::new();
        ui.flush_osc52(&mut osc).unwrap();
        assert!(String::from_utf8(osc).unwrap().starts_with("\x1b]52;c;"));
        assert!(!key(&pl, &mut ui, KeyCode::Char('M'), KeyModifiers::NONE));
        assert!(ui.link.is_none());
        assert!(key(&pl, &mut ui, KeyCode::Char('q'), KeyModifiers::NONE), "q quits");

        // Verify `--json` shorthand parsing (`seek 5`, `rate 2`, `seek to=1.5`, bare `pause`, JSON object)
        assert_eq!(parse_json_line("seek 5").unwrap(), json!({ "cmd": "seek", "to": 5 }));
        assert_eq!(parse_json_line("rate 2.0").unwrap(), json!({ "cmd": "rate", "value": 2.0 }));
        assert_eq!(parse_json_line("seek to=1.5").unwrap(), json!({ "cmd": "seek", "to": 1.5 }));
        assert_eq!(parse_json_line("pause").unwrap(), json!({ "cmd": "pause" }));
        assert_eq!(parse_json_line(r#"{"cmd":"status"}"#).unwrap(), json!({ "cmd": "status" }));

        // Verify `--renderer`, `--scale`, `--sub`, and `--mcp` / `--mcp-file` CLI parsing and alternatives
        let mut ok_args = crate::Args {
            rest: vec![
                "--renderer".into(),
                "kitty".into(),
                "--scale".into(),
                "fill".into(),
                "--sub".into(),
                "caps.srt".into(),
                "--mcp".into(),
                "--mcp-file".into(),
                "play.json".into(),
                "clip.mp4".into(),
            ],
        };
        let parsed = parse(&mut ok_args).unwrap();
        assert_eq!(parsed.renderer, VideoRenderer::Kitty);
        assert_eq!(parsed.scale, VideoScale::Fill);
        assert_eq!(parsed.subtitle.as_deref(), Some("caps.srt"));
        assert!(parsed.enable_mcp);
        assert_eq!(parsed.mcp_file.as_deref(), Some(std::path::Path::new("play.json")));
        let mut bad_args = crate::Args { rest: vec!["--renderer".into(), "bogus".into(), "clip.mp4".into()] };
        assert!(parse(&mut bad_args).unwrap_err().alternatives.iter().any(|s| s == "iterm2"));
    }
}
