//! The player window: picture, transport bar, and an "Agent" panel showing the live status
//! JSON an agent would get from the same player.

use crate::audio_tools::AudioTools;
use crate::gpu;
use crate::picker::Picker;
use crate::player_style::{self, transport, Icon, Theme, CONTROL_SIZE, MENU_WIDTH, PANE_PADDING, PLAY_WIDTH, THEMES};
use crate::subtitles::Subtitles;
use crate::PlayerOptions;
use eframe::egui::{self, Color32, RichText};
use ironav_core::Error;
use ironav_engine::desktop::{Link, LinkEvent, CONNECTION_ENV};
use ironav_formats::FORMATS;
use ironav_player::{png_frame_with, rgb_frame_with, to_png, AudioMode, OpenOptions, Player, SeekMode, State, TimedFrame};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

const OPEN_MEDIA: egui::KeyboardShortcut = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::O);
const PLAYBACK_SPEEDS: &[f64] = &[0.5, 1.0, 1.5, 2.0, 4.0];
const SEEK_HEIGHT: f32 = 16.0;
/// While the seek bar is dragged, a keyframe seek is sent at most this often.
const SCRUB_EVERY: Duration = Duration::from_millis(40);

/// A file being opened on another thread, so the window stays alive meanwhile.
struct Opening {
    path: String,
    rx: Receiver<ironav_core::Result<Player>>,
}

enum ConsoleMsg {
    Progress(String),
    Done { tool: String, result: ironav_core::Result<serde_json::Value>, ms: u64 },
}

struct ConsoleJob {
    tool: String,
    cancel: Arc<AtomicBool>,
    status: String,
    rx: Receiver<ConsoleMsg>,
}

enum FilePurpose {
    Media,
    Subtitle(Weak<Player>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AgentTab {
    Status,
    Activity,
    Console,
}

pub struct PlayerApp {
    ctx: egui::Context,
    /// Pictures are shown by the GPU (planes uploaded, converted in a shader) when this is set and
    /// the picture's format allows; otherwise they are converted on the CPU into `tex`.
    gpu: bool,
    link: Option<Link>,
    mcp_file: Option<PathBuf>,
    mcp_file_written: bool,
    player: Option<Arc<Player>>,
    subtitles: Subtitles,
    /// The file being opened; the result arrives here and replaces `player`.
    opening: Option<Opening>,
    /// A newer selection superseding the open in flight. Options overwrite rather than queue.
    pending: Option<String>,
    open_hwaccel: Option<String>,
    open_volume: Option<f32>,
    open_looping: bool,
    initial_start: Option<f64>,
    initial_paused: bool,
    pending_subtitle: Option<PathBuf>,
    picker: Picker<FilePurpose>,
    snapshot: Option<Receiver<ironav_core::Result<String>>>,
    /// The picture last shown, kept so a seek does not flash black while the next one decodes.
    last: Option<Arc<TimedFrame>>,
    path: String,
    error: Option<Error>,
    tex: Option<egui::TextureHandle>,
    /// What the texture currently holds: frame identity and the size it was converted to.
    shown: Option<(usize, u32, u32)>,
    /// Position being dragged on the seek bar, as a fraction.
    scrub: Option<f32>,
    /// When and where the last keyframe seek of a drag was sent.
    scrub_sent: Option<(Instant, f32)>,
    show_agent: bool,
    agent_tab: AgentTab,
    console_input: String,
    console_output: String,
    console_raw_output: String,
    console_history: Vec<String>,
    console_hist_idx: Option<usize>,
    console_job: Option<ConsoleJob>,
    ab_loop: (Option<f64>, Option<f64>),
    local_events: Vec<LinkEvent>,
    show_audio_tools: bool,
    audio_tools: AudioTools,
    note: Option<(String, std::time::Instant)>,
    fullscreen: bool,
    plot_fullscreen: bool,
    theme: &'static Theme,
    theme_file: Option<PathBuf>,
    theme_changed: bool,
}

fn compact_media_blobs(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Array(arr) => serde_json::Value::Array(arr.iter().map(compact_media_blobs).collect()),
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, val) in map {
                if matches!(k.as_str(), "png_base64" | "jpeg_base64" | "wav_base64" | "mp4_base64") {
                    if let Some(s) = val.as_str().filter(|s| s.len() > 64) {
                        let approx = s.len() * 3 / 4;
                        out.insert(k.clone(), serde_json::json!(format!("<inline {k}, ~{} KiB — Copy copies full JSON>", approx.div_ceil(1024))));
                        continue;
                    }
                }
                out.insert(k.clone(), compact_media_blobs(val));
            }
            serde_json::Value::Object(out)
        }
        other => other.clone(),
    }
}

fn fmt_time(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

/// Parse one interactive player console line: a JSON object (`{"cmd":"seek","to":5}`),
/// `cmd key=value ...` (`seek to=5`, `rate value=2`), or a 1-arg shortcut (`seek 5`, `rate 2`).
fn parse_console_command(line: &str) -> ironav_core::Result<serde_json::Value> {
    let line = line.trim();
    if line.is_empty() {
        return Err(Error::invalid_arg("empty command"));
    }
    if line.starts_with('{') {
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| Error::invalid_arg(format!("invalid JSON: {e}")))?;
        if !v.is_object() {
            return Err(Error::invalid_arg("command JSON must be an object"));
        }
        return Ok(v);
    }
    let mut words = line.split_whitespace();
    let cmd = words.next().unwrap_or_default();
    let mut obj = serde_json::json!({ "cmd": cmd });
    let rest: Vec<&str> = words.collect();
    if rest.len() == 1 && !rest[0].contains('=') {
        let val = serde_json::from_str::<serde_json::Value>(rest[0]).unwrap_or_else(|_| serde_json::json!(rest[0]));
        let key = match cmd {
            "seek" => "to",
            "seek_by" => "delta",
            "rate" | "volume" => "value",
            "mute" | "loop" => "on",
            _ => return Err(Error::invalid_arg(format!("'{0}' is not key=value", rest[0]))),
        };
        obj[key] = val;
        return Ok(obj);
    }
    for w in rest {
        let Some((k, raw)) = w.split_once('=') else {
            return Err(Error::invalid_arg(format!("'{w}' is not key=value")));
        };
        obj[k] = serde_json::from_str::<serde_json::Value>(raw).unwrap_or_else(|_| serde_json::json!(raw));
    }
    Ok(obj)
}

impl PlayerApp {
    pub(crate) fn with_audio_gpu(mut self, enabled: bool) -> Self {
        self.audio_tools.enable_gpu(enabled);
        self
    }

    #[cfg(test)]
    pub fn new(initial: Option<String>, gpu: bool, ctx: egui::Context, theme_file: Option<PathBuf>) -> Self {
        Self::with_options(PlayerOptions { initial_file: initial, ..Default::default() }, gpu, ctx, theme_file)
    }

    pub fn with_options(opts: PlayerOptions, gpu: bool, ctx: egui::Context, theme_file: Option<PathBuf>) -> Self {
        let theme = player_style::load_theme(theme_file.as_deref());
        let audio_tools = AudioTools::new(theme_file.as_ref().map(|file| file.with_file_name("audio-visualizer")));
        player_style::install(&ctx, theme);
        let mut a = Self {
            ctx, gpu, last: None, link: None, mcp_file: opts.mcp_file.clone(), mcp_file_written: false, player: None, subtitles: Subtitles::default(),
            opening: None, pending: None,
            open_hwaccel: opts.hwaccel.clone(),
            open_volume: opts.volume,
            open_looping: opts.looping,
            initial_start: (opts.start > 0.0).then_some(opts.start),
            initial_paused: opts.paused,
            pending_subtitle: opts.subtitle.clone().map(PathBuf::from),
            picker: Picker::default(), snapshot: None, path: String::new(),
            error: None, tex: None, shown: None, scrub: None, scrub_sent: None,
            show_agent: opts.agent_view || opts.enable_mcp || opts.mcp_file.is_some(),
            agent_tab: AgentTab::Status,
            console_input: String::new(),
            console_output: String::new(),
            console_raw_output: String::new(),
            console_history: Vec::new(),
            console_hist_idx: None,
            console_job: None,
            ab_loop: (None, None),
            local_events: Vec::new(),
            show_audio_tools: false, audio_tools, note: None, fullscreen: false, plot_fullscreen: false,
            theme, theme_file, theme_changed: false,
        };
        if opts.enable_mcp || opts.mcp_file.is_some() {
            let wake_ctx = a.ctx.clone();
            match Link::start(Arc::new(move || wake_ctx.request_repaint())) {
                Ok(link) => {
                    let config = link.mcp_config("ironav-player");
                    if let Some(path) = a.mcp_file.clone() {
                        match write_private_mcp_file(&path, &config) {
                            Ok(()) => a.mcp_file_written = true,
                            Err(e) => a.say(format!("Could not write MCP file ({e})")),
                        }
                    }
                    if opts.print_mcp {
                        let handshake = serde_json::json!({
                            "ok": true,
                            "result": {
                                "mode": "player",
                                "mcp_attach": link.connection_value(),
                                "port": link.port(),
                                "env": CONNECTION_ENV,
                                "mcp_config": config,
                            }
                        });
                        println!("{handshake}");
                        let _ = std::io::stdout().flush();
                    }
                    a.link = Some(link);
                }
                Err(e) => a.say(format!("Could not enable MCP ({})", e.message)),
            }
        }
        if let Some(p) = opts.initial_file {
            a.open(&p);
        }
        a
    }

    fn open(&mut self, path: &str) {
        let path = path.to_owned();
        if self.opening.is_some() {
            self.pending = Some(path);
            return;
        }
        self.set_plot_fullscreen(false);
        let old = self.player.take();
        self.subtitles.clear();
        self.tex = None;
        self.shown = None;
        self.last = None;
        self.scrub = None;
        self.scrub_sent = None;
        self.ab_loop = (None, None);
        self.error = None;
        self.start_open(path, old);
    }

    fn start_open(&mut self, path: String, old: Option<Arc<Player>>) {
        let (tx, rx) = channel();
        let (p, ctx) = (path.clone(), self.ctx.clone());
        let mut open_opts = OpenOptions { audio: AudioMode::Auto, autoplay: false, ..Default::default() };
        if let Some(start) = self.initial_start.take() {
            open_opts.start = start;
        }
        if let Some(vol) = self.open_volume {
            open_opts.volume = vol;
        }
        open_opts.looping = self.open_looping;
        if let Some(hw) = &self.open_hwaccel {
            open_opts.hwaccel = hw.clone();
        }
        let detach = self.link.as_ref().map(Link::detach_player);
        let spawned = std::thread::Builder::new().name("ironav-open".into()).spawn(move || {
            if let Some(finish) = detach {
                finish();
            }
            // Joining the old decoder can wait on a disk or hardware. Finish it here before
            // opening the next one so they never compete for the same device.
            drop(old);
            let r = Player::open(&p, &open_opts);
            let _ = tx.send(r);
            ctx.request_repaint();
        });
        match spawned {
            Ok(_) => self.opening = Some(Opening { path, rx }),
            Err(e) => self.error = Some(Error::new(ironav_core::ErrorCode::Internal, format!("cannot start the open: {e}"))),
        }
    }

    /// Take the player the open thread has finished, if it has.
    fn finish_open(&mut self) {
        let Some(o) = &self.opening else { return };
        let r = match o.rx.try_recv() {
            Ok(r) => r,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err(Error::new(ironav_core::ErrorCode::Internal, "the open stopped without a result")),
        };
        let path = std::mem::take(&mut self.opening.as_mut().unwrap().path);
        self.opening = None;
        if let Some(next) = self.pending.take() {
            // A superseded result is never displayed. Dispose of its decoder on the worker.
            self.start_open(next, r.ok().map(Arc::new));
            return;
        }
        match r {
            Ok(p) => {
                // Repaint the moment a decoder thread queues a picture or fails, not on a timer.
                let ctx = self.ctx.clone();
                p.set_waker(Arc::new(move || ctx.request_repaint()));
                self.path = path;
                self.error = None;
                let p = Arc::new(p);
                self.audio_tools.attach(&p, self.show_audio_tools || !p.has_video());
                if !self.initial_paused {
                    p.play();
                }
                self.initial_paused = false;
                if let Some(sub) = self.pending_subtitle.take() {
                    if p.has_video() {
                        match ironav_engine::policy::check_read(&sub.display().to_string()) {
                            Ok(()) => self.subtitles.open_file(sub),
                            Err(e) => self.say(format!("Could not load subtitles ({})", e.message)),
                        }
                    }
                }
                if let Some(link) = &self.link {
                    link.set_player(Some(&p));
                }
                self.player = Some(p);
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn pick(&mut self) {
        let exts: Vec<&str> = FORMATS.iter().filter(|f| f.demux).flat_map(|f| f.extensions.iter().copied()).collect();
        let mut d = rfd::AsyncFileDialog::new().set_title("Open media").add_filter("Media files", &exts).add_filter("All files", &["*"]);
        if let Some(dir) = std::path::Path::new(&self.path).parent().filter(|d| !d.as_os_str().is_empty()) {
            d = d.set_directory(dir);
        }
        self.picker.open(FilePurpose::Media, d, &self.ctx);
    }

    fn say(&mut self, m: impl Into<String>) {
        self.note = Some((m.into(), std::time::Instant::now()));
    }

    fn run_console_command(&mut self) {
        let line = self.console_input.trim().to_string();
        if line.is_empty() {
            return;
        }
        if self.console_history.last().map(String::as_str) != Some(line.as_str()) {
            self.console_history.push(line.clone());
            if self.console_history.len() > 64 {
                self.console_history.remove(0);
            }
        }
        self.console_hist_idx = None;
        // `ab <start> <end>` / `ab off` configures A-B segment looping directly from the console.
        if let Some(rest) = line.strip_prefix("ab").filter(|r| r.is_empty() || r.starts_with(char::is_whitespace)) {
            let rest = rest.trim();
            if rest.is_empty() || matches!(rest, "off" | "clear" | "none") {
                self.ab_loop = (None, None);
                self.console_output = serde_json::to_string_pretty(&serde_json::json!({ "ok": true, "ab_loop": null })).unwrap_or_default();
                self.say("A–B loop cleared");
                return;
            }
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() == 2 {
                if let (Ok(a), Ok(b)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                    if a.is_finite() && b.is_finite() && a >= 0.0 && b > a {
                        self.ab_loop = (Some(a), Some(b));
                        self.console_output = serde_json::to_string_pretty(&serde_json::json!({ "ok": true, "a": a, "b": b })).unwrap_or_default();
                        self.say(format!("A–B loop: {}–{}", fmt_time(a), fmt_time(b)));
                        return;
                    }
                }
            }
            self.console_output = serde_json::to_string_pretty(&serde_json::json!({
                "ok": false,
                "error": { "code": "invalid-argument", "message": "usage: ab <start_s> <end_s> | ab off" }
            }))
            .unwrap_or_default();
            return;
        }
        // `!tool [JSON|key=value]` invokes any engine tool asynchronously so video playback never stalls.
        if let Some(rest) = line.strip_prefix('!') {
            if self.console_job.is_some() {
                self.say("A console tool is already running (click Cancel first)");
                return;
            }
            let rest = rest.trim();
            let (name, args_str) = rest.split_once(char::is_whitespace).map_or((rest, ""), |(n, a)| (n, a.trim()));
            let args = if args_str.is_empty() {
                let (t_start, t_end) = match self.ab_loop {
                    (Some(a), Some(b)) if b > a => (a, b),
                    _ => {
                        let pos = self.player.as_deref().map(Player::position).unwrap_or(0.0);
                        let dur = self.player.as_deref().and_then(|p| p.info().duration);
                        let end = dur.map_or(pos + 2.0, |d| (pos + 2.0).min(d).max(pos + 0.1));
                        (pos, end)
                    }
                };
                Ok(match name {
                    "probe" => serde_json::json!({ "path": self.path }),
                    "analyze" => serde_json::json!({ "input": self.path, "level": "digest" }),
                    "chunk" => serde_json::json!({ "input": self.path, "mode": "scene" }),
                    "chunk_media" => serde_json::json!({ "input": self.path, "t": t_start, "t_end": t_end, "frames": 4 }),
                    _ => serde_json::json!({}),
                })
            } else if args_str.starts_with('{') {
                serde_json::from_str::<serde_json::Value>(args_str)
                    .map_err(|e| Error::invalid_arg(format!("invalid JSON arguments: {e}")))
            } else {
                let mut map = serde_json::Map::new();
                let mut err = None;
                for tok in args_str.split_whitespace() {
                    if let Some((k, raw)) = tok.split_once('=') {
                        let val = serde_json::from_str::<serde_json::Value>(raw)
                            .unwrap_or_else(|_| serde_json::json!(raw));
                        map.insert(k.to_string(), val);
                    } else {
                        err = Some(Error::invalid_arg(format!("'{tok}' is not JSON or key=value")));
                        break;
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(serde_json::Value::Object(map)),
                }
            };
            match args {
                Err(e) => {
                    self.console_output = serde_json::to_string_pretty(&serde_json::json!({ "ok": false, "error": e })).unwrap_or_default();
                    if self.local_events.len() >= 64 {
                        self.local_events.remove(0);
                    }
                    self.local_events.push(LinkEvent {
                        ts: ironav_engine::live::now_iso(),
                        tool: name.to_string(),
                        detail: "tool".into(),
                        ok: false,
                        ms: 0,
                        error: Some(e.message),
                    });
                }
                Ok(v) => {
                    let (tx, rx) = channel();
                    let cancel = Arc::new(AtomicBool::new(false));
                    let tool_name = name.to_string();
                    let (bg_tool, bg_cancel, ctx) = (tool_name.clone(), Arc::clone(&cancel), self.ctx.clone());
                    let spawned = std::thread::Builder::new().name("ironav-console-tool".into()).spawn(move || {
                        let t0 = Instant::now();
                        let report = |done: f64, total: Option<f64>, msg: &str| {
                            let text = match total {
                                Some(t) if t > 0.0 => format!("{:.0}% · {msg}", (done / t * 100.0).clamp(0.0, 100.0)),
                                _ => msg.to_string(),
                            };
                            let _ = tx.send(ConsoleMsg::Progress(text));
                            ctx.request_repaint();
                        };
                        let engine_ctx = ironav_engine::Ctx { progress: Some(&report), cancel: Some(&bg_cancel) };
                        let result = ironav_engine::call_tool_with(&bg_tool, &v, &engine_ctx);
                        let _ = tx.send(ConsoleMsg::Done { tool: bg_tool, result, ms: t0.elapsed().as_millis() as u64 });
                        ctx.request_repaint();
                    });
                    match spawned {
                        Ok(_) => {
                            self.console_job = Some(ConsoleJob { tool: tool_name, cancel, status: "running…".into(), rx });
                        }
                        Err(e) => {
                            self.console_output = serde_json::to_string_pretty(&serde_json::json!({
                                "ok": false,
                                "error": { "code": "internal", "message": format!("cannot start tool: {e}") }
                            }))
                            .unwrap_or_default();
                        }
                    }
                }
            }
            self.ctx.request_repaint();
            return;
        }
        let Some(player) = &self.player else {
            self.console_output = serde_json::to_string_pretty(&serde_json::json!({
                "ok": false,
                "error": { "code": "not-found", "message": "No media is open in the player." }
            }))
            .unwrap_or_default();
            return;
        };
        let t0 = Instant::now();
        let req = parse_console_command(&line);
        let detail = req
            .as_ref()
            .ok()
            .and_then(|v| v.get("cmd").and_then(|c| c.as_str()))
            .unwrap_or(&line)
            .to_string();
        let res = req.and_then(|v| player.command(&v));
        let ms = t0.elapsed().as_millis() as u64;
        let (ok, error) = match &res {
            Ok(v) => {
                self.console_raw_output = serde_json::to_string_pretty(v).unwrap_or_default();
                self.console_output = serde_json::to_string_pretty(&compact_media_blobs(v)).unwrap_or_default();
                (true, None)
            }
            Err(e) => {
                let err_json = serde_json::to_string_pretty(&serde_json::json!({ "ok": false, "error": e })).unwrap_or_default();
                self.console_raw_output = err_json.clone();
                self.console_output = err_json;
                (false, Some(e.message.clone()))
            }
        };
        if self.local_events.len() >= 64 {
            self.local_events.remove(0);
        }
        self.local_events.push(LinkEvent {
            ts: ironav_engine::live::now_iso(),
            tool: "console".into(),
            detail,
            ok,
            ms,
            error,
        });
        self.ctx.request_repaint();
    }

    fn agent_connection(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            player_style::raised_controls(ui, self.theme);
            let mcp_info = self.link.as_ref().map(|l| (l.call_count(), l.mcp_config("ironav-player")));
            if let Some((calls, config)) = mcp_info {
                if ui.button("Copy MCP config").on_hover_text("Copy ready-to-paste MCP server configuration for this player").clicked() {
                    ui.ctx().copy_text(serde_json::to_string_pretty(&config).unwrap_or_default());
                    self.say("Copied MCP configuration");
                }
                if ui.button("Disable MCP").clicked() {
                    self.link = None;
                    self.cleanup_mcp_file();
                } else {
                    ui.weak(format!("{calls} call{}", if calls == 1 { "" } else { "s" }));
                }
            } else if ui.button("Enable MCP").on_hover_text("Let a local MCP client inspect and control this player").clicked() {
                let ctx = self.ctx.clone();
                match Link::start(Arc::new(move || ctx.request_repaint())) {
                    Ok(link) => {
                        link.set_player(self.player.as_ref());
                        if let Some(path) = self.mcp_file.clone() {
                            if write_private_mcp_file(&path, &link.mcp_config("ironav-player")).is_ok() {
                                self.mcp_file_written = true;
                            }
                        }
                        self.link = Some(link);
                    }
                    Err(e) => self.say(format!("Could not enable MCP ({})", e.message)),
                }
            }
            ui.separator();
            ui.selectable_value(&mut self.agent_tab, AgentTab::Status, "Status");
            ui.selectable_value(&mut self.agent_tab, AgentTab::Activity, "Activity");
            ui.selectable_value(&mut self.agent_tab, AgentTab::Console, "Console");
        });
    }

    fn snapshot(&mut self) {
        let Some(p) = &self.player else { return };
        if self.snapshot.is_some() {
            return;
        }
        if !p.has_video() {
            self.say("This file has no video");
            return;
        }
        let Some(frame) = self.last.clone().or_else(|| p.frame()) else {
            self.say("No video frame is available yet");
            return;
        };
        let path = std::path::PathBuf::from(&self.path);
        let (send, result) = channel();
        let ctx = self.ctx.clone();
        let spawned = std::thread::Builder::new().name("ironav-snapshot".into()).spawn(move || {
            let saved = (|| -> ironav_core::Result<String> {
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
                let name = format!("{stem}-{}s.png", frame.time as u64);
                let target = path.with_file_name(name);
                ironav_engine::policy::check_write(&target.display().to_string())?;
                std::fs::write(&target, png_frame_with(&frame.frame, frame.color, frame.hdr, None, None)?.2)?;
                Ok(format!("Saved {}", target.display()))
            })();
            let _ = send.send(saved);
            ctx.request_repaint();
        });
        match spawned {
            Ok(_) => self.snapshot = Some(result),
            Err(e) => self.say(format!("Could not start the snapshot ({e})")),
        }
    }

    fn finish_snapshot(&mut self) {
        let Some(result) = &self.snapshot else { return };
        let note = match result.try_recv() {
            Ok(Ok(note)) => note,
            Ok(Err(e)) => format!("Could not save the snapshot ({})", e.message),
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => "The snapshot stopped before it was saved".into(),
        };
        self.snapshot = None;
        self.say(note);
    }

    fn finish_console_tool(&mut self) {
        let mut finished = None;
        if let Some(job) = &mut self.console_job {
            loop {
                match job.rx.try_recv() {
                    Ok(ConsoleMsg::Progress(msg)) => job.status = msg,
                    Ok(ConsoleMsg::Done { tool, result, ms }) => {
                        finished = Some((tool, result, ms));
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        finished = Some((
                            job.tool.clone(),
                            Err(Error::new(ironav_core::ErrorCode::Internal, "console tool stopped unexpectedly")),
                            0,
                        ));
                        break;
                    }
                }
            }
        }
        if let Some((tool, result, ms)) = finished {
            self.console_job = None;
            let (ok, error) = match &result {
                Ok(v) => {
                    self.console_raw_output = serde_json::to_string_pretty(v).unwrap_or_default();
                    self.console_output = serde_json::to_string_pretty(&compact_media_blobs(v)).unwrap_or_default();
                    (true, None)
                }
                Err(e) => {
                    let err_json = serde_json::to_string_pretty(&serde_json::json!({ "ok": false, "error": e })).unwrap_or_default();
                    self.console_raw_output = err_json.clone();
                    self.console_output = err_json;
                    (false, Some(e.message.clone()))
                }
            };
            if self.local_events.len() >= 64 {
                self.local_events.remove(0);
            }
            self.local_events.push(LinkEvent {
                ts: ironav_engine::live::now_iso(),
                tool,
                detail: "tool".into(),
                ok,
                ms,
                error,
            });
            self.ctx.request_repaint();
        }
    }

    fn toggle_fullscreen(&mut self) {
        self.fullscreen = !self.fullscreen;
        self.ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
    }

    fn set_plot_fullscreen(&mut self, fullscreen: bool) {
        if fullscreen == self.plot_fullscreen {
            return;
        }
        let player = self.player.as_deref().filter(|p| p.has_audio());
        if fullscreen && player.is_none() {
            return;
        }
        self.plot_fullscreen = fullscreen;
        if let Some(player) = player {
            self.audio_tools.set_visible(player, fullscreen || self.show_audio_tools || !player.has_video());
        }
        self.ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(fullscreen || self.fullscreen));
    }

    fn toggle_agent_view(&mut self) {
        self.show_agent = !self.show_agent;
        self.ctx.request_repaint();
    }

    fn set_color_theme(&mut self, theme: &'static Theme) {
        self.theme_changed |= self.theme.name != theme.name;
        self.theme = theme;
        player_style::install(&self.ctx, theme);
        self.ctx.request_repaint();
    }

    fn keys(&mut self, ctx: &egui::Context) {
        if self.picker.busy() || egui::Popup::is_any_open(ctx) {
            return;
        }
        if self.plot_fullscreen && ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            self.set_plot_fullscreen(false);
            return;
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        if ctx.input(|input| input.key_pressed(egui::Key::F)) {
            if self.plot_fullscreen {
                self.set_plot_fullscreen(false);
            } else {
                self.toggle_fullscreen();
            }
        }
        let Some(p) = &self.player else { return };
        let (toggle, left, right, up, down, mute, snap, home, repeat, step_back, step_fwd, ab_a, ab_b, ab_c) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::ArrowUp),
                i.key_pressed(egui::Key::ArrowDown),
                i.key_pressed(egui::Key::M),
                i.key_pressed(egui::Key::S),
                i.key_pressed(egui::Key::Home),
                i.key_pressed(egui::Key::R),
                i.key_pressed(egui::Key::Comma),
                i.key_pressed(egui::Key::Period),
                i.key_pressed(egui::Key::A),
                i.key_pressed(egui::Key::B),
                i.key_pressed(egui::Key::C),
            )
        });
        let vol = p.volume();
        let pos = p.position();
        if toggle {
            p.toggle();
        }
        if left {
            p.seek_by(-5.0);
        }
        if right {
            p.seek_by(5.0);
        }
        if step_back || step_fwd {
            let step = p.info().video.as_ref().map(|v| v.fps).filter(|f| *f > 0.0).map_or(1.0 / 30.0, |f| 1.0 / f);
            p.pause();
            p.seek_by(if step_fwd { step } else { -step });
        }
        if home {
            p.seek(0.0);
        }
        if up {
            p.set_volume((vol + 0.05).min(2.0));
        }
        if down {
            p.set_volume((vol - 0.05).max(0.0));
        }
        if mute {
            p.set_muted(!p.muted());
        }
        if repeat {
            p.set_looping(!p.looping());
        }
        if snap {
            self.snapshot();
        }
        if ab_a {
            self.ab_loop.0 = Some(pos);
            if self.ab_loop.1.is_some_and(|b| b <= pos) {
                self.ab_loop.1 = None;
            }
            self.say(format!("A–B loop start: {}", fmt_time(pos)));
        }
        if ab_b {
            match self.ab_loop.0 {
                Some(a) if pos > a + 0.05 => {
                    self.ab_loop.1 = Some(pos);
                    self.say(format!("A–B loop: {}–{}", fmt_time(a), fmt_time(pos)));
                }
                Some(_) => self.say("B point must be after A"),
                None => self.say("Set A point first (press A)"),
            }
        }
        if ab_c && (self.ab_loop.0.is_some() || self.ab_loop.1.is_some()) {
            self.ab_loop = (None, None);
            self.say("A–B loop cleared");
        }
    }

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        let frame = player_style::bar_frame(ui);
        let height = frame.total_margin().sum().y + ui.spacing().interact_size.y;
        let config = egui::containers::menu::MenuConfig::new().style(player_style::menu_style);
        let menu = egui::MenuBar::new().style(player_style::menu_style).config(config);
        egui::Panel::top("bar").exact_size(height).resizable(false).frame(frame).show(ui, |ui| {
            menu.ui(ui, |ui| {
                let can_snapshot = self.snapshot.is_none() && self.player.as_deref().is_some_and(Player::has_video);
                ui.menu_button("File", |ui| {
                    ui.set_min_width(MENU_WIDTH);
                    let shortcut = ui.ctx().format_shortcut(&OPEN_MEDIA);
                    let open = egui::Button::new("Open…").shortcut_text(shortcut);
                    if ui.add_enabled(!self.picker.busy(), open).clicked() {
                        ui.close();
                        self.pick();
                    }

                    let snapshot = egui::Button::new("Save snapshot").shortcut_text("S");
                    if ui.add_enabled(can_snapshot, snapshot).clicked() {
                        ui.close();
                        self.snapshot();
                    }
                });
                let view_label = if self.link.is_some() { "View (MCP on)" } else { "View" };
                ui.menu_button(view_label, |ui| {
                    ui.set_min_width(MENU_WIDTH);
                    if ui.add(egui::Button::selectable(self.fullscreen, "Fullscreen").shortcut_text("F")).clicked() {
                        ui.close();
                        self.toggle_fullscreen();
                    }
                    if ui.add(egui::Button::selectable(self.show_agent, "Agent view")).clicked() {
                        ui.close();
                        self.toggle_agent_view();
                    }
                    let video_with_audio = self.player.as_deref().filter(|p| p.has_video() && p.has_audio());
                    let audio_tools = egui::Button::selectable(self.show_audio_tools, "Audio tools");
                    if ui.add_enabled(video_with_audio.is_some(), audio_tools).clicked() {
                        self.show_audio_tools = !self.show_audio_tools;
                        if let Some(player) = video_with_audio {
                            self.audio_tools.set_visible(player, self.show_audio_tools);
                        }
                        ui.close();
                    }
                    let has_audio = self.player.as_deref().is_some_and(Player::has_audio);
                    if ui.add_enabled(has_audio, egui::Button::new("Full screen audio plot")).clicked() {
                        ui.close();
                        self.set_plot_fullscreen(true);
                    }
                    ui.menu_button("Theme", |ui| {
                        ui.set_min_width(MENU_WIDTH);
                        let height = (ui.ctx().content_rect().height() * 0.58).clamp(100.0, 460.0);
                        egui::ScrollArea::vertical().max_height(height).show(ui, |ui| {
                            for theme in THEMES {
                                if ui.add(egui::Button::selectable(self.theme.name == theme.name, theme.name)).clicked() {
                                    self.set_color_theme(theme);
                                    ui.close();
                                }
                            }
                        });
                    });
                });
                if let Some(p) = self.player.as_ref().filter(|p| p.has_video()) {
                    if let Some(dialog) = self.subtitles.menu(ui, p, !self.picker.busy()) {
                        self.picker.open(FilePurpose::Subtitle(Arc::downgrade(p)), dialog, ui.ctx());
                    }
                } else {
                    ui.add_enabled(false, egui::Button::new("Subtitles"));
                }

                ui.add_space(8.0);
                ui.scope(|ui| {
                    ui.spacing_mut().button_padding.x = 8.0;
                    player_style::raised_controls(ui, self.theme);
                    if ui.add_enabled(!self.picker.busy(), egui::Button::new("Open…")).clicked() {
                        self.pick();
                    }
                    if ui.add_enabled(can_snapshot, egui::Button::new("Snapshot")).clicked() {
                        self.snapshot();
                    }
                    if ui.add(egui::Button::selectable(self.show_agent, "Agent view")).clicked() {
                        self.toggle_agent_view();
                    }
                });

                let note = self.note.as_ref().filter(|(_, t)| t.elapsed() < Duration::from_secs(4)).map(|(message, _)| (message.as_str(), message.as_str()));
                let file_name = std::path::Path::new(&self.path).file_name().and_then(|name| name.to_str());
                let detail = note.or_else(|| self.subtitles.notice()).or_else(|| file_name.map(|name| (name, name)));
                if let Some((text, tooltip)) = detail {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(egui::Label::new(RichText::new(text).weak()).truncate()).on_hover_text(tooltip);
                    });
                }
            });
        });
    }

    /// CPU fallback: bring the texture up to date with the picture that should be on screen.
    fn update_texture(&mut self, ctx: &egui::Context, f: &TimedFrame, key_id: usize, avail: egui::Vec2) {
        let ppp = ctx.pixels_per_point();
        let (mw, mh) = ((avail.x * ppp).max(2.0) as u32, (avail.y * ppp).max(2.0) as u32);
        let key = (key_id, mw, mh);
        if self.shown == Some(key) {
            return;
        }
        let img = picture(f, mw, mh);
        match &mut self.tex {
            Some(t) => t.set(img, egui::TextureOptions::LINEAR),
            None => self.tex = Some(ctx.load_texture("video", img, egui::TextureOptions::LINEAR)),
        }
        self.shown = Some(key);
    }

    fn set_playback_rate(&mut self, rate: f64) {
        if let Some(player) = &self.player {
            if let Err(error) = player.play_at_rate(rate) {
                self.say(error.message);
            }
        }
    }

    fn playback_shortcuts(&mut self, ctx: &egui::Context) {
        if self.player.is_none() || self.picker.busy() || ctx.egui_wants_keyboard_input() || egui::Popup::is_any_open(ctx) {
            return;
        }
        let keys = ctx.input_mut(|input| {
            let mut keys = Vec::new();
            input.events.retain(|event| {
                if let egui::Event::Key { key, pressed: true, repeat, modifiers, .. } = event {
                    if *modifiers == egui::Modifiers::NONE && matches!(key, egui::Key::J | egui::Key::K | egui::Key::L) {
                        if !repeat {
                            keys.push(*key);
                        }
                        return false;
                    }
                }
                true
            });
            keys
        });
        if !keys.is_empty() {
            ctx.request_repaint();
        }
        for key in keys {
            let Some(player) = &self.player else { return };
            let direction = match key {
                egui::Key::J if player.has_video() => -1.0,
                egui::Key::L => 1.0,
                egui::Key::K => {
                    player.pause();
                    continue;
                }
                _ => continue,
            };
            let rate = player.playback_rate();
            let speed = if rate * direction < 0.0 {
                1.0
            } else if matches!(player.state(), State::Paused | State::Ended) {
                rate.abs()
            } else {
                PLAYBACK_SPEEDS.iter().copied().find(|&speed| speed > rate.abs()).unwrap_or(rate.abs())
            };
            self.set_playback_rate(speed * direction);
        }
    }

    fn agent_panel(&mut self, ui: &mut egui::Ui) {
        let frame = player_style::bar_frame(ui);
        let status = self.player.as_deref().map(Player::status);
        // Keep the status to a compact scrollable row when space is needed by the plot and transport.
        let status_height = (ui.available_height() - 256.0).clamp(24.0, 160.0);
        let show_body = status.is_some() || self.agent_tab != AgentTab::Status;
        let mut height = frame.total_margin().sum().y + ui.spacing().interact_size.y;
        if show_body {
            height += ui.spacing().item_spacing.y + status_height;
        }
        egui::Panel::bottom("agent").exact_size(height).resizable(false).frame(frame).show(ui, |ui| {
            self.agent_connection(ui);
            if !show_body {
                return;
            }
            ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
            match self.agent_tab {
                AgentTab::Status => {
                    if let Some(status) = &status {
                        let mut json = serde_json::to_string_pretty(status).unwrap_or_default();
                        let mut copied = false;
                        egui::ScrollArea::vertical().min_scrolled_height(0.0).show(ui, |ui| {
                            if status_height >= 48.0 && ui.small_button("Copy Status JSON").clicked() {
                                ui.ctx().copy_text(json.clone());
                                copied = true;
                            }
                            ui.add(egui::TextEdit::multiline(&mut json).code_editor().desired_width(f32::INFINITY).interactive(false));
                        });
                        if copied {
                            self.say("Copied player status JSON");
                        }
                    }
                }
                AgentTab::Activity => {
                    let mut events = self.link.as_ref().map(Link::recent_events).unwrap_or_default();
                    events.extend(self.local_events.iter().cloned());
                    events.sort_by(|a, b| b.ts.cmp(&a.ts));
                    let mut copied = false;
                    let mut cleared = false;
                    egui::ScrollArea::vertical().min_scrolled_height(0.0).show(ui, |ui| {
                        if events.is_empty() {
                            ui.weak("No MCP or console commands yet. Enable MCP or run a command in the Console tab.");
                        } else {
                            ui.horizontal(|ui| {
                                if ui.small_button("Copy JSON").clicked() {
                                    let log: Vec<serde_json::Value> = events
                                        .iter()
                                        .map(|e| serde_json::json!({ "ts": e.ts, "tool": e.tool, "detail": e.detail, "ok": e.ok, "ms": e.ms, "error": e.error }))
                                        .collect();
                                    ui.ctx().copy_text(serde_json::to_string_pretty(&log).unwrap_or_default());
                                    copied = true;
                                }
                                if !self.local_events.is_empty() && ui.small_button("Clear Local").clicked() {
                                    cleared = true;
                                }
                            });
                            for ev in &events {
                                let status_txt = if ev.ok { "ok" } else { "err" };
                                let detail = if ev.detail.is_empty() { String::new() } else { format!(" ({})", ev.detail) };
                                let err = ev.error.as_deref().map(|e| format!(" — {e}")).unwrap_or_default();
                                let line = format!("{}  {}{detail}  [{status_txt} · {} ms]{err}", ev.ts, ev.tool, ev.ms);
                                ui.add(egui::Label::new(RichText::new(line).monospace().small()).truncate());
                            }
                        }
                    });
                    if copied {
                        self.say("Copied activity log JSON");
                    }
                    if cleared {
                        self.local_events.clear();
                    }
                }
                AgentTab::Console => {
                    let mut submit = false;
                    let mut quick: Option<&str> = None;
                    let mut cancel_job = false;
                    let busy = self.console_job.is_some();
                    ui.horizontal_wrapped(|ui| {
                        for label in ["status", "snapshot", "!probe", "!analyze", "!chunk", "!chunk_media"] {
                            if ui.add_enabled(!busy || !label.starts_with('!'), egui::Button::new(label).small()).clicked() {
                                quick = Some(label);
                            }
                        }
                        if let Some(job) = &self.console_job {
                            if ui.small_button("Cancel").clicked() {
                                cancel_job = true;
                            }
                            ui.weak(format!("!{}: {}", job.tool, job.status));
                        }
                    });
                    if cancel_job {
                        if let Some(job) = &self.console_job {
                            job.cancel.store(true, Ordering::Relaxed);
                            self.say(format!("Cancelling !{}…", job.tool));
                        }
                    }
                    if let Some(cmd) = quick {
                        self.console_input = cmd.into();
                        submit = true;
                    }
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.console_input)
                                .code_editor()
                                .hint_text("seek to=5 | rate 2 | ab 1 4 | !probe | !chunk_media (↑/↓ history)")
                                .desired_width((ui.available_width() - 96.0).max(80.0)),
                        );
                        if resp.has_focus() && !self.console_history.is_empty() {
                            let (up, down) = ui.input(|i| (i.key_pressed(egui::Key::ArrowUp), i.key_pressed(egui::Key::ArrowDown)));
                            if up {
                                let next = match self.console_hist_idx {
                                    None => self.console_history.len() - 1,
                                    Some(i) => i.saturating_sub(1),
                                };
                                self.console_hist_idx = Some(next);
                                self.console_input = self.console_history[next].clone();
                            } else if down {
                                if let Some(i) = self.console_hist_idx {
                                    if i + 1 < self.console_history.len() {
                                        self.console_hist_idx = Some(i + 1);
                                        self.console_input = self.console_history[i + 1].clone();
                                    } else {
                                        self.console_hist_idx = None;
                                        self.console_input.clear();
                                    }
                                }
                            }
                        }
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                            submit = true;
                        }
                        if ui.button("Run").clicked() {
                            submit = true;
                        }
                        if !self.console_output.is_empty() && ui.small_button("Copy").clicked() {
                            let full = if self.console_raw_output.is_empty() {
                                self.console_output.clone()
                            } else {
                                self.console_raw_output.clone()
                            };
                            ui.ctx().copy_text(full);
                            self.say("Copied console output");
                        }
                    });
                    if submit {
                        self.run_console_command();
                    }
                    if !self.console_output.is_empty() {
                        let mut out = self.console_output.clone();
                        egui::ScrollArea::vertical().min_scrolled_height(0.0).show(ui, |ui| {
                            ui.add(egui::TextEdit::multiline(&mut out).code_editor().desired_width(f32::INFINITY).interactive(false));
                        });
                    }
                }
            }
        });
    }

    fn transport_panel(&self, ui: &egui::Ui) -> egui::Panel {
        let frame = player_style::bar_frame(ui);
        let spacing = ui.spacing();
        let height = if self.player.is_some() {
            let timeline_height = SEEK_HEIGHT.max(spacing.interact_size.y);
            frame.total_margin().sum().y + timeline_height + spacing.item_spacing.y + CONTROL_SIZE
        } else {
            0.0
        };
        egui::Panel::bottom("transport").exact_size(height).resizable(false).frame(frame)
    }

    fn audio_dock(&mut self, ui: &mut egui::Ui) {
        let Some(player) = self.player.as_deref().filter(|p| self.show_audio_tools && p.has_video() && p.has_audio()) else { return };
        let theme = self.theme;
        let frame = egui::Frame::new().fill(theme.surface).inner_margin(egui::Margin::same(PANE_PADDING));
        // Even a dock widened on a larger window leaves room for the picture after a resize.
        let max_width = (ui.available_width() - 190.0).clamp(270.0, 430.0);
        let expand = egui::Panel::right("video audio tools").default_size(314.0).size_range(270.0..=max_width)
            .frame(frame).show(ui, |ui| self.audio_tools.show(ui, player, theme, true));
        if expand.inner {
            self.set_plot_fullscreen(true);
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let Some(p) = &self.player else { return };
        let theme = self.theme;
        let (pos, dur, state) = (p.position(), p.info().duration, p.state());
        let rate = p.playback_rate();

        let shown = self.scrub.zip(dur).map_or(pos, |(f, d)| f as f64 * d);
        let time = format!("{} / {}", fmt_time(shown), dur.map_or("?".into(), fmt_time));
        ui.horizontal(|ui| {
            ui.add(egui::Label::new(RichText::new(time).monospace()).truncate());
            if state == State::Buffering {
                ui.add(egui::Label::new(RichText::new("Buffering…").small().weak()).truncate());
            }

            let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), SEEK_HEIGHT), egui::Sense::click_and_drag());
            let track = egui::Rect::from_center_size(rect.center(), egui::vec2((rect.width() - 10.0).max(1.0), 4.0));
            let frac_at = |x: f32| ((x - track.left()) / track.width()).clamp(0.0, 1.0);
            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            if let Some(pt) = resp.interact_pointer_pos() {
                if resp.dragged() || resp.clicked() {
                    self.scrub = Some(frac_at(pt.x));
                }
            }
            // Throttle drag previews, then seek to the exact position on release.
            if resp.dragged() {
                if let (Some(f), Some(d)) = (self.scrub, dur) {
                    let due = self.scrub_sent.is_none_or(|(t, last)| last != f && t.elapsed() >= SCRUB_EVERY);
                    if due {
                        let mode = if rate < 0.0 { SeekMode::Accurate } else { SeekMode::Keyframe };
                        p.seek_mode(f as f64 * d, mode);
                        self.scrub_sent = Some((Instant::now(), f));
                    }
                }
            }
            if (resp.drag_stopped() || resp.clicked()) && self.scrub.is_some() {
                if let (Some(f), Some(d)) = (self.scrub.take(), dur) {
                    p.seek(f as f64 * d);
                }
                self.scrub_sent = None;
            }
            let shown_frac = self.scrub.map(f64::from).or_else(|| dur.filter(|d| *d > 0.0).map(|d| (pos / d).clamp(0.0, 1.0))).unwrap_or(0.0) as f32;
            let painter = ui.painter();
            painter.rect_filled(track, 2.0, ui.visuals().widgets.inactive.bg_fill);
            if let Some(d) = dur.filter(|d| *d > 0.0) {
                let ab_col = Color32::from_rgb(63, 185, 80);
                if let (Some(a), Some(b)) = self.ab_loop {
                    let xa = track.left() + track.width() * (a / d).clamp(0.0, 1.0) as f32;
                    let xb = track.left() + track.width() * (b / d).clamp(0.0, 1.0) as f32;
                    painter.rect_filled(egui::Rect::from_min_max(egui::pos2(xa, track.top() - 1.0), egui::pos2(xb.max(xa + 2.0), track.bottom() + 1.0)), 2.0, ab_col);
                } else if let Some(a) = self.ab_loop.0 {
                    let xa = track.left() + track.width() * (a / d).clamp(0.0, 1.0) as f32;
                    painter.rect_filled(egui::Rect::from_min_max(egui::pos2(xa - 1.0, track.top() - 2.0), egui::pos2(xa + 1.0, track.bottom() + 2.0)), 1.0, ab_col);
                }
            }
            let playhead = track.left() + track.width() * shown_frac;
            if shown_frac > 0.0 {
                painter.rect_filled(egui::Rect::from_min_max(track.min, egui::pos2(playhead, track.bottom())), 2.0, theme.accent);
            }
            if resp.hovered() || resp.dragged() || resp.has_focus() {
                painter.circle_filled(egui::pos2(playhead, track.center().y), 5.0, theme.accent);
            }
        });

        let gap = ui.spacing().item_spacing.x;
        let middle = PLAY_WIDTH + 2.0 * (CONTROL_SIZE + gap);
        let side = ((ui.available_width() - middle - 2.0 * gap) / 2.0).max(0.0);
        let side_group = egui::vec2(side, CONTROL_SIZE);
        let middle_group = egui::vec2(middle, CONTROL_SIZE);
        let left_to_right = egui::Layout::left_to_right(egui::Align::Center);
        let mut selected_rate = None;
        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(side_group, left_to_right, |ui| {
                ui.set_min_size(side_group);
                ui.spacing_mut().item_spacing.x = 4.0;
                player_style::raised_controls(ui, theme);
                for direction in [-1.0, 1.0] {
                    let reverse = direction < 0.0;
                    let multiplier = (rate * direction > 0.0).then_some(rate.abs());
                    ui.add_enabled_ui(!reverse || p.has_video(), |ui| {
                        let response = player_style::speed_button(ui, theme, reverse, multiplier);
                        egui::Popup::menu(&response).show(|ui| {
                            for &speed in PLAYBACK_SPEEDS {
                                let signed_rate = speed * direction;
                                let item = egui::Button::selectable(rate == signed_rate, format!("{speed}×"));
                                if ui.add(item).clicked() {
                                    selected_rate = Some(signed_rate);
                                    ui.close();
                                }
                            }
                        });
                    });
                }
            });
            ui.allocate_ui_with_layout(middle_group, left_to_right, |ui| {
                ui.set_min_size(middle_group);
                player_style::raised_controls(ui, theme);
                if transport(ui, theme, Icon::Back, "Back 10 seconds").clicked() {
                    p.seek_by(-10.0);
                }
                let (icon, label) = match state {
                    State::Playing => (Icon::Pause, "Pause (K)"),
                    State::Ended => (Icon::Replay, "Replay"),
                    _ => (Icon::Play, "Play"),
                };
                if transport(ui, theme, icon, label).clicked() {
                    p.toggle();
                }
                if transport(ui, theme, Icon::Forward, "Forward 10 seconds").clicked() {
                    p.seek_by(10.0);
                }
            });
            let right_to_left = egui::Layout::right_to_left(egui::Align::Center);
            ui.allocate_ui_with_layout(side_group, right_to_left, |ui| {
                ui.set_min_size(side_group);
                player_style::raised_controls(ui, theme);
                let repeat_width = 54.0;
                let spacing = ui.spacing_mut();
                spacing.button_padding.x = 6.0;
                spacing.item_spacing.x = 4.0;
                // Reserve room for the editable percentage as well as Mute and Repeat.
                spacing.slider_width = (side - CONTROL_SIZE - repeat_width - 44.0 - 3.0 * spacing.item_spacing.x).clamp(32.0, 82.0);
                let enabled = p.looping();
                let repeat = egui::Button::selectable(enabled, "Repeat").min_size(egui::vec2(repeat_width, CONTROL_SIZE));
                if ui.add(repeat).clicked() {
                    p.set_looping(!enabled);
                }
                let mut vol = p.volume() * 100.0;
                let slider = ui.add(egui::Slider::new(&mut vol, 0.0..=200.0).suffix("%").integer().show_value(true));
                slider.widget_info(|| egui::WidgetInfo::slider(slider.enabled(), f64::from(vol), "Volume"));
                if slider.changed() {
                    p.set_volume(vol / 100.0);
                }
                slider.on_hover_text("Volume");
                let muted = p.muted();
                if transport(ui, theme, Icon::Speaker { muted }, if muted { "Unmute" } else { "Mute" }).clicked() {
                    p.set_muted(!muted);
                }
            });
        });
        if let Some(rate) = selected_rate {
            self.set_playback_rate(rate);
        }
    }
}

/// Convert a decoded frame for display, fitted into `max_w` x `max_h` device pixels.
fn picture(f: &TimedFrame, max_w: u32, max_h: u32) -> egui::ColorImage {
    let (w, h, rgb) = rgb_frame_with(&f.frame, f.color, f.hdr, Some(max_w), Some(max_h));
    egui::ColorImage::from_rgb([w as usize, h as usize], &rgb)
}

impl Drop for PlayerApp {
    fn drop(&mut self) {
        self.cleanup_mcp_file();
        if self.theme_changed {
            if let Some(file) = &self.theme_file {
                // Save once at shutdown, outside the playback and paint paths.
                let _ = player_style::save_preference(file, self.theme.name);
            }
        }
    }
}

impl eframe::App for PlayerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if !self.picker.busy() && ctx.input_mut(|input| input.consume_shortcut(&OPEN_MEDIA)) {
            self.pick();
        }
        if let Some(p) = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf())) {
            let is_sub = p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "srt" | "vtt" | "ass" | "ssa" | "sup"));
            if is_sub && self.player.as_deref().is_some_and(Player::has_video) {
                self.subtitles.open_file(p);
            } else {
                self.open(&p.display().to_string());
            }
        }
        if let Some((purpose, path)) = self.picker.poll() {
            match purpose {
                FilePurpose::Media => self.open(&path.display().to_string()),
                FilePurpose::Subtitle(player) if self.player.as_ref().is_some_and(|p| Arc::as_ptr(p) == player.as_ptr()) => self.subtitles.open_file(path),
                FilePurpose::Subtitle(_) => {}
            }
        }
        self.finish_open();
        self.finish_snapshot();
        self.finish_console_tool();
        if let (Some(p), (Some(a), Some(b))) = (&self.player, self.ab_loop) {
            if b > a && p.state() == State::Playing && p.position() >= b {
                p.seek(a);
            }
        }
        self.keys(&ctx);
        if let Some(player) = self.player.as_deref().filter(|_| self.plot_fullscreen) {
            // Advance the same playback clock and release stale video frames while the plot fills the window.
            if let Some(frame) = player.frame() {
                self.last = Some(frame);
            }
            let frame = egui::Frame::new().fill(self.theme.background).inner_margin(egui::Margin::same(PANE_PADDING));
            let exit = egui::CentralPanel::default().frame(frame).show(ui, |ui| {
                self.audio_tools.show_fullscreen(ui, player, self.theme)
            });
            if exit.inner {
                self.set_plot_fullscreen(false);
            }
            self.playback_shortcuts(&ctx);
            self.schedule_repaint(&ctx, None);
            return;
        }
        self.subtitles.update(&ctx);

        self.menu_bar(ui);
        if self.show_agent {
            self.agent_panel(ui);
        }
        if self.player.is_some() {
            self.transport_panel(ui).show(ui, |ui| self.controls(ui));
        }

        // Let menus and text fields claim focus before handling the letter keys.
        self.playback_shortcuts(&ctx);

        self.audio_dock(ui);

        let mut next_subtitle = None;
        let theme = self.theme;
        let frame = if self.player.as_deref().is_some_and(Player::has_video) {
            egui::Frame::new().fill(Color32::BLACK)
        } else {
            egui::Frame::new().fill(theme.background).inner_margin(egui::Margin::same(PANE_PADDING))
        };
        let expand = egui::CentralPanel::default().frame(frame).show(ui, |ui| {
            let mut expand = false;
            let avail = ui.available_size();
            let full = ui.max_rect();
            let fresh = self.player.as_deref().and_then(Player::frame);
            let is_fresh = fresh.is_some();
            if is_fresh {
                self.last.clone_from(&fresh);
            }
            let mut picture_rect = None;
            if let Some(f) = fresh.or_else(|| self.last.clone()) {
                if self.gpu && gpu::supported(&f.frame) {
                    // The planes go to the GPU as they are; the shader converts and scales.
                    let size = egui::vec2(f.frame.width as f32, f.frame.height as f32);
                    let rect = egui::Rect::from_center_size(full.center(), size * (avail.x / size.x).min(avail.y / size.y));
                    ui.painter().add(gpu::VideoCallback::shape(rect, f));
                    self.tex = None;
                    self.shown = None;
                    picture_rect = Some(rect);
                } else {
                    self.update_texture(&ctx, &f, Arc::as_ptr(&f) as usize, avail);
                    if let Some(t) = &self.tex {
                        let sz = t.size_vec2();
                        let scale = (avail.x / sz.x).min(avail.y / sz.y);
                        let rect = egui::Rect::from_center_size(full.center(), sz * scale);
                        ui.painter().image(t.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                        picture_rect = Some(rect);
                    }
                }
            }
            if let Some(rect) = picture_rect {
                if let Some(p) = self.player.as_ref().filter(|_| is_fresh) {
                    next_subtitle = self.subtitles.paint(ui, rect, p.position());
                }
            } else if let Some(p) = &self.player {
                if !p.has_video() && p.has_audio() {
                    expand = self.audio_tools.show(ui, p, theme, false);
                }
            } else if let Some(o) = &self.opening {
                let path = self.pending.as_deref().unwrap_or(&o.path);
                let name = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                ui.centered_and_justified(|ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space((avail.y / 2.0 - 30.0).max(0.0));
                        ui.add(egui::Spinner::new().size(28.0).color(theme.accent));
                        ui.label(RichText::new(format!("Opening {name}…")).weak().size(16.0));
                    });
                });
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label(RichText::new("Drop a file here or choose File → Open…").weak().size(18.0));
                });
            }
            if let Some(e) = &self.error {
                ui.painter().text(full.center_bottom() - egui::vec2(0.0, 24.0), egui::Align2::CENTER_BOTTOM, format!("{} — {}", e.message, e.hint.clone().unwrap_or_default()), egui::FontId::proportional(14.0), theme.danger);
            }
            if let Some(p) = &self.player {
                if let Some(e) = p.error() {
                    ui.painter().text(full.center_bottom() - egui::vec2(0.0, 24.0), egui::Align2::CENTER_BOTTOM, e.message, egui::FontId::proportional(14.0), theme.danger);
                }
            }
            expand
        });
        if expand.inner {
            self.set_plot_fullscreen(true);
        }

        self.schedule_repaint(&ctx, next_subtitle);
    }
}

impl PlayerApp {
    /// Ask for the next repaint only when something will have changed by then: the next picture
    /// is due, the clock text and seek bar need a tick, or a message expires. A paused player, an
    /// ended one and an empty window ask for nothing and stay idle until input or a decoder
    /// thread wakes them.
    fn schedule_repaint(&self, ctx: &egui::Context, next_subtitle: Option<f64>) {
        let mut wait: Option<Duration> = None;
        let mut soonest = |d: Duration| wait = Some(wait.map_or(d, |w| w.min(d)));
        if let Some(p) = &self.player {
            match p.state() {
                State::Playing => {
                    let audio_tools = p.has_audio() && (self.plot_fullscreen || self.show_audio_tools || !p.has_video());
                    soonest(if audio_tools { self.audio_tools.repaint_interval() } else { Duration::from_millis(50) });
                    if let Some(due) = p.next_frame_due() {
                        soonest(Duration::from_secs_f64(due).max(Duration::from_millis(1)));
                    }
                    let rate = p.playback_rate();
                    if let Some(t) = next_subtitle.filter(|_| rate > 0.0) {
                        let due = ((t - p.position()) / rate).clamp(0.001, 0.05);
                        soonest(Duration::from_secs_f64(due));
                    }
                }
                State::Buffering => soonest(Duration::from_millis(50)),
                State::Ended if p.looping() => soonest(Duration::from_millis(50)),
                _ => {}
            }
        }
        if self.opening.is_some() || self.snapshot.is_some() || self.console_job.is_some() {
            soonest(Duration::from_millis(50));
        }
        if let Some((_, t)) = &self.note {
            if let Some(left) = Duration::from_secs(4).checked_sub(t.elapsed()) {
                soonest(left + Duration::from_millis(20));
            }
        }
        if let Some(w) = wait {
            ctx.request_repaint_after(w);
        }
    }
    fn cleanup_mcp_file(&mut self) {
        if self.mcp_file_written {
            if let Some(path) = &self.mcp_file {
                let _ = std::fs::remove_file(path);
            }
            self.mcp_file_written = false;
        }
    }
}

fn write_private_mcp_file(path: &std::path::Path, config: &serde_json::Value) -> std::io::Result<()> {
    let text = serde_json::to_string_pretty(config).map_err(std::io::Error::other)?;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(text.as_bytes())
}

#[allow(dead_code)]
fn _uses(w: u32, h: u32, rgb: &[u8]) -> ironav_core::Result<Vec<u8>> {
    to_png(w, h, rgb)
}

#[cfg(test)]
mod tests;
