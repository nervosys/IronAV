//! Stateful, headless-testable core of the agentic-first IronAV Rust TUI.

use crate::tui::video::{
    draw_audio_visualizer, draw_subtitle_overlay, draw_video, PendingGraphic, VideoCache, VideoRenderer, VideoScale,
};
use ironav_core::{Error, Result};
use ironav_engine::desktop::{mcp_server_config, Link, LinkEvent, CONNECTION_ENV};
use ironav_engine::{call_tool_with, ontology, tools, Ctx, Job, Latency, OpusMode, OpusSignal, ProResProfile};
use ironav_ontology::Kind;
use ironav_player::{base64, OpenOptions, Player, SpectrumFrame, State, SubtitleTrack, TimedFrame};
use ratatui::crossterm::event::{KeyCode, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph, Tabs, Wrap};
use ratatui::Frame;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

const SPEEDS: &[f64] = &[0.5, 1.0, 1.5, 2.0, 4.0];
const MAX_ACTIVITY: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tab {
    #[default]
    Player,
    Analyze,
    Live,
    Tools,
    Convert,
    Ontology,
    Agent,
}

impl Tab {
    pub const ALL: [Self; 7] = [Self::Player, Self::Analyze, Self::Live, Self::Tools, Self::Convert, Self::Ontology, Self::Agent];

    pub fn index(self) -> usize {
        match self {
            Self::Player => 0,
            Self::Analyze => 1,
            Self::Live => 2,
            Self::Tools => 3,
            Self::Convert => 4,
            Self::Ontology => 5,
            Self::Agent => 6,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Player => "1:Player",
            Self::Analyze => "2:Analyze",
            Self::Live => "3:Live",
            Self::Tools => "4:Tools",
            Self::Convert => "5:Convert",
            Self::Ontology => "6:Ontology",
            Self::Agent => "7:Agent",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "player" | "play" => Some(Self::Player),
            "analyze" | "analysis" => Some(Self::Analyze),
            "live" | "watch" | "stream" => Some(Self::Live),
            "tools" | "tool" => Some(Self::Tools),
            "convert" | "job" => Some(Self::Convert),
            "ontology" | "onto" => Some(Self::Ontology),
            "agent" | "mcp" => Some(Self::Agent),
            _ => None,
        }
    }

    pub fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputMode {
    Normal,
    Command,
    LiveSource,
    ToolSearch,
    ToolArgs,
    ConvertJob,
    OntologySearch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BgKind {
    Analyze,
    Tool,
    ConvertPlan,
    ConvertRun,
    CommandTool,
}

enum BgMsg {
    Progress { id: u64, text: String },
    Done { id: u64, kind: BgKind, tool: String, result: Result<Value>, ms: u64 },
}

#[derive(Clone, Debug)]
struct FileEntry {
    name: String,
    path: PathBuf,
    is_dir: bool,
    is_media: bool,
}

#[derive(Default)]
struct FilePicker {
    open: bool,
    dir: PathBuf,
    entries: Vec<FileEntry>,
    selected: usize,
    media_only: bool,
}

#[derive(Clone, Debug)]
pub struct TimelineItem {
    pub time: f64,
    pub label: String,
    pub detail: String,
}

pub struct TuiConfig {
    pub file: Option<String>,
    /// Optional multi-file playlist (`ironav tui a.mp4 b.mp4 ...`).
    pub playlist: Vec<String>,
    /// Optional declarative Job JSON file to load into `5:Convert` (and open its input if present).
    pub job_file: Option<String>,
    /// Optional external subtitle file (`.srt`, `.vtt`, `.ass`, `.ssa`, `.sup`) to load on startup.
    pub subtitle: Option<String>,
    pub open_opts: OpenOptions,
    pub renderer: VideoRenderer,
    pub scale: VideoScale,
    pub initial_tab: Tab,
    pub enable_mcp: bool,
    /// Optional path where the live MCP attach JSON config is written while MCP is active (removed on exit).
    pub mcp_file: Option<PathBuf>,
    pub show_agent_dock: bool,
}

impl Default for TuiConfig {
    fn default() -> Self {
        Self {
            file: None,
            playlist: Vec::new(),
            job_file: None,
            subtitle: None,
            open_opts: OpenOptions::default(),
            renderer: VideoRenderer::HalfBlock,
            scale: VideoScale::Fit,
            initial_tab: Tab::Player,
            enable_mcp: false,
            mcp_file: None,
            show_agent_dock: true,
        }
    }
}

pub struct TuiApp {
    pub tab: Tab,
    pub input_mode: InputMode,
    pub renderer: VideoRenderer,
    pub show_agent_dock: bool,
    pub dock_raw_json: bool,
    pub show_stats: bool,
    pub show_audio_dock: bool,
    open_opts: OpenOptions,
    player: Option<Arc<Player>>,
    last_frame: Option<Arc<TimedFrame>>,
    video_cache: VideoCache,
    pending_graphic: Option<PendingGraphic>,
    pending_osc52: Option<String>,
    subtitles: Option<SubtitleTrack>,
    sub_track_idx: Option<usize>,
    sub_label: String,
    spectrum: Vec<SpectrumFrame>,
    pub active_path: Option<String>,
    pub playlist: Vec<String>,
    pub playlist_idx: usize,
    /// The playing item was removed from the playlist: `playlist_idx` names the item that takes its turn next.
    pub playlist_detached: bool,
    pub ab_loop: (Option<f64>, Option<f64>),
    link: Option<Link>,
    mcp_file: Option<PathBuf>,
    mcp_file_written: bool,
    header_tabs_rect: Rect,
    header_badge_rect: Rect,
    video_rect: Rect,
    bar_rect: Rect,
    analyze_list_rect: Rect,
    tools_list_rect: Rect,
    onto_list_rect: Rect,
    picker_list_rect: Rect,
    /// First visible row of each list as last drawn: ratatui scrolls them to keep the selection in view.
    picker_list_offset: usize,
    playlist_list_offset: usize,
    analyze_list_offset: usize,
    tools_list_offset: usize,
    onto_list_offset: usize,
    toast: Option<(String, Instant)>,

    // Command bar
    pub command_input: String,
    pub command_output: Option<String>,
    command_output_raw: Option<String>,
    pub show_command_output: bool,
    command_output_scroll: u16,
    command_history: Vec<String>,
    command_hist_idx: Option<usize>,

    // Background worker channel
    tx: Sender<BgMsg>,
    rx: Receiver<BgMsg>,
    bg_running: Option<(u64, String, Arc<AtomicBool>, String)>,
    next_bg_id: u64,

    // Analyze tab
    pub analyze_items: Vec<TimelineItem>,
    pub analyze_selected: usize,
    pub analyze_json: String,
    pub analyze_show_json: bool,
    pub analyze_scroll: u16,

    // Live stream tab (`3:Live`)
    pub live_source: String,
    pub live_session: Option<String>,
    pub live_after: u64,
    pub live_status: String,
    pub live_recording: Option<String>,
    pub live_events: VecDeque<String>,
    pub live_scroll: u16,
    live_frame: Option<Arc<TimedFrame>>,
    last_live_poll: Instant,

    // Tools tab
    pub tool_filter: String,
    pub tool_read_only: bool,
    pub tool_selected: usize,
    pub tool_args: String,
    pub tool_show_schema: bool,
    pub tool_output: String,
    tool_output_raw: String,
    pub tool_scroll: u16,

    // Convert tab
    pub convert_job: String,
    pub convert_output: String,
    pub convert_scroll: u16,
    convert_preset_idx: usize,

    // Ontology tab
    pub onto_query: String,
    pub onto_kind_idx: usize, // 0 = all, 1..=Kind::ALL.len()
    pub onto_results: Vec<(String, String, bool)>,
    pub onto_selected: usize,
    pub onto_detail: String,
    pub onto_scroll: u16,

    // Agent / MCP activity
    pub local_events: VecDeque<LinkEvent>,
    pub agent_scroll: u16,

    // Policy-aware modal file picker (`o`), playlist modal (`P`), and `?` cheatsheet overlay
    picker: FilePicker,
    pub show_playlist: bool,
    playlist_cursor: usize,
    playlist_list_rect: Rect,
    pub show_help: bool,
}

impl TuiApp {
    pub fn new(cfg: TuiConfig) -> Result<Self> {
        let (tx, rx) = channel();
        let mut app = Self {
            tab: cfg.initial_tab,
            input_mode: InputMode::Normal,
            renderer: cfg.renderer,
            show_agent_dock: cfg.show_agent_dock,
            dock_raw_json: false,
            show_stats: false,
            show_audio_dock: false,
            open_opts: cfg.open_opts,
            player: None,
            last_frame: None,
            video_cache: VideoCache::with_scale(cfg.scale),
            pending_graphic: None,
            pending_osc52: None,
            subtitles: None,
            sub_track_idx: None,
            sub_label: String::new(),
            spectrum: Vec::new(),
            active_path: None,
            playlist: Vec::new(),
            playlist_idx: 0,
            playlist_detached: false,
            ab_loop: (None, None),
            link: None,
            mcp_file: cfg.mcp_file,
            mcp_file_written: false,
            header_tabs_rect: Rect::default(),
            header_badge_rect: Rect::default(),
            video_rect: Rect::default(),
            bar_rect: Rect::default(),
            analyze_list_rect: Rect::default(),
            tools_list_rect: Rect::default(),
            onto_list_rect: Rect::default(),
            picker_list_rect: Rect::default(),
            picker_list_offset: 0,
            playlist_list_offset: 0,
            analyze_list_offset: 0,
            tools_list_offset: 0,
            onto_list_offset: 0,
            toast: None,
            command_input: String::new(),
            command_output: None,
            command_output_raw: None,
            show_command_output: false,
            command_output_scroll: 0,
            command_history: Vec::new(),
            command_hist_idx: None,
            tx,
            rx,
            bg_running: None,
            next_bg_id: 1,
            analyze_items: Vec::new(),
            analyze_selected: 0,
            analyze_json: String::new(),
            analyze_show_json: false,
            analyze_scroll: 0,
            live_source: String::new(),
            live_session: None,
            live_after: 0,
            live_status: String::new(),
            live_recording: None,
            live_events: VecDeque::new(),
            live_scroll: 0,
            live_frame: None,
            last_live_poll: Instant::now(),
            tool_filter: String::new(),
            tool_read_only: false,
            tool_selected: 0,
            tool_args: "{}".into(),
            tool_show_schema: false,
            tool_output: String::new(),
            tool_output_raw: String::new(),
            tool_scroll: 0,
            convert_job: serde_json::to_string_pretty(&Job::default()).unwrap_or_default(),
            convert_output: String::new(),
            convert_scroll: 0,
            convert_preset_idx: 0,
            onto_query: String::new(),
            onto_kind_idx: 0,
            onto_results: Vec::new(),
            onto_selected: 0,
            onto_detail: String::new(),
            onto_scroll: 0,
            local_events: VecDeque::new(),
            agent_scroll: 0,
            picker: FilePicker::default(),
            show_playlist: false,
            playlist_cursor: 0,
            playlist_list_rect: Rect::default(),
            show_help: false,
        };
        app.refresh_ontology();
        if let Some(job_path) = cfg.job_file {
            app.load_job_file(&job_path)?;
        }
        let mut raw_playlist = cfg.playlist;
        if let Some(first) = cfg.file {
            if raw_playlist.first().is_none_or(|p| p != &first) {
                raw_playlist.insert(0, first);
            }
        }
        let mut playlist = Vec::new();
        let mut browse_dir: Option<PathBuf> = None;
        for entry in raw_playlist {
            if !is_live_source(&entry) && Path::new(&entry).is_dir() {
                ironav_engine::policy::check_read(&entry)?;
                let mut found = Vec::new();
                if let Ok(rd) = std::fs::read_dir(&entry) {
                    for e in rd.flatten() {
                        let p = e.path();
                        if p.is_file() && is_media_ext(&p) {
                            found.push(p.display().to_string());
                        }
                    }
                }
                found.sort_by_key(|s| s.to_lowercase());
                if found.is_empty() && browse_dir.is_none() {
                    browse_dir = Some(PathBuf::from(&entry));
                } else {
                    playlist.extend(found);
                }
            } else if let Some(items) = expand_playlist_file(&entry)? {
                playlist.extend(items);
            } else {
                playlist.push(entry);
            }
        }
        app.playlist = playlist;
        if let Some(path) = app.playlist.first().cloned() {
            if is_live_source(&path) || cfg.initial_tab == Tab::Live {
                app.start_live_stream(&path);
                app.tab = Tab::Live;
                app.reseed_tool_args();
            } else {
                app.open_media(&path)?;
            }
        } else {
            app.reseed_tool_args();
            if let Some(dir) = browse_dir {
                app.open_file_picker(Some(&dir));
            }
        }
        if let Some(sub) = cfg.subtitle {
            app.load_subtitle_file(&sub)?;
        }
        if cfg.enable_mcp {
            app.enable_mcp()?;
        }
        Ok(app)
    }

    pub fn load_job_file(&mut self, path: &str) -> Result<()> {
        ironav_engine::policy::check_read(path)?;
        let text = std::fs::read_to_string(path)?;
        let job: Job = Job::from_json_text(&text)
            .map_err(|e| Error::invalid_arg(format!("invalid job file '{path}': {e}")))?;
        let input = job.input.clone();
        self.convert_job = serde_json::to_string_pretty(&job)?;
        if !input.is_empty() && self.active_path.is_none() {
            if is_live_source(&input) {
                self.live_source = input;
            } else {
                let _ = self.open_media(&input);
                // Keep the loaded job JSON intact instead of letting open_media reset it.
                self.convert_job = serde_json::to_string_pretty(&job)?;
            }
        }
        self.say(format!("loaded job {path}"));
        Ok(())
    }

    pub fn save_job_file(&mut self, path: &str) -> Result<()> {
        ironav_engine::policy::check_write(path)?;
        let job: Job = serde_json::from_str(&self.convert_job)
            .map_err(|e| Error::invalid_arg(format!("invalid Job JSON: {e}")))?;
        let text = serde_json::to_string_pretty(&job)?;
        std::fs::write(path, text)?;
        self.say(format!("saved job {path}"));
        Ok(())
    }

    #[cfg(test)]
    pub fn video_scale(&self) -> VideoScale {
        self.video_cache.scale
    }

    pub fn open_playlist_modal(&mut self) {
        if self.playlist.is_empty() {
            self.say("playlist is empty (open files with `o` or pass multiple paths/a directory)");
            return;
        }
        self.playlist_cursor = self.playlist_idx.min(self.playlist.len().saturating_sub(1));
        self.show_playlist = true;
        self.video_cache.clear();
    }

    fn handle_playlist_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Esc | KeyCode::Char('P' | 'q') => {
                self.show_playlist = false;
                self.video_cache.clear();
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.playlist_cursor = self.playlist_cursor.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.playlist_cursor + 1 < self.playlist.len() {
                    self.playlist_cursor += 1;
                }
            }
            KeyCode::Char('d') | KeyCode::Delete => {
                if self.playlist_cursor < self.playlist.len() {
                    let removed = self.playlist.remove(self.playlist_cursor);
                    if self.playlist.is_empty() {
                        self.playlist_idx = 0;
                        self.playlist_cursor = 0;
                        self.show_playlist = false;
                    } else {
                        if self.playlist_cursor < self.playlist_idx {
                            self.playlist_idx -= 1;
                        } else if self.playlist_cursor == self.playlist_idx && !self.playlist_detached {
                            // What plays now is no longer listed; the item after it inherits its slot and plays next.
                            self.playlist_detached = true;
                        }
                        if self.playlist_idx >= self.playlist.len() {
                            self.playlist_idx = self.playlist.len() - 1;
                        }
                        if self.playlist_cursor >= self.playlist.len() {
                            self.playlist_cursor = self.playlist.len() - 1;
                        }
                    }
                    self.say(format!("removed from playlist: {removed}"));
                }
            }
            KeyCode::Enter => {
                let idx = self.playlist_cursor;
                self.show_playlist = false;
                self.video_cache.clear();
                self.open_playlist_index(idx);
            }
            _ => {}
        }
    }

    pub fn on_resize(&mut self) {
        self.video_cache.clear();
    }

    /// Save the current `1:Player` or `3:Live` video frame as a PNG, enforcing write policy.
    pub fn save_snapshot(&mut self, custom_path: Option<&str>) -> Result<String> {
        if self.tab == Tab::Live {
            let fr = self.live_frame.as_ref().ok_or_else(|| Error::invalid_arg("no live video frame available yet"))?;
            let path = custom_path
                .map(str::to_string)
                .unwrap_or_else(|| format!("ironav-live-snapshot-{}.png", fr.time as u64));
            ironav_engine::policy::check_write(&path)?;
            let (_, _, png) = ironav_player::png_frame_with(&fr.frame, fr.color, fr.hdr, None, None)?;
            std::fs::write(&path, png)?;
            self.say(format!("saved {path}"));
            return Ok(path);
        }
        let pl = self.player.as_ref().ok_or_else(|| Error::invalid_arg("no media open to snapshot"))?;
        let path = custom_path
            .map(str::to_string)
            .unwrap_or_else(|| format!("ironav-{}.png", pl.position() as u64));
        ironav_engine::policy::check_write(&path)?;
        let (_, _, png) = pl.snapshot_png(None, None)?;
        std::fs::write(&path, png)?;
        self.say(format!("saved {path}"));
        Ok(path)
    }

    pub fn jump_timeline_marker(&mut self, forward: bool) {
        let Some(pl) = self.player.clone() else { return };
        if self.analyze_items.is_empty() {
            self.say("no analysis markers yet (run 2:Analyze -> [d]/[e]/[c])");
            return;
        }
        let pos = pl.position();
        let mut order: Vec<(usize, f64)> = self.analyze_items.iter().enumerate().map(|(i, it)| (i, it.time)).collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let chosen = if forward {
            order.iter().position(|(_, t)| *t > pos + 0.25)
        } else {
            order.iter().rposition(|(_, t)| *t < pos - 0.25)
        };
        let Some(ord_idx) = chosen else {
            self.say(if forward { "at last analysis marker" } else { "at first analysis marker" });
            return;
        };
        let (orig_idx, time) = order[ord_idx];
        pl.seek(time);
        self.analyze_selected = orig_idx;
        let label = self.analyze_items[orig_idx].label.clone();
        self.say(format!("{label} @ {} ({}/{})", fmt_time(time), ord_idx + 1, order.len()));
    }

    pub fn set_ab_in(&mut self) {
        let Some(pl) = &self.player else { return };
        let t = pl.position();
        let (_, b) = self.ab_loop;
        self.ab_loop = match b {
            Some(end) if end < t => (Some(end), Some(t)),
            other => (Some(t), other),
        };
        self.say(format!("A–B in set to {}", fmt_time(self.ab_loop.0.unwrap_or(t))));
    }

    pub fn set_ab_out(&mut self) {
        let Some(pl) = &self.player else { return };
        let t = pl.position();
        let (a, _) = self.ab_loop;
        self.ab_loop = match a {
            Some(start) if t < start => (Some(t), Some(start)),
            Some(start) => (Some(start), Some(t)),
            None => (Some(0.0), Some(t)),
        };
        if let (Some(s), Some(e)) = self.ab_loop {
            self.say(format!("A–B loop: {}–{} (X to inspect, C to clear)", fmt_time(s), fmt_time(e)));
        }
    }

    pub fn clear_ab_loop(&mut self) {
        if self.ab_loop != (None, None) {
            self.ab_loop = (None, None);
            self.say("A–B loop cleared");
        }
    }

    pub fn inspect_ab_range(&mut self) {
        let Some(path) = self.active_path.clone() else {
            self.say("open media first");
            return;
        };
        let (t, t_end) = match self.ab_loop {
            (Some(a), Some(b)) if b > a => (a, b),
            _ => {
                let pos = self.player.as_ref().map_or(0.0, |p| p.position());
                let dur = self.player.as_ref().and_then(|p| p.info().duration).unwrap_or(pos + 2.0);
                (pos, (pos + 2.0).min(dur).max(pos + 0.1))
            }
        };
        self.spawn_tool(
            BgKind::CommandTool,
            "chunk_media".into(),
            json!({ "input": path, "t": t, "t_end": t_end, "frames": 4 }),
        );
        self.say(format!("inspecting {}–{} via chunk_media…", fmt_time(t), fmt_time(t_end)));
    }

    pub fn open_media(&mut self, path: &str) -> Result<()> {
        if let Some(items) = expand_playlist_file(path)? {
            if items.is_empty() {
                return Err(Error::invalid_arg(format!("playlist '{path}' contains no entries")));
            }
            self.playlist = items;
            self.playlist_idx = 0;
            self.playlist_detached = false;
            let first = self.playlist[0].clone();
            if is_live_source(&first) {
                self.start_live_stream(&first);
                self.tab = Tab::Live;
                return Ok(());
            }
            // One level only: a playlist whose first entry is a playlist (even itself) would recurse forever.
            if expand_playlist_file(&first)?.is_some() {
                return Err(Error::invalid_arg(format!("playlist '{path}' starts with another playlist '{first}'; nested playlists are not supported")));
            }
            return self.open_media(&first);
        }
        let pl = Arc::new(Player::open(path, &self.open_opts)?);
        if (!pl.has_video() || self.show_audio_dock) && pl.has_audio() {
            pl.set_audio_visualization(true);
        }
        if let Some(link) = &self.link {
            link.set_player(Some(&pl));
        }
        self.player = Some(pl);
        self.last_frame = None;
        self.video_cache.clear();
        self.pending_graphic = None;
        self.subtitles = None;
        self.sub_track_idx = None;
        self.sub_label.clear();
        self.spectrum.clear();
        self.ab_loop = (None, None);
        // Analysis results describe the previous file: their markers, `{`/`}` jumps and `m` must not apply here.
        self.analyze_items.clear();
        self.analyze_json.clear();
        self.analyze_selected = 0;
        self.analyze_scroll = 0;
        self.active_path = Some(path.to_string());
        // Keep `playlist_idx` on what is playing: a file opened from outside the playlist joins it.
        match self.playlist.iter().position(|p| p == path) {
            Some(idx) => self.playlist_idx = idx,
            None => {
                self.playlist.push(path.to_string());
                self.playlist_idx = self.playlist.len() - 1;
            }
        }
        self.playlist_detached = false;
        if self.live_source.is_empty() {
            self.live_source = format!("{path}?pace=realtime");
        }
        self.reseed_tool_args();
        self.reseed_convert_job();
        self.say(format!("opened {path}"));
        Ok(())
    }

    pub fn next_playlist_item(&mut self) {
        if self.playlist.len() <= 1 {
            self.say("no next item in playlist");
            return;
        }
        let next = (self.playlist_idx + usize::from(!self.playlist_detached)) % self.playlist.len();
        self.open_playlist_index(next);
    }

    pub fn prev_playlist_item(&mut self) {
        if self.playlist.len() <= 1 {
            self.say("no previous item in playlist");
            return;
        }
        let prev = if self.playlist_idx == 0 { self.playlist.len() - 1 } else { self.playlist_idx - 1 };
        self.open_playlist_index(prev);
    }

    fn open_playlist_index(&mut self, idx: usize) {
        let Some(target) = self.playlist.get(idx).cloned() else { return };
        self.playlist_idx = idx;
        self.playlist_detached = false;
        if is_live_source(&target) {
            self.start_live_stream(&target);
            self.tab = Tab::Live;
        } else if let Err(e) = self.open_media(&target) {
            self.say(format!("playlist open failed: {}", e.message));
        } else {
            self.say(format!("[{}/{}] {}", idx + 1, self.playlist.len(), target));
        }
    }

    pub fn load_subtitle_file(&mut self, path: &str) -> Result<()> {
        ironav_engine::policy::check_read(path)?;
        let cancel = AtomicBool::new(false);
        let track = SubtitleTrack::load(Path::new(path), None, &cancel)?;
        let label = Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or(path).to_string();
        self.subtitles = Some(track);
        self.sub_track_idx = None;
        self.sub_label = label.clone();
        self.say(format!("subtitles: {label}"));
        Ok(())
    }

    pub fn cycle_subtitles(&mut self) {
        let Some(pl) = self.player.clone() else { return };
        let tracks: Vec<usize> = pl.subtitle_tracks().iter().map(|s| s.index).collect();
        if tracks.is_empty() {
            if self.subtitles.take().is_some() {
                self.sub_label.clear();
                self.say("subtitles off");
            } else {
                self.say("no embedded subtitle tracks (use `:sub <file.srt>`)");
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
                self.say("subtitles off");
            }
            Some(slot) => {
                let stream_idx = tracks[slot];
                let path = pl.info().path.clone();
                let cancel = AtomicBool::new(false);
                match SubtitleTrack::load(Path::new(&path), Some(stream_idx), &cancel) {
                    Ok(tr) => {
                        self.subtitles = Some(tr);
                        self.sub_track_idx = Some(slot);
                        self.sub_label = format!("track #{stream_idx}");
                        self.say(format!("subtitles: track #{stream_idx}"));
                    }
                    Err(e) => self.say(format!("subtitles failed: {}", e.message)),
                }
            }
        }
    }

    pub fn enable_mcp(&mut self) -> Result<()> {
        if self.link.is_some() {
            return Ok(());
        }
        let link = Link::start(Arc::new(|| {}))?;
        link.set_player(self.player.as_ref());
        let port = link.port();
        if let Some(path) = &self.mcp_file {
            write_private_mcp_file(path, &link.mcp_config("ironav-tui"))?;
            self.mcp_file_written = true;
        }
        self.link = Some(link);
        self.say(format!("MCP attach enabled on 127.0.0.1:{port}"));
        Ok(())
    }

    pub fn disable_mcp(&mut self) {
        if self.link.take().is_some() {
            self.cleanup_mcp_file();
            self.say("MCP attach disabled");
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

    /// Emit any deferred pixel-protocol graphic (Sixel/Kitty) and OSC 52 clipboard sequence
    /// directly after Ratatui flushes its cell diff.
    pub fn flush_post_draw(&mut self, out: &mut impl Write) -> std::io::Result<()> {
        let pending = if matches!(self.tab, Tab::Player | Tab::Live) { self.pending_graphic.as_ref() } else { None };
        self.video_cache.flush_graphic(pending, out)?;
        if let Some(text) = self.pending_osc52.take() {
            let encoded = base64(text.as_bytes());
            write!(out, "\x1b]52;c;{encoded}\x07")?;
            out.flush()?;
        }
        Ok(())
    }

    pub fn clear_graphics(&mut self, out: &mut impl Write) -> std::io::Result<()> {
        self.video_cache.clear_terminal_graphics(out)
    }

    pub fn toggle_mcp(&mut self) {
        if self.link.is_some() {
            self.disable_mcp();
        } else if let Err(e) = self.enable_mcp() {
            self.say(format!("MCP error: {}", e.message));
        }
    }

    #[cfg(test)]
    pub fn mcp_link(&self) -> Option<&Link> {
        self.link.as_ref()
    }

    #[cfg(test)]
    pub fn player(&self) -> Option<&Arc<Player>> {
        self.player.as_ref()
    }

    /// Show `v` in the Command Output drawer with inline media compacted, keeping the full JSON for `y`.
    fn set_command_output(&mut self, v: &Value) {
        self.command_output_raw = Some(serde_json::to_string_pretty(v).unwrap_or_default());
        self.command_output = Some(serde_json::to_string_pretty(&compact_media_blobs(v)).unwrap_or_default());
    }

    fn say(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    fn record_event(&mut self, tool: impl Into<String>, detail: impl Into<String>, ok: bool, ms: u64, error: Option<String>) {
        if self.local_events.len() >= MAX_ACTIVITY {
            self.local_events.pop_back();
        }
        self.local_events.push_front(LinkEvent {
            ts: ironav_engine::live::now_iso(),
            tool: tool.into(),
            detail: detail.into(),
            ok,
            ms,
            error,
        });
    }

    fn filtered_tools(&self) -> Vec<&'static ironav_engine::Tool> {
        let needle = self.tool_filter.to_ascii_lowercase();
        tools()
            .iter()
            .filter(|t| !self.tool_read_only || t.read_only)
            .filter(|t| needle.is_empty() || t.name.to_ascii_lowercase().contains(&needle) || t.description.to_ascii_lowercase().contains(&needle))
            .collect()
    }

    fn selected_tool(&self) -> Option<&'static ironav_engine::Tool> {
        let list = self.filtered_tools();
        if list.is_empty() { None } else { Some(list[self.tool_selected.min(list.len() - 1)]) }
    }

    fn reseed_tool_args(&mut self) {
        let Some(t) = self.selected_tool() else { return };
        let path = self.active_path.as_deref().unwrap_or("");
        let v = match t.name {
            "probe" => json!({ "path": path }),
            "plan" | "run" => serde_json::from_str::<Value>(&self.convert_job).unwrap_or_else(|_| json!({ "input": path, "output": default_out(path) })),
            "analyze" => json!({ "input": path, "level": "digest" }),
            "analyze_thumbnails" => json!({ "input": path, "thumbnail_dir": "thumbs" }),
            "chunk" => json!({ "input": path, "mode": "scene" }),
            "chunk_media" => json!({ "input": path, "t": 0.0, "t_end": 5.0, "frames": 4 }),
            "ontology_search" => json!({ "query": "h264", "limit": 20 }),
            "ontology_describe" => json!({ "id": "codec/h264" }),
            "ontology_explain_conversion" => json!({ "from": "h264", "to": "hevc" }),
            "hardware_select" => json!({ "codec": "h264", "direction": "decode", "policy": "auto" }),
            "play_open" => json!({ "path": path, "audio": "silent", "autoplay": false }),
            "play_control" => json!({ "session": "p1", "cmd": "status" }),
            "play_close" => json!({ "session": "p1" }),
            "stream_open" => json!({ "source": path, "level": "events" }),
            _ => json!({}),
        };
        self.tool_args = serde_json::to_string(&v).unwrap_or_else(|_| "{}".into());
    }

    fn reseed_convert_job(&mut self) {
        let path = self.active_path.as_deref().unwrap_or("");
        let job = Job {
            input: path.to_string(),
            output: default_out(path),
            ..Job::default()
        };
        self.convert_job = serde_json::to_string_pretty(&job).unwrap_or_default();
    }

    fn apply_convert_preset(&mut self) {
        let path = self.active_path.as_deref().unwrap_or("input.mp4");
        let p = Path::new(path);
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
        let out_with = |suffix: &str| p.with_file_name(format!("{stem}{suffix}")).display().to_string();
        let mut job = Job {
            input: path.to_string(),
            output: out_with("-h264.mp4"),
            ..Job::default()
        };
        let label = match self.convert_preset_idx % 7 {
            0 => {
                job.video.codec = Some("h264".into());
                job.video.qp = Some(23);
                job.audio.codec = Some("aac".into());
                "H.264 MP4 (QP 23)"
            }
            1 => {
                job.output = out_with("-hevc.mp4");
                job.video.codec = Some("hevc".into());
                job.video.qp = Some(26);
                job.audio.codec = Some("aac".into());
                "HEVC MP4 (QP 26)"
            }
            2 => {
                job.output = out_with("-vp9.webm");
                job.video.codec = Some("vp9".into());
                job.video.qp = Some(30);
                job.audio.codec = Some("opus".into());
                "VP9 + Opus WebM"
            }
            3 => {
                job.output = out_with("-av1.webm");
                job.video.codec = Some("av1".into());
                job.video.qp = Some(32);
                job.audio.codec = Some("opus".into());
                "AV1 + Opus WebM"
            }
            4 => {
                job.output = out_with("-prores.mov");
                job.video.codec = Some("prores".into());
                job.video.prores_profile = Some(ProResProfile::Hq);
                job.audio.codec = Some("pcm_s16le".into());
                "ProRes 422 HQ MOV"
            }
            5 => {
                job.output = out_with("-audio.ogg");
                job.audio.codec = Some("opus".into());
                job.audio.bitrate_kbps = Some(128);
                "Opus Ogg (128 kbps)"
            }
            _ => {
                job.output = out_with("-audio.flac");
                job.audio.codec = Some("flac".into());
                "FLAC Lossless"
            }
        };
        self.convert_preset_idx = (self.convert_preset_idx + 1) % 7;
        self.convert_job = serde_json::to_string_pretty(&job).unwrap_or_default();
        self.say(format!("preset: {label}"));
    }

    fn refresh_ontology(&mut self) {
        let kind = if self.onto_kind_idx == 0 { None } else { Kind::ALL.get(self.onto_kind_idx - 1).copied() };
        self.onto_results = ontology()
            .search(&self.onto_query, kind, 80)
            .into_iter()
            .map(|e| (e.id.clone(), e.label.clone(), e.status == ironav_ontology::Status::Implemented))
            .collect();
        if self.onto_selected >= self.onto_results.len() {
            self.onto_selected = 0;
        }
        self.refresh_ontology_detail();
    }

    fn refresh_ontology_detail(&mut self) {
        self.onto_scroll = 0;
        self.onto_detail = self
            .onto_results
            .get(self.onto_selected)
            .and_then(|(id, _, _)| ontology().describe(id).ok())
            .map(|v| serde_json::to_string_pretty(&v).unwrap_or_default())
            .unwrap_or_default();
    }

    fn spawn_tool(&mut self, kind: BgKind, tool: String, args: Value) {
        if self.bg_running.is_some() {
            self.say("a background tool is already running (press x to cancel)");
            return;
        }
        let id = self.next_bg_id;
        self.next_bg_id += 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.bg_running = Some((id, tool.clone(), cancel.clone(), "running…".into()));
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let report = |done: f64, total: Option<f64>, msg: &str| {
                let text = match total {
                    Some(t) if t > 0.0 => format!("{:.0}% · {msg}", (done / t * 100.0).clamp(0.0, 100.0)),
                    _ => msg.to_string(),
                };
                let _ = tx.send(BgMsg::Progress { id, text });
            };
            let ctx = Ctx { progress: Some(&report), cancel: Some(&cancel) };
            let result = call_tool_with(&tool, &args, &ctx);
            let _ = tx.send(BgMsg::Done { id, kind, tool, result, ms: t0.elapsed().as_millis() as u64 });
        });
    }

    pub fn cancel_bg(&mut self) {
        if let Some((_, name, cancel, _)) = &self.bg_running {
            cancel.store(true, Ordering::Relaxed);
            self.say(format!("cancelling {name}…"));
        }
    }

    #[cfg(test)]
    pub fn is_bg_running(&self) -> bool {
        self.bg_running.is_some()
    }

    pub fn start_live_stream(&mut self, source: &str) {
        let source = source.trim();
        if source.is_empty() {
            self.say("enter a live source first (press i or `:watch <source>`)");
            return;
        }
        self.close_live_stream();
        self.live_source = source.to_string();
        let t0 = Instant::now();
        match ironav_engine::call_tool("stream_open", &json!({ "source": source, "level": "events" })) {
            Ok(v) => {
                let id = v["session"].as_str().unwrap_or("").to_string();
                let state = v["state"].as_str().unwrap_or("running").to_string();
                self.live_session = (!id.is_empty()).then_some(id.clone());
                self.live_after = 0;
                self.live_status = format!("session={id} state={state} source={source}");
                self.live_events.clear();
                self.live_events.push_front(format!("opened {id} ({state}): {source}"));
                self.record_event("stream_open", source, true, t0.elapsed().as_millis() as u64, None);
                self.say(format!("watching live stream {id}"));
            }
            Err(e) => {
                self.live_status = format!("open failed: {}", e.message);
                self.record_event("stream_open", source, false, t0.elapsed().as_millis() as u64, Some(e.message.clone()));
                self.say(format!("stream_open failed: {}", e.message));
            }
        }
    }

    pub fn close_live_stream(&mut self) {
        self.live_frame = None;
        self.live_recording = None;
        if let Some(id) = self.live_session.take() {
            let t0 = Instant::now();
            let res = ironav_engine::call_tool("stream_close", &json!({ "session": id }));
            let ms = t0.elapsed().as_millis() as u64;
            match res {
                Ok(_) => {
                    self.live_status = format!("session {id} closed");
                    self.record_event("stream_close", &id, true, ms, None);
                    self.say(format!("closed live session {id}"));
                }
                Err(e) => {
                    self.record_event("stream_close", &id, false, ms, Some(e.message));
                }
            }
        }
    }

    pub fn show_live_status(&mut self) {
        let Some(id) = self.live_session.clone() else {
            self.say("start a live session first ([s])");
            return;
        };
        let t0 = Instant::now();
        match ironav_engine::call_tool("stream_status", &json!({ "session": id })) {
            Ok(v) => {
                let ms = t0.elapsed().as_millis() as u64;
                self.record_event("stream_status", &id, true, ms, None);
                self.set_command_output(&v);
                self.show_command_output = true;
                self.command_output_scroll = 0;
                self.say(format!("live status for {id} ({ms} ms)"));
            }
            Err(e) => {
                let ms = t0.elapsed().as_millis() as u64;
                self.record_event("stream_status", &id, false, ms, Some(e.message.clone()));
                self.say(e.message);
            }
        }
    }

    pub fn export_live_clip(&mut self, custom_output: Option<&str>) {
        let Some(id) = self.live_session.clone() else {
            self.say("start a live session first ([s])");
            return;
        };
        let st = match ironav_engine::call_tool("stream_status", &json!({ "session": id })) {
            Ok(v) => v,
            Err(e) => {
                self.say(e.message);
                return;
            }
        };
        let (Some(r_from), Some(r_to)) = (st["retained"]["from"].as_f64(), st["retained"]["to"].as_f64()) else {
            self.say("no retained packets yet — wait for media to flow");
            return;
        };
        let from = r_from;
        let to = (r_to + 0.05).max(from + 0.05);
        let out = custom_output
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("ironav-clip-{id}.{}", clip_ext_for_live_status(&st)));
        let t0 = Instant::now();
        match ironav_engine::call_tool(
            "stream_clip",
            &json!({ "session": id, "from": from, "to": to, "output": out, "overwrite": true }),
        ) {
            Ok(v) => {
                let ms = t0.elapsed().as_millis() as u64;
                self.record_event("stream_clip", &out, true, ms, None);
                self.set_command_output(&v);
                self.live_events.push_front(format!("clip: {v}"));
                let pkts = v["packets"].as_u64().unwrap_or(0);
                self.say(format!("exported clip {out} ({pkts} pkts, {ms} ms)"));
            }
            Err(e) => {
                let ms = t0.elapsed().as_millis() as u64;
                self.record_event("stream_clip", &out, false, ms, Some(e.message.clone()));
                self.live_events.push_front(format!("clip error: {}", e.message));
                self.say(format!("clip failed: {}", e.message));
            }
        }
    }

    fn poll_live_stream(&mut self) -> bool {
        let Some(id) = self.live_session.clone() else { return false };
        let mut changed = false;
        if let Ok(session) = ironav_engine::live::get(&id) {
            if let Some(fr) = session.latest_frame() {
                if !self.live_frame.as_ref().is_some_and(|prev| Arc::ptr_eq(prev, &fr)) {
                    self.live_frame = Some(fr);
                    changed = true;
                }
            }
        }
        if self.last_live_poll.elapsed() < Duration::from_millis(120) {
            return changed;
        }
        self.last_live_poll = Instant::now();
        let Ok(v) = ironav_engine::call_tool("stream_events", &json!({ "session": id, "after": self.live_after, "level": "events", "max": 50, "wait_ms": 0 })) else {
            return changed;
        };
        if let Some(next) = v["next_after"].as_u64() {
            if next != self.live_after {
                self.live_after = next;
                changed = true;
            }
        }
        if let Some(state) = v["state"].as_str() {
            self.live_status = format!("session={id} state={state} cursor={} source={}", self.live_after, self.live_source);
        }
        if let Some(events) = v["events"].as_array() {
            for ev in events {
                let kind = ev["kind"].as_str().unwrap_or("event");
                let t = ev["t"].as_f64().unwrap_or(0.0);
                let line = format!("[{:.2}s] {kind}: {}", t, ev);
                if self.live_events.len() >= 200 {
                    self.live_events.pop_back();
                }
                self.live_events.push_front(line);
                changed = true;
            }
        }
        changed
    }

    /// Drain completed background tool calls, poll any active live stream, enforce A–B loops, and auto-advance playlists.
    pub fn poll_bg(&mut self) -> bool {
        let mut changed = self.poll_live_stream();
        if let (Some(a), Some(b)) = self.ab_loop {
            if b > a {
                if let Some(pl) = &self.player {
                    if pl.state() == State::Playing && pl.position() >= b {
                        pl.seek(a);
                        changed = true;
                    } else if pl.state() == State::Ended {
                        // B at or past the end: the clip ends before position reaches B. Restart, then go to A
                        // (this also keeps playlist auto-advance below from moving on).
                        pl.play();
                        pl.seek(a);
                        changed = true;
                    }
                }
            }
        }
        // Advance when the file playing ends, not when a live entry is current (the previous file's
        // player stays Ended behind it).
        let next = self.playlist_idx + usize::from(!self.playlist_detached);
        let current_is_live = !self.playlist_detached && self.playlist.get(self.playlist_idx).is_some_and(|p| is_live_source(p));
        if next < self.playlist.len() && !current_is_live {
            if let Some(pl) = &self.player {
                if pl.state() == State::Ended && !pl.looping() {
                    self.open_playlist_index(next);
                    changed = true;
                }
            }
        }
        while let Ok(msg) = self.rx.try_recv() {
            changed = true;
            match msg {
                BgMsg::Progress { id, text } => {
                    if let Some((cur, _, _, status)) = &mut self.bg_running {
                        if *cur == id {
                            *status = text;
                        }
                    }
                }
                BgMsg::Done { id, kind, tool, result, ms } => {
                    if self.bg_running.as_ref().is_some_and(|(cur, ..)| *cur == id) {
                        self.bg_running = None;
                    }
                    match &result {
                        Ok(_) => self.record_event(&tool, format!("{kind:?}").to_lowercase(), true, ms, None),
                        Err(e) => self.record_event(&tool, format!("{kind:?}").to_lowercase(), false, ms, Some(e.message.clone())),
                    }
                    let (raw_pretty, display_pretty) = match &result {
                        Ok(v) => (
                            serde_json::to_string_pretty(v).unwrap_or_default(),
                            serde_json::to_string_pretty(&compact_media_blobs(v)).unwrap_or_default(),
                        ),
                        Err(e) => {
                            let s = serde_json::to_string_pretty(&json!({ "ok": false, "error": e })).unwrap_or_default();
                            (s.clone(), s)
                        }
                    };
                    match kind {
                        BgKind::Analyze => {
                            self.analyze_json = display_pretty;
                            self.analyze_scroll = 0;
                            self.analyze_selected = 0;
                            self.analyze_items = result.as_ref().map(extract_timeline).unwrap_or_default();
                            self.say(format!("{tool} finished in {ms} ms ({} items)", self.analyze_items.len()));
                        }
                        BgKind::Tool => {
                            self.tool_output_raw = raw_pretty;
                            self.tool_output = display_pretty;
                            self.tool_scroll = 0;
                            self.say(format!("{tool} finished in {ms} ms"));
                        }
                        BgKind::ConvertPlan | BgKind::ConvertRun => {
                            self.convert_output = display_pretty;
                            self.convert_scroll = 0;
                            self.say(format!("{tool} finished in {ms} ms"));
                        }
                        BgKind::CommandTool => {
                            self.command_output_raw = Some(raw_pretty.clone());
                            self.command_output = Some(display_pretty.clone());
                            self.show_command_output = true;
                            self.command_output_scroll = 0;
                            self.tool_output_raw = raw_pretty;
                            self.tool_output = display_pretty;
                            self.say(format!("!{tool} finished in {ms} ms"));
                        }
                    }
                }
            }
        }
        changed
    }

    pub fn handle_mouse(&mut self, m: MouseEvent) {
        match m.kind {
            MouseEventKind::ScrollUp => {
                if self.picker.open {
                    self.picker.selected = self.picker.selected.saturating_sub(1);
                    return;
                }
                if self.show_playlist {
                    self.playlist_cursor = self.playlist_cursor.saturating_sub(1);
                    return;
                }
                if self.show_command_output && self.command_output.is_some() {
                    self.command_output_scroll = self.command_output_scroll.saturating_sub(3);
                    return;
                }
                match self.tab {
                    Tab::Player => {
                        if let Some(pl) = &self.player {
                            let v = (pl.volume() + 0.05).min(2.0);
                            pl.set_volume(v);
                            self.say(format!("volume {}%", (v * 100.0).round()));
                        }
                    }
                    Tab::Analyze => self.analyze_scroll = self.analyze_scroll.saturating_sub(3),
                    Tab::Live => self.live_scroll = self.live_scroll.saturating_sub(3),
                    Tab::Tools => self.tool_scroll = self.tool_scroll.saturating_sub(3),
                    Tab::Convert => self.convert_scroll = self.convert_scroll.saturating_sub(3),
                    Tab::Ontology => self.onto_scroll = self.onto_scroll.saturating_sub(3),
                    Tab::Agent => self.agent_scroll = self.agent_scroll.saturating_sub(3),
                }
                return;
            }
            MouseEventKind::ScrollDown => {
                if self.picker.open {
                    if self.picker.selected + 1 < self.picker.entries.len() {
                        self.picker.selected += 1;
                    }
                    return;
                }
                if self.show_playlist {
                    if self.playlist_cursor + 1 < self.playlist.len() {
                        self.playlist_cursor += 1;
                    }
                    return;
                }
                if self.show_command_output && self.command_output.is_some() {
                    self.command_output_scroll = self.command_output_scroll.saturating_add(3);
                    return;
                }
                match self.tab {
                    Tab::Player => {
                        if let Some(pl) = &self.player {
                            let v = (pl.volume() - 0.05).max(0.0);
                            pl.set_volume(v);
                            self.say(format!("volume {}%", (v * 100.0).round()));
                        }
                    }
                    Tab::Analyze => self.analyze_scroll = self.analyze_scroll.saturating_add(3),
                    Tab::Live => self.live_scroll = self.live_scroll.saturating_add(3),
                    Tab::Tools => self.tool_scroll = self.tool_scroll.saturating_add(3),
                    Tab::Convert => self.convert_scroll = self.convert_scroll.saturating_add(3),
                    Tab::Ontology => self.onto_scroll = self.onto_scroll.saturating_add(3),
                    Tab::Agent => self.agent_scroll = self.agent_scroll.saturating_add(3),
                }
                return;
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if !self.picker.open
                    && !self.show_help
                    && self.tab == Tab::Player
                    && self.bar_rect.width > 0
                    && m.row == self.bar_rect.y
                    && m.column >= self.bar_rect.x
                    && m.column < self.bar_rect.x + self.bar_rect.width
                {
                    if let Some(pl) = &self.player {
                        if let Some(d) = pl.info().duration {
                            pl.seek((m.column - self.bar_rect.x) as f64 / self.bar_rect.width as f64 * d);
                        }
                    }
                }
                return;
            }
            MouseEventKind::Down(MouseButton::Left) => {}
            _ => return,
        }

        if self.show_help {
            self.show_help = false;
            self.video_cache.clear();
            return;
        }
        if self.picker.open {
            let r = self.picker_list_rect;
            if r.width > 0 && r.height > 0 && m.column >= r.x && m.column < r.x + r.width && m.row >= r.y && m.row < r.y + r.height {
                let idx = (m.row - r.y) as usize + self.picker_list_offset;
                if idx < self.picker.entries.len() {
                    if self.picker.selected == idx {
                        self.handle_picker_key(KeyCode::Enter);
                    } else {
                        self.picker.selected = idx;
                    }
                }
            }
            return;
        }
        if self.show_playlist {
            let r = self.playlist_list_rect;
            if r.width > 0 && r.height > 0 && m.column >= r.x && m.column < r.x + r.width && m.row >= r.y && m.row < r.y + r.height {
                let idx = (m.row - r.y) as usize + self.playlist_list_offset;
                if idx < self.playlist.len() {
                    if self.playlist_cursor == idx {
                        self.handle_playlist_key(KeyCode::Enter);
                    } else {
                        self.playlist_cursor = idx;
                    }
                }
            } else {
                self.show_playlist = false;
                self.video_cache.clear();
            }
            return;
        }
        // Top header bar: click any tab to switch, or click the right MCP badge to toggle MCP attach.
        if self.header_tabs_rect.height > 0 && m.row == self.header_tabs_rect.y {
            if self.header_badge_rect.width > 0
                && m.column >= self.header_badge_rect.x
                && m.column < self.header_badge_rect.x + self.header_badge_rect.width
            {
                self.toggle_mcp();
                return;
            }
            let mut x = self.header_tabs_rect.x;
            for (idx, tab) in Tab::ALL.iter().enumerate() {
                let w = tab.title().len() as u16 + 2;
                if m.column >= x && m.column < x + w {
                    self.tab = *tab;
                    return;
                }
                x = x.saturating_add(w + u16::from(idx + 1 < Tab::ALL.len()));
            }
            return;
        }
        match self.tab {
            Tab::Player => {
                if self.bar_rect.width > 0
                    && m.row == self.bar_rect.y
                    && m.column >= self.bar_rect.x
                    && m.column < self.bar_rect.x + self.bar_rect.width
                {
                    if let Some(pl) = &self.player {
                        if let Some(d) = pl.info().duration {
                            pl.seek((m.column - self.bar_rect.x) as f64 / self.bar_rect.width as f64 * d);
                        }
                    }
                    return;
                }
                if self.video_rect.width > 0
                    && self.video_rect.height > 0
                    && m.column >= self.video_rect.x
                    && m.column < self.video_rect.x + self.video_rect.width
                    && m.row >= self.video_rect.y
                    && m.row < self.video_rect.y + self.video_rect.height
                {
                    if let Some(pl) = &self.player {
                        pl.toggle();
                    }
                }
            }
            Tab::Analyze => {
                let r = self.analyze_list_rect;
                if !self.analyze_show_json && r.width > 0 && r.height > 0 && m.column >= r.x && m.column < r.x + r.width && m.row >= r.y && m.row < r.y + r.height {
                    let idx = (m.row - r.y) as usize + self.analyze_list_offset;
                    if idx < self.analyze_items.len() {
                        if self.analyze_selected == idx {
                            self.handle_analyze_key(KeyCode::Enter);
                        } else {
                            self.analyze_selected = idx;
                        }
                    }
                }
            }
            Tab::Tools => {
                let r = self.tools_list_rect;
                if r.width > 0 && r.height > 0 && m.column >= r.x && m.column < r.x + r.width && m.row >= r.y && m.row < r.y + r.height {
                    let idx = (m.row - r.y) as usize + self.tools_list_offset;
                    if idx < self.filtered_tools().len() {
                        self.tool_selected = idx;
                        self.reseed_tool_args();
                    }
                }
            }
            Tab::Ontology => {
                let r = self.onto_list_rect;
                if r.width > 0 && r.height > 0 && m.column >= r.x && m.column < r.x + r.width && m.row >= r.y && m.row < r.y + r.height {
                    let idx = (m.row - r.y) as usize + self.onto_list_offset;
                    if idx < self.onto_results.len() {
                        self.onto_selected = idx;
                        self.refresh_ontology_detail();
                    }
                }
            }
            _ => {}
        }
    }

    /// Execute one command bar line (`:` mode).
    pub fn execute_command(&mut self, raw: &str) {
        let line = raw.trim();
        if line.is_empty() {
            return;
        }
        if self.command_history.last().map(String::as_str) != Some(line) {
            self.command_history.push(line.to_string());
            if self.command_history.len() > 128 {
                self.command_history.remove(0);
            }
        }
        self.command_hist_idx = None;
        if line == "next" {
            self.next_playlist_item();
            return;
        }
        if line == "prev" {
            self.prev_playlist_item();
            return;
        }
        if line == "playlist" {
            self.open_playlist_modal();
            return;
        }
        if line == "tools" || line.starts_with("tools ") {
            let q = line.strip_prefix("tools").map(str::trim).unwrap_or("");
            self.tool_filter = q.to_string();
            self.tool_selected = 0;
            self.reseed_tool_args();
            self.tab = Tab::Tools;
            self.say(if q.is_empty() { "4:Tools".into() } else { format!("4:Tools filter: {q}") });
            return;
        }
        if let Some(z) = line.strip_prefix("zoom ").map(str::trim) {
            if let Some(scale) = VideoScale::parse(z) {
                self.video_cache.scale = scale;
                self.video_cache.clear();
                self.say(format!("video scale: {}", scale.name()));
            } else {
                self.say("unknown zoom mode (try `fit` or `fill`)");
            }
            return;
        }
        if let Some(rest) = line.strip_prefix('!') {
            let rest = rest.trim();
            let (name, args_str) = rest.split_once(char::is_whitespace).map_or((rest, ""), |(n, a)| (n, a.trim()));
            let args = if args_str.is_empty() {
                let p = self.active_path.as_deref().unwrap_or("");
                let (t_start, t_end) = match self.ab_loop {
                    (Some(a), Some(b)) if b > a => (a, b),
                    _ => {
                        let pos = self.player.as_deref().map(Player::position).unwrap_or(0.0);
                        let dur = self.player.as_deref().and_then(|pl| pl.info().duration);
                        let end = dur.map_or(pos + 2.0, |d| (pos + 2.0).min(d).max(pos + 0.1));
                        (pos, end)
                    }
                };
                Ok(match name {
                    "probe" if !p.is_empty() => json!({ "path": p }),
                    "analyze" if !p.is_empty() => json!({ "input": p, "level": "digest" }),
                    "chunk" if !p.is_empty() => json!({ "input": p, "mode": "scene" }),
                    "chunk_media" if !p.is_empty() => json!({ "input": p, "t": t_start, "t_end": t_end, "frames": 4 }),
                    _ => json!({}),
                })
            } else {
                ironav_engine::tool_args_from_text(name, args_str)
            };
            match args {
                Ok(v) => self.spawn_tool(BgKind::CommandTool, name.to_string(), v),
                Err(e) => {
                    self.set_command_output(&json!({ "ok": false, "error": e }));
                    self.show_command_output = true;
                    self.command_output_scroll = 0;
                    self.say(e.message);
                }
            }
            return;
        }
        if let Some(src) = line.strip_prefix("watch ").map(str::trim).filter(|s| !s.is_empty()) {
            self.start_live_stream(src);
            self.tab = Tab::Live;
            return;
        }
        if let Some(path) = line.strip_prefix("open ").map(str::trim).filter(|s| !s.is_empty()) {
            if is_live_source(path) {
                self.start_live_stream(path);
                self.tab = Tab::Live;
            } else if let Err(e) = self.open_media(path) {
                self.say(format!("open failed: {}", e.message));
            }
            return;
        }
        if let Some(sub) = line.strip_prefix("sub ").map(str::trim).filter(|s| !s.is_empty()) {
            if matches!(sub, "off" | "none" | "clear") {
                self.subtitles = None;
                self.sub_track_idx = None;
                self.sub_label.clear();
                self.say("subtitles off");
            } else if let Err(e) = self.load_subtitle_file(sub) {
                self.say(format!("subtitles failed: {}", e.message));
            }
            return;
        }
        if let Some(r) = line.strip_prefix("renderer ").map(str::trim) {
            if let Some(rend) = VideoRenderer::parse(r) {
                self.renderer = rend;
                self.video_cache.clear();
                self.say(format!("renderer: {}", rend.name()));
            } else {
                self.say("unknown renderer (try auto, half, quadrant, braille, ascii, sixel, kitty, iterm2)");
            }
            return;
        }
        if line == "snap" || line.starts_with("snap ") {
            let custom = line.strip_prefix("snap").map(str::trim).filter(|s| !s.is_empty());
            if let Err(e) = self.save_snapshot(custom) {
                self.set_command_output(&json!({ "ok": false, "error": e }));
                self.show_command_output = true;
                self.command_output_scroll = 0;
                self.say(e.message);
            }
            return;
        }
        if line == "clip" || line.starts_with("clip ") {
            let custom = line.strip_prefix("clip").map(str::trim).filter(|s| !s.is_empty());
            self.export_live_clip(custom);
            return;
        }
        if let Some(path) = line.strip_prefix("load-job ").map(str::trim).filter(|s| !s.is_empty()) {
            match self.load_job_file(path) {
                Ok(()) => self.tab = Tab::Convert,
                Err(e) => {
                    self.set_command_output(&json!({ "ok": false, "error": e }));
                    self.show_command_output = true;
                    self.command_output_scroll = 0;
                    self.say(e.message);
                }
            }
            return;
        }
        if let Some(path) = line.strip_prefix("save-job ").map(str::trim).filter(|s| !s.is_empty()) {
            if let Err(e) = self.save_job_file(path) {
                self.set_command_output(&json!({ "ok": false, "error": e }));
                self.show_command_output = true;
                self.command_output_scroll = 0;
                self.say(e.message);
            }
            return;
        }
        if line == "inspect-ab" {
            self.inspect_ab_range();
            return;
        }
        if let Some(rest) = line.strip_prefix("ab").map(str::trim) {
            if rest.is_empty() || matches!(rest, "off" | "clear" | "none") {
                self.clear_ab_loop();
                return;
            }
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() == 2 {
                if let (Ok(a), Ok(b)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                    if a.is_finite() && b.is_finite() && a >= 0.0 && b > a {
                        self.ab_loop = (Some(a), Some(b));
                        self.say(format!("A–B loop: {}–{}", fmt_time(a), fmt_time(b)));
                        return;
                    }
                }
            }
            self.say("usage: `:ab <start_s> <end_s>` or `:ab off`");
            return;
        }
        if matches!(line, "mcp on" | "mcp enable") {
            if let Err(e) = self.enable_mcp() {
                self.say(e.message);
            }
            return;
        }
        if matches!(line, "mcp off" | "mcp disable") {
            self.disable_mcp();
            return;
        }
        // Otherwise treat as a Player::command (JSON or shorthand `seek to=5`, `rate 2`, `pause`, ...)
        let Some(pl) = &self.player else {
            self.say("no media open (use `:open <path>` or `!<tool> {args}`)");
            return;
        };
        let t0 = Instant::now();
        let req = ironav_player::parse_command_line(line);
        let detail = req.as_ref().ok().and_then(|v| v["cmd"].as_str()).unwrap_or(line).to_string();
        let res = req.and_then(|v| pl.command(&v));
        let ms = t0.elapsed().as_millis() as u64;
        match res {
            Ok(v) => {
                self.record_event("command", &detail, true, ms, None);
                self.set_command_output(&v);
                if matches!(detail.as_str(), "status" | "help" | "snapshot") {
                    self.show_command_output = true;
                    self.command_output_scroll = 0;
                }
                self.say(format!("{detail} ok ({ms} ms)"));
            }
            Err(e) => {
                self.record_event("command", &detail, false, ms, Some(e.message.clone()));
                self.set_command_output(&json!({ "ok": false, "error": e }));
                self.show_command_output = true;
                self.command_output_scroll = 0;
                self.say(e.message);
            }
        }
    }

    /// Open the policy-aware modal file browser starting at `dir` (or active media dir / `IRONAV_ROOTS`).
    pub fn open_file_picker(&mut self, start_dir: Option<&Path>) {
        let pol = ironav_engine::policy::current();
        let initial = start_dir
            .map(Path::to_path_buf)
            .or_else(|| self.active_path.as_deref().and_then(|p| Path::new(p).parent().map(Path::to_path_buf)).filter(|p| !p.as_os_str().is_empty()))
            .or_else(|| pol.roots().and_then(|r| r.first().cloned()))
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."));
        if self.load_picker_dir(&initial) {
            self.picker.open = true;
            self.video_cache.clear();
        }
    }

    fn load_picker_dir(&mut self, dir: &Path) -> bool {
        let pol = ironav_engine::policy::current();
        if let Err(e) = pol.read(&dir.to_string_lossy()) {
            self.say(e.message);
            return false;
        }
        let read = match std::fs::read_dir(dir) {
            Ok(r) => r,
            Err(e) => {
                self.say(format!("cannot read {}: {e}", dir.display()));
                return false;
            }
        };
        let mut entries = Vec::new();
        if let Some(parent) = dir.parent() {
            if pol.read(&parent.to_string_lossy()).is_ok() {
                entries.push(FileEntry {
                    name: "..".into(),
                    path: parent.to_path_buf(),
                    is_dir: true,
                    is_media: false,
                });
            }
        }
        let mut children: Vec<FileEntry> = read
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    return None;
                }
                let path = e.path();
                let is_dir = e.metadata().ok().is_some_and(|m| m.is_dir());
                let is_media = !is_dir && is_media_ext(&path);
                if self.picker.media_only && !is_dir && !is_media {
                    return None;
                }
                Some(FileEntry { name, path, is_dir, is_media })
            })
            .collect();
        children.sort_by(|a, b| (!a.is_dir).cmp(&!b.is_dir).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
        entries.extend(children);
        self.picker.dir = dir.to_path_buf();
        self.picker.entries = entries;
        self.picker.selected = 0;
        true
    }

    fn handle_picker_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Esc | KeyCode::Char('q') => {
                self.picker.open = false;
                self.video_cache.clear();
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.picker.selected = self.picker.selected.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.picker.selected + 1 < self.picker.entries.len() {
                    self.picker.selected += 1;
                }
            }
            KeyCode::Backspace => {
                if let Some(parent) = self.picker.dir.parent().map(Path::to_path_buf) {
                    self.load_picker_dir(&parent);
                }
            }
            KeyCode::Char('m') => {
                self.picker.media_only = !self.picker.media_only;
                let dir = self.picker.dir.clone();
                self.load_picker_dir(&dir);
            }
            KeyCode::Enter => {
                let Some(entry) = self.picker.entries.get(self.picker.selected).cloned() else { return };
                if entry.is_dir {
                    self.load_picker_dir(&entry.path);
                } else {
                    let path_str = entry.path.display().to_string();
                    self.picker.open = false;
                    if let Err(e) = self.open_media(&path_str) {
                        self.say(format!("open failed: {}", e.message));
                    } else {
                        self.tab = Tab::Player;
                    }
                }
            }
            _ => {}
        }
    }

    /// Handle one key event. Returns `true` to quit the TUI.
    pub fn handle_key(&mut self, code: KeyCode, mods: KeyModifiers) -> bool {
        if code == KeyCode::Char('c') && mods.contains(KeyModifiers::CONTROL) {
            return true;
        }
        if self.show_help {
            if matches!(code, KeyCode::Esc | KeyCode::Char('?' | 'q')) {
                self.show_help = false;
                self.video_cache.clear();
            }
            return false;
        }
        if self.picker.open {
            self.handle_picker_key(code);
            return false;
        }
        if self.show_playlist {
            self.handle_playlist_key(code);
            return false;
        }
        if self.input_mode != InputMode::Normal {
            self.handle_edit_key(code);
            return false;
        }
        match code {
            KeyCode::Char('q') => return true,
            KeyCode::Esc if self.show_command_output => {
                self.show_command_output = false;
                self.video_cache.clear();
                return false;
            }
            KeyCode::Char('O') => {
                if self.command_output.is_some() {
                    self.show_command_output = !self.show_command_output;
                    self.video_cache.clear();
                } else {
                    self.say("no command output yet (run `:!capabilities` or `:status`)");
                }
                return false;
            }
            KeyCode::Char('?') => {
                self.show_help = true;
                self.video_cache.clear();
                return false;
            }
            KeyCode::Char('o') => {
                self.open_file_picker(None);
                return false;
            }
            KeyCode::Char(':') => {
                self.input_mode = InputMode::Command;
                self.command_input.clear();
                self.command_hist_idx = None;
                return false;
            }
            KeyCode::Tab => {
                self.tab = self.tab.next();
                return false;
            }
            KeyCode::BackTab => {
                self.tab = self.tab.prev();
                return false;
            }
            KeyCode::Char('M') => {
                self.toggle_mcp();
                return false;
            }
            KeyCode::Char('x') if self.bg_running.is_some() => {
                self.cancel_bg();
                return false;
            }
            KeyCode::Char('1') if self.tab != Tab::Player => { self.tab = Tab::Player; return false; }
            KeyCode::Char('2') if self.tab != Tab::Player => { self.tab = Tab::Analyze; return false; }
            KeyCode::Char('3') if self.tab != Tab::Player => { self.tab = Tab::Live; return false; }
            KeyCode::Char('4') if self.tab != Tab::Player => { self.tab = Tab::Tools; return false; }
            KeyCode::Char('5') if self.tab != Tab::Player => { self.tab = Tab::Convert; return false; }
            KeyCode::Char('6') if self.tab != Tab::Player => { self.tab = Tab::Ontology; return false; }
            KeyCode::Char('7') if self.tab != Tab::Player => { self.tab = Tab::Agent; return false; }
            KeyCode::F(1) => { self.tab = Tab::Player; return false; }
            KeyCode::F(2) => { self.tab = Tab::Analyze; return false; }
            KeyCode::F(3) => { self.tab = Tab::Live; return false; }
            KeyCode::F(4) => { self.tab = Tab::Tools; return false; }
            KeyCode::F(5) => { self.tab = Tab::Convert; return false; }
            KeyCode::F(6) => { self.tab = Tab::Ontology; return false; }
            KeyCode::F(7) => { self.tab = Tab::Agent; return false; }
            _ => {}
        }

        match self.tab {
            Tab::Player => self.handle_player_key(code),
            Tab::Analyze => self.handle_analyze_key(code),
            Tab::Live => self.handle_live_key(code),
            Tab::Tools => self.handle_tools_key(code),
            Tab::Convert => self.handle_convert_key(code),
            Tab::Ontology => self.handle_ontology_key(code),
            Tab::Agent => self.handle_agent_key(code),
        }
        false
    }

    fn handle_edit_key(&mut self, code: KeyCode) {
        let mode = self.input_mode;
        match code {
            KeyCode::Esc => {
                self.input_mode = InputMode::Normal;
                self.command_hist_idx = None;
            }
            KeyCode::Up if mode == InputMode::Command => {
                if !self.command_history.is_empty() {
                    let next = match self.command_hist_idx {
                        None => self.command_history.len() - 1,
                        Some(i) => i.saturating_sub(1),
                    };
                    self.command_hist_idx = Some(next);
                    self.command_input = self.command_history[next].clone();
                }
            }
            KeyCode::Down if mode == InputMode::Command => {
                if let Some(i) = self.command_hist_idx {
                    if i + 1 < self.command_history.len() {
                        self.command_hist_idx = Some(i + 1);
                        self.command_input = self.command_history[i + 1].clone();
                    } else {
                        self.command_hist_idx = None;
                        self.command_input.clear();
                    }
                }
            }
            KeyCode::Tab if mode == InputMode::Command => {
                self.autocomplete_command();
            }
            KeyCode::Enter => {
                self.input_mode = InputMode::Normal;
                match mode {
                    InputMode::Command => {
                        let cmd = self.command_input.clone();
                        self.execute_command(&cmd);
                    }
                    InputMode::LiveSource => {
                        let src = self.live_source.clone();
                        self.start_live_stream(&src);
                    }
                    InputMode::ToolSearch => {
                        self.tool_selected = 0;
                        self.reseed_tool_args();
                    }
                    InputMode::OntologySearch => self.refresh_ontology(),
                    InputMode::ToolArgs | InputMode::ConvertJob | InputMode::Normal => {}
                }
            }
            KeyCode::Backspace => {
                match mode {
                    InputMode::Command => { self.command_input.pop(); }
                    InputMode::LiveSource => { self.live_source.pop(); }
                    InputMode::ToolSearch => {
                        self.tool_filter.pop();
                        self.tool_selected = 0;
                        self.reseed_tool_args();
                    }
                    InputMode::ToolArgs => { self.tool_args.pop(); }
                    InputMode::ConvertJob => { self.convert_job.pop(); }
                    InputMode::OntologySearch => {
                        self.onto_query.pop();
                        self.refresh_ontology();
                    }
                    InputMode::Normal => {}
                }
            }
            KeyCode::Char(c) => {
                match mode {
                    InputMode::Command => self.command_input.push(c),
                    InputMode::LiveSource => self.live_source.push(c),
                    InputMode::ToolSearch => {
                        self.tool_filter.push(c);
                        self.tool_selected = 0;
                        self.reseed_tool_args();
                    }
                    InputMode::ToolArgs => self.tool_args.push(c),
                    InputMode::ConvertJob => self.convert_job.push(c),
                    InputMode::OntologySearch => {
                        self.onto_query.push(c);
                        self.refresh_ontology();
                    }
                    InputMode::Normal => {}
                }
            }
            _ => {}
        }
    }

    fn handle_player_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Char('a') => {
                self.show_agent_dock = !self.show_agent_dock;
                self.video_cache.clear();
                return;
            }
            KeyCode::Char('J') => {
                self.dock_raw_json = !self.dock_raw_json;
                return;
            }
            KeyCode::Char('I') => {
                self.show_stats = !self.show_stats;
                self.video_cache.clear();
                return;
            }
            KeyCode::Char('w') => {
                self.show_audio_dock = !self.show_audio_dock;
                if let Some(pl) = &self.player {
                    if pl.has_audio() {
                        pl.set_audio_visualization(self.show_audio_dock || !pl.has_video());
                    }
                }
                self.video_cache.clear();
                self.say(format!("audio spectrum dock {}", if self.show_audio_dock { "on" } else { "off" }));
                return;
            }
            KeyCode::Char('y') => {
                if self.show_command_output {
                    if let Some(out) = self.command_output_raw.clone() {
                        self.pending_osc52 = Some(out);
                        self.say("copied command output via OSC 52");
                    }
                } else if let Some(pl) = &self.player {
                    let st = serde_json::to_string_pretty(&pl.status()).unwrap_or_default();
                    self.pending_osc52 = Some(st);
                    self.say("copied live player status JSON via OSC 52");
                }
                return;
            }
            KeyCode::Char('A') => {
                self.set_ab_in();
                return;
            }
            KeyCode::Char('B') => {
                self.set_ab_out();
                return;
            }
            KeyCode::Char('C') => {
                self.clear_ab_loop();
                return;
            }
            KeyCode::Char('X') => {
                self.inspect_ab_range();
                return;
            }
            KeyCode::PageUp if self.show_command_output => {
                self.command_output_scroll = self.command_output_scroll.saturating_sub(5);
                return;
            }
            KeyCode::PageDown if self.show_command_output => {
                self.command_output_scroll = self.command_output_scroll.saturating_add(5);
                return;
            }
            KeyCode::Char('u') => {
                self.cycle_subtitles();
                return;
            }
            KeyCode::Char('v') => {
                self.renderer = self.renderer.next();
                self.video_cache.clear();
                self.say(format!("renderer: {}", self.renderer.name()));
                return;
            }
            KeyCode::Char('z') => {
                self.video_cache.scale = self.video_cache.scale.toggle();
                self.video_cache.clear();
                self.say(format!("video scale: {}", self.video_cache.scale.name()));
                return;
            }
            KeyCode::Char('P') => {
                self.open_playlist_modal();
                return;
            }
            KeyCode::Char('n') | KeyCode::Char('>') => {
                self.next_playlist_item();
                return;
            }
            KeyCode::Char('N') | KeyCode::Char('<') => {
                self.prev_playlist_item();
                return;
            }
            KeyCode::Char('{') => {
                self.jump_timeline_marker(false);
                return;
            }
            KeyCode::Char('}') => {
                self.jump_timeline_marker(true);
                return;
            }
            _ => {}
        }
        let Some(pl) = self.player.clone() else { return };
        match code {
            KeyCode::Char(' ') | KeyCode::Char('k') => pl.toggle(),
            KeyCode::Left => pl.seek_by(-5.0),
            KeyCode::Right => pl.seek_by(5.0),
            KeyCode::Char('j') => pl.seek_by(-10.0),
            KeyCode::Char('l') => pl.seek_by(10.0),
            KeyCode::Char(',') => {
                let step = pl.info().video.as_ref().map(|v| v.fps).filter(|f| *f > 0.0).map_or(1.0 / 30.0, |f| 1.0 / f);
                pl.pause();
                pl.seek_by(-step);
            }
            KeyCode::Char('.') => {
                let step = pl.info().video.as_ref().map(|v| v.fps).filter(|f| *f > 0.0).map_or(1.0 / 30.0, |f| 1.0 / f);
                pl.pause();
                pl.seek_by(step);
            }
            KeyCode::Home => pl.seek(0.0),
            KeyCode::Char('[') => {
                let cur = pl.playback_rate().abs();
                let next = SPEEDS.iter().rev().copied().find(|&s| s < cur).unwrap_or(SPEEDS[0]);
                let sign = if pl.playback_rate() < 0.0 { -1.0 } else { 1.0 };
                if let Err(e) = pl.play_at_rate(next * sign) { self.say(e.message); } else { self.say(format!("rate {}×", next * sign)); }
            }
            KeyCode::Char(']') => {
                let cur = pl.playback_rate().abs();
                let next = SPEEDS.iter().copied().find(|&s| s > cur).unwrap_or(*SPEEDS.last().unwrap());
                let sign = if pl.playback_rate() < 0.0 { -1.0 } else { 1.0 };
                if let Err(e) = pl.play_at_rate(next * sign) { self.say(e.message); } else { self.say(format!("rate {}×", next * sign)); }
            }
            KeyCode::Char('H') => {
                let r = pl.playback_rate();
                let next = if r >= 0.0 { -1.0 } else { -SPEEDS.iter().copied().find(|&s| s > r.abs()).unwrap_or(4.0) };
                if let Err(e) = pl.play_at_rate(next) { self.say(e.message); } else { self.say(format!("rate {next}×")); }
            }
            KeyCode::Char('L') => {
                let r = pl.playback_rate();
                let next = if r <= 0.0 { 1.0 } else { SPEEDS.iter().copied().find(|&s| s > r.abs()).unwrap_or(4.0) };
                if let Err(e) = pl.play_at_rate(next) { self.say(e.message); } else { self.say(format!("rate {next}×")); }
            }
            KeyCode::Up | KeyCode::Char('+') | KeyCode::Char('=') => {
                let v = (pl.volume() + 0.05).min(2.0);
                pl.set_volume(v);
                self.say(format!("volume {}%", (v * 100.0).round()));
            }
            KeyCode::Down | KeyCode::Char('-') => {
                let v = (pl.volume() - 0.05).max(0.0);
                pl.set_volume(v);
                self.say(format!("volume {}%", (v * 100.0).round()));
            }
            KeyCode::Char('m') => {
                let on = !pl.muted();
                pl.set_muted(on);
                self.say(if on { "muted" } else { "unmuted" });
            }
            KeyCode::Char('r') => {
                let on = !pl.looping();
                pl.set_looping(on);
                self.say(format!("repeat {}", if on { "on" } else { "off" }));
            }
            KeyCode::Char('s') => {
                if let Err(e) = self.save_snapshot(None) {
                    self.say(e.message);
                }
            }
            KeyCode::Char(c @ '0'..='9') => {
                if let Some(d) = pl.info().duration {
                    pl.seek(d * (c as u8 - b'0') as f64 / 10.0);
                }
            }
            _ => {}
        }
    }

    fn handle_analyze_key(&mut self, code: KeyCode) {
        let Some(path) = self.active_path.clone() else {
            if matches!(code, KeyCode::Char('p' | 'd' | 'e' | 'c' | 't')) {
                self.say("open media first with `:open <path>`");
            }
            return;
        };
        match code {
            KeyCode::Char('p') => self.spawn_tool(BgKind::Analyze, "probe".into(), json!({ "path": path })),
            KeyCode::Char('d') => self.spawn_tool(BgKind::Analyze, "analyze".into(), json!({ "input": path, "level": "digest" })),
            KeyCode::Char('e') => self.spawn_tool(BgKind::Analyze, "analyze".into(), json!({ "input": path, "level": "events" })),
            KeyCode::Char('c') => self.spawn_tool(BgKind::Analyze, "chunk".into(), json!({ "input": path, "mode": "scene" })),
            KeyCode::Char('t') => self.spawn_tool(BgKind::Analyze, "chunk".into(), json!({ "input": path, "mode": "time", "seconds": 5 })),
            KeyCode::Char('m') => {
                if let Some(item) = self.analyze_items.get(self.analyze_selected).cloned() {
                    let parsed = serde_json::from_str::<Value>(&item.detail).ok();
                    let args = if let Some(id) = parsed.as_ref().and_then(|v| v.get("id")).and_then(Value::as_str) {
                        json!({ "input": path, "id": id, "frames": 2 })
                    } else {
                        let t_end = parsed
                            .as_ref()
                            .and_then(|v| v.get("t_end").or_else(|| v.get("to")).or_else(|| v.get("end")).and_then(Value::as_f64))
                            .filter(|&e| e > item.time)
                            .unwrap_or(item.time + 2.0);
                        json!({ "input": path, "t": item.time, "t_end": t_end, "frames": 2 })
                    };
                    self.spawn_tool(BgKind::CommandTool, "chunk_media".into(), args);
                } else {
                    self.say("run [p]/[d]/[e]/[c]/[t] first to pick a timeline item");
                }
            }
            KeyCode::Char('a') => {
                if let Some(item) = self.analyze_items.get(self.analyze_selected).cloned() {
                    let parsed = serde_json::from_str::<Value>(&item.detail).ok();
                    let t_end = parsed
                        .as_ref()
                        .and_then(|v| v.get("t_end").or_else(|| v.get("to")).or_else(|| v.get("end")).and_then(Value::as_f64))
                        .filter(|&e| e > item.time + 0.05)
                        .or_else(|| {
                            self.analyze_items
                                .get(self.analyze_selected + 1)
                                .map(|n| n.time)
                                .filter(|&e| e > item.time + 0.05)
                        })
                        .unwrap_or(item.time + 2.0);
                    self.ab_loop = (Some(item.time), Some(t_end));
                    if let Some(pl) = &self.player {
                        pl.seek(item.time);
                    }
                    self.tab = Tab::Player;
                    self.say(format!("A–B loop: {}–{} ({})", fmt_time(item.time), fmt_time(t_end), item.label));
                } else {
                    self.say("run [p]/[d]/[e]/[c]/[t] first to pick a timeline item");
                }
            }
            KeyCode::Char('J') => self.analyze_show_json = !self.analyze_show_json,
            KeyCode::Char('y') => {
                if !self.analyze_json.is_empty() {
                    self.pending_osc52 = Some(self.analyze_json.clone());
                    self.say("copied analysis JSON via OSC 52");
                }
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if self.analyze_show_json {
                    self.analyze_scroll = self.analyze_scroll.saturating_sub(1);
                } else {
                    self.analyze_selected = self.analyze_selected.saturating_sub(1);
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.analyze_show_json {
                    self.analyze_scroll = self.analyze_scroll.saturating_add(1);
                } else if self.analyze_selected + 1 < self.analyze_items.len() {
                    self.analyze_selected += 1;
                }
            }
            KeyCode::PageUp => self.analyze_scroll = self.analyze_scroll.saturating_sub(10),
            KeyCode::PageDown => self.analyze_scroll = self.analyze_scroll.saturating_add(10),
            KeyCode::Enter => {
                if let Some(item) = self.analyze_items.get(self.analyze_selected).cloned() {
                    if let Some(pl) = &self.player {
                        pl.seek(item.time);
                        self.tab = Tab::Player;
                        self.say(format!("seeked to {} ({})", fmt_time(item.time), item.label));
                    }
                }
            }
            _ => {}
        }
    }

    fn handle_live_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Char('i') => self.input_mode = InputMode::LiveSource,
            KeyCode::Enter | KeyCode::Char('s') => {
                let src = self.live_source.clone();
                self.start_live_stream(&src);
            }
            KeyCode::Char('x') => self.close_live_stream(),
            KeyCode::Char('v') => {
                self.renderer = self.renderer.next();
                self.video_cache.clear();
                self.say(format!("renderer: {}", self.renderer.name()));
            }
            KeyCode::Char('z') => {
                self.video_cache.scale = self.video_cache.scale.toggle();
                self.video_cache.clear();
                self.say(format!("video scale: {}", self.video_cache.scale.name()));
            }
            KeyCode::Char('R') => {
                let Some(id) = self.live_session.clone() else {
                    self.say("start a live stream first (press s or `:watch <source>`)");
                    return;
                };
                let t0 = Instant::now();
                if self.live_recording.is_some() {
                    match ironav_engine::call_tool("stream_configure", &json!({ "session": id, "stop_recording": true })) {
                        Ok(_) => {
                            let prev = self.live_recording.take().unwrap_or_default();
                            self.record_event("stream_configure", "stop_recording", true, t0.elapsed().as_millis() as u64, None);
                            self.say(format!("stopped recording {prev}"));
                        }
                        Err(e) => {
                            self.record_event("stream_configure", "stop_recording", false, t0.elapsed().as_millis() as u64, Some(e.message.clone()));
                            self.say(e.message);
                        }
                    }
                } else {
                    let out = format!("ironav-live-{id}.ts");
                    match ironav_engine::call_tool("stream_configure", &json!({ "session": id, "record": out, "overwrite": true })) {
                        Ok(_) => {
                            self.live_recording = Some(out.clone());
                            self.record_event("stream_configure", &out, true, t0.elapsed().as_millis() as u64, None);
                            self.say(format!("recording live stream to {out}"));
                        }
                        Err(e) => {
                            self.record_event("stream_configure", &out, false, t0.elapsed().as_millis() as u64, Some(e.message.clone()));
                            self.say(e.message);
                        }
                    }
                }
            }
            KeyCode::Char('S') => {
                if let Err(e) = self.save_snapshot(None) {
                    self.say(e.message);
                }
            }
            KeyCode::Char('g') => self.show_live_status(),
            KeyCode::Char('K') => self.export_live_clip(None),
            KeyCode::Char('d') => {
                let t0 = Instant::now();
                match ironav_engine::call_tool("devices", &json!({})) {
                    Ok(v) => {
                        self.record_event("devices", "live", true, t0.elapsed().as_millis() as u64, None);
                        self.live_events.push_front(format!("devices: {}", serde_json::to_string_pretty(&v).unwrap_or_default()));
                        self.say("listed capture devices");
                    }
                    Err(e) => self.say(e.message),
                }
            }
            KeyCode::Char('c') => {
                if let Some(id) = self.live_session.clone() {
                    let t0 = Instant::now();
                    match ironav_engine::call_tool("stream_chunks", &json!({ "session": id, "mode": "time", "seconds": 5 })) {
                        Ok(v) => {
                            self.record_event("stream_chunks", &id, true, t0.elapsed().as_millis() as u64, None);
                            self.live_events.push_front(format!("chunks: {}", v));
                        }
                        Err(e) => self.say(e.message),
                    }
                }
            }
            KeyCode::Char('y') => {
                let text = self
                    .live_events
                    .front()
                    .cloned()
                    .unwrap_or_else(|| self.live_status.clone());
                if !text.is_empty() {
                    self.pending_osc52 = Some(text);
                    self.say("copied latest live observation via OSC 52");
                }
            }
            KeyCode::Up | KeyCode::Char('k') => self.live_scroll = self.live_scroll.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.live_scroll = self.live_scroll.saturating_add(1),
            KeyCode::PageUp => self.live_scroll = self.live_scroll.saturating_sub(10),
            KeyCode::PageDown => self.live_scroll = self.live_scroll.saturating_add(10),
            _ => {}
        }
    }

    fn handle_tools_key(&mut self, code: KeyCode) {
        let len = self.filtered_tools().len();
        match code {
            KeyCode::Char('/') => self.input_mode = InputMode::ToolSearch,
            KeyCode::Char('f') => {
                self.tool_read_only = !self.tool_read_only;
                self.tool_selected = 0;
                self.reseed_tool_args();
                self.say(if self.tool_read_only { "tools filter: read-only only" } else { "tools filter: all tools" });
            }
            KeyCode::Char('i') => self.input_mode = InputMode::ToolArgs,
            KeyCode::Char('S') => self.tool_show_schema = !self.tool_show_schema,
            KeyCode::Char('r') => {
                self.reseed_tool_args();
                self.say("reset tool arguments to defaults");
            }
            KeyCode::Char('y') => {
                if !self.tool_output.is_empty() {
                    let full = self.tool_output_raw.clone();
                    self.pending_osc52 = Some(full);
                    self.say("copied tool JSON output via OSC 52");
                }
            }
            KeyCode::Char('c') => {
                if let Some(t) = self.selected_tool() {
                    let compact = serde_json::from_str::<Value>(&self.tool_args)
                        .ok()
                        .and_then(|v| serde_json::to_string(&v).ok())
                        .unwrap_or_else(|| self.tool_args.trim().to_string());
                    let cli = if compact.is_empty() || compact == "{}" {
                        format!("ironav call {}", t.name)
                    } else {
                        format!("ironav call {} '{}'", t.name, compact.replace('\'', "'\\''"))
                    };
                    self.pending_osc52 = Some(cli);
                    self.say("copied `ironav call` CLI via OSC 52");
                }
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if self.tool_selected > 0 {
                    self.tool_selected -= 1;
                    self.reseed_tool_args();
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.tool_selected + 1 < len {
                    self.tool_selected += 1;
                    self.reseed_tool_args();
                }
            }
            KeyCode::PageUp => self.tool_scroll = self.tool_scroll.saturating_sub(8),
            KeyCode::PageDown => self.tool_scroll = self.tool_scroll.saturating_add(8),
            KeyCode::Enter | KeyCode::Char('R') => {
                let Some(t) = self.selected_tool() else { return };
                match serde_json::from_str::<Value>(&self.tool_args) {
                    Ok(v) => self.spawn_tool(BgKind::Tool, t.name.to_string(), v),
                    Err(e) => {
                        let err = serde_json::to_string_pretty(&json!({ "ok": false, "error": { "code": "invalid-argument", "message": format!("Invalid JSON: {e}") } })).unwrap_or_default();
                        self.tool_output_raw = err.clone();
                        self.tool_output = err;
                    }
                }
            }
            _ => {}
        }
    }

    fn handle_convert_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Char('i') => self.input_mode = InputMode::ConvertJob,
            KeyCode::Char('p') => match serde_json::from_str::<Value>(&self.convert_job) {
                Ok(v) => self.spawn_tool(BgKind::ConvertPlan, "plan".into(), v),
                Err(e) => self.convert_output = format!("Invalid Job JSON: {e}"),
            },
            KeyCode::Char('r') => match serde_json::from_str::<Value>(&self.convert_job) {
                Ok(v) => self.spawn_tool(BgKind::ConvertRun, "run".into(), v),
                Err(e) => self.convert_output = format!("Invalid Job JSON: {e}"),
            },
            KeyCode::Char('P') => self.apply_convert_preset(),
            KeyCode::Char('y') => {
                if let Ok(j) = serde_json::from_str::<Job>(&self.convert_job) {
                    self.pending_osc52 = Some(job_cli_line(&j));
                    self.say("copied equivalent CLI command via OSC 52");
                }
            }
            KeyCode::Char('Y') => {
                if !self.convert_job.is_empty() {
                    self.pending_osc52 = Some(self.convert_job.clone());
                    self.say("copied Job JSON via OSC 52");
                }
            }
            KeyCode::Up | KeyCode::Char('k') => self.convert_scroll = self.convert_scroll.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.convert_scroll = self.convert_scroll.saturating_add(1),
            KeyCode::PageUp => self.convert_scroll = self.convert_scroll.saturating_sub(10),
            KeyCode::PageDown => self.convert_scroll = self.convert_scroll.saturating_add(10),
            _ => {}
        }
    }

    fn handle_ontology_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Char('/') => self.input_mode = InputMode::OntologySearch,
            KeyCode::Char('k') => {
                self.onto_kind_idx = (self.onto_kind_idx + 1) % (Kind::ALL.len() + 1);
                self.refresh_ontology();
            }
            KeyCode::Up => {
                if self.onto_selected > 0 {
                    self.onto_selected -= 1;
                    self.refresh_ontology_detail();
                }
            }
            KeyCode::Down => {
                if self.onto_selected + 1 < self.onto_results.len() {
                    self.onto_selected += 1;
                    self.refresh_ontology_detail();
                }
            }
            KeyCode::Char('y') => {
                if !self.onto_detail.is_empty() {
                    self.pending_osc52 = Some(self.onto_detail.clone());
                    self.say("copied ontology JSON via OSC 52");
                }
            }
            KeyCode::PageUp => self.onto_scroll = self.onto_scroll.saturating_sub(8),
            KeyCode::PageDown => self.onto_scroll = self.onto_scroll.saturating_add(8),
            _ => {}
        }
    }

    fn handle_agent_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Char('y') => {
                let cfg = match &self.link {
                    Some(l) => l.mcp_config("ironav-tui"),
                    None => mcp_server_config("ironav", None),
                };
                self.pending_osc52 = Some(serde_json::to_string_pretty(&cfg).unwrap_or_default());
                self.say("copied MCP config via terminal clipboard (OSC 52)");
            }
            KeyCode::Up | KeyCode::Char('k') => self.agent_scroll = self.agent_scroll.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.agent_scroll = self.agent_scroll.saturating_add(1),
            KeyCode::PageUp => self.agent_scroll = self.agent_scroll.saturating_sub(10),
            KeyCode::PageDown => self.agent_scroll = self.agent_scroll.saturating_add(10),
            _ => {}
        }
    }

    // ---- Rendering -----------------------------------------------------------------------------

    pub fn draw(&mut self, f: &mut Frame) {
        let [header, body, footer] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Min(3),
            Constraint::Length(1),
        ])
        .areas(f.area());

        self.pending_graphic = None;
        self.draw_header(f, header);
        let (tab_body, cmd_drawer) = if self.show_command_output && self.command_output.is_some() && body.height >= 10 {
            let dh = (body.height / 3).clamp(6, 12);
            let [tb, dr] = Layout::vertical([Constraint::Min(4), Constraint::Length(dh)]).areas(body);
            (tb, Some(dr))
        } else {
            (body, None)
        };
        match self.tab {
            Tab::Player => self.draw_player_tab(f, tab_body),
            Tab::Analyze => self.draw_analyze_tab(f, tab_body),
            Tab::Live => self.draw_live_tab(f, tab_body),
            Tab::Tools => self.draw_tools_tab(f, tab_body),
            Tab::Convert => self.draw_convert_tab(f, tab_body),
            Tab::Ontology => self.draw_ontology_tab(f, tab_body),
            Tab::Agent => self.draw_agent_tab(f, tab_body),
        }
        if let (Some(drawer), Some(text)) = (cmd_drawer, self.command_output.as_deref()) {
            f.render_widget(
                Paragraph::new(text)
                    .block(
                        Block::default()
                            .title(" Command Output ([Esc/O] close  [PgUp/PgDn] scroll  [y] copy) ")
                            .borders(Borders::ALL)
                            .border_style(Style::new().fg(Color::Yellow)),
                    )
                    .scroll((self.command_output_scroll, 0))
                    .wrap(Wrap { trim: false }),
                drawer,
            );
        }
        if self.picker.open {
            self.pending_graphic = None;
            self.draw_file_picker(f, body);
        }
        if self.show_playlist {
            self.pending_graphic = None;
            self.draw_playlist_modal(f, body);
        }
        if self.show_help {
            self.pending_graphic = None;
            self.draw_help_overlay(f, body);
        }
        self.draw_footer(f, footer);
    }

    fn draw_help_overlay(&self, f: &mut Frame, area: Rect) {
        let w = (area.width * 4 / 5).clamp(50.min(area.width), area.width);
        let h = (area.height * 4 / 5).clamp(12.min(area.height), area.height);
        let modal = Rect {
            x: area.x + area.width.saturating_sub(w) / 2,
            y: area.y + area.height.saturating_sub(h) / 2,
            width: w,
            height: h,
        };
        f.render_widget(Clear, modal);
        let lines = vec![
            Line::from(Span::styled("Global", Style::new().fg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD))),
            Line::from("  Tab / Shift-Tab / F1–F7   Switch tabs (1:Player 2:Analyze 3:Live 4:Tools 5:Convert 6:Ontology 7:Agent)"),
            Line::from("  o                         Policy-aware file browser (respects IRONAV_ROOTS, m toggles media filter)"),
            Line::from("  :                         Command bar (seek to=5 | rate 2 | open FILE/URL | watch SRC | sub SRT | load-job/save-job | !<tool> {json})"),
            Line::from("  M                         Toggle live loopback MCP attach listener (ironav mcp --attach)"),
            Line::from("  ? / Esc / q               Toggle help / close modal / quit"),
            Line::from(""),
            Line::from(Span::styled("1:Player & 3:Live Video", Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD))),
            Line::from("  Space / k                 Play / Pause    |  ←/→ (±5s)  j/l (±10s)  ,/. (±1 frame)  {/} (scene markers)  0–9 (jump %)"),
            Line::from("  [/]  H/L                  Speed / shuttle |  ↑/↓ vol  m mute  r repeat  s/S snapshot PNG  drag seek bar"),
            Line::from("  A / B / C / X             Set A–B loop in / out / clear / inspect [A,B] range via chunk_media"),
            Line::from("  v / z / P                 Cycle 7 video renderers · zoom fit/fill · interactive playlist modal (n/N next/prev)"),
            Line::from("  u / w / I / a / J         Subtitles / audio spectrum dock / Stats HUD / Agent Dock / raw status JSON"),
            Line::from(""),
            Line::from(Span::styled("Agent Workbench (2:Analyze · 3:Live · 4:Tools · 5:Convert · 6:Ontology · 7:Agent)", Style::new().fg(Color::Green).add_modifier(Modifier::BOLD))),
            Line::from("  2:Analyze                 p probe · d digest · e events · c scene chunks · t time chunks · m chunk_media · a loop A–B · Enter seek · y copy"),
            Line::from("  3:Live                    i edit source · s/Enter watch · R record · K export clip · S snap · g status · c chunks · d devices · y copy · x close"),
            Line::from("  4:Tools                   / filter · f read-only · i edit args · r reset · Enter/R run · S Schema · c CLI · y JSON · x cancel"),
            Line::from("  5:Convert                 i edit Job JSON · P cycle codec presets · p plan (dry-run) · r run · y CLI · Y Job JSON"),
            Line::from("  6:Ontology / 7:Agent      / search · k kind · y copy JSON / MCP config via OSC 52 · M toggle MCP attach"),
        ];
        f.render_widget(
            Paragraph::new(lines)
                .block(
                    Block::default()
                        .title(" IronAV Agentic TUI — Keybindings & Commands (? or Esc to close) ")
                        .borders(Borders::ALL)
                        .border_style(Style::new().fg(Color::Rgb(249, 115, 22))),
                )
                .wrap(Wrap { trim: false }),
            modal,
        );
    }

    fn draw_file_picker(&mut self, f: &mut Frame, area: Rect) {
        let w = (area.width * 3 / 4).clamp(40.min(area.width), area.width);
        let h = (area.height * 3 / 4).clamp(8.min(area.height), area.height);
        let modal = Rect {
            x: area.x + area.width.saturating_sub(w) / 2,
            y: area.y + area.height.saturating_sub(h) / 2,
            width: w,
            height: h,
        };
        f.render_widget(Clear, modal);
        let filter_tag = if self.picker.media_only { "media only" } else { "all files" };
        let title = format!(" Open Media — {}  ([m] {filter_tag}  [Enter] open  [Esc] close) ", self.picker.dir.display());
        let block = Block::default().title(title).borders(Borders::ALL).border_style(Style::new().fg(Color::Rgb(249, 115, 22)));
        self.picker_list_rect = block.inner(modal);
        let items: Vec<ListItem> = self
            .picker
            .entries
            .iter()
            .map(|e| {
                if e.is_dir {
                    ListItem::new(Line::from(Span::styled(format!("📁 {}/", e.name), Style::new().fg(Color::Cyan))))
                } else if e.is_media {
                    ListItem::new(Line::from(Span::styled(format!("▶ {}", e.name), Style::new().fg(Color::Green))))
                } else {
                    ListItem::new(Line::from(Span::styled(format!("  {}", e.name), Style::new().fg(Color::DarkGray))))
                }
            })
            .collect();
        let count = items.len();
        let mut state = ListState::default().with_selected((count > 0).then(|| self.picker.selected.min(count - 1)));
        f.render_stateful_widget(
            List::new(items)
                .block(block)
                .highlight_style(Style::new().fg(Color::Black).bg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD)),
            modal,
            &mut state,
        );
        self.picker_list_offset = state.offset();
    }

    fn draw_playlist_modal(&mut self, f: &mut Frame, area: Rect) {
        let w = (area.width * 3 / 4).clamp(44.min(area.width), area.width);
        let h = (area.height * 3 / 4).clamp(8.min(area.height), area.height);
        let modal = Rect {
            x: area.x + area.width.saturating_sub(w) / 2,
            y: area.y + area.height.saturating_sub(h) / 2,
            width: w,
            height: h,
        };
        f.render_widget(Clear, modal);
        let title = format!(" Playlist ({} items)  ([Enter/click] play  [d] remove  [Esc/P] close) ", self.playlist.len());
        let block = Block::default().title(title).borders(Borders::ALL).border_style(Style::new().fg(Color::Yellow));
        self.playlist_list_rect = block.inner(modal);
        let items: Vec<ListItem> = self
            .playlist
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let playing = i == self.playlist_idx && !self.playlist_detached;
                let marker = if playing { "▶ " } else { "  " };
                let style = if playing { Style::new().fg(Color::Green).add_modifier(Modifier::BOLD) } else { Style::new().fg(Color::White) };
                ListItem::new(Line::from(Span::styled(format!("{marker}{}. {p}", i + 1), style)))
            })
            .collect();
        let count = items.len();
        let mut state = ListState::default().with_selected((count > 0).then(|| self.playlist_cursor.min(count - 1)));
        f.render_stateful_widget(
            List::new(items)
                .block(block)
                .highlight_style(Style::new().fg(Color::Black).bg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD)),
            modal,
            &mut state,
        );
        self.playlist_list_offset = state.offset();
    }

    fn draw_header(&mut self, f: &mut Frame, area: Rect) {
        let badge_w = if area.width < 92 { 14 } else { 24 };
        let [tabs_area, badge_area] = Layout::horizontal([Constraint::Min(20), Constraint::Length(badge_w)]).areas(area);
        self.header_tabs_rect = tabs_area;
        self.header_badge_rect = badge_area;
        let titles: Vec<Line> = Tab::ALL.iter().map(|t| Line::from(t.title())).collect();
        let tabs = Tabs::new(titles)
            .select(self.tab.index())
            .style(Style::new().fg(Color::DarkGray))
            .highlight_style(Style::new().fg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD))
            .divider("│");
        f.render_widget(tabs, tabs_area);

        let badge = if let Some(link) = &self.link {
            let label = if area.width < 92 {
                format!(" MCP:{} ", link.port())
            } else {
                format!(" MCP :{} ({}) ", link.port(), link.call_count())
            };
            Span::styled(label, Style::new().fg(Color::Black).bg(Color::Green).add_modifier(Modifier::BOLD))
        } else {
            Span::styled(" MCP off (M) ", Style::new().fg(Color::DarkGray))
        };
        f.render_widget(Paragraph::new(Line::from(badge).right_aligned()), badge_area);
    }

    fn draw_player_tab(&mut self, f: &mut Frame, area: Rect) {
        let show_dock = self.show_agent_dock && area.width >= 78;
        let (main_area, dock_area) = if show_dock {
            let [l, r] = Layout::horizontal([Constraint::Min(40), Constraint::Length(36)]).areas(area);
            (l, Some(r))
        } else {
            (area, None)
        };

        let [canvas, info_area, bar_area] = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .areas(main_area);

        self.video_rect = canvas;
        self.bar_rect = bar_area;
        self.pending_graphic = None;
        let status = self.player.as_ref().map(|p| p.status());

        if let Some(pl) = self.player.clone() {
            let st = status.as_ref().unwrap();
            let pos = pl.position();
            if pl.has_video() {
                if let Some(fr) = pl.frame() {
                    self.last_frame = Some(fr);
                }
                let (video_region, audio_strip) = if self.show_audio_dock && pl.has_audio() && canvas.height >= 12 {
                    let [vr, ar] = Layout::vertical([Constraint::Min(6), Constraint::Length(6)]).areas(canvas);
                    (vr, Some(ar))
                } else {
                    (canvas, None)
                };
                let sub_lines: Vec<String> = self
                    .subtitles
                    .as_ref()
                    .map(|track| {
                        let (cue, _) = track.at(pos);
                        cue.lines().map(str::to_string).collect()
                    })
                    .unwrap_or_default();
                let (hud_strip, rest_canvas) = if self.show_stats && self.renderer.is_pixel_protocol() && video_region.height >= 6 {
                    let [hc, rc] = Layout::vertical([Constraint::Length(3), Constraint::Min(3)]).areas(video_region);
                    (Some(hc), rc)
                } else {
                    (None, video_region)
                };
                let (video_canvas, sub_strip) = if self.renderer.is_pixel_protocol() && !sub_lines.is_empty() && rest_canvas.height >= 4 {
                    let strip_h = sub_lines.len().min(2) as u16;
                    let [vc, sc] = Layout::vertical([Constraint::Min(2), Constraint::Length(strip_h)]).areas(rest_canvas);
                    (vc, Some(sc))
                } else {
                    (rest_canvas, None)
                };
                if let Some(fr) = &self.last_frame {
                    self.pending_graphic = draw_video(f, fr, &mut self.video_cache, self.renderer, video_canvas);
                } else {
                    f.render_widget(Paragraph::new("Buffering video frame…").centered().style(Style::new().fg(Color::DarkGray)), video_canvas);
                }
                if let Some(hc) = hud_strip {
                    self.draw_stats_hud(f, st, hc, false);
                } else if self.show_stats && video_region.width >= 36 && video_region.height >= 6 {
                    let hud_rect = Rect {
                        x: video_region.x + 1,
                        y: video_region.y + 1,
                        width: 54.min(video_region.width.saturating_sub(2)),
                        height: 6.min(video_region.height.saturating_sub(2)),
                    };
                    self.draw_stats_hud(f, st, hud_rect, true);
                }
                if let Some(sc) = sub_strip {
                    let text: Vec<Line> = sub_lines
                        .iter()
                        .take(sc.height as usize)
                        .map(|l| Line::from(Span::styled(format!(" {l} "), Style::new().fg(Color::Yellow).bg(Color::Black).add_modifier(Modifier::BOLD))).centered())
                        .collect();
                    f.render_widget(Paragraph::new(text).style(Style::new().bg(Color::Black)), sc);
                } else if !self.renderer.is_pixel_protocol() && !sub_lines.is_empty() {
                    let refs: Vec<&str> = sub_lines.iter().map(String::as_str).collect();
                    draw_subtitle_overlay(f, &refs, video_region);
                }
                if let Some(ar) = audio_strip {
                    draw_audio_visualizer(f, &pl, st, &mut self.spectrum, ar);
                }
            } else {
                draw_audio_visualizer(f, &pl, st, &mut self.spectrum, canvas);
            }

            let state = pl.state();
            let dur = pl.info().duration;
            let rate = pl.playback_rate();
            let icon = match state {
                State::Playing => "▶",
                State::Paused => "⏸",
                State::Buffering => "…",
                State::Ended => "■",
                State::Error => "✖",
            };
            let mut spans = vec![
                Span::styled(format!(" {icon} "), Style::new().fg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD)),
                Span::raw(format!("{} / {}", fmt_time(pos), dur.map_or("?".into(), fmt_time))),
                Span::styled(format!("  {rate}×"), Style::new().fg(if rate == 1.0 { Color::DarkGray } else { Color::Cyan })),
                Span::raw(format!("  vol {}%{}", (pl.volume() * 100.0).round(), if pl.muted() { " (muted)" } else { "" })),
                Span::styled(
                    if self.video_cache.scale == VideoScale::Fill {
                        format!("  [{}·fill]", self.renderer.name())
                    } else {
                        format!("  [{}]", self.renderer.name())
                    },
                    Style::new().fg(Color::Cyan),
                ),
            ];
            if let Some(lvl) = st["audio"]["level"].as_f64() {
                let (bars, col) = audio_meter(lvl);
                spans.push(Span::styled(format!("  {bars}"), Style::new().fg(col)));
            }
            if !self.sub_label.is_empty() {
                spans.push(Span::styled(format!("  sub:{}", self.sub_label), Style::new().fg(Color::Yellow)));
            }
            if let Some(v) = st["video"].as_object() {
                spans.push(Span::styled(
                    format!("  {} {}x{} via {}", v["codec"].as_str().unwrap_or(""), v["width"], v["height"], v["decoder"].as_str().unwrap_or("")),
                    Style::new().fg(Color::DarkGray),
                ));
                if v.get("color").and_then(|c| c["hdr"].as_bool()) == Some(true) {
                    let peak = v["color"]["tone_map_peak"].as_f64().map(|n| format!("HDR {}n", n.round() as u32)).unwrap_or_else(|| "HDR".into());
                    spans.push(Span::styled(format!("  {peak}"), Style::new().fg(Color::Magenta).add_modifier(Modifier::BOLD)));
                }
            }
            if self.playlist.len() > 1 && !self.playlist_detached {
                spans.push(Span::styled(format!("  [{}/{}]", self.playlist_idx + 1, self.playlist.len()), Style::new().fg(Color::Yellow)));
            }
            if let (Some(a), Some(b)) = self.ab_loop {
                spans.push(Span::styled(format!("  A–B {}–{}", fmt_time(a), fmt_time(b)), Style::new().fg(Color::Green).add_modifier(Modifier::BOLD)));
            } else if let Some(a) = self.ab_loop.0 {
                spans.push(Span::styled(format!("  A {}", fmt_time(a)), Style::new().fg(Color::Green)));
            }
            if pl.looping() {
                spans.push(Span::styled("  repeat", Style::new().fg(Color::Green)));
            }
            f.render_widget(Paragraph::new(Line::from(spans)), info_area);

            let frac = dur.filter(|d| *d > 0.0).map_or(0.0, |d| (pos / d).clamp(0.0, 1.0));
            let w = bar_area.width as usize;
            let filled = (frac * w as f64).round() as usize;
            let has_ab = self.ab_loop.0.is_some() || self.ab_loop.1.is_some();
            if (self.analyze_items.is_empty() && !has_ab) || dur.is_none_or(|d| d <= 0.0) || w == 0 {
                let track: String = (0..w).map(|i| if i < filled { '━' } else { '─' }).collect();
                f.render_widget(Paragraph::new(track).style(Style::new().fg(Color::Cyan)), bar_area);
            } else {
                let d = dur.unwrap();
                let to_col = |t: f64| ((t / d).clamp(0.0, 1.0) * (w.saturating_sub(1)) as f64).round() as usize;
                let mut markers = vec![false; w];
                for it in &self.analyze_items {
                    let col = to_col(it.time);
                    if col < w {
                        markers[col] = true;
                    }
                }
                let ab_a = self.ab_loop.0.map(to_col);
                let ab_b = self.ab_loop.1.map(to_col);
                let spans: Vec<Span> = (0..w)
                    .map(|i| {
                        if ab_a == Some(i) {
                            Span::styled("┣", Style::new().fg(Color::Green).add_modifier(Modifier::BOLD))
                        } else if ab_b == Some(i) {
                            Span::styled("┫", Style::new().fg(Color::Green).add_modifier(Modifier::BOLD))
                        } else if markers[i] {
                            Span::styled("◆", Style::new().fg(if i < filled { Color::Rgb(249, 115, 22) } else { Color::Yellow }))
                        } else if let (Some(a), Some(b)) = (ab_a, ab_b) {
                            if i > a && i < b {
                                Span::styled(if i < filled { "━" } else { "─" }, Style::new().fg(Color::Green))
                            } else if i < filled {
                                Span::styled("━", Style::new().fg(Color::Cyan))
                            } else {
                                Span::styled("─", Style::new().fg(Color::DarkGray))
                            }
                        } else if i < filled {
                            Span::styled("━", Style::new().fg(Color::Cyan))
                        } else {
                            Span::styled("─", Style::new().fg(Color::DarkGray))
                        }
                    })
                    .collect();
                f.render_widget(Paragraph::new(Line::from(spans)), bar_area);
            }
        } else {
            let welcome = vec![
                Line::from(""),
                Line::from(Span::styled("IronAV Agentic TUI", Style::new().fg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD))).centered(),
                Line::from("No media loaded. Press `o` to browse files, `:` then `open <file>`, or pass a file to `ironav tui <file>`.").centered(),
                Line::from("Switch tabs with `Tab` / `F1–F7` for Analyze, Live, Tools (30), Convert, Ontology, and Agent/MCP.").centered(),
            ];
            f.render_widget(Paragraph::new(welcome).style(Style::new().fg(Color::Gray)), canvas);
        }

        if let Some(dock) = dock_area {
            self.draw_agent_dock(f, dock, status.as_ref());
        }
    }

    fn draw_stats_hud(&self, f: &mut Frame, st: &Value, area: Rect, bordered: bool) {
        let vid = st["video"].as_object();
        let aud = st["audio"].as_object();
        let mut lines = Vec::new();
        if let Some(v) = vid {
            lines.push(Line::from(format!(
                "Video: {} {}x{} @ {:.2}fps · dec={} · rend={}",
                v["codec"].as_str().unwrap_or("?"),
                v["width"],
                v["height"],
                v["fps"].as_f64().unwrap_or(0.0),
                v["decoder"].as_str().unwrap_or("?"),
                self.renderer.name(),
            )));
            lines.push(Line::from(format!(
                "Frames: shown={} skipped={} queued={} · rate={}×",
                v["frames_shown"],
                v["frames_skipped"],
                v["frames_queued"],
                st["rate"]
            )));
            if let Some(c) = v.get("color").and_then(Value::as_object) {
                lines.push(Line::from(format!(
                    "Color: {} hdr={} peak={}",
                    c["transfer"].as_str().unwrap_or("sdr"),
                    c["hdr"],
                    c.get("tone_map_peak").map_or_else(|| "sdr".into(), Value::to_string)
                )));
            }
        }
        if let Some(a) = aud {
            lines.push(Line::from(format!(
                "Audio: {} {}Hz {}ch · queued={}ms",
                a["codec"].as_str().unwrap_or("?"),
                a["sample_rate"],
                a["channels"],
                a["queued_ms"]
            )));
        }
        if bordered {
            f.render_widget(Clear, area);
            f.render_widget(
                Paragraph::new(lines)
                    .block(Block::default().title(" Stats HUD (I) ").borders(Borders::ALL).border_style(Style::new().fg(Color::Cyan)))
                    .style(Style::new().fg(Color::White).bg(Color::Black)),
                area,
            );
        } else {
            f.render_widget(Paragraph::new(lines).style(Style::new().fg(Color::Cyan).bg(Color::Black)), area);
        }
    }

    fn draw_agent_dock(&self, f: &mut Frame, area: Rect, status: Option<&Value>) {
        let block = Block::default()
            .title(" Agent Dock (a) ")
            .borders(Borders::ALL)
            .border_style(Style::new().fg(if self.link.is_some() { Color::Green } else { Color::DarkGray }));
        let inner = block.inner(area);
        f.render_widget(block, area);
        if inner.height < 2 {
            return;
        }
        let mut lines: Vec<Line> = Vec::new();
        if let Some(link) = &self.link {
            lines.push(Line::from(vec![
                Span::styled("MCP: ", Style::new().add_modifier(Modifier::BOLD)),
                Span::styled(format!("ATTACHED :{}", link.port()), Style::new().fg(Color::Green)),
            ]));
            lines.push(Line::from(Span::styled(format!("{}={}", CONNECTION_ENV, link.connection_value()), Style::new().fg(Color::DarkGray))));
        } else {
            lines.push(Line::from(vec![
                Span::styled("MCP: ", Style::new().add_modifier(Modifier::BOLD)),
                Span::styled("off (press M to attach)", Style::new().fg(Color::DarkGray)),
            ]));
        }
        lines.push(Line::from(""));
        if let Some(st) = status {
            if self.dock_raw_json {
                lines.push(Line::from(Span::styled("Raw Player Status JSON (J):", Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD))));
                let pretty = serde_json::to_string_pretty(st).unwrap_or_default();
                for l in pretty.lines().take(inner.height.saturating_sub(5) as usize) {
                    lines.push(Line::from(Span::raw(l.to_string())));
                }
                f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
                return;
            }
            lines.push(Line::from(Span::styled("Live Player Status (J json):", Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD))));
            for key in ["state", "position", "duration", "rate", "volume", "muted"] {
                if let Some(val) = st.get(key) {
                    lines.push(Line::from(format!("  {key}: {val}")));
                }
            }
        }
        let events = self.combined_events();
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(format!("Activity ({}):", events.len()), Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD))));
        if events.is_empty() {
            lines.push(Line::from(Span::styled("  (none yet — press `:`)", Style::new().fg(Color::DarkGray))));
        } else {
            for ev in events.iter().take(12) {
                let col = if ev.ok { Color::Green } else { Color::Red };
                lines.push(Line::from(vec![
                    Span::styled(if ev.ok { "✓ " } else { "✖ " }, Style::new().fg(col)),
                    Span::raw(format!("{} {} ({}ms)", ev.tool, ev.detail, ev.ms)),
                ]));
            }
        }
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
    }

    fn draw_analyze_tab(&mut self, f: &mut Frame, area: Rect) {
        let [top, main] = Layout::vertical([Constraint::Length(3), Constraint::Min(3)]).areas(area);
        let status = match &self.bg_running {
            Some((_, name, _, msg)) => format!("Running {name}: {msg} (x to cancel)"),
            None => format!("Active media: {}  |  [p] probe  [d] digest  [e] events  [c] scenes  [t] time  [m] chunk_media  [a] loop A–B  [Enter] seek  [J] JSON", self.active_path.as_deref().unwrap_or("(none)")),
        };
        f.render_widget(
            Paragraph::new(status).block(Block::default().title(" Analyze & Seek ").borders(Borders::ALL)).wrap(Wrap { trim: true }),
            top,
        );

        if self.analyze_show_json || self.analyze_items.is_empty() {
            self.analyze_list_rect = Rect::default();
            let text = if self.analyze_json.is_empty() {
                "Press [p] Probe, [d] Analyze Digest, [e] Analyze Events, or [c] Scene Chunks to inspect media.\nDiscovered scenes/events become clickable timestamps that seek the live terminal video player."
            } else {
                &self.analyze_json
            };
            f.render_widget(
                Paragraph::new(text)
                    .block(Block::default().title(" Output (JSON) ").borders(Borders::ALL))
                    .scroll((self.analyze_scroll, 0))
                    .wrap(Wrap { trim: false }),
                main,
            );
            return;
        }

        let [left, right] = Layout::horizontal([Constraint::Percentage(45), Constraint::Percentage(55)]).areas(main);
        let list_block = Block::default().title(" Timeline (Enter/click → seek) ").borders(Borders::ALL);
        self.analyze_list_rect = list_block.inner(left);
        let items: Vec<ListItem> = self
            .analyze_items
            .iter()
            .map(|it| ListItem::new(format!("[{}] {}", fmt_time(it.time), it.label)))
            .collect();
        let mut state = ListState::default().with_selected(Some(self.analyze_selected.min(self.analyze_items.len().saturating_sub(1))));
        f.render_stateful_widget(
            List::new(items)
                .block(list_block)
                .highlight_style(Style::new().fg(Color::Black).bg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD)),
            left,
            &mut state,
        );
        self.analyze_list_offset = state.offset();
        let detail = self.analyze_items.get(self.analyze_selected).map_or("", |it| it.detail.as_str());
        f.render_widget(
            Paragraph::new(detail)
                .block(Block::default().title(" Details (J for full JSON) ").borders(Borders::ALL))
                .scroll((self.analyze_scroll, 0))
                .wrap(Wrap { trim: false }),
            right,
        );
    }

    fn draw_live_tab(&mut self, f: &mut Frame, area: Rect) {
        if let Some(id) = &self.live_session {
            if let Ok(session) = ironav_engine::live::get(id) {
                if let Some(fr) = session.latest_frame() {
                    self.live_frame = Some(fr);
                }
            }
        }
        let [src_area, feed_area] = Layout::vertical([Constraint::Length(4), Constraint::Min(3)]).areas(area);
        let border = if self.input_mode == InputMode::LiveSource { Color::Yellow } else if self.live_session.is_some() { Color::Green } else { Color::DarkGray };
        let rec_tag = self.live_recording.as_deref().map(|p| format!("  ● REC {p}")).unwrap_or_default();
        let header = format!(
            "Source: {}   ([i] edit  [s/Enter] watch  [v] render:{}  [R] rec  [K] clip  [S] snap  [g] status  [c] chunks  [d] devices  [x] close)\nStatus: {}{rec_tag}",
            if self.live_source.is_empty() { "(empty — e.g. clip.y4m?pace=realtime, rtsp://..., srt://..., device://video/0)" } else { &self.live_source },
            self.renderer.name(),
            if self.live_status.is_empty() { "idle" } else { &self.live_status }
        );
        f.render_widget(
            Paragraph::new(header)
                .block(Block::default().title(" Live Stream Watcher (stream_open / stream_events / stream_chunks / stream_clip) ").borders(Borders::ALL).border_style(Style::new().fg(border)))
                .wrap(Wrap { trim: true }),
            src_area,
        );
        let (preview_area, obs_area) = if self.live_frame.is_some() && feed_area.width >= 72 {
            let [l, r] = Layout::horizontal([Constraint::Percentage(52), Constraint::Percentage(48)]).areas(feed_area);
            (Some(l), r)
        } else {
            (None, feed_area)
        };
        if let (Some(p_area), Some(fr)) = (preview_area, self.live_frame.as_ref()) {
            let title = format!(" Live Video ({:.2}s · {}) ", fr.time, self.renderer.name());
            let block = Block::default().title(title).borders(Borders::ALL).border_style(Style::new().fg(Color::Cyan));
            let inner = block.inner(p_area);
            f.render_widget(block, p_area);
            self.pending_graphic = draw_video(f, fr, &mut self.video_cache, self.renderer, inner);
        }
        let lines: Vec<Line> = if self.live_events.is_empty() {
            vec![Line::from(Span::styled(
                "No live stream observations yet. Press [s] to watch Source, [d] to list cameras/mics/screens, or `:watch <source>`.",
                Style::new().fg(Color::DarkGray),
            ))]
        } else {
            self.live_events.iter().map(|s| Line::from(s.as_str())).collect()
        };
        f.render_widget(
            Paragraph::new(lines)
                .block(Block::default().title(format!(" Live Observations ({}) ", self.live_events.len())).borders(Borders::ALL))
                .scroll((self.live_scroll, 0))
                .wrap(Wrap { trim: false }),
            obs_area,
        );
    }

    fn draw_tools_tab(&mut self, f: &mut Frame, area: Rect) {
        let [left, right] = Layout::horizontal([Constraint::Percentage(34), Constraint::Percentage(66)]).areas(area);
        let [search_area, list_area] = Layout::vertical([Constraint::Length(3), Constraint::Min(3)]).areas(left);

        let search_border = if self.input_mode == InputMode::ToolSearch { Color::Yellow } else { Color::DarkGray };
        f.render_widget(
            Paragraph::new(if self.tool_filter.is_empty() { "/ to filter tools…" } else { &self.tool_filter })
                .block(Block::default().title(" Filter (/) ").borders(Borders::ALL).border_style(Style::new().fg(search_border))),
            search_area,
        );

        let filtered = self.filtered_tools();
        let ro_tag = if self.tool_read_only { " · read-only" } else { "" };
        let list_block = Block::default().title(format!(" Tools ({}/{}{ro_tag}) [f] ", filtered.len(), tools().len())).borders(Borders::ALL);
        self.tools_list_rect = list_block.inner(list_area);
        let items: Vec<ListItem> = filtered
            .iter()
            .map(|t| {
                let tag = if t.read_only { "R" } else if t.destructive() { "W" } else { "E" };
                let col = if t.read_only { Color::Green } else if t.destructive() { Color::Red } else { Color::Yellow };
                ListItem::new(Line::from(vec![
                    Span::styled(format!("[{tag}] "), Style::new().fg(col)),
                    Span::raw(t.name),
                ]))
            })
            .collect();
        let mut state = ListState::default().with_selected((!filtered.is_empty()).then(|| self.tool_selected.min(filtered.len() - 1)));
        f.render_stateful_widget(
            List::new(items)
                .block(list_block)
                .highlight_style(Style::new().fg(Color::Black).bg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD)),
            list_area,
            &mut state,
        );
        self.tools_list_offset = state.offset();

        let [desc_area, args_area, out_area] = Layout::vertical([
            Constraint::Length(5),
            Constraint::Length(4),
            Constraint::Min(4),
        ])
        .areas(right);

        if let Some(t) = self.selected_tool() {
            let desc = format!("{}\nCLI: {}\nKeys: [i] edit args  [r] reset  [f] read-only  [Enter/R] run  [S] schema  [c] copy CLI  [y] copy JSON", t.description, if t.cli.is_empty() { "(MCP / ironav call)" } else { t.cli });
            f.render_widget(Paragraph::new(desc).block(Block::default().title(format!(" {} ", t.name)).borders(Borders::ALL)).wrap(Wrap { trim: true }), desc_area);
        }

        let args_border = if self.input_mode == InputMode::ToolArgs { Color::Yellow } else { Color::DarkGray };
        f.render_widget(
            Paragraph::new(self.tool_args.as_str())
                .block(Block::default().title(" Arguments JSON (i to edit) ").borders(Borders::ALL).border_style(Style::new().fg(args_border)))
                .wrap(Wrap { trim: false }),
            args_area,
        );

        let (out_title, out_text) = if self.tool_show_schema {
            let schema = self.selected_tool().map(|t| serde_json::to_string_pretty(&t.input_schema).unwrap_or_default()).unwrap_or_default();
            (" Input Schema (S to close) ", schema)
        } else {
            let text = if let Some((_, name, _, status)) = &self.bg_running {
                format!("Running {name}: {status} (press x to cancel)")
            } else if self.tool_output.is_empty() {
                "Press Enter or R to run the selected tool.".into()
            } else {
                self.tool_output.clone()
            };
            (" Result JSON ", text)
        };
        f.render_widget(
            Paragraph::new(out_text).block(Block::default().title(out_title).borders(Borders::ALL)).scroll((self.tool_scroll, 0)).wrap(Wrap { trim: false }),
            out_area,
        );
    }

    fn draw_convert_tab(&self, f: &mut Frame, area: Rect) {
        let [cli_area, top, bottom] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Percentage(48),
            Constraint::Min(4),
        ])
        .areas(area);
        let cli_preview = serde_json::from_str::<Job>(&self.convert_job)
            .map(|j| job_cli_line(&j))
            .unwrap_or_else(|_| "(edit valid Job JSON below to preview `ironav convert` CLI)".into());
        f.render_widget(
            Paragraph::new(cli_preview)
                .block(Block::default().title(" Equivalent CLI ").borders(Borders::ALL))
                .style(Style::new().fg(Color::Cyan)),
            cli_area,
        );
        let border = if self.input_mode == InputMode::ConvertJob { Color::Yellow } else { Color::DarkGray };
        f.render_widget(
            Paragraph::new(self.convert_job.as_str())
                .block(
                    Block::default()
                        .title(" Declarative Job JSON  ([i] edit  [P] preset  [p] plan  [r] run  [y] CLI  [Y] JSON  [x] cancel) ")
                        .borders(Borders::ALL)
                        .border_style(Style::new().fg(border)),
                )
                .wrap(Wrap { trim: false }),
            top,
        );
        let out = if let Some((_, name, _, status)) = &self.bg_running {
            format!("Running {name}: {status} (press x to cancel)")
        } else if self.convert_output.is_empty() {
            "Press [p] to validate with `plan` (dry-run) or [r] to execute `run`.".into()
        } else {
            self.convert_output.clone()
        };
        f.render_widget(
            Paragraph::new(out)
                .block(Block::default().title(" Plan / Run Output ").borders(Borders::ALL))
                .scroll((self.convert_scroll, 0))
                .wrap(Wrap { trim: false }),
            bottom,
        );
    }

    fn draw_ontology_tab(&mut self, f: &mut Frame, area: Rect) {
        let [left, right] = Layout::horizontal([Constraint::Percentage(42), Constraint::Percentage(58)]).areas(area);
        let [search_area, list_area] = Layout::vertical([Constraint::Length(3), Constraint::Min(3)]).areas(left);
        let kind_name = if self.onto_kind_idx == 0 { "all" } else { Kind::ALL[self.onto_kind_idx - 1].prefix() };
        let border = if self.input_mode == InputMode::OntologySearch { Color::Yellow } else { Color::DarkGray };
        f.render_widget(
            Paragraph::new(format!("query: {}  |  kind [k]: {kind_name}", if self.onto_query.is_empty() { "(all)" } else { &self.onto_query }))
                .block(Block::default().title(" Ontology Search (/) ").borders(Borders::ALL).border_style(Style::new().fg(border))),
            search_area,
        );
        let items: Vec<ListItem> = self
            .onto_results
            .iter()
            .map(|(id, _, imp)| {
                ListItem::new(Line::from(vec![
                    Span::styled(if *imp { "● " } else { "○ " }, Style::new().fg(if *imp { Color::Green } else { Color::Yellow })),
                    Span::raw(id.as_str()),
                ]))
            })
            .collect();
        let count = items.len();
        let list_block = Block::default().title(format!(" Entities ({count}) ")).borders(Borders::ALL);
        self.onto_list_rect = list_block.inner(list_area);
        let mut state = ListState::default().with_selected((count > 0).then(|| self.onto_selected.min(count - 1)));
        f.render_stateful_widget(
            List::new(items)
                .block(list_block)
                .highlight_style(Style::new().fg(Color::Black).bg(Color::Rgb(249, 115, 22)).add_modifier(Modifier::BOLD)),
            list_area,
            &mut state,
        );
        self.onto_list_offset = state.offset();
        f.render_widget(
            Paragraph::new(self.onto_detail.as_str())
                .block(Block::default().title(" Entity Description (JSON · y copy) ").borders(Borders::ALL))
                .scroll((self.onto_scroll, 0))
                .wrap(Wrap { trim: false }),
            right,
        );
    }

    fn draw_agent_tab(&self, f: &mut Frame, area: Rect) {
        let [left, right] = Layout::horizontal([Constraint::Percentage(52), Constraint::Percentage(48)]).areas(area);
        let pol = ironav_engine::policy::current();
        let audit_var = std::env::var(ironav_engine::audit::AUDIT_VAR).unwrap_or_else(|_| "off".into());
        let attach_cfg = match &self.link {
            Some(l) => serde_json::to_string_pretty(&l.mcp_config("ironav-tui")).unwrap_or_default(),
            None => "MCP attach is off. Press `M` to start a live loopback MCP listener for this TUI player.".into(),
        };
        let full_cfg = serde_json::to_string_pretty(&mcp_server_config("ironav", None)).unwrap_or_default();
        let config_text = format!(
            "Live Player Attach (press M to toggle):\n{attach_cfg}\n\nFull 30-Tool MCP Server:\n{full_cfg}\n\nPolicy: caller={} · read_only={} · devices={} · roots={} · audit_log={audit_var}",
            ironav_engine::audit::caller(),
            pol.read_only,
            pol.devices,
            pol.roots().map_or_else(|| "unrestricted".into(), |r| format!("{} dir(s)", r.len())),
        );
        f.render_widget(
            Paragraph::new(config_text)
                .block(Block::default().title(" MCP Configuration & Policy ").borders(Borders::ALL))
                .scroll((self.agent_scroll, 0))
                .wrap(Wrap { trim: false }),
            left,
        );

        let events = self.combined_events();
        let log_lines: Vec<Line> = if events.is_empty() {
            vec![Line::from(Span::styled("No MCP, tool, or console events recorded yet.", Style::new().fg(Color::DarkGray)))]
        } else {
            events
                .iter()
                .map(|ev| {
                    let col = if ev.ok { Color::Green } else { Color::Red };
                    let err = ev.error.as_deref().map(|e| format!(" — {e}")).unwrap_or_default();
                    Line::from(vec![
                        Span::styled(if ev.ok { "✓ " } else { "✖ " }, Style::new().fg(col)),
                        Span::styled(format!("{} ", ev.ts), Style::new().fg(Color::DarkGray)),
                        Span::styled(format!("{} ", ev.tool), Style::new().add_modifier(Modifier::BOLD)),
                        Span::raw(format!("{} ({}ms){err}", ev.detail, ev.ms)),
                    ])
                })
                .collect()
        };
        f.render_widget(
            Paragraph::new(log_lines)
                .block(Block::default().title(format!(" Unified Agent Activity ({}) ", events.len())).borders(Borders::ALL))
                .scroll((self.agent_scroll, 0))
                .wrap(Wrap { trim: false }),
            right,
        );
    }

    fn draw_footer(&self, f: &mut Frame, area: Rect) {
        if self.input_mode == InputMode::Command {
            let line = Line::from(vec![
                Span::styled(":", Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
                Span::raw(&self.command_input),
                Span::styled("█", Style::new().fg(Color::Yellow)),
                Span::styled("   (Tab complete | ↑/↓ history | seek to=5 | rate 2 | !probe | Esc)", Style::new().fg(Color::DarkGray)),
            ]);
            f.render_widget(Paragraph::new(line), area);
            return;
        }
        if self.input_mode != InputMode::Normal {
            f.render_widget(
                Paragraph::new(format!(" -- EDITING ({:?}) -- type text, Enter/Esc when done", self.input_mode))
                    .style(Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
                area,
            );
            return;
        }
        if let Some((msg, at)) = &self.toast {
            if at.elapsed() < Duration::from_secs(3) {
                f.render_widget(Paragraph::new(format!(" {msg}")).style(Style::new().fg(Color::Yellow)), area);
                return;
            }
        }
        let help = match self.tab {
            Tab::Player => " o open  space play  ←/→ 5s  ,/. step  [/] rate  v render  I stats  u subs  a dock  M mcp  : cmd  ? help  q quit",
            Tab::Analyze => " p probe  d digest  e events  c scenes  t time  m chunk_media  a loop A–B  Enter seek  J json  y copy  : cmd  q quit",
            Tab::Live => " i edit  s watch  v render  z zoom  R rec  K clip  S snap  g status  c chunks  d devices  y copy  x close  : cmd  q quit",
            Tab::Tools => " / filter  f read-only  ↑/↓ select  i edit args  r reset  Enter/R run  S schema  c copy CLI  y copy JSON  : cmd  q quit",
            Tab::Convert => " i edit job JSON  P preset  p plan (dry-run)  r run  y copy CLI  Y copy JSON  x cancel  : cmd  q quit",
            Tab::Ontology => " / search  k kind  ↑/↓ select  y copy JSON  PgUp/PgDn scroll  : cmd  Tab tabs  q quit",
            Tab::Agent => " M toggle MCP attach  y copy MCP config (OSC 52)  ↑/↓ scroll  : cmd  Tab tabs  q quit",
        };
        f.render_widget(Paragraph::new(help).style(Style::new().fg(Color::DarkGray)), area);
    }

    fn autocomplete_command(&mut self) {
        let trimmed = self.command_input.trim();
        if let Some(rest) = trimmed.strip_prefix('!') {
            if !rest.contains(char::is_whitespace) {
                let needle = rest.to_ascii_lowercase();
                if let Some(t) = tools().iter().find(|t| t.name.starts_with(&needle)) {
                    let path = self.active_path.as_deref().unwrap_or("");
                    // serde_json escapes Windows backslashes and quotes in the path.
                    let seed = match t.name {
                        "probe" => format!(" {}", json!({ "path": path })),
                        "analyze" => format!(" {}", json!({ "input": path, "level": "digest" })),
                        "chunk" => format!(" {}", json!({ "input": path, "mode": "scene" })),
                        "stream_open" => format!(" {}", json!({ "source": path, "level": "events" })),
                        _ => String::new(),
                    };
                    self.command_input = format!("!{}{seed}", t.name);
                }
            }
            return;
        }
        if let Some(r_prefix) = trimmed.strip_prefix("renderer ") {
            let needle = r_prefix.trim().to_ascii_lowercase();
            const RENDS: &[&str] = &["auto", "half", "quadrant", "braille", "ascii", "sixel", "kitty", "iterm2"];
            if let Some(r) = RENDS.iter().find(|r| r.starts_with(&needle)) {
                self.command_input = format!("renderer {r}");
            }
            return;
        }
        if let Some(z_prefix) = trimmed.strip_prefix("zoom ") {
            let needle = z_prefix.trim().to_ascii_lowercase();
            for z in ["fit", "fill"] {
                if z.starts_with(&needle) {
                    self.command_input = format!("zoom {z}");
                    break;
                }
            }
            return;
        }
        const CMDS: &[&str] = &[
            "open ", "watch ", "clip ", "sub ", "snap ", "zoom ", "playlist", "tools ", "ab ", "inspect-ab", "load-job ", "save-job ", "renderer ", "seek to=", "rate ", "volume ",
            "pause", "play", "next", "prev", "snapshot", "mcp on", "mcp off",
        ];
        let needle = trimmed.to_ascii_lowercase();
        if let Some(c) = CMDS.iter().find(|c| c.starts_with(&needle)) {
            self.command_input = (*c).to_string();
        }
    }

    fn combined_events(&self) -> Vec<LinkEvent> {
        let mut events = self.link.as_ref().map(Link::recent_events).unwrap_or_default();
        events.extend(self.local_events.iter().cloned());
        events.sort_by(|a, b| b.ts.cmp(&a.ts));
        events
    }
}

fn clip_ext_for_live_status(status: &Value) -> &'static str {
    match status["format"].as_str().unwrap_or("") {
        "y4m" => "y4m",
        "wav" => "wav",
        "flac" => "flac",
        "mp3" => "mp3",
        "aac" => "aac",
        "ac3" => "ac3",
        "ogg" => "ogg",
        "h264" => "h264",
        "hevc" => "hevc",
        "m2v" => "m2v",
        "webm" => "webm",
        "mp4" => "mp4",
        "mov" => "mov",
        "mkv" => "mkv",
        "mpegts" => "ts",
        _ => {
            let has_raw = status["streams"]
                .as_array()
                .is_some_and(|ss| ss.iter().any(|s| s["codec"].as_str() == Some("rawvideo")));
            if has_raw { "y4m" } else { "mkv" }
        }
    }
}

/// Returns `true` when `s` names a live stream URI or paced/followed source rather than a static file.
pub fn is_live_source(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    const SCHEMES: &[&str] = &[
        "rtsp://", "rtsps://", "srt://", "tcp://", "udp://",
        "http://", "https://", "whip://", "whips://",
        "device://", "screen://", "youtube://",
    ];
    SCHEMES.iter().any(|p| lower.starts_with(p))
        || lower.contains("?pace=")
        || lower.contains("&pace=")
        || lower.contains("?follow")
        || lower.contains("&follow")
}

fn audio_meter(level: f64) -> (&'static str, Color) {
    let l = level.clamp(0.0, 1.0);
    let bars = match (l * 8.0).round() as usize {
        0 => "▁▁▁▁",
        1 => "▂▁▁▁",
        2 => "▃▂▁▁",
        3 => "▄▃▂▁",
        4 => "▅▄▃▂",
        5 => "▆▅▄▃",
        6 => "▇▆▅▄",
        7 => "█▇▆▅",
        _ => "████",
    };
    let col = if l > 0.9 { Color::Red } else if l > 0.65 { Color::Yellow } else { Color::Green };
    (bars, col)
}

fn expand_playlist_file(path: &str) -> Result<Option<Vec<String>>> {
    if is_live_source(path) {
        return Ok(None);
    }
    let ext = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("");
    if !matches!(ext.to_ascii_lowercase().as_str(), "m3u" | "m3u8" | "pls") {
        return Ok(None);
    }
    match ironav_engine::call_tool("probe", &json!({ "path": path })) {
        Ok(v) => {
            if let Some(entries) = v.get("entries").and_then(Value::as_array) {
                let locs: Vec<String> = entries
                    .iter()
                    .filter_map(|e| e.get("location").and_then(Value::as_str).map(str::to_string))
                    .collect();
                return Ok(Some(locs));
            }
            Ok(None)
        }
        Err(e) if e.message.contains("HLS") => Ok(None),
        Err(e) => Err(e),
    }
}

fn is_media_ext(path: &Path) -> bool {
    static EXTS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let exts = EXTS.get_or_init(|| {
        let mut all: Vec<String> = ironav_engine::call_tool("capabilities", &json!({}))
            .ok()
            .and_then(|v| v["formats"].as_array().cloned())
            .into_iter()
            .flatten()
            .filter(|f| f["demux"].as_bool().unwrap_or(false))
            .flat_map(|f| {
                f["extensions"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|e| e.as_str().map(str::to_ascii_lowercase))
                    .collect::<Vec<_>>()
            })
            .collect();
        all.extend(["m3u".into(), "m3u8".into(), "pls".into()]);
        all
    });
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else { return false };
    exts.iter().any(|e| e.eq_ignore_ascii_case(ext))
}

fn default_out(input: &str) -> String {
    if input.is_empty() {
        return "output.mp4".into();
    }
    let p = std::path::Path::new(input);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
    p.with_file_name(format!("{stem}-converted.mp4")).display().to_string()
}

fn fmt_time(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

/// Compact large inline base64 media payloads (`png_base64`, `jpeg_base64`, `wav_base64`, `mp4_base64`)
/// for readable terminal display while keeping the full raw JSON intact for OSC 52 copy.
pub(crate) fn compact_media_blobs(v: &Value) -> Value {
    match v {
        Value::Array(arr) => Value::Array(arr.iter().map(compact_media_blobs).collect()),
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, val) in map {
                if matches!(k.as_str(), "png_base64" | "jpeg_base64" | "wav_base64" | "mp4_base64") {
                    if let Some(s) = val.as_str().filter(|s| s.len() > 64) {
                        let approx = s.len() * 3 / 4;
                        out.insert(k.clone(), json!(format!("<inline {k}, ~{} KiB — press y for full JSON>", approx.div_ceil(1024))));
                        continue;
                    }
                }
                out.insert(k.clone(), compact_media_blobs(val));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Extract seekable timeline entries from `analyze`, `chunk`, or `probe` (chapters) JSON results.
pub(crate) fn extract_timeline(v: &Value) -> Vec<TimelineItem> {
    let mut out = Vec::new();
    if let Some(chapters) = v.get("chapters").and_then(Value::as_array) {
        for (idx, ch) in chapters.iter().enumerate() {
            let start = ch["start"].as_f64().unwrap_or(0.0);
            let title = ch["title"].as_str().filter(|s| !s.is_empty()).unwrap_or("chapter");
            let span = ch["end"].as_f64().map(|e| format!(" ({:.1}s–{:.1}s)", start, e)).unwrap_or_default();
            out.push(TimelineItem {
                time: start,
                label: format!("ch {}: {title}{span}", idx + 1),
                detail: serde_json::to_string_pretty(ch).unwrap_or_default(),
            });
        }
    }
    if let Some(chunks) = v.get("chunks").and_then(Value::as_array) {
        for c in chunks {
            let t = c["t"].as_f64().unwrap_or(0.0);
            let t_end = c["t_end"].as_f64().unwrap_or(t);
            let id = c["id"].as_str().unwrap_or("chunk");
            out.push(TimelineItem {
                time: t,
                label: format!("chunk {id} ({:.1}s–{:.1}s)", t, t_end),
                detail: serde_json::to_string_pretty(c).unwrap_or_default(),
            });
        }
    }
    if let Some(obs) = v.get("observations").and_then(Value::as_array) {
        for o in obs {
            let t = o["t"].as_f64().or_else(|| o["from"].as_f64()).unwrap_or(0.0);
            let kind = o["kind"].as_str().unwrap_or("observation");
            out.push(TimelineItem {
                time: t,
                label: kind.to_string(),
                detail: serde_json::to_string_pretty(o).unwrap_or_default(),
            });
        }
    }
    if let Some(digests) = v.get("digests").and_then(Value::as_array) {
        for d in digests {
            let t = d["t"].as_f64().or_else(|| d["from"].as_f64()).unwrap_or(0.0);
            let to = d["to"].as_f64().unwrap_or(t);
            out.push(TimelineItem {
                time: t,
                label: format!("digest {:.1}s–{:.1}s", t, to),
                detail: serde_json::to_string_pretty(d).unwrap_or_default(),
            });
        }
    }
    out
}

impl Drop for TuiApp {
    fn drop(&mut self) {
        self.close_live_stream();
        self.cleanup_mcp_file();
    }
}

fn write_private_mcp_file(path: &Path, config: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(config)?;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(text.as_bytes())?;
    Ok(())
}

fn job_cli_line(j: &Job) -> String {
    let q = |s: &str| if s.contains([' ', '"']) { format!("\"{}\"", s.replace('"', "\\\"")) } else { s.to_string() };
    let mut c = format!("ironav convert -i {}", q(&j.input));
    for extra in &j.extra_inputs {
        c += &format!(" -i {}", q(extra));
    }
    c += &format!(" -o {}", q(&j.output));
    if let Some(f) = &j.format {
        c += &format!(" -f {f}");
    }
    if let Some(a) = &j.audio.codec {
        c += &format!(" --acodec {a}");
    }
    if let Some(b) = j.audio.bitrate_kbps {
        c += &format!(" --abitrate {b}");
    }
    if let Some(opus) = &j.audio.opus {
        if let Some(m) = opus.mode {
            let m = match m {
                OpusMode::Celt => "celt",
                OpusMode::Silk => "silk",
                OpusMode::Hybrid => "hybrid",
                OpusMode::Auto => "auto",
            };
            c += &format!(" --opus-mode {m}");
        }
        if let Some(s) = opus.signal {
            let s = match s {
                OpusSignal::Auto => "auto",
                OpusSignal::Voice => "voice",
                OpusSignal::Music => "music",
            };
            c += &format!(" --opus-signal {s}");
        }
        if let Some(ms) = opus.frame_ms {
            c += &format!(" --opus-frame-ms {ms}");
        }
        if let Some(fec) = opus.fec_loss_percent {
            c += &format!(" --opus-fec {fec}");
        }
        if opus.dtx {
            c += " --opus-dtx";
        }
    }
    if let Some(v) = &j.video.codec {
        c += &format!(" --vcodec {v}");
    }
    if let Some(b) = j.video.bitrate_kbps {
        c += &format!(" --vbitrate {b}");
    }
    if let Some(qp) = j.video.qp {
        c += &format!(" --qp {qp}");
    }
    if let Some(l) = j.video.latency {
        c += match l {
            Latency::Low => " --latency low",
            Latency::Normal => " --latency normal",
        };
    }
    if let Some(k) = j.video.keyint {
        c += &format!(" --keyint {k}");
    }
    if let Some(r) = j.video.refs {
        c += &format!(" --refs {r}");
    }
    if let Some(b) = j.video.bframes {
        c += &format!(" --bframes {b}");
    }
    if let Some(t) = &j.video.tiles {
        c += &format!(" --tiles {t}");
    }
    if j.video.quarter_mv {
        c += " --quarter-mv";
    }
    if let Some(a) = j.video.altref {
        c += &format!(" --altref {a}");
    }
    if let Some(p) = j.video.prores_profile {
        let p = match p {
            ProResProfile::Proxy => "proxy",
            ProResProfile::Lt => "lt",
            ProResProfile::Standard => "standard",
            ProResProfile::Hq => "hq",
            ProResProfile::Fourfour => "4444",
            ProResProfile::FourfourXq => "4444xq",
        };
        c += &format!(" --prores-profile {p}");
    }
    if let Some(fs) = j.fragment_seconds {
        c += &format!(" --fragment-seconds {fs}");
    }
    for f in &j.filters {
        let args: Vec<String> = f.args.iter().map(|(k, v)| format!("{k}={v}")).collect();
        c += &format!(" --filter {}{}", f.name, if args.is_empty() { String::new() } else { format!(":{}", args.join(",")) });
    }
    if j.hwaccel != "auto" {
        c += &format!(" --hwaccel {}", j.hwaccel);
    }
    if j.overwrite {
        c += " -y";
    }
    c
}

#[allow(dead_code)]
fn _dir_used(_d: Direction) {}
