//! `ironav tui` — agentic-first Rust TUI with direct in-terminal video playback,
//! live MCP attach, interactive command bar, analysis-to-seek navigation, 30-tool
//! workbench, declarative Job converter, and ontology browser.

pub mod app;
pub mod video;

pub use app::{Tab, TuiApp, TuiConfig};
pub use video::{VideoRenderer, VideoScale};

use ironav_core::{Error, ErrorCode, Result};
use ironav_player::{AudioMode, OpenOptions};
use ratatui::crossterm::event::{self, Event, KeyEventKind};
use std::io::IsTerminal;
use std::time::Duration;

/// Parse `ironav tui` arguments (after the word `tui`).
pub fn parse(a: &mut crate::Args) -> Result<TuiConfig> {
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
    // Same ranges as the player's own commands: a start of `inf` or a volume of `nan` is refused here.
    let num = |name: &str, v: Option<String>, lo: f64, hi: f64| -> Result<Option<f64>> {
        v.map(|s| match s.parse::<f64>() {
            Ok(n) if n.is_finite() && (lo..=hi).contains(&n) => Ok(n),
            _ => Err(Error::invalid_arg(if hi.is_finite() { format!("{name} must be a number from {lo} to {hi}, got '{s}'") } else { format!("{name} must be a number of at least {lo}, got '{s}'") })),
        })
        .transpose()
    };
    if let Some(s) = num("--start", a.flag(&["--start", "-ss"])?, 0.0, f64::INFINITY)? {
        opts.start = s;
    }
    if let Some(v) = num("--volume", a.flag(&["--volume"])?, 0.0, 2.0)? {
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
    let job_file = a.flag(&["--job"])?;
    let subtitle = a.flag(&["--sub", "--subtitle"])?;
    let explicit_tab = a.flag(&["--tab"])?;
    let initial_tab = match explicit_tab {
        Some(t) => Tab::parse(&t).ok_or_else(|| Error::invalid_arg(format!("unknown --tab '{t}'")).alternatives(["player", "analyze", "live", "tools", "convert", "ontology", "agent"]))?,
        None if job_file.is_some() => Tab::Convert,
        None => Tab::Player,
    };
    let mcp_file = a.flag(&["--mcp-file"])?.map(std::path::PathBuf::from);
    let enable_mcp = a.switch(&["--mcp"]) || mcp_file.is_some();
    let show_agent_dock = !a.switch(&["--no-agent-panel", "--no-agent-dock"]);
    if let Some(bad) = a.rest.iter().find(|s| s.starts_with('-') && s.len() > 1) {
        return Err(Error::invalid_arg(format!("unknown option '{bad}'")).hint("run `ironav tui --help` for usage"));
    }
    let playlist: Vec<String> = std::mem::take(&mut a.rest);
    let file = playlist.first().cloned();

    Ok(TuiConfig {
        file,
        playlist,
        job_file,
        subtitle,
        open_opts: opts,
        renderer,
        scale,
        initial_tab,
        enable_mcp,
        mcp_file,
        show_agent_dock,
    })
}

/// The terminal a full-screen view draws on: stdout behind a 1 MiB buffer that ratatui flushes once per
/// draw. `ratatui::init`'s terminal writes to stdout as it is, which Rust buffers by the line in 1 KiB; a
/// frame of truecolor video cells is hundreds of KiB with no newline, so it went to the console as hundreds
/// of small writes, which made drawing video several times slower than the video (worst on Windows).
pub(crate) type Term = ratatui::Terminal<ratatui::backend::CrosstermBackend<std::io::BufWriter<std::io::Stdout>>>;

/// Enters the full-screen terminal (raw mode, the alternate screen, and a panic hook that restores it, as
/// `ratatui::init` does) and returns a buffered [`Term`]. Leave with `ratatui::restore()`.
pub(crate) fn init_terminal() -> std::io::Result<Term> {
    drop(ratatui::init());
    ratatui::Terminal::new(ratatui::backend::CrosstermBackend::new(std::io::BufWriter::with_capacity(1 << 20, std::io::stdout())))
        .inspect_err(|_| ratatui::restore())
}

/// How long to wait for input before drawing again: until `player`'s next picture is due, at most 16 ms.
/// A fixed 16 ms wait after each draw put pictures on screen late and unevenly, so playback juddered, and
/// a slow draw plus the wait made the player skip pictures.
pub(crate) fn input_wait(player: Option<&ironav_player::Player>) -> Duration {
    const MAX: f64 = 0.016;
    let due = player.and_then(|p| p.next_frame_due()).filter(|s| s.is_finite()).unwrap_or(MAX);
    Duration::from_secs_f64(due.clamp(0.0, MAX))
}

/// Holds Windows' system timer at 1 ms while a player loop runs, and restores it when dropped. At the
/// default 15.6 ms tick, the wait for the next picture overshoots by up to a tick, so pictures came late
/// and unevenly. Elsewhere this does nothing.
pub(crate) struct FineTimer(());

impl FineTimer {
    pub(crate) fn new() -> Self {
        // SAFETY: timeBeginPeriod has no preconditions; Drop makes the matching timeEndPeriod call.
        #[cfg(windows)]
        unsafe {
            timeBeginPeriod(1);
        }
        FineTimer(())
    }
}

impl Drop for FineTimer {
    fn drop(&mut self) {
        // SAFETY: matches the timeBeginPeriod(1) in `new`.
        #[cfg(windows)]
        unsafe {
            timeEndPeriod(1);
        }
    }
}

#[cfg(windows)]
#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(period_ms: u32) -> u32;
    fn timeEndPeriod(period_ms: u32) -> u32;
}

/// Run the full-screen agentic Rust TUI on an interactive terminal.
pub fn run(cfg: TuiConfig) -> Result<()> {
    if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        return Err(Error::invalid_arg("`ironav tui` requires an interactive terminal on stdin and stdout")
            .hint("for non-interactive or scripted agent use, run `ironav mcp`, `ironav call <tool>`, or `ironav play --json <file>`"));
    }
    ironav_engine::audit::set_caller(ironav_engine::audit::Caller::Tui);
    let mut app = TuiApp::new(cfg)?;
    let mut term = init_terminal()?;
    let _timer = FineTimer::new();
    let _ = ratatui::crossterm::execute!(std::io::stdout(), ratatui::crossterm::event::EnableMouseCapture);
    let result = (|| -> Result<()> {
        loop {
            app.poll_bg();
            term.draw(|f| app.draw(f))?;
            let _ = app.flush_post_draw(&mut std::io::stdout());
            if event::poll(input_wait(app.player().map(|p| &**p)))? {
                match event::read()? {
                    Event::Key(k) if k.kind != KeyEventKind::Release => {
                        if app.handle_key(k.code, k.modifiers) {
                            return Ok(());
                        }
                    }
                    Event::Mouse(m) => app.handle_mouse(m),
                    Event::Resize(_, _) => app.on_resize(),
                    _ => {}
                }
            }
        }
    })();
    let _ = app.clear_graphics(&mut std::io::stdout());
    let _ = ratatui::crossterm::execute!(std::io::stdout(), ratatui::crossterm::event::DisableMouseCapture);
    ratatui::restore();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironav_engine::desktop::Client;
    use ratatui::backend::TestBackend;
    use ratatui::crossterm::event::{KeyCode, KeyModifiers};
    use ratatui::style::Color;
    use ratatui::Terminal;
    use serde_json::json;
    use std::time::Instant;

    const FRAME_TIMEOUT: Duration = Duration::from_secs(30);

    /// 64x48 10 fps 2s Y4M clip: top half red, bottom half blue so both half-block and quadrant renderers show distinct chroma.
    fn write_split_y4m(name: &str) -> String {
        let p = std::env::temp_dir().join(format!("ironav-tui-suite-{}-{name}.y4m", std::process::id()));
        let (w, h) = (64usize, 48usize);
        let mut f = b"YUV4MPEG2 W64 H48 F10:1 Ip A1:1 C420jpeg\n".to_vec();
        for _ in 0..20 {
            f.extend_from_slice(b"FRAME\n");
            // Y plane: top 24 rows = 81 (red), bottom 24 rows = 41 (blue)
            f.extend(std::iter::repeat_n(81u8, w * (h / 2)));
            f.extend(std::iter::repeat_n(41u8, w * (h / 2)));
            // U plane (32x24): top 12 rows = 90, bottom 12 rows = 240
            f.extend(std::iter::repeat_n(90u8, (w / 2) * (h / 4)));
            f.extend(std::iter::repeat_n(240u8, (w / 2) * (h / 4)));
            // V plane (32x24): top 12 rows = 240, bottom 12 rows = 110
            f.extend(std::iter::repeat_n(240u8, (w / 2) * (h / 4)));
            f.extend(std::iter::repeat_n(110u8, (w / 2) * (h / 4)));
        }
        std::fs::write(&p, f).unwrap();
        p.to_string_lossy().into_owned()
    }

    fn wait_for_frame(app: &mut TuiApp, term: &mut Terminal<TestBackend>) {
        let t0 = Instant::now();
        while t0.elapsed() < FRAME_TIMEOUT {
            term.draw(|f| app.draw(f)).unwrap();
            let buf = term.backend().buffer();
            if buf.content().iter().any(|c| matches!(c.fg, Color::Rgb(r, g, b) if r > 200 && g < 30 && b < 30)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("video frame did not render in terminal within {FRAME_TIMEOUT:?}");
    }

    #[test]
    fn all_six_video_renderers_draw_true_color_and_pixel_protocol_video_in_terminal() {
        let clip = write_split_y4m("renderers");
        let cfg = TuiConfig {
            file: Some(clip.clone()),
            playlist: Vec::new(),
            job_file: None,
            subtitle: None,
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            renderer: VideoRenderer::HalfBlock,
            scale: VideoScale::Fit,
            initial_tab: Tab::Player,
            enable_mcp: false,
            mcp_file: None,
            show_agent_dock: true,
        };
        let mut app = TuiApp::new(cfg).unwrap();
        let mut term = Terminal::new(TestBackend::new(120, 36)).unwrap();
        wait_for_frame(&mut app, &mut term);

        // 1. Half-block renderer
        let buf = term.backend().buffer().clone();
        let reds = buf.content().iter().filter(|c| c.symbol() == "▀" && matches!(c.fg, Color::Rgb(r, g, b) if r > 220 && g < 30 && b < 30)).count();
        let blues = buf.content().iter().filter(|c| c.symbol() == "▀" && matches!(c.fg, Color::Rgb(r, _, b) if b > 200 && r < 40)).count();
        assert!(reds > 100 && blues > 100, "half-block should render red ({reds}) and blue ({blues}) cells");

        // 2. Cycle to Quadrant 2x2 sub-pixel renderer
        assert!(!app.handle_key(KeyCode::Char('v'), KeyModifiers::NONE));
        assert_eq!(app.renderer, VideoRenderer::Quadrant);
        term.draw(|f| app.draw(f)).unwrap();
        let buf = term.backend().buffer().clone();
        let q_reds = buf.content().iter().filter(|c| matches!(c.fg, Color::Rgb(r, g, b) if r > 220 && g < 30 && b < 30)).count();
        let q_blues = buf.content().iter().filter(|c| matches!(c.fg, Color::Rgb(r, _, b) if b > 200 && r < 40)).count();
        assert!(q_reds > 100 && q_blues > 100, "quadrant should render red ({q_reds}) and blue ({q_blues}) cells");

        // 3. Cycle to Braille 2x4 sub-pixel renderer
        assert!(!app.handle_key(KeyCode::Char('v'), KeyModifiers::NONE));
        assert_eq!(app.renderer, VideoRenderer::Braille);
        term.draw(|f| app.draw(f)).unwrap();
        let buf = term.backend().buffer().clone();
        let b_cells = buf
            .content()
            .iter()
            .filter(|c| c.symbol().chars().next().is_some_and(|ch| ('\u{2800}'..='\u{28FF}').contains(&ch)))
            .count();
        assert!(b_cells > 200, "braille should render 2x4 Unicode Braille cells, got {b_cells}");

        // 4. Cycle to Ascii renderer
        assert!(!app.handle_key(KeyCode::Char('v'), KeyModifiers::NONE));
        assert_eq!(app.renderer, VideoRenderer::Ascii);
        term.draw(|f| app.draw(f)).unwrap();
        let buf = term.backend().buffer().clone();
        let a_reds = buf
            .content()
            .iter()
            .filter(|c| c.symbol().len() == 1 && matches!(c.fg, Color::Rgb(r, g, b) if r > 220 && g < 30 && b < 30))
            .count();
        assert!(a_reds > 100, "ascii should render true-color red cells, got {a_reds}");

        // 5. Cycle to Sixel pixel-exact renderer
        assert!(!app.handle_key(KeyCode::Char('v'), KeyModifiers::NONE));
        assert_eq!(app.renderer, VideoRenderer::Sixel);
        term.draw(|f| app.draw(f)).unwrap();
        let mut sixel_out = Vec::new();
        app.flush_post_draw(&mut sixel_out).unwrap();
        let sixel_str = String::from_utf8(sixel_out).unwrap();
        assert!(sixel_str.contains("\x1bP0;1q\"1;1;"), "sixel DCS header emitted");

        // 6. Cycle to Kitty Graphics Protocol renderer (erasing previous Sixel rect cleanly)
        assert!(!app.handle_key(KeyCode::Char('v'), KeyModifiers::NONE));
        assert_eq!(app.renderer, VideoRenderer::Kitty);
        term.draw(|f| app.draw(f)).unwrap();
        let mut kitty_out = Vec::new();
        app.flush_post_draw(&mut kitty_out).unwrap();
        let kitty_str = String::from_utf8(kitty_out).unwrap();
        assert!(kitty_str.starts_with("\x1b7\x1b[0m"), "leaving Sixel must erase old pixel cells first");
        assert!(kitty_str.contains("\x1b_Ga=T,f=24,"), "kitty graphics placement emitted");

        // 7. Cycle to iTerm2 Inline Image renderer (OSC 1337, clearing Kitty image first) + clean teardown
        assert!(!app.handle_key(KeyCode::Char('v'), KeyModifiers::NONE));
        assert_eq!(app.renderer, VideoRenderer::ITerm2);
        term.draw(|f| app.draw(f)).unwrap();
        let mut iterm_out = Vec::new();
        app.flush_post_draw(&mut iterm_out).unwrap();
        assert!(iterm_out.starts_with(video::KITTY_CLEAR), "leaving Kitty must clear Kitty image first");
        let iterm_str = String::from_utf8(iterm_out).unwrap();
        assert!(iterm_str.contains("\x1b]1337;File=inline=1;"), "iTerm2 OSC 1337 placement emitted");

        let mut clear_out = Vec::new();
        app.clear_graphics(&mut clear_out).unwrap();
        assert!(clear_out.starts_with(b"\x1b7\x1b[0m"), "clearing iTerm2 erases residual pixel cells");

        // Policy-checked `:snap <path.png>` saves a valid PNG and honors read-only policy
        let snap_path = std::env::temp_dir().join(format!("ironav-tui-snap-{}.png", std::process::id()));
        let _ = std::fs::remove_file(&snap_path);
        app.execute_command(&format!("snap {}", snap_path.display()));
        let png_bytes = std::fs::read(&snap_path).expect(":snap writes PNG file");
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "valid PNG signature");
        let mut ro = ironav_engine::policy::Policy::open();
        ro.read_only = true;
        ironav_engine::policy::with_policy(ro, || {
            assert!(app.save_snapshot(Some(&snap_path.display().to_string())).is_err(), "read-only policy blocks snapshots");
        });
        let _ = std::fs::remove_file(&snap_path);

        let _ = std::fs::remove_file(&clip);
    }

    #[test]
    fn live_mcp_attach_discovery_file_osc52_subtitles_and_command_bar_work() {
        let clip = write_split_y4m("mcp");
        let mcp_file = std::env::temp_dir().join(format!("ironav-tui-mcp-{}.json", std::process::id()));
        let srt_file = std::env::temp_dir().join(format!("ironav-tui-sub-{}.srt", std::process::id()));
        std::fs::write(&srt_file, "1\n00:00:00,000 --> 00:00:02,000\nHello from IronAV TUI\n").unwrap();

        let cfg = TuiConfig {
            file: Some(clip.clone()),
            playlist: Vec::new(),
            job_file: None,
            subtitle: None,
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            renderer: VideoRenderer::HalfBlock,
            scale: VideoScale::Fit,
            initial_tab: Tab::Player,
            enable_mcp: true,
            mcp_file: Some(mcp_file.clone()),
            show_agent_dock: true,
        };
        let mut app = TuiApp::new(cfg).unwrap();
        let mut term = Terminal::new(TestBackend::new(120, 36)).unwrap();
        wait_for_frame(&mut app, &mut term);

        // --mcp-file wrote ready-to-paste MCP attach JSON with live credentials
        let written: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&mcp_file).unwrap()).unwrap();
        let attach_val = written["mcpServers"]["ironav-tui"]["env"]["IRONAV_GUI_ATTACH"].as_str().unwrap();

        let link = app.mcp_link().expect("enable_mcp starts MCP attach link");
        assert_eq!(attach_val, link.connection_value());
        let client = Client::parse(attach_val).unwrap();

        let status = client.call("play_status", &json!({})).unwrap();
        assert_eq!(status["session"], "desktop");
        let seek = client.call("play_control", &json!({ "cmd": "seek", "to": 1.0 })).unwrap();
        assert!((seek["position"].as_f64().unwrap() - 1.0).abs() < 0.05);
        let rate = client.call("play_control", &json!({ "cmd": "rate", "value": 2.0 })).unwrap();
        assert_eq!(rate["rate"], 2.0);
        wait_for_frame(&mut app, &mut term);
        let snap = client.call("play_control", &json!({ "cmd": "snapshot", "max_width": 32 })).unwrap();
        assert_eq!(snap["snapshot"]["width"], 32);
        assert_eq!(app.mcp_link().unwrap().call_count(), 4);

        // Load external SRT subtitles via command bar and verify overlay renders directly on terminal video
        app.execute_command(&format!("sub {}", srt_file.display()));
        app.execute_command("seek to=0.5");
        assert!((app.player().unwrap().position() - 0.5).abs() < 0.05);
        wait_for_frame(&mut app, &mut term);
        let screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(screen.contains("ATTACHED"), "Agent dock must show MCP attached state");
        assert!(screen.contains("Hello from IronAV TUI"), "Subtitle overlay must appear over video");

        // OSC 52 clipboard copy on Agent/MCP tab
        app.tab = Tab::Agent;
        app.handle_key(KeyCode::Char('y'), KeyModifiers::NONE);
        let mut osc = Vec::new();
        app.flush_post_draw(&mut osc).unwrap();
        let osc_str = String::from_utf8(osc).unwrap();
        assert!(osc_str.starts_with("\x1b]52;c;") && osc_str.ends_with('\x07'), "{osc_str}");

        // Interactive command bar: !engine tool opens the live Command Output drawer and closes on Esc
        app.tab = Tab::Player;
        app.execute_command("!capabilities");
        let t0 = Instant::now();
        while app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        app.poll_bg();
        assert!(app.command_output.as_deref().unwrap_or("").contains("\"IronAV\""));
        assert!(app.show_command_output, "!tool execution auto-opens Command Output drawer");
        term.draw(|f| app.draw(f)).unwrap();
        let drawer_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(drawer_screen.contains("Command Output") && drawer_screen.contains("\"analyzers\""), "Command Output drawer renders JSON on screen");
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        assert!(!app.show_command_output, "Esc dismisses Command Output drawer");

        // Dropping TuiApp automatically cleans up the private MCP discovery file
        drop(app);
        assert!(!mcp_file.exists(), "MCP discovery file must be removed on exit");
        let _ = std::fs::remove_file(&srt_file);
        let _ = std::fs::remove_file(&clip);
    }

    #[test]
    fn all_six_tabs_and_analyze_to_seek_work_at_standard_and_compact_sizes() {
        let clip = write_split_y4m("tabs");
        let cfg = TuiConfig {
            file: Some(clip.clone()),
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            ..Default::default()
        };
        let mut app = TuiApp::new(cfg).unwrap();
        for (w, h) in [(120u16, 36u16), (80, 24)] {
            let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
            for tab in Tab::ALL {
                app.tab = tab;
                term.draw(|f| app.draw(f)).unwrap();
            }
        }

        // Run time chunks from Analyze tab, inspect selected chunk via `m` (`chunk_media`), and jump via Enter to seek the player
        app.tab = Tab::Analyze;
        app.handle_key(KeyCode::Char('t'), KeyModifiers::NONE);
        let t0 = Instant::now();
        while app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        app.poll_bg();
        assert!(!app.analyze_items.is_empty(), "chunking populates timeline items");
        app.handle_key(KeyCode::Char('m'), KeyModifiers::NONE);
        let t0 = Instant::now();
        while app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        app.poll_bg();
        assert!(app.show_command_output && app.command_output.as_deref().unwrap_or("").contains("frames"), "m inspects selected chunk via chunk_media");
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        app.handle_key(KeyCode::Char('a'), KeyModifiers::NONE);
        assert_eq!(app.tab, Tab::Player, "a binds A-B loop from selected timeline item and switches to 1:Player");
        assert!(matches!(app.ab_loop, (Some(a), Some(b)) if b > a), "ab_loop={:?}", app.ab_loop);
        app.tab = Tab::Analyze;
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(app.tab, Tab::Player);

        // Container chapters from `probe` also populate seekable timeline items
        let chap_items = app::extract_timeline(&json!({
            "chapters": [
                { "start": 0.0, "end": 12.5, "title": "Intro", "depth": 0 },
                { "start": 12.5, "end": 30.0, "title": "Demo", "depth": 0 }
            ]
        }));
        assert_eq!(chap_items.len(), 2);
        assert_eq!(chap_items[1].time, 12.5);
        assert!(chap_items[1].label.contains("Demo"), "{}", chap_items[1].label);

        // Live stream tab via `:watch <clip>` opens a live session, renders live video directly in 3:Live, receives events, and closes cleanly
        app.execute_command(&format!("watch {clip}"));
        assert_eq!(app.tab, Tab::Live);
        assert!(app.live_session.is_some());
        let mut live_term = Terminal::new(TestBackend::new(120, 36)).unwrap();
        let t0 = Instant::now();
        let mut saw_live_video = false;
        while (!saw_live_video || app.live_events.len() < 2) && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            live_term.draw(|f| app.draw(f)).unwrap();
            let buf = live_term.backend().buffer();
            let reds = buf.content().iter().filter(|c| matches!(c.fg, Color::Rgb(r, g, b) if r > 200 && g < 30 && b < 30)).count();
            let blues = buf.content().iter().filter(|c| matches!(c.fg, Color::Rgb(r, _, b) if b > 200 && r < 40)).count();
            if reds > 30 && blues > 30 {
                saw_live_video = true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(saw_live_video, "3:Live must render true-color live video preview directly in the terminal");
        let prev_renderer = app.renderer;
        app.handle_key(KeyCode::Char('v'), KeyModifiers::NONE);
        assert_ne!(app.renderer, prev_renderer, "v cycles video renderer inside 3:Live");
        app.handle_key(KeyCode::Char('x'), KeyModifiers::NONE);
        assert!(app.live_session.is_none());
        let _ = std::fs::remove_file(&clip);
    }

    #[test]
    fn real_hevc_mp4_plays_directly_in_terminal_and_file_picker_enforces_roots() {
        let hevc = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../ironav-engine/tests/data/hevc_b.mp4");
        let cfg = TuiConfig {
            file: Some(hevc.display().to_string()),
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            renderer: VideoRenderer::Quadrant,
            ..Default::default()
        };
        let mut app = TuiApp::new(cfg).unwrap();
        let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();

        // Wait for a real decoded HEVC video frame to draw in the terminal buffer
        let t0 = Instant::now();
        let rendered = loop {
            term.draw(|f| app.draw(f)).unwrap();
            let colored = term
                .backend()
                .buffer()
                .content()
                .iter()
                .filter(|c| matches!(c.fg, Color::Rgb(..)) && matches!(c.bg, Color::Rgb(..)))
                .count();
            if colored > 80 {
                break colored;
            }
            assert!(t0.elapsed() < FRAME_TIMEOUT, "real HEVC frame did not render in terminal");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(rendered > 80);

        // Frame-stepping forward (`.`) advances position cleanly
        let pos0 = app.player().unwrap().position();
        app.handle_key(KeyCode::Char('.'), KeyModifiers::NONE);
        assert!(app.player().unwrap().position() > pos0);

        // Policy-aware modal file picker stays strictly inside IRONAV_ROOTS
        let root = std::env::temp_dir().join(format!("ironav-tui-picker-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let sample = root.join("clip.y4m");
        std::fs::write(&sample, b"YUV4MPEG2 W8 H8 F10:1 Ip A1:1 C420jpeg\nFRAME\n").unwrap();
        let policy = ironav_engine::policy::Policy::open().with_roots(&[root.as_path()]);
        ironav_engine::policy::with_policy(policy, || {
            app.open_file_picker(Some(&root));
            term.draw(|f| app.draw(f)).unwrap();
            let screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
            assert!(screen.contains("clip.y4m"), "picker lists media file inside root");
            // Attempting to navigate up outside root must stay inside root
            app.handle_key(KeyCode::Backspace, KeyModifiers::NONE);
            app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn live_source_auto_routes_pixel_subtitles_and_convert_presets_work() {
        assert!(app::is_live_source("rtsp://cam.local/stream"));
        assert!(app::is_live_source("device://video/0"));
        assert!(app::is_live_source("clip.y4m?pace=realtime"));
        assert!(!app::is_live_source("movie.mp4"));

        // Passing a live source URI directly to TuiApp auto-routes to 3:Live and plays video
        let clip = write_split_y4m("live-auto");
        let live_cfg = TuiConfig {
            file: Some(format!("{clip}?pace=realtime")),
            initial_tab: Tab::Player,
            ..Default::default()
        };
        let mut live_app = TuiApp::new(live_cfg).unwrap();
        assert_eq!(live_app.tab, Tab::Live);
        assert!(live_app.live_session.is_some());
        let mut term = Terminal::new(TestBackend::new(120, 36)).unwrap();
        let t0 = Instant::now();
        let mut saw_live = false;
        while !saw_live && t0.elapsed() < Duration::from_secs(5) {
            live_app.poll_bg();
            term.draw(|f| live_app.draw(f)).unwrap();
            let buf = term.backend().buffer();
            if buf.content().iter().any(|c| matches!(c.fg, Color::Rgb(r, g, b) if r > 200 && g < 30 && b < 30)) {
                saw_live = true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(saw_live, "auto-routed live source must render live terminal video");
        // `g` opens `stream_status` in the Command Output drawer, and `:clip` / `K` exports a rolling clip via `stream_clip`
        live_app.handle_key(KeyCode::Char('g'), KeyModifiers::NONE);
        assert!(live_app.show_command_output, "g should open stream_status in Command Output drawer");
        term.draw(|f| live_app.draw(f)).unwrap();
        let st_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(st_screen.contains("Command Output") && st_screen.contains("\"analyzed\""), "{st_screen}");
        let st_json = live_app.command_output.as_deref().unwrap_or("");
        assert!(st_json.contains("\"media_seconds\"") && st_json.contains("\"retained\""), "{st_json}");
        live_app.handle_key(KeyCode::Esc, KeyModifiers::NONE);

        let live_clip_out = std::env::temp_dir().join(format!("ironav-tui-live-clip-{}.y4m", std::process::id()));
        live_app.execute_command(&format!("clip {}", live_clip_out.display()));
        let clip_bytes = std::fs::read(&live_clip_out).expect("`:clip` must export retained packets via stream_clip");
        assert!(clip_bytes.starts_with(b"YUV4MPEG2"), "exported clip must be valid Y4M");
        let _ = std::fs::remove_file(&live_clip_out);

        live_app.handle_key(KeyCode::Char('K'), KeyModifiers::NONE);
        let default_clip_out = live_app
            .command_output
            .as_deref()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            .and_then(|v| v["output"].as_str().map(str::to_string))
            .expect("K should record stream_clip JSON with output path");
        let default_bytes = std::fs::read(&default_clip_out).expect("K should write default rolling clip file");
        let _ = std::fs::remove_file(&default_clip_out);
        assert!(default_bytes.starts_with(b"YUV4MPEG2"), "K default clip must match live format");
        drop(live_app);

        // Pixel-protocol (Kitty) video + subtitles reserve a bottom strip so both render cleanly
        let srt = std::env::temp_dir().join(format!("ironav-tui-kitty-sub-{}.srt", std::process::id()));
        std::fs::write(&srt, "1\n00:00:00,000 --> 00:00:02,000\nPixel Subtitle Strip\n").unwrap();
        let mut app = TuiApp::new(TuiConfig {
            file: Some(clip.clone()),
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            renderer: VideoRenderer::Kitty,
            ..Default::default()
        })
        .unwrap();
        app.execute_command(&format!("sub {}", srt.display()));
        app.execute_command("seek to=0.5");
        // Seeking empties the frame queue. Wait for the frame at the new position.
        let t0 = Instant::now();
        while app.player().unwrap().frame().is_none() {
            assert!(t0.elapsed() < FRAME_TIMEOUT, "video frame did not decode after seeking");
            std::thread::sleep(Duration::from_millis(10));
        }
        term.draw(|f| app.draw(f)).unwrap();
        let mut out = Vec::new();
        app.flush_post_draw(&mut out).unwrap();
        let kitty_stream = String::from_utf8(out).unwrap();
        assert!(kitty_stream.contains("\x1b_Ga=T,f=24,"), "Kitty image should render above subtitle strip");
        let screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(screen.contains("Pixel Subtitle Strip"), "subtitle strip must stay visible under Kitty video");

        // 5:Convert presets (`P`) and OSC 52 CLI copy (`y`)
        app.tab = Tab::Convert;
        app.handle_key(KeyCode::Char('P'), KeyModifiers::NONE);
        assert!(app.convert_job.contains("\"h264\""));
        app.handle_key(KeyCode::Char('P'), KeyModifiers::NONE);
        assert!(app.convert_job.contains("\"hevc\""));
        app.handle_key(KeyCode::Char('y'), KeyModifiers::NONE);
        let mut osc = Vec::new();
        app.flush_post_draw(&mut osc).unwrap();
        assert!(osc.starts_with(video::KITTY_CLEAR), "leaving Kitty tab must clear graphics first");
        let osc_str = String::from_utf8(osc).unwrap();
        assert!(osc_str.contains("\x1b]52;c;") && osc_str.ends_with('\x07'), "OSC 52 clipboard sequence emitted: {osc_str:?}");

        // Interactive `?` cheatsheet modal opens, renders keybindings, and closes on Esc
        app.handle_key(KeyCode::Char('?'), KeyModifiers::NONE);
        assert!(app.show_help);
        term.draw(|f| app.draw(f)).unwrap();
        let help_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(help_screen.contains("Keybindings & Commands"), "help modal rendered");
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        assert!(!app.show_help);

        // `--job <path>` loads declarative Job JSON into 5:Convert and defaults to Convert tab
        let job_path = std::env::temp_dir().join(format!("ironav-tui-job-{}.json", std::process::id()));
        std::fs::write(&job_path, serde_json::json!({ "input": &clip, "output": "out.mp4", "video": { "codec": "h264", "qp": 22 } }).to_string()).unwrap();
        let mut parsed_args = crate::Args { rest: vec!["--job".into(), job_path.display().to_string()] };
        let job_cfg = parse(&mut parsed_args).unwrap();
        assert_eq!(job_cfg.initial_tab, Tab::Convert);
        let mut job_app = TuiApp::new(job_cfg).unwrap();
        assert!(job_app.convert_job.contains("\"qp\": 22"), "{}", job_app.convert_job);
        assert_eq!(job_app.active_path.as_deref(), Some(clip.as_str()));

        // Mouse interactions: click header tab to switch to 1:Player, wheel scroll adjusts volume, click video toggles playback
        term.draw(|f| job_app.draw(f)).unwrap();
        use ratatui::crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
        job_app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 2,
            row: 0,
            modifiers: KeyModifiers::NONE,
        });
        assert_eq!(job_app.tab, Tab::Player, "clicking 1:Player tab switches tab");
        term.draw(|f| job_app.draw(f)).unwrap();
        let vol0 = job_app.player().unwrap().volume();
        job_app.handle_mouse(MouseEvent {
            kind: MouseEventKind::ScrollDown,
            column: 10,
            row: 10,
            modifiers: KeyModifiers::NONE,
        });
        assert!(job_app.player().unwrap().volume() < vol0, "mouse wheel adjusts volume");
        job_app.player().unwrap().pause();
        job_app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 10,
            row: 10,
            modifiers: KeyModifiers::NONE,
        });
        assert_ne!(job_app.player().unwrap().state(), ironav_player::State::Paused, "clicking video canvas toggles play/pause");

        // Multi-file playlist (`n`/`N`, `:next`/`:prev`), command history (`Up`/`Down`), and `Tab` completion
        let clip2 = write_split_y4m("playlist-2");
        let mut pl_args = crate::Args { rest: vec![clip.clone(), clip2.clone()] };
        let pl_cfg = parse(&mut pl_args).unwrap();
        assert_eq!(pl_cfg.playlist.len(), 2);
        let mut pl_app = TuiApp::new(pl_cfg).unwrap();
        assert_eq!(pl_app.playlist_idx, 0);
        pl_app.handle_key(KeyCode::Char('n'), KeyModifiers::NONE);
        assert_eq!(pl_app.playlist_idx, 1);
        assert_eq!(pl_app.active_path.as_deref(), Some(clip2.as_str()));
        pl_app.handle_key(KeyCode::Char('N'), KeyModifiers::NONE);
        assert_eq!(pl_app.playlist_idx, 0);
        // Command bar Tab autocomplete (`!pro` -> `!probe {"path":...}`, `renderer qu` -> `renderer quadrant`) + history
        pl_app.handle_key(KeyCode::Char(':'), KeyModifiers::NONE);
        for ch in "!pro".chars() {
            pl_app.handle_key(KeyCode::Char(ch), KeyModifiers::NONE);
        }
        pl_app.handle_key(KeyCode::Tab, KeyModifiers::NONE);
        assert!(pl_app.command_input.starts_with("!probe {\"path\":\""), "{}", pl_app.command_input);
        pl_app.handle_key(KeyCode::Esc, KeyModifiers::NONE);

        pl_app.execute_command("renderer quadrant");
        pl_app.handle_key(KeyCode::Char(':'), KeyModifiers::NONE);
        pl_app.handle_key(KeyCode::Up, KeyModifiers::NONE);
        assert_eq!(pl_app.command_input, "renderer quadrant");
        pl_app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert!(pl_app.command_input.is_empty());
        pl_app.handle_key(KeyCode::Esc, KeyModifiers::NONE);

        // `I` toggles the live playback Stats HUD overlay and `w` toggles the audio spectrum dock on 1:Player
        pl_app.handle_key(KeyCode::Char('I'), KeyModifiers::NONE);
        assert!(pl_app.show_stats);
        pl_app.handle_key(KeyCode::Char('w'), KeyModifiers::NONE);
        assert!(pl_app.show_audio_dock);
        term.draw(|f| pl_app.draw(f)).unwrap();
        let hud_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(hud_screen.contains("Stats HUD") && hud_screen.contains("Frames:"), "Stats HUD should render over player");
        pl_app.handle_key(KeyCode::Char('w'), KeyModifiers::NONE);
        assert!(!pl_app.show_audio_dock);
        pl_app.handle_key(KeyCode::Char('I'), KeyModifiers::NONE);
        assert!(!pl_app.show_stats);

        // Passing a directory to `ironav tui <dir>` auto-builds a sorted playlist of media files inside it
        let media_dir = std::env::temp_dir().join(format!("ironav-tui-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&media_dir);
        std::fs::create_dir_all(&media_dir).unwrap();
        let a_clip = media_dir.join("01_first.y4m");
        let b_clip = media_dir.join("02_second.y4m");
        std::fs::copy(&clip, &a_clip).unwrap();
        std::fs::copy(&clip2, &b_clip).unwrap();
        let dir_app = TuiApp::new(TuiConfig {
            playlist: vec![media_dir.display().to_string()],
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            ..Default::default()
        })
        .unwrap();
        assert_eq!(dir_app.playlist.len(), 2, "directory auto-expands media files into playlist");
        assert!(dir_app.active_path.as_deref().unwrap_or("").ends_with("01_first.y4m"));
        drop(dir_app);
        let _ = std::fs::remove_dir_all(&media_dir);

        // Seek-bar analysis markers (`◆`), `{`/`}` marker jumping, mouse drag scrub, `:save-job`/`:load-job`, and `4:Tools` `c` Copy CLI
        pl_app.analyze_items = vec![
            app::TimelineItem { time: 0.2, label: "intro".into(), detail: "{}".into() },
            app::TimelineItem { time: 1.0, label: "scene cut".into(), detail: "{}".into() },
            app::TimelineItem { time: 1.8, label: "outro".into(), detail: "{}".into() },
        ];
        pl_app.tab = Tab::Player;
        pl_app.player().unwrap().seek(0.0);
        term.draw(|f| pl_app.draw(f)).unwrap();
        let marker_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(marker_screen.contains('◆'), "analysis markers should render directly on the seek bar");
        pl_app.handle_key(KeyCode::Char('}'), KeyModifiers::NONE);
        assert!((pl_app.player().unwrap().position() - 1.0).abs() < 0.15, "}} jumps forward to next marker");
        pl_app.handle_key(KeyCode::Char('{'), KeyModifiers::NONE);
        assert!((pl_app.player().unwrap().position() - 0.2).abs() < 0.15, "{{ jumps back to previous marker");

        // Mouse drag scrubbing across seek bar seeks playback cleanly
        pl_app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Drag(MouseButton::Left),
            column: 40,
            row: 34,
            modifiers: KeyModifiers::NONE,
        });
        assert!(pl_app.player().unwrap().position() > 0.3, "mouse drag scrub on seek bar updates position");

        // A–B loop (`A`/`B`/`C`, `:ab`), seek-bar `┣`/`┫` span rendering, `X` `chunk_media` inspection, and `y` status JSON copy
        pl_app.player().unwrap().seek(0.2);
        pl_app.handle_key(KeyCode::Char('A'), KeyModifiers::NONE);
        pl_app.player().unwrap().seek(1.2);
        pl_app.handle_key(KeyCode::Char('B'), KeyModifiers::NONE);
        assert!(pl_app.ab_loop.0.is_some() && pl_app.ab_loop.1.is_some());
        term.draw(|f| pl_app.draw(f)).unwrap();
        let ab_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(ab_screen.contains('┣') && ab_screen.contains('┫') && ab_screen.contains("A–B"), "A–B span rendered on seek bar & status");
        pl_app.handle_key(KeyCode::Char('X'), KeyModifiers::NONE);
        let t0 = Instant::now();
        while pl_app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            pl_app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        pl_app.poll_bg();
        assert!(pl_app.show_command_output, "X opens Command Output drawer with chunk_media JSON");
        assert!(pl_app.command_output.as_deref().unwrap_or("").contains("\"frames\""), "{:?}", pl_app.command_output);
        pl_app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        pl_app.handle_key(KeyCode::Char('y'), KeyModifiers::NONE);
        let mut st_osc = Vec::new();
        pl_app.flush_post_draw(&mut st_osc).unwrap();
        assert!(String::from_utf8(st_osc).unwrap().starts_with("\x1b]52;c;"), "y copies player status JSON via OSC 52");
        pl_app.handle_key(KeyCode::Char('C'), KeyModifiers::NONE);
        assert_eq!(pl_app.ab_loop, (None, None));
        pl_app.execute_command("ab 0.3 1.4");
        assert_eq!(pl_app.ab_loop, (Some(0.3), Some(1.4)));
        pl_app.execute_command("ab off");
        assert_eq!(pl_app.ab_loop, (None, None));

        // Interactive `:save-job` and `:load-job` round-trip (and honor read-only policy)
        let saved_job = std::env::temp_dir().join(format!("ironav-tui-saved-job-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&saved_job);
        pl_app.execute_command(&format!("save-job {}", saved_job.display()));
        assert!(saved_job.exists(), ":save-job writes validated Job JSON");
        let mut ro = ironav_engine::policy::Policy::open();
        ro.read_only = true;
        ironav_engine::policy::with_policy(ro, || {
            assert!(pl_app.save_job_file(&saved_job.display().to_string()).is_err(), "read-only policy blocks save-job");
        });
        pl_app.execute_command(&format!("load-job {}", saved_job.display()));
        assert_eq!(pl_app.tab, Tab::Convert, ":load-job switches to 5:Convert");
        let _ = std::fs::remove_file(&saved_job);

        // `4:Tools` mouse click selects tool row, `f` toggles read-only filter, `r` resets edited args, and `c` emits OSC 52 with `ironav call <tool>`
        pl_app.tab = Tab::Tools;
        term.draw(|f| pl_app.draw(f)).unwrap();
        pl_app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 5,
            row: 7,
            modifiers: KeyModifiers::NONE,
        });
        assert_eq!(pl_app.tool_selected, 2, "clicking row in 4:Tools list selects that tool");
        let orig_args = pl_app.tool_args.clone();
        pl_app.tool_args = "{\"edited\":true}".into();
        pl_app.handle_key(KeyCode::Char('r'), KeyModifiers::NONE);
        assert_eq!(pl_app.tool_args, orig_args, "r resets tool args to defaults");
        pl_app.handle_key(KeyCode::Char('f'), KeyModifiers::NONE);
        assert!(pl_app.tool_read_only, "f toggles read-only tools filter");
        term.draw(|f| pl_app.draw(f)).unwrap();
        let ro_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(ro_screen.contains("· read-only"), "read-only badge shown in 4:Tools header");
        pl_app.handle_key(KeyCode::Char('f'), KeyModifiers::NONE);
        assert!(!pl_app.tool_read_only);
        pl_app.handle_key(KeyCode::Char('c'), KeyModifiers::NONE);
        let mut cli_osc = Vec::new();
        pl_app.flush_post_draw(&mut cli_osc).unwrap();
        let cli_osc_str = String::from_utf8(cli_osc).unwrap();
        assert!(cli_osc_str.starts_with("\x1b]52;c;") && cli_osc_str.ends_with('\x07'), "{cli_osc_str}");

        // `6:Ontology` `y` emits OSC 52 JSON and `:tools probe` switches to filtered 4:Tools
        pl_app.tab = Tab::Ontology;
        pl_app.handle_key(KeyCode::Char('y'), KeyModifiers::NONE);
        let mut onto_osc = Vec::new();
        pl_app.flush_post_draw(&mut onto_osc).unwrap();
        let onto_osc_str = String::from_utf8(onto_osc).unwrap();
        assert!(onto_osc_str.starts_with("\x1b]52;c;") && onto_osc_str.ends_with('\x07'), "{onto_osc_str}");
        pl_app.execute_command("tools probe");
        assert_eq!(pl_app.tab, Tab::Tools);
        assert_eq!(pl_app.tool_filter, "probe");
        pl_app.execute_command("tools");
        assert!(pl_app.tool_filter.is_empty());

        // Clicking while `?` help overlay is open dismisses it cleanly
        pl_app.handle_key(KeyCode::Char('?'), KeyModifiers::NONE);
        assert!(pl_app.show_help);
        pl_app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 10,
            row: 10,
            modifiers: KeyModifiers::NONE,
        });
        assert!(!pl_app.show_help, "clicking dismisses help overlay");

        // Command bar `!<tool> key=value` shorthand and bare `!probe` active-media auto-seeding
        pl_app.execute_command("!ontology_describe id=codec/h264");
        let t0 = Instant::now();
        while pl_app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            pl_app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        pl_app.poll_bg();
        assert!(pl_app.command_output.as_deref().unwrap_or("").contains("codec/h264"), "{:?}", pl_app.command_output);
        pl_app.execute_command("!probe");
        let t0 = Instant::now();
        while pl_app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            pl_app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        pl_app.poll_bg();
        assert!(pl_app.command_output.as_deref().unwrap_or("").contains("\"y4m\""), "{:?}", pl_app.command_output);
        pl_app.execute_command("!chunk_media");
        let t0 = Instant::now();
        while pl_app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            pl_app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        pl_app.poll_bg();
        let cm_out = pl_app.command_output.as_deref().unwrap_or("");
        assert!(cm_out.contains("\"frames\""), "{cm_out}");
        assert!(cm_out.contains("<inline jpeg_base64") || cm_out.contains("<inline png_base64"), "display compacts base64 blobs: {cm_out}");
        pl_app.handle_key(KeyCode::Esc, KeyModifiers::NONE);

        // `5:Convert` `Y` copies declarative Job JSON via OSC 52
        pl_app.tab = Tab::Convert;
        pl_app.handle_key(KeyCode::Char('Y'), KeyModifiers::NONE);
        let mut job_osc = Vec::new();
        pl_app.flush_post_draw(&mut job_osc).unwrap();
        let job_osc_str = String::from_utf8(job_osc).unwrap();
        assert!(job_osc_str.starts_with("\x1b]52;c;") && job_osc_str.ends_with('\x07'), "{job_osc_str}");

        // `z` toggles VideoScale::Fit <-> Fill, and `P` opens interactive Playlist modal
        pl_app.tab = Tab::Player;
        assert_eq!(pl_app.video_scale(), video::VideoScale::Fit);
        pl_app.handle_key(KeyCode::Char('z'), KeyModifiers::NONE);
        assert_eq!(pl_app.video_scale(), video::VideoScale::Fill);
        term.draw(|f| pl_app.draw(f)).unwrap();
        let fill_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(fill_screen.contains("·fill]"), "Fill mode badge shown in player info bar");
        pl_app.execute_command("zoom fit");
        assert_eq!(pl_app.video_scale(), video::VideoScale::Fit);

        pl_app.handle_key(KeyCode::Char('P'), KeyModifiers::NONE);
        assert!(pl_app.show_playlist);
        term.draw(|f| pl_app.draw(f)).unwrap();
        let pl_screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(pl_screen.contains("Playlist (2 items)"), "Playlist modal renders all tracks");
        pl_app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        pl_app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(!pl_app.show_playlist);
        assert_eq!(pl_app.playlist_idx, 1, "Enter in playlist modal jumps to selected track");

        // Passing an `.m3u` playlist file expands its entries directly into TuiApp::playlist
        let m3u_dir = std::env::temp_dir().join(format!("ironav-tui-m3u-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&m3u_dir);
        std::fs::create_dir_all(&m3u_dir).unwrap();
        std::fs::copy(&clip, m3u_dir.join("one.y4m")).unwrap();
        std::fs::copy(&clip2, m3u_dir.join("two.y4m")).unwrap();
        let m3u_path = m3u_dir.join("list.m3u");
        std::fs::write(&m3u_path, "#EXTM3U\none.y4m\ntwo.y4m\n").unwrap();
        let m3u_app = TuiApp::new(TuiConfig {
            file: Some(m3u_path.display().to_string()),
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            ..Default::default()
        })
        .unwrap();
        assert_eq!(m3u_app.playlist.len(), 2, "M3U playlist expands into TUI playlist");
        assert!(m3u_app.active_path.as_deref().unwrap_or("").ends_with("one.y4m"));
        drop(m3u_app);
        let _ = std::fs::remove_dir_all(&m3u_dir);

        // `--scale fill`, `--sub FILE`, and unknown-option rejection in CLI flag parsing
        let mut scale_args = crate::Args {
            rest: vec!["--scale".into(), "fill".into(), "--sub".into(), srt.display().to_string(), clip.clone()],
        };
        let parsed = parse(&mut scale_args).unwrap();
        assert_eq!(parsed.scale, VideoScale::Fill);
        assert_eq!(parsed.subtitle.as_deref(), Some(srt.to_str().unwrap()));
        let mut bad_args = crate::Args { rest: vec!["--bogus-flag".into(), clip.clone()] };
        assert!(parse(&mut bad_args).is_err(), "unknown flag must fail cleanly");
        for (flag, val) in [("--start", "inf"), ("--start", "-1"), ("--volume", "nan"), ("--volume", "3")] {
            let mut out_of_range = crate::Args { rest: vec![flag.into(), val.into(), clip.clone()] };
            assert!(parse(&mut out_of_range).is_err(), "{flag} {val} must be refused");
        }

        let _ = std::fs::remove_file(&clip2);
        let _ = std::fs::remove_file(&job_path);
        let _ = std::fs::remove_file(&srt);
        let _ = std::fs::remove_file(&clip);
    }
    #[test]
    fn playlist_index_nested_playlists_scrolled_list_clicks_and_stale_analysis() {
        use ratatui::crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
        let key = |app: &mut TuiApp, c: KeyCode| {
            app.handle_key(c, KeyModifiers::NONE);
        };
        let (a, b, c, d) = (write_split_y4m("fix-a"), write_split_y4m("fix-b"), write_split_y4m("fix-c"), write_split_y4m("fix-d"));
        let mut app = TuiApp::new(parse(&mut crate::Args { rest: vec![a.clone(), b.clone(), c.clone()] }).unwrap()).unwrap();
        assert_eq!((app.playlist_idx, app.active_path.as_deref()), (0, Some(a.as_str())));

        // Removing the playing item: the item after it plays next, and nothing is marked as playing meanwhile.
        key(&mut app, KeyCode::Char('P'));
        assert!(app.show_playlist);
        key(&mut app, KeyCode::Char('d'));
        assert_eq!(app.playlist, vec![b.clone(), c.clone()]);
        assert!(app.playlist_detached, "the playing item is no longer listed");
        key(&mut app, KeyCode::Esc);
        key(&mut app, KeyCode::Char('n'));
        assert_eq!(app.active_path.as_deref(), Some(b.as_str()), "n plays the item after the removed one, not the one after that");
        assert_eq!(app.playlist_idx, 0);
        assert!(!app.playlist_detached);

        // A file opened from outside the playlist joins it, so the index stays on what is playing.
        app.open_media(&d).unwrap();
        assert_eq!(app.playlist.last(), Some(&d));
        assert_eq!(app.playlist_idx, app.playlist.len() - 1);

        // A playlist whose first entry is itself is refused instead of recursing until the stack overflows.
        let m3u = std::env::temp_dir().join(format!("ironav-self-{}.m3u", std::process::id()));
        std::fs::write(&m3u, format!("{}\n{a}\n", m3u.display())).unwrap();
        let err = app.open_media(&m3u.display().to_string()).expect_err("nested playlist");
        assert!(err.message.contains("nested playlists"), "{}", err.message);

        // An analysis that finishes after another file was opened is dropped; one for the open file is kept.
        let analyze = |app: &mut TuiApp, switch_to: Option<&str>| {
            app.tab = Tab::Analyze;
            key(app, KeyCode::Char('t'));
            if let Some(other) = switch_to {
                app.open_media(other).unwrap();
            }
            let t0 = Instant::now();
            while app.analyze_items.is_empty() && t0.elapsed() < Duration::from_secs(5) {
                app.poll_bg();
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        app.open_media(&a).unwrap();
        analyze(&mut app, Some(&b));
        assert!(app.analyze_items.is_empty(), "a's time chunks must not land on b");
        analyze(&mut app, None);
        assert!(!app.analyze_items.is_empty(), "an analysis of the open file is shown");

        // Clicking a row of a list scrolled to keep the selection in view picks that row, not one off screen.
        app.tab = Tab::Tools;
        app.tool_selected = 15;
        let mut term = Terminal::new(TestBackend::new(100, 16)).unwrap();
        term.draw(|f| app.draw(f)).unwrap();
        // The selected row is the one drawn in the list's orange highlight.
        let buf = term.backend().buffer().clone();
        let row = (0..buf.area.height).find(|&y| buf[(3, y)].bg == Color::Rgb(249, 115, 22)).expect("selected tool visible in the list");
        assert!(row < 15, "the list scrolled (row {row}), so clicks must add its offset");
        let click = |app: &mut TuiApp, y: u16| {
            app.handle_mouse(MouseEvent { kind: MouseEventKind::Down(MouseButton::Left), column: 3, row: y, modifiers: KeyModifiers::NONE });
        };
        click(&mut app, row - 1);
        assert_eq!(app.tool_selected, 14, "the row above the selection is tool 14");

        let _ = std::fs::remove_file(&m3u);
        for f in [a, b, c, d] {
            let _ = std::fs::remove_file(f);
        }
    }
    #[test]
    fn an_ab_loop_ending_past_the_clip_loops_instead_of_stopping() {
        let clip = write_split_y4m("ab-past-end"); // 2 s
        let mut app = TuiApp::new(parse(&mut crate::Args { rest: vec![clip.clone()] }).unwrap()).unwrap();
        app.ab_loop = (Some(0.5), Some(9999.0));
        let pl = app.player().unwrap();
        pl.seek(1.7);
        pl.play();
        let (t0, mut looped) = (Instant::now(), false);
        while t0.elapsed() < Duration::from_secs(5) && !looped {
            app.poll_bg();
            let pl = app.player().unwrap();
            looped = pl.state() != ironav_player::State::Ended && (0.5..1.2).contains(&pl.position());
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(looped, "playback should go back to A instead of ending (state {:?}, at {})", app.player().unwrap().state(), app.player().unwrap().position());
        let _ = std::fs::remove_file(&clip);
    }
    #[test]
    fn removing_the_last_playing_item_ends_the_playlist_and_reverse_play_ignores_an_ab_loop() {
        let (a, b, c) = (write_split_y4m("last-a"), write_split_y4m("last-b"), write_split_y4m("last-c"));
        let mut app = TuiApp::new(parse(&mut crate::Args { rest: vec![a.clone(), b.clone(), c.clone()] }).unwrap()).unwrap();
        for _ in 0..2 {
            app.handle_key(KeyCode::Char('n'), KeyModifiers::NONE);
        }
        assert_eq!(app.active_path.as_deref(), Some(c.as_str()));
        app.handle_key(KeyCode::Char('P'), KeyModifiers::NONE);
        app.handle_key(KeyCode::Char('d'), KeyModifiers::NONE);
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        assert_eq!((app.playlist.len(), app.playlist_idx), (2, 2), "nothing is next after the removed last item");
        // c plays out: auto-advance must not go back to b.
        let pl = app.player().unwrap().clone();
        pl.seek(1.8);
        pl.play();
        let t0 = Instant::now();
        while pl.state() != ironav_player::State::Ended && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        for _ in 0..20 {
            app.poll_bg();
        }
        assert_eq!(app.active_path.as_deref(), Some(c.as_str()), "playback stops after the removed last item");
        app.handle_key(KeyCode::Char('n'), KeyModifiers::NONE);
        assert_eq!(app.active_path.as_deref(), Some(a.as_str()), "n wraps to the first item");

        // Played backwards to the start with an A-B loop set, the clip stops at 0 instead of restarting at A.
        app.ab_loop = (Some(0.5), Some(1.5));
        let pl = app.player().unwrap().clone();
        pl.seek(0.3);
        pl.play_at_rate(-1.0).unwrap();
        let t0 = Instant::now();
        while pl.state() != ironav_player::State::Ended && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        for _ in 0..20 {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(pl.state(), ironav_player::State::Ended, "reverse playback ends at 0 (at {})", pl.position());
        for f in [a, b, c] {
            let _ = std::fs::remove_file(f);
        }
    }
    #[test]
    fn removing_a_current_live_entry_does_not_start_the_next_file_and_paths_are_not_listed_twice() {
        let (a, b) = (write_split_y4m("live-a"), write_split_y4m("live-b"));
        let cam = "rtsp://127.0.0.1:9/cam".to_string();
        let mut app = TuiApp::new(parse(&mut crate::Args { rest: vec![a.clone(), cam.clone(), b.clone()] }).unwrap()).unwrap();
        // a plays out and the playlist moves on to the live entry, leaving a's player Ended behind it.
        let pl = app.player().unwrap().clone();
        pl.seek(1.8);
        pl.play();
        let t0 = Instant::now();
        while app.playlist_idx != 1 && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.playlist_idx, 1, "the playlist moved on to the live entry");
        app.open_playlist_modal(); // the cursor starts on the current (live) entry
        app.handle_key(KeyCode::Char('d'), KeyModifiers::NONE);
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        for _ in 0..20 {
            app.poll_bg();
        }
        assert_ne!(app.active_path.as_deref(), Some(b.as_str()), "b waits its turn instead of opening at once");

        // The same file under another spelling is found in the playlist, not appended again.
        let other_spelling = std::fs::canonicalize(&b).unwrap().display().to_string();
        assert_ne!(other_spelling, b);
        app.open_media(&other_spelling).unwrap();
        assert_eq!((app.playlist.len(), app.playlist_idx), (2, 1), "{:?}", app.playlist);
        app.close_live_stream();
        for f in [a, b] {
            let _ = std::fs::remove_file(f);
        }
    }
    #[test]
    fn a_stream_started_by_hand_does_not_stop_the_playlist() {
        let (a, b) = (write_split_y4m("hand-a"), write_split_y4m("hand-b"));
        let mut app = TuiApp::new(parse(&mut crate::Args { rest: vec![a.clone(), b.clone()] }).unwrap()).unwrap();
        app.start_live_stream("rtsp://127.0.0.1:9/cam");
        let pl = app.player().unwrap().clone();
        pl.seek(1.8);
        pl.play();
        let t0 = Instant::now();
        while app.active_path.as_deref() != Some(b.as_str()) && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.active_path.as_deref(), Some(b.as_str()), "a ends and b plays, whatever the Live tab is watching");
        app.close_live_stream();
        for f in [a, b] {
            let _ = std::fs::remove_file(f);
        }
    }
}
