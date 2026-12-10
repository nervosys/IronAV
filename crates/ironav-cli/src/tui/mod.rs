//! `ironav tui` — agentic-first Rust TUI with direct in-terminal video playback,
//! live MCP attach, interactive command bar, analysis-to-seek navigation, 30-tool
//! workbench, declarative Job converter, and ontology browser.

pub mod app;
pub mod video;

pub use app::{Tab, TuiApp, TuiConfig};
pub use video::VideoRenderer;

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
        Some(r) => VideoRenderer::parse(&r).ok_or_else(|| Error::invalid_arg(format!("unknown --renderer '{r}'")).alternatives(["half", "quadrant", "ascii"]))?,
        None => VideoRenderer::HalfBlock,
    };
    let initial_tab = match a.flag(&["--tab"])? {
        Some(t) => Tab::parse(&t).ok_or_else(|| Error::invalid_arg(format!("unknown --tab '{t}'")).alternatives(["player", "analyze", "tools", "convert", "ontology", "agent"]))?,
        None => Tab::Player,
    };
    let enable_mcp = a.switch(&["--mcp"]);
    let show_agent_dock = !a.switch(&["--no-agent-panel", "--no-agent-dock"]);
    let file = if a.rest.is_empty() { None } else { Some(a.rest.remove(0)) };
    if let Some(extra) = a.rest.first() {
        return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
    }

    Ok(TuiConfig {
        file,
        open_opts: opts,
        renderer,
        initial_tab,
        enable_mcp,
        show_agent_dock,
    })
}

/// Run the full-screen agentic Rust TUI on an interactive terminal.
pub fn run(cfg: TuiConfig) -> Result<()> {
    if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        return Err(Error::invalid_arg("`ironav tui` requires an interactive terminal on stdin and stdout")
            .hint("for non-interactive or scripted agent use, run `ironav mcp`, `ironav call <tool>`, or `ironav play --json <file>`"));
    }
    ironav_engine::audit::set_caller(ironav_engine::audit::Caller::Tui);
    let mut app = TuiApp::new(cfg)?;
    let mut term = ratatui::init();
    let _ = ratatui::crossterm::execute!(std::io::stdout(), ratatui::crossterm::event::EnableMouseCapture);
    let result = (|| -> Result<()> {
        loop {
            app.poll_bg();
            term.draw(|f| app.draw(f))?;
            if event::poll(Duration::from_millis(16))? {
                match event::read()? {
                    Event::Key(k) if k.kind != KeyEventKind::Release => {
                        if app.handle_key(k.code, k.modifiers) {
                            return Ok(());
                        }
                    }
                    Event::Mouse(m) => app.handle_mouse(m),
                    _ => {}
                }
            }
        }
    })();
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
        while t0.elapsed() < Duration::from_secs(5) {
            term.draw(|f| app.draw(f)).unwrap();
            let buf = term.backend().buffer();
            if buf.content().iter().any(|c| matches!(c.fg, Color::Rgb(r, g, b) if r > 200 && g < 30 && b < 30)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("video frame did not render in terminal within 5s");
    }

    #[test]
    fn all_three_video_renderers_draw_true_color_video_directly_in_terminal() {
        let clip = write_split_y4m("renderers");
        let cfg = TuiConfig {
            file: Some(clip.clone()),
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            renderer: VideoRenderer::HalfBlock,
            initial_tab: Tab::Player,
            enable_mcp: false,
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

        // 3. Cycle to Ascii renderer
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
        let _ = std::fs::remove_file(&clip);
    }

    #[test]
    fn live_mcp_attach_and_command_bar_drive_tui_player_and_record_activity() {
        let clip = write_split_y4m("mcp");
        let cfg = TuiConfig {
            file: Some(clip.clone()),
            open_opts: OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() },
            renderer: VideoRenderer::HalfBlock,
            initial_tab: Tab::Player,
            enable_mcp: true,
            show_agent_dock: true,
        };
        let mut app = TuiApp::new(cfg).unwrap();
        let mut term = Terminal::new(TestBackend::new(120, 36)).unwrap();
        wait_for_frame(&mut app, &mut term);

        let link = app.mcp_link().expect("enable_mcp starts MCP attach link");
        let client = Client::parse(&link.connection_value()).unwrap();

        let status = client.call("play_status", &json!({})).unwrap();
        assert_eq!(status["session"], "desktop");
        let seek = client.call("play_control", &json!({ "cmd": "seek", "to": 1.0 })).unwrap();
        assert!((seek["position"].as_f64().unwrap() - 1.0).abs() < 0.05);
        let rate = client.call("play_control", &json!({ "cmd": "rate", "value": 2.0 })).unwrap();
        assert_eq!(rate["rate"], 2.0);
        let snap = client.call("play_control", &json!({ "cmd": "snapshot", "max_width": 32 })).unwrap();
        assert_eq!(snap["snapshot"]["width"], 32);
        assert_eq!(link.call_count(), 4);

        // Agent dock shows live MCP attachment and recent activity
        term.draw(|f| app.draw(f)).unwrap();
        let screen: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(screen.contains("ATTACHED"), "Agent dock must show MCP attached state");

        // Interactive command bar: player command + !engine tool
        app.execute_command("seek to=0.5");
        assert!((app.player().unwrap().position() - 0.5).abs() < 0.05);
        app.execute_command("!capabilities");
        let t0 = Instant::now();
        while app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        app.poll_bg();
        assert!(app.command_output.as_deref().unwrap_or("").contains("\"IronAV\""));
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

        // Run time chunks from Analyze tab and jump via Enter to seek the player
        app.tab = Tab::Analyze;
        app.handle_key(KeyCode::Char('t'), KeyModifiers::NONE);
        let t0 = Instant::now();
        while app.is_bg_running() && t0.elapsed() < Duration::from_secs(5) {
            app.poll_bg();
            std::thread::sleep(Duration::from_millis(10));
        }
        app.poll_bg();
        assert!(!app.analyze_items.is_empty(), "chunking populates timeline items");
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(app.tab, Tab::Player);
        let _ = std::fs::remove_file(&clip);
    }
}
