//! IronAV's native desktop GUI (egui/eframe): converter workbench and media player. Both
//! expose the engine's declarative tool, job, ontology, and MCP interfaces directly alongside
//! human controls.

mod app;
mod audio_tools;
mod gpu;
mod picker;
mod player;
mod player_style;
mod subtitles;
pub mod model;

use ironav_core::{Error, ErrorCode, Result};

/// Startup options for the converter workbench window.
#[derive(Debug, Clone, Default)]
pub struct GuiOptions {
    pub initial_file: Option<String>,
    /// Optional path to a Job JSON file to load into the form and Agent workbench.
    pub initial_job: Option<String>,
    /// Start directly on the Agent control center tab.
    pub agent_view: bool,
}

/// Startup options for the media player window.
#[derive(Debug, Clone, Default)]
pub struct PlayerOptions {
    pub initial_file: Option<String>,
    /// Optional external subtitle file to load once the initial video opens.
    pub subtitle: Option<String>,
    /// Optional starting playback offset in seconds (applied to the initial open).
    pub start: f64,
    /// Optional initial playback volume multiplier (`1.0` = 100%).
    pub volume: Option<f32>,
    /// Enable repeat/looping on startup.
    pub looping: bool,
    /// Open paused instead of auto-playing the initial file.
    pub paused: bool,
    /// Hardware acceleration policy (`auto`, `off`, `require`, or backend name).
    pub hwaccel: Option<String>,
    /// Start the local MCP attach listener immediately so an agent can connect.
    pub enable_mcp: bool,
    /// Open with the Agent panel visible.
    pub agent_view: bool,
    /// Print one JSON handshake line with the MCP attach config on stdout after binding.
    pub print_mcp: bool,
    /// Optional path where the live MCP attach JSON config is written while MCP is active (removed on exit).
    pub mcp_file: Option<std::path::PathBuf>,
}

/// Open the main window and block until it is closed. Must run on the main thread.
pub fn run(initial_file: Option<String>) -> Result<()> {
    run_with(GuiOptions { initial_file, ..Default::default() })
}

/// Open the main window with explicit agentic startup options. Must run on the main thread.
pub fn run_with(opts: GuiOptions) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("IronAV")
            .with_inner_size([1120.0, 780.0])
            .with_min_inner_size([680.0, 520.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "IronAV",
        options,
        Box::new(move |cc| Ok(Box::new(app::App::with_options(cc.egui_ctx.clone(), opts.clone())))),
    )
    .map_err(|e| {
        Error::new(ErrorCode::Internal, format!("could not start the native GUI: {e}"))
            .hint("on a headless machine use `ironav tui`, `ironav gui --web`, or the CLI/MCP interfaces")
    })
}

/// Open the player window and block until it is closed. Must run on the main thread.
pub fn run_player(initial_file: Option<String>) -> Result<()> {
    run_player_with(PlayerOptions { initial_file, ..Default::default() })
}

/// Open the player window with explicit agentic startup options. Must run on the main thread.
pub fn run_player_with(opts: PlayerOptions) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("IronAV Player")
            .with_inner_size([1024.0, 640.0])
            .with_min_inner_size([520.0, 320.0])
            .with_drag_and_drop(true),
        // wgpu is eframe's default backend; named here because the video view is a wgpu paint callback.
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    let make = move |cc: &eframe::CreationContext<'_>| {
        // The GPU video path needs a wgpu render state; without one the player converts on the CPU.
        let gpu = cc.wgpu_render_state.as_ref().map(gpu::install).is_some();
        let audio_gpu = cc.wgpu_render_state.as_ref().is_some_and(audio_tools::install_gpu);
        let app = player::PlayerApp::with_options(opts.clone(), gpu, cc.egui_ctx.clone(), player_style::theme_file())
            .with_audio_gpu(audio_gpu);
        Ok(Box::new(app) as Box<dyn eframe::App>)
    };
    eframe::run_native("IronAV Player", options, Box::new(make))
        .map_err(|e| Error::new(ErrorCode::Internal, format!("could not start the player window: {e}")).hint("on a headless machine use `ironav tui` or `ironav play`, which support terminal and JSON modes"))
}
