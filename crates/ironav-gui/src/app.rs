use crate::model::{
    cli_line, encodable_codecs_for, format_supports_media, writable_formats, FilterState, Settings, Source, PRESETS,
};
use crate::GuiOptions;
use eframe::egui::{self, Color32, RichText};
use ironav_codec::FILTERS;
use ironav_core::{Error, MediaType};
use ironav_engine::desktop::mcp_server_config;
use ironav_engine::{call_tool, call_tool_with, ontology, tools, Ctx, Job, Latency, ProResProfile};
use ironav_formats::FORMATS;
use ironav_hwaccel::{linked_backends, probe_all, Platform, ProbeResult, ProbeState, PROVIDERS};
use ironav_ontology::Kind;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

const OK: Color32 = Color32::from_rgb(63, 185, 80);
const WARN: Color32 = Color32::from_rgb(210, 153, 34);
const BAD: Color32 = Color32::from_rgb(248, 81, 73);
const ACCENT: Color32 = Color32::from_rgb(249, 115, 22);
const MAX_ACTIVITY: usize = 100;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Summary,
    Video,
    Audio,
    Filters,
    Hardware,
    Agent,
    Ontology,
}

const TABS: [(Tab, &str); 7] = [
    (Tab::Summary, "Summary"),
    (Tab::Video, "Video"),
    (Tab::Audio, "Audio"),
    (Tab::Filters, "Filters"),
    (Tab::Hardware, "Hardware"),
    (Tab::Agent, "Agent"),
    (Tab::Ontology, "Ontology"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum AgentSubTab {
    Job,
    Tools,
    Mcp,
}

// Done carries a JSON Value; boxing it would touch every use for one message per call.
#[allow(clippy::large_enum_variant)]
enum Msg {
    Progress { id: u64, bytes_in: u64 },
    Done { id: u64, result: Result<Value, Error>, ms: u64 },
    ToolProgress { run_id: u64, message: String },
    ToolDone { run_id: u64, tool: String, result: Result<Value, Error>, ms: u64 },
}

enum ItemState {
    Queued,
    Running,
    Done(String),
    Failed(Error),
}

struct Item {
    id: u64,
    job: Job,
    label: String,
    size: u64,
    progress: f32,
    state: ItemState,
    cancel: Arc<AtomicBool>,
}

struct ActivityEntry {
    ts: String,
    tool: String,
    ok: bool,
    ms: u64,
    detail: String,
}

#[derive(Default)]
struct OntoState {
    query: String,
    kind: Option<Kind>,
    results: Vec<(String, String, bool)>,
    detail: String,
    dirty: bool,
}

struct AgentState {
    subtab: AgentSubTab,
    job_text: String,
    job_dirty: bool,
    job_status: Option<(bool, String)>,
    tool_filter: String,
    tool_read_only: bool,
    selected_tool: String,
    tool_args: String,
    show_schema: bool,
    tool_running: Option<(u64, String, Arc<AtomicBool>, String)>,
    next_tool_run: u64,
    tool_output: String,
    tool_raw_output: String,
    tool_ok: Option<bool>,
    tool_ms: Option<u64>,
    mcp_config_text: String,
    activity: VecDeque<ActivityEntry>,
}

impl AgentState {
    fn new() -> Self {
        let first = tools().first().map(|t| t.name.to_string()).unwrap_or_else(|| "capabilities".into());
        let mcp_config_text = serde_json::to_string_pretty(&mcp_server_config("ironav", None)).unwrap_or_default();
        Self {
            subtab: AgentSubTab::Job,
            job_text: serde_json::to_string_pretty(&Job::default()).unwrap_or_default(),
            job_dirty: false,
            job_status: None,
            tool_filter: String::new(),
            tool_read_only: false,
            selected_tool: first,
            tool_args: "{}".into(),
            show_schema: false,
            tool_running: None,
            next_tool_run: 1,
            tool_output: String::new(),
            tool_raw_output: String::new(),
            tool_ok: None,
            tool_ms: None,
            mcp_config_text,
            activity: VecDeque::new(),
        }
    }

    fn log(&mut self, tool: impl Into<String>, ok: bool, ms: u64, detail: impl Into<String>) {
        if self.activity.len() >= MAX_ACTIVITY {
            self.activity.pop_back();
        }
        self.activity.push_front(ActivityEntry {
            ts: ironav_engine::live::now_iso(),
            tool: tool.into(),
            ok,
            ms,
            detail: detail.into(),
        });
    }
}

pub struct App {
    ctx: egui::Context,
    src: Option<Source>,
    s: Option<Settings>,
    tab: Tab,
    plan: Option<Result<Value, Error>>,
    open_error: Option<Error>,
    queue: Vec<Item>,
    queue_active: bool,
    next_id: u64,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    probes: Vec<ProbeResult>,
    onto: OntoState,
    agent: AgentState,
}

enum ToolbarAction {
    Open,
    Play,
    Plan,
    Enqueue,
    Start,
}

fn seed_tool_args(tool: &str, src: Option<&Source>, settings: Option<&Settings>) -> String {
    let path = src.map(|s| s.path.as_str());
    let v = match tool {
        "probe" => json!({ "path": path.unwrap_or("") }),
        "plan" | "run" => match (src, settings) {
            (Some(src), Some(s)) => serde_json::to_value(s.job(src)).unwrap_or_else(|_| json!({})),
            _ => serde_json::to_value(Job::default()).unwrap_or_else(|_| json!({})),
        },
        "analyze" => json!({ "input": path.unwrap_or(""), "level": "digest" }),
        "analyze_thumbnails" => json!({ "input": path.unwrap_or(""), "thumbnail_dir": "thumbs" }),
        "chunk" => json!({ "input": path.unwrap_or(""), "mode": "scene" }),
        "chunk_media" => json!({ "input": path.unwrap_or(""), "t": 0.0, "t_end": 5.0, "frames": 4 }),
        "ontology_search" => json!({ "query": "h264", "limit": 20 }),
        "ontology_describe" => json!({ "id": "codec/h264" }),
        "ontology_explain_conversion" => json!({ "from": "h264", "to": "hevc" }),
        "hardware_select" => json!({ "codec": "h264", "direction": "decode", "policy": "auto" }),
        "play_open" => json!({ "path": path.unwrap_or(""), "audio": "silent", "autoplay": false }),
        "play_status" => json!({}),
        "play_control" => json!({ "session": "p1", "cmd": "status" }),
        "play_close" => json!({ "session": "p1" }),
        "stream_open" => json!({ "source": path.unwrap_or(""), "level": "events" }),
        _ => json!({}),
    };
    serde_json::to_string_pretty(&v).unwrap_or_else(|_| "{}".into())
}

impl App {
    pub fn with_options(ctx: egui::Context, opts: GuiOptions) -> Self {
        let (tx, rx) = channel();
        let mut a = App {
            ctx,
            src: None,
            s: None,
            tab: if opts.agent_view { Tab::Agent } else { Tab::Summary },
            plan: None,
            open_error: None,
            queue: Vec::new(),
            queue_active: false,
            next_id: 1,
            tx,
            rx,
            probes: probe_all(),
            onto: OntoState { dirty: true, ..Default::default() },
            agent: AgentState::new(),
        };
        if let Some(p) = opts.initial_file {
            a.open(&p, !opts.agent_view);
        }
        if let Some(job_path) = opts.initial_job {
            a.load_job_file(&job_path);
        }
        a
    }

    fn load_job_file(&mut self, path: &str) {
        let res = (|| -> Result<Job, Error> {
            ironav_engine::policy::check_read(path)?;
            let text = std::fs::read_to_string(path)?;
            Job::from_json_text(&text).map_err(|e| Error::invalid_arg(format!("invalid job file '{path}': {e}")))
        })();
        match res {
            Ok(job) => {
                self.agent.job_text = serde_json::to_string_pretty(&job).unwrap_or_default();
                self.apply_job_to_form(&job);
                self.tab = Tab::Agent;
                self.agent.subtab = AgentSubTab::Job;
            }
            Err(e) => {
                self.open_error = Some(e);
                self.tab = Tab::Agent;
            }
        }
    }

    fn sync_job_from_form(&mut self) {
        if let (Some(src), Some(s)) = (&self.src, &self.s) {
            let job = s.job(src);
            self.agent.job_text = serde_json::to_string_pretty(&job).unwrap_or_default();
            self.agent.job_dirty = false;
            self.agent.job_status = Some((true, "Synced Job JSON from form.".into()));
        }
    }

    fn apply_job_to_form(&mut self, job: &Job) {
        if !job.input.is_empty() && self.src.as_ref().is_none_or(|s| s.path != job.input) {
            self.open(&job.input, false);
            if self.src.as_ref().is_none_or(|s| s.path != job.input) {
                // The job's input did not open: applying its settings to the source still shown would
                // describe a conversion of the wrong file. Keep the job text as loaded and say why.
                let why = self.open_error.as_ref().map_or(String::new(), |e| format!(": {}", e.message));
                self.agent.job_dirty = true;
                self.agent.job_status = Some((false, format!("Could not open the job's input '{}'{why}. The form still shows the previous source.", job.input)));
                return;
            }
        }
        if let Some(s) = &mut self.s {
            match s.apply_job(job) {
                Ok(()) => {
                    self.agent.job_dirty = false;
                    self.agent.job_status = Some((true, "Applied Job JSON to form settings.".into()));
                }
                Err(e) => {
                    self.agent.job_dirty = true;
                    self.agent.job_status = Some((false, e.message));
                }
            }
        } else if self.open_error.is_none() {
            self.agent.job_dirty = true;
            self.agent.job_status = Some((false, "Open a valid input file first to populate form controls.".into()));
        } else {
            self.agent.job_dirty = true;
        }
    }

    fn open(&mut self, path: &str, switch_to_summary: bool) {
        self.plan = None;
        match Source::open(path) {
            Ok(src) => match Settings::for_source(&src) {
                Some(s) => {
                    self.open_error = None;
                    let job = s.job(&src);
                    self.agent.job_text = serde_json::to_string_pretty(&job).unwrap_or_default();
                    self.agent.job_dirty = false;
                    self.agent.tool_args = seed_tool_args(&self.agent.selected_tool, Some(&src), Some(&s));
                    self.s = Some(s);
                    self.src = Some(src);
                    if switch_to_summary {
                        self.tab = Tab::Summary;
                    }
                }
                None => {
                    self.open_error = Some(Error::invalid_input("no writable output format fits this source's media type"));
                }
            },
            Err(e) => self.open_error = Some(e),
        }
    }

    fn pick_source(&mut self) {
        let exts: Vec<&str> = FORMATS.iter().filter(|f| f.demux).flat_map(|f| f.extensions.iter().copied()).collect();
        let mut d = rfd::FileDialog::new().set_title("Open source").add_filter("Media files", &exts).add_filter("All files", &["*"]);
        if let Some(dir) = self.src.as_ref().and_then(|s| std::path::Path::new(&s.path).parent()) {
            d = d.set_directory(dir);
        }
        if let Some(p) = d.pick_file() {
            self.open(&p.display().to_string(), true);
        }
    }

    fn launch_player(&mut self) {
        let Some(src) = &self.src else { return };
        let Ok(exe) = std::env::current_exe() else { return };
        let _ = std::process::Command::new(exe).args(["--play", "--mcp", "--agent", &src.path]).spawn();
    }

    fn run_plan_via_tool(&mut self, job: &Job) -> Result<Value, Error> {
        let t0 = Instant::now();
        let v = serde_json::to_value(job).map_err(|e| Error::invalid_arg(format!("invalid job: {e}")))?;
        let res = call_tool("plan", &v);
        let ms = t0.elapsed().as_millis() as u64;
        match &res {
            Ok(p) => {
                let n = p["steps"].as_array().map_or(0, Vec::len);
                self.agent.log("plan", true, ms, format!("{n} step(s)"));
            }
            Err(e) => self.agent.log("plan", false, ms, e.message.clone()),
        }
        res
    }

    fn enqueue_job(&mut self, job: Job, size_hint: u64) {
        let name = |p: &str| std::path::Path::new(p).file_name().and_then(|n| n.to_str()).unwrap_or(p).to_string();
        let size = if size_hint > 0 { size_hint } else { std::fs::metadata(&job.input).map(|m| m.len()).unwrap_or(1) };
        self.queue.push(Item {
            id: self.next_id,
            label: format!("{} → {}", name(&job.input), name(&job.output)),
            job,
            size,
            progress: 0.0,
            state: ItemState::Queued,
            cancel: Arc::new(AtomicBool::new(false)),
        });
        self.next_id += 1;
    }

    fn enqueue(&mut self) {
        let (Some(src), Some(s)) = (&self.src, &self.s) else { return };
        let job = s.job(src);
        let size = src.size;
        self.enqueue_job(job, size);
    }

    fn start_next(&mut self) {
        if self.queue.iter().any(|i| matches!(i.state, ItemState::Running)) {
            return;
        }
        let Some(item) = self.queue.iter_mut().find(|i| matches!(i.state, ItemState::Queued)) else {
            self.queue_active = false;
            return;
        };
        item.state = ItemState::Running;
        item.cancel.store(false, Ordering::Relaxed);
        let (id, job, cancel, tx, ctx) = (item.id, item.job.clone(), item.cancel.clone(), self.tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let result = serde_json::to_value(&job)
                .map_err(|e| Error::invalid_arg(format!("invalid job: {e}")))
                .and_then(|args| {
                    let report = |done: f64, _total: Option<f64>, _msg: &str| {
                        let _ = tx.send(Msg::Progress { id, bytes_in: done.max(0.0) as u64 });
                        ctx.request_repaint();
                    };
                    let engine_ctx = Ctx { progress: Some(&report), cancel: Some(&cancel) };
                    call_tool_with("run", &args, &engine_ctx)
                });
            let _ = tx.send(Msg::Done { id, result, ms: t0.elapsed().as_millis() as u64 });
            ctx.request_repaint();
        });
    }

    fn invoke_workbench_tool(&mut self, tool_name: String, args_text: String) {
        if self.agent.tool_running.is_some() {
            return;
        }
        let args: Value = match serde_json::from_str(&args_text) {
            Ok(v) => v,
            Err(e) => {
                self.agent.tool_ok = Some(false);
                self.agent.tool_ms = Some(0);
                let err_json = serde_json::to_string_pretty(&json!({ "error": { "code": "invalid-argument", "message": format!("Invalid JSON arguments: {e}") } })).unwrap_or_default();
                self.agent.tool_raw_output = err_json.clone();
                self.agent.tool_output = err_json;
                return;
            }
        };
        let run_id = self.agent.next_tool_run;
        self.agent.next_tool_run += 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.agent.tool_running = Some((run_id, tool_name.clone(), cancel.clone(), "running…".into()));
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let report = |done: f64, total: Option<f64>, msg: &str| {
                let status = match total {
                    Some(t) if t > 0.0 => format!("{:.0}% · {msg}", (done / t * 100.0).clamp(0.0, 100.0)),
                    _ => msg.to_string(),
                };
                let _ = tx.send(Msg::ToolProgress { run_id, message: status });
                ctx.request_repaint();
            };
            let engine_ctx = Ctx { progress: Some(&report), cancel: Some(&cancel) };
            let result = call_tool_with(&tool_name, &args, &engine_ctx);
            let _ = tx.send(Msg::ToolDone { run_id, tool: tool_name, result, ms: t0.elapsed().as_millis() as u64 });
            ctx.request_repaint();
        });
    }

    fn run_quick_tool(&mut self, tool: &str) {
        let args = seed_tool_args(tool, self.src.as_ref(), self.s.as_ref());
        self.agent.selected_tool = tool.to_string();
        self.agent.tool_args = args.clone();
        self.agent.subtab = AgentSubTab::Tools;
        self.tab = Tab::Agent;
        self.invoke_workbench_tool(tool.to_string(), args);
    }

    fn drain_messages(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Progress { id, bytes_in } => {
                    if let Some(i) = self.queue.iter_mut().find(|i| i.id == id) {
                        i.progress = (bytes_in as f32 / i.size.max(1) as f32).min(0.99);
                    }
                }
                Msg::Done { id, result, ms } => {
                    if let Some(i) = self.queue.iter_mut().find(|i| i.id == id) {
                        match result {
                            Ok(r) => {
                                i.progress = 1.0;
                                let rt = r["realtime_factor"].as_f64().map(|x| format!("{x:.0}× real time · ")).unwrap_or_default();
                                let wall_ms = r["wall_ms"].as_u64().unwrap_or(ms);
                                let mib_s = r["throughput_mib_s"].as_f64().unwrap_or(0.0);
                                let bytes_out = r["bytes_out"].as_u64().unwrap_or(0);
                                let summary = format!(
                                    "{:.2}s · {rt}{:.0} MiB/s · {:.1} KiB written",
                                    wall_ms as f64 / 1000.0,
                                    mib_s,
                                    bytes_out as f64 / 1024.0
                                );
                                i.state = ItemState::Done(summary.clone());
                                self.agent.log("run", true, ms, summary);
                            }
                            Err(e) => {
                                self.agent.log("run", false, ms, e.message.clone());
                                i.state = ItemState::Failed(e);
                            }
                        }
                    }
                }
                Msg::ToolProgress { run_id, message } => {
                    if let Some((cur, _, _, status)) = &mut self.agent.tool_running {
                        if *cur == run_id {
                            *status = message;
                        }
                    }
                }
                Msg::ToolDone { run_id, tool, result, ms } => {
                    if self.agent.tool_running.as_ref().is_some_and(|(cur, ..)| *cur == run_id) {
                        self.agent.tool_running = None;
                    }
                    self.agent.tool_ms = Some(ms);
                    match result {
                        Ok(v) => {
                            self.agent.tool_ok = Some(true);
                            self.agent.tool_raw_output = serde_json::to_string_pretty(&v).unwrap_or_default();
                            self.agent.tool_output = serde_json::to_string_pretty(&ironav_engine::compact_inline_media(&v, "Copy Result copies full JSON")).unwrap_or_default();
                            self.agent.log(tool, true, ms, "ok");
                        }
                        Err(e) => {
                            self.agent.tool_ok = Some(false);
                            let err_json = serde_json::to_string_pretty(&json!({ "ok": false, "error": e })).unwrap_or_default();
                            self.agent.tool_raw_output = err_json.clone();
                            self.agent.tool_output = err_json;
                            self.agent.log(tool, false, ms, e.message);
                        }
                    }
                }
            }
        }
        if self.queue_active {
            self.start_next();
        }
    }
}

fn error_box(ui: &mut egui::Ui, e: &Error) {
    egui::Frame::group(ui.style()).stroke(egui::Stroke::new(1.0, BAD)).show(ui, |ui| {
        ui.colored_label(BAD, format!("{}: {}", serde_json::to_value(e.code).ok().and_then(|v| v.as_str().map(str::to_owned)).unwrap_or_default(), e.message));
        if let Some(h) = &e.hint {
            ui.label(format!("Hint: {h}"));
        }
        if !e.alternatives.is_empty() {
            ui.label(format!("Try: {}", e.alternatives.join(", ")));
        }
    });
}

fn fmt_time(s: Option<f64>) -> String {
    match s {
        None => "unknown".into(),
        Some(s) if s >= 60.0 => format!("{}m {:.1}s", (s / 60.0) as u32, s % 60.0),
        Some(s) => format!("{s:.2}s"),
    }
}

impl eframe::App for App {
    fn logic(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_messages();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if let Some(path) = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf())) {
            let p = path.display().to_string();
            if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
                self.load_job_file(&p);
            } else {
                self.open(&p, true);
            }
        }

        let mut action: Option<ToolbarAction> = None;
        if !ctx.egui_wants_keyboard_input()
            && ctx.input_mut(|i| i.consume_shortcut(&egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::O)))
        {
            action = Some(ToolbarAction::Open);
        }
        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading(RichText::new("IronAV").color(ACCENT));
                ui.separator();
                if ui.button("Open Source…").clicked() {
                    action = Some(ToolbarAction::Open);
                }
                if ui.add_enabled(self.src.is_some(), egui::Button::new("Play (MCP)")).on_hover_text("Open the current source in IronAV Player with live MCP attach & Agent view").clicked() {
                    action = Some(ToolbarAction::Play);
                }
                let ready = self.src.is_some() && self.s.as_ref().is_some_and(|s| !s.output.is_empty());
                if ui.add_enabled(ready, egui::Button::new("Preview Plan")).clicked() {
                    action = Some(ToolbarAction::Plan);
                }
                if ui.add_enabled(ready, egui::Button::new("Add to Queue")).clicked() {
                    action = Some(ToolbarAction::Enqueue);
                }
                let any_queued = self.queue.iter().any(|i| matches!(i.state, ItemState::Queued));
                if ui.add_enabled(any_queued && !self.queue_active, egui::Button::new(RichText::new("Start Queue").strong())).clicked() {
                    action = Some(ToolbarAction::Start);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(format!("v{} · {}", env!("CARGO_PKG_VERSION"), Platform::current().name()));
                    if ui.selectable_label(self.tab == Tab::Agent, RichText::new(format!("Agent ({} tools)", tools().len())).color(ACCENT)).clicked() {
                        self.tab = Tab::Agent;
                    }
                });
            });
        });

        egui::Panel::bottom("queue").resizable(true).default_size(160.0).show(ui, |ui| {
            ui.strong("Queue");
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                if self.queue.is_empty() {
                    ui.weak("Empty. Configure a conversion or submit a Job JSON in the Agent tab.");
                }
                let mut remove = None;
                for (n, item) in self.queue.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(&item.label);
                        let (txt, col) = match &item.state {
                            ItemState::Queued => ("queued", Color32::GRAY),
                            ItemState::Running => ("running", WARN),
                            ItemState::Done(_) => ("done", OK),
                            ItemState::Failed(_) => ("failed", BAD),
                        };
                        ui.colored_label(col, txt);
                        if matches!(item.state, ItemState::Running) {
                            if ui.small_button("Cancel").clicked() {
                                item.cancel.store(true, Ordering::Relaxed);
                            }
                        } else if ui.small_button("✕").on_hover_text("Remove").clicked() {
                            remove = Some(n);
                        }
                    });
                    ui.add(egui::ProgressBar::new(item.progress).desired_height(6.0));
                    match &item.state {
                        ItemState::Done(s) => {
                            ui.weak(s);
                        }
                        ItemState::Failed(e) => error_box(ui, e),
                        _ => {}
                    }
                    ui.add_space(4.0);
                }
                if let Some(n) = remove {
                    self.queue.remove(n);
                }
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            self.source_ui(ui);
            ui.separator();
            ui.horizontal(|ui| {
                for (t, name) in TABS {
                    if ui.selectable_label(self.tab == t, name).clicked() {
                        self.tab = t;
                    }
                }
            });
            ui.separator();
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| match self.tab {
                Tab::Hardware => self.hardware_ui(ui),
                Tab::Agent => self.agent_ui(ui),
                Tab::Ontology => self.ontology_ui(ui),
                _ if self.src.is_none() => {
                    ui.weak("Open a source (or drop a file here) to configure a conversion. Hardware, Agent, and Ontology are available any time.");
                }
                Tab::Summary => self.summary_ui(ui),
                Tab::Video => self.codec_ui(ui, MediaType::Video),
                Tab::Audio => self.codec_ui(ui, MediaType::Audio),
                Tab::Filters => self.filters_ui(ui),
            });
        });

        match action {
            Some(ToolbarAction::Open) => self.pick_source(),
            Some(ToolbarAction::Play) => self.launch_player(),
            Some(ToolbarAction::Plan) => {
                if let (Some(src), Some(s)) = (&self.src, &self.s) {
                    let job = s.job(src);
                    self.plan = Some(self.run_plan_via_tool(&job));
                    self.tab = Tab::Summary;
                }
            }
            Some(ToolbarAction::Enqueue) => self.enqueue(),
            Some(ToolbarAction::Start) => {
                self.queue_active = true;
                self.start_next();
            }
            None => {}
        }
    }
}

impl App {
    fn source_ui(&self, ui: &mut egui::Ui) {
        ui.strong("Source");
        if let Some(e) = &self.open_error {
            error_box(ui, e);
        }
        let Some(src) = &self.src else {
            ui.weak("No source selected. Use “Open Source…” or drop a file onto this window.");
            return;
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(&src.path).strong());
            ui.weak(format!("{} · {:.1} KiB · {}", src.format, src.size as f64 / 1024.0, fmt_time(src.duration)));
        });
        egui::Grid::new("streams").striped(true).num_columns(4).show(ui, |ui| {
            for h in ["#", "Type", "Codec", "Details"] {
                ui.weak(h);
            }
            ui.end_row();
            for st in &src.streams {
                ui.label(st.index.to_string());
                ui.label(format!("{:?}", st.params.media_type()).to_lowercase());
                ui.label(st.codec.name());
                ui.label(match &st.params {
                    ironav_core::StreamParams::Audio { sample_rate, channels } => format!("{sample_rate} Hz · {channels} ch"),
                    ironav_core::StreamParams::Video { width, height, pix_fmt, frame_rate } => {
                        format!("{width}×{height} · {} · {:.3} fps", pix_fmt.name(), frame_rate.as_f64())
                    }
                    ironav_core::StreamParams::Subtitle => "text cues".to_string(),
                });
                ui.end_row();
            }
        });
    }

    fn summary_ui(&mut self, ui: &mut egui::Ui) {
        let (Some(src), Some(s)) = (self.src.as_ref(), self.s.as_mut()) else { return };
        let mut applied_preset = false;
        ui.horizontal_wrapped(|ui| {
            ui.weak("Presets:");
            for p in PRESETS.iter().filter(|p| p.fits(src)) {
                if ui.small_button(p.name).clicked() {
                    s.apply_preset(src, p);
                    applied_preset = true;
                }
            }
        });
        if applied_preset {
            self.plan = None;
            self.agent.job_dirty = false;
        }
        ui.add_space(4.0);
        let spec = s.spec();
        egui::Grid::new("summary").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Container");
            let mut chosen = None;
            egui::ComboBox::from_id_salt("fmt").selected_text(s.format).show_ui(ui, |ui| {
                for f in writable_formats(Some(src)) {
                    if ui.selectable_label(s.format == f.name, f.name).clicked() {
                        chosen = Some(f.name);
                    }
                }
            });
            if let Some(n) = chosen {
                s.set_format(Some(src), n);
            }
            ui.end_row();
            ui.label("");
            let holds = match (format_supports_media(spec, MediaType::Video), format_supports_media(spec, MediaType::Audio)) {
                (true, true) => "video & audio",
                (true, false) => "video",
                (false, true) => "audio",
                (false, false) => "subtitles",
            };
            ui.weak(format!("{} · holds {holds}", spec.description));
            ui.end_row();

            ui.label("Save as");
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut s.output).desired_width(ui.available_width() - 90.0));
                if ui.button("Browse…").clicked() {
                    let p = std::path::Path::new(&s.output);
                    let mut d = rfd::FileDialog::new().set_title("Save as").add_filter(spec.name, spec.extensions);
                    if let Some(dir) = p.parent().filter(|d| d.is_dir()) {
                        d = d.set_directory(dir);
                    }
                    if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                        d = d.set_file_name(name);
                    }
                    if let Some(out) = d.save_file() {
                        s.output = out.display().to_string();
                        s.overwrite = out.exists();
                    }
                }
            });
            ui.end_row();
            ui.label("Overwrite existing");
            ui.checkbox(&mut s.overwrite, "replace the output file if it exists");
            ui.end_row();
            if matches!(spec.name, "mp4" | "mov") {
                ui.label("Fragmented");
                ui.horizontal(|ui| {
                    let mut frag_on = s.fragment_seconds.is_some();
                    if ui.checkbox(&mut frag_on, "write fragmented moof/mdat").changed() {
                        s.fragment_seconds = frag_on.then_some(2.0);
                    }
                    if let Some(secs) = &mut s.fragment_seconds {
                        ui.add(egui::DragValue::new(secs).speed(0.5).range(0.5..=60.0).suffix(" s"));
                    }
                });
                ui.end_row();
            }
        });
        ui.add_space(8.0);
        match &self.plan {
            None => {}
            Some(Err(e)) => error_box(ui, e),
            Some(Ok(p)) => {
                ui.strong("Plan (nothing written yet)");
                for st in p["steps"].as_array().into_iter().flatten() {
                    ui.horizontal_wrapped(|ui| {
                        let action = st["action"].as_str().unwrap_or("transcode");
                        match action {
                            "copy" => ui.colored_label(OK, "copy"),
                            _ => ui.colored_label(WARN, action),
                        };
                        let from = st["from_codec"].as_str().unwrap_or("?");
                        let to = st["to_codec"].as_str().unwrap_or("?");
                        let mut line = format!("{from} → {to}");
                        let filters: Vec<&str> = st["filters"].as_array().into_iter().flatten().filter_map(|f| f["name"].as_str()).collect();
                        if !filters.is_empty() {
                            line += &format!(" · filters: {}", filters.join(", "));
                        }
                        let hw: Vec<&str> = st["hardware"].as_array().into_iter().flatten().filter_map(|h| h["summary"].as_str()).collect();
                        if !hw.is_empty() {
                            line += &format!(" · hw: {}", hw.join("; "));
                        }
                        ui.label(line);
                    });
                }
                for w in p["warnings"].as_array().into_iter().flatten().filter_map(Value::as_str) {
                    ui.weak(format!("⚠ {w}"));
                }
            }
        }
    }

    fn codec_ui(&mut self, ui: &mut egui::Ui, media: MediaType) {
        let Some(s) = self.s.as_mut() else { return };
        let spec = s.spec();
        if !format_supports_media(spec, media) {
            ui.weak(format!("The {} container does not hold {:?} streams; choose another container on the Summary tab to configure this.", spec.name, media).to_lowercase());
            return;
        }
        let (label, slot) = if media == MediaType::Video { ("Video codec", &mut s.vcodec) } else { ("Audio codec", &mut s.acodec) };
        ui.horizontal(|ui| {
            ui.label(label);
            egui::ComboBox::from_id_salt(label).selected_text(slot.as_str()).show_ui(ui, |ui| {
                for c in ["copy", "none"].into_iter().chain(encodable_codecs_for(spec, media)) {
                    ui.selectable_value(slot, c.to_string(), c);
                }
            });
        });
        let note = match slot.as_str() {
            "copy" => "Packets pass through untouched: fastest, no quality loss.",
            "none" => "Drop streams of this media type from the output.",
            _ => "Re-encoded using the selected hardware policy (auto uses hardware when usable, else software).",
        };
        ui.weak(note);

        if media == MediaType::Video && !matches!(s.vcodec.as_str(), "copy" | "none") {
            ui.add_space(6.0);
            egui::Grid::new("video-opts").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Rate control");
                ui.horizontal(|ui| {
                    let mut mode = if s.vbitrate_kbps.is_some() { 2 } else if s.qp.is_some() { 1 } else { 0 };
                    if ui.selectable_value(&mut mode, 0, "Default").clicked() {
                        s.qp = None;
                        s.vbitrate_kbps = None;
                    }
                    if ui.selectable_value(&mut mode, 1, "Constant QP").clicked() {
                        s.vbitrate_kbps = None;
                        s.qp.get_or_insert(23);
                    }
                    if ui.selectable_value(&mut mode, 2, "Target bitrate").clicked() {
                        s.qp = None;
                        s.vbitrate_kbps.get_or_insert(2500);
                    }
                    if let Some(qp) = &mut s.qp {
                        ui.add(egui::DragValue::new(qp).range(0..=51).prefix("QP "));
                    }
                    if let Some(kbps) = &mut s.vbitrate_kbps {
                        ui.add(egui::DragValue::new(kbps).speed(50.0).range(100..=100_000).suffix(" kbps"));
                    }
                });
                ui.end_row();

                ui.label("Latency");
                ui.horizontal(|ui| {
                    let cur = s.latency.unwrap_or(Latency::Normal);
                    if ui.selectable_label(cur == Latency::Normal, "Normal").clicked() {
                        s.latency = None;
                    }
                    if ui.selectable_label(cur == Latency::Low, "Low (live)").clicked() {
                        s.latency = Some(Latency::Low);
                    }
                });
                ui.end_row();

                ui.label("Keyframe interval");
                ui.horizontal(|ui| {
                    let mut custom = s.keyint.is_some();
                    if ui.checkbox(&mut custom, "custom").changed() {
                        s.keyint = custom.then_some(60);
                    }
                    if let Some(k) = &mut s.keyint {
                        ui.add(egui::DragValue::new(k).range(1..=1000).suffix(" frames"));
                    }
                });
                ui.end_row();

                if s.vcodec == "prores" {
                    ui.label("ProRes profile");
                    let cur_label = match s.prores_profile {
                        None => "default (hq)",
                        Some(ProResProfile::Proxy) => "proxy",
                        Some(ProResProfile::Lt) => "lt",
                        Some(ProResProfile::Standard) => "standard",
                        Some(ProResProfile::Hq) => "hq",
                        Some(ProResProfile::Fourfour) => "4444",
                        Some(ProResProfile::FourfourXq) => "4444xq",
                    };
                    egui::ComboBox::from_id_salt("prores-profile").selected_text(cur_label).show_ui(ui, |ui| {
                        ui.selectable_value(&mut s.prores_profile, None, "default (hq)");
                        for (val, name) in [
                            (ProResProfile::Proxy, "proxy"),
                            (ProResProfile::Lt, "lt"),
                            (ProResProfile::Standard, "standard"),
                            (ProResProfile::Hq, "hq"),
                            (ProResProfile::Fourfour, "4444"),
                            (ProResProfile::FourfourXq, "4444xq"),
                        ] {
                            ui.selectable_value(&mut s.prores_profile, Some(val), name);
                        }
                    });
                    ui.end_row();
                }
            });
        } else if media == MediaType::Audio && s.acodec == "opus" {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Opus bitrate");
                let mut custom = s.abitrate_kbps.is_some();
                if ui.checkbox(&mut custom, "custom").changed() {
                    s.abitrate_kbps = custom.then_some(128);
                }
                if let Some(kbps) = &mut s.abitrate_kbps {
                    ui.add(egui::DragValue::new(kbps).range(6..=510).suffix(" kbps"));
                }
            });
        }
    }

    fn filters_ui(&mut self, ui: &mut egui::Ui) {
        let (Some(src), Some(s)) = (self.src.as_ref(), self.s.as_mut()) else { return };
        let spec = s.spec();
        let has_v = src.has_media(MediaType::Video) && format_supports_media(spec, MediaType::Video);
        let has_a = src.has_media(MediaType::Audio) && format_supports_media(spec, MediaType::Audio);
        for f in FILTERS.iter().filter(|f| {
            let active = (f.media == MediaType::Video && has_v) || (f.media == MediaType::Audio && has_a);
            active && f.params.iter().all(|p| p.ty != "string")
        }) {
            let st = s.filters.entry(f.name.to_string()).or_insert_with(FilterState::default);
            ui.checkbox(&mut st.enabled, RichText::new(format!("{} ({:?})", f.name, f.media).to_lowercase()).strong());
            ui.weak(f.description);
            for p in f.params {
                ui.horizontal(|ui| {
                    ui.label(p.name);
                    let v = st.params.entry(p.name.to_string()).or_insert(p.default.unwrap_or(0.0));
                    if p.ty == "integer" {
                        ui.add(egui::DragValue::new(v).speed(1.0).range(0.0..=16384.0));
                    } else {
                        ui.add(egui::DragValue::new(v).speed(0.01).range(0.0..=100.0));
                    }
                    ui.weak(p.description);
                });
            }
            ui.add_space(8.0);
        }
    }

    fn hardware_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(s) = self.s.as_mut() {
            ui.horizontal(|ui| {
                ui.label("Policy");
                let names: Vec<String> = ["auto", "off", "require"]
                    .into_iter()
                    .map(String::from)
                    .chain(self.probes.iter().filter(|p| p.state != ProbeState::NotApplicable).map(|p| p.backend.name().to_string()))
                    .collect();
                egui::ComboBox::from_id_salt("hw").selected_text(s.hwaccel.as_str()).show_ui(ui, |ui| {
                    for n in names {
                        ui.selectable_value(&mut s.hwaccel, n.clone(), n);
                    }
                });
            });
            ui.weak("auto = use hardware when usable, else software · require = fail if no hardware is usable");
        }
        if linked_backends().is_empty() {
            ui.add_space(4.0);
            ui.colored_label(WARN, "This build links no native hardware providers, so every job runs in software even where drivers are detected.");
        } else {
            ui.add_space(4.0);
            let providers: Vec<String> = PROVIDERS
                .iter()
                .map(|p| {
                    let codecs: Vec<&str> = p.codecs.iter().map(|c| c.name()).collect();
                    format!("{} {:?} ({})", p.backend.name(), p.direction, codecs.join(", "))
                })
                .collect();
            ui.weak(format!("Linked providers: {}", providers.join(" · ")));
        }
        ui.add_space(6.0);
        if ui.button("Re-scan").clicked() {
            self.probes = probe_all();
        }
        egui::Grid::new("hwgrid").striped(true).num_columns(4).spacing([14.0, 4.0]).show(ui, |ui| {
            for h in ["Backend", "Driver", "Provider linked", "Evidence"] {
                ui.weak(h);
            }
            ui.end_row();
            for p in &self.probes {
                ui.label(p.backend.name());
                let (t, c) = match p.state {
                    ProbeState::Detected => ("detected", OK),
                    ProbeState::NotDetected => ("not detected", WARN),
                    ProbeState::NotApplicable => ("n/a on this OS", Color32::GRAY),
                };
                ui.colored_label(c, t);
                ui.label(if p.linked { "yes" } else { "no" });
                ui.weak(&p.evidence);
                ui.end_row();
            }
        });
    }

    fn agent_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.agent.subtab, AgentSubTab::Job, "Job & CLI");
            ui.selectable_value(&mut self.agent.subtab, AgentSubTab::Tools, format!("Tools ({})", tools().len()));
            ui.selectable_value(&mut self.agent.subtab, AgentSubTab::Mcp, format!("MCP & Log ({})", self.agent.activity.len()));
        });
        ui.separator();
        match self.agent.subtab {
            AgentSubTab::Job => self.agent_job_ui(ui),
            AgentSubTab::Tools => self.agent_tools_ui(ui),
            AgentSubTab::Mcp => self.agent_mcp_ui(ui),
        }
    }

    fn agent_job_ui(&mut self, ui: &mut egui::Ui) {
        if !self.agent.job_dirty {
            if let (Some(src), Some(s)) = (&self.src, &self.s) {
                let fresh = serde_json::to_string_pretty(&s.job(src)).unwrap_or_default();
                if self.agent.job_text != fresh {
                    self.agent.job_text = fresh;
                }
            }
        }
        if self.src.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.weak("Quick agent inspect:");
                if ui.small_button("Probe").clicked() {
                    self.run_quick_tool("probe");
                    return;
                }
                if ui.small_button("Analyze (digest)").clicked() {
                    self.run_quick_tool("analyze");
                    return;
                }
                if ui.small_button("Chunk (scenes)").clicked() {
                    self.run_quick_tool("chunk");
                    return;
                }
                if ui.small_button("Frames (chunk_media)").clicked() {
                    self.run_quick_tool("chunk_media");
                }
            });
            ui.add_space(4.0);
        }

        let parsed_job = serde_json::from_str::<Job>(&self.agent.job_text).ok();
        let display_job = parsed_job.clone().or_else(|| self.src.as_ref().zip(self.s.as_ref()).map(|(src, s)| s.job(src)));
        let cli = display_job.as_ref().map(cli_line).unwrap_or_else(|| "ironav convert -i <input> -o <output>".into());

        ui.horizontal(|ui| {
            ui.strong("Equivalent CLI");
            if ui.small_button("Copy").clicked() {
                ui.ctx().copy_text(cli.clone());
            }
        });
        ui.add(egui::TextEdit::multiline(&mut cli.as_str()).code_editor().desired_width(f32::INFINITY).desired_rows(2));
        ui.add_space(6.0);

        ui.horizontal_wrapped(|ui| {
            ui.strong("Declarative Job (JSON)");
            if self.agent.job_dirty {
                ui.colored_label(WARN, "(edited)");
            } else if self.src.is_some() {
                ui.weak("(synced with form)");
            }
            if ui.add_enabled(self.src.is_some(), egui::Button::new("Sync from Form").small()).clicked() {
                self.sync_job_from_form();
            }
            if ui.small_button("Apply to Form").clicked() {
                match serde_json::from_str::<Job>(&self.agent.job_text) {
                    Ok(job) => self.apply_job_to_form(&job),
                    Err(e) => self.agent.job_status = Some((false, format!("Invalid Job JSON: {e}"))),
                }
            }
            if ui.small_button("Validate (plan)").clicked() {
                match serde_json::from_str::<Job>(&self.agent.job_text) {
                    Ok(job) => {
                        let res = self.run_plan_via_tool(&job);
                        match &res {
                            Ok(p) => {
                                let steps = p["steps"].as_array().map_or(0, Vec::len);
                                let warnings = p["warnings"].as_array().map_or(0, Vec::len);
                                self.agent.job_status = Some((true, format!("Plan valid: {steps} step(s), {warnings} warning(s).")));
                            }
                            Err(e) => self.agent.job_status = Some((false, format!("Plan failed: {}", e.message))),
                        }
                        self.plan = Some(res);
                    }
                    Err(e) => self.agent.job_status = Some((false, format!("Invalid Job JSON: {e}"))),
                }
            }
            if ui.small_button("Enqueue JSON").clicked() {
                match serde_json::from_str::<Job>(&self.agent.job_text) {
                    Ok(job) => {
                        self.enqueue_job(job, 0);
                        self.agent.job_status = Some((true, "Enqueued declarative Job JSON.".into()));
                    }
                    Err(e) => self.agent.job_status = Some((false, format!("Invalid Job JSON: {e}"))),
                }
            }
            if ui.small_button("Copy JSON").clicked() {
                ui.ctx().copy_text(self.agent.job_text.clone());
            }
            if ui.small_button("Load Job…").clicked() {
                if let Some(p) = rfd::FileDialog::new().set_title("Load Job JSON").add_filter("JSON", &["json"]).pick_file() {
                    self.load_job_file(&p.display().to_string());
                }
            }
            if ui.small_button("Save Job…").clicked() {
                if let Some(p) = rfd::FileDialog::new().set_title("Save Job JSON").set_file_name("job.json").add_filter("JSON", &["json"]).save_file() {
                    let path_str = p.display().to_string();
                    let res = ironav_engine::policy::check_write(&path_str)
                        .and_then(|()| std::fs::write(&p, &self.agent.job_text).map_err(Error::from));
                    match res {
                        Ok(()) => self.agent.job_status = Some((true, format!("Saved Job JSON to {path_str}"))),
                        Err(e) => self.agent.job_status = Some((false, format!("Save failed: {}", e.message))),
                    }
                }
            }
        });
        if let Some((ok, msg)) = &self.agent.job_status {
            ui.colored_label(if *ok { OK } else { BAD }, msg);
        }
        if ui.add(egui::TextEdit::multiline(&mut self.agent.job_text).code_editor().desired_width(f32::INFINITY).desired_rows(12)).changed() {
            self.agent.job_dirty = true;
        }
    }

    fn agent_tools_ui(&mut self, ui: &mut egui::Ui) {
        let mut invoke: Option<(String, String)> = None;
        let mut cancel_running = false;
        let all_tools = tools();

        ui.columns(2, |cols| {
            cols[0].horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.agent.tool_filter).hint_text("filter tools…").desired_width((ui.available_width() - 92.0).max(80.0)));
                ui.checkbox(&mut self.agent.tool_read_only, "Read-only");
            });
            cols[0].add_space(4.0);
            let needle = self.agent.tool_filter.to_ascii_lowercase();
            egui::ScrollArea::vertical().id_salt("agent-tool-list").max_height(340.0).show(&mut cols[0], |ui| {
                for t in all_tools {
                    if self.agent.tool_read_only && !t.read_only {
                        continue;
                    }
                    if !needle.is_empty() && !t.name.to_ascii_lowercase().contains(&needle) && !t.description.to_ascii_lowercase().contains(&needle) {
                        continue;
                    }
                    let selected = self.agent.selected_tool == t.name;
                    ui.horizontal(|ui| {
                        if ui.selectable_label(selected, t.name).clicked() {
                            self.agent.selected_tool = t.name.to_string();
                            self.agent.tool_args = seed_tool_args(t.name, self.src.as_ref(), self.s.as_ref());
                        }
                        if t.read_only {
                            ui.colored_label(OK, "R");
                        } else if t.destructive() {
                            ui.colored_label(BAD, "W");
                        } else {
                            ui.colored_label(WARN, "E");
                        }
                        if t.open_world() {
                            ui.colored_label(ACCENT, "NET");
                        }
                    });
                }
            });

            let ui = &mut cols[1];
            if let Some(t) = all_tools.iter().find(|t| t.name == self.agent.selected_tool) {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(t.name);
                    ui.colored_label(if t.read_only { OK } else if t.destructive() { BAD } else { WARN }, if t.read_only { "read-only" } else if t.destructive() { "writes/destructive" } else { "stateful" });
                    if t.open_world() {
                        ui.colored_label(ACCENT, "open-world");
                    }
                });
                ui.weak(t.description);
                if !t.cli.is_empty() {
                    ui.label(RichText::new(format!("CLI: {}", t.cli)).monospace().small());
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.agent.show_schema, "Show JSON Schema");
                    if ui.small_button("Reset Args").clicked() {
                        self.agent.tool_args = seed_tool_args(t.name, self.src.as_ref(), self.s.as_ref());
                    }
                });
                if self.agent.show_schema {
                    let schema = serde_json::to_string_pretty(&t.input_schema).unwrap_or_default();
                    egui::ScrollArea::vertical().id_salt("tool-schema").max_height(120.0).show(ui, |ui| {
                        ui.add(egui::TextEdit::multiline(&mut schema.as_str()).code_editor().desired_width(f32::INFINITY));
                    });
                }
                ui.label(RichText::new("Arguments (JSON)").strong());
                ui.add(egui::TextEdit::multiline(&mut self.agent.tool_args).code_editor().desired_width(f32::INFINITY).desired_rows(5));
                ui.horizontal(|ui| {
                    let running = self.agent.tool_running.is_some();
                    if ui.add_enabled(!running, egui::Button::new(RichText::new("Run Tool").strong())).clicked() {
                        invoke = Some((t.name.to_string(), self.agent.tool_args.clone()));
                    }
                    if ui.small_button("Copy CLI").clicked() {
                        let compact = serde_json::from_str::<Value>(&self.agent.tool_args)
                            .ok()
                            .and_then(|v| serde_json::to_string(&v).ok())
                            .unwrap_or_else(|| self.agent.tool_args.trim().to_string());
                        let cli = if compact.is_empty() || compact == "{}" {
                            format!("ironav call {}", t.name)
                        } else {
                            format!("ironav call {} '{}'", t.name, compact.replace('\'', "'\\''"))
                        };
                        ui.ctx().copy_text(cli);
                    }
                    if let Some((_, ref name, _, ref status)) = self.agent.tool_running {
                        if ui.button("Cancel").clicked() {
                            cancel_running = true;
                        }
                        ui.colored_label(WARN, format!("{name}: {status}"));
                    } else if let (Some(ok), Some(ms)) = (self.agent.tool_ok, self.agent.tool_ms) {
                        ui.colored_label(if ok { OK } else { BAD }, format!("{} · {ms} ms", if ok { "ok" } else { "error" }));
                    }
                    if !self.agent.tool_output.is_empty() && ui.small_button("Copy Result").clicked() {
                        let full = if self.agent.tool_raw_output.is_empty() {
                            self.agent.tool_output.clone()
                        } else {
                            self.agent.tool_raw_output.clone()
                        };
                        ui.ctx().copy_text(full);
                    }
                });
                if !self.agent.tool_output.is_empty() {
                    egui::ScrollArea::vertical().id_salt("tool-out").max_height(180.0).show(ui, |ui| {
                        ui.add(egui::TextEdit::multiline(&mut self.agent.tool_output.as_str()).code_editor().desired_width(f32::INFINITY));
                    });
                }
            }
        });

        if cancel_running {
            if let Some((_, _, cancel, _)) = &self.agent.tool_running {
                cancel.store(true, Ordering::Relaxed);
            }
        }
        if let Some((name, args)) = invoke {
            self.invoke_workbench_tool(name, args);
        }
    }

    fn agent_mcp_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("MCP Server Configuration (Claude Desktop, Cursor, Codex, etc.)");
            if ui.small_button("Copy MCP Config").clicked() {
                ui.ctx().copy_text(self.agent.mcp_config_text.clone());
            }
        });
        ui.weak("For live playback attach, launch `ironav gui --play --mcp` or `ironav tui --mcp` and copy its attached MCP config.");
        ui.add(egui::TextEdit::multiline(&mut self.agent.mcp_config_text.as_str()).code_editor().desired_width(f32::INFINITY).desired_rows(7));

        ui.add_space(6.0);
        let pol = ironav_engine::policy::current();
        let audit_path = std::env::var(ironav_engine::audit::AUDIT_VAR).unwrap_or_else(|_| "off".into());
        ui.weak(format!(
            "Policy: caller={} · read_only={} · devices={} · roots={} · audit_log={}",
            ironav_engine::audit::caller(),
            pol.read_only,
            pol.devices,
            pol.roots().map_or_else(|| "unrestricted".into(), |r| format!("{} dir(s)", r.len())),
            audit_path
        ));

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.strong("Session Activity Log");
            if !self.agent.activity.is_empty() {
                if ui.small_button("Copy JSON").clicked() {
                    let entries: Vec<Value> = self
                        .agent
                        .activity
                        .iter()
                        .map(|e| json!({ "ts": e.ts, "tool": e.tool, "ok": e.ok, "ms": e.ms, "detail": e.detail }))
                        .collect();
                    ui.ctx().copy_text(serde_json::to_string_pretty(&entries).unwrap_or_default());
                }
                if ui.small_button("Clear").clicked() {
                    self.agent.activity.clear();
                }
            }
        });
        if self.agent.activity.is_empty() {
            ui.weak("No engine tool calls yet in this session.");
        } else {
            egui::Grid::new("agent-activity").striped(true).num_columns(5).spacing([10.0, 4.0]).show(ui, |ui| {
                for h in ["Time", "Tool", "Status", "Duration", "Detail"] {
                    ui.weak(h);
                }
                ui.end_row();
                for e in &self.agent.activity {
                    ui.monospace(&e.ts);
                    ui.strong(&e.tool);
                    ui.colored_label(if e.ok { OK } else { BAD }, if e.ok { "ok" } else { "err" });
                    ui.monospace(format!("{} ms", e.ms));
                    ui.label(&e.detail);
                    ui.end_row();
                }
            });
        }
    }

    fn ontology_ui(&mut self, ui: &mut egui::Ui) {
        let o = &mut self.onto;
        ui.horizontal(|ui| {
            let r = ui.add(egui::TextEdit::singleline(&mut o.query).hint_text("search codecs, containers, filters, hardware…").desired_width(320.0));
            if r.changed() {
                o.dirty = true;
            }
            let label = o.kind.map(|k| k.prefix()).unwrap_or("(all kinds)");
            egui::ComboBox::from_id_salt("kind").selected_text(label).show_ui(ui, |ui| {
                if ui.selectable_label(o.kind.is_none(), "(all kinds)").clicked() {
                    o.kind = None;
                    o.dirty = true;
                }
                for k in Kind::ALL {
                    if ui.selectable_label(o.kind == Some(k), k.prefix()).clicked() {
                        o.kind = Some(k);
                        o.dirty = true;
                    }
                }
            });
        });
        if o.dirty {
            o.dirty = false;
            o.results = ontology()
                .search(&o.query, o.kind, 60)
                .into_iter()
                .map(|e| (e.id.clone(), e.label.clone(), e.status == ironav_ontology::Status::Implemented))
                .collect();
        }
        ui.add_space(4.0);
        ui.columns(2, |cols| {
            egui::ScrollArea::vertical().id_salt("onto-list").show(&mut cols[0], |ui| {
                for (id, label, imp) in &o.results {
                    ui.horizontal(|ui| {
                        if ui.selectable_label(false, id).on_hover_text(label).clicked() {
                            o.detail = ontology().describe(id).map(|v| serde_json::to_string_pretty(&v).unwrap_or_default()).unwrap_or_default();
                        }
                        ui.colored_label(if *imp { OK } else { WARN }, if *imp { "implemented" } else { "planned" });
                    });
                }
            });
            egui::ScrollArea::vertical().id_salt("onto-detail").show(&mut cols[1], |ui| {
                if o.detail.is_empty() {
                    ui.weak("Click an entity for its description and relations.");
                } else {
                    if ui.small_button("Copy JSON").clicked() {
                        ui.ctx().copy_text(o.detail.clone());
                    }
                    ui.add(egui::Label::new(RichText::new(&o.detail).monospace().size(12.0)).wrap());
                }
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_whose_input_does_not_open_leaves_the_shown_source_alone() {
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../ironav-engine/tests/data/");
        let (shown, other) = (format!("{data}bframes_aac.mkv"), format!("{data}h264_b_pyr.mp4"));
        let dir = std::env::temp_dir();
        let write_job = |name: &str, text: String| {
            let p = dir.join(format!("ironav-gui-{}-{name}.json", std::process::id()));
            std::fs::write(&p, text).unwrap();
            p.display().to_string()
        };
        let start = |job: &str| App::with_options(egui::Context::default(), GuiOptions { initial_file: Some(shown.clone()), initial_job: Some(job.into()), agent_view: false });

        // The input is missing: the form keeps the source it shows and the status says which input failed.
        let missing = write_job("missing", serde_json::json!({ "input": "no-such-clip.mkv", "output": "out.mp4", "video": { "codec": "h264", "qp": 30 } }).to_string());
        let app = start(&missing);
        assert_eq!(app.src.as_ref().map(|s| s.path.as_str()), Some(shown.as_str()));
        let (ok, msg) = app.agent.job_status.clone().expect("a status for the failed job");
        assert!(!ok && msg.contains("no-such-clip.mkv"), "{msg}");
        assert!(app.agent.job_dirty, "the job text is kept as loaded, not regenerated from the form");
        assert_ne!(app.s.as_ref().unwrap().qp, Some(30), "the job's settings did not land on the shown source");

        // The same job inside the CLI envelope (`ironav convert --emit-job`), with an input that opens, applies.
        let wrapped = write_job("wrapped", serde_json::json!({ "ok": true, "result": { "input": other, "output": "out.mp4", "video": { "codec": "h264", "qp": 30 } } }).to_string());
        let app = start(&wrapped);
        assert_eq!(app.src.as_ref().map(|s| s.path.as_str()), Some(other.as_str()));
        assert_eq!(app.s.as_ref().unwrap().qp, Some(30));
        assert!(app.agent.job_status.as_ref().is_some_and(|(ok, _)| *ok));

        for p in [missing, wrapped] {
            let _ = std::fs::remove_file(p);
        }
    }
}
