//! The engine the host holds, and its thread.

use crate::screen::{Gpu, Screen, Window};
use ironav_core::{Error, ErrorCode, Result};
use ironav_player::{AudioEffects, OpenOptions, Player, State, SubtitleTrack, TimedFrame, EQ_FREQUENCIES};
use serde_json::{json, Value};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

enum Msg {
    Attach { window: Arc<dyn Window>, width: u32, height: u32 },
    Resize { width: u32, height: u32 },
    Detach { _done: Sender<()> },
    Open { path: String, options: OpenOptions, reply: Sender<Result<Arc<Player>>> },
    Close { _done: Sender<()> },
    /// A picture is ready, or a command may have changed what is due.
    Wake,
    Quit,
}

/// What commands and the thread share.
#[derive(Default)]
struct Shared {
    player: Option<Arc<Player>>,
    /// Kept from one file to the next.
    effects: AudioEffects,
    subtitles: Option<Arc<SubtitleTrack>>,
    /// Ends the loading of subtitles that are no longer wanted.
    loading: Option<Arc<AtomicBool>>,
    error: Option<String>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Plays one file at a time. Every method may be called from any thread. [`open`](Self::open), [`close`](Self::close)
/// and [`command`](Self::command) can take a while, so the host calls them off its UI thread. The others return at once,
/// except [`detach`](Self::detach), which waits until the surface is free.
pub struct Engine {
    tx: Mutex<Sender<Msg>>,
    shared: Arc<Mutex<Shared>>,
    thread: Option<JoinHandle<()>>,
}

impl Engine {
    pub fn new() -> std::io::Result<Self> {
        let (tx, rx) = channel();
        let shared = Arc::new(Mutex::new(Shared::default()));
        let mut stage = Stage { tx: tx.clone(), shared: shared.clone(), player: None, window: None, seen_window: false, size: (1, 1), gpu: None, screen: None, drawn: None, rotation: None, options: OpenOptions::default() };
        let thread = std::thread::Builder::new().name("ironav-screen".into()).spawn(move || {
            if catch_unwind(AssertUnwindSafe(|| stage.run(&rx))).is_err() {
                lock(&stage.shared).error = Some("the video output stopped after an internal error".into());
            }
        })?;
        Ok(Self { tx: Mutex::new(tx), shared, thread: Some(thread) })
    }

    fn send(&self, m: Msg) {
        // The thread only ends early after a panic, which `status` reports.
        let _ = lock(&self.tx).send(m);
    }

    pub fn attach(&self, window: Arc<dyn Window>, width: u32, height: u32) {
        self.send(Msg::Attach { window, width, height });
    }

    pub fn resize(&self, width: u32, height: u32) {
        self.send(Msg::Resize { width, height });
    }

    /// The surface goes away. Sound plays on; a file without sound pauses.
    pub fn detach(&self) {
        let (_done, wait) = channel();
        self.send(Msg::Detach { _done });
        let _ = wait.recv();
    }

    /// Opens a file in place of the current one. `options` is a JSON object with the fields of [`OpenOptions`].
    /// Returns `{"ok": status}` or `{"error": {code, message, hint}}`.
    pub fn open(&self, path: &str, options: &str) -> String {
        envelope(|| {
            let options = match options.trim() {
                "" => OpenOptions::default(),
                o => serde_json::from_str(o).map_err(|e| Error::invalid_arg(format!("bad options: {e}")))?,
            };
            let (reply, answer) = channel();
            self.send(Msg::Open { path: path.into(), options, reply });
            answer.recv().map_err(|_| Error::new(ErrorCode::Internal, "the player failed on this file"))??;
            Ok(self.report())
        })
    }

    pub fn close(&self) {
        let (_done, wait) = channel();
        self.send(Msg::Close { _done });
        let _ = wait.recv();
    }

    /// Runs one of [`Player::command`]'s commands, or `effects` (`eq_db`, `compression`, `echo`) or `subtitles`
    /// (`track`: a stream number, or `path`: a file; neither turns them off). Answers as [`open`](Self::open) does.
    pub fn command(&self, request: &str) -> String {
        envelope(|| {
            let req: Value = serde_json::from_str(request).map_err(|e| Error::invalid_arg(format!("not a JSON command: {e}")))?;
            match req["cmd"].as_str() {
                Some("effects") => {
                    let effects = effects(&req)?;
                    let mut s = lock(&self.shared);
                    s.effects = effects;
                    if let Some(p) = &s.player {
                        p.set_audio_effects(effects);
                    }
                }
                Some("subtitles") => self.load_subtitles(&req)?,
                _ => {
                    let player = lock(&self.shared).player.clone().ok_or_else(|| Error::new(ErrorCode::NotFound, "no file is open"))?;
                    let paused = player.state() == State::Paused;
                    let answer = player.command(&req)?;
                    if paused && req["cmd"] == "rate" {
                        // The player starts at the new speed, but here speed is a setting, not a play button.
                        player.pause();
                    }
                    self.send(Msg::Wake);
                    if let Some(shot) = answer.get("snapshot") {
                        return Ok(json!({ "snapshot": shot }));
                    }
                }
            }
            Ok(self.report())
        })
    }

    /// The player's status, with the subtitle on screen and the seconds until it changes. `null` when no file is open.
    pub fn status(&self) -> String {
        self.report().to_string()
    }

    fn report(&self) -> Value {
        let (player, subtitles, error) = {
            let s = lock(&self.shared);
            (s.player.clone(), s.subtitles.clone(), s.error.clone())
        };
        let Some(p) = player else { return Value::Null };
        let mut v = p.status();
        let info = p.info().video.as_ref();
        if let (Some(i), Some(video)) = (info, v.get_mut("video").filter(|v| v.is_object())) {
            video["rotation"] = json!(i.rotation);
            video["on_surface"] = json!(i.on_surface);
        }
        v["subtitle_tracks"] = p.subtitle_tracks().iter().map(|s| json!({ "index": s.index, "codec": s.codec.name() })).collect();
        if let Some(track) = subtitles {
            let at = p.position();
            let (text, next) = track.at(at);
            v["subtitle"] = json!(text);
            v["subtitle_changes_in"] = json!(next.map(|t| t - at));
        }
        if v["error"].is_null() {
            if let Some(e) = error {
                v["error"] = json!({ "code": "internal", "message": e, "hint": null });
            }
        }
        v
    }

    fn load_subtitles(&self, req: &Value) -> Result<()> {
        let (path, track) = match (req["path"].as_str(), req["track"].as_u64()) {
            (Some(p), _) => (p.to_string(), None),
            (None, Some(t)) => {
                let s = lock(&self.shared);
                let p = s.player.as_ref().ok_or_else(|| Error::new(ErrorCode::NotFound, "no file is open"))?;
                (p.info().path.clone(), Some(t as usize))
            }
            (None, None) => {
                lock(&self.shared).drop_subtitles();
                return Ok(());
            }
        };
        let stop = Arc::new(AtomicBool::new(false));
        {
            let mut s = lock(&self.shared);
            s.drop_subtitles();
            s.loading = Some(stop.clone());
        }
        let loaded = SubtitleTrack::load(Path::new(&path), track, &stop)?;
        if loaded.is_bitmap() {
            return Err(Error::new(ErrorCode::UnsupportedCodec, "these subtitles are pictures, which the app cannot show yet"));
        }
        let mut s = lock(&self.shared);
        // Another file or track may have been chosen meanwhile.
        if !stop.load(Ordering::Relaxed) {
            s.subtitles = Some(Arc::new(loaded));
        }
        Ok(())
    }
}

impl Shared {
    fn drop_subtitles(&mut self) {
        if let Some(l) = self.loading.take() {
            l.store(true, Ordering::Relaxed);
        }
        self.subtitles = None;
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        lock(&self.shared).drop_subtitles();
        self.send(Msg::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn effects(req: &Value) -> Result<AudioEffects> {
    let mut e = AudioEffects::default();
    if let Some(bands) = req["eq_db"].as_array() {
        if bands.len() != EQ_FREQUENCIES.len() {
            return Err(Error::invalid_arg(format!("\"eq_db\" needs {} numbers", EQ_FREQUENCIES.len())));
        }
        for (to, from) in e.eq_db.iter_mut().zip(bands) {
            *to = from.as_f64().ok_or_else(|| Error::invalid_arg("\"eq_db\" must hold numbers"))? as f32;
        }
    }
    e.compression = req["compression"].as_f64().unwrap_or(0.0) as f32;
    e.echo = req["echo"].as_f64().unwrap_or(0.0) as f32;
    Ok(e)
}

/// The answer as JSON. A panic in `work` is an error for the caller, not the end of the app.
fn envelope(work: impl FnOnce() -> Result<Value>) -> String {
    match catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(v)) => json!({ "ok": v }),
        Ok(Err(e)) => json!({ "error": { "code": e.code, "message": e.message, "hint": e.hint } }),
        Err(_) => json!({ "error": { "code": "internal", "message": "the player failed on this request", "hint": null } }),
    }
    .to_string()
}

/// The thread's side: the surface, and who draws on it.
struct Stage {
    tx: Sender<Msg>,
    shared: Arc<Mutex<Shared>>,
    player: Option<Arc<Player>>,
    window: Option<Arc<dyn Window>>,
    /// There has been a window.
    seen_window: bool,
    size: (u32, u32),
    gpu: Option<Gpu>,
    /// Only while pictures come from memory: a surface has one user at a time.
    screen: Option<Screen>,
    drawn: Option<Arc<TimedFrame>>,
    /// To be set with the next picture.
    rotation: Option<u16>,
    /// What the file was opened with.
    options: OpenOptions,
}

impl Stage {
    fn run(&mut self, rx: &Receiver<Msg>) {
        loop {
            let first = match self.next_look() {
                Some(t) => match rx.recv_timeout(t) {
                    Ok(m) => Some(m),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                },
                None => match rx.recv() {
                    Ok(m) => Some(m),
                    Err(_) => return,
                },
            };
            for m in first.into_iter().chain(rx.try_iter()) {
                if matches!(m, Msg::Quit) {
                    return self.close();
                }
                self.handle(m, rx);
            }
            self.rescue();
            self.show();
        }
    }

    /// A hardware decoder can fail in the middle of a file, or on a kind it said it could do. IronAV's own go on.
    fn rescue(&mut self) {
        let Some(p) = self.player.clone().filter(|p| p.info().video.as_ref().is_some_and(|v| v.on_surface || v.decoder != "software")) else { return };
        let Some(error) = p.error() else { return };
        log::warn!("the video hardware failed, so decoding without it: {}", error.message);
        let status = p.status();
        let options = OpenOptions { hwaccel: "off".into(), start: p.position(), looping: p.looping(), volume: p.volume(), ..self.options.clone() };
        let subtitles = lock(&self.shared).subtitles.clone();
        let path = p.info().path.clone();
        drop(p);
        self.close();
        match self.open(&path, &options) {
            Ok(p) => {
                let _ = p.command(&json!({ "cmd": "rate", "value": status["rate"] }));
                lock(&self.shared).subtitles = subtitles;
            }
            Err(e) => self.fail(e.message),
        }
    }

    /// When to look again without being told to.
    fn next_look(&self) -> Option<Duration> {
        let p = self.player.as_ref()?;
        let playing = p.state() == State::Playing;
        if self.screen.is_some() && playing {
            if let Some(due) = p.next_frame_due() {
                return Some(Duration::from_secs_f64(due.clamp(0.001, 0.25)));
            }
        }
        // `Player::frame` is what starts a repeating file over.
        (playing && p.looping()).then_some(Duration::from_millis(50))
    }

    fn handle(&mut self, m: Msg, rx: &Receiver<Msg>) {
        match m {
            Msg::Attach { window, width, height } => {
                self.leave();
                self.window = Some(window);
                self.seen_window = true;
                self.size = (width, height);
                self.enter();
                self.prepare();
            }
            Msg::Resize { width, height } => {
                self.size = (width, height);
                if let (Some(s), Some(g)) = (&mut self.screen, &self.gpu) {
                    s.resize(g, width, height);
                    self.drawn = None;
                }
            }
            Msg::Detach { _done } => {
                self.leave();
                self.window = None;
            }
            Msg::Open { path, options, reply } => {
                self.close();
                // An app started to play a file asks before its window is there, and the window decides who decodes.
                let patience = Instant::now() + Duration::from_secs(2);
                while !self.seen_window && cfg!(target_os = "android") {
                    match rx.recv_timeout(patience.saturating_duration_since(Instant::now())) {
                        Ok(m @ (Msg::Open { .. } | Msg::Quit)) => {
                            // the newer file is the one wanted
                            let _ = self.tx.send(m);
                            break;
                        }
                        Ok(m) => self.handle(m, rx),
                        Err(_) => break,
                    }
                }
                let opened = catch_unwind(AssertUnwindSafe(|| self.open(&path, &options)));
                let _ = reply.send(opened.unwrap_or_else(|_| Err(Error::new(ErrorCode::Internal, "the player failed on this file"))));
            }
            Msg::Close { _done } => self.close(),
            Msg::Wake | Msg::Quit => {}
        }
    }

    fn open(&mut self, path: &str, options: &OpenOptions) -> Result<Arc<Player>> {
        self.options = options.clone();
        let p = Arc::new(match self.window.as_ref().and_then(|w| w.decoder()) {
            Some(factory) => Player::open_on_surface(path, options, factory)?,
            None => Player::open(path, options)?,
        });
        {
            let mut s = lock(&self.shared);
            p.set_audio_effects(s.effects);
            s.player = Some(p.clone());
            s.error = None;
        }
        let tx = self.tx.clone();
        p.set_waker(Arc::new(move || {
            let _ = tx.send(Msg::Wake);
        }));
        let info = p.info();
        let on_surface = info.video.as_ref().is_some_and(|v| v.on_surface);
        // No name or path: logs are not private.
        log::info!("opened {}: {:?}, {:?}, {:?}", info.format, info.video, info.audio, info.warnings);
        self.player = Some(p.clone());
        if !on_surface {
            self.enter();
        }
        Ok(p)
    }

    fn close(&mut self) {
        {
            let mut s = lock(&self.shared);
            s.player = None;
            s.drop_subtitles();
        }
        self.drawn = None;
        self.screen = None;
        if let Some(p) = self.player.take() {
            // A command may still hold the player; the surface must be free all the same.
            p.pause();
            p.set_surface(None);
        }
    }

    /// Has the player use the window, if there is one, or do without pictures.
    fn enter(&mut self) {
        let Some(p) = self.player.clone().filter(|p| p.has_video()) else { return };
        let Some(window) = self.window.clone() else { return p.set_video_on(false) };
        let (on_surface, rotation) = p.info().video.as_ref().map_or((false, 0), |v| (v.on_surface, v.rotation));
        if on_surface {
            return p.set_surface(window.decoder());
        }
        p.set_video_on(true);
        self.rotation = Some(rotation);
        match Screen::open(&mut self.gpu, window, self.size.0, self.size.1) {
            Ok(s) => self.screen = Some(s),
            Err(e) => self.fail(e),
        }
    }

    /// Compiling the shaders can take long the first time, and a file's sound would not wait for it. So it is done before
    /// there is a file, unless the system's decoders draw on the window themselves.
    fn prepare(&mut self) {
        let Some(window) = self.window.clone().filter(|w| self.gpu.is_none() && w.decoder().is_none()) else { return };
        if let Err(e) = Screen::open(&mut self.gpu, window, self.size.0, self.size.1) {
            // It is tried again, and told, when there is something to show.
            log::warn!("cannot prepare the GPU: {e}");
        }
    }

    /// Stops all use of the window.
    fn leave(&mut self) {
        self.screen = None;
        self.drawn = None;
        if let Some(p) = &self.player {
            if self.window.is_some() && !p.has_audio() {
                p.pause();
            }
            p.set_surface(None);
            p.set_video_on(false);
        }
    }

    fn fail(&mut self, e: String) {
        log::error!("cannot show the video: {e}");
        self.screen = None;
        lock(&self.shared).error = Some(e);
    }

    /// Draws the picture that is due, if it is not on the screen yet.
    fn show(&mut self) {
        let Some(frame) = self.player.as_ref().and_then(|p| p.frame()) else { return };
        let (Some(screen), Some(gpu)) = (&self.screen, &mut self.gpu) else { return };
        if self.drawn.as_ref().is_some_and(|d| Arc::ptr_eq(d, &frame)) {
            return;
        }
        match screen.draw(gpu, &frame, self.rotation) {
            Ok(true) => {
                self.drawn = Some(frame);
                self.rotation = None;
            }
            Ok(false) => {
                // Not ready: try again soon, without spinning.
                std::thread::sleep(Duration::from_millis(4));
                let _ = self.tx.send(Msg::Wake);
            }
            Err(e) => self.fail(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(name: &str, frames: usize) -> String {
        let d = std::env::temp_dir().join(format!("ironav-mobile-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let mut f = b"YUV4MPEG2 W16 H16 F10:1 Ip A1:1 C420jpeg\n".to_vec();
        for _ in 0..frames {
            f.extend(b"FRAME\n");
            f.extend([128u8; 384]);
        }
        let p = d.join("v.y4m");
        std::fs::write(&p, f).unwrap();
        std::fs::write(d.join("v.srt"), "1\n00:00:01,000 --> 00:00:02,000\nHello\n").unwrap();
        p.to_str().unwrap().into()
    }

    fn json(s: String) -> Value {
        serde_json::from_str(&s).unwrap()
    }

    #[test]
    fn a_file_opens_obeys_commands_and_closes() {
        let e = Engine::new().unwrap();
        assert_eq!(e.status(), "null");
        assert_eq!(json(e.command(r#"{"cmd":"play"}"#))["error"]["message"], "no file is open");
        let path = clip("open", 30);
        let v = json(e.open(&path, r#"{"autoplay":false,"audio":"off"}"#));
        assert_eq!(v["ok"]["video"]["width"], 16, "{v}");
        let v = json(e.command(r#"{"cmd":"seek","to":1.5}"#));
        assert_eq!(v["ok"]["position"], 1.5);
        let srt = path.replace("v.y4m", "v.srt");
        let v = json(e.command(&json!({ "cmd": "subtitles", "path": srt }).to_string()));
        assert_eq!(v["ok"]["subtitle"], "Hello");
        assert_eq!(v["ok"]["subtitle_changes_in"], 0.5);
        assert!(json(e.command(r#"{"cmd":"subtitles"}"#))["ok"]["subtitle"].is_null());
        assert!(json(e.command(r#"{"cmd":"rate","value":2}"#))["ok"].is_object());
        std::thread::sleep(Duration::from_millis(300));
        let v = json(e.status());
        assert_eq!((v["state"].as_str(), v["rate"].as_f64(), v["position"].as_f64()), (Some("paused"), Some(2.0), Some(1.5)));
        assert!(json(e.command(r#"{"cmd":"effects","eq_db":[1]}"#))["error"].is_object());
        e.close();
        assert_eq!(e.status(), "null");
    }

    #[test]
    fn a_missing_file_is_an_error_and_the_engine_lives_on() {
        let e = Engine::new().unwrap();
        assert_eq!(json(e.open("/no/such/file.mp4", ""))["error"]["code"], "not-found");
        assert!(json(e.open(&clip("after", 3), r#"{"audio":"off"}"#))["ok"].is_object());
        e.detach();
    }

    #[test]
    fn a_repeating_file_starts_over_without_a_screen() {
        let e = Engine::new().unwrap();
        assert!(json(e.open(&clip("loop", 5), r#"{"looping":true,"audio":"off"}"#))["ok"].is_object());
        let start = Instant::now();
        let mut high = 0.0f64;
        loop {
            let at = json(e.status())["position"].as_f64().unwrap();
            if at < high - 0.2 {
                break;
            }
            high = high.max(at);
            assert!(start.elapsed().as_secs() < 10, "never started over; reached {high}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// A window that counts how often it is asked for a surface.
    struct Counting(std::sync::atomic::AtomicUsize);

    impl Window for Counting {
        fn surface(&self, _: &wgpu::Instance) -> std::result::Result<wgpu::Surface<'static>, String> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err("not a real window".into())
        }
    }

    #[test]
    fn the_gpu_is_prepared_before_there_is_a_file() {
        let e = Engine::new().unwrap();
        let w = Arc::new(Counting(Default::default()));
        e.attach(w.clone(), 100, 100);
        e.detach();
        assert!(w.0.load(std::sync::atomic::Ordering::SeqCst) > 0);
        assert!(json(e.status()).is_null(), "no error is shown for it");
    }

    /// A window whose decoder accepts the file and then fails, as some phones' do.
    struct Broken;

    impl Window for Broken {
        fn surface(&self, _: &wgpu::Instance) -> std::result::Result<wgpu::Surface<'static>, String> {
            Err("not a real window".into())
        }
        fn decoder(&self) -> Option<ironav_player::SurfaceFactory> {
            Some(Box::new(|_| Ok(Box::new(BrokenDecoder))))
        }
    }

    struct BrokenDecoder;

    impl ironav_hwaccel::SurfaceDecoder for BrokenDecoder {
        fn name(&self) -> &'static str {
            "broken"
        }
        fn feed(&mut self, _: &ironav_core::Packet) -> Result<bool> {
            Err(Error::invalid_input("cannot do this after all"))
        }
        fn finish(&mut self) -> Result<bool> {
            Ok(true)
        }
        fn poll(&mut self, _: Duration) -> Result<ironav_hwaccel::SurfaceOutput> {
            Ok(ironav_hwaccel::SurfaceOutput::Nothing)
        }
        fn show(&mut self, _: usize, _: Duration) -> Result<()> {
            Ok(())
        }
        fn drop_picture(&mut self, _: usize) -> Result<()> {
            Ok(())
        }
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn when_the_hardware_fails_the_file_plays_on_without_it() {
        let e = Engine::new().unwrap();
        e.attach(Arc::new(Broken), 100, 100);
        assert!(json(e.open(&clip("broken", 20), r#"{"start":0.5,"audio":"off","autoplay":false}"#))["ok"].is_object());
        let start = Instant::now();
        let v = loop {
            let v = json(e.status());
            if v["video"]["on_surface"] == false {
                break v;
            }
            assert!(start.elapsed().as_secs() < 10, "{v}");
            std::thread::sleep(Duration::from_millis(5));
        };
        assert_eq!((v["video"]["decoder"].as_str(), v["position"].as_f64()), (Some("software"), Some(0.5)));
    }
}
