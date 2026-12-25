//! Playback through a decoder that draws by itself, with a stand-in for the hardware.

use ironav_core::{Packet, Result};
use ironav_hwaccel::{SurfaceDecoder, SurfaceOutput};
use ironav_player::{AudioMode, OpenOptions, Player, SeekMode, State, SurfaceFactory, SurfaceStream};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Pictures the stand-in can hold, as little as real decoders have to spare.
const BUFFERS: usize = 4;

#[derive(Default)]
struct Screen {
    /// The frame number of each picture shown, and when it was due.
    shown: Vec<(i64, Instant)>,
    /// Decoders that use the surface now.
    users: usize,
}

struct Fake {
    screen: Arc<Mutex<Screen>>,
    waiting: VecDeque<i64>,
    out: HashMap<usize, i64>,
    ids: usize,
    told: bool,
    /// How long each picture takes.
    slow: Duration,
}

impl SurfaceDecoder for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    fn feed(&mut self, p: &Packet) -> Result<bool> {
        assert!(!self.told, "a packet after the end");
        let room = self.waiting.len() + self.out.len() < BUFFERS;
        if room {
            self.waiting.push_back(p.pts);
        }
        Ok(room)
    }
    fn finish(&mut self) -> Result<bool> {
        self.told = true;
        Ok(true)
    }
    fn poll(&mut self, wait: Duration) -> Result<SurfaceOutput> {
        // like a decoder that reorders, it gives nothing before it has seen a second packet
        if self.waiting.len() < 2 && !self.told {
            std::thread::sleep(wait);
            return Ok(SurfaceOutput::Nothing);
        }
        let Some(pts) = self.waiting.pop_front() else { return Ok(SurfaceOutput::End) };
        std::thread::sleep(self.slow);
        self.ids += 1;
        self.out.insert(self.ids, pts);
        Ok(SurfaceOutput::Picture { id: self.ids, pts })
    }
    fn show(&mut self, id: usize, due: Duration) -> Result<()> {
        let pts = self.out.remove(&id).expect("shows a picture it was given");
        self.screen.lock().unwrap().shown.push((pts, Instant::now() + due));
        Ok(())
    }
    fn drop_picture(&mut self, id: usize) -> Result<()> {
        self.out.remove(&id).expect("drops a picture it was given");
        Ok(())
    }
    fn reset(&mut self) -> Result<()> {
        self.waiting.clear();
        self.out.clear();
        self.told = false;
        Ok(())
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.screen.lock().unwrap().users -= 1;
    }
}

fn on(screen: &Arc<Mutex<Screen>>, slow: Duration) -> SurfaceFactory {
    let screen = screen.clone();
    Box::new(move |_: &SurfaceStream| {
        screen.lock().unwrap().users += 1;
        Ok(Box::new(Fake { screen: screen.clone(), waiting: VecDeque::new(), out: HashMap::new(), ids: 0, told: false, slow }))
    })
}

/// Ten frames a second.
fn clip(name: &str, frames: usize) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ironav-surface-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let mut f = b"YUV4MPEG2 W16 H16 F10:1 Ip A1:1 C420jpeg\n".to_vec();
    for _ in 0..frames {
        f.extend(b"FRAME\n");
        f.extend([128u8; 16 * 16 * 3 / 2]);
    }
    let p = d.join("v.y4m");
    std::fs::write(&p, f).unwrap();
    p
}

fn open(name: &str, frames: usize, autoplay: bool) -> (Player, Arc<Mutex<Screen>>) {
    let screen = Arc::new(Mutex::new(Screen::default()));
    let o = OpenOptions { audio: AudioMode::Silent, autoplay, ..Default::default() };
    let p = Player::open_on_surface(clip(name, frames).to_str().unwrap(), &o, on(&screen, Duration::ZERO)).unwrap();
    assert!(p.info().video.as_ref().unwrap().on_surface);
    (p, screen)
}

fn until(what: &str, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed().as_secs() < 10, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn last(s: &Arc<Mutex<Screen>>) -> Option<i64> {
    s.lock().unwrap().shown.last().map(|s| s.0)
}

#[test]
fn every_picture_is_shown_in_order_and_on_time() {
    let (p, screen) = open("play", 12, true);
    until("the end", || p.state() == State::Ended);
    assert!(p.error().is_none());
    let shown = screen.lock().unwrap().shown.clone();
    // A busy machine may skip some, as it should, but none is lost, repeated or out of order.
    assert!(shown.windows(2).all(|w| w[0].0 < w[1].0), "{:?}", shown.iter().map(|s| s.0).collect::<Vec<_>>());
    assert_eq!((shown[0].0, shown[shown.len() - 1].0), (0, 11));
    let video = &p.status()["video"];
    assert_eq!(video["frames_shown"].as_u64().unwrap() + video["frames_skipped"].as_u64().unwrap(), 12);
    assert!(shown.len() >= 6, "only {} shown", shown.len());
    // The clock starts a moment after the first picture, so the second sets the pace.
    for (n, at) in &shown[2..] {
        let off = at.duration_since(shown[1].1).as_secs_f64() - (n - shown[1].0) as f64 * 0.1;
        assert!((-0.06..0.12).contains(&off), "picture {n} was {off:.3} s off");
    }
    assert!((p.position() - 1.2).abs() < 0.02, "ended at {}", p.position());
}

#[test]
fn seeking_while_paused_shows_the_picture_at_that_time() {
    let (p, screen) = open("seek", 40, false);
    until("the first picture", || last(&screen) == Some(0));
    p.seek(2.55);
    until("the picture at 2.55 s", || last(&screen) == Some(25));
    p.seek_mode(1.0, SeekMode::Keyframe);
    until("the keyframe", || last(&screen) == Some(10));
    p.seek(99.0);
    until("the last picture", || last(&screen) == Some(39));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(screen.lock().unwrap().shown.iter().map(|s| s.0).collect::<Vec<_>>(), [0, 25, 10, 39], "nothing else is shown while paused");
    p.seek(0.3);
    p.play();
    until("playing on", || last(&screen) == Some(6));
}

#[test]
fn the_surface_can_go_away_and_come_back() {
    let (p, screen) = open("swap", 60, true);
    until("a few pictures", || last(&screen) >= Some(2));
    p.set_surface(None);
    assert_eq!(screen.lock().unwrap().users, 0, "the surface is free at once");
    let (before, at) = (last(&screen), p.position());
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(last(&screen), before);
    assert!(p.position() - at > 0.4, "the clock runs on without a surface");
    p.set_surface(Some(on(&screen, Duration::ZERO)));
    until("pictures again", || last(&screen) != before);
    let seen = last(&screen).unwrap() as f64 / 10.0;
    assert!((p.position() - seen).abs() < 0.3, "at {} the picture is from {seen}", p.position());
    assert!(p.play_at_rate(-1.0).is_err());
    drop(p);
    assert_eq!(screen.lock().unwrap().users, 0);
}

#[test]
fn a_stream_the_hardware_refuses_plays_the_usual_way() {
    let refuse: SurfaceFactory = Box::new(|_| Err(ironav_core::Error::invalid_arg("no such codec")));
    let o = OpenOptions { audio: AudioMode::Silent, ..Default::default() };
    let p = Player::open_on_surface(clip("refuse", 5).to_str().unwrap(), &o, refuse).unwrap();
    assert!(!p.info().video.as_ref().unwrap().on_surface);
    assert_eq!(p.info().warnings.len(), 1);
    until("a picture", || p.frame().is_some());
}

#[test]
fn a_decoder_that_cannot_keep_up_jumps_ahead_instead_of_falling_behind() {
    let screen = Arc::new(Mutex::new(Screen::default()));
    let o = OpenOptions { audio: AudioMode::Silent, ..Default::default() };
    // four times slower than the video
    let p = Player::open_on_surface(clip("slow", 60).to_str().unwrap(), &o, on(&screen, Duration::from_millis(400))).unwrap();
    let start = Instant::now();
    while p.status()["state"] != "ended" {
        assert!(start.elapsed().as_secs() < 12, "{} {:?}", p.status(), screen.lock().unwrap().shown.iter().map(|s| (s.0, (s.1 - start).as_secs_f32())).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(start.elapsed() < Duration::from_millis(8500), "took {:?} for 6 s", start.elapsed());
    let shown = screen.lock().unwrap().shown.clone();
    assert!(shown.windows(2).all(|w| w[0].0 < w[1].0), "{:?}", shown.iter().map(|s| s.0).collect::<Vec<_>>());
    assert!(shown.len() > 6, "only {} shown", shown.len());
    // Without the jump, the picture would be 4.5 s behind by then.
    let behind = shown.iter().map(|(n, at)| (*at - shown[0].1).as_secs_f64() - *n as f64 * 0.1).fold(0.0, f64::max);
    assert!(behind < 3.5, "{behind} s behind");
}
