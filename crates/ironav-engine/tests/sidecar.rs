//! Model sidecars end to end, with the example sidecar built from this crate.

use ironav_core::ErrorCode;
use ironav_engine::call_tool;
use serde_json::{json, Value};
use std::io::Write;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ironav-sidecar-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Points IRONAV_SIDECARS at a list of the example's modes, once for every test here.
fn configure() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = scratch("config");
        let exe = env!("CARGO_BIN_EXE_ironav-sidecar-example");
        let marker = dir.join("crashed-once");
        let list = json!({
            "dtmf": { "command": [exe, "dtmf"] },
            "echo": { "command": [exe, "echo"] },
            "pictures": { "command": [exe, "pictures"] },
            "memory": { "command": [exe, "codecmem"], "media": "video" },
            "memory-warm": { "command": [exe, "codecmem"], "media": "video", "keep_warm_seconds": 2 },
            "memory-hang": { "command": [exe, "codecmem-hang"], "media": "video", "finish_seconds": 0.2 },
            "crash": { "command": [exe, "crash", "2", marker.to_str().unwrap()] },
            "mute": { "command": [exe, "mute"], "start_seconds": 5 },
            "absent": { "command": ["ironav-no-such-sidecar-program"], "media": "video" },
            "liar": { "command": [exe, "dtmf"], "media": "video" },
            "missing": { "command": ["ironav-no-such-sidecar-program"] },
            "slow": { "command": [exe, "slow", "20", dir.join("slow.pid").to_str().unwrap()] },
            "hog": { "command": [exe, "hog", dir.join("hog.pid").to_str().unwrap()], "max_memory_mb": 64 },
        });
        let path = dir.join("sidecars.json");
        std::fs::write(&path, list.to_string()).unwrap();
        std::env::set_var("IRONAV_SIDECARS", &path);
        dir
    })
}

fn pcm16(samples: &[f64]) -> Vec<u8> {
    samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

fn wav_header(channels: u16, rate: u32, data_len: u32) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(b"RIFF");
    f.extend_from_slice(&(36 + data_len).to_le_bytes());
    f.extend_from_slice(b"WAVEfmt ");
    f.extend_from_slice(&16u32.to_le_bytes());
    f.extend_from_slice(&1u16.to_le_bytes());
    f.extend_from_slice(&channels.to_le_bytes());
    f.extend_from_slice(&rate.to_le_bytes());
    f.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
    f.extend_from_slice(&(channels * 2).to_le_bytes());
    f.extend_from_slice(&16u16.to_le_bytes());
    f.extend_from_slice(b"data");
    f.extend_from_slice(&data_len.to_le_bytes());
    f
}

fn write_wav(path: &Path, samples: &[f64], channels: u16, rate: u32) {
    let data = pcm16(samples);
    let mut f = wav_header(channels, rate, data.len() as u32);
    f.extend_from_slice(&data);
    std::fs::write(path, f).unwrap();
}

/// A WAV file that grows while the test writes to it. Followed by a session it gives packets for as
/// long as the test writes them, so the test decides when media flows, not a clock.
struct Growing {
    file: std::fs::File,
    rate: u32,
    channels: u16,
}

impl Growing {
    fn create(path: &Path, rate: u32, channels: u16) -> Growing {
        let mut file = std::fs::File::create(path).unwrap();
        // the header declares far more audio than will ever be written: the reader waits for more
        file.write_all(&wav_header(channels, rate, rate * channels as u32 * 2 * 3600)).unwrap();
        Growing { file, rate, channels }
    }

    fn push(&mut self, samples: &[f64]) {
        self.file.write_all(&pcm16(samples)).unwrap();
        self.file.flush().unwrap();
    }

    fn silence(&mut self, secs: f64) {
        let n = (secs * self.rate as f64) as usize * self.channels as usize;
        self.push(&vec![0.0; n]);
    }
}

/// Polls `done` until it holds, feeding `feed` silence meanwhile: a session takes a sidecar's hello,
/// and its removals, between packets, so the packets are supplied rather than waited for.
fn pump(feed: &mut Growing, what: &str, mut done: impl FnMut() -> bool) {
    let t0 = std::time::Instant::now();
    while !done() {
        assert!(t0.elapsed().as_secs() < 60, "gave up waiting for {what}");
        feed.silence(0.02);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn status(id: &str) -> Value {
    call_tool("stream_status", &json!({ "session": id })).unwrap()
}

/// Whether the session's status names analyzer `name` as running on a stream.
fn joined(st: &Value, name: &str) -> bool {
    st["analyzed"].as_array().is_some_and(|streams| streams.iter().any(|s| s["analyzers"].as_array().is_some_and(|a| a.contains(&json!(name)))))
}

/// Asks for a change until the session reports it applied. A change waits for the session's next
/// step, so asking again (harmless for a removal) is how to wait for it, not a fixed time.
fn configure_until_applied(feed: &mut Growing, args: Value) {
    pump(feed, "the change to apply", || call_tool("stream_configure", &args).unwrap()["applied"] == true);
}

#[test]
fn a_sidecar_is_added_to_a_running_session_and_removed() {
    configure();
    let dir = scratch("added");
    let wav = dir.join("late-keys.wav");
    // a growing file, followed: the keys are sent only once the sidecar has joined
    let mut feed = Growing::create(&wav, 48000, 2);
    feed.silence(0.5);
    let s = call_tool("stream_open", &json!({ "source": format!("{}?follow", wav.display()), "analyzers": ["levels"] })).unwrap();
    let id = s["session"].as_str().unwrap().to_string();
    let e = call_tool("stream_configure", &json!({ "session": id, "add": ["nope"] })).unwrap_err();
    assert!(e.alternatives.iter().any(|a| a == "dtmf") && e.alternatives.iter().any(|a| a == "silence"), "{e:?}");
    // one that wants video is not started for audio alone; one that cannot start says so in the log
    call_tool("stream_configure", &json!({ "session": id, "add": ["dtmf", "absent", "missing"] })).unwrap();
    pump(&mut feed, "the change to apply", || status(&id)["warnings"].to_string().contains("sidecar 'absent' not run"));
    pump(&mut feed, "dtmf to join", || joined(&status(&id), "dtmf"));
    feed.push(&keypad(0.2, 2.0));
    let mut digits: Vec<String> = Vec::new();
    let mut after = 0;
    pump(&mut feed, "the three keys", || {
        let ev = call_tool("stream_events", &json!({ "session": id, "after": after, "kinds": ["dtmf"], "wait_ms": 100 })).unwrap();
        for o in ev["events"].as_array().unwrap() {
            digits.push(o["data"]["digit"].as_str().unwrap().to_string());
        }
        after = ev["next_after"].as_u64().unwrap();
        digits.len() == 3
    });
    assert_eq!(digits, ["1", "5", "#"]);
    assert!(joined(&status(&id), "dtmf"), "the status names the sidecar once it has joined");
    let mut failed = Value::Null;
    pump(&mut feed, "the failure to start", || {
        failed = call_tool("stream_query", &json!({ "session": id, "kinds": ["analyzer_failed"] })).unwrap();
        failed["matched"] == 1
    });
    assert_eq!(failed["events"][0]["analyzer"], "missing", "{failed}");
    assert!(failed["events"][0].get("stream").is_none_or(|s| s.is_null()), "a failure to start belongs to no stream: {failed}");
    configure_until_applied(&mut feed, json!({ "session": id, "remove": ["dtmf"] }));
    pump(&mut feed, "dtmf to leave", || !joined(&status(&id), "dtmf"));
    let _ = call_tool("stream_close", &json!({ "session": id }));
}

/// Whether process `pid` is still running.
fn alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        let out = std::process::Command::new("tasklist").args(["/FI", &format!("PID eq {pid}"), "/NH"]).output().unwrap();
        String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
    }
    #[cfg(not(windows))]
    {
        // a zombie still has its /proc entry (and a `ps` line), so this also tells whether it was waited for;
        // macOS has no /proc
        if Path::new("/proc/self").exists() {
            Path::new(&format!("/proc/{pid}")).exists()
        } else {
            std::process::Command::new("ps").args(["-p", &pid.to_string()]).output().is_ok_and(|o| o.status.success())
        }
    }
}

#[test]
fn a_sidecar_removed_while_starting_is_stopped_and_never_joins() {
    let dir = configure();
    let pidfile = dir.join("slow.pid");
    let go = dir.join("slow.pid.go");
    let _ = std::fs::remove_file(&pidfile);
    let _ = std::fs::remove_file(&go);
    let wav = scratch("slow").join("silence.wav");
    let mut feed = Growing::create(&wav, 48000, 1);
    feed.silence(0.5);
    let s = call_tool("stream_open", &json!({ "source": format!("{}?follow", wav.display()), "analyzers": ["levels"] })).unwrap();
    let id = s["session"].as_str().unwrap().to_string();
    call_tool("stream_configure", &json!({ "session": id, "add": ["slow"] })).unwrap();
    // it has started, and waits for its go-ahead before its hello
    let mut pid = 0;
    pump(&mut feed, "the sidecar to start", || match std::fs::read_to_string(&pidfile).ok().and_then(|t| t.trim().parse::<u32>().ok()) {
        Some(p) => {
            pid = p;
            true
        }
        None => false,
    });
    assert!(alive(pid), "the sidecar waits for its go-ahead before its hello");
    configure_until_applied(&mut feed, json!({ "session": id, "remove": ["slow"] }));
    // only once the removal is applied may it say hello: then it is stopped rather than attached
    std::fs::write(&go, b"").unwrap();
    let t0 = std::time::Instant::now();
    while alive(pid) {
        assert!(t0.elapsed().as_secs() < 10, "the removed sidecar is still running");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let st = status(&id);
    assert!(!joined(&st, "slow"), "{st}");
    let failed = call_tool("stream_query", &json!({ "session": id, "kinds": ["analyzer_failed"] })).unwrap();
    assert_eq!(failed["matched"], 0, "a removal is not a failure: {failed}");
    let _ = call_tool("stream_close", &json!({ "session": id }));
}

/// Whether process `pid` is still running: unlike `alive`, a process that has ended but not been
/// waited for (a zombie) has stopped.
#[cfg(any(windows, target_os = "linux"))]
fn running(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        // the state is the field after the parenthesised program name
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .is_ok_and(|s| s.rsplit_once(')').is_some_and(|(_, rest)| !rest.trim_start().starts_with('Z')))
    }
    #[cfg(windows)]
    {
        alive(pid)
    }
}

/// A sidecar that touches a gigabyte, with a 64 MB memory limit, is stopped at the limit: a job
/// object on Windows, `RLIMIT_AS` on Linux (where the allocation fails and the program aborts). Without
/// the limit the process would hold its gigabyte and still be alive when the test gives up.
#[cfg(any(windows, target_os = "linux"))]
#[test]
fn a_sidecar_over_its_memory_limit_is_stopped() {
    let dir = configure();
    let pidfile = dir.join("hog.pid");
    let _ = std::fs::remove_file(&pidfile);
    let cfg = ironav_engine::sidecar::configured().unwrap()["hog"].clone();
    // it says hello, after writing its process id, and then allocates
    let pending = ironav_engine::sidecar::Pending::start("hog", &cfg, false).expect("hog says hello");
    let pid: u32 = std::fs::read_to_string(&pidfile).unwrap().trim().parse().unwrap();
    let t0 = std::time::Instant::now();
    while running(pid) {
        assert!(t0.elapsed().as_secs() < 20, "the sidecar ran past its 64 MB limit");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    drop(pending);
}

/// Keys 1, 5 and # for 120 ms each, 120 ms apart, from 0.5 s, in 48 kHz stereo.
fn dtmf_wav(path: &Path) {
    dtmf_wav_at(path, 0.5, 1.5);
}

/// Keys 1, 5 and # for 120 ms each, 120 ms apart, from `start` seconds, in `secs` of 48 kHz stereo.
fn keypad(start: f64, secs: f64) -> Vec<f64> {
    let rate = 48000.0;
    let tones = [(697.0, 1209.0), (770.0, 1336.0), (941.0, 1477.0)];
    (0..(rate * secs) as usize)
        .flat_map(|i| {
            let t = i as f64 / rate;
            let k = ((t - start) / 0.24).floor();
            let on = t >= start && k < 3.0 && (t - start - k * 0.24) < 0.12;
            let v = if on {
                let (a, b) = tones[k as usize];
                0.3 * ((2.0 * PI * a * t).sin() + (2.0 * PI * b * t).sin())
            } else {
                0.0
            };
            [v, v]
        })
        .collect()
}

/// The same keys from `start` seconds, in `secs` of audio.
fn dtmf_wav_at(path: &Path, start: f64, secs: f64) {
    write_wav(path, &keypad(start, secs), 2, 48000);
}

/// A voiced sound (harmonics of 120 Hz under a 4 Hz syllable envelope) from 1 s to 4 s of 6.
fn speech_wav(path: &Path) {
    let rate = 16000.0;
    let x: Vec<f64> = (0..(rate * 6.0) as usize)
        .map(|i| {
            let t = i as f64 / rate;
            let noise = 0.001 * ((i * 7919 % 1000) as f64 / 500.0 - 1.0);
            if !(1.0..4.0).contains(&t) {
                return noise;
            }
            let env = 0.5 - 0.5 * (2.0 * PI * 4.0 * (t - 1.0)).cos();
            noise + 0.2 * env * (1..8).map(|k| (2.0 * PI * 120.0 * k as f64 * t).sin() / k as f64).sum::<f64>()
        })
        .collect();
    write_wav(path, &x, 1, rate as u32);
}

fn of_kind<'a>(r: &'a Value, kind: &str) -> Vec<&'a Value> {
    r["observations"].as_array().unwrap().iter().filter(|o| o["kind"] == kind).collect()
}

#[test]
fn a_sidecar_finds_keypad_tones_in_resampled_downmixed_audio() {
    configure();
    let dir = scratch("dtmf");
    let wav = dir.join("keys.wav");
    dtmf_wav(&wav);
    let r = call_tool("analyze", &json!({ "input": wav.to_str().unwrap(), "analyzers": ["levels"], "sidecars": ["dtmf"] })).unwrap();
    let keys = of_kind(&r, "dtmf");
    let digits: Vec<&str> = keys.iter().map(|o| o["data"]["digit"].as_str().unwrap()).collect();
    assert_eq!(digits, ["1", "5", "#"], "{r}");
    for (k, o) in keys.iter().enumerate() {
        let t = o["t"].as_f64().unwrap();
        assert!((t - (0.5 + 0.24 * k as f64)).abs() < 0.06, "{o}");
        assert_eq!(o["analyzer"], "dtmf");
        assert_eq!(o["stream"], 0);
    }
    let summary = &of_kind(&r, "summary")[0]["data"]["audio0"]["dtmf"];
    assert_eq!(summary["kinds"]["dtmf"], 3, "{r}");
    assert!(r["streams"][0]["analyzers"].as_array().unwrap().contains(&json!("dtmf")), "{r}");
}

#[test]
fn speech_gating_sends_only_the_utterance_with_its_pre_roll() {
    configure();
    let dir = scratch("echo");
    let wav = dir.join("speech.wav");
    speech_wav(&wav);
    let r = call_tool("analyze", &json!({ "input": wav.to_str().unwrap(), "analyzers": ["voice_activity"], "sidecars": ["echo"] })).unwrap();
    let chunks = of_kind(&r, "chunk");
    assert!(!chunks.is_empty(), "{r}");
    let first = chunks[0]["t"].as_f64().unwrap();
    assert!((0.6..1.05).contains(&first), "the utterance starts near 1 s, with a little before it: {r}");
    let last = chunks.last().unwrap();
    assert_eq!(last["data"]["final"], true, "{r}");
    assert!(chunks[..chunks.len() - 1].iter().all(|c| c["data"]["final"] == false), "{r}");
    let end = last["t_end"].as_f64().unwrap();
    assert!((4.0..5.0).contains(&end), "{r}");
    // the chunks join up without a gap
    for w in chunks.windows(2) {
        assert!((w[0]["t_end"].as_f64().unwrap() - w[1]["t"].as_f64().unwrap()).abs() < 0.002, "{r}");
    }
    // the voice-activity analyzer agrees, and the summary carries the sidecar's text (a digest may
    // close before the sidecar's answers arrive; the summary waits for them)
    assert_eq!(of_kind(&r, "speech_start").len(), 1, "{r}");
    let digest = &of_kind(&r, "digest")[0]["data"]["audio0"];
    assert!(digest["voice_activity"]["speech_fraction"].as_f64().unwrap() > 0.2, "{r}");
    let summary = &of_kind(&r, "summary")[0]["data"]["audio0"];
    assert!(summary["echo"]["text"].as_str().unwrap().starts_with("chunk1 chunk2"), "{r}");
}

#[test]
fn a_video_sidecar_gets_pictures_at_its_interval() {
    configure();
    let dir = scratch("pictures");
    // 64x48 at 25 fps: 1 s of grey, 1 s of black
    let mut f = b"YUV4MPEG2 W64 H48 F25:1 Ip A1:1 C420jpeg\n".to_vec();
    for i in 0..50 {
        f.extend_from_slice(b"FRAME\n");
        f.extend(std::iter::repeat_n(if i < 25 { 150u8 } else { 16 }, 64 * 48));
        f.extend(std::iter::repeat_n(128u8, 64 * 48 / 2));
    }
    let y4m = dir.join("v.y4m");
    std::fs::write(&y4m, f).unwrap();
    let r = call_tool("analyze", &json!({ "input": y4m.to_str().unwrap(), "analyzers": ["black"], "sidecars": ["pictures"], "hwaccel": "off" })).unwrap();
    let pics = of_kind(&r, "picture");
    let ts: Vec<f64> = pics.iter().map(|p| p["t"].as_f64().unwrap()).collect();
    // the first picture at or after each due time, which do not drift
    assert_eq!(ts, [0.0, 0.52, 1.0, 1.52], "{r}");
    assert_eq!(pics[0]["data"]["width"], 32);
    assert_eq!(pics[0]["data"]["height"], 24);
    assert!(pics[0]["data"]["mean"].as_f64().unwrap() > 100.0 && pics[2]["data"]["mean"].as_f64().unwrap() < 5.0, "{r}");
}

#[test]
fn a_codecmem_sidecar_gets_pngs_with_their_causal_positions() {
    configure();
    let dir = scratch("codecmem");
    let mut video = b"YUV4MPEG2 W64 H48 F8:1 Ip A1:1 C420jpeg\n".to_vec();
    for i in 0..12 {
        video.extend_from_slice(b"FRAME\n");
        video.extend(std::iter::repeat_n(if (6..=7).contains(&i) { 210 } else { 64 }, 64 * 48));
        video.extend(std::iter::repeat_n(128, 64 * 48 / 2));
    }
    let source = dir.join("memory.y4m");
    std::fs::write(&source, video).unwrap();
    let mut args = json!({
        "input": source, "t": 0, "t_end": 1.5, "hwaccel": "off",
        "codecmem": { "sidecar": "memory", "include_images": false },
    });
    let result = call_tool("chunk_media", &args).unwrap();
    assert!(!result.to_string().contains("png_base64"));
    let memory = &result["codecmem"];
    assert_eq!(memory["sample_count"], 12);
    let report = &memory["sidecar"];
    assert_eq!(report["name"], "memory");
    assert_eq!(report["rejected"], 0);
    let observations = report["observations"].as_array().unwrap();
    assert_eq!(observations[0]["kind"], "memory_anchor");
    assert_eq!(observations[0]["data"]["width"], 64);
    assert_eq!(observations[0]["data"]["untrusted"], true);
    let region = &observations[1];
    assert_eq!(region["kind"], "memory_region");
    assert_eq!(region["analyzer"], "memory");
    assert_eq!(region["data"]["window_index"], 1);
    assert_eq!(region["data"]["scale"], 64);
    assert_eq!(region["data"]["timestamps"], json!([0.625, 0.75, 0.875, 1.0]));

    args["codecmem"]["sidecar"] = json!("pictures");
    let e = call_tool("chunk_media", &args).unwrap_err();
    assert!(e.message.contains("did not request CodecMem"), "{e:?}");
    args["codecmem"]["sidecar"] = json!("memory-hang");
    let e = call_tool("chunk_media", &args).unwrap_err();
    assert!(e.message.contains("did not finish its CodecMem request"), "{e:?}");
    args["codecmem"]["sidecar"] = json!("unconfigured");
    let e = call_tool("chunk_media", &args).unwrap_err();
    assert_eq!(e.code, ErrorCode::InvalidArgument);
    assert!(e.message.contains("no sidecar named 'unconfigured'"), "{e:?}");

    args["codecmem"]["sidecar"] = json!("memory-warm");
    let cold = call_tool("chunk_media", &args).unwrap();
    let report = &cold["codecmem"]["sidecar"];
    assert_eq!(report["reused"], false);
    let pid = report["observations"][0]["data"]["pid"].clone();
    std::thread::scope(|scope| {
        let requests: Vec<_> = [0.25_f64, 0.5].into_iter().map(|t| {
            let mut args = args.clone();
            args["t"] = json!(t);
            let pid = pid.clone();
            scope.spawn(move || {
                let reply = call_tool("chunk_media", &args).unwrap();
                let report = &reply["codecmem"]["sidecar"];
                assert_eq!(report["reused"], true);
                assert_eq!(report["observations"][0]["data"]["pid"], pid);
                assert_eq!(report["observations"][0]["t"], t);
            })
        }).collect();
        for request in requests {
            request.join().unwrap();
        }
    });
    std::thread::sleep(std::time::Duration::from_millis(2200));
    let expired = call_tool("chunk_media", &args).unwrap();
    assert_eq!(expired["codecmem"]["sidecar"]["reused"], false);
}

#[test]
fn a_crashed_sidecar_is_restarted_and_carries_on() {
    configure();
    let dir = scratch("crash");
    let wav = dir.join("tone.wav");
    let x: Vec<f64> = (0..16000 * 4).map(|i| 0.2 * (2.0 * PI * 440.0 * i as f64 / 16000.0).sin()).collect();
    write_wav(&wav, &x, 1, 16000);
    let r = call_tool("analyze", &json!({ "input": wav.to_str().unwrap(), "analyzers": ["levels"], "sidecars": ["crash"], "max_observations": 1000 })).unwrap();
    let failed = of_kind(&r, "analyzer_failed");
    assert_eq!(failed.len(), 1, "{r}");
    assert_eq!(failed[0]["data"]["restarting"], true);
    assert!(failed[0]["data"]["message"].as_str().unwrap().contains("crashing on purpose"), "{r}");
    let chunks = of_kind(&r, "chunk");
    assert!(chunks.iter().any(|c| c["t"].as_f64().unwrap() >= 2.0), "the restarted child carried on: {r}");
    assert_eq!(of_kind(&r, "summary")[0]["data"]["audio0"]["crash"]["restarts"], 1, "{r}");
}

#[test]
fn sidecars_are_named_by_the_operator_and_failures_say_why() {
    let dir = configure();
    let wav = dir.join("short.wav");
    write_wav(&wav, &vec![0.0; 8000], 1, 8000);
    let e = call_tool("analyze", &json!({ "input": wav.to_str().unwrap(), "sidecars": ["nope"] })).unwrap_err();
    assert_eq!(e.code, ErrorCode::InvalidArgument);
    assert!(e.alternatives.iter().any(|a| a == "dtmf"), "{e:?}");
    assert!(e.hint.as_deref().unwrap_or("").contains("IRONAV_SIDECARS"), "{e:?}");
    let e = call_tool("analyze", &json!({ "input": wav.to_str().unwrap(), "sidecars": ["mute"] })).unwrap_err();
    assert_eq!(e.code, ErrorCode::Io);
    assert!(e.message.contains("before saying hello"), "{e:?}");
    assert!(e.hint.as_deref().unwrap_or("").contains("no model here"), "{e:?}");
    // a video sidecar on audio alone is not run, and says so
    let r = call_tool("analyze", &json!({ "input": wav.to_str().unwrap(), "analyzers": ["levels"], "sidecars": ["pictures"] })).unwrap();
    assert!(r["warnings"].to_string().contains("sidecar 'pictures' not run"), "{r}");
    // one that says it wants video is not even started for audio alone (this one could not start)
    let r = call_tool("analyze", &json!({ "input": wav.to_str().unwrap(), "analyzers": ["levels"], "sidecars": ["absent", "dtmf"] })).unwrap();
    assert!(r["warnings"].to_string().contains("sidecar 'absent' not run: it wants video"), "{r}");
    // and one whose hello disagrees with what the list says fails
    let mut f = b"YUV4MPEG2 W16 H16 F25:1 Ip A1:1 C420jpeg
".to_vec();
    for _ in 0..5 {
        f.extend_from_slice(b"FRAME
");
        f.extend(std::iter::repeat_n(128u8, 16 * 16 * 3 / 2));
    }
    let y4m = dir.join("tiny.y4m");
    std::fs::write(&y4m, f).unwrap();
    let e = call_tool("analyze", &json!({ "input": y4m.to_str().unwrap(), "sidecars": ["liar"], "hwaccel": "off" })).unwrap_err();
    assert!(e.message.contains("asked for audio but IRONAV_SIDECARS says video"), "{e:?}");
    let caps = call_tool("capabilities", &json!({})).unwrap();
    assert!(caps["sidecars"].as_array().unwrap().contains(&json!("echo")), "{caps}");
}

#[test]
fn a_live_session_runs_a_sidecar() {
    configure();
    let dir = scratch("live");
    let wav = dir.join("keys.wav");
    dtmf_wav(&wav);
    let s = call_tool("stream_open", &json!({ "source": wav.to_str().unwrap(), "analyzers": ["levels"], "sidecars": ["dtmf"] })).unwrap();
    let id = s["session"].as_str().unwrap().to_string();
    let mut digits = Vec::new();
    let mut after = 0;
    for _ in 0..40 {
        let ev = call_tool("stream_events", &json!({ "session": id, "after": after, "kinds": ["dtmf"], "wait_ms": 1000 })).unwrap();
        for o in ev["events"].as_array().unwrap() {
            digits.push(o["data"]["digit"].as_str().unwrap().to_string());
        }
        after = ev["next_after"].as_u64().unwrap();
        if ev["state"] != "running" && ev["state"] != "waiting" && !ev["more"].as_bool().unwrap() {
            break;
        }
    }
    let _ = call_tool("stream_close", &json!({ "session": id }));
    assert_eq!(digits, ["1", "5", "#"]);
}
