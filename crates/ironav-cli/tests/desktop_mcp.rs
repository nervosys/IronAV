//! Exercise the stdio adapter against the same player the desktop can share.

use ironav_core::ErrorCode;
use ironav_engine::desktop::{Client, Link, CONNECTION_ENV};
use ironav_player::{AudioMode, OpenOptions, Player, State};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Mcp {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    id: u64,
}

impl Mcp {
    fn connect(link: &Link) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ironav"))
            .args(["mcp", "--attach"]).env(CONNECTION_ENV, link.connection_value())
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        Self { child, input, output, id: 0 }
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        writeln!(self.input, "{}", json!({ "jsonrpc": "2.0", "id": self.id, "method": method, "params": params })).unwrap();
        let mut line = String::new();
        self.output.read_line(&mut line).unwrap();
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(reply["id"], self.id);
        reply
    }

    fn call(&mut self, name: &str, args: Value) -> Value {
        self.request("tools/call", json!({ "name": name, "arguments": args }))["result"].clone()
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn player(path: &Path, y: u8) -> Arc<Player> {
    let mut media = b"YUV4MPEG2 W64 H48 F10:1 Ip A1:1 C420jpeg\n".to_vec();
    for _ in 0..20 {
        media.extend(b"FRAME\n");
        media.extend(vec![y; 64 * 48]);
        media.extend(vec![128; 64 * 48 / 2]);
    }
    std::fs::write(path, media).unwrap();
    Arc::new(Player::open(path.to_str().unwrap(), &OpenOptions { audio: AudioMode::Off, autoplay: false, hwaccel: "off".into(), ..Default::default() }).unwrap())
}

fn wait_for_picture(player: &Player) {
    let started = Instant::now();
    while player.state() != State::Paused || player.frame().is_none() {
        assert!(started.elapsed() < Duration::from_secs(5), "paused picture did not become ready");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn attached_tools_follow_the_window_player_and_are_revoked_with_the_link() {
    let wakes = Arc::new(AtomicUsize::new(0));
    let wake = wakes.clone();
    let link = Link::start(Arc::new(move || { wake.fetch_add(1, Ordering::Relaxed); })).unwrap();
    let value = link.connection_value();
    let (port, key) = value.split_once(':').unwrap();
    let wrong = if key.starts_with('a') { 'b' } else { 'a' };
    let client = Client::parse(&format!("{port}:{wrong}{}", &key[1..])).unwrap();
    assert_eq!(client.call("play_status", &json!({})).unwrap_err().code, ErrorCode::PermissionDenied);

    let mut mcp = Mcp::connect(&link);
    let init = mcp.request("initialize", json!({ "protocolVersion": "2025-06-18" }));
    assert_eq!(init["result"]["serverInfo"]["name"], "ironav-desktop");
    assert!(init["result"]["capabilities"].get("resources").is_none());
    let list = mcp.request("tools/list", json!({}));
    let listed = list["result"]["tools"].as_array().unwrap();
    assert_eq!(listed.iter().map(|t| t["name"].as_str().unwrap()).collect::<Vec<_>>(), ["play_control", "play_status"]);
    assert!(listed[0]["inputSchema"]["properties"].get("path").is_none());
    assert_eq!(mcp.call("play_open", json!({}))["isError"], true);
    assert_eq!(mcp.call("play_status", json!({}))["isError"], true);

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("desktop-mcp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let first = player(&dir.join("first.y4m"), 32);
    let second_path = dir.join("second.y4m");
    link.set_player(Some(&first));
    wait_for_picture(&first);
    let seek = mcp.call("play_control", json!({ "cmd": "seek", "to": 0.75 }));
    assert_eq!(seek["structuredContent"]["session"], "desktop");
    assert_eq!(first.position(), 0.75);
    assert!(wakes.load(Ordering::Relaxed) > 0);
    first.set_volume(0.4);
    let status = mcp.call("play_status", json!({ "session": "desktop" }));
    assert_eq!(status["structuredContent"]["volume"], json!(0.4f32));
    assert_eq!(mcp.call("play_status", json!({ "session": "other" }))["isError"], true);
    wait_for_picture(&first);

    let snap = mcp.call("play_control", json!({ "cmd": "snapshot", "max_width": 32 }));
    assert_eq!(snap["structuredContent"]["snapshot"]["width"], 32);
    assert_eq!(snap["content"][1]["mimeType"], "image/png");
    assert!(snap["content"][1]["data"].as_str().unwrap().starts_with("iVBORw0K"));
    let output = dir.join("denied.png");
    assert_eq!(mcp.call("play_control", json!({ "cmd": "snapshot", "path": output }))["isError"], true);
    assert!(!output.exists());

    let finish_detach = link.detach_player();
    assert_eq!(mcp.call("play_status", json!({}))["isError"], true);
    drop(first);
    let second = player(&second_path, 128);
    link.set_player(Some(&second));
    finish_detach();
    assert_eq!(mcp.call("play_status", json!({}))["structuredContent"]["path"], json!(second_path));
    drop(link);
    assert_eq!(mcp.call("play_status", json!({}))["isError"], true);
}

#[test]
fn mcp_config_handshake_drives_rate_seek_snapshot_and_records_link_activity() {
    let link = Link::start(Arc::new(|| {})).unwrap();
    let cfg = link.mcp_config("ironav-tui");
    let server = &cfg["mcpServers"]["ironav-tui"];
    let args: Vec<&str> = server["args"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(args, ["mcp", "--attach"]);
    let attach_val = server["env"][CONNECTION_ENV].as_str().unwrap();
    assert_eq!(attach_val, link.connection_value());

    let mut child = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(&args)
        .env(CONNECTION_ENV, attach_val)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let input = child.stdin.take().unwrap();
    let output = BufReader::new(child.stdout.take().unwrap());
    let mut mcp = Mcp { child, input, output, id: 0 };

    let init = mcp.request("initialize", json!({ "protocolVersion": "2025-06-18" }));
    assert_eq!(init["result"]["serverInfo"]["name"], "ironav-desktop");
    let listed = mcp.request("tools/list", json!({}))["result"]["tools"].as_array().unwrap().clone();
    let play_ctrl = listed.iter().find(|t| t["name"] == "play_control").unwrap();
    let cmds: Vec<&str> = play_ctrl["inputSchema"]["properties"]["cmd"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(cmds.contains(&"rate"), "attached play_control schema must include rate: {cmds:?}");

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("desktop-mcp-rate-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let pl = player(&dir.join("clip.y4m"), 96);
    link.set_player(Some(&pl));
    wait_for_picture(&pl);

    let rate = mcp.call("play_control", json!({ "cmd": "rate", "value": 2.0 }));
    assert_ne!(rate["isError"], true, "{rate}");
    assert_eq!(rate["structuredContent"]["rate"], 2.0);
    assert!((pl.playback_rate() - 2.0).abs() < 1e-6);

    let pause = mcp.call("play_control", json!({ "cmd": "pause" }));
    assert_ne!(pause["isError"], true, "{pause}");

    let seek = mcp.call("play_control", json!({ "cmd": "seek", "to": 0.5 }));
    assert_ne!(seek["isError"], true, "{seek}");
    assert!((pl.position() - 0.5).abs() < 0.05);
    wait_for_picture(&pl);

    let snap = mcp.call("play_control", json!({ "cmd": "snapshot", "max_width": 32 }));
    assert_ne!(snap["isError"], true, "{snap}");
    assert_eq!(snap["content"][1]["mimeType"], "image/png");
    assert!(snap["content"][1]["data"].as_str().unwrap().starts_with("iVBORw0K"));

    assert_eq!(link.call_count(), 4);
    let events = link.recent_events();
    assert_eq!(events.len(), 4);
    assert!(events.iter().all(|e| e.ok && e.tool == "play_control"));
    let details: Vec<&str> = events.iter().map(|e| e.detail.as_str()).collect();
    assert_eq!(details, ["rate", "pause", "seek", "snapshot"]);

    // Verify zero-glue `ironav mcp --attach --mcp-file <path>` discovery without setting IRONAV_GUI_ATTACH manually
    let mcp_file = dir.join("tui-attach.json");
    std::fs::write(&mcp_file, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
    let mut file_child = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(["mcp", "--attach", "--mcp-file", mcp_file.to_str().unwrap()])
        .env_remove(CONNECTION_ENV)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let f_in = file_child.stdin.take().unwrap();
    let f_out = BufReader::new(file_child.stdout.take().unwrap());
    let mut file_mcp = Mcp { child: file_child, input: f_in, output: f_out, id: 0 };
    let st = file_mcp.call("play_status", json!({}));
    assert_ne!(st["isError"], true, "{st}");
    assert_eq!(st["structuredContent"]["session"], "desktop");
    assert_eq!(link.call_count(), 5);
    drop(file_mcp);

    // Verify one-shot CLI `ironav call --mcp-file <path> play_status` and `play_control cmd=rate value=1.5`
    let cli_status = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(["call", "--mcp-file", mcp_file.to_str().unwrap(), "play_status"])
        .env_remove(CONNECTION_ENV)
        .output()
        .unwrap();
    assert!(cli_status.status.success(), "{}", String::from_utf8_lossy(&cli_status.stdout));
    let cli_status_json: Value = serde_json::from_slice(&cli_status.stdout).unwrap();
    assert_eq!(cli_status_json["ok"], true);
    assert_eq!(cli_status_json["result"]["session"], "desktop");

    let cli_rate = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(["call", "--mcp-file", mcp_file.to_str().unwrap(), "play_control", "cmd=rate", "value=1.5"])
        .env_remove(CONNECTION_ENV)
        .output()
        .unwrap();
    assert!(cli_rate.status.success(), "{}", String::from_utf8_lossy(&cli_rate.stdout));
    let cli_rate_json: Value = serde_json::from_slice(&cli_rate.stdout).unwrap();
    assert_eq!(cli_rate_json["result"]["rate"], 1.5);
    assert!((pl.playback_rate() - 1.5).abs() < 1e-6);

    // Non-player tools remain refused on attached CLI calls
    let cli_denied = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(["call", "--mcp-file", mcp_file.to_str().unwrap(), "capabilities"])
        .env_remove(CONNECTION_ENV)
        .output()
        .unwrap();
    assert!(!cli_denied.status.success(), "attached call must refuse non-player tools");
    let cli_denied_json: Value = serde_json::from_slice(&cli_denied.stdout).unwrap();
    assert_eq!(cli_denied_json["ok"], false);

    // `rate 1.5` above also plays (it is "play at this rate"): pause, so the position checked after the batch
    // seek is where the seek put it, not wherever playback has got to on a slow machine.
    pl.pause();
    // Batch NDJSON `ironav call --batch --mcp-file <path>` drives the live player in one resident process
    let mut batch = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(["call", "--batch", "--mcp-file", mcp_file.to_str().unwrap()])
        .env_remove(CONNECTION_ENV)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut b_in = batch.stdin.take().unwrap();
        writeln!(b_in, "{}", json!({ "id": 1, "tool": "play_status", "arguments": {} })).unwrap();
        writeln!(b_in, "{}", json!({ "id": 2, "tool": "play_control", "arguments": { "cmd": "seek", "to": 0.25 } })).unwrap();
    }
    let batch_out = batch.wait_with_output().unwrap();
    assert!(batch_out.status.success());
    let batch_lines: Vec<Value> = String::from_utf8(batch_out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(batch_lines.len(), 2);
    assert_eq!(batch_lines[0]["id"], 1);
    assert_eq!(batch_lines[0]["ok"], true);
    assert_eq!(batch_lines[1]["id"], 2);
    assert_eq!(batch_lines[1]["ok"], true);
    assert!((pl.position() - 0.25).abs() < 0.05);

    let _ = std::fs::remove_dir_all(&dir);
}
