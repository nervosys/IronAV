//! Integration tests for IronAV's agentic-first CLI (`call`, enriched `tools`, `--compact`,
//! `analyze --inline-thumbnails`, `help`, and `tui` non-TTY error contract).

use serde_json::Value;
use std::io::Write;
use std::process::{Command, Stdio};

fn ironav(args: &[&str]) -> (bool, Value, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ironav")).args(args).output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let v: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| panic!("stdout not JSON ({e}): {stdout}"));
    (out.status.success(), v, stdout)
}

#[test]
fn help_and_tools_expose_full_agentic_metadata_and_single_tool_lookup() {
    let (ok, help, _) = ironav(&["help"]);
    assert!(ok);
    assert!(help["result"]["agent_workflow"].is_array());
    assert!(help["result"]["commands"].as_object().unwrap().keys().any(|k| k.starts_with("call ") && k.contains("--attach") && k.contains("--batch")));
    assert!(help["result"]["commands"].as_object().unwrap().keys().any(|k| k.starts_with("tui ")));

    // `ironav capabilities` exposes active policy guardrails and per-tool destructive/open_world annotations in one call
    let (ok, caps, _) = ironav(&["--compact", "capabilities"]);
    assert!(ok, "{caps}");
    assert!(caps["result"]["policy"]["read_only"].is_boolean());
    assert!(caps["result"]["policy"]["devices"].is_boolean());
    let cap_run = caps["result"]["tools"].as_array().unwrap().iter().find(|t| t["name"] == "run").unwrap();
    assert_eq!(cap_run["destructive"], true);
    assert_eq!(cap_run["open_world"], false);

    // `ironav gui --web` rejects unknown flags cleanly with structured JSON
    let (ok, web_bad, _) = ironav(&["gui", "--web", "--bogus-flag"]);
    assert!(!ok);
    assert_eq!(web_bad["error"]["code"], "invalid-argument");

    let (ok, all, _) = ironav(&["tools"]);
    assert!(ok);
    let list = all["result"].as_array().unwrap();
    assert!(list.len() >= 25, "expected full tool registry, got {}", list.len());
    for tool in list {
        assert!(!tool["cli"].as_str().unwrap_or("").is_empty(), "tool {} missing cli hint", tool["name"]);
    }
    let run_tool = list.iter().find(|t| t["name"] == "run").unwrap();
    assert_eq!(run_tool["read_only"], false);
    assert_eq!(run_tool["destructive"], true);
    assert_eq!(run_tool["annotations"]["destructiveHint"], true);
    assert!(run_tool["cli"].as_str().unwrap().contains("ironav run"));

    let (ok, single, _) = ironav(&["tools", "probe"]);
    assert!(ok);
    assert_eq!(single["result"]["name"], "probe");
    assert_eq!(single["result"]["read_only"], true);
    assert_eq!(single["result"]["annotations"]["readOnlyHint"], true);

    // Filtered / low-token tool discovery: --summary, --read-only, --search
    let (ok, summary, _) = ironav(&["--compact", "tools", "--summary", "--read-only", "--search", "ontology"]);
    assert!(ok, "{summary}");
    let slist = summary["result"].as_array().unwrap();
    assert!(!slist.is_empty());
    for t in slist {
        assert_eq!(t["read_only"], true);
        assert!(t.get("input_schema").is_none(), "--summary omits full JSON schema");
        assert!(t["name"].as_str().unwrap().contains("ontology") || t["description"].as_str().unwrap().to_ascii_lowercase().contains("ontology"));
    }

    // Native LLM function-calling schema exports: --format openai | anthropic | mcp
    let (ok, openai, _) = ironav(&["--compact", "tools", "--format", "openai", "--read-only"]);
    assert!(ok, "{openai}");
    let olist = openai["result"].as_array().unwrap();
    assert!(olist.iter().any(|t| t["type"] == "function" && t["function"]["name"] == "probe" && t["function"]["parameters"]["type"] == "object"));
    assert!(!olist.iter().any(|t| t["function"]["name"] == "run"), "--read-only must omit write tools");

    let (ok, anth, _) = ironav(&["--compact", "tools", "probe", "--format", "anthropic"]);
    assert!(ok, "{anth}");
    assert_eq!(anth["result"]["name"], "probe");
    assert!(anth["result"]["input_schema"]["properties"]["path"].is_object());
    assert!(anth["result"].get("cli").is_none(), "anthropic tool format stays strictly schema-clean");

    let (ok, mcp_fmt, _) = ironav(&["--compact", "tools", "probe", "--format", "mcp"]);
    assert!(ok, "{mcp_fmt}");
    assert_eq!(mcp_fmt["result"]["name"], "probe");
    assert!(mcp_fmt["result"]["inputSchema"]["properties"]["path"].is_object());
    assert_eq!(mcp_fmt["result"]["annotations"]["readOnlyHint"], true);

    let (ok, no_schema, _) = ironav(&["tools", "--summary", "--format", "anthropic"]);
    assert!(!ok && no_schema["error"]["code"] == "invalid-argument", "{no_schema}");
    let (ok, bad_fmt, _) = ironav(&["tools", "--format", "bogus"]);
    assert!(!ok);
    assert_eq!(bad_fmt["error"]["code"], "invalid-argument");
    let alts = bad_fmt["error"]["alternatives"].as_array().unwrap();
    assert!(alts.iter().any(|v| v == "openai") && alts.iter().any(|v| v == "anthropic") && alts.iter().any(|v| v == "mcp"));

    let (ok, missing, _) = ironav(&["tools", "does_not_exist"]);
    assert!(!ok);
    assert_eq!(missing["error"]["code"], "not-found");
    assert!(!missing["error"]["alternatives"].as_array().unwrap().is_empty());

    // Every subcommand answers `--help` with clean structured JSON and zero side effects (no hang/window/TTY error)
    for sub in ["mcp", "tui", "gui", "play", "call", "watch", "analyze", "convert"] {
        let (ok, h, _) = ironav(&[sub, "--help"]);
        assert!(ok, "{sub} --help failed: {h}");
        assert_eq!(h["result"]["command"], sub, "{h}");
        assert!(h["result"]["usage"].as_str().unwrap().contains(sub));
    }
    let (ok, watch_help, _) = ironav(&["help", "watch"]);
    assert!(ok);
    assert!(watch_help["result"]["related_tools"].as_array().unwrap().iter().any(|t| t == "stream_chunks"));

    // `ironav call <tool> --help` returns tool-specific JSON Schema and annotations directly
    let (ok, call_probe_help, _) = ironav(&["call", "probe", "--help"]);
    assert!(ok, "{call_probe_help}");
    assert_eq!(call_probe_help["result"]["name"], "probe");
    assert_eq!(call_probe_help["result"]["annotations"]["readOnlyHint"], true);
    assert!(call_probe_help["result"]["input_schema"]["properties"]["path"].is_object());

    // `ironav mcp --print-config` outputs ready-to-paste client MCP configuration + policy + resources + prompts
    let (ok, mcp_cfg, _) = ironav(&["--compact", "mcp", "--print-config"]);
    assert!(ok, "{mcp_cfg}");
    assert_eq!(mcp_cfg["result"]["mode"], "server");
    assert!(mcp_cfg["result"]["tools_count"].as_u64().unwrap() >= 25);
    assert!(mcp_cfg["result"]["mcp_config"]["mcpServers"]["ironav"].is_object());
    assert!(mcp_cfg["result"]["prompts"].as_array().unwrap().iter().any(|p| p == "transcode_safely"));

    let mcp_file = std::env::temp_dir().join(format!("ironav-cli-mcp-cfg-{}.json", std::process::id()));
    let fake_cfg = ironav_engine::desktop::mcp_server_config("ironav-tui", Some("45678:0123456789abcdef0123456789abcdef"));
    std::fs::write(&mcp_file, serde_json::to_string_pretty(&fake_cfg).unwrap()).unwrap();
    let (ok, attach_cfg, _) = ironav(&["mcp", "--attach", "--mcp-file", &mcp_file.display().to_string(), "--print-config"]);
    let _ = std::fs::remove_file(&mcp_file);
    assert!(ok, "{attach_cfg}");
    assert_eq!(attach_cfg["result"]["mode"], "attach");
    assert_eq!(
        attach_cfg["result"]["mcp_config"]["mcpServers"]["ironav-player"]["env"]["IRONAV_GUI_ATTACH"],
        "45678:0123456789abcdef0123456789abcdef"
    );

    // Sibling `ironav-gui --help` and `--version` return clean JSON without opening a display window
    #[cfg(feature = "native-gui")]
    {
        let gui_help = Command::new(env!("CARGO_BIN_EXE_ironav-gui")).arg("--help").output().unwrap();
        assert!(gui_help.status.success());
        let gh: Value = serde_json::from_slice(&gui_help.stdout).unwrap();
        assert_eq!(gh["ok"], true);
        assert_eq!(gh["result"]["name"], "ironav-gui");
        assert!(gh["result"]["flags"].get("--mcp").is_some());
        assert!(gh["result"]["flags"].get("--mcp-file <path>").is_some());
        assert!(gh["result"]["flags"].get("--sub, --subtitle <path>").is_some());
        assert!(gh["result"]["flags"].get("--start, -ss <seconds>").is_some());
        assert!(gh["result"]["flags"].get("--paused").is_some());

        let gui_ver = Command::new(env!("CARGO_BIN_EXE_ironav-gui")).arg("--version").output().unwrap();
        assert!(gui_ver.status.success());
        let gv: Value = serde_json::from_slice(&gui_ver.stdout).unwrap();
        assert_eq!(gv["ok"], true);

        let gui_bad = Command::new(env!("CARGO_BIN_EXE_ironav-gui")).arg("--bogus-flag").output().unwrap();
        assert!(!gui_bad.status.success());
        let gb: Value = serde_json::from_slice(&gui_bad.stdout).unwrap();
        assert_eq!(gb["ok"], false);
        assert_eq!(gb["error"]["code"], "invalid-argument");
    }
}

#[test]
fn generic_call_invokes_any_tool_via_inline_json_stdin_and_compact_mode() {
    // No JSON argument defaults to {}
    let (ok, caps, raw) = ironav(&["--compact", "call", "capabilities"]);
    assert!(ok);
    assert_eq!(caps["result"]["name"], "IronAV");
    assert_eq!(raw.trim().lines().count(), 1, "--compact must emit single-line JSON");

    // Inline JSON argument, key=value shorthand, and @file.json argument
    let (ok, desc, _) = ironav(&["call", "ontology_describe", r#"{"id":"codec/h264"}"#]);
    assert!(ok, "{desc}");
    assert_eq!(desc["result"]["entity"]["id"], "codec/h264");

    let (ok, kv_desc, _) = ironav(&["call", "ontology_describe", "id=codec/h264"]);
    assert!(ok, "{kv_desc}");
    assert_eq!(kv_desc["result"]["entity"]["id"], "codec/h264");

    let (ok, kv_search, _) = ironav(&["call", "ontology_search", "query=hevc", "limit=3"]);
    assert!(ok, "{kv_search}");
    assert!(kv_search["result"]["results"].as_array().unwrap().len() <= 3);

    // `ironav convert --emit-job` translates CLI flags directly into a declarative Job JSON without disk I/O
    let (ok, emitted, _) = ironav(&[
        "--compact",
        "convert",
        "-i",
        "virtual-in.mp4",
        "-o",
        "virtual-out.mp4",
        "--vcodec",
        "hevc",
        "--qp",
        "24",
        "--filter",
        "scale:width=1280,height=720",
        "--emit-job",
    ]);
    assert!(ok, "{emitted}");
    assert_eq!(emitted["result"]["input"], "virtual-in.mp4");
    assert_eq!(emitted["result"]["output"], "virtual-out.mp4");
    assert_eq!(emitted["result"]["video"]["codec"], "hevc");
    assert_eq!(emitted["result"]["video"]["qp"], 24);
    assert_eq!(emitted["result"]["filters"][0]["name"], "scale");

    let args_file = std::env::temp_dir().join(format!("ironav-call-args-{}.json", std::process::id()));
    std::fs::write(&args_file, r#"{"id":"codec/hevc"}"#).unwrap();
    let (ok, desc_f, _) = ironav(&["call", "ontology_describe", &format!("@{}", args_file.display())]);
    let _ = std::fs::remove_file(&args_file);
    assert!(ok, "{desc_f}");
    assert_eq!(desc_f["result"]["entity"]["id"], "codec/hevc");

    // Stdin JSON via '-'
    let mut child = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(["call", "ontology_search", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(br#"{"query":"hevc","limit":5}"#).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert!(!v["result"]["results"].as_array().unwrap().is_empty());

    // Unknown tool gives structured error + valid tool alternatives
    let (ok, err, _) = ironav(&["call", "bogus_tool"]);
    assert!(!ok);
    assert_eq!(err["error"]["code"], "not-found");
    assert!(err["error"]["alternatives"].as_array().unwrap().iter().any(|v| v == "capabilities"));

    // Resident NDJSON batch mode (`ironav call --batch`) handles multiple calls + per-line errors in one process
    let mut batch = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(["call", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    batch
        .stdin
        .take()
        .unwrap()
        .write_all(
            b"{\"id\":1,\"tool\":\"capabilities\"}\n{\"id\":2,\"tool\":\"bogus_tool\"}\n{\"id\":3,\"tool\":\"ontology_describe\",\"arguments\":{\"id\":\"codec/h264\"}}\n",
        )
        .unwrap();
    let bout = batch.wait_with_output().unwrap();
    assert!(bout.status.success());
    let lines: Vec<Value> = String::from_utf8(bout.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!((&lines[0]["id"], &lines[0]["ok"], &lines[0]["result"]["name"]), (&serde_json::json!(1), &serde_json::json!(true), &serde_json::json!("IronAV")));
    assert_eq!((&lines[1]["id"], &lines[1]["ok"], &lines[1]["error"]["code"]), (&serde_json::json!(2), &serde_json::json!(false), &serde_json::json!("not-found")));
    assert_eq!((&lines[2]["id"], &lines[2]["ok"], &lines[2]["result"]["entity"]["id"]), (&serde_json::json!(3), &serde_json::json!(true), &serde_json::json!("codec/h264")));
}

#[test]
fn analyze_inline_thumbnails_and_tui_non_tty_guard_work_cleanly() {
    let dir = std::env::temp_dir().join(format!("ironav-cli-agentic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let clip = dir.join("tiny.y4m");
    let mut f = b"YUV4MPEG2 W32 H24 F10:1 Ip A1:1 C420jpeg\n".to_vec();
    for _ in 0..15 {
        f.extend_from_slice(b"FRAME\n");
        f.resize(f.len() + 32 * 24 * 3 / 2, 128);
    }
    std::fs::write(&clip, f).unwrap();

    let (ok, res, _) = ironav(&[
        "analyze",
        clip.to_str().unwrap(),
        "--analyzers",
        "thumbnails",
        "--inline-thumbnails",
        "1",
        "--thumbnail-seconds",
        "0.5",
        "--thumbnail-width",
        "32",
        "--hwaccel",
        "off",
    ]);
    assert!(ok, "{res}");
    assert_eq!(res["result"]["images"].as_array().unwrap().len(), 1);
    assert!(res["result"]["images"][0]["png_base64"].as_str().unwrap().starts_with("iVBOR"));

    // `ironav tui` without a TTY must return a structured JSON error rather than corrupting stdout
    let (ok, tui_err, _) = ironav(&["tui"]);
    assert!(!ok);
    assert_eq!(tui_err["ok"], false);
    assert_eq!(tui_err["error"]["code"], "invalid-argument");
    assert!(tui_err["error"]["hint"].as_str().unwrap().contains("ironav mcp"));

    // Invalid renderer name on both `ironav tui` and `ironav play` returns structured alternatives including sixel/kitty/braille
    for cmd in ["tui", "play"] {
        let (ok, bad_rend, _) = ironav(&[cmd, "--renderer", "bogus", "clip.mp4"]);
        assert!(!ok);
        let alts: Vec<&str> = bad_rend["error"]["alternatives"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        for expected in ["auto", "half", "quadrant", "braille", "ascii", "sixel", "kitty"] {
            assert!(alts.contains(&expected), "{cmd} missing renderer alternative '{expected}' in {alts:?}");
        }
    }

    // `ironav call` with --progress streams progress events on stderr and clean JSON on stdout
    let out = Command::new(env!("CARGO_BIN_EXE_ironav"))
        .args(["--progress", "call", "analyze", &serde_json::json!({ "input": clip.to_str().unwrap(), "level": "digest", "hwaccel": "off" }).to_string()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(stdout_json["ok"], true);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn telemetry_says_why_it_is_off_and_is_turned_off_and_on_for_the_user() {
    let dir = std::env::temp_dir().join(format!("ironav-cli-telemetry-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // only `ironav telemetry` runs with telemetry on: it reports and changes the setting, and never sends
    let run = |args: &[&str], under_cargo: bool| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ironav"));
        c.args(args).env("IRONAV_TELEMETRY_DIR", &dir);
        for k in ["CI", "DO_NOT_TRACK", "IRONAV_TELEMETRY", "NERVOSYS_TELEMETRY"] {
            c.env_remove(k);
        }
        if !under_cargo {
            c.env_remove("CARGO_PKG_NAME");
        }
        let out = c.output().unwrap();
        let v: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&out.stdout)));
        (out.status.success(), v, String::from_utf8_lossy(&out.stderr).into_owned())
    };
    // a test run is run by cargo: off, and it says why
    let (ok, v, _) = run(&["telemetry"], true);
    assert!(ok, "{v}");
    assert_eq!(v["result"]["enabled"], false, "{v}");
    assert_eq!(v["result"]["disabled_because"], "run by cargo", "{v}");
    // so a command records nothing: no install id, no notice
    let (ok, _, err) = run(&["version"], true);
    assert!(ok);
    assert!(!err.contains("usage data"), "{err}");
    assert!(!dir.join("install-id").exists());
    // turned off for the user, it stays off without cargo too
    let (ok, v, _) = run(&["telemetry", "disable"], true);
    assert!(ok, "{v}");
    assert!(dir.join("telemetry-disabled").exists());
    let (_, v, _) = run(&["telemetry", "status"], false);
    assert_eq!(v["result"]["enabled"], false, "{v}");
    assert!(v["result"]["disabled_because"].as_str().unwrap().contains("telemetry-disabled"), "{v}");
    // and back on
    let (ok, v, _) = run(&["telemetry", "enable"], false);
    assert!(ok, "{v}");
    assert_eq!(v["result"]["enabled"], true, "{v}");
    assert!(!dir.join("telemetry-disabled").exists());
    assert_eq!(v["result"]["registered"], false);
    let (ok, v, _) = run(&["telemetry", "maybe"], false);
    assert!(!ok);
    assert_eq!(v["error"]["code"], "invalid-argument", "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}
