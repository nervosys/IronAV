//! `ironav-gui` — the native desktop windows (converter workbench and media player), kept out of
//! `ironav` so that command-line and agent calls do not pay to load the graphics stack.
//!
//! Usage:
//!   `ironav-gui [--agent] [--job <job.json>] [FILE]`
//!   `ironav-gui --play [--mcp] [--mcp-file <path>] [--agent] [--print-mcp] [--sub <file.srt>] [--start S] [--volume V] [--loop] [--paused] [--hwaccel P] [FILE]`

use ironav_core::Error;
use ironav_gui::{GuiOptions, PlayerOptions};

fn fail(e: Error) -> ! {
    println!("{}", serde_json::to_string(&serde_json::json!({ "ok": false, "error": e })).unwrap_or_default());
    std::process::exit(e.code.exit_code());
}

fn take_switch(args: &mut Vec<String>, names: &[&str]) -> bool {
    match args.iter().position(|a| names.contains(&a.as_str())) {
        Some(i) => {
            args.remove(i);
            true
        }
        None => false,
    }
}

fn take_flag(args: &mut Vec<String>, names: &[&str]) -> Result<Option<String>, Error> {
    let Some(i) = args.iter().position(|a| names.contains(&a.as_str())) else { return Ok(None) };
    args.remove(i);
    if i >= args.len() {
        return Err(Error::invalid_arg(format!("{} needs a value", names[0])));
    }
    Ok(Some(args.remove(i)))
}

/// `v` as a number in `lo..=hi` (the player commands' ranges), so `inf` and `nan` are refused.
fn parse_num(name: &str, v: Option<String>, lo: f64, hi: f64) -> Result<Option<f64>, Error> {
    v.map(|s| match s.parse::<f64>() {
        Ok(n) if n.is_finite() && (lo..=hi).contains(&n) => Ok(n),
        _ => Err(Error::invalid_arg(if hi.is_finite() { format!("{name} must be a number from {lo} to {hi}, got '{s}'") } else { format!("{name} must be a number of at least {lo}, got '{s}'") })),
    })
    .transpose()
}

fn main() {
    if let Err(e) = ironav_live::fips::activate() {
        fail(e);
    }
    ironav_engine::audit::set_caller(ironav_engine::audit::Caller::Gui);

    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if take_switch(&mut args, &["--help", "-h"]) {
        println!(
            "{}",
            serde_json::json!({
                "ok": true,
                "result": {
                    "name": "ironav-gui",
                    "version": env!("CARGO_PKG_VERSION"),
                    "usage": [
                        "ironav-gui [--agent] [--job <job.json>] [FILE]",
                        "ironav-gui --play [--mcp] [--mcp-file <path>] [--agent] [--print-mcp] [--sub <file.srt>] [--start S] [--volume V] [--loop] [--paused] [--hwaccel P] [FILE]"
                    ],
                    "flags": {
                        "--play, --player": "open the native media player window instead of the converter workbench",
                        "--agent, --agent-view": "start with the Agent Control Center / Agent panel open",
                        "--mcp": "enable the authenticated loopback MCP attach listener immediately (--play)",
                        "--mcp-file <path>": "enable MCP and write a private MCP attach JSON discovery file, removed on exit (--play)",
                        "--print-mcp": "enable MCP and print one JSON handshake line with the attach config on stdout (--play)",
                        "--sub, --subtitle <path>": "load an external subtitle file (.srt, .vtt, .ass, .sup) on startup (--play)",
                        "--start, -ss <seconds>": "seek to a starting offset in seconds on startup (--play)",
                        "--volume <multiplier>": "initial volume multiplier, e.g. 0.5 or 1.0 (--play)",
                        "--loop": "enable repeat/looping on startup (--play)",
                        "--paused": "open paused at the first/start frame instead of auto-playing (--play)",
                        "--hwaccel <policy>": "hardware decode policy: auto, off, require, or backend name (--play)",
                        "--job <path>": "load a declarative Job JSON file into the converter workbench"
                    }
                }
            })
        );
        return;
    }
    if take_switch(&mut args, &["--version", "-V"]) {
        println!("{}", serde_json::json!({ "ok": true, "result": { "name": "ironav-gui", "version": env!("CARGO_PKG_VERSION") } }));
        return;
    }
    let player = take_switch(&mut args, &["--play", "--player"]);
    let enable_mcp = take_switch(&mut args, &["--mcp"]);
    let agent_view = take_switch(&mut args, &["--agent", "--agent-view"]);
    let print_mcp = take_switch(&mut args, &["--print-mcp"]);
    let looping = take_switch(&mut args, &["--loop"]);
    let paused = take_switch(&mut args, &["--paused"]);
    let mcp_file = match take_flag(&mut args, &["--mcp-file"]) {
        Ok(v) => v.map(std::path::PathBuf::from),
        Err(e) => fail(e),
    };
    let initial_job = match take_flag(&mut args, &["--job"]) {
        Ok(v) => v,
        Err(e) => fail(e),
    };
    let subtitle = match take_flag(&mut args, &["--sub", "--subtitle"]) {
        Ok(v) => v,
        Err(e) => fail(e),
    };
    let start = match take_flag(&mut args, &["--start", "-ss"]).and_then(|v| parse_num("--start", v, 0.0, f64::INFINITY)) {
        Ok(v) => v.unwrap_or(0.0),
        Err(e) => fail(e),
    };
    let volume = match take_flag(&mut args, &["--volume"]).and_then(|v| parse_num("--volume", v, 0.0, 2.0)) {
        Ok(v) => v.map(|x| x as f32),
        Err(e) => fail(e),
    };
    let hwaccel = match take_flag(&mut args, &["--hwaccel"]) {
        Ok(v) => v,
        Err(e) => fail(e),
    };
    if let Some(bad) = args.iter().find(|a| a.starts_with('-')) {
        fail(Error::invalid_arg(format!("unknown option '{bad}'")).hint("run `ironav-gui --help` for usage"));
    }
    let initial_file = if args.is_empty() { None } else { Some(args.remove(0)) };
    if let Some(extra) = args.first() {
        fail(Error::invalid_arg(format!("unexpected argument '{extra}'")));
    }

    let result = if player {
        ironav_gui::run_player_with(PlayerOptions {
            initial_file,
            subtitle,
            start,
            volume,
            looping,
            paused,
            hwaccel,
            enable_mcp: enable_mcp || print_mcp || mcp_file.is_some(),
            agent_view,
            print_mcp,
            mcp_file,
        })
    } else {
        ironav_gui::run_with(GuiOptions {
            initial_file,
            initial_job,
            agent_view,
        })
    };
    if let Err(e) = result {
        fail(e);
    }
}
