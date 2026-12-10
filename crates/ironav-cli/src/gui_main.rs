//! `ironav-gui` — the native desktop windows (converter workbench and media player), kept out of
//! `ironav` so that command-line and agent calls do not pay to load the graphics stack.
//!
//! Usage:
//!   `ironav-gui [--agent] [--job <job.json>] [FILE]`
//!   `ironav-gui --play [--mcp] [--mcp-file <path>] [--agent] [--print-mcp] [FILE]`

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
                        "ironav-gui --play [--mcp] [--mcp-file <path>] [--agent] [--print-mcp] [FILE]"
                    ],
                    "flags": {
                        "--play, --player": "open the native media player window instead of the converter workbench",
                        "--agent, --agent-view": "start with the Agent Control Center / Agent panel open",
                        "--mcp": "enable the authenticated loopback MCP attach listener immediately (--play)",
                        "--mcp-file <path>": "enable MCP and write a private MCP attach JSON discovery file, removed on exit (--play)",
                        "--print-mcp": "enable MCP and print one JSON handshake line with the attach config on stdout (--play)",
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
    let mcp_file = match take_flag(&mut args, &["--mcp-file"]) {
        Ok(v) => v.map(std::path::PathBuf::from),
        Err(e) => fail(e),
    };
    let initial_job = match take_flag(&mut args, &["--job"]) {
        Ok(v) => v,
        Err(e) => fail(e),
    };
    let initial_file = args.into_iter().next();

    let result = if player {
        ironav_gui::run_player_with(PlayerOptions {
            initial_file,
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
