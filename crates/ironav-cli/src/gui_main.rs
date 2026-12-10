//! `ironav-gui` — the native desktop windows (converter workbench and media player), kept out of
//! `ironav` so that command-line and agent calls do not pay to load the graphics stack.
//!
//! Usage:
//!   `ironav-gui [--agent] [--job <job.json>] [FILE]`
//!   `ironav-gui --play [--mcp] [--agent] [--print-mcp] [FILE]`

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
    let player = take_switch(&mut args, &["--play", "--player"]);
    let enable_mcp = take_switch(&mut args, &["--mcp"]);
    let agent_view = take_switch(&mut args, &["--agent", "--agent-view"]);
    let print_mcp = take_switch(&mut args, &["--print-mcp"]);
    let initial_job = match take_flag(&mut args, &["--job"]) {
        Ok(v) => v,
        Err(e) => fail(e),
    };
    let initial_file = args.into_iter().next();

    let result = if player {
        ironav_gui::run_player_with(PlayerOptions {
            initial_file,
            enable_mcp: enable_mcp || print_mcp,
            agent_view,
            print_mcp,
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
