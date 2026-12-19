//! `ironav` — the command-line front end. Every command prints one JSON envelope on
//! stdout: `{"ok":true,"result":...}` or `{"ok":false,"error":{code,message,hint,...}}`,
//! and exits non-zero on error (see `ErrorCode::exit_code`).

mod mcp;
mod play;
mod tui;

use ironav_core::{Error, ErrorCode, Result};
use ironav_engine::{call_tool, call_tool_with, ontology, tools, FilterCall, Job, Latency, OpusJob, OpusMode, OpusSignal, ProResProfile};
use serde_json::{json, Value};
use std::io::{IsTerminal, Read, Write};

pub(crate) struct Args {
    pub(crate) rest: Vec<String>,
}

impl Args {
    pub(crate) fn flag(&mut self, names: &[&str]) -> Result<Option<String>> {
        let Some(i) = self.rest.iter().position(|a| names.contains(&a.as_str())) else { return Ok(None) };
        self.rest.remove(i);
        if i >= self.rest.len() {
            return Err(Error::invalid_arg(format!("{} needs a value", names[0])));
        }
        Ok(Some(self.rest.remove(i)))
    }
    pub(crate) fn flags(&mut self, names: &[&str]) -> Result<Vec<String>> {
        let mut v = Vec::new();
        while let Some(x) = self.flag(names)? {
            v.push(x);
        }
        Ok(v)
    }
    pub(crate) fn switch(&mut self, names: &[&str]) -> bool {
        match self.rest.iter().position(|a| names.contains(&a.as_str())) {
            Some(i) => {
                self.rest.remove(i);
                true
            }
            None => false,
        }
    }
    pub(crate) fn positional(&mut self, what: &str) -> Result<String> {
        if self.rest.is_empty() {
            return Err(Error::invalid_arg(format!("missing {what}")).hint("run `ironav help` for usage"));
        }
        Ok(self.rest.remove(0))
    }
}

fn help() -> Value {
    json!({
        "name": "ironav",
        "version": env!("CARGO_PKG_VERSION"),
        "usage": "ironav <command> [args]   (all output is JSON; --pretty for indentation, --compact for single-line JSON)",
        "agent_workflow": [
            "1. Start with `ironav capabilities` or `ironav tools [name]` to discover every tool, schema, and annotation.",
            "2. Invoke any tool directly via `ironav call <tool> [JSON|-]` (or over MCP stdio via `ironav mcp`).",
            "3. Inspect media with `ironav probe`, `ironav analyze --level digest`, or `ironav chunk` + `ironav chunk-media`.",
            "4. Dry-run conversions with `ironav plan <job.json|->` before `ironav run <job.json|->`.",
            "5. Attach an agent to live terminal or desktop video playback with `ironav tui --mcp [FILE]` or `ironav gui --play --mcp --print-mcp [FILE]`."
        ],
        "commands": {
            "capabilities": "what this build can do (start here)",
            "call [--attach] [--mcp-file PATH] <tool> [JSON|@file.json|-|k=v...] [--progress] | call --batch [--attach] [--mcp-file PATH]": "invoke any registered agent tool directly by name (inline JSON, '@path.json', '-' for stdin, 'key=value' pairs, or omitted for {}), stream NDJSON batches with --batch (`{\"tool\":\"probe\",\"arguments\":{...},\"id\":1}` per line), or pass --attach / --mcp-file PATH to drive a live ironav tui / ironav play / ironav gui --play player (`play_status`, `play_control`) directly from the shell",
            "devices": "the cameras, microphones and screens to watch (device://video/N, device://audio/NAME, device://screen/N)",
            "onvif [URL] [--user U] [--password P] [--timeout-ms N]": "ONVIF cameras: without a URL, those on the local network; with one, its profiles and their RTSP and snapshot URIs",
            "probe <path>": "inspect a media file",
            "convert -i IN [-i MORE]... -o OUT [-f FMT] [--acodec C] [--vcodec C] [--abitrate KBPS] [--vbitrate KBPS | --qp N] [--latency low] [--keyint N] [--refs N] [--bframes N] [--tiles COLSxROWS] [--quarter-mv] [--altref LAG] [--fragment-seconds S] [--prores-profile proxy|lt|standard|hq|4444|4444xq] [--opus-mode M] [--opus-signal S] [--opus-frame-ms N] [--opus-fec PCT] [--opus-dtx] [--filter name[:k=v,..]]... [--hwaccel P] [-y] [--dry-run] [--emit-job] [--progress]": "convert, handbrake/ffmpeg style (--dry-run validates with plan; --emit-job prints the declarative Job JSON without reading or writing)",
            "analyze FILE [--analyzers a,b] [--sidecars a,b] [--level digest|events|raw] [--digest-seconds N] [--from S] [--to S] [--streams 0,1] [--max N] [--thumbnails DIR] [--inline-thumbnails N] [--thumbnail-seconds S] [--thumbnail-width N] [--hwaccel P] [--keyframes-only] [--jsonl]": "what is in a file: loudness, silence, scene cuts, black and frozen pictures, thumbnails, gaps; --jsonl prints each observation as a line as it is found",
            "chunk FILE [--mode time|scene] [--seconds N] [--min-seconds N] [--max-seconds N] [--from S] [--to S] [--cursor C] [--limit N] [--budget-tokens N] [--include thumbnail,audio,transcript,stats] [--sidecars a,b] [--thumbnail-width N] [--hwaccel P]": "cut a file into stable, addressable chunks (fixed windows or scenes), each with an id, a time range and optional thumbnail, audio figures, stats and transcript; page with --cursor",
            "chunk-media FILE (--id ID | --t S --t-end S) [--frames N] [--codecmem [--sample-fps N] [--quality-db N] [--tubelets-per-window N] [--max-tubelets N] [--codecmem-sidecar NAME] [--codecmem-metadata-only]] [--audio] [--clip] [--max-side N] [--format jpeg|png] [--audio-seconds N] [--max-bytes N] [--hwaccel P]": "pictures, CodecMem tubelets, model observations, WAV audio or a small MP4 clip of a chunk or time range",
            "watch SOURCE [--analyzers a,b] [--sidecars a,b] [--level digest|events|raw] [--digest-seconds N] [--format F] [--fps N] [--pace realtime] [--retain S] [--duration S] [--hwaccel P] [--keyframes-only] [--record OUT.ts|OUT.m3u8 [--segment-seconds S] [--keep-segments N] [-y]] [--transcode OUT.ts|OUT.m3u8 [--width N] [--qp N | --vbitrate KBPS]] [--publish srt://HOST:PORT | srt://:PORT?mode=listener [?latency=MS&streamid=S&passphrase=P&pbkeylen=16|24|32&reconnect=0] | whip://HOST:PORT/PATH | whips://HOST:PORT/PATH [?token=T&reconnect=0]] [--commands]": "follow a live source (path, path?follow, -, tcp://host:port, tcp://:port, udp://:port, srt://host:port, srt://:port?mode=listener, whip://:port[/path][?token=T], whips://:port[/path]?cert=CHAIN.pem&key=KEY.pem[&token=T], device://video[/N]?size=1280x720&fps=30, device://audio, device://screen[/N]?fps=30&size=1280x720&cursor=0): every observation as a JSON line as it happens, then a summary; with --commands, stdin takes one command per line (status, query, configure, snapshot, keyframes, chunks, clip, close, help, or JSON) and each reply is a line {\"reply\":...}",
            "plan <job.json|->": "validate a JSON job without writing",
            "run <job.json|->": "execute a JSON job",
            "hw probe | hw select --codec C --direction decode|encode [--policy P]": "hardware acceleration",
            "ontology summary | search [text] [--kind K] [--limit N] | describe ID | convert FROM TO | jsonld": "knowledge graph",
            "tools [name] [--summary] [--read-only] [--search TEXT] [--format ironav|openai|anthropic|mcp]": "tool definitions with JSON Schemas, CLI equivalents, and MCP annotations (pass a tool name for a single schema, --summary to omit full schemas for low-token browsing, --read-only, --search TEXT, or --format openai|anthropic|mcp for ready-to-pass LLM function-calling payloads)",
            "telemetry [status|enable|disable|device-enable|device-disable]": "usage telemetry: whether it is on (it is by default) and why not, and turning it off or on again for this user; IRONAV_TELEMETRY=0 or DO_NOT_TRACK=1 also turn it off. device-disable keeps the device profile off even if Nervosys turns it on (as IRONAV_TELEMETRY_DEVICE=0 does); status shows the profile that would be sent. What is sent: docs/TELEMETRY.md",
            "mcp [--attach] [--mcp-file PATH] [--print-config]": "serve tools over the Model Context Protocol on stdio, use --attach (with IRONAV_GUI_ATTACH or --mcp-file PATH) to control a live desktop/TUI player, or pass --print-config to emit ready-to-paste client config JSON",
            "tui [FILE|URL...] [--job JOB.json] [--sub FILE.srt] [--renderer auto|half|quadrant|braille|ascii|sixel|kitty|iterm2] [--scale fit|fill] [--tab player|analyze|live|tools|convert|ontology|agent] [--mcp] [--mcp-file PATH] [--no-agent-panel] [--audio auto|silent|off] [--hwaccel P] [--start S] [--volume V] [--loop] [--paused]": "agentic-first full-screen Rust TUI with direct in-terminal video playback for files, playlists, and live streams (half-block, 2x2 quadrant, 2x4 braille, ASCII, Sixel, Kitty, iTerm2), subtitles across all renderers, live stream watcher, live MCP attach, command bar with history & Tab completion, analysis-to-seek, 30-tool workbench, converter presets, ? help overlay, and ontology browser",
            "play FILE [--renderer auto|half|quadrant|braille|ascii|sixel|kitty|iterm2] [--scale fit|fill] [--sub FILE.srt] [--mcp] [--mcp-file PATH] [--audio auto|silent|off] [--start S] [--volume V] [--loop] [--paused] [--hwaccel P] [--tui|--json] [--until-end]": "play audio/video: a focused terminal player on a TTY (all seven video renderers, subtitles across all renderers, frame stepping, speed control, live M/--mcp attach), otherwise JSON lines on stdin/stdout ({\"cmd\":\"seek\",\"to\":30}); send {\"cmd\":\"help\"} for the commands",
            "gui [FILE] [--agent] [--job JOB.json] | gui --play [FILE] [--mcp] [--mcp-file PATH] [--agent] [--print-mcp] [--sub FILE.srt] [--start S] [--volume V] [--loop] [--paused] [--hwaccel P] | gui --web [FILE] [--agent] [--job JOB.json] [--port N] [--no-open]": "native desktop workbench (default), player window (--play), or browser-based UI (--web)"
        },
        "tools": tools().iter().map(|t| t.name).collect::<Vec<_>>(),
    })
}

fn command_help(cmd: &str) -> Option<Value> {
    let all = help();
    let commands = all["commands"].as_object()?;
    let prefix = format!("{cmd} ");
    let (usage, desc) = commands
        .iter()
        .find(|(k, _)| k.as_str() == cmd || k.starts_with(&prefix))?;
    let related: Vec<&str> = tools()
        .iter()
        .filter(|t| {
            t.name == cmd
                || t.cli.contains(&format!("ironav {cmd}"))
                || (cmd == "watch" && t.name.starts_with("stream_"))
                || (cmd == "hw" && t.name.starts_with("hardware_"))
                || (cmd == "ontology" && t.name.starts_with("ontology_"))
                || (cmd == "play" && t.name.starts_with("play_"))
                || (cmd == "convert" && matches!(t.name, "plan" | "run"))
        })
        .map(|t| t.name)
        .collect();
    Some(json!({
        "name": "ironav",
        "version": env!("CARGO_PKG_VERSION"),
        "command": cmd,
        "usage": format!("ironav {usage}"),
        "description": desc,
        "related_tools": related,
        "tip": "run `ironav tools <name>` for full JSON Schema, or `ironav call <tool> '{...}'` to invoke directly"
    }))
}

fn read_job_arg(a: &mut Args) -> Result<Value> {
    let src = a.positional("job file ('-' reads stdin)")?;
    let text = if src == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        s
    } else {
        ironav_engine::policy::check_read(&src)?;
        std::fs::read_to_string(&src)?
    };
    Ok(serde_json::from_str(&text)?)
}

fn dispatch(mut a: Args, progress: bool) -> Result<Value> {
    let cmd = if a.rest.is_empty() { "help".to_string() } else { a.rest.remove(0) };
    match cmd.as_str() {
        "help" | "--help" | "-h" => match a.rest.first() {
            Some(sub) => command_help(sub).ok_or_else(|| {
                Error::invalid_arg(format!("unknown command '{sub}'")).hint("run `ironav help`")
            }),
            None => Ok(help()),
        },
        "telemetry" => {
            let what = if a.rest.is_empty() { "status".to_string() } else { a.rest.remove(0) };
            if let Some(extra) = a.rest.first() {
                return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
            }
            match what.as_str() {
                "status" => Ok(ironav_engine::telemetry::status()),
                "enable" => ironav_engine::telemetry::set_enabled(true),
                "disable" => ironav_engine::telemetry::set_enabled(false),
                "device-enable" => ironav_engine::telemetry::set_device_enabled(true),
                "device-disable" => ironav_engine::telemetry::set_device_enabled(false),
                // started by the telemetry itself, on its own, so that a short command does not cut the probe off
                "probe-device" => ironav_engine::telemetry::probe_device(),
                other => Err(Error::invalid_arg(format!("unknown telemetry command '{other}'")).alternatives(["status", "enable", "disable", "device-enable", "device-disable"])),
            }
        }
        "version" | "--version" | "-V" => Ok(json!({ "name": "ironav", "version": env!("CARGO_PKG_VERSION") })),
        "capabilities" => call_tool("capabilities", &json!({})),
        "call" => invoke_tool_cli(a, progress),
        "devices" => call_tool("devices", &json!({})),
        "onvif" => {
            let (user, password, ms) = (a.flag(&["--user", "-u"])?, a.flag(&["--password", "-p"])?, a.flag(&["--timeout-ms"])?);
            match a.rest.first().cloned() {
                Some(url) => call_tool("onvif_profiles", &json!({ "url": url, "user": user, "password": password })),
                None => call_tool("onvif_discover", &json!({ "timeout_ms": ms.map(|m| m.parse::<u64>()).transpose().map_err(|_| Error::invalid_arg("--timeout-ms must be a whole number"))? })),
            }
        }
        "probe" => call_tool("probe", &json!({ "path": a.positional("path")? })),
        "plan" => call_tool("plan", &read_job_arg(&mut a)?),
        "run" => run_job(read_job_arg(&mut a)?, progress),
        "analyze" => analyze(a, progress),
        "chunk" => chunk(a, progress),
        "chunk-media" => chunk_media(a, progress),
        "watch" => watch(a),
        "convert" => {
            let dry = a.switch(&["--dry-run", "-n"]);
            let emit_job = a.switch(&["--emit-job", "--print-job"]);
            let overwrite = a.switch(&["-y", "--overwrite"]);
            let mut inputs = a.flags(&["-i", "--input"])?;
            if inputs.is_empty() {
                return Err(Error::invalid_arg("missing -i <input>"));
            }
            let mut job = Job {
                input: inputs.remove(0),
                extra_inputs: inputs,
                output: a.flag(&["-o", "--output"])?.ok_or_else(|| Error::invalid_arg("missing -o <output>"))?,
                format: a.flag(&["-f", "--format"])?,
                hwaccel: a.flag(&["--hwaccel"])?.unwrap_or_else(|| "auto".into()),
                overwrite,
                ..Job::default()
            };
            job.audio.codec = a.flag(&["--acodec"])?;
            job.video.codec = a.flag(&["--vcodec"])?;
            job.audio.bitrate_kbps = a.flag(&["--abitrate", "-b:a"])?.map(|v| v.parse().map_err(|_| Error::invalid_arg(format!("--abitrate must be a whole number of kbit/s, got '{v}'")))).transpose()?;
            job.video.bitrate_kbps = a.flag(&["--vbitrate", "-b:v"])?.map(|v| v.parse().map_err(|_| Error::invalid_arg(format!("--vbitrate must be a whole number of kbit/s, got '{v}'")))).transpose()?;
            job.video.qp = a.flag(&["--qp"])?.map(|v| v.parse().map_err(|_| Error::invalid_arg(format!("--qp must be a whole number 0-51, got '{v}'")))).transpose()?;
            job.video.latency = a
                .flag(&["--latency"])?
                .map(|v| match v.as_str() {
                    "low" => Ok(Latency::Low),
                    "normal" => Ok(Latency::Normal),
                    _ => Err(Error::invalid_arg(format!("--latency must be low or normal, got '{v}'"))),
                })
                .transpose()?;
            job.fragment_seconds = a
                .flag(&["--fragment-seconds"])?
                .map(|v| v.parse::<f64>().ok().filter(|s| s.is_finite() && *s > 0.0).ok_or_else(|| Error::invalid_arg(format!("--fragment-seconds must be a positive number of seconds, got '{v}'"))))
                .transpose()?;
            job.video.keyint = a.flag(&["--keyint"])?.map(|v| v.parse::<u32>().ok().filter(|&k| k > 0).ok_or_else(|| Error::invalid_arg(format!("--keyint must be a whole number of frames, at least 1, got '{v}'")))).transpose()?;
            job.video.refs = a.flag(&["--refs"])?.map(|v| v.parse::<u32>().ok().filter(|&n| (1..=16).contains(&n)).ok_or_else(|| Error::invalid_arg(format!("--refs must be a number of reference pictures from 1 to 16, got '{v}'")))).transpose()?;
            job.video.bframes = a
                .flag(&["--bframes"])?
                .map(|v| v.parse::<u32>().ok().filter(|&n| n <= 3).ok_or_else(|| Error::invalid_arg(format!("--bframes must be a number of B pictures from 0 to 3, got '{v}'"))))
                .transpose()?;
            job.video.tiles = a
                .flag(&["--tiles"])?
                .map(|v| match ironav_engine::job::parse_tiles(&v) {
                    Some(_) => Ok(v),
                    None => Err(Error::invalid_arg(format!("--tiles must be COLSxROWS, each a power of two from 1 to 64, such as 2x1, got '{v}'")).hint("for example 2x1 for two tile columns and one row")),
                })
                .transpose()?;
            job.video.quarter_mv = a.switch(&["--quarter-mv"]);
            job.video.altref = a
                .flag(&["--altref"])?
                .map(|v| v.parse::<u32>().ok().filter(|&n| (2..=16).contains(&n)).ok_or_else(|| Error::invalid_arg(format!("--altref must be a lag from 2 to 16 frames, got '{v}'"))))
                .transpose()?;
            job.video.prores_profile = a
                .flag(&["--prores-profile"])?
                .map(|v| match v.as_str() {
                    "proxy" => Ok(ProResProfile::Proxy),
                    "lt" => Ok(ProResProfile::Lt),
                    "standard" => Ok(ProResProfile::Standard),
                    "hq" => Ok(ProResProfile::Hq),
                    "4444" => Ok(ProResProfile::Fourfour),
                    "4444xq" => Ok(ProResProfile::FourfourXq),
                    _ => Err(Error::invalid_arg(format!("--prores-profile must be proxy, lt, standard, hq, 4444 or 4444xq, got '{v}'")).alternatives(["proxy", "lt", "standard", "hq", "4444", "4444xq"])),
                })
                .transpose()?;
            let opus = OpusJob {
                mode: a
                    .flag(&["--opus-mode"])?
                    .map(|v| match v.as_str() {
                        "celt" => Ok(OpusMode::Celt),
                        "silk" => Ok(OpusMode::Silk),
                        "hybrid" => Ok(OpusMode::Hybrid),
                        "auto" => Ok(OpusMode::Auto),
                        _ => Err(Error::invalid_arg(format!("--opus-mode must be celt, silk, hybrid or auto, got '{v}'")).alternatives(["celt", "silk", "hybrid", "auto"])),
                    })
                    .transpose()?,
                signal: a
                    .flag(&["--opus-signal"])?
                    .map(|v| match v.as_str() {
                        "auto" => Ok(OpusSignal::Auto),
                        "voice" => Ok(OpusSignal::Voice),
                        "music" => Ok(OpusSignal::Music),
                        _ => Err(Error::invalid_arg(format!("--opus-signal must be auto, voice or music, got '{v}'")).alternatives(["auto", "voice", "music"])),
                    })
                    .transpose()?,
                frame_ms: a.flag(&["--opus-frame-ms"])?.map(|v| v.parse().map_err(|_| Error::invalid_arg(format!("--opus-frame-ms must be a number of milliseconds, got '{v}'")))).transpose()?,
                fec_loss_percent: a.flag(&["--opus-fec"])?.map(|v| v.parse().map_err(|_| Error::invalid_arg(format!("--opus-fec must be a whole number of percent from 0 to 100, got '{v}'")))).transpose()?,
                dtx: a.switch(&["--opus-dtx"]),
            };
            if opus != OpusJob::default() {
                job.audio.opus = Some(opus);
            }
            for f in a.flags(&["--filter"])? {
                job.filters.push(FilterCall::parse_shorthand(&f)?);
            }
            if let Some(extra) = a.rest.first() {
                return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
            }
            let v = serde_json::to_value(&job)?;
            if emit_job {
                Ok(v)
            } else if dry {
                call_tool("plan", &v)
            } else {
                run_job(v, progress)
            }
        }
        "hw" => match a.positional("hw subcommand (probe|select)")?.as_str() {
            "probe" => call_tool("hardware_probe", &json!({})),
            "select" => call_tool(
                "hardware_select",
                &json!({
                    "codec": a.flag(&["--codec"])?,
                    "direction": a.flag(&["--direction", "--dir"])?,
                    "policy": a.flag(&["--policy"])?,
                }),
            ),
            other => Err(Error::invalid_arg(format!("unknown hw subcommand '{other}'")).alternatives(["probe", "select"])),
        },
        "ontology" => match a.positional("ontology subcommand")?.as_str() {
            "summary" => Ok(ontology().summary()),
            "jsonld" => Ok(ontology().to_jsonld()),
            "describe" => call_tool("ontology_describe", &json!({ "id": a.positional("id")? })),
            "convert" => {
                let (from, to) = (a.positional("source codec")?, a.positional("target codec")?);
                call_tool("ontology_explain_conversion", &json!({ "from": from, "to": to }))
            }
            "search" => {
                let kind = a.flag(&["--kind"])?;
                let limit = a.flag(&["--limit"])?.map(|l| l.parse::<u64>()).transpose().map_err(|_| Error::invalid_arg("--limit must be an integer"))?;
                call_tool("ontology_search", &json!({ "query": a.rest.join(" "), "kind": kind, "limit": limit }))
            }
            other => Err(Error::invalid_arg(format!("unknown ontology subcommand '{other}'"))
                .alternatives(["summary", "search", "describe", "convert", "jsonld"])),
        },
        "tools" => {
            let summary = a.switch(&["--summary", "--compact-schema"]);
            let read_only = a.switch(&["--read-only"]);
            let search = a.flag(&["--search", "-q"])?.map(|s| s.to_ascii_lowercase());
            let fmt = match a.flag(&["--format", "-f"])?.as_deref() {
                None | Some("ironav") => "ironav",
                Some("openai") => "openai",
                Some("anthropic") => "anthropic",
                Some("mcp") => "mcp",
                Some(other) => {
                    return Err(Error::invalid_arg(format!("unknown --format '{other}'"))
                        .alternatives(["ironav", "openai", "anthropic", "mcp"]));
                }
            };
            if summary && fmt != "ironav" {
                // Anthropic and MCP require the schema, and an OpenAI function without `parameters` tells the
                // model it takes no arguments: a schema-less payload would be quietly wrong.
                return Err(Error::invalid_arg(format!("--summary leaves out the input schemas that --format {fmt} tool definitions need"))
                    .hint("drop --summary, and narrow the list with a tool name, --read-only or --search instead"));
            }
            if let Some(name) = a.rest.first().cloned() {
                a.rest.remove(0);
                if let Some(extra) = a.rest.first() {
                    return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
                }
                let t = tools().iter().find(|t| t.name == name).ok_or_else(|| {
                    Error::new(ErrorCode::NotFound, format!("unknown tool '{name}'")).alternatives(tools().iter().map(|t| t.name))
                })?;
                Ok(tool_json(t, !summary, fmt))
            } else {
                let list: Vec<Value> = tools()
                    .iter()
                    .filter(|t| !read_only || t.read_only)
                    .filter(|t| {
                        search.as_deref().is_none_or(|q| {
                            t.name.to_ascii_lowercase().contains(q) || t.description.to_ascii_lowercase().contains(q)
                        })
                    })
                    .map(|t| tool_json(t, !summary, fmt))
                    .collect();
                Ok(json!(list))
            }
        }
        other => Err(Error::invalid_arg(format!("unknown command '{other}'"))
            .hint("run `ironav help`")
            .alternatives(["capabilities", "call", "devices", "onvif", "probe", "analyze", "chunk", "chunk-media", "watch", "convert", "plan", "run", "hw", "ontology", "tools", "mcp", "tui", "play", "gui"])),
    }
}

fn tool_json(t: &ironav_engine::Tool, include_schema: bool, fmt: &str) -> Value {
    let destructive = !t.read_only && t.destructive();
    let open_world = t.open_world();
    let annotations = json!({
        "readOnlyHint": t.read_only,
        "destructiveHint": destructive,
        "idempotentHint": t.read_only,
        "openWorldHint": open_world,
    });
    match fmt {
        "openai" => {
            let mut f = json!({ "name": t.name, "description": t.description });
            if include_schema {
                f["parameters"] = t.input_schema.clone();
            }
            json!({ "type": "function", "function": f })
        }
        "anthropic" => {
            let mut obj = json!({ "name": t.name, "description": t.description });
            if include_schema {
                obj["input_schema"] = t.input_schema.clone();
            }
            obj
        }
        "mcp" => {
            let mut obj = json!({
                "name": t.name,
                "description": t.description,
                "annotations": annotations,
            });
            if include_schema {
                obj["inputSchema"] = t.input_schema.clone();
            }
            obj
        }
        _ => {
            let mut obj = json!({
                "name": t.name,
                "description": t.description,
                "cli": t.cli,
                "read_only": t.read_only,
                "destructive": destructive,
                "open_world": open_world,
                "annotations": annotations,
            });
            if include_schema {
                obj["input_schema"] = t.input_schema.clone();
            }
            obj
        }
    }
}

fn invoke_tool_cli(mut a: Args, progress: bool) -> Result<Value> {
    let attach = a.switch(&["--attach"]);
    let mcp_file = a.flag(&["--mcp-file"])?;
    let client = mcp::attach_client(attach, mcp_file.as_deref())?;
    let tool = a.positional("tool name (see `ironav tools`)")?;
    let args = if a.rest.is_empty() {
        json!({})
    } else if a.rest[0] != "-" && !a.rest[0].starts_with('@') && !a.rest[0].trim_start().starts_with('{') && a.rest[0].contains('=') {
        let pairs = std::mem::take(&mut a.rest);
        ironav_engine::tool_args_from_pairs(&tool, pairs.iter().map(String::as_str))
            .map_err(|e| e.hint(format!("pass JSON or key=value pairs; run `ironav call {tool} --help` for its schema")))?
    } else {
        let raw = a.rest.remove(0);
        if let Some(extra) = a.rest.first() {
            return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
        }
        let text = if raw == "-" {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        } else if let Some(path) = raw.strip_prefix('@') {
            ironav_engine::policy::check_read(path)?;
            std::fs::read_to_string(path)?
        } else {
            raw
        };
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| Error::invalid_arg(format!("invalid JSON arguments for tool '{tool}': {e}")).hint(format!("run `ironav tools {tool}` to inspect its JSON Schema")))?;
        if !v.is_object() {
            return Err(Error::invalid_arg("tool arguments must be a JSON object"));
        }
        v
    };
    if let Some(client) = client {
        return client.call(&tool, &args);
    }
    let report = |done: f64, total: Option<f64>, message: &str| eprintln!("{}", json!({ "event": "progress", "done": done, "total": total, "message": message }));
    call_tool_with(&tool, &args, &progress_ctx(progress, &report))
}

fn call_batch(progress: bool, client: Option<&ironav_engine::desktop::Client>) -> Result<()> {
    use std::io::BufRead;
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    let mut stdin = stdin.lock();
    let mut buf = Vec::new();
    loop {
        // Raw bytes, so one line that is not UTF-8 gets an error reply instead of ending the batch.
        buf.clear();
        if stdin.read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        let line = std::str::from_utf8(&buf);
        let trimmed = line.map(str::trim).unwrap_or("");
        if line.is_ok() && trimmed.is_empty() {
            continue;
        }
        let req: std::result::Result<Value, String> = match line {
            Err(e) => Err(format!("line is not UTF-8: {e}")),
            Ok(_) => serde_json::from_str(trimmed).map_err(|e| format!("invalid JSON line: {e}")),
        };
        let reply = match req {
            Err(e) => json!({ "ok": false, "error": Error::invalid_arg(e) }),
            Ok(v) => {
                let id = v.get("id").cloned();
                let tool = v.get("tool").or_else(|| v.get("name")).and_then(Value::as_str);
                let args = v.get("arguments").or_else(|| v.get("args")).cloned().unwrap_or_else(|| json!({}));
                let mut env = match tool {
                    None => json!({ "ok": false, "error": Error::invalid_arg("missing \"tool\" field").hint("send {\"tool\":\"capabilities\",\"arguments\":{}} per line") }),
                    Some(name) if !args.is_object() => json!({ "tool": name, "ok": false, "error": Error::invalid_arg("tool arguments must be a JSON object") }),
                    Some(name) => {
                        let report = |done: f64, total: Option<f64>, message: &str| eprintln!("{}", json!({ "event": "progress", "tool": name, "done": done, "total": total, "message": message }));
                        let res = match client {
                            Some(c) => c.call(name, &args),
                            None => call_tool_with(name, &args, &progress_ctx(progress, &report)),
                        };
                        match res {
                            Ok(res) => json!({ "tool": name, "ok": true, "result": res }),
                            Err(e) => json!({ "tool": name, "ok": false, "error": e }),
                        }
                    }
                };
                if let Some(id) = id {
                    env["id"] = id;
                }
                env
            }
        };
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    Ok(())
}

fn analyze(mut a: Args, progress: bool) -> Result<Value> {
    let input = a.positional("file to analyze")?;
    let jsonl = a.switch(&["--jsonl"]);
    let list = |v: Option<String>| v.map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect::<Vec<_>>());
    let num = |name: &str, v: Option<String>| -> Result<Option<f64>> {
        v.map(|s| s.parse::<f64>().map_err(|_| Error::invalid_arg(format!("{name} must be a number, got '{s}'")))).transpose()
    };
    let mut args = json!({ "input": input });
    if let Some(v) = list(a.flag(&["--analyzers", "-a"])?) {
        args["analyzers"] = json!(v);
    }
    if let Some(v) = list(a.flag(&["--sidecars"])?) {
        args["sidecars"] = json!(v);
    }
    if let Some(v) = a.flag(&["--level"])? {
        args["level"] = json!(v);
    }
    if let Some(v) = num("--digest-seconds", a.flag(&["--digest-seconds"])?)? {
        args["digest_seconds"] = json!(v);
    }
    if let Some(v) = num("--from", a.flag(&["--from", "--start"])?)? {
        args["from"] = json!(v);
    }
    if let Some(v) = num("--to", a.flag(&["--to", "--end"])?)? {
        args["to"] = json!(v);
    }
    if let Some(v) = list(a.flag(&["--streams"])?) {
        let ids = v.iter().map(|s| s.parse::<usize>().map_err(|_| Error::invalid_arg(format!("--streams takes stream numbers, got '{s}'")))).collect::<Result<Vec<_>>>()?;
        args["streams"] = json!(ids);
    }
    if let Some(v) = num("--max", a.flag(&["--max"])?)? {
        args["max_observations"] = json!(v as usize);
    }
    if let Some(v) = a.flag(&["--thumbnails"])? {
        args["thumbnail_dir"] = json!(v);
    }
    if let Some(v) = whole_flag(&mut a, "--inline-thumbnails")? {
        args["inline_thumbnails"] = json!(v);
    }
    if let Some(v) = num("--thumbnail-seconds", a.flag(&["--thumbnail-seconds"])?)? {
        args["thumbnail_seconds"] = json!(v);
    }
    if let Some(v) = whole_flag(&mut a, "--thumbnail-width")? {
        args["thumbnail_width"] = json!(v);
    }
    if let Some(v) = a.flag(&["--hwaccel"])? {
        args["hwaccel"] = json!(v);
    }
    if a.switch(&["--keyframes-only"]) {
        args["keyframes_only"] = json!(true);
    }
    if let Some(extra) = a.rest.first() {
        return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
    }
    let report = |done: f64, total: Option<f64>, message: &str| eprintln!("{}", json!({ "event": "progress", "done": done, "total": total, "message": message }));
    let ctx = ironav_engine::Ctx { progress: progress.then_some(&report as &(dyn Fn(f64, Option<f64>, &str) + Sync)), cancel: None };
    if !jsonl {
        let tool = if args.get("thumbnail_dir").is_some() { "analyze_thumbnails" } else { "analyze" };
        return ironav_engine::call_tool_with(tool, &args, &ctx);
    }
    let job: ironav_engine::AnalyzeJob = serde_json::from_value(args).map_err(|e| Error::invalid_arg(format!("invalid arguments: {e}")))?;
    let mut out = std::io::stdout().lock();
    let mut result = ironav_engine::analyze(&job, &ctx, &mut |o| {
        let _ = writeln!(out, "{}", serde_json::to_string(o).unwrap_or_default());
        let _ = out.flush();
    })?;
    // the observations went out one per line; the closing envelope says how many
    if let Some(obj) = result.as_object_mut() {
        obj.remove("observations");
    }
    Ok(result)
}

fn num_flag(a: &mut Args, name: &str) -> Result<Option<f64>> {
    a.flag(&[name])?.map(|s| s.parse::<f64>().map_err(|_| Error::invalid_arg(format!("{name} must be a number, got '{s}'")))).transpose()
}

fn whole_flag(a: &mut Args, name: &str) -> Result<Option<u64>> {
    a.flag(&[name])?.map(|s| s.parse::<u64>().map_err(|_| Error::invalid_arg(format!("{name} must be a whole number, got '{s}'")))).transpose()
}

fn progress_ctx<'a>(progress: bool, report: &'a (dyn Fn(f64, Option<f64>, &str) + Sync)) -> ironav_engine::Ctx<'a> {
    ironav_engine::Ctx { progress: progress.then_some(report), cancel: None }
}

fn chunk(mut a: Args, progress: bool) -> Result<Value> {
    let input = a.positional("file to chunk")?;
    let mut args = json!({ "input": input });
    if let Some(v) = a.flag(&["--mode"])? {
        args["mode"] = json!(v);
    }
    for (flag, key) in [("--seconds", "seconds"), ("--min-seconds", "min_seconds"), ("--max-seconds", "max_seconds"), ("--from", "from"), ("--to", "to")] {
        if let Some(v) = num_flag(&mut a, flag)? {
            args[key] = json!(v);
        }
    }
    for (flag, key) in [("--limit", "limit"), ("--budget-tokens", "budget_tokens"), ("--thumbnail-width", "thumbnail_width")] {
        if let Some(v) = whole_flag(&mut a, flag)? {
            args[key] = json!(v);
        }
    }
    for (flag, key) in [("--cursor", "cursor"), ("--hwaccel", "hwaccel")] {
        if let Some(v) = a.flag(&[flag])? {
            args[key] = json!(v);
        }
    }
    for (flag, key) in [("--include", "include"), ("--sidecars", "sidecars")] {
        if let Some(v) = a.flag(&[flag])? {
            args[key] = json!(v.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).collect::<Vec<_>>());
        }
    }
    if let Some(extra) = a.rest.first() {
        return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
    }
    let report = |done: f64, total: Option<f64>, message: &str| eprintln!("{}", json!({ "event": "progress", "done": done, "total": total, "message": message }));
    call_tool_with("chunk", &args, &progress_ctx(progress, &report))
}

fn chunk_media(mut a: Args, progress: bool) -> Result<Value> {
    let input = a.positional("file")?;
    let mut args = json!({ "input": input });
    if let Some(v) = a.flag(&["--id"])? {
        args["id"] = json!(v);
    }
    for (flag, key) in [("--t", "t"), ("--t-end", "t_end"), ("--audio-seconds", "audio_seconds")] {
        if let Some(v) = num_flag(&mut a, flag)? {
            args[key] = json!(v);
        }
    }
    for (flag, key) in [("--frames", "frames"), ("--max-side", "max_side"), ("--max-bytes", "max_bytes")] {
        if let Some(v) = whole_flag(&mut a, flag)? {
            args[key] = json!(v);
        }
    }
    for (flag, key) in [("--format", "format"), ("--hwaccel", "hwaccel")] {
        if let Some(v) = a.flag(&[flag])? {
            args[key] = json!(v);
        }
    }
    for (flag, key) in [("--audio", "audio"), ("--clip", "clip")] {
        if a.switch(&[flag]) {
            args[key] = json!(true);
        }
    }
    if a.switch(&["--codecmem"]) {
        let mut options = json!({});
        for (flag, key) in [("--sample-fps", "sample_fps"), ("--quality-db", "quality_db")] {
            if let Some(v) = num_flag(&mut a, flag)? {
                options[key] = json!(v);
            }
        }
        for (flag, key) in [("--tubelets-per-window", "tubelets_per_window"), ("--max-tubelets", "max_tubelets")] {
            if let Some(v) = whole_flag(&mut a, flag)? {
                options[key] = json!(v);
            }
        }
        if let Some(name) = a.flag(&["--codecmem-sidecar"])? {
            options["sidecar"] = json!(name);
        }
        if a.switch(&["--codecmem-metadata-only"]) {
            options["include_images"] = json!(false);
        }
        args["codecmem"] = options;
    }
    if let Some(extra) = a.rest.first() {
        return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
    }
    let report = |done: f64, total: Option<f64>, message: &str| eprintln!("{}", json!({ "event": "progress", "done": done, "total": total, "message": message }));
    call_tool_with("chunk_media", &args, &progress_ctx(progress, &report))
}

fn watch(mut a: Args) -> Result<Value> {
    let source = a.positional("source to watch")?;
    let num = |name: &str, v: Option<String>| -> Result<Option<f64>> {
        v.map(|s| s.parse::<f64>().map_err(|_| Error::invalid_arg(format!("{name} must be a number, got '{s}'")))).transpose()
    };
    let mut args = json!({ "source": source });
    if let Some(v) = a.flag(&["--analyzers", "-a"])? {
        args["analyzers"] = json!(v.split(',').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>());
    }
    if let Some(v) = a.flag(&["--sidecars"])? {
        args["sidecars"] = json!(v.split(',').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>());
    }
    for (flag, key) in [("--level", "level"), ("--format", "format"), ("--pace", "pace"), ("--hwaccel", "hwaccel"), ("--record", "record"), ("--publish", "publish")] {
        if let Some(v) = a.flag(&[flag])? {
            args[key] = json!(v);
        }
    }
    if let Some(v) = a.flag(&["--keep-segments"])? {
        args["keep_segments"] = json!(v.parse::<usize>().map_err(|_| Error::invalid_arg(format!("--keep-segments must be a whole number, got '{v}'")))?);
    }
    if a.switch(&["-y", "--overwrite"]) {
        args["overwrite"] = json!(true);
    }
    if a.switch(&["--keyframes-only"]) {
        args["keyframes_only"] = json!(true);
    }
    if let Some(out) = a.flag(&["--transcode"])? {
        let mut t = json!({ "output": out });
        for (flag, key) in [("--width", "width"), ("--qp", "qp"), ("--vbitrate", "bitrate_kbps")] {
            if let Some(v) = a.flag(&[flag])? {
                t[key] = json!(v.parse::<u32>().map_err(|_| Error::invalid_arg(format!("{flag} must be a whole number, got '{v}'")))?);
            }
        }
        if args.get("overwrite").is_some() {
            t["overwrite"] = json!(true);
        }
        args["transcode"] = t;
    }
    for (flag, key) in [("--digest-seconds", "digest_seconds"), ("--fps", "fps"), ("--retain", "retain_seconds"), ("--segment-seconds", "segment_seconds")] {
        if let Some(v) = num(flag, a.flag(&[flag])?)? {
            args[key] = json!(v);
        }
    }
    // without --record, the segment options are the transcode's
    if args.get("record").is_none() && args.get("transcode").is_some() {
        for key in ["segment_seconds", "keep_segments"] {
            if let Some(v) = args.as_object_mut().and_then(|o| o.remove(key)) {
                args["transcode"][key] = v;
            }
        }
    }
    let duration = num("--duration", a.flag(&["--duration"])?)?;
    let commands = a.switch(&["--commands"]);
    if let Some(extra) = a.rest.first() {
        return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
    }
    let open: ironav_engine::live::OpenArgs = serde_json::from_value(args).map_err(|e| Error::invalid_arg(format!("invalid arguments: {e}")))?;
    let level = ironav_engine::analyze::Level::parse(&open.level).unwrap_or(ironav_engine::analyze::Level::Events);
    if commands && ironav_live::SourceUrl::parse(&open.source).is_ok_and(|u| u.scheme == "pipe") {
        return Err(Error::invalid_arg("--commands reads stdin, which is the source here").hint("send the media over tcp:// or udp:// instead"));
    }
    let s = ironav_engine::live::open(&open)?;
    let replies = commands.then(|| watch_commands(s.id.clone()));
    let t0 = std::time::Instant::now();
    let mut after = 0;
    let mut out = std::io::stdout().lock();
    let wait = std::time::Duration::from_millis(if commands { 100 } else { 250 });
    let mut closing = false;
    loop {
        let r = s.events(after, &[], level, 1000, wait);
        after = r["next_after"].as_u64().unwrap_or(after);
        for e in r["events"].as_array().into_iter().flatten() {
            let _ = writeln!(out, "{e}");
        }
        for (reply, close) in replies.iter().flat_map(|rx| rx.try_iter()) {
            let _ = writeln!(out, "{reply}");
            closing |= close;
        }
        let _ = out.flush();
        let done = matches!(r["state"].as_str(), Some("ended" | "failed" | "closed")) && !r["more"].as_bool().unwrap_or(false) && r["events"].as_array().is_none_or(|e| e.is_empty());
        if done || closing || duration.is_some_and(|d| t0.elapsed().as_secs_f64() >= d) {
            break;
        }
    }
    // answers to commands that were running when the source ended
    for (reply, _) in replies.iter().flat_map(|rx| rx.try_iter()) {
        let _ = writeln!(out, "{reply}");
    }
    let closed = ironav_engine::live::close(&s.id)?;
    if closed["state"] == "failed" {
        let e = &closed["error"];
        let code = ironav_core::ErrorCode::ALL.into_iter().find(|c| json!(c) == e["code"]).unwrap_or(ironav_core::ErrorCode::Internal);
        return Err(Error::new(code, e["message"].as_str().unwrap_or("the source failed")));
    }
    Ok(closed)
}

/// `watch --commands`: reads stdin on its own thread and answers each line by calling the
/// session's tool, so a slow one (configure waits for the session) does not hold up the
/// observations. Replies come back with whether the command was `close`.
fn watch_commands(session: String) -> std::sync::mpsc::Receiver<(Value, bool)> {
    use std::io::BufRead;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (reply, close) = watch_command(&session, line);
            if tx.send((reply, close)).is_err() || close {
                break;
            }
        }
    });
    rx
}

const WATCH_COMMANDS: [&str; 9] = ["status", "query", "configure", "snapshot", "keyframes", "chunks", "clip", "close", "help"];
const WATCH_LISTS: [&str; 4] = ["kinds", "add", "remove", "include"];

/// One command line: a JSON object with `cmd`, or the player's style, `query kinds=a,b max=5`.
/// A value is text for the text fields, a list (split at commas) for the list fields, and
/// otherwise JSON when it parses as JSON (numbers, true) or else text. Values have no spaces.
fn watch_command(session: &str, line: &str) -> (Value, bool) {
    let mut req = if line.starts_with('{') {
        match serde_json::from_str::<Value>(line) {
            Ok(v) if v.is_object() => v,
            _ => return (json!({ "reply": null, "ok": false, "error": Error::invalid_arg("not a JSON object").hint("send {\"cmd\":\"status\"} or a bare word such as status") }), false),
        }
    } else {
        let mut words = line.split_whitespace();
        let mut v = json!({ "cmd": words.next().unwrap_or_default() });
        for w in words {
            let Some((k, val)) = w.split_once('=').filter(|(k, _)| !matches!(*k, "cmd" | "id")) else {
                return (json!({ "reply": v["cmd"], "ok": false, "error": Error::invalid_arg(format!("'{w}' is not key=value")) }), false);
            };
            let text = matches!(k, "text" | "analyzer" | "output" | "format" | "level" | "record" | "mode");
            v[k] = match serde_json::from_str::<Value>(val) {
                _ if text => json!(val),
                Ok(j) if !WATCH_LISTS.contains(&k) || j.is_array() => j,
                _ => json!(val),
            };
        }
        v
    };
    // a single name for a list field, in either form
    for k in WATCH_LISTS {
        if let Some(s) = req[k].as_str() {
            req[k] = json!(s.split(',').filter(|s| !s.is_empty()).collect::<Vec<_>>());
        }
    }
    let id = req.as_object_mut().and_then(|o| o.remove("id"));
    let cmd = req.as_object_mut().and_then(|o| o.remove("cmd")).and_then(|c| c.as_str().map(str::to_string)).unwrap_or_default();
    let cmd = if matches!(cmd.as_str(), "quit" | "stop" | "exit") { "close".to_string() } else { cmd };
    let result = match cmd.as_str() {
        "help" => Ok(json!({ "commands": WATCH_COMMANDS, "example": "query kinds=speech_end newest_first=true max=1", "tools": "each runs the stream_<command> tool with this session; see `ironav tools`" })),
        // the main loop closes the session once the observations before it are out
        "close" => Ok(json!({ "closing": true })),
        c if WATCH_COMMANDS.contains(&c) => {
            req["session"] = json!(session);
            call_tool(&format!("stream_{c}"), &req)
        }
        c => Err(Error::invalid_arg(format!("unknown command '{c}'")).alternatives(WATCH_COMMANDS)),
    };
    let mut reply = match result {
        Ok(v) => json!({ "reply": cmd, "ok": true, "result": v }),
        Err(e) => json!({ "reply": cmd, "ok": false, "error": e }),
    };
    if let Some(id) = id {
        reply["id"] = id;
    }
    (reply, cmd == "close")
}

fn run_job(v: Value, progress: bool) -> Result<Value> {
    if !progress {
        return call_tool("run", &v);
    }
    let job: Job = serde_json::from_value(v).map_err(|e| Error::invalid_arg(format!("invalid job: {e}")))?;
    let report = ironav_engine::run(&job, &mut |p| eprintln!("{}", json!({ "event": "progress", "progress": p })))?;
    Ok(serde_json::to_value(report)?)
}

/// Run the sibling `ironav-gui` program and wait for its window to close. It is a separate
/// executable so that this one does not load the graphics stack on every call.
fn native_gui(args: Vec<String>) -> Result<()> {
    let name = if cfg!(windows) { "ironav-gui.exe" } else { "ironav-gui" };
    let exe = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join(name))).filter(|p| p.exists());
    let Some(exe) = exe else {
        return Err(Error::new(ironav_core::ErrorCode::UnsupportedFormat, "the native GUI program (ironav-gui) is not installed next to ironav")
            .hint("install with default features (`cargo install ironav` or `cargo build --release`), or use `ironav tui` / `ironav gui --web`"));
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(args);
    let status = cmd.status().map_err(|e| Error::new(ironav_core::ErrorCode::Io, format!("could not start ironav-gui: {e}")))?;
    if status.success() { Ok(()) } else { exit(status.code().unwrap_or(1)) }
}

fn main() {
    cli();
    exit(0);
}

/// Streams `v` as JSON plus a trailing newline directly to a buffered stdout handle.
fn write_json(v: &Value, pretty: bool) {
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let _ = if pretty { serde_json::to_writer_pretty(&mut out, v) } else { serde_json::to_writer(&mut out, v) };
    let _ = out.write_all(b"\n");
    let _ = out.flush();
}

/// Ends this run's telemetry, then exits with `code`.
fn exit(code: i32) -> ! {
    ironav_engine::telemetry::finish(code);
    std::process::exit(code)
}

fn cli() {
    let mut rest: Vec<String> = std::env::args().skip(1).collect();
    let mut take = |name: &str| match rest.iter().position(|a| a == name) {
        Some(i) => {
            rest.remove(i);
            true
        }
        None => false,
    };
    let compact = take("--compact");
    let pretty = take("--pretty") || (!compact && std::io::stdout().is_terminal());
    let progress = take("--progress");
    // FIPS mode must be up before any TLS connection; if IronCrypto's self-tests fail, stop here
    if let Err(e) = ironav_live::fips::activate() {
        println!("{}", serde_json::to_string(&json!({ "ok": false, "error": e })).unwrap_or_default());
        exit(e.code.exit_code());
    }
    // usage telemetry (docs/TELEMETRY.md), named by the subcommand when it is one of ours; not for
    // `telemetry` itself, which reports and changes it
    let command = rest.first().map(String::as_str).unwrap_or("help");
    if command != "telemetry" {
        let ours = matches!(
            command,
            "help"
                | "version"
                | "capabilities"
                | "call"
                | "devices"
                | "onvif"
                | "probe"
                | "convert"
                | "analyze"
                | "chunk"
                | "chunk-media"
                | "watch"
                | "plan"
                | "run"
                | "hw"
                | "ontology"
                | "tools"
                | "mcp"
                | "tui"
                | "play"
                | "gui"
        );
        ironav_engine::telemetry::start(if ours { command } else { "other" });
    }

    // Support `ironav call <tool> --help|-h` (tool-specific schema) and `ironav <subcommand> --help|-h` everywhere without side effects.
    if rest.len() >= 2 && rest[1..].iter().any(|a| a == "--help" || a == "-h") {
        if rest[0] == "call" && rest.len() >= 3 && !rest[1].starts_with('-') {
            let name = &rest[1];
            if let Some(t) = tools().iter().find(|t| t.name == name) {
                let envelope = json!({
                    "ok": true,
                    "result": {
                        "command": format!("call {}", t.name),
                        "usage": format!("ironav call {} '[JSON]'  (or '@args.json', '-' for stdin, or omit for {{}})", t.name),
                        "name": t.name,
                        "description": t.description,
                        "cli": t.cli,
                        "read_only": t.read_only,
                        "destructive": !t.read_only && t.destructive(),
                        "open_world": t.open_world(),
                        "annotations": {
                            "readOnlyHint": t.read_only,
                            "destructiveHint": !t.read_only && t.destructive(),
                            "idempotentHint": t.read_only,
                            "openWorldHint": t.open_world()
                        },
                        "input_schema": t.input_schema
                    }
                });
                let text = if pretty { serde_json::to_string_pretty(&envelope) } else { serde_json::to_string(&envelope) };
                println!("{}", text.unwrap_or_default());
                return;
            }
        }
        if let Some(h) = command_help(&rest[0]) {
            let envelope = json!({ "ok": true, "result": h });
            let text = if pretty { serde_json::to_string_pretty(&envelope) } else { serde_json::to_string(&envelope) };
            println!("{}", text.unwrap_or_default());
            return;
        }
    }

    match rest.first().map(String::as_str) {
        Some("call") if rest[1..].iter().any(|s| s == "--batch" || s == "--jsonl") => {
            let mut a = Args { rest: rest.split_off(1) };
            let _ = a.switch(&["--batch", "--jsonl"]);
            let result = (|| -> Result<()> {
                let attach = a.switch(&["--attach"]);
                let mcp_file = a.flag(&["--mcp-file"])?;
                if let Some(extra) = a.rest.first() {
                    return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
                }
                let client = mcp::attach_client(attach, mcp_file.as_deref())?;
                call_batch(progress, client.as_ref())
            })();
            if let Err(e) = result {
                println!("{}", serde_json::to_string(&json!({ "ok": false, "error": e })).unwrap_or_default());
                exit(e.code.exit_code());
            }
            ironav_engine::sidecar::shutdown_codecmem_workers();
            return;
        }
        Some("mcp") => {
            let mut a = Args { rest: rest.split_off(1) };
            let attach = a.switch(&["--attach"]);
            let print_cfg = a.switch(&["--print-config", "--config"]);
            if print_cfg {
                let res = (|| -> Result<Value> {
                    let mcp_file = a.flag(&["--mcp-file"])?;
                    if let Some(extra) = a.rest.first() {
                        return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
                    }
                    mcp::print_config(attach, mcp_file.as_deref())
                })();
                let (envelope, code) = match res {
                    Ok(v) => (json!({ "ok": true, "result": v }), 0),
                    Err(e) => (json!({ "ok": false, "error": e }), e.code.exit_code()),
                };
                let text = if pretty { serde_json::to_string_pretty(&envelope) } else { serde_json::to_string(&envelope) };
                println!("{}", text.unwrap_or_default());
                exit(code);
            }
            let result = (|| -> Result<()> {
                let mcp_file = a.flag(&["--mcp-file"])?;
                if let Some(extra) = a.rest.first() {
                    return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
                }
                mcp::serve(attach, mcp_file.as_deref())
            })();
            if let Err(e) = result {
                eprintln!("{}", serde_json::to_string(&e).unwrap_or_default());
                exit(e.code.exit_code());
            }
            return;
        }
        Some("tui") => {
            let mut a = Args { rest: rest.split_off(1) };
            if let Err(e) = tui::parse(&mut a).and_then(tui::run) {
                println!("{}", serde_json::to_string(&json!({ "ok": false, "error": e })).unwrap_or_default());
                exit(e.code.exit_code());
            }
            return;
        }
        Some("play") => {
            let mut a = Args { rest: rest.split_off(1) };
            if let Err(e) = play::parse(&mut a).and_then(play::run) {
                println!("{}", serde_json::to_string(&json!({ "ok": false, "error": e })).unwrap_or_default());
                exit(e.code.exit_code());
            }
            return;
        }
        Some("gui") => {
            let mut a = Args { rest: rest.split_off(1) };
            let result = (|| -> Result<()> {
                if a.switch(&["--web"]) {
                    let port = a.flag(&["--port"])?.map(|p| p.parse::<u16>()).transpose().map_err(|_| Error::invalid_arg("--port must be 0-65535"))?;
                    let open_browser = !a.switch(&["--no-open"]);
                    let agent_view = a.switch(&["--agent", "--agent-view"]);
                    let initial_job = a.flag(&["--job"])?;
                    if let Some(bad) = a.rest.iter().find(|s| s.starts_with('-')) {
                        return Err(Error::invalid_arg(format!("unknown option '{bad}'")).hint("run `ironav gui --help` for usage"));
                    }
                    let initial_file = if a.rest.is_empty() { None } else { Some(a.rest.remove(0)) };
                    if let Some(extra) = a.rest.first() {
                        return Err(Error::invalid_arg(format!("unexpected argument '{extra}'")));
                    }
                    ironav_engine::audit::set_caller(ironav_engine::audit::Caller::WebUi);
                    return ironav_webui::serve(ironav_webui::Options {
                        port: port.unwrap_or(0),
                        open_browser,
                        initial_file,
                        initial_job,
                        agent_view,
                    });
                }
                native_gui(a.rest)
            })();
            if let Err(e) = result {
                println!("{}", serde_json::to_string(&json!({ "ok": false, "error": e })).unwrap_or_default());
                exit(e.code.exit_code());
            }
            return;
        }
        _ => {}
    }

    if rest.len() == 1 && matches!(rest[0].as_str(), "version" | "--version" | "-V") {
        const VER: &str = env!("CARGO_PKG_VERSION");
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        if pretty {
            let _ = write!(out, "{{\n  \"ok\": true,\n  \"result\": {{\n    \"name\": \"ironav\",\n    \"version\": \"{VER}\"\n  }}\n}}\n");
        } else {
            let _ = writeln!(out, "{{\"ok\":true,\"result\":{{\"name\":\"ironav\",\"version\":\"{VER}\"}}}}");
        }
        let _ = out.flush();
        exit(0);
    }

    let (envelope, code) = match dispatch(Args { rest }, progress) {
        Ok(v) => (json!({ "ok": true, "result": v }), 0),
        Err(e) => (json!({ "ok": false, "error": e }), e.code.exit_code()),
    };
    write_json(&envelope, pretty);
    ironav_engine::sidecar::shutdown_codecmem_workers();
    exit(code);
}

#[cfg(test)]
mod tests {
    /// The CLI binary is linked with /DELAYLOAD (see build.rs). A DLL imported through
    /// two import libraries ends up with a partial delay-import table, and the first
    /// call to a missing function crashes the process instead of failing a test. This
    /// runs std's Winsock start-up, a name lookup, a bind and a connect inside the
    /// same binary, so a broken table shows up here.
    #[test]
    fn socket_calls_work_in_the_cli_binary() {
        use std::net::{TcpListener, TcpStream, ToSocketAddrs};
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let resolved: Vec<_> = ("localhost", addr.port()).to_socket_addrs().expect("resolve").collect();
        assert!(!resolved.is_empty());
        let stream = TcpStream::connect(addr).expect("connect");
        stream.set_nodelay(true).expect("setsockopt");
        let (_peer, _) = listener.accept().expect("accept");
    }
}
