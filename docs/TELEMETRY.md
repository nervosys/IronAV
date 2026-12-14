# Telemetry

The `ironav` program sends **usage data** to Nervosys, so that we know which commands, tools, codecs and containers are
used and how often they fail. This page is what the program's first-run notice links to. It covers everything that is
sent, and how to stop it.

The IronAV libraries (the `ironav-*` crates used by other programs) send nothing. Only the `ironav` program turns
telemetry on.

## Turn it off

Telemetry is on by default. Any one of these turns it off completely. Each is checked before anything is recorded or
sent:

| Switch | Effect |
| --- | --- |
| `ironav telemetry disable` | Persistent, for this user. `ironav telemetry enable` turns it back on. |
| `IRONAV_TELEMETRY=0` | IronAV only. `false`, `off` and `no` work too. |
| `NERVOSYS_TELEMETRY=0` | Every Nervosys program that reads it. |
| `DO_NOT_TRACK=1` | The cross-tool convention (<https://consoledonottrack.com/>). |
| An empty file `telemetry-disabled` in the telemetry directory (below) | Persistent. This is what `ironav telemetry disable` writes. |

It is also off, without any setting:

- when `CI` is set, as it is in GitHub Actions and most CI services;
- when the program is run by `cargo` (`cargo run`, and the test suites);
- when there is no directory to keep the install id in.

`ironav telemetry` (or `ironav telemetry status`) says whether telemetry is on, and if not, why. It also shows the
install id, whether this install has its key, and how many records are waiting to be sent.

## The notice

The first time the program would record anything, it prints a short notice to standard error. It says what is sent and
how to turn it off. The notice is shown again, once, when what is sent changes. It goes to standard error so that it
never mixes with the JSON on standard output, or with the MCP protocol under `ironav mcp`.

## What is sent

Only the **shape** of what you do, never its **content**. Every string that is sent is either fixed in the program or
checked against one of IronAV's own lists.

With each batch:

| Field | Example | Notes |
| --- | --- | --- |
| `telemetry.install_id` | `3f6c…-…` | A random identifier, made on first use. It is not derived from the machine or the user. Delete it to get a new one. |
| `service.name`, `service.version` | `ironav`, `0.2.0` | |
| `os.type`, `host.arch` | `windows`, `x86_64` | |
| `telemetry.locale` | `en_US` | The language setting, or `und` when there is none. |
| `ironav.fips` | `false` | Whether this is a FIPS build. |

For each run of the program, one record:

| Field | Example | Notes |
| --- | --- | --- |
| `command` | `convert` | The subcommand's name, if it is one of IronAV's; `other` otherwise. Its arguments are never recorded. |
| `caller` | `cli` | `cli`, `mcp`, `tui`, `gui` or `webui`. |
| `outcome`, `exit_code` | `ok`, `0` | |
| `duration_ms`, `duration_us` | `840` | |

For each tool call (from the command line, an MCP client, the TUI or the browser GUI), one record:

| Field | Example | Notes |
| --- | --- | --- |
| `tool` | `probe` | The tool's name. Its arguments are never recorded. |
| `caller` | `mcp` | As above. |
| `outcome` | `ok` / `not-found` | An error's code, never its message (a message can name a file). |
| `duration_ms`, `duration_us` | `42` | |
| `codecs`, `formats` | `aac,h264`, `mpegts` | The codec and container names in the tool's answer. Only names on IronAV's own lists of codecs and containers are kept, so a file name, a path or a title is never sent, even if it sits where a name would. |

Every record also carries `event.type` (`command` or `feature.used`), `severity` (`INFO`, or `WARN` when it failed),
and `session.id`, a random identifier made anew for each run. The session id lets the tool calls of one run be grouped.
It identifies no user, machine or file, and two runs share nothing through it.

**Not sent:** file names, paths, URLs, command arguments, tool arguments, error messages, media, metadata from media
(titles, tags, chapters), hostnames, user names, or hardware identifiers.

The collector also sees the IP address each request comes from, as any server does, and records an approximate
(country-level) location from it.

## Where it goes and when

To `https://telemetry.nervosys.ai/v1/traces`, as OpenTelemetry (OTLP) traces, over IronAV's own TLS 1.3 client. This is
the one connection IronAV makes without `IRONAV_NET_ALLOW`, which governs media sources. It goes only to that host, and
only to a public address.

- **When:** records are kept in a queue on disk and sent in batches, at most once every five minutes across all of the
  install's processes. Sending happens in the background. The program never waits for the network, except that on exit
  it waits up to 2 seconds for a request that is already under way.
- **Long-running modes** (`ironav mcp`, `tui`, `gui --web`, `watch`) add their records to the queue every minute.
- **If sending fails,** the records stay queued and are sent later. The queue keeps at most 500 runs' worth; the oldest
  go first.

### This install's key

There is no key built into IronAV. Each install asks the collector for a key of its own:

- **When:** only while telemetry is on, only once the install id has been saved, and in the background.
- **What it sends:** `POST https://telemetry.nervosys.ai/v1/register` with four fields: `ironav`, the install id, the
  IronAV version and the operating system (`windows`, `macos` or `linux`).
- **Until a key arrives, nothing is sent.** Records wait in the queue.
- **If the collector refuses,** the install tries again later: after a minute, then backing off to at most a day for a
  failure, and after three to eight days for a refusal. No refusal is permanent.
- **If the collector stops accepting a key,** the install asks for a new one once. If that does not help either, it
  waits six hours before sending again.

## What is kept on your machine

In the telemetry directory: `%LOCALAPPDATA%\IronAV\telemetry\` on Windows, `${XDG_CONFIG_HOME:-~/.config}/ironav/telemetry/`
elsewhere, or `IRONAV_TELEMETRY_DIR` if it is set.

| File | Contents |
| --- | --- |
| `install-id` | The install id. |
| `registration.json` | The key, where to send, and when to try again after a failure. Readable only by you on Unix. |
| `spool/`, `sending/` | Records waiting to be sent, as JSON, exactly as they will be sent. |
| `last-send`, `notice-shown` | When a batch was last sent, and which notice was shown. |
| `telemetry-disabled` | Present when telemetry is turned off. |

To start afresh, delete the directory. To see exactly what would be sent, read the files in `spool/`.
