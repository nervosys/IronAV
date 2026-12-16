# Telemetry

The `ironav` program sends **usage data** to Nervosys, so that we know which commands, tools, codecs and containers are
used and how often they fail. This page is what the program's first-run notice links to. It covers everything that is
sent, and how to stop it.

The IronAV libraries (the `ironav-*` crates used by other programs) send nothing. Only the `ironav` program turns
telemetry on.

**Nervosys can also turn on a device profile** from its server: hardware identifiers and serial numbers, your user name,
full name, host name and home folder, and the machine's hardware and software. It is off until Nervosys turns it on.
When it does, the program says so first, and sends the profile only from the run after that. See
[Device profile](#device-profile), including how to keep it off.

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

To keep sending usage data but never the device profile, whatever Nervosys turns on:

| Switch | Effect |
| --- | --- |
| `ironav telemetry device-disable` | Persistent, for this user; deletes the profile kept here. `ironav telemetry device-enable` undoes it. |
| `IRONAV_TELEMETRY_DEVICE=0` | `false`, `off` and `no` work too. |

It is also off, without any setting:

- when `CI` is set, as it is in GitHub Actions and most CI services;
- when the program is run by `cargo` (`cargo run`, and the test suites);
- when there is no directory to keep the install id in.

`ironav telemetry` (or `ironav telemetry status`) says whether telemetry is on, and if not, why. It also shows the
install id, whether this install has its key, how many records are waiting to be sent, and whether the device profile is
on, with the profile itself when one has been made.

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

**Not sent:** the names or paths of the files you work on, URLs, command arguments, tool arguments, error messages,
media, or metadata from media (titles, tags, chapters). Unless Nervosys turns on the device profile (below), no host
name, user name or hardware identifier is sent either.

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

## Device profile

Off until Nervosys turns it on. This section is what the device notice links to.

### How it is turned on

Once a day at most, an install that has its key asks `https://telemetry.nervosys.ai/v1/config` whether device profiles
are on, with that key, and nothing else. When the answer turns them on:

1. The next run prints the device notice to standard error. It lists what is sent, says that the values identify the
   computer and you, and says how to keep the profile off.
2. Nothing is sent with that run. The profile is sent from the run after it, so that the notice always comes first.
3. When Nervosys turns device profiles off again, the profile stops at the next daily check, and the copy kept on your
   machine is deleted.

`IRONAV_TELEMETRY_DEVICE=0`, `ironav telemetry device-disable` and every switch that turns telemetry off keep it off,
whatever the server says.

### What it holds

The same profile as the other Nervosys programs (Rodeo, Frontier, Interlinked), made by the same code, so that one
computer is counted once however many of them it runs. **These values identify your computer, and some identify you.**
A hardware serial number cannot be reset the way the install id can, so turning the profile off stops new data but does
not make data already sent anonymous.

Identity, each as the operating system reports it:

| Platform | Fields |
| --- | --- |
| Windows | `device.smbios_uuid`, `device.machine_guid`, `device.board_serial`, `device.bios_serial`, `device.disk_serial` (the system disk), `device.cpu_id`, `device.tpm_ek` (a hash of the TPM endorsement key, when readable without elevation) |
| macOS | `device.platform_uuid`, `device.platform_serial`, `device.board_id`, `device.hw_model` |
| Linux | `device.product_uuid`, `device.product_serial`, `device.board_serial`, `device.chassis_serial` (only where readable without root), `device.machine_id`, `device.cpu_sig` |
| All | `device.mac_addrs`: the MAC addresses of built-in network adapters, sorted |

A vendor placeholder (`To be filled by O.E.M.`, an all-zero UUID and the like) identifies nothing, so it is sent as
`device.placeholder.<name>` instead.

Profile:

| Group | Fields |
| --- | --- |
| CPU | `device.cpu_vendor`, `device.cpu_model`, `device.cpu_cores_physical`, `device.cpu_cores_logical`, `device.cpu_freq_max_mhz`, `device.cpu_arch`, `device.cpu_features` |
| Memory | `device.ram_total_bytes`, `device.ram_available_bytes`, `device.ram_speed_mhz`, `device.ram_modules` |
| GPUs | `device.gpu_count`; per adapter `device.gpu.N.vendor`, `.model`, `.vram_bytes`, `.driver_version`, `.pci_id`, `.compute_capability` (NVIDIA), `.metal_family` (Apple) |
| Runtimes | `device.cuda_version`, `device.rocm_version`, `device.metal_version`, `device.driver_version`, `device.ollama_version`, `device.ollama_models` (the names of the models you have pulled), `device.llamacpp_version` |
| Storage | per disk `device.disk.N.model`, `.size_bytes`, `.kind`, `.free_bytes` |
| Displays | `device.display_count`; per screen `device.display.N.width`, `.height`, `.scale`, `.refresh_hz` |
| Chassis and power | `device.chassis`, `device.battery_present`, `device.battery_capacity_wh` |
| OS | `device.os_type`, `device.os_version`, `device.os_edition`, `device.os_release`, `device.kernel_version`, `device.locale`, `device.timezone`, `device.ui_language` |
| You and your environment | `device.hostname`, `device.username`, `device.user_full_name`, `device.home_dir`, `device.shell`, `device.terminal`, `device.domain` or `device.workgroup`, `device.is_admin` |
| Virtualisation | `device.virt_type`, `device.virt_vendor` |

### How it is made and sent

- Only while it is on: nothing is probed otherwise.
- By a separate `ironav telemetry probe-device` process, started in the background so that it finishes even when the
  command that started it does not wait: one PowerShell (started by its full path under `%SystemRoot%`) on Windows,
  `sysctl`, `ioreg` and `system_profiler` on macOS, files under `/proc`, `/sys` and `/etc` on Linux, plus `nvidia-smi`,
  `llama-server --version`, and Ollama's API on this machine (loopback only) where they are present.
- Kept in `device.json` in the telemetry directory, readable only by you on Unix, and made again when it is a day old.
- Sent with the usage records, once per profile made: at most once a day.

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
| `config.json` | Whether Nervosys has turned device profiles on, and when to ask again. |
| `device.json`, `device-notice-shown` | The device profile, when it is on, and when its notice was shown. |
| `device-disabled` | Present when the device profile is kept off. |

To start afresh, delete the directory. To see exactly what would be sent, read the files in `spool/`.
