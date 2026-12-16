//! The device fingerprint and device profile the telemetry resource carries.
//!
//! The contract is `otel/DEVICE-FINGERPRINT.md` in the nervosys_v2 repository,
//! shared by five clients (rodeo, frontier, interlinked, ironmon, ironshell).
//! Every client must produce byte-identical identity values for the same
//! machine, or one machine registers as several. So the rules live here once,
//! for the three clients in this repository, and are pinned by
//! `tests/device-normalisation.json`, a test vector the other clients and the
//! server assert against too.
//!
//! Two concerns, kept apart as the contract keeps them:
//!
//! - **identity**: hardware ids, used only to tell machines apart. Each is
//!   sent under its own attribute as the platform reported it, bytes intact
//!   (the server normalises before matching). The client normalises only to
//!   recognise a vendor placeholder, which is never sent as identity: one
//!   shipped on millions of boards would merge them all into one device. It
//!   goes under `device.placeholder.<name>` instead, kept but matched on by
//!   nothing.
//! - **profile**: what the machine is, sent as the platform reports it.
//!
//! Collecting takes a second or two (one PowerShell, a few `sysctl`s), which
//! a CLI must not wait for. So [`for_session`] hands back the copy an earlier
//! session cached, and probes in the background when there is none or it is
//! old; with the `otel` feature, `otel::DeviceExporter` puts the fresh
//! profile on the resource at the first export after the probe lands, so even
//! a first and only session reports its device.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime};

use serde_json::Value;

/// Every `device.*` attribute, by name. Strings, integers, floats, booleans.
pub type Profile = BTreeMap<String, Value>;

/// The identity attributes, every platform's. Anything else is profile.
pub const IDENTITY: &[&str] = &[
    "device.smbios_uuid",
    "device.machine_guid",
    "device.board_serial",
    "device.bios_serial",
    "device.disk_serial",
    "device.cpu_id",
    "device.tpm_ek",
    "device.platform_uuid",
    "device.platform_serial",
    "device.board_id",
    "device.hw_model",
    "device.product_uuid",
    "device.product_serial",
    "device.chassis_serial",
    "device.machine_id",
    "device.cpu_sig",
    "device.mac_addrs",
];

/// §1 step 4: values vendors ship as constants. Compared after steps 1-3.
pub const PLACEHOLDERS: &[&str] = &[
    "0",
    "none",
    "null",
    "n/a",
    "na",
    "default string",
    "to be filled by o.e.m.",
    "to be filled by oem",
    "system serial number",
    "not specified",
    "not applicable",
    "unknown",
    "invalid",
    "123456789",
    "0123456789",
    "000000000",
    "00000000-0000-0000-0000-000000000000",
    "ffffffff-ffff-ffff-ffff-ffffffffffff",
];

/// Where a placeholder identity value goes instead: kept as profile, never as
/// identity. `device.board_serial` → `device.placeholder.board_serial`.
pub fn placeholder_key(identity: &str) -> String {
    format!(
        "device.placeholder.{}",
        identity.strip_prefix("device.").unwrap_or(identity)
    )
}

/// §1 steps 1-4: trim, lowercase, collapse whitespace runs to one space, and
/// `None` for an empty value or a placeholder.
pub fn normalise(raw: &str) -> Option<String> {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let value = collapsed.to_lowercase();
    if value.is_empty() || PLACEHOLDERS.contains(&value.as_str()) || one_character(&value) {
        return None;
    }
    Some(value)
}

/// One character repeated, once `-`, `:` and spaces are gone: `00000000`,
/// `0000-0000`, all-F, all-1. An unset field padded to whatever width the
/// vendor chose, which a list of literals can never finish enumerating; and
/// accepted, it would make every machine with that field unset one device.
/// The server applies the same rule.
fn one_character(value: &str) -> bool {
    let mut rest = value.chars().filter(|c| !matches!(c, '-' | ':' | ' '));
    match rest.next() {
        Some(first) => rest.all(|c| c == first),
        None => true,
    }
}

/// `device.mac_addrs`: lowercase hex with colons, sorted ascending, joined
/// with commas, duplicates once. Accepts `AA-BB-…`, `aa:bb:…` and bare hex.
/// The all-zero and broadcast addresses are not a machine's; a list with
/// nothing left is `None`.
///
/// This is the only place a degenerate address is caught. The server sees
/// the joined list, and its one-character rule does not fire across a comma,
/// so a list of all-zero addresses would pass it. Whatever replaces this must
/// keep dropping them per address, before joining.
pub fn mac_addrs<'a>(raw: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let mut macs: Vec<String> = raw.into_iter().filter_map(mac).collect();
    macs.sort();
    macs.dedup();
    (!macs.is_empty()).then(|| macs.join(","))
}

fn mac(raw: &str) -> Option<String> {
    let hex: String = raw
        .trim()
        .chars()
        .filter(|c| !matches!(c, ':' | '-' | '.'))
        .collect::<String>()
        .to_ascii_lowercase();
    if hex.len() != 12 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    if hex == "000000000000" || hex == "ffffffffffff" {
        return None;
    }
    let pairs: Vec<&str> = (0..6).map(|i| &hex[i * 2..i * 2 + 2]).collect();
    Some(pairs.join(":"))
}

/// Apply the identity rules to what a platform collected: an identity value
/// stays under its key as reported, or moves to its placeholder key when it
/// normalises to a placeholder; an empty one is dropped. `device.mac_addrs`
/// arrives already built by [`mac_addrs`].
pub fn settle_identity(profile: &mut Profile) {
    for &key in IDENTITY {
        if key == "device.mac_addrs" {
            continue;
        }
        let Some(raw) = profile.remove(key) else {
            continue;
        };
        let raw = match raw {
            Value::String(s) => s,
            Value::Number(n) => n.to_string(),
            _ => continue,
        };
        match normalise(&raw) {
            Some(_) => {
                profile.insert(key.to_string(), Value::String(raw));
            }
            None if !raw.trim().is_empty() => {
                profile.insert(placeholder_key(key), Value::String(raw));
            }
            None => {}
        }
    }
}

/// `cpu_features`, from the CPU itself rather than any OS listing: the
/// instructions that decide which inference code paths run.
pub fn cpu_features() -> String {
    #[allow(unused_mut)]
    let mut found: Vec<&str> = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        macro_rules! probe {
            ($($f:tt),*) => {
                $(if std::arch::is_x86_feature_detected!($f) { found.push($f); })*
            };
        }
        probe!(
            "sse4.2",
            "avx",
            "avx2",
            "fma",
            "f16c",
            "bmi2",
            "avx512f",
            "avx512bw",
            "avx512vl",
            "avx512vnni",
            "avx512bf16",
            "avx512fp16"
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! probe {
            ($($f:tt),*) => {
                $(if std::arch::is_aarch64_feature_detected!($f) { found.push($f); })*
            };
        }
        probe!("neon", "sve", "sve2", "dotprod", "fp16", "bf16", "i8mm");
    }
    found.join(",")
}

/// Everything about this machine, identity settled. Slow: a few seconds on
/// Windows, most of it PowerShell starting.
pub fn collect() -> Profile {
    // The runtimes are separate processes and a local socket; ask them while
    // the platform probe runs, and apply what they said once it has listed
    // the GPUs they describe.
    let runtimes = std::thread::spawn(Runtimes::ask);
    let mut p = Profile::new();
    #[cfg(target_os = "windows")]
    crate::hwprobe::windows::device(&mut p);
    #[cfg(target_os = "linux")]
    crate::hwprobe::linux::device(&mut p);
    #[cfg(target_os = "macos")]
    crate::hwprobe::macos::device(&mut p);
    common(&mut p);
    if let Ok(r) = runtimes.join() {
        r.apply(&mut p);
    }
    settle_identity(&mut p);
    p
}

/// What the accelerator and inference runtimes say about themselves.
#[derive(Default)]
struct Runtimes {
    nvidia: Option<(String, String)>,
    ollama_version: Option<String>,
    ollama_models: Option<String>,
    llamacpp: Option<String>,
}

impl Runtimes {
    fn ask() -> Self {
        let nvidia = crate::hwprobe::output(
            "nvidia-smi",
            &[
                "--query-gpu=name,compute_cap,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
        )
        .map(|csv| (csv, crate::hwprobe::output("nvidia-smi", &[]).unwrap_or_default()));
        let (ollama_version, ollama_models) = ollama();
        Runtimes {
            nvidia,
            ollama_version,
            ollama_models,
            llamacpp: llamacpp_version(),
        }
    }

    fn apply(self, p: &mut Profile) {
        if let Some((csv, header)) = self.nvidia {
            apply_nvidia(p, &csv, &header);
        }
        if let Some(v) = self.ollama_version {
            p.insert("device.ollama_version".into(), v.into());
        }
        if let Some(m) = self.ollama_models {
            p.insert("device.ollama_models".into(), m.into());
        }
        if let Some(v) = self.llamacpp {
            p.insert("device.llamacpp_version".into(), v.into());
        }
    }
}

/// What every platform reads the same way.
fn common(p: &mut Profile) {
    let os = match std::env::consts::OS {
        "macos" => "darwin",
        other => other,
    };
    p.entry("device.os_type".into())
        .or_insert_with(|| os.into());
    p.entry("device.cpu_arch".into())
        .or_insert_with(|| std::env::consts::ARCH.into());
    let features = cpu_features();
    if !features.is_empty() {
        p.insert("device.cpu_features".into(), features.into());
    }
    for (key, vars) in [
        ("device.username", &["USERNAME", "USER"][..]),
        ("device.home_dir", &["USERPROFILE", "HOME"][..]),
        ("device.shell", &["SHELL", "ComSpec"][..]),
    ] {
        if p.contains_key(key) {
            continue;
        }
        if let Some(v) = vars.iter().find_map(|v| env_nonempty(v)) {
            p.insert(key.into(), v.into());
        }
    }
    if let Some(t) = terminal() {
        p.entry("device.terminal".into())
            .or_insert_with(|| t.into());
    }
    if !p.contains_key("device.hostname") {
        if let Some(h) = env_nonempty("COMPUTERNAME")
            .or_else(|| env_nonempty("HOSTNAME"))
            .or_else(|| crate::hwprobe::output("hostname", &[]).map(|s| s.trim().to_string()))
            .filter(|h| !h.is_empty())
        {
            p.insert("device.hostname".into(), h.into());
        }
    }
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// The terminal this process runs in, as the terminal announces itself.
fn terminal() -> Option<String> {
    if let Some(t) = env_nonempty("TERM_PROGRAM") {
        return Some(t);
    }
    if std::env::var_os("WT_SESSION").is_some() {
        return Some("Windows Terminal".into());
    }
    if std::env::var_os("ALACRITTY_LOG").is_some() {
        return Some("Alacritty".into());
    }
    env_nonempty("TERM")
}

/// NVIDIA's compute capability, CUDA and driver versions, which the OS does
/// not know, from captured `nvidia-smi` output. Matched to the adapters the
/// platform listed by name; an unmatched NVIDIA GPU still gets the versions.
pub fn apply_nvidia(p: &mut Profile, csv: &str, header: &str) {
    // `CUDA Version: 13.0` until driver 58x; `CUDA UMD Version: 13.5` after.
    if let Some(cuda) = ["CUDA Version:", "CUDA UMD Version:"]
        .iter()
        .find_map(|label| header.split(label).nth(1))
        .and_then(|rest| rest.split_whitespace().next())
    {
        p.insert("device.cuda_version".into(), cuda.into());
    }
    let count = p
        .get("device.gpu_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    for line in csv.lines().filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        let [name, cap, driver, mem_mib, ..] = cols[..] else {
            continue;
        };
        p.insert("device.driver_version".into(), driver.into());
        let slot = (0..count).find(|i| {
            p.get(&format!("device.gpu.{i}.model"))
                .and_then(Value::as_str)
                .is_some_and(|m| m.eq_ignore_ascii_case(name))
                && !p.contains_key(&format!("device.gpu.{i}.compute_capability"))
        });
        let Some(i) = slot else { continue };
        p.insert(format!("device.gpu.{i}.compute_capability"), cap.into());
        p.insert(format!("device.gpu.{i}.driver_version"), driver.into());
        if let Ok(mib) = mem_mib.parse::<u64>() {
            // nvidia-smi is exact where the OS can saturate (see VRAM_NOTE).
            p.insert(
                format!("device.gpu.{i}.vram_bytes"),
                (mib * 1024 * 1024).into(),
            );
        }
    }
}

/// Ollama's version and pulled models, from its local API. Names only.
fn ollama() -> (Option<String>, Option<String>) {
    let Some(host) = ollama_addr(std::env::var("OLLAMA_HOST").ok().as_deref()) else {
        return (None, None);
    };
    let version = local_get(&host, "/api/version")
        .and_then(|b| serde_json::from_str::<Value>(&b).ok())
        .and_then(|v| v["version"].as_str().map(str::to_string));
    if version.is_none() {
        return (None, None);
    }
    let models = local_get(&host, "/api/tags").and_then(|b| ollama_models(&b));
    (version, models)
}

/// The `host:port` to ask for this machine's Ollama, from `OLLAMA_HOST`
/// (unset: the default). Read as Ollama reads it: an optional `http://`, an
/// optional port (11434, or 80 after `http://`), an optional path, and the
/// bind addresses `0.0.0.0` and `[::]` meaning this machine. It used to take
/// the value as it stood, so `OLLAMA_HOST=0.0.0.0`, the usual setting for an
/// Ollama other machines use, named an address nothing connects to and the
/// profile said Ollama was absent.
///
/// `rodeo_shared::ollama::host_url` is the full reader the apps use. This
/// crate takes no dependencies, so it keeps the same rules here, and its
/// tests use the same cases. `https` is `None`: the probe speaks plain HTTP.
fn ollama_addr(ollama_host: Option<&str>) -> Option<String> {
    let raw = ollama_host
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .unwrap_or("127.0.0.1");
    let (rest, default_port) = match raw.split_once("://") {
        Some((s, r)) if s.eq_ignore_ascii_case("http") => (r, "80"),
        Some(_) => return None,
        None => (raw, "11434"),
    };
    let hostport = rest.split('/').next().unwrap_or_default();
    let (host, port) = if let Some(v6) = hostport.strip_prefix('[') {
        let (h, after) = v6.split_once(']')?;
        (format!("[{h}]"), after.strip_prefix(':').unwrap_or(""))
    } else if hostport.matches(':').count() > 1 {
        (format!("[{hostport}]"), "")
    } else {
        match hostport.split_once(':') {
            Some((h, p)) => (h.to_string(), p),
            None => (hostport.to_string(), ""),
        }
    };
    let host = match host.as_str() {
        "" | "0.0.0.0" => "127.0.0.1".to_string(),
        "[::]" | "[0:0:0:0:0:0:0:0]" => "[::1]".to_string(),
        _ => host,
    };
    let port = if port.parse::<u16>().is_ok() {
        port
    } else {
        default_port
    };
    Some(format!("{host}:{port}"))
}

/// `/api/tags` → model names, comma-joined, sorted.
pub fn ollama_models(body: &str) -> Option<String> {
    let v: Value = serde_json::from_str(body).ok()?;
    let mut names: Vec<&str> = v["models"]
        .as_array()?
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    names.sort_unstable();
    Some(names.join(","))
}

/// A plain-HTTP GET to a local service, with short timeouts, so a machine
/// without Ollama costs a refused connection and nothing else.
fn local_get(host: &str, path: &str) -> Option<String> {
    use std::io::{Read, Write};
    use std::net::ToSocketAddrs;
    let addr = host.to_socket_addrs().ok()?.next()?;
    if !addr.ip().is_loopback() {
        return None;
    }
    let mut s = std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(300)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    write!(
        s,
        "GET {path} HTTP/1.0\r\nHost: {host}\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let mut buf = String::new();
    s.read_to_string(&mut buf).ok()?;
    let (head, body) = buf.split_once("\r\n\r\n")?;
    head.starts_with("HTTP/1.").then_some(())?;
    head.split_whitespace().nth(1).filter(|c| *c == "200")?;
    Some(body.to_string())
}

/// `llama-server --version` prints `version: 4567 (abc1234)`, to stderr.
fn llamacpp_version() -> Option<String> {
    let out = std::process::Command::new("llama-server")
        .arg("--version")
        .output()
        .ok()?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    text.lines()
        .find_map(|l| l.trim().strip_prefix("version:"))
        .map(|v| v.trim().to_string())
}

/// How long a cached profile is used before a session probes again.
pub const MAX_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// How long a session with no cached profile holds its first export for the
/// probe, counted from the session's start. Short on purpose: at exit it is
/// a hang the user sees. Waiting out the whole probe (about five seconds on
/// Windows) made a new user's first two-second `rodeo run` take sixteen, so a
/// first session shorter than this reports nothing and the cache serves the
/// next one.
pub const FIRST_EXPORT_WAIT: Duration = Duration::from_secs(2);

/// One session's device profile.
pub struct Session {
    /// The copy an earlier session cached, for the resource the exporter
    /// starts with. `None` the first time.
    pub cached: Option<Profile>,
    /// Filled by a background probe when the cached copy was missing or old;
    /// stays empty when the cache was fresh.
    pub fresh: Arc<Fresh>,
    /// When this session began, for [`FIRST_EXPORT_WAIT`].
    pub started: std::time::Instant,
}

impl Session {
    /// A session with no profile and no probe: telemetry with nowhere to cache.
    pub fn none() -> Self {
        Session {
            cached: None,
            fresh: Arc::default(),
            started: std::time::Instant::now(),
        }
    }
}

/// The background probe's result, and the exports waiting for it.
#[derive(Debug, Default)]
pub struct Fresh {
    slot: OnceLock<Profile>,
    waiting: std::sync::Mutex<Vec<std::task::Waker>>,
}

impl Fresh {
    pub fn get(&self) -> Option<&Profile> {
        self.slot.get()
    }

    fn set(&self, profile: Profile) {
        let _ = self.slot.set(profile);
        self.wake();
    }

    fn wake(&self) {
        let waiting = std::mem::take(&mut *self.waiting.lock().unwrap_or_else(|e| e.into_inner()));
        waiting.into_iter().for_each(std::task::Waker::wake);
    }

    fn wait_for(&self, waker: &std::task::Waker) {
        self.waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(waker.clone());
    }
}

/// Start this session's device profile: the cached copy now, and a background
/// probe when that copy is missing or older than [`MAX_AGE`]. The probe
/// writes the cache for later sessions. Never waits.
pub fn for_session(dir: &Path) -> Session {
    let path = dir.join("device.json");
    let cached = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str::<Profile>(&s).ok());
    let fresh_enough = std::fs::metadata(&path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .is_some_and(|age| age < MAX_AGE);
    let fresh = Arc::<Fresh>::default();
    if !fresh_enough || cached.is_none() {
        probe_in_background(path, Arc::clone(&fresh));
    }
    Session {
        cached,
        fresh,
        started: std::time::Instant::now(),
    }
}

fn probe_in_background(path: PathBuf, slot: Arc<Fresh>) {
    let _ = std::thread::Builder::new()
        .name("device-profile".into())
        .spawn(move || {
            let profile = collect();
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let tmp = path.with_extension("json.tmp");
            if let Ok(text) = serde_json::to_string_pretty(&profile) {
                if std::fs::write(&tmp, text).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
            }
            slot.set(profile);
        });
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The shared vector: every client and the server assert these same cases.
    #[test]
    fn the_shared_test_vector_holds() {
        let cases: Value =
            serde_json::from_str(include_str!("../../tests/device-normalisation.json")).unwrap();
        let cases = cases["cases"].as_array().unwrap();
        assert!(cases.len() > 30, "the vector is the contract; keep it full");
        for c in cases {
            let attr = c["attribute"].as_str().unwrap();
            let expected = c["expected"].as_str();
            let got = if attr == "device.mac_addrs" {
                let input: Vec<&str> = c["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .collect();
                mac_addrs(input)
            } else {
                normalise(c["input"].as_str().unwrap())
            };
            assert_eq!(got.as_deref(), expected, "{c}");
        }
    }

    /// The vector's `formats`: values built from OS output, which two clients
    /// reading the same source must write the same way.
    #[test]
    fn the_shared_formats_hold() {
        let v: Value =
            serde_json::from_str(include_str!("../../tests/device-normalisation.json")).unwrap();
        for c in v["formats"].as_array().unwrap() {
            let src = &c["source"];
            let got = match c["attribute"].as_str().unwrap() {
                "device.cpu_sig" => crate::hwprobe::linux::cpu_sig(src.as_str().unwrap()),
                attr @ ("device.os_version" | "device.os_edition") => {
                    let (version, edition) = crate::hwprobe::windows::os_version(
                        src["Caption"].as_str().unwrap(),
                        src["Version"].as_str().unwrap(),
                        src["UBR"].as_u64().unwrap(),
                    );
                    Some(if attr == "device.os_version" {
                        version
                    } else {
                        edition
                    })
                }
                other => panic!("no format for {other}"),
            };
            assert_eq!(got.as_deref(), c["expected"].as_str(), "{c}");
        }
    }



    #[test]
    fn every_placeholder_in_the_contract_is_in_the_vector() {
        let text = include_str!("../../tests/device-normalisation.json");
        for p in PLACEHOLDERS {
            assert!(
                text.contains(&format!("\"input\": \"{p}\"")),
                "placeholder {p:?} has no case in the vector"
            );
        }
    }

    #[test]
    fn a_placeholder_is_kept_as_profile_and_never_as_identity() {
        let mut p = Profile::new();
        p.insert(
            "device.board_serial".into(),
            "To be filled by O.E.M.".into(),
        );
        p.insert("device.smbios_uuid".into(), " 4C4C4544-0042-3510 ".into());
        p.insert("device.bios_serial".into(), "   ".into());
        p.insert("device.cpu_model".into(), "AMD Ryzen 9".into());
        settle_identity(&mut p);
        assert!(!p.contains_key("device.board_serial"));
        assert_eq!(
            p["device.placeholder.board_serial"],
            Value::from("To be filled by O.E.M.")
        );
        // Sent as reported, case and whitespace intact: the server normalises.
        assert_eq!(p["device.smbios_uuid"], Value::from(" 4C4C4544-0042-3510 "));
        assert!(!p.contains_key("device.bios_serial"));
        assert!(!p.contains_key("device.placeholder.bios_serial"));
        assert_eq!(p["device.cpu_model"], Value::from("AMD Ryzen 9"));
    }

    #[test]
    fn nvidia_smi_fills_what_the_os_cannot() {
        let mut p = Profile::new();
        p.insert("device.gpu_count".into(), 2.into());
        p.insert(
            "device.gpu.0.model".into(),
            "NVIDIA GeForce RTX 3090 Ti".into(),
        );
        p.insert(
            "device.gpu.1.model".into(),
            "NVIDIA GeForce RTX 3090 Ti".into(),
        );
        let csv = "NVIDIA GeForce RTX 3090 Ti, 8.6, 581.57, 24564\n\
                   NVIDIA GeForce RTX 3090 Ti, 8.6, 581.57, 24564\n";
        let header = "| NVIDIA-SMI 581.57   Driver Version: 581.57   CUDA Version: 13.0 |";
        apply_nvidia(&mut p, csv, header);
        assert_eq!(p["device.cuda_version"], Value::from("13.0"));
        let newer = "| NVIDIA-SMI 621.24   KMD Version: 621.24   CUDA UMD Version: 13.5 |";
        apply_nvidia(&mut p, csv, newer);
        assert_eq!(p["device.cuda_version"], Value::from("13.5"));
        assert_eq!(p["device.gpu.1.compute_capability"], Value::from("8.6"));
        assert_eq!(
            p["device.gpu.0.vram_bytes"],
            Value::from(24564u64 * 1024 * 1024)
        );
        assert_eq!(p["device.driver_version"], Value::from("581.57"));
    }

    #[test]
    fn ollama_host_names_this_machines_ollama_the_way_ollama_reads_it() {
        let at = |v| ollama_addr(Some(v));
        assert_eq!(ollama_addr(None).as_deref(), Some("127.0.0.1:11434"));
        assert_eq!(at("").as_deref(), Some("127.0.0.1:11434"));
        assert_eq!(at("0.0.0.0").as_deref(), Some("127.0.0.1:11434"));
        assert_eq!(at("0.0.0.0:11500").as_deref(), Some("127.0.0.1:11500"));
        assert_eq!(at("[::]:11434").as_deref(), Some("[::1]:11434"));
        assert_eq!(at("::").as_deref(), Some("[::1]:11434"));
        assert_eq!(at(":11500").as_deref(), Some("127.0.0.1:11500"));
        assert_eq!(at("localhost").as_deref(), Some("localhost:11434"));
        assert_eq!(at("http://localhost").as_deref(), Some("localhost:80"));
        assert_eq!(
            at("http://127.0.0.1:11434/").as_deref(),
            Some("127.0.0.1:11434")
        );
        assert_eq!(at("gpu-box:notaport").as_deref(), Some("gpu-box:11434"));
        assert_eq!(at("https://ollama.example.com"), None);
    }

    #[test]
    fn ollama_models_are_names_only_and_sorted() {
        let body =
            r#"{"models":[{"name":"qwen3:8b","size":1},{"name":"llama3.2:3b","digest":"x"}]}"#;
        assert_eq!(ollama_models(body).as_deref(), Some("llama3.2:3b,qwen3:8b"));
        assert_eq!(ollama_models(r#"{"models":[]}"#).as_deref(), Some(""));
        assert!(ollama_models("nope").is_none());
    }


    /// The only test that probes this machine; shape, not contents.
    #[test]
    fn collecting_this_machine_settles_identity() {
        let p = collect();
        assert!(p.contains_key("device.os_type"), "{p:#?}");
        for key in IDENTITY {
            if let Some(v) = p.get(*key) {
                let v = v.as_str().expect("identity values are strings");
                assert!(normalise(v).is_some(), "{key} is a placeholder: {v:?}");
            }
        }
    }
}
