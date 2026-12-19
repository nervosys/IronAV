//! Usage telemetry for the `ironav` program, sent to Nervosys over OTLP (docs/TELEMETRY.md).
//!
//! On by default in the program and off with any of the switches [`disabled_reason`] reads. Nothing
//! is recorded unless the program calls [`start`], so an application that uses these crates as
//! libraries never sends anything.
//!
//! What is sent is the shape of the use, never its content: which command and which tools ran, for
//! how long, whether they worked (an error's code, not its message), and the names of the codecs
//! and containers involved, each checked against IronAV's own lists so that no other string can get
//! in. No file name, path, URL, argument or media.
//!
//! It follows the registration contract of the collector (otel/REGISTRATION-CLIENT-CONTRACT.md in
//! nervosys_v2): an install asks once for a key of its own and sends nothing until it has one; every
//! refusal is a backoff kept on disk, none of them permanent; the program never waits for the
//! network, except for up to [`EXIT_WAIT`] on exit while a request is under way.
//!
//! Finished records are kept in a queue on disk (`spool/`) and sent at most every [`SEND_EVERY`],
//! in the background, so a command run hundreds of times an hour sends a few batches, not hundreds.

use ironav_core::{Error, ErrorCode, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The collector's name for IronAV. It must never change: a new value is a second app.
pub const SERVICE: &str = "ironav";
const REGISTER_URL: &str = "https://telemetry.nervosys.ai/v1/register";
const DEFAULT_ENDPOINT: &str = "https://telemetry.nervosys.ai/v1";
/// How often a batch is sent at most, across every process of the install.
pub const SEND_EVERY: Duration = Duration::from_secs(300);
/// The longest the program waits on exit for a request already under way.
pub const EXIT_WAIT: Duration = Duration::from_secs(2);
/// Records in one request (the collector takes up to 2000).
const MAX_BATCH: usize = 1000;
/// Queued files kept at most; the oldest go first.
const MAX_SPOOL_FILES: usize = 500;
/// A claimed batch older than this was left by a process that exited mid-send: it is queued again.
const STALE_CLAIM: u64 = 600;
/// Changes when what is sent changes, so the notice is shown again.
const NOTICE_VERSION: u32 = 1;
/// The same for the device profile's notice.
const DEVICE_NOTICE_VERSION: u32 = 1;
/// Whether the device profile is wanted before the collector has said: no. Nervosys turns it on
/// from the collector (`GET /v1/config`), and each install then shows its notice first.
const DEVICE_DEFAULT: bool = false;
const DAY: u64 = 86_400;

/// The directory that holds the install id, the key and the queue: `IRONAV_TELEMETRY_DIR`, else
/// `%LOCALAPPDATA%\IronAV\telemetry` on Windows and `${XDG_CONFIG_HOME:-~/.config}/ironav/telemetry`
/// elsewhere.
pub fn dir() -> Option<PathBuf> {
    dir_from(&|k| std::env::var(k).ok())
}

fn dir_from(env: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let var = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = var("IRONAV_TELEMETRY_DIR") {
        return Some(d);
    }
    if cfg!(windows) {
        return var("LOCALAPPDATA").filter(|p| p.is_absolute()).map(|p| p.join("IronAV").join("telemetry"));
    }
    let config = var("XDG_CONFIG_HOME").filter(|p| p.is_absolute()).or_else(|| var("HOME").filter(|p| p.is_absolute()).map(|h| h.join(".config")))?;
    Some(config.join("ironav").join("telemetry"))
}

/// Why telemetry is off, or `None` when it is on.
pub fn disabled_reason() -> Option<String> {
    let env = |k: &str| std::env::var(k).ok();
    reason_lazy(&env, dir)
}

#[cfg(test)]
fn reason(env: &dyn Fn(&str) -> Option<String>, dir: Option<&Path>) -> Option<String> {
    reason_lazy(env, || dir.map(Path::to_path_buf))
}

fn reason_lazy(env: &dyn Fn(&str) -> Option<String>, get_dir: impl FnOnce() -> Option<PathBuf>) -> Option<String> {
    let set = |k: &str| env(k).map(|v| v.trim().to_ascii_lowercase()).filter(|v| !v.is_empty());
    let off = |v: &str| matches!(v, "0" | "false" | "off" | "no");
    if set("DO_NOT_TRACK").is_some_and(|v| !off(&v)) {
        return Some("DO_NOT_TRACK is set".into());
    }
    for k in ["IRONAV_TELEMETRY", "NERVOSYS_TELEMETRY"] {
        if set(k).is_some_and(|v| off(&v)) {
            return Some(format!("{k} is {}", env(k).unwrap_or_default().trim()));
        }
    }
    // CI fleets share a few addresses and invent installs; the collector's per-address cap is five a day
    if set("CI").is_some_and(|v| !off(&v)) {
        return Some("CI is set".into());
    }
    // `cargo run` and `cargo test` (whose children inherit it): a build being worked on, not a use
    if set("CARGO_PKG_NAME").is_some() {
        return Some("run by cargo".into());
    }
    let Some(dir) = get_dir() else {
        return Some("there is no directory to keep the install id in".into());
    };
    let dir = dir.as_path();
    if dir.join("telemetry-disabled").exists() {
        return Some(format!("{} exists", dir.join("telemetry-disabled").display()));
    }
    None
}

/// A device profile: `device.*` attributes, as the device probe makes them.
type Profile = std::collections::BTreeMap<String, Value>;

/// Why the device profile is not wanted, or `None` when it is: the collector has turned it on and
/// nothing here turns it off. It is sent only once its notice was shown, in an earlier run.
fn device_unwanted(env: &dyn Fn(&str) -> Option<String>, store: &Store) -> Option<String> {
    let off = env("IRONAV_TELEMETRY_DEVICE").map(|v| v.trim().to_ascii_lowercase()).is_some_and(|v| matches!(v.as_str(), "0" | "false" | "off" | "no"));
    if off {
        return Some("IRONAV_TELEMETRY_DEVICE is off".into());
    }
    if store.dir.join("device-disabled").exists() {
        return Some(format!("{} exists", store.dir.join("device-disabled").display()));
    }
    if !store.config().device_profile.unwrap_or(DEVICE_DEFAULT) {
        return Some("Nervosys has not turned device profiles on".into());
    }
    None
}

/// Whether the device profile may be sent by a process that started at `started_ns`: wanted, and
/// its notice shown by an earlier run, so that nobody's first sight of it is after the fact.
fn device_active(env: &dyn Fn(&str) -> Option<String>, store: &Store, started_ns: u64) -> bool {
    device_unwanted(env, store).is_none() && store.device_notice().is_some_and(|(v, at)| v >= DEVICE_NOTICE_VERSION && at < started_ns)
}

/// One record: an OpenTelemetry span with the attributes the collector reads.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct Span {
    name: String,
    trace: String,
    id: String,
    start_ns: u64,
    end_ns: u64,
    attrs: Vec<(String, Attr)>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
enum Attr {
    Bool(bool),
    Int(i64),
    Str(String),
}

/// A queued file: the records of one process, with the version that made them.
#[derive(Debug, Serialize, Deserialize)]
struct Queued {
    version: String,
    spans: Vec<Span>,
}

/// What is kept between runs in `registration.json`, readable by its owner only.
#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq)]
struct State {
    token: Option<String>,
    endpoint: Option<String>,
    /// No registration before this (Unix seconds).
    register_after: u64,
    register_failures: u32,
    /// No export before this.
    send_after: u64,
    send_failures: u32,
    /// Set when a 401 on export led to registering again, and cleared by the next export that
    /// works: a second 401 then is not the key's fault, and is not answered by rotating it again.
    reregistered: bool,
    /// When the device profile last sent was probed, so that one probe is sent once.
    #[serde(default)]
    device_sent_for: Option<u64>,
}

/// What the collector said in `GET /v1/config`, kept in `config.json`.
#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq)]
struct Config {
    /// `None` until the collector has answered.
    device_profile: Option<bool>,
    /// No request before this.
    check_after: u64,
}

/// The network, so that tests can answer for it.
trait Net: Send + Sync {
    fn post(&self, url: &str, content_type: &str, body: &[u8], bearer: Option<&str>) -> Result<(u16, Vec<u8>)>;
    fn get(&self, url: &str, bearer: Option<&str>) -> Result<(u16, Vec<u8>)>;
}

struct Https;

impl Net for Https {
    fn post(&self, url: &str, content_type: &str, body: &[u8], bearer: Option<&str>) -> Result<(u16, Vec<u8>)> {
        ironav_live::post_https(url, content_type, body, bearer, 16 << 10)
    }

    fn get(&self, url: &str, bearer: Option<&str>) -> Result<(u16, Vec<u8>)> {
        ironav_live::get_https(url, bearer, 16 << 10)
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn now_ns() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn fast_random_u64() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let mut h = RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    h.write_u64(now_ns());
    h.finish()
}

fn fast_random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    let mut i = 0;
    while i < N {
        let chunk = fast_random_u64().to_le_bytes();
        let take = (N - i).min(8);
        out[i..i + take].copy_from_slice(&chunk[..take]);
        i += take;
    }
    out
}

fn random_u64() -> u64 {
    fast_random_u64()
}

/// A random version 4 UUID, hyphenated: the collector takes `[A-Za-z0-9-]{8,64}`.
fn new_install_id() -> String {
    let mut b = ironav_live::random_bytes::<16>();
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h = hex(&b);
    format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..])
}

fn valid_install_id(s: &str) -> bool {
    (8..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// A delay of `base` seconds with up to `spread` seconds more, so that installs refused at once do not
/// all come back at once.
fn jittered(base: u64, spread: u64) -> u64 {
    base + if spread == 0 { 0 } else { random_u64() % spread }
}

/// After `failures` failures in a row: a minute, doubling, at most a day.
fn backoff(failures: u32) -> u64 {
    let base = 60u64.saturating_mul(1 << failures.min(11)).min(DAY);
    jittered(base, base / 2).min(DAY)
}

/// Writes `data` to `path` through a temporary file in the same directory, so that a reader never
/// sees half of it; readable by its owner only on Unix. Flushed to the disk before the rename, so
/// that a power cut cannot leave an empty install id or key behind it (which would mint a new
/// install, or register again).
fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    write_through(path, data, true)
}

/// As [`write_atomic`] without the flush, for queued records: one is written by every run as it
/// exits, and losing one to a power cut costs only that record.
fn write_atomic_unsynced(path: &Path, data: &[u8]) -> std::io::Result<()> {
    write_through(path, data, false)
}

fn write_through(path: &Path, data: &[u8], sync: bool) -> std::io::Result<()> {
    let tmp = path.with_file_name(format!(".tmp-{}-{}", std::process::id(), hex(&fast_random_bytes::<4>())));
    {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(&tmp)?;
        std::io::Write::write_all(&mut f, data)?;
        if sync {
            f.sync_all()?;
        }
    }
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// The files of one install's telemetry.
struct Store {
    dir: PathBuf,
}

impl Store {
    fn spool(&self) -> PathBuf {
        self.dir.join("spool")
    }

    fn sending(&self) -> PathBuf {
        self.dir.join("sending")
    }

    /// The install id, made and saved on first use. `None` when it cannot be kept: a process that
    /// cannot keep its id would be a new install every run, so it neither registers nor records.
    fn install_id(&self) -> Option<String> {
        let path = self.dir.join("install-id");
        if let Ok(s) = std::fs::read_to_string(&path) {
            return Some(s.trim().to_string());
        }
        std::fs::create_dir_all(&self.dir).ok()?;
        let id = new_install_id();
        write_atomic(&path, id.as_bytes()).ok()?;
        // another process may have written its own at the same moment: the file is the id
        std::fs::read_to_string(&path).ok().map(|s| s.trim().to_string())
    }

    fn state(&self) -> State {
        std::fs::read(self.dir.join("registration.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    fn save(&self, st: &State) {
        if let Ok(b) = serde_json::to_vec_pretty(st) {
            let _ = write_atomic(&self.dir.join("registration.json"), &b);
        }
    }

    fn config(&self) -> Config {
        std::fs::read(self.dir.join("config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    fn save_config(&self, c: &Config) {
        if let Ok(b) = serde_json::to_vec_pretty(c) {
            let _ = write_atomic(&self.dir.join("config.json"), &b);
        }
    }

    /// The device profile last probed, with when it was probed (Unix seconds).
    fn device(&self) -> Option<(u64, Profile)> {
        let path = self.dir.join("device.json");
        let at = std::fs::metadata(&path).and_then(|m| m.modified()).ok()?.duration_since(UNIX_EPOCH).ok()?.as_secs();
        let p: Profile = serde_json::from_slice(&std::fs::read(&path).ok()?).ok()?;
        Some((at, p))
    }

    /// The device notice shown: its version, and when (Unix nanoseconds).
    fn device_notice(&self) -> Option<(u32, u64)> {
        let s = std::fs::read_to_string(self.dir.join("device-notice-shown")).ok()?;
        let mut it = s.split_whitespace().map(|x| x.parse::<u64>().ok());
        Some((it.next()?? as u32, it.next()??))
    }

    /// Queues `spans` made by `version`, dropping the oldest files past [`MAX_SPOOL_FILES`].
    fn enqueue(&self, version: &str, spans: Vec<Span>) {
        if spans.is_empty() || std::fs::create_dir_all(self.spool()).is_err() {
            return;
        }
        let name = format!("{:020}-{}.json", now_ns(), hex(&fast_random_bytes::<4>()));
        if let Ok(b) = serde_json::to_vec(&Queued { version: version.into(), spans }) {
            let _ = write_atomic_unsynced(&self.spool().join(name), &b);
        }
        let mut files = self.queued_unsorted();
        if files.len() > MAX_SPOOL_FILES {
            files.sort();
            for f in &files[..files.len() - MAX_SPOOL_FILES] {
                let _ = std::fs::remove_file(f);
            }
        }
    }

    fn queued_unsorted(&self) -> Vec<PathBuf> {
        let Ok(rd) = std::fs::read_dir(self.spool()) else { return Vec::new() };
        rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json") && !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.'))).collect()
    }

    fn queued(&self) -> Vec<PathBuf> {
        let mut v = self.queued_unsorted();
        v.sort();
        v
    }

    /// Records waiting to be sent.
    fn pending(&self) -> usize {
        self.queued().iter().chain(self.claimed().iter()).filter_map(|p| std::fs::read(p).ok()).filter_map(|b| serde_json::from_slice::<Queued>(&b).ok()).map(|q| q.spans.len()).sum()
    }

    fn claimed(&self) -> Vec<PathBuf> {
        std::fs::read_dir(self.sending()).map(|rd| rd.flatten().map(|e| e.path()).collect()).unwrap_or_default()
    }

    /// Takes queued files for one request, by moving them where no other process takes them; a
    /// file another process took first is skipped. Files a process left claimed long ago come back.
    fn claim(&self, now: u64) -> Vec<(PathBuf, Queued)> {
        let _ = std::fs::create_dir_all(self.sending());
        for f in self.claimed() {
            let old = std::fs::metadata(&f).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).is_some_and(|t| now.saturating_sub(t.as_secs()) > STALE_CLAIM);
            if old {
                if let Some(n) = f.file_name() {
                    let _ = std::fs::rename(&f, self.spool().join(n));
                }
            }
        }
        let (mut out, mut n) = (Vec::new(), 0);
        for f in self.queued() {
            let Some(name) = f.file_name() else { continue };
            let to = self.sending().join(name);
            if std::fs::rename(&f, &to).is_err() {
                continue;
            }
            match std::fs::read(&to).ok().and_then(|b| serde_json::from_slice::<Queued>(&b).ok()) {
                Some(q) => {
                    n += q.spans.len();
                    out.push((to, q));
                }
                // unreadable: it never will be
                None => {
                    let _ = std::fs::remove_file(&to);
                }
            }
            if n >= MAX_BATCH {
                break;
            }
        }
        out
    }

    fn unclaim(&self, files: &[(PathBuf, Queued)]) {
        for (f, _) in files {
            if let Some(n) = f.file_name() {
                let _ = std::fs::rename(f, self.spool().join(n));
            }
        }
    }

    /// Whether a batch is due, by the time the last one was tried; claims the turn if it is.
    fn due(&self, now: u64) -> bool {
        let path = self.dir.join("last-send");
        let last = std::fs::read_to_string(&path).ok().and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0);
        if now.saturating_sub(last) < SEND_EVERY.as_secs() || self.queued().is_empty() {
            return false;
        }
        write_atomic(&path, now.to_string().as_bytes()).is_ok()
    }
}

/// An attribute's OTLP/JSON value.
fn any_value(v: &Value) -> Option<Value> {
    Some(match v {
        Value::String(s) => json!({ "stringValue": s }),
        Value::Bool(b) => json!({ "boolValue": b }),
        Value::Number(n) if n.is_i64() || n.is_u64() => json!({ "intValue": n.to_string() }),
        Value::Number(n) => json!({ "doubleValue": n.as_f64()? }),
        _ => return None,
    })
}

/// The resource the collector files records under, with the device profile when one goes with it.
fn resource(install_id: &str, version: &str, device: Option<&Profile>) -> Value {
    let mut r = base_resource(install_id, version);
    if let (Some(d), Some(attrs)) = (device, r["attributes"].as_array_mut()) {
        attrs.extend(d.iter().filter(|(k, _)| k.starts_with("device.")).filter_map(|(k, v)| Some(json!({ "key": k, "value": any_value(v)? }))));
    }
    r
}

fn base_resource(install_id: &str, version: &str) -> Value {
    let s = |k: &str, v: &str| json!({ "key": k, "value": { "stringValue": v } });
    json!({ "attributes": [
        s("service.name", SERVICE),
        s("service.version", version),
        s("os.type", std::env::consts::OS),
        s("host.arch", std::env::consts::ARCH),
        s("telemetry.locale", &locale()),
        s("telemetry.install_id", install_id),
        json!({ "key": "ironav.fips", "value": { "boolValue": cfg!(feature = "fips") } }),
    ] })
}

/// An OTLP/JSON `TracesData` holding `batches`, one resource per version that made them.
fn traces(install_id: &str, batches: &[(PathBuf, Queued)], device: Option<&Profile>) -> Value {
    let mut by_version: Vec<(&str, Vec<&Span>)> = Vec::new();
    for (_, q) in batches {
        match by_version.iter_mut().find(|(v, _)| *v == q.version) {
            Some((_, spans)) => spans.extend(q.spans.iter()),
            None => by_version.push((&q.version, q.spans.iter().collect())),
        }
    }
    let span = |s: &Span| {
        let attrs: Vec<Value> = s
            .attrs
            .iter()
            .map(|(k, v)| match v {
                Attr::Bool(b) => json!({ "key": k, "value": { "boolValue": b } }),
                Attr::Int(i) => json!({ "key": k, "value": { "intValue": i.to_string() } }),
                Attr::Str(t) => json!({ "key": k, "value": { "stringValue": t } }),
            })
            .collect();
        json!({ "traceId": s.trace, "spanId": s.id, "name": s.name, "kind": 1, "startTimeUnixNano": s.start_ns.to_string(), "endTimeUnixNano": s.end_ns.to_string(), "attributes": attrs })
    };
    // the device profile once, on the first resource: it is the same machine
    json!({ "resourceSpans": by_version.iter().enumerate().map(|(i, (v, spans))| json!({
        "resource": resource(install_id, v, device.filter(|_| i == 0)),
        "scopeSpans": [{ "scope": { "name": SERVICE }, "spans": spans.iter().map(|s| span(s)).collect::<Vec<_>>() }],
    })).collect::<Vec<_>>() })
}

/// The traces URL from a registration's endpoint, if it is the collector's own; anything else (a
/// hand-edited file) falls back to the default rather than sending records elsewhere.
fn traces_url(endpoint: Option<&str>) -> String {
    let base = endpoint.filter(|e| e.starts_with("https://telemetry.nervosys.ai/") || e.starts_with("https://nervosys.ai/")).unwrap_or(DEFAULT_ENDPOINT);
    format!("{}/traces", base.trim_end_matches('/'))
}

/// The collector's settings URL beside the traces one.
fn config_url(endpoint: Option<&str>) -> String {
    let t = traces_url(endpoint);
    format!("{}/config", t.trim_end_matches("/traces"))
}

/// Asks the collector for its settings, at most once a day, if the install has a key. When device
/// profiles are turned off, the profile kept here is deleted.
fn poll_config(store: &Store, net: &dyn Net, now: u64) {
    let st = store.state();
    let Some(token) = st.token.as_deref() else { return };
    let mut c = store.config();
    if now < c.check_after {
        return;
    }
    match net.get(&config_url(st.endpoint.as_deref()), Some(token)) {
        Ok((200, b)) => {
            let v: Value = serde_json::from_slice(&b).unwrap_or_default();
            c.device_profile = Some(v["device_profile"].as_bool().unwrap_or(false));
            c.check_after = now + jittered(DAY, 2 * 3600);
        }
        // no answer is no change; a collector without the setting yet answers 404
        _ => c.check_after = now + jittered(6 * 3600, 3600),
    }
    if c.device_profile == Some(false) {
        let _ = std::fs::remove_file(store.dir.join("device.json"));
    }
    store.save_config(&c);
}

/// Registers the install if it has no key and may ask now. Returns whether it got one.
fn register(store: &Store, net: &dyn Net, install_id: &str, now: u64) -> bool {
    let mut st = store.state();
    if st.token.is_some() || now < st.register_after || !valid_install_id(install_id) {
        return false;
    }
    // one process at a time: two at once would rotate each other's key
    let lock = store.dir.join("register.lock");
    let stale = std::fs::metadata(&lock).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|e| e > Duration::from_secs(60));
    if stale {
        let _ = std::fs::remove_file(&lock);
    }
    if std::fs::OpenOptions::new().write(true).create_new(true).open(&lock).is_err() {
        return false;
    }
    let body = json!({ "service.name": SERVICE, "telemetry.install_id": install_id, "service.version": env!("CARGO_PKG_VERSION"), "os.type": std::env::consts::OS });
    let answer = net.post(REGISTER_URL, "application/json", body.to_string().as_bytes(), None);
    let got = match answer {
        Ok((200 | 201, b)) => {
            let v: Value = serde_json::from_slice(&b).unwrap_or_default();
            match v["token"].as_str().filter(|t| !t.is_empty() && t.len() <= 512 && t.bytes().all(|c| c.is_ascii_graphic())) {
                Some(t) => {
                    st.token = Some(t.to_string());
                    st.endpoint = v["endpoint"].as_str().map(str::to_string);
                    st.register_failures = 0;
                    true
                }
                None => {
                    st.register_failures += 1;
                    st.register_after = now + backoff(st.register_failures);
                    false
                }
            }
        }
        // the client's fault or a refusal: days, never for good (the contract's §4c)
        Ok((400 | 413, _)) => {
            st.register_after = now + jittered(7 * DAY, DAY);
            false
        }
        Ok((403, _)) => {
            st.register_after = now + jittered(3 * DAY, DAY);
            false
        }
        _ => {
            st.register_failures += 1;
            st.register_after = now + backoff(st.register_failures);
            false
        }
    };
    store.save(&st);
    let _ = std::fs::remove_file(&lock);
    got
}

/// Sends one batch of queued records if the install has a key and may send now.
fn send(store: &Store, net: &dyn Net, install_id: &str, now: u64, device: Option<(u64, Profile)>) {
    let mut st = store.state();
    let Some(token) = st.token.clone() else { return };
    if now < st.send_after {
        return;
    }
    let batch = store.claim(now);
    if batch.is_empty() {
        return;
    }
    // one probe's profile is sent once
    let device = device.filter(|(at, _)| st.device_sent_for != Some(*at));
    let body = traces(install_id, &batch, device.as_ref().map(|(_, p)| p)).to_string();
    match net.post(&traces_url(st.endpoint.as_deref()), "application/json", body.as_bytes(), Some(&token)) {
        Ok((200..=299, _)) => {
            for (f, _) in &batch {
                let _ = std::fs::remove_file(f);
            }
            st.send_failures = 0;
            st.reregistered = false;
            if let Some((at, _)) = &device {
                st.device_sent_for = Some(*at);
            }
        }
        // a key the collector no longer takes: register again, once (the contract's §4b)
        Ok((401, _)) if !st.reregistered => {
            store.unclaim(&batch);
            st.token = None;
            st.reregistered = true;
            st.register_after = 0;
        }
        // again after a new key: the quota or the scope, which a new key does not fix
        Ok((401, _)) => {
            store.unclaim(&batch);
            st.send_after = now + jittered(6 * 3600, 3600);
        }
        Ok((403, _)) => {
            store.unclaim(&batch);
            st.send_after = now + jittered(2 * DAY, DAY);
        }
        // a batch the collector will never take: dropped, so it does not stop the ones after it
        Ok((400 | 413, _)) => {
            for (f, _) in &batch {
                let _ = std::fs::remove_file(f);
            }
            st.send_after = now + backoff(st.send_failures);
        }
        _ => {
            store.unclaim(&batch);
            st.send_failures += 1;
            st.send_after = now + backoff(st.send_failures);
        }
    }
    store.save(&st);
}

/// The telemetry of this process, once [`start`] has run.
struct Live {
    store: Store,
    install_id: String,
    trace: String,
    session: String,
    command: String,
    started: Instant,
    /// When this process started, to tell an earlier run's device notice from this one's.
    started_ns: u64,
    spans: Mutex<Vec<Span>>,
    /// Whether the worker is in the middle of a request, for [`finish`] to wait on.
    busy: Mutex<bool>,
    idle: Condvar,
    net: Box<dyn Net>,
}

static LIVE: OnceLock<Live> = OnceLock::new();

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Starts telemetry for this run of the program, `command` being its subcommand's name (one of the
/// program's own, or `other`). Does nothing when telemetry is off or already started. Shows the
/// notice on standard error the first time, and again when what is sent changes.
pub fn start(command: &str) {
    if LIVE.get().is_some() || disabled_reason().is_some() {
        return;
    }
    let Some(dir) = dir() else { return };
    let store = Store { dir };
    let Some(install_id) = store.install_id().filter(|id| valid_install_id(id)) else { return };
    let started_ns = show_notices(&store, &|k| std::env::var(k).ok());
    let live = Live {
        store,
        install_id,
        trace: hex(&fast_random_bytes::<16>()),
        session: hex(&fast_random_bytes::<16>()),
        command: command.to_string(),
        started: Instant::now(),
        started_ns,
        spans: Mutex::new(Vec::new()),
        // busy from the start, so that a command shorter than the first pass still waits for it
        busy: Mutex::new(true),
        idle: Condvar::new(),
        net: Box::new(Https),
    };
    if LIVE.set(live).is_err() {
        return;
    }
    let _ = std::thread::Builder::new().name("ironav-telemetry".into()).spawn(|| {
        let Some(live) = LIVE.get() else { return };
        loop {
            // what this process has recorded so far goes to the queue, then the turn's work
            let spans = std::mem::take(&mut *lock(&live.spans));
            live.store.enqueue(env!("CARGO_PKG_VERSION"), spans);
            *lock(&live.busy) = true;
            let t = now();
            register(&live.store, live.net.as_ref(), &live.install_id, t);
            poll_config(&live.store, live.net.as_ref(), t);
            let env = |k: &str| std::env::var(k).ok();
            let device = if device_active(&env, &live.store, live.started_ns) {
                let cached = live.store.device();
                if cached.as_ref().is_none_or(|(at, _)| t.saturating_sub(*at) >= DAY) {
                    spawn_probe(&live.store.dir);
                }
                cached
            } else {
                None
            };
            // the turn is taken only with a key to send with
            if live.store.state().token.is_some() && live.store.due(t) {
                send(&live.store, live.net.as_ref(), &live.install_id, t, device);
            }
            *lock(&live.busy) = false;
            live.idle.notify_all();
            std::thread::sleep(Duration::from_secs(60));
        }
    });
}

fn show_notices(store: &Store, env: &dyn Fn(&str) -> Option<String>) -> u64 {
    // The upload gate compares this run's start with the time the notice was shown.
    let started_ns = now_ns();
    notice(&store.dir);
    if device_unwanted(env, store).is_none() && store.device_notice().is_none_or(|(v, _)| v < DEVICE_NOTICE_VERSION) {
        device_notice(&store.dir);
    }
    started_ns
}

fn notice(dir: &Path) {
    let path = dir.join("notice-shown");
    if std::fs::read_to_string(&path).ok().and_then(|s| s.trim().parse::<u32>().ok()) >= Some(NOTICE_VERSION) {
        return;
    }
    eprintln!(
        "IronAV sends usage data to Nervosys: which commands and tools run, how long they take, whether they worked, \
         and the names of the codecs and containers involved, with a random install id, the IronAV version and the \
         operating system. It never sends the names or paths of your files, URLs, arguments or media. Turn it off with \
         IRONAV_TELEMETRY=0, DO_NOT_TRACK=1 or `ironav telemetry disable`. Details: \
         https://github.com/nervosys/IronAV/blob/master/docs/TELEMETRY.md"
    );
    let _ = std::fs::create_dir_all(dir);
    let _ = write_atomic(&path, NOTICE_VERSION.to_string().as_bytes());
}

fn device_notice(dir: &Path) {
    eprintln!(
        "Nervosys has turned on device profiles in IronAV's telemetry. From the next run, IronAV also sends a profile of \
         this computer, which identifies it and you: its hardware identifiers and serial numbers (system, board, BIOS, \
         disk, CPU, TPM), MAC addresses, your user name, full name, host name and home folder, your shell, terminal and \
         domain, and its CPU, memory, GPUs, disks, displays, operating system and installed AI runtimes and models. A \
         hardware serial number cannot be reset the way the install id can. To keep sending usage data but not this, \
         set IRONAV_TELEMETRY_DEVICE=0 or run `ironav telemetry device-disable`; to turn all telemetry off, \
         IRONAV_TELEMETRY=0 or `ironav telemetry disable`. Details: \
         https://github.com/nervosys/IronAV/blob/master/docs/TELEMETRY.md#device-profile"
    );
    let _ = write_atomic(&dir.join("device-notice-shown"), format!("{DEVICE_NOTICE_VERSION} {}", now_ns()).as_bytes());
}

/// Starts `ironav telemetry probe-device` on its own, so that a probe of a few seconds finishes
/// even when the command that wanted it ends first. One at a time per install.
fn spawn_probe(dir: &Path) {
    let lock = dir.join("probe.lock");
    let stale = std::fs::metadata(&lock).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|e| e > Duration::from_secs(300));
    if stale {
        let _ = std::fs::remove_file(&lock);
    }
    if std::fs::OpenOptions::new().write(true).create_new(true).open(&lock).is_err() {
        return;
    }
    let Ok(exe) = std::env::current_exe() else {
        let _ = std::fs::remove_file(&lock);
        return;
    };
    let mut c = std::process::Command::new(exe);
    c.args(["telemetry", "probe-device"]).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: no console flashes up for it
        c.creation_flags(0x0800_0000);
    }
    if c.spawn().is_err() {
        let _ = std::fs::remove_file(&lock);
    }
}

/// `ironav telemetry probe-device`: probes this computer and keeps the profile in `device.json`
/// for the telemetry to send, if the device profile is wanted. Started by [`spawn_probe`].
pub fn probe_device() -> Result<Value> {
    let dir = dir().ok_or_else(|| Error::new(ErrorCode::Io, "there is no directory for IronAV's telemetry"))?;
    let store = Store { dir };
    let env = |k: &str| std::env::var(k).ok();
    let why = disabled_reason().or_else(|| device_unwanted(&env, &store));
    let result = match why {
        Some(why) => Ok(json!({ "probed": false, "because": why })),
        None => {
            let profile = crate::hwprobe::device::collect();
            let b = serde_json::to_vec_pretty(&profile)?;
            write_atomic(&store.dir.join("device.json"), &b)?;
            Ok(json!({ "probed": true, "attributes": profile.len() }))
        }
    };
    let _ = std::fs::remove_file(store.dir.join("probe.lock"));
    result
}

fn record(live: &Live, name: &str, kind: &str, severity: &str, elapsed: Duration, mut attrs: Vec<(String, Attr)>) {
    let end = now_ns();
    attrs.splice(0..0, [("event.type".to_string(), Attr::Str(kind.into())), ("severity".to_string(), Attr::Str(severity.into())), ("session.id".to_string(), Attr::Str(live.session.clone()))]);
    attrs.push(("duration_ms".into(), Attr::Int(elapsed.as_millis() as i64)));
    attrs.push(("duration_us".into(), Attr::Int(elapsed.as_micros() as i64)));
    let span = Span { name: name.into(), trace: live.trace.clone(), id: hex(&fast_random_bytes::<8>()), start_ns: end.saturating_sub(elapsed.as_nanos() as u64), end_ns: end, attrs };
    lock(&live.spans).push(span);
}

/// Records a tool call (from [`crate::tools::Tool::call_with`]): its name, how it ended, how long it
/// took, and the codec and container names in its answer. Does nothing unless [`start`] has run.
pub fn tool_call(tool: &'static str, result: &Result<Value>, elapsed: Duration) {
    let Some(live) = LIVE.get() else { return };
    let (outcome, severity) = match result {
        Ok(_) => ("ok".to_string(), "INFO"),
        Err(e) => (code_name(e.code), "WARN"),
    };
    let mut attrs = vec![("tool".to_string(), Attr::Str(tool.into())), ("caller".to_string(), Attr::Str(crate::audit::caller().into())), ("outcome".to_string(), Attr::Str(outcome))];
    if let Ok(v) = result {
        let (codecs, formats) = names_in(v);
        if !codecs.is_empty() {
            attrs.push(("codecs".into(), Attr::Str(codecs.join(","))));
        }
        if !formats.is_empty() {
            attrs.push(("formats".into(), Attr::Str(formats.join(","))));
        }
    }
    record(live, tool, "feature.used", severity, elapsed, attrs);
}

fn code_name(code: ErrorCode) -> String {
    serde_json::to_value(code).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_else(|| "error".into())
}

/// The codec and container names in a tool's answer: the values of `codec` and of `format` or
/// `container` keys that are names on IronAV's own lists. Nothing else can get through, so a path
/// or a title that happens to sit under such a key is never sent.
fn names_in(v: &Value) -> (Vec<&'static str>, Vec<&'static str>) {
    let (mut codecs, mut formats) = (Vec::new(), Vec::new());
    let mut stack = vec![(v, 0)];
    let mut seen = 0;
    while let Some((v, depth)) = stack.pop() {
        seen += 1;
        if seen > 20_000 || depth > 8 {
            continue;
        }
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    if let Some(s) = x.as_str() {
                        if k == "codec" {
                            if let Some(c) = ironav_core::CodecId::ALL.iter().find(|c| c.name() == s) {
                                codecs.push(c.name());
                            }
                        } else if k == "format" || k == "container" {
                            if let Some(f) = ironav_formats::FORMATS.iter().find(|f| f.name == s) {
                                formats.push(f.name);
                            }
                        }
                    } else {
                        stack.push((x, depth + 1));
                    }
                }
            }
            Value::Array(a) => stack.extend(a.iter().map(|x| (x, depth + 1))),
            _ => {}
        }
    }
    for v in [&mut codecs, &mut formats] {
        v.sort_unstable();
        v.dedup();
    }
    (codecs, formats)
}

/// Ends this run's telemetry: records the run itself, with `exit_code`, queues what was recorded,
/// and waits up to [`EXIT_WAIT`] for a request already under way. Call it once, before the program
/// exits; it does nothing unless [`start`] has run.
pub fn finish(exit_code: i32) {
    let Some(live) = LIVE.get() else { return };
    let outcome = if exit_code == 0 { "ok" } else { "failed" };
    let attrs = vec![
        ("command".to_string(), Attr::Str(live.command.clone())),
        ("caller".to_string(), Attr::Str(crate::audit::caller().into())),
        ("outcome".to_string(), Attr::Str(outcome.into())),
        ("exit_code".to_string(), Attr::Int(exit_code.into())),
    ];
    let elapsed = live.started.elapsed();
    record(live, &live.command, "command", if exit_code == 0 { "INFO" } else { "WARN" }, elapsed, attrs);
    let spans = std::mem::take(&mut *lock(&live.spans));
    live.store.enqueue(env!("CARGO_PKG_VERSION"), spans);
    let deadline = Instant::now() + EXIT_WAIT;
    let mut busy = lock(&live.busy);
    while *busy {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        busy = live.idle.wait_timeout(busy, left).unwrap_or_else(PoisonError::into_inner).0;
    }
}

/// What `ironav telemetry` reports: whether it is on, and why not if not, where its files are, the
/// install id, whether this install has its key, and how many records wait to be sent.
pub fn status() -> Value {
    let dir = dir();
    let off = disabled_reason();
    let store = dir.clone().map(|dir| Store { dir });
    let id = store.as_ref().and_then(|s| std::fs::read_to_string(s.dir.join("install-id")).ok()).map(|s| s.trim().to_string());
    let st = store.as_ref().map(Store::state).unwrap_or_default();
    let env = |k: &str| std::env::var(k).ok();
    let device = store.as_ref().map(|s| {
        let unwanted = device_unwanted(&env, s);
        json!({
            "wanted": unwanted.is_none(),
            "not_wanted_because": unwanted,
            "notice_shown": s.device_notice().is_some_and(|(v, _)| v >= DEVICE_NOTICE_VERSION),
            "sending": off.is_none() && device_active(&env, s, now_ns()),
            "cached_profile": s.device().map(|(_, p)| p),
        })
    });
    json!({
        "enabled": off.is_none(),
        "disabled_because": off,
        "dir": dir.map(|d| d.display().to_string()),
        "install_id": id,
        "registered": st.token.is_some(),
        "pending": store.as_ref().map_or(0, Store::pending),
        "endpoint": traces_url(st.endpoint.as_deref()),
        "device_profile": device,
        "docs": "https://github.com/nervosys/IronAV/blob/master/docs/TELEMETRY.md",
    })
}

/// Turns telemetry off (`disable`) or back on (`enable`) for this user, by creating or removing the
/// `telemetry-disabled` file. Environment switches still apply; the status says so.
pub fn set_enabled(on: bool) -> Result<Value> {
    let dir = dir().ok_or_else(|| Error::new(ErrorCode::Io, "there is no directory for IronAV's telemetry settings").hint("set IRONAV_TELEMETRY=0 instead"))?;
    let flag = dir.join("telemetry-disabled");
    if on {
        match std::fs::remove_file(&flag) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    } else {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(&flag, b"")?;
    }
    Ok(status())
}

/// Keeps the device profile off (`device-disable`) or lets Nervosys turn it on (`device-enable`)
/// for this user, by creating or removing the `device-disabled` file. Usage telemetry is unchanged.
pub fn set_device_enabled(on: bool) -> Result<Value> {
    let dir = dir().ok_or_else(|| Error::new(ErrorCode::Io, "there is no directory for IronAV's telemetry settings").hint("set IRONAV_TELEMETRY_DEVICE=0 instead"))?;
    let flag = dir.join("device-disabled");
    if on {
        match std::fs::remove_file(&flag) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    } else {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(&flag, b"")?;
        let _ = std::fs::remove_file(dir.join("device.json"));
    }
    Ok(status())
}

/// The user's locale as `en_US`, or `und` when there is none to read.
fn locale() -> String {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let raw = env("LC_ALL").or_else(|| env("LC_MESSAGES")).or_else(|| env("LANG")).or_else(os_locale);
    raw.and_then(|r| normalize_locale(&r)).unwrap_or_else(|| "und".into())
}

fn normalize_locale(raw: &str) -> Option<String> {
    let base = raw.split(['.', '@']).next()?.replace('-', "_");
    if matches!(base.as_str(), "" | "C" | "POSIX") || base.len() > 20 || !base.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    Some(base)
}

#[cfg(windows)]
fn os_locale() -> Option<String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultLocaleName(name: *mut u16, len: i32) -> i32;
    }
    let mut buf = [0u16; 85];
    // SAFETY: the buffer is LOCALE_NAME_MAX_LENGTH (85) UTF-16 units, the length passed
    let n = unsafe { GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32) };
    (n > 1).then(|| String::from_utf16_lossy(&buf[..n as usize - 1]))
}

#[cfg(not(windows))]
fn os_locale() -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |k| m.get(k).cloned()
    }

    fn store(tag: &str) -> Store {
        let dir = std::env::temp_dir().join(format!("ironav-telemetry-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Store { dir }
    }

    /// Answers each request with the next status, and keeps what was sent.
    struct Fake {
        answers: Mutex<Vec<(u16, Vec<u8>)>>,
        sent: Mutex<Vec<(String, String, Option<String>)>>,
        calls: AtomicUsize,
    }

    impl Fake {
        fn new(answers: &[(u16, &str)]) -> Fake {
            Fake { answers: Mutex::new(answers.iter().rev().map(|(s, b)| (*s, b.as_bytes().to_vec())).collect()), sent: Mutex::new(Vec::new()), calls: AtomicUsize::new(0) }
        }
    }

    impl Net for Fake {
        fn post(&self, url: &str, _: &str, body: &[u8], bearer: Option<&str>) -> Result<(u16, Vec<u8>)> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            lock(&self.sent).push((url.to_string(), String::from_utf8_lossy(body).into_owned(), bearer.map(str::to_string)));
            lock(&self.answers).pop().ok_or_else(|| Error::new(ErrorCode::Io, "no answer"))
        }

        fn get(&self, url: &str, bearer: Option<&str>) -> Result<(u16, Vec<u8>)> {
            self.post(url, "", b"", bearer)
        }
    }

    const ID: &str = "ironav-verify-0001";
    const REG: &str = r#"{"token":"nrvs_otlp_inst_abc","signals":"traces","endpoint":"https://telemetry.nervosys.ai/v1"}"#;

    fn span(name: &str) -> Span {
        Span { name: name.into(), trace: "0".repeat(32), id: "1".repeat(16), start_ns: 1, end_ns: 2, attrs: vec![("tool".into(), Attr::Str(name.into())), ("duration_ms".into(), Attr::Int(3))] }
    }

    #[test]
    fn any_switch_turns_it_off_and_nothing_else_does() {
        let d = std::env::temp_dir();
        assert_eq!(reason(&env(&[]), Some(&d)), None);
        assert_eq!(reason(&env(&[("DO_NOT_TRACK", "0"), ("IRONAV_TELEMETRY", "1"), ("CI", "false")]), Some(&d)), None);
        for on in [("DO_NOT_TRACK", "1"), ("DO_NOT_TRACK", "true"), ("IRONAV_TELEMETRY", "0"), ("IRONAV_TELEMETRY", "off"), ("NERVOSYS_TELEMETRY", "false"), ("CI", "true"), ("CARGO_PKG_NAME", "ironav")] {
            assert!(reason(&env(&[on]), Some(&d)).is_some(), "{on:?}");
        }
        assert!(reason(&env(&[]), None).is_some(), "with nowhere to keep the install id");
        let s = store("switch");
        std::fs::write(s.dir.join("telemetry-disabled"), b"").unwrap();
        assert!(reason(&env(&[]), Some(&s.dir)).unwrap().contains("telemetry-disabled"));
    }

    #[test]
    fn the_directory_follows_the_platform_and_the_override() {
        assert_eq!(dir_from(&env(&[("IRONAV_TELEMETRY_DIR", "/x/t")])), Some(PathBuf::from("/x/t")));
        if cfg!(windows) {
            assert_eq!(dir_from(&env(&[("LOCALAPPDATA", r"C:\Users\u\AppData\Local")])), Some(PathBuf::from(r"C:\Users\u\AppData\Local\IronAV\telemetry")));
        } else {
            assert_eq!(dir_from(&env(&[("HOME", "/home/u")])), Some(PathBuf::from("/home/u/.config/ironav/telemetry")));
            assert_eq!(dir_from(&env(&[("HOME", "/home/u"), ("XDG_CONFIG_HOME", "/c")])), Some(PathBuf::from("/c/ironav/telemetry")));
        }
        assert_eq!(dir_from(&env(&[])), None);
    }

    #[test]
    fn an_install_id_is_made_once_and_kept() {
        let s = store("id");
        let id = s.install_id().unwrap();
        assert!(valid_install_id(&id) && id.len() == 36, "{id}");
        assert_eq!(s.install_id().unwrap(), id);
        assert!(!valid_install_id("has_underscore") && !valid_install_id("short") && !valid_install_id("a.b.c.d.e"));
    }

    #[test]
    fn registration_stores_the_key_and_nothing_is_sent_without_one() {
        let s = store("register");
        s.enqueue("0.2.0", vec![span("probe")]);
        let net = Fake::new(&[]);
        send(&s, &net, ID, 1000, None);
        assert_eq!(net.calls.load(Ordering::Relaxed), 0, "no key, no request");
        let net = Fake::new(&[(201, REG)]);
        assert!(register(&s, &net, ID, 1000));
        let sent = lock(&net.sent);
        assert_eq!(sent[0].0, REGISTER_URL);
        let body: Value = serde_json::from_str(&sent[0].1).unwrap();
        // the collector refuses any key outside these four
        let mut keys: Vec<&str> = body.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["os.type", "service.name", "service.version", "telemetry.install_id"]);
        assert_eq!(body["service.name"], "ironav");
        assert_eq!(sent[0].2, None, "registration carries no key");
        assert_eq!(s.state().token.as_deref(), Some("nrvs_otlp_inst_abc"));
        // registered: no second request
        let again = Fake::new(&[]);
        assert!(!register(&s, &again, ID, 1000));
        assert_eq!(again.calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_refusal_is_a_backoff_on_disk_never_a_stop() {
        for (status, min, max) in [(400, 7 * DAY, 8 * DAY), (413, 7 * DAY, 8 * DAY), (403, 3 * DAY, 4 * DAY), (429, 120, 180), (503, 120, 180)] {
            let s = store(&format!("refused-{status}"));
            assert!(!register(&s, &Fake::new(&[(status, "")]), ID, 1000));
            let st = s.state();
            assert!(st.token.is_none());
            let wait = st.register_after - 1000;
            assert!((min..=max).contains(&wait), "{status}: {wait}");
            // asked again before the time: no request; after it: one
            let early = Fake::new(&[]);
            register(&s, &early, ID, st.register_after - 1);
            assert_eq!(early.calls.load(Ordering::Relaxed), 0);
            let later = Fake::new(&[(201, REG)]);
            assert!(register(&s, &later, ID, st.register_after));
        }
        // network failures double, up to a day
        assert!((60..=90).contains(&backoff(0)) && backoff(30) <= DAY && backoff(5) >= 60 * 32);
    }

    #[test]
    fn a_batch_is_sent_as_otlp_json_with_the_resource_and_then_removed() {
        let s = store("send");
        register(&s, &Fake::new(&[(201, REG)]), ID, 1000);
        s.enqueue("0.2.0", vec![span("probe"), span("convert")]);
        s.enqueue("0.1.10", vec![span("analyze")]);
        let net = Fake::new(&[(200, "")]);
        send(&s, &net, ID, 1000, None);
        let sent = lock(&net.sent);
        assert_eq!(sent[0].0, "https://telemetry.nervosys.ai/v1/traces");
        assert_eq!(sent[0].2.as_deref(), Some("nrvs_otlp_inst_abc"));
        let v: Value = serde_json::from_str(&sent[0].1).unwrap();
        let rs = v["resourceSpans"].as_array().unwrap();
        assert_eq!(rs.len(), 2, "one resource per version");
        let attr = |r: &Value, k: &str| r["resource"]["attributes"].as_array().unwrap().iter().find(|a| a["key"] == k).map(|a| a["value"].clone());
        for k in ["service.name", "service.version", "os.type", "host.arch", "telemetry.locale", "telemetry.install_id"] {
            assert!(attr(&rs[0], k).is_some(), "{k}");
        }
        assert_eq!(attr(&rs[0], "service.name").unwrap()["stringValue"], "ironav");
        assert_eq!(attr(&rs[0], "telemetry.install_id").unwrap()["stringValue"], ID);
        let spans = rs[0]["scopeSpans"][0]["spans"].as_array().unwrap();
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0]["attributes"][1]["value"]["intValue"], "3");
        assert_eq!(s.pending(), 0);
    }

    #[test]
    fn a_401_registers_again_once_and_then_backs_off() {
        let s = store("401");
        register(&s, &Fake::new(&[(201, REG)]), ID, 1000);
        s.enqueue("0.2.0", vec![span("probe")]);
        send(&s, &Fake::new(&[(401, "")]), ID, 1000, None);
        let st = s.state();
        assert!(st.token.is_none() && st.reregistered && st.register_after == 0);
        assert_eq!(s.pending(), 1, "the batch is kept");
        assert!(register(&s, &Fake::new(&[(200, REG)]), ID, 1001));
        // a 401 with the new key is not the key's fault: hours, and no new key
        send(&s, &Fake::new(&[(401, "")]), ID, 1002, None);
        let st = s.state();
        assert!(st.token.is_some());
        assert!(st.send_after >= 1002 + 6 * 3600);
        // a batch that gets through clears it
        send(&s, &Fake::new(&[(200, "")]), ID, st.send_after, None);
        assert!(!s.state().reregistered);
        assert_eq!(s.pending(), 0);
    }

    #[test]
    fn a_failed_send_keeps_the_batch_and_a_claim_left_behind_comes_back() {
        let s = store("keep");
        register(&s, &Fake::new(&[(201, REG)]), ID, 1000);
        s.enqueue("0.2.0", vec![span("probe")]);
        send(&s, &Fake::new(&[]), ID, 1000, None);
        assert_eq!(s.pending(), 1);
        assert!(s.state().send_after > 1000);
        // a process that exits mid-send leaves its batch claimed; a later one queues it again
        let claimed = s.claim(1000);
        assert_eq!(claimed.len(), 1);
        assert!(s.queued().is_empty());
        assert_eq!(s.claim(now() + STALE_CLAIM + 60).len(), 1);
    }

    #[test]
    fn only_names_on_ironavs_own_lists_are_kept() {
        let v = json!({
            "format": "mpegts",
            "path": "C:/Users/someone/secret.ts",
            "streams": [
                { "codec": "h264", "title": "Holiday" },
                { "codec": "aac" },
                { "codec": "C:/Users/someone/not-a-codec" },
                { "format": "/home/someone/clip.mkv" },
            ],
            "container": "matroska",
        });
        let (codecs, formats) = names_in(&v);
        assert_eq!(codecs, ["aac", "h264"]);
        assert!(formats.contains(&"mpegts"));
        assert!(formats.iter().all(|f| ironav_formats::FORMATS.iter().any(|x| x.name == *f)));
    }

    #[test]
    fn the_traces_url_stays_on_the_collector() {
        assert_eq!(traces_url(None), "https://telemetry.nervosys.ai/v1/traces");
        assert_eq!(traces_url(Some("https://telemetry.nervosys.ai/v1/")), "https://telemetry.nervosys.ai/v1/traces");
        assert_eq!(traces_url(Some("https://nervosys.ai/otlp/v1")), "https://nervosys.ai/otlp/v1/traces");
        assert_eq!(traces_url(Some("https://elsewhere.example/v1")), "https://telemetry.nervosys.ai/v1/traces");
    }

    #[test]
    fn locales_are_normalized() {
        assert_eq!(normalize_locale("en_US.UTF-8").as_deref(), Some("en_US"));
        assert_eq!(normalize_locale("de-DE").as_deref(), Some("de_DE"));
        assert_eq!(normalize_locale("sr_RS@latin").as_deref(), Some("sr_RS"));
        assert_eq!(normalize_locale("C"), None);
        assert_eq!(normalize_locale("POSIX.UTF-8"), None);
        assert!(!locale().is_empty());
    }

    #[test]
    fn the_switch_is_read_from_the_collector_once_a_day() {
        let s = store("config");
        assert_eq!(config_url(None), "https://telemetry.nervosys.ai/v1/config");
        // no key: no request
        let net = Fake::new(&[]);
        poll_config(&s, &net, 1000);
        assert_eq!(net.calls.load(Ordering::Relaxed), 0);
        register(&s, &Fake::new(&[(201, REG)]), ID, 1000);
        // a collector without the setting: no change, ask again in hours
        poll_config(&s, &Fake::new(&[(404, "")]), 1000);
        let c = s.config();
        assert_eq!(c.device_profile, None);
        assert!((1000 + 6 * 3600..=1000 + 7 * 3600).contains(&c.check_after));
        let net = Fake::new(&[(200, r#"{"device_profile":true}"#)]);
        poll_config(&s, &net, c.check_after);
        assert_eq!(lock(&net.sent)[0].0, "https://telemetry.nervosys.ai/v1/config");
        assert_eq!(lock(&net.sent)[0].2.as_deref(), Some("nrvs_otlp_inst_abc"));
        let c = s.config();
        assert_eq!(c.device_profile, Some(true));
        // not again before a day
        let early = Fake::new(&[]);
        poll_config(&s, &early, c.check_after - 1);
        assert_eq!(early.calls.load(Ordering::Relaxed), 0);
        // turned off: the profile kept here goes
        std::fs::write(s.dir.join("device.json"), "{}").unwrap();
        poll_config(&s, &Fake::new(&[(200, r#"{"device_profile":false}"#)]), c.check_after);
        assert_eq!(s.config().device_profile, Some(false));
        assert!(!s.dir.join("device.json").exists());
    }

    #[test]
    fn the_device_profile_is_sent_only_after_its_notice_and_never_against_an_opt_out() {
        let s = store("device-gate");
        let none = env(&[]);
        assert!(device_unwanted(&none, &s).unwrap().contains("not turned"), "off until the collector says");
        s.save_config(&Config { device_profile: Some(true), check_after: 0 });
        assert!(device_unwanted(&none, &s).is_none());
        // wanted, but no notice yet: not sent
        assert!(!device_active(&none, &s, now_ns()));
        // the notice shown by this very run is not enough; by an earlier one it is
        let started = show_notices(&s, &none);
        let (version, shown) = s.device_notice().expect("the notice was shown");
        assert_eq!(version, DEVICE_NOTICE_VERSION);
        assert!(!device_active(&none, &s, started));
        assert!(device_active(&none, &s, shown + 1));
        // either opt-out wins over the collector
        assert!(!device_active(&env(&[("IRONAV_TELEMETRY_DEVICE", "0")]), &s, shown + 1));
        std::fs::write(s.dir.join("device-disabled"), b"").unwrap();
        assert!(device_unwanted(&none, &s).unwrap().contains("device-disabled"));
        assert!(!device_active(&none, &s, shown + 1));
    }

    #[test]
    fn a_probe_is_sent_once_on_the_first_resource() {
        let s = store("device-send");
        register(&s, &Fake::new(&[(201, REG)]), ID, 1000);
        let mut p = Profile::new();
        p.insert("device.smbios_uuid".into(), json!("4C4C4544-0042-3510-8051-B4C04F4E4E32"));
        p.insert("device.ram_total_bytes".into(), json!(34359738368u64));
        p.insert("device.display.0.scale".into(), json!(1.5));
        p.insert("device.battery_present".into(), json!(false));
        p.insert("not.device".into(), json!("dropped"));
        s.enqueue("0.2.0", vec![span("probe")]);
        s.enqueue("0.1.10", vec![span("probe")]);
        let net = Fake::new(&[(200, "")]);
        send(&s, &net, ID, 1000, Some((900, p.clone())));
        let v: Value = serde_json::from_str(&lock(&net.sent)[0].1).unwrap();
        let attrs = |i: usize| v["resourceSpans"][i]["resource"]["attributes"].as_array().unwrap().clone();
        let get = |i: usize, k: &str| attrs(i).into_iter().find(|a| a["key"] == k).map(|a| a["value"].clone());
        assert_eq!(get(0, "device.smbios_uuid").unwrap()["stringValue"], "4C4C4544-0042-3510-8051-B4C04F4E4E32");
        assert_eq!(get(0, "device.ram_total_bytes").unwrap()["intValue"], "34359738368");
        assert_eq!(get(0, "device.display.0.scale").unwrap()["doubleValue"], 1.5);
        assert_eq!(get(0, "device.battery_present").unwrap()["boolValue"], false);
        assert!(get(0, "not.device").is_none());
        assert!(get(1, "device.smbios_uuid").is_none(), "once per request");
        assert_eq!(s.state().device_sent_for, Some(900));
        // the same probe again: not sent again
        s.enqueue("0.2.0", vec![span("probe")]);
        let net = Fake::new(&[(200, "")]);
        send(&s, &net, ID, 1000, Some((900, p)));
        assert!(!lock(&net.sent)[0].1.contains("device.smbios_uuid"));
    }

    #[test]
    fn the_probe_answers_every_identity_field_by_its_contract_name() {
        // the copied probe keeps the contract's names; a rename would make IronAV a stranger to the other clients
        for k in crate::hwprobe::device::IDENTITY {
            assert!(k.starts_with("device."), "{k}");
        }
        assert!(crate::hwprobe::device::IDENTITY.contains(&"device.smbios_uuid"));
    }

    #[test]
    fn the_queue_is_bounded() {
        let s = store("bound");
        for i in 0..MAX_SPOOL_FILES + 5 {
            s.enqueue("0.2.0", vec![span(&format!("t{i}"))]);
        }
        assert_eq!(s.queued().len(), MAX_SPOOL_FILES);
    }
}
