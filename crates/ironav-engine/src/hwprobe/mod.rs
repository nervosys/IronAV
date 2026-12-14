//! Copied from Rodeo's `hardware-probe` crate (nervosys/Rodeo, commit b8b42f6), for the device profile
//! IronAV's telemetry sends when Nervosys turns it on (see `crate::telemetry` and docs/TELEMETRY.md).
//! It is kept as it was, apart from paths, so that its values stay byte-identical to the other
//! Nervosys clients' (otel/DEVICE-FINGERPRINT.md in nervosys_v2): change it there first.
//!
//! What hardware is in this machine, asked of the operating system.
//!
//! This exists because Frontier's Hardware panel used to come from
//! `ironaccelerator` as a `path` dependency pointing at a *different
//! repository*, which made this repository unbuildable by anyone who did not
//! also have that tree checked out beside it. Cargo offers no way out either:
//! an optional dependency whose path is missing is still a hard error, so it
//! could not be feature-gated away.
//!
//! So this asks the OS instead. Every source below ships with the operating
//! system and needs no SDK, no linking, and no build script:
//!
//! - **Windows** — CIM/WMI through PowerShell for adapters and CPU, plus the
//!   display-class registry key for VRAM (see [`windows::VRAM_NOTE`]).
//! - **Linux** — `/proc/cpuinfo`, `/proc/meminfo`, and the DRM nodes under
//!   `/sys/class/drm`.
//! - **macOS** — `sysctl` and `system_profiler`.
//!
//! # What this deliberately does not know
//!
//! Compute devices — which backends are loadable, streaming-multiprocessor
//! counts, per-backend architectures — need the vendor runtimes, and none of it
//! is available from the OS alone. This crate does not guess at any of it. What
//! it reports is what the machine physically has: the CPU, its cores and clock,
//! total RAM, and each display adapter with its vendor, driver and video memory.
//! What is unknown is absent from the *type* rather than reported as zero and
//! left to look like a measurement: see [`Device::multiprocessor_count`].
//!
//! Frontier layers `ironaccelerator` on top for the compute half (see
//! `frontier/src-tauri/src/hardware.rs`), from the published crate rather than
//! a sibling checkout — that dependency dlopens vendor entry points at run time
//! and so costs nothing at build time. The split is the point: this half always
//! answers, on any machine, with no runtime installed.
//!
//! # Testing
//!
//! Every parser is a pure function over a captured sample of real output, so
//! the tests run identically on a machine with no GPU, in CI, and on a platform
//! other than the one the sample came from. Only [`probe`] itself touches the
//! system, and its test asserts the shape rather than the contents.

use serde::Serialize;

pub mod device;
pub mod linux;
pub mod macos;
pub mod windows;

/// One device, in the shape Frontier's panel already renders.
///
/// Field names match the previous IronAccelerator-backed struct exactly so the
/// front-end did not have to change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Device {
    /// `"cpu"` or `"gpu"`. Rendered as the badge.
    ///
    /// This used to name a compute backend (`"cuda"`, `"vulkan"`). Without the
    /// vendor runtimes we cannot know which of those is usable, and guessing
    /// from the vendor would be a claim we cannot support — an NVIDIA adapter
    /// with no driver installed is not a CUDA device.
    pub backend: &'static str,
    pub ordinal: u32,
    pub vendor: String,
    pub name: String,
    /// Driver version on Windows, PCI id on Linux, chipset on macOS — whatever
    /// the platform offers that distinguishes one adapter from another.
    pub arch: String,
    /// Video memory for a GPU, total system memory for the CPU. Zero means
    /// "not reported", which the panel renders as an em dash rather than 0 B.
    pub total_memory_bytes: u64,
    /// Core count for a CPU. Always zero for a GPU: streaming-multiprocessor
    /// counts come from the vendor runtime, and reporting 0 for "unknown" is
    /// only honest because the panel omits the field when it is zero.
    pub multiprocessor_count: u32,
    pub clock_khz: u32,
}

impl Device {
    fn cpu(name: String, cores: u32, clock_khz: u32, memory: u64) -> Self {
        Device {
            backend: "cpu",
            ordinal: 0,
            vendor: vendor_of(&name).to_string(),
            name,
            arch: std::env::consts::ARCH.to_string(),
            total_memory_bytes: memory,
            multiprocessor_count: cores,
            clock_khz,
        }
    }

    fn gpu(ordinal: u32, name: String, arch: String, memory: u64) -> Self {
        Device {
            backend: "gpu",
            ordinal,
            vendor: vendor_of(&name).to_string(),
            name,
            arch,
            total_memory_bytes: memory,
            multiprocessor_count: 0,
            clock_khz: 0,
        }
    }
}

/// Vendor from a device name.
///
/// Substring matching, which is crude but is what the strings actually support:
/// there is no vendor field in most of these sources, and the PCI vendor id is
/// only available on Linux. Unknown is reported as such rather than guessed.
pub fn vendor_of(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    for (needle, vendor) in [
        ("nvidia", "NVIDIA"),
        ("geforce", "NVIDIA"),
        ("quadro", "NVIDIA"),
        ("tesla", "NVIDIA"),
        ("rtx", "NVIDIA"),
        ("amd", "AMD"),
        ("radeon", "AMD"),
        ("ryzen", "AMD"),
        ("intel", "Intel"),
        ("arc ", "Intel"),
        ("iris", "Intel"),
        ("uhd graphics", "Intel"),
        ("apple", "Apple"),
        ("qualcomm", "Qualcomm"),
        ("adreno", "Qualcomm"),
        ("microsoft", "Microsoft"),
        ("vmware", "VMware"),
        ("virtualbox", "Oracle"),
    ] {
        if n.contains(needle) {
            return vendor;
        }
    }
    "Unknown"
}

/// PCI vendor id → name, for the Linux path where the id is authoritative.
pub fn vendor_of_pci(id: &str) -> &'static str {
    match id
        .trim()
        .trim_start_matches("0x")
        .to_ascii_lowercase()
        .as_str()
    {
        "10de" => "NVIDIA",
        "1002" | "1022" => "AMD",
        "8086" => "Intel",
        "106b" => "Apple",
        "5143" => "Qualcomm",
        "1414" => "Microsoft",
        "15ad" => "VMware",
        _ => "Unknown",
    }
}

/// Everything this machine reports. Never fails: a source that is unavailable
/// contributes nothing, because a hardware panel that errors is less useful
/// than one that is short.
pub fn probe() -> Vec<Device> {
    #[cfg(target_os = "windows")]
    {
        windows::probe()
    }
    #[cfg(target_os = "linux")]
    {
        linux::probe()
    }
    #[cfg(target_os = "macos")]
    {
        macos::probe()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        Vec::new()
    }
}

/// Run a command and return its stdout, or `None` if it could not be run.
///
/// Every caller treats absence as "this source has nothing to say", so a
/// missing binary, a sandbox that forbids spawning, and a non-zero exit are all
/// the same non-event.
pub(crate) fn output(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// PowerShell's `ConvertTo-Json` emits a bare object for a single result and an
/// array for several. Normalizing that here means the parsers never see it.
pub(crate) fn json_rows(text: &str) -> Vec<serde_json::Value> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(text.trim()) else {
        return Vec::new();
    };
    match v {
        serde_json::Value::Array(a) => a,
        serde_json::Value::Null => Vec::new(),
        other => vec![other],
    }
}

/// A JSON field as a string, tolerating numbers and nulls.
pub(crate) fn field_str(row: &serde_json::Value, key: &str) -> String {
    match &row[key] {
        serde_json::Value::String(s) => s.trim().to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        _ => String::new(),
    }
}

/// A JSON field as a u64, tolerating strings (PowerShell quotes large numbers).
pub(crate) fn field_u64(row: &serde_json::Value, key: &str) -> u64 {
    match &row[key] {
        serde_json::Value::Number(n) => n.as_u64().unwrap_or(0),
        serde_json::Value::String(s) => s.trim().parse().unwrap_or(0),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendors_are_recognized_from_names() {
        assert_eq!(vendor_of("NVIDIA GeForce RTX 4090"), "NVIDIA");
        assert_eq!(vendor_of("AMD Radeon RX 7900 XTX"), "AMD");
        assert_eq!(vendor_of("Intel(R) Arc(TM) A770 Graphics"), "Intel");
        assert_eq!(vendor_of("Apple M3 Max"), "Apple");
        assert_eq!(vendor_of("Microsoft Basic Display Adapter"), "Microsoft");
        // Not guessed. A name we do not recognize is reported as unknown rather
        // than assigned to whoever is most common.
        assert_eq!(vendor_of("Some Unreleased Part"), "Unknown");
    }

    #[test]
    fn pci_vendor_ids_are_recognized() {
        assert_eq!(vendor_of_pci("0x10de"), "NVIDIA");
        assert_eq!(vendor_of_pci("10DE"), "NVIDIA");
        assert_eq!(vendor_of_pci("0x8086"), "Intel");
        assert_eq!(vendor_of_pci("0xbeef"), "Unknown");
    }

    /// The PowerShell single-vs-array gotcha, which is the most likely way this
    /// silently returns nothing on a machine with exactly one GPU.
    #[test]
    fn a_single_json_object_is_read_as_one_row() {
        assert_eq!(json_rows(r#"{"Name":"one"}"#).len(), 1);
        assert_eq!(json_rows(r#"[{"Name":"one"},{"Name":"two"}]"#).len(), 2);
        assert_eq!(json_rows("null").len(), 0);
        assert_eq!(json_rows("").len(), 0);
        assert_eq!(json_rows("not json at all").len(), 0);
    }

    #[test]
    fn fields_tolerate_the_types_powershell_actually_emits() {
        let row: serde_json::Value =
            serde_json::from_str(r#"{"a":"text","b":42,"c":null,"d":"17179869184"}"#).unwrap();
        assert_eq!(field_str(&row, "a"), "text");
        assert_eq!(field_str(&row, "b"), "42");
        assert_eq!(field_str(&row, "c"), "");
        assert_eq!(field_str(&row, "missing"), "");
        assert_eq!(field_u64(&row, "b"), 42);
        // Large integers arrive quoted; a naive as_u64 would report zero VRAM.
        assert_eq!(field_u64(&row, "d"), 17_179_869_184);
        assert_eq!(field_u64(&row, "c"), 0);
    }

    /// The only test that touches the machine. It asserts shape, not contents:
    /// this must pass on a headless CI box with no GPU.
    #[test]
    fn probing_this_machine_returns_a_well_formed_list() {
        let devices = probe();
        for d in &devices {
            assert!(
                d.backend == "cpu" || d.backend == "gpu",
                "unexpected backend {:?}",
                d.backend
            );
            assert!(!d.name.trim().is_empty(), "a device with no name: {d:?}");
        }
        // Every supported platform can at least describe its own CPU. If this
        // fails on a platform we claim to support, the source for it is broken.
        #[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
        assert!(
            devices.iter().any(|d| d.backend == "cpu"),
            "no CPU reported on a supported platform: {devices:?}"
        );
    }
}
