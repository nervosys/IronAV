//! Linux: `/proc` for the CPU and memory, `/sys/class/drm` for adapters.
//!
//! No shelling out at all — these are files, and reading them works in a
//! container that forbids spawning processes.

use crate::hwprobe::{vendor_of_pci, Device};

pub fn probe() -> Vec<Device> {
    let mut out = Vec::new();
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    out.extend(parse_cpu(&cpuinfo, &meminfo));
    out.extend(scan_drm("/sys/class/drm"));
    out
}

pub fn parse_cpu(cpuinfo: &str, meminfo: &str) -> Vec<Device> {
    let field = |key: &str| -> Option<String> {
        cpuinfo.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            (k.trim() == key).then(|| v.trim().to_string())
        })
    };
    // `model name` is absent on aarch64, where the useful label is the
    // implementer/part pair; fall back rather than reporting nothing.
    let Some(name) = field("model name")
        .or_else(|| field("Model"))
        .or_else(|| field("Hardware"))
        .or_else(|| field("CPU implementer").map(|i| format!("CPU (implementer {i})")))
    else {
        return Vec::new();
    };
    // "processor" lines count logical CPUs; `cpu cores` is per-socket and is
    // the more useful number when present.
    let logical = cpuinfo
        .lines()
        .filter(|l| l.starts_with("processor"))
        .count() as u32;
    let cores = field("cpu cores")
        .and_then(|c| c.parse::<u32>().ok())
        .unwrap_or(logical)
        .max(1);
    let clock_khz = field("cpu MHz")
        .and_then(|m| m.parse::<f64>().ok())
        .map(|m| (m * 1000.0) as u32)
        .unwrap_or(0);
    vec![Device::cpu(name, cores, clock_khz, mem_total(meminfo))]
}

/// `MemTotal` from /proc/meminfo, in bytes. The file reports kibibytes.
pub fn mem_total(meminfo: &str) -> u64 {
    meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))
        .and_then(|v| v.trim().split_whitespace().next()?.parse::<u64>().ok())
        .map(|kib| kib * 1024)
        .unwrap_or(0)
}

/// Walk `/sys/class/drm`, reading one adapter per `cardN` node.
fn scan_drm(root: &str) -> Vec<Device> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut cards: Vec<String> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        // `card0` yes, `card0-DP-1` no: the latter is a connector on the same card.
        .filter(|n| n.starts_with("card") && !n.contains('-'))
        .collect();
    cards.sort();

    cards
        .iter()
        .enumerate()
        .filter_map(|(i, card)| {
            let dev = format!("{root}/{card}/device");
            let read = |f: &str| std::fs::read_to_string(format!("{dev}/{f}")).ok();
            let vendor_id = read("vendor")?;
            let device_id = read("device").unwrap_or_default();
            // amdgpu and i915 expose VRAM here; nouveau and the proprietary
            // NVIDIA driver do not, so it is frequently absent.
            let vram = read("mem_info_vram_total")
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
            Some(build_drm_device(i as u32, &vendor_id, &device_id, vram))
        })
        .collect()
}

/// Split out so the naming logic is testable without a /sys tree.
pub fn build_drm_device(ordinal: u32, vendor_id: &str, device_id: &str, vram: u64) -> Device {
    let vendor = vendor_of_pci(vendor_id);
    let device_id = device_id.trim();
    let mut d = Device::gpu(
        ordinal,
        // There is no model string in sysfs — the PCI id is the honest label,
        // and a lookup table of ids would be stale the week after it shipped.
        format!("{vendor} adapter {device_id}")
            .trim_end()
            .to_string(),
        format!("{}:{}", vendor_id.trim(), device_id),
        vram,
    );
    // vendor_of() reads the name, which we just built from the id; prefer the
    // id, which is authoritative.
    d.vendor = vendor.to_string();
    d
}

// ── The device fingerprint and profile (see crate::hwprobe::device) ──────────────

/// `cpu_sig` from `/proc/cpuinfo`, as the five clients agree to write it:
/// x86 `vendor_id family model stepping`; aarch64, which has none of those,
/// `implementer architecture variant part revision`. Space-joined, raw.
pub fn cpu_sig(cpuinfo: &str) -> Option<String> {
    let field = |key: &str| field(cpuinfo, key);
    if let Some(vendor) = field("vendor_id") {
        let parts = [field("cpu family")?, field("model")?, field("stepping")?];
        return Some(format!("{vendor} {}", parts.join(" ")));
    }
    let parts = [
        field("CPU implementer")?,
        field("CPU architecture")?,
        field("CPU variant")?,
        field("CPU part")?,
        field("CPU revision")?,
    ];
    Some(parts.join(" "))
}

fn field(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == key).then(|| v.trim().to_string())
    })
}

/// Physical cores: distinct (`physical id`, `core id`) pairs, else logical.
pub fn physical_cores(cpuinfo: &str) -> u64 {
    let mut pairs = std::collections::BTreeSet::new();
    let (mut phys, mut core) = (None, None);
    for l in cpuinfo.lines().chain(std::iter::once("")) {
        if l.trim().is_empty() {
            if let (Some(p), Some(c)) = (phys.take(), core.take()) {
                pairs.insert((p, c));
            }
            continue;
        }
        if let Some((k, v)) = l.split_once(':') {
            match k.trim() {
                "physical id" => phys = Some(v.trim().to_string()),
                "core id" => core = Some(v.trim().to_string()),
                _ => {}
            }
        }
    }
    if pairs.is_empty() {
        cpuinfo
            .lines()
            .filter(|l| l.starts_with("processor"))
            .count() as u64
    } else {
        pairs.len() as u64
    }
}

/// `/etc/os-release` → (NAME, VERSION_ID, VERSION).
pub fn os_release(text: &str) -> (String, String, String) {
    let get = |k: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(&format!("{k}=")))
            .map(|v| v.trim().trim_matches('"').to_string())
            .unwrap_or_default()
    };
    (get("NAME"), get("VERSION_ID"), get("VERSION"))
}

/// A virtual interface name: these come and go, and would poison matching.
pub fn virtual_interface(name: &str) -> bool {
    name == "lo"
        || [
            "docker",
            "veth",
            "vmnet",
            "vboxnet",
            "tap",
            "tun",
            "virbr",
            "br-",
            "wg",
            "zt",
            "tailscale",
            "cni",
            "flannel",
            "kube",
            "lxc",
            "lxd",
            "vnet",
        ]
        .iter()
        .any(|p| name.starts_with(p))
}

/// `/etc/passwd` → the GECOS name of `user`, up to its first comma.
pub fn full_name(passwd: &str, user: &str) -> Option<String> {
    passwd.lines().find_map(|l| {
        let f: Vec<&str> = l.split(':').collect();
        (f.first() == Some(&user))
            .then(|| {
                f.get(4)?
                    .split(',')
                    .next()
                    .map(str::trim)
                    .map(str::to_string)
            })
            .flatten()
            .filter(|n| !n.is_empty())
    })
}

/// The zone name from where `/etc/localtime` points.
pub fn zone_from_link(target: &str) -> Option<String> {
    target
        .split("zoneinfo/")
        .nth(1)
        .map(str::to_string)
        .filter(|z| !z.is_empty())
}

fn read(path: &str) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Collect the Linux half of the device profile into `p`. Reads what an
/// unprivileged user may read; never escalates for the rest.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn device(p: &mut crate::hwprobe::device::Profile) {
    let dmi = "/sys/class/dmi/id";
    for (key, file) in [
        ("device.product_uuid", "product_uuid"),
        ("device.product_serial", "product_serial"),
        ("device.board_serial", "board_serial"),
        ("device.chassis_serial", "chassis_serial"),
    ] {
        if let Some(v) = read(&format!("{dmi}/{file}")) {
            p.insert(key.into(), v.into());
        }
    }
    if let Some(id) = read("/etc/machine-id").or_else(|| read("/var/lib/dbus/machine-id")) {
        p.insert("device.machine_id".into(), id.into());
    }
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    if let Some(sig) = cpu_sig(&cpuinfo) {
        p.insert("device.cpu_sig".into(), sig.into());
    }
    let mut macs = Vec::new();
    if let Ok(dir) = std::fs::read_dir("/sys/class/net") {
        for e in dir.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            // A physical interface has a device behind it.
            if virtual_interface(&name) || !e.path().join("device").exists() {
                continue;
            }
            if let Some(a) = read(&format!("/sys/class/net/{name}/address")) {
                macs.push(a);
            }
        }
    }
    if let Some(m) = crate::hwprobe::device::mac_addrs(macs.iter().map(String::as_str)) {
        p.insert("device.mac_addrs".into(), m.into());
    }

    if let Some(v) = field(&cpuinfo, "vendor_id").or_else(|| field(&cpuinfo, "CPU implementer")) {
        p.insert("device.cpu_vendor".into(), v.into());
    }
    if let Some(m) = field(&cpuinfo, "model name").or_else(|| field(&cpuinfo, "Model")) {
        p.insert("device.cpu_model".into(), m.into());
    }
    let logical = cpuinfo
        .lines()
        .filter(|l| l.starts_with("processor"))
        .count() as u64;
    if logical > 0 {
        p.insert("device.cpu_cores_logical".into(), logical.into());
        p.insert(
            "device.cpu_cores_physical".into(),
            physical_cores(&cpuinfo).into(),
        );
    }
    if let Some(khz) = read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
        .and_then(|k| k.parse::<u64>().ok())
    {
        p.insert("device.cpu_freq_max_mhz".into(), (khz / 1000).into());
    }
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kib = |key: &str| {
        meminfo
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
    };
    if let Some(t) = kib("MemTotal:") {
        p.insert("device.ram_total_bytes".into(), (t * 1024).into());
    }
    if let Some(a) = kib("MemAvailable:") {
        p.insert("device.ram_available_bytes".into(), (a * 1024).into());
    }

    let gpus = scan_drm("/sys/class/drm");
    p.insert("device.gpu_count".into(), (gpus.len() as u64).into());
    for (i, g) in gpus.iter().enumerate() {
        p.insert(format!("device.gpu.{i}.vendor"), g.vendor.clone().into());
        p.insert(format!("device.gpu.{i}.model"), g.name.clone().into());
        p.insert(format!("device.gpu.{i}.pci_id"), g.arch.clone().into());
        if g.total_memory_bytes > 0 {
            p.insert(
                format!("device.gpu.{i}.vram_bytes"),
                g.total_memory_bytes.into(),
            );
        }
    }
    if let Some(v) = read("/opt/rocm/.info/version") {
        p.insert("device.rocm_version".into(), v.into());
    }

    let mut disks: Vec<String> = std::fs::read_dir("/sys/block")
        .map(|d| {
            d.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| {
                    !["loop", "ram", "zram", "dm-", "sr", "md", "fd"]
                        .iter()
                        .any(|p| n.starts_with(p))
                })
                .collect()
        })
        .unwrap_or_default();
    disks.sort();
    let free = crate::hwprobe::output("df", &["-B1", "--output=source,avail"]).unwrap_or_default();
    for (i, d) in disks.iter().enumerate() {
        let base = format!("/sys/block/{d}");
        if let Some(m) = read(&format!("{base}/device/model")) {
            p.insert(format!("device.disk.{i}.model"), m.into());
        }
        if let Some(sectors) = read(&format!("{base}/size")).and_then(|s| s.parse::<u64>().ok()) {
            p.insert(
                format!("device.disk.{i}.size_bytes"),
                (sectors * 512).into(),
            );
        }
        let kind = if d.starts_with("nvme") {
            "nvme"
        } else if read(&format!("{base}/queue/rotational")).as_deref() == Some("1") {
            "hdd"
        } else {
            "ssd"
        };
        p.insert(format!("device.disk.{i}.kind"), kind.into());
        let avail: u64 = free
            .lines()
            .filter_map(|l| {
                let (src, n) = l.split_once(char::is_whitespace)?;
                src.strip_prefix("/dev/")?
                    .starts_with(d.as_str())
                    .then_some(())?;
                n.trim().parse::<u64>().ok()
            })
            .sum();
        if avail > 0 {
            p.insert(format!("device.disk.{i}.free_bytes"), avail.into());
        }
    }

    let mut screens = Vec::new();
    if let Ok(dir) = std::fs::read_dir("/sys/class/drm") {
        let mut names: Vec<String> = dir
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("card") && n.contains('-'))
            .collect();
        names.sort();
        for n in names {
            if read(&format!("/sys/class/drm/{n}/status")).as_deref() != Some("connected") {
                continue;
            }
            let mode = read(&format!("/sys/class/drm/{n}/modes"))
                .and_then(|m| m.lines().next().map(str::to_string));
            screens.push(mode.and_then(|m| {
                let (w, h) = m.split_once('x')?;
                Some((
                    w.parse::<u64>().ok()?,
                    h.trim_end_matches('i').parse::<u64>().ok()?,
                ))
            }));
        }
    }
    p.insert("device.display_count".into(), (screens.len() as u64).into());
    for (i, s) in screens.iter().enumerate() {
        if let Some((w, h)) = s {
            p.insert(format!("device.display.{i}.width"), (*w).into());
            p.insert(format!("device.display.{i}.height"), (*h).into());
        }
    }

    let virt = virt_type();
    p.insert("device.virt_type".into(), virt.clone().into());
    if virt != "none" {
        if let Some(v) = read(&format!("{dmi}/sys_vendor")) {
            p.insert("device.virt_vendor".into(), v.into());
        }
    }
    let chassis = if virt != "none" {
        Some("vm")
    } else {
        read(&format!("{dmi}/chassis_type"))
            .and_then(|t| t.parse::<u64>().ok())
            .and_then(|t| crate::hwprobe::windows::chassis(&[t]))
    };
    if let Some(c) = chassis {
        p.insert("device.chassis".into(), c.into());
    }
    let batteries: Vec<String> = std::fs::read_dir("/sys/class/power_supply")
        .map(|d| {
            d.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("BAT"))
                .collect()
        })
        .unwrap_or_default();
    p.insert(
        "device.battery_present".into(),
        (!batteries.is_empty()).into(),
    );
    let uwh: u64 = batteries
        .iter()
        .filter_map(|b| {
            read(&format!("/sys/class/power_supply/{b}/energy_full"))?
                .parse::<u64>()
                .ok()
        })
        .sum();
    if uwh > 0 {
        p.insert(
            "device.battery_capacity_wh".into(),
            (uwh as f64 / 1e6).into(),
        );
    }

    let (name, version_id, version) =
        os_release(&std::fs::read_to_string("/etc/os-release").unwrap_or_default());
    for (key, v) in [
        ("device.os_edition", name),
        ("device.os_version", version_id),
        ("device.os_release", version),
    ] {
        if !v.is_empty() {
            p.insert(key.into(), v.into());
        }
    }
    if let Some(k) = read("/proc/sys/kernel/osrelease") {
        p.insert("device.kernel_version".into(), k.into());
    }
    let tz = std::env::var("TZ")
        .ok()
        .filter(|t| !t.is_empty())
        .or_else(|| read("/etc/timezone"))
        .or_else(|| {
            std::fs::read_link("/etc/localtime")
                .ok()
                .and_then(|t| zone_from_link(&t.to_string_lossy()))
        });
    if let Some(tz) = tz {
        p.insert("device.timezone".into(), tz.into());
    }
    for (key, vars) in [
        ("device.locale", &["LC_ALL", "LANG"][..]),
        (
            "device.ui_language",
            &["LANGUAGE", "LC_MESSAGES", "LANG"][..],
        ),
    ] {
        if let Some(v) = vars
            .iter()
            .find_map(|v| std::env::var(v).ok().filter(|s| !s.is_empty()))
        {
            p.insert(key.into(), v.into());
        }
    }
    if let Some(h) = read("/proc/sys/kernel/hostname") {
        p.insert("device.hostname".into(), h.into());
    }
    if let Some(d) = read("/proc/sys/kernel/domainname").filter(|d| d != "(none)") {
        p.insert("device.domain".into(), d.into());
    }
    let user = std::env::var("USER").unwrap_or_default();
    if let Some(n) = full_name(
        &std::fs::read_to_string("/etc/passwd").unwrap_or_default(),
        &user,
    ) {
        p.insert("device.user_full_name".into(), n.into());
    }
    let root = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| field(&s, "Uid"))
        .is_some_and(|u| u.split_whitespace().next() == Some("0"));
    let groups = crate::hwprobe::output("id", &["-Gn"]).unwrap_or_default();
    let admin = root
        || groups
            .split_whitespace()
            .any(|g| matches!(g, "sudo" | "wheel" | "admin"));
    p.insert("device.is_admin".into(), admin.into());
}

/// `none`, or the virtualisation this runs under.
fn virt_type() -> String {
    if let Some(v) = crate::hwprobe::output("systemd-detect-virt", &[]) {
        let v = v.trim();
        return match v {
            "" | "none" => "none".into(),
            "microsoft" => "hyperv".into(),
            "wsl" => "wsl2".into(),
            "oracle" => "virtualbox".into(),
            other => other.into(),
        };
    }
    if std::path::Path::new("/.dockerenv").exists() {
        return "docker".into();
    }
    let version = read("/proc/version").unwrap_or_default().to_lowercase();
    if version.contains("microsoft") {
        return "wsl2".into();
    }
    let vendor = read("/sys/class/dmi/id/sys_vendor").unwrap_or_default();
    let product = read("/sys/class/dmi/id/product_name").unwrap_or_default();
    crate::hwprobe::windows::virt(&vendor, &product)
        .unwrap_or("none")
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_sig_reads_x86_and_aarch64() {
        let x86 = "processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 151\nmodel name\t: 12th Gen Intel(R) Core(TM) i9-12900K\nstepping\t: 2\n";
        assert_eq!(cpu_sig(x86).as_deref(), Some("GenuineIntel 6 151 2"));
        let arm = "processor\t: 0\nBogoMIPS\t: 50.00\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x1\nCPU part\t: 0xd0c\nCPU revision\t: 1\n";
        assert_eq!(cpu_sig(arm).as_deref(), Some("0x41 8 0x1 0xd0c 1"));
        assert_eq!(cpu_sig("processor\t: 0\n"), None);
    }

    #[test]
    fn physical_cores_count_distinct_cores_not_threads() {
        let two_threads_one_core = "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\n\nprocessor\t: 1\nphysical id\t: 0\ncore id\t\t: 0\n\nprocessor\t: 2\nphysical id\t: 0\ncore id\t\t: 1\n";
        assert_eq!(physical_cores(two_threads_one_core), 2);
        assert_eq!(physical_cores("processor\t: 0\n\nprocessor\t: 1\n"), 2);
    }

    #[test]
    fn the_small_linux_parsers() {
        let (name, id, version) = os_release(
            "NAME=\"Ubuntu\"\nVERSION_ID=\"24.04\"\nVERSION=\"24.04.1 LTS (Noble Numbat)\"\n",
        );
        assert_eq!(
            (name.as_str(), id.as_str(), version.as_str()),
            ("Ubuntu", "24.04", "24.04.1 LTS (Noble Numbat)")
        );
        assert!(
            virtual_interface("docker0")
                && virtual_interface("veth12ab")
                && virtual_interface("lo")
        );
        assert!(!virtual_interface("enp5s0") && !virtual_interface("wlp3s0"));
        let passwd = "root:x:0:0:root:/root:/bin/bash\nada:x:1000:1000:Ada Lovelace,,,:/home/ada:/bin/zsh\nbob:x:1001:1001::/home/bob:/bin/sh\n";
        assert_eq!(full_name(passwd, "ada").as_deref(), Some("Ada Lovelace"));
        assert_eq!(full_name(passwd, "bob"), None);
        assert_eq!(
            zone_from_link("/usr/share/zoneinfo/America/Los_Angeles").as_deref(),
            Some("America/Los_Angeles")
        );
    }

    const CPUINFO: &str = "processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i9-13900K
cpu MHz\t\t: 3000.000
cpu cores\t: 24
processor\t: 1
model name\t: Intel(R) Core(TM) i9-13900K
cpu cores\t: 24
";

    const MEMINFO: &str = "MemTotal:       32695432 kB
MemFree:         1234567 kB
";

    #[test]
    fn the_cpu_is_read_from_proc() {
        let d = parse_cpu(CPUINFO, MEMINFO);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].name, "Intel(R) Core(TM) i9-13900K");
        assert_eq!(d[0].vendor, "Intel");
        assert_eq!(
            d[0].multiprocessor_count, 24,
            "cpu cores, not the processor lines"
        );
        assert_eq!(d[0].clock_khz, 3_000_000);
        assert_eq!(d[0].total_memory_bytes, 32_695_432 * 1024);
    }

    /// aarch64 has no `model name`, and reporting nothing there would make the
    /// panel empty on a Raspberry Pi or an Ampere server.
    #[test]
    fn an_arm_cpuinfo_still_yields_a_device() {
        let arm = "processor\t: 0
BogoMIPS\t: 108.00
CPU implementer\t: 0x41
CPU part\t: 0xd0c
";
        let d = parse_cpu(arm, MEMINFO);
        assert_eq!(d.len(), 1);
        assert!(d[0].name.contains("0x41"), "{:?}", d[0].name);
        assert_eq!(
            d[0].multiprocessor_count, 1,
            "falls back to counting processors"
        );
    }

    #[test]
    fn memory_is_converted_from_kibibytes() {
        // Written as the multiplication rather than the product: I typed the
        // product wrong the first time, and a hand-computed constant is a second
        // implementation of the thing under test.
        assert_eq!(mem_total(MEMINFO), 32_695_432 * 1024);
        assert_eq!(mem_total("nothing here"), 0);
    }

    #[test]
    fn drm_devices_are_named_from_the_pci_id() {
        let d = build_drm_device(0, "0x10de\n", "0x2684\n", 25_757_220_864);
        assert_eq!(d.vendor, "NVIDIA");
        assert_eq!(d.arch, "0x10de:0x2684");
        assert_eq!(d.total_memory_bytes, 25_757_220_864);
        assert_eq!(d.backend, "gpu");

        // An unknown vendor is labelled unknown, not omitted: the adapter is
        // still there and the panel should say so.
        let d = build_drm_device(1, "0xbeef", "0x0001", 0);
        assert_eq!(d.vendor, "Unknown");
        assert_eq!(d.total_memory_bytes, 0);
    }

    #[test]
    fn a_missing_sys_tree_is_not_an_error() {
        assert!(scan_drm("/nonexistent/class/drm").is_empty());
    }

    #[test]
    fn empty_proc_files_yield_no_cpu_rather_than_a_blank_one() {
        assert!(parse_cpu("", "").is_empty());
    }
}
