//! macOS: `sysctl` for the CPU, `system_profiler` for displays.
//!
//! On Apple silicon the GPU is part of the SoC and shares system memory, so it
//! reports no VRAM of its own — which is correct, not missing data, and the
//! panel showing an em dash there is the right outcome.

use crate::hwprobe::{field_str, field_u64, output, Device};

pub fn probe() -> Vec<Device> {
    let mut out = Vec::new();
    let brand = output("sysctl", &["-n", "machdep.cpu.brand_string"]).unwrap_or_default();
    let cores = output("sysctl", &["-n", "hw.physicalcpu"]).unwrap_or_default();
    let memsize = output("sysctl", &["-n", "hw.memsize"]).unwrap_or_default();
    let freq = output("sysctl", &["-n", "hw.cpufrequency_max"]).unwrap_or_default();
    out.extend(parse_cpu(&brand, &cores, &memsize, &freq));

    if let Some(json) = output("system_profiler", &["SPDisplaysDataType", "-json"]) {
        out.extend(parse_displays(&json));
    }
    out
}

pub fn parse_cpu(brand: &str, cores: &str, memsize: &str, freq_hz: &str) -> Vec<Device> {
    let name = brand.trim().to_string();
    if name.is_empty() {
        return Vec::new();
    }
    let cores = cores.trim().parse::<u32>().unwrap_or(1);
    let memory = memsize.trim().parse::<u64>().unwrap_or(0);
    // Apple silicon does not publish hw.cpufrequency_max; absent is zero, and
    // the panel omits it rather than showing 0 MHz.
    let clock_khz = freq_hz
        .trim()
        .parse::<u64>()
        .map(|hz| (hz / 1000) as u32)
        .unwrap_or(0);
    vec![Device::cpu(name, cores, clock_khz, memory)]
}

pub fn parse_displays(json: &str) -> Vec<Device> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json.trim()) else {
        return Vec::new();
    };
    let Some(items) = v["SPDisplaysDataType"].as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .enumerate()
        .filter_map(|(i, row)| {
            // `sppci_model` is the adapter name on both Intel and Apple silicon.
            let name = {
                let m = field_str(row, "sppci_model");
                if m.is_empty() {
                    field_str(row, "_name")
                } else {
                    m
                }
            };
            if name.is_empty() {
                return None;
            }
            let vram = parse_vram(&{
                let v = field_str(row, "spdisplays_vram");
                if v.is_empty() {
                    field_str(row, "spdisplays_vram_shared")
                } else {
                    v
                }
            });
            let arch = {
                let cores = field_str(row, "sppci_cores");
                if cores.is_empty() {
                    field_str(row, "spdisplays_vendor")
                } else {
                    format!("{cores} cores")
                }
            };
            Some(Device::gpu(i as u32, name, arch, vram))
        })
        .collect()
}

/// `system_profiler` reports VRAM as a human string: "8 GB", "1536 MB".
pub fn parse_vram(s: &str) -> u64 {
    let s = s.trim();
    if s.is_empty() {
        return 0;
    }
    let (num, unit) = s.split_at(s.find(|c: char| c.is_alphabetic()).unwrap_or(s.len()));
    let Ok(n) = num.trim().parse::<f64>() else {
        return 0;
    };
    let mult: f64 = match unit.trim().to_ascii_uppercase().as_str() {
        "GB" | "GIB" => 1024.0 * 1024.0 * 1024.0,
        "MB" | "MIB" => 1024.0 * 1024.0,
        "KB" | "KIB" => 1024.0,
        _ => 1.0,
    };
    (n * mult) as u64
}

// ── The device fingerprint and profile (see crate::hwprobe::device) ──────────────

/// One property from `ioreg -rd1 -c IOPlatformExpertDevice`:
/// `"IOPlatformUUID" = "…"` or `"board-id" = <"Mac-…">`.
pub fn ioreg_value(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\" = ");
    let rest = text.lines().find_map(|l| l.trim().strip_prefix(&needle))?;
    let v = rest
        .trim()
        .trim_start_matches('<')
        .trim_end_matches('>')
        .trim_matches('"')
        .trim_end_matches('\0');
    (!v.is_empty()).then(|| v.to_string())
}

/// A number from `ioreg -rn AppleSmartBattery`: `"AppleRawMaxCapacity" = 4382`.
fn ioreg_number(text: &str, key: &str) -> Option<u64> {
    ioreg_value(text, key)?.parse().ok()
}

/// `networksetup -listallhardwareports` → the MACs of physical ports. A
/// Thunderbolt bridge or Bluetooth PAN is not a machine's own adapter.
pub fn hardware_port_macs(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut port = String::new();
    for l in text.lines() {
        if let Some(p) = l.strip_prefix("Hardware Port:") {
            port = p.trim().to_string();
        } else if let Some(a) = l.strip_prefix("Ethernet Address:") {
            let skip = ["Thunderbolt Bridge", "Bluetooth PAN", "VPN", "iPhone USB"]
                .iter()
                .any(|s| port.contains(s));
            if !skip {
                out.push(a.trim().to_string());
            }
        }
    }
    out
}

/// `vm_stat` → bytes free now: free, inactive and speculative pages.
pub fn vm_available(vm_stat: &str) -> Option<u64> {
    let page = vm_stat
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    let pages = |k: &str| {
        vm_stat
            .lines()
            .find_map(|l| l.strip_prefix(k))
            .and_then(|v| v.trim().trim_end_matches('.').parse::<u64>().ok())
            .unwrap_or(0)
    };
    Some((pages("Pages free:") + pages("Pages inactive:") + pages("Pages speculative:")) * page)
}

/// `"3456 x 2234"` or `"1728 x 1117 @ 120.00Hz"` → (w, h, Hz).
pub fn screen_mode(s: &str) -> Option<(u64, u64, Option<u64>)> {
    let (dims, hz) = match s.split_once('@') {
        Some((d, h)) => (
            d,
            h.trim().trim_end_matches("Hz").trim().parse::<f64>().ok(),
        ),
        None => (s, None),
    };
    let mut it = dims
        .split('x')
        .map(|n| n.trim().split_whitespace().next().unwrap_or(""));
    let w = it.next()?.parse().ok()?;
    let h = it.next()?.parse().ok()?;
    Some((w, h, hz.map(|h| h.round() as u64)))
}

/// GPUs, Metal and screens from `system_profiler SPDisplaysDataType -json`.
pub fn apply_displays(json: &str, p: &mut crate::hwprobe::device::Profile) {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json.trim()) else {
        return;
    };
    let items = v["SPDisplaysDataType"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    p.insert("device.gpu_count".into(), (items.len() as u64).into());
    let mut screen = 0u64;
    for (i, g) in items.iter().enumerate() {
        let model = field_str(g, "sppci_model");
        p.insert(
            format!("device.gpu.{i}.vendor"),
            crate::hwprobe::vendor_of(&model).into(),
        );
        p.insert(format!("device.gpu.{i}.model"), model.into());
        let vram = parse_vram(&field_str(g, "spdisplays_vram"));
        if vram > 0 {
            p.insert(format!("device.gpu.{i}.vram_bytes"), vram.into());
        }
        let family = field_str(g, "spdisplays_mtlgpufamilysupport");
        if let Some(n) = family.strip_prefix("spdisplays_metal") {
            let metal = format!("Metal {n}");
            p.insert(format!("device.gpu.{i}.metal_family"), metal.clone().into());
            p.insert("device.metal_version".into(), metal.into());
        }
        for d in g["spdisplays_ndrvs"].as_array().into_iter().flatten() {
            let pixels = screen_mode(&field_str(d, "_spdisplays_pixels"));
            let logical = screen_mode(&field_str(d, "_spdisplays_resolution"));
            if let Some((w, h, _)) = pixels {
                p.insert(format!("device.display.{screen}.width"), w.into());
                p.insert(format!("device.display.{screen}.height"), h.into());
                if let Some((lw, _, _)) = logical.filter(|(lw, _, _)| *lw > 0) {
                    p.insert(
                        format!("device.display.{screen}.scale"),
                        (w as f64 / lw as f64).into(),
                    );
                }
            }
            if let Some(hz) = logical.and_then(|(_, _, hz)| hz) {
                p.insert(format!("device.display.{screen}.refresh_hz"), hz.into());
            }
            screen += 1;
        }
    }
    p.insert("device.display_count".into(), screen.into());
}

/// Disks from `system_profiler SPStorageDataType -json`: one per physical
/// drive, with the free space of its volumes added up.
pub fn apply_storage(json: &str, p: &mut crate::hwprobe::device::Profile) {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json.trim()) else {
        return;
    };
    let mut drives: Vec<(String, String, u64, u64)> = Vec::new();
    for vol in v["SPStorageDataType"].as_array().into_iter().flatten() {
        let drive = &vol["physical_drive"];
        let name = field_str(drive, "device_name");
        if name.is_empty() {
            continue;
        }
        let kind = match (
            field_str(drive, "medium_type").as_str(),
            field_str(drive, "protocol").as_str(),
        ) {
            ("rotational", _) => "hdd",
            (_, proto)
                if proto.contains("PCI")
                    || proto.contains("NVM")
                    || proto.contains("Apple Fabric") =>
            {
                "nvme"
            }
            _ => "ssd",
        };
        let free = field_u64(vol, "free_space_in_bytes");
        match drives.iter_mut().find(|d| d.0 == name) {
            Some(d) => d.3 += free,
            None => drives.push((name, kind.into(), field_u64(vol, "size_in_bytes"), free)),
        }
    }
    for (i, (model, kind, size, free)) in drives.into_iter().enumerate() {
        p.insert(format!("device.disk.{i}.model"), model.into());
        p.insert(format!("device.disk.{i}.kind"), kind.into());
        if size > 0 {
            p.insert(format!("device.disk.{i}.size_bytes"), size.into());
        }
        p.insert(format!("device.disk.{i}.free_bytes"), free.into());
    }
}

/// Collect the macOS half of the device profile into `p`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn device(p: &mut crate::hwprobe::device::Profile) {
    let sysctl = |k: &str| {
        output("sysctl", &["-n", k])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let platform = output("ioreg", &["-rd1", "-c", "IOPlatformExpertDevice"]).unwrap_or_default();
    for (key, prop) in [
        ("device.platform_uuid", "IOPlatformUUID"),
        ("device.platform_serial", "IOPlatformSerialNumber"),
        ("device.board_id", "board-id"),
    ] {
        if let Some(v) = ioreg_value(&platform, prop) {
            p.insert(key.into(), v.into());
        }
    }
    // Apple silicon has no board-id; its target-type plays the part.
    if !p.contains_key("device.board_id") {
        if let Some(v) = ioreg_value(&platform, "target-type") {
            p.insert("device.board_id".into(), v.into());
        }
    }
    let model = sysctl("hw.model").unwrap_or_default();
    if !model.is_empty() {
        p.insert("device.hw_model".into(), model.clone().into());
    }
    let ports = output("networksetup", &["-listallhardwareports"]).unwrap_or_default();
    let macs = hardware_port_macs(&ports);
    if let Some(m) = crate::hwprobe::device::mac_addrs(macs.iter().map(String::as_str)) {
        p.insert("device.mac_addrs".into(), m.into());
    }

    let brand = sysctl("machdep.cpu.brand_string").unwrap_or_default();
    p.insert(
        "device.cpu_vendor".into(),
        sysctl("machdep.cpu.vendor")
            .unwrap_or_else(|| "Apple".into())
            .into(),
    );
    if !brand.is_empty() {
        p.insert("device.cpu_model".into(), brand.into());
    }
    for (key, k, div) in [
        ("device.cpu_cores_physical", "hw.physicalcpu", 1),
        ("device.cpu_cores_logical", "hw.logicalcpu", 1),
        ("device.cpu_freq_max_mhz", "hw.cpufrequency_max", 1_000_000),
        ("device.ram_total_bytes", "hw.memsize", 1),
    ] {
        if let Some(n) = sysctl(k).and_then(|v| v.parse::<u64>().ok()) {
            p.insert(key.into(), (n / div).into());
        }
    }
    if let Some(a) = output("vm_stat", &[]).and_then(|s| vm_available(&s)) {
        p.insert("device.ram_available_bytes".into(), a.into());
    }
    if let Some(json) = output("system_profiler", &["SPDisplaysDataType", "-json"]) {
        apply_displays(&json, p);
    }
    if let Some(json) = output("system_profiler", &["SPStorageDataType", "-json"]) {
        apply_storage(&json, p);
    }

    let battery = output("ioreg", &["-rn", "AppleSmartBattery"]).unwrap_or_default();
    let has_battery = battery.contains("AppleSmartBattery") || battery.contains("MaxCapacity");
    p.insert("device.battery_present".into(), has_battery.into());
    if let (Some(mah), Some(mv)) = (
        ioreg_number(&battery, "AppleRawMaxCapacity")
            .or_else(|| ioreg_number(&battery, "MaxCapacity")),
        ioreg_number(&battery, "Voltage"),
    ) {
        p.insert(
            "device.battery_capacity_wh".into(),
            (mah as f64 * mv as f64 / 1e6).into(),
        );
    }
    let virt =
        sysctl("kern.hv_vmm_present").as_deref() == Some("1") || model.starts_with("VirtualMac");
    p.insert(
        "device.virt_type".into(),
        if virt { "apple-vz" } else { "none" }.into(),
    );
    p.insert(
        "device.chassis".into(),
        if virt {
            "vm"
        } else if has_battery || model.contains("Book") {
            "laptop"
        } else {
            "desktop"
        }
        .into(),
    );

    let product = output("sw_vers", &["-productVersion"]).map(|s| s.trim().to_string());
    let build = output("sw_vers", &["-buildVersion"]).map(|s| s.trim().to_string());
    if let Some(v) = product {
        let full = match build {
            Some(b) if !b.is_empty() => format!("{v} ({b})"),
            _ => v,
        };
        p.insert("device.os_version".into(), full.into());
    }
    p.insert("device.os_edition".into(), "macOS".into());
    if let Some(k) = output("uname", &["-r"]).map(|s| s.trim().to_string()) {
        p.insert("device.kernel_version".into(), k.into());
    }
    if let Some(l) =
        output("defaults", &["read", "-g", "AppleLocale"]).map(|s| s.trim().to_string())
    {
        p.insert("device.locale".into(), l.into());
    }
    if let Some(lang) = output("defaults", &["read", "-g", "AppleLanguages"]).and_then(|s| {
        s.lines()
            .map(|l| {
                l.trim()
                    .trim_matches(|c| c == '"' || c == ',' || c == '(' || c == ')')
            })
            .find(|l| !l.is_empty())
            .map(str::to_string)
    }) {
        p.insert("device.ui_language".into(), lang.into());
    }
    if let Ok(t) = std::fs::read_link("/etc/localtime") {
        if let Some(z) = crate::hwprobe::linux::zone_from_link(&t.to_string_lossy()) {
            p.insert("device.timezone".into(), z.into());
        }
    }
    if let Some(h) = output("scutil", &["--get", "LocalHostName"]).map(|s| s.trim().to_string()) {
        p.insert("device.hostname".into(), h.into());
    }
    if let Some(n) = output("id", &["-F"])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        p.insert("device.user_full_name".into(), n.into());
    }
    let groups = output("id", &["-Gn"]).unwrap_or_default();
    p.insert(
        "device.is_admin".into(),
        groups.split_whitespace().any(|g| g == "admin").into(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ioreg_values_with_and_without_brackets() {
        let io = "+-o J414cAP  <class IOPlatformExpertDevice>\n    {\n      \"IOPlatformUUID\" = \"8E4A3B2C-1D0E-4F5A-9B8C-7D6E5F4A3B2C\"\n      \"board-id\" = <\"Mac-7BA5B2D9E42DDD94\">\n      \"target-type\" = <\"J414c\">\n      \"IOPlatformSerialNumber\" = \"C02ZK0XXMD6M\"\n    }\n";
        assert_eq!(
            ioreg_value(io, "IOPlatformUUID").as_deref(),
            Some("8E4A3B2C-1D0E-4F5A-9B8C-7D6E5F4A3B2C")
        );
        assert_eq!(
            ioreg_value(io, "board-id").as_deref(),
            Some("Mac-7BA5B2D9E42DDD94")
        );
        assert_eq!(ioreg_value(io, "target-type").as_deref(), Some("J414c"));
        assert_eq!(ioreg_value(io, "missing"), None);
    }

    #[test]
    fn only_a_macs_own_ports_count() {
        let ports = "Hardware Port: Ethernet\nDevice: en0\nEthernet Address: 3c:a6:f6:01:02:03\n\nHardware Port: Wi-Fi\nDevice: en1\nEthernet Address: 3c:a6:f6:01:02:04\n\nHardware Port: Thunderbolt Bridge\nDevice: bridge0\nEthernet Address: 36:aa:bb:cc:dd:ee\n";
        assert_eq!(
            hardware_port_macs(ports),
            ["3c:a6:f6:01:02:03", "3c:a6:f6:01:02:04"]
        );
    }

    #[test]
    fn vm_stat_and_screen_modes() {
        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                               10000.\nPages active:                             99999.\nPages inactive:                            5000.\nPages speculative:                         1000.\n";
        assert_eq!(vm_available(vm), Some(16000 * 16384));
        assert_eq!(screen_mode("3456 x 2234 Retina"), Some((3456, 2234, None)));
        assert_eq!(
            screen_mode("1728 x 1117 @ 120.00Hz"),
            Some((1728, 1117, Some(120)))
        );
    }

    #[test]
    fn displays_and_storage_from_system_profiler() {
        let mut p = crate::hwprobe::device::Profile::new();
        let displays = r#"{"SPDisplaysDataType":[{"sppci_model":"Apple M3 Max","spdisplays_mtlgpufamilysupport":"spdisplays_metal3","spdisplays_ndrvs":[{"_spdisplays_pixels":"3456 x 2234","_spdisplays_resolution":"1728 x 1117 @ 120.00Hz"},{"_spdisplays_pixels":"3840 x 2160","_spdisplays_resolution":"3840 x 2160 @ 60.00Hz"}]}]}"#;
        apply_displays(displays, &mut p);
        assert_eq!(p["device.gpu.0.vendor"], "Apple");
        assert_eq!(p["device.metal_version"], "Metal 3");
        assert_eq!(p["device.display_count"], 2);
        assert_eq!(p["device.display.0.scale"], 2.0);
        assert_eq!(p["device.display.0.refresh_hz"], 120);
        assert_eq!(p["device.display.1.width"], 3840);
        let storage = r#"{"SPStorageDataType":[{"_name":"Macintosh HD","free_space_in_bytes":500,"size_in_bytes":1000,"physical_drive":{"device_name":"APPLE SSD AP1024Z","medium_type":"ssd","protocol":"Apple Fabric"}},{"_name":"Data","free_space_in_bytes":250,"size_in_bytes":1000,"physical_drive":{"device_name":"APPLE SSD AP1024Z","medium_type":"ssd","protocol":"Apple Fabric"}}]}"#;
        apply_storage(storage, &mut p);
        assert_eq!(p["device.disk.0.kind"], "nvme");
        assert_eq!(
            p["device.disk.0.free_bytes"], 750,
            "one drive, its volumes' free space added"
        );
        assert!(!p.contains_key("device.disk.1.model"));
    }

    #[test]
    fn the_cpu_is_read_from_sysctl() {
        let d = parse_cpu("Apple M3 Max\n", "14\n", "137438953472\n", "");
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].name, "Apple M3 Max");
        assert_eq!(d[0].vendor, "Apple");
        assert_eq!(d[0].multiprocessor_count, 14);
        assert_eq!(d[0].total_memory_bytes, 137_438_953_472);
        assert_eq!(
            d[0].clock_khz, 0,
            "Apple silicon does not publish a max frequency"
        );
    }

    #[test]
    fn an_intel_mac_reports_its_clock() {
        let d = parse_cpu(
            "Intel(R) Core(TM) i9-9880H CPU @ 2.30GHz",
            "8",
            "17179869184",
            "2300000000",
        );
        assert_eq!(d[0].vendor, "Intel");
        assert_eq!(d[0].clock_khz, 2_300_000);
    }

    #[test]
    fn displays_are_parsed_from_system_profiler() {
        let json = r#"{"SPDisplaysDataType":[
          {"_name":"Apple M3 Max","sppci_model":"Apple M3 Max","sppci_cores":"40"},
          {"_name":"Radeon Pro 5500M","sppci_model":"AMD Radeon Pro 5500M","spdisplays_vram":"8 GB"}
        ]}"#;
        let d = parse_displays(json);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].vendor, "Apple");
        assert_eq!(d[0].arch, "40 cores");
        assert_eq!(
            d[0].total_memory_bytes, 0,
            "unified memory has no separate VRAM"
        );
        assert_eq!(d[1].vendor, "AMD");
        assert_eq!(d[1].total_memory_bytes, 8 * 1024 * 1024 * 1024);
    }

    #[test]
    fn vram_strings_are_converted() {
        assert_eq!(parse_vram("8 GB"), 8_589_934_592);
        assert_eq!(parse_vram("1536 MB"), 1_610_612_736);
        assert_eq!(parse_vram(""), 0);
        assert_eq!(parse_vram("unknown"), 0);
    }

    #[test]
    fn malformed_output_yields_nothing() {
        assert!(parse_displays("not json").is_empty());
        assert!(parse_displays("{}").is_empty());
        assert!(parse_cpu("", "1", "1", "1").is_empty());
    }
}
