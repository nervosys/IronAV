//! Windows: CIM/WMI for the CPU and adapters, the registry for video memory.

use crate::hwprobe::{field_str, field_u64, json_rows, output, Device};

/// Why VRAM does not come from `Win32_VideoController.AdapterRAM`.
///
/// That property is a `uint32`, so it saturates at 4 GiB — a 24 GiB card
/// reports 4293918720 bytes, and has done for twenty years. Believing it would
/// tell someone with a 4090 that they have 4 GiB, which is precisely the
/// question the panel exists to answer, answered wrongly.
///
/// The display-class registry key carries the real figure as a `qword`, so that
/// is the primary source. `AdapterRAM` is used only as a fallback, and the
/// saturated value is treated as "unknown" rather than passed through.
pub const VRAM_NOTE: &str = "AdapterRAM is uint32 and caps at 4 GiB; qwMemorySize is authoritative";

/// The 4 GiB value a saturated `AdapterRAM` reports.
const ADAPTER_RAM_CAP: u64 = 4_293_918_720;

/// Everything in **one** PowerShell process.
///
/// Starting PowerShell costs roughly 1.5 seconds; doing it twice made the panel
/// sit on "Probing accelerators…" for over three. Both queries are cheap once
/// the runtime is up, so the spawn is the whole cost and one is half of two.
const ALL_PS: &str = r#"
$ErrorActionPreference='SilentlyContinue'
$c = Get-CimInstance Win32_Processor | Select-Object -First 1
$m = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
$cpu = [pscustomobject]@{
  Name = $c.Name
  Cores = $c.NumberOfCores
  MaxClockMHz = $c.MaxClockSpeed
  TotalMemory = [string]$m
}
$reg = Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' |
  ForEach-Object { Get-ItemProperty $_.PSPath } |
  Where-Object { $_.DriverDesc }
$gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object {
  $name = $_.Name
  $match = $reg | Where-Object { $_.DriverDesc -eq $name } | Select-Object -First 1
  [pscustomobject]@{
    Name = $name
    DriverVersion = $_.DriverVersion
    AdapterRAM = [string]$_.AdapterRAM
    QwMemorySize = [string]$match.'HardwareInformation.qwMemorySize'
  }
})
[pscustomobject]@{ Cpu = $cpu; Gpus = $gpus } | ConvertTo-Json -Depth 4 -Compress
"#;

/// Kept for the adapters-only path used by the tests and by callers that want
/// just the GPU list.
#[allow(dead_code)]
const ADAPTERS_PS: &str = r#"
$ErrorActionPreference='SilentlyContinue'
$reg = Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' |
  ForEach-Object { Get-ItemProperty $_.PSPath } |
  Where-Object { $_.DriverDesc }
Get-CimInstance Win32_VideoController | ForEach-Object {
  $name = $_.Name
  $match = $reg | Where-Object { $_.DriverDesc -eq $name } | Select-Object -First 1
  [pscustomobject]@{
    Name = $name
    DriverVersion = $_.DriverVersion
    AdapterRAM = [string]$_.AdapterRAM
    QwMemorySize = [string]$match.'HardwareInformation.qwMemorySize'
  }
} | ConvertTo-Json -Compress
"#;

const CPU_PS: &str = r#"
$ErrorActionPreference='SilentlyContinue'
$c = Get-CimInstance Win32_Processor | Select-Object -First 1
$m = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
[pscustomobject]@{
  Name = $c.Name
  Cores = $c.NumberOfCores
  MaxClockMHz = $c.MaxClockSpeed
  TotalMemory = [string]$m
} | ConvertTo-Json -Compress
"#;

/// PowerShell by its full path under `%SystemRoot%`, not looked up on `PATH`, since IronAV runs in
/// directories it does not control. (IronAV's one change to Rodeo's copy, which runs `powershell`.)
fn powershell() -> String {
    let root = std::env::var("SystemRoot").ok().filter(|r| !r.is_empty()).unwrap_or_else(|| r"C:\Windows".into());
    format!(r"{root}\System32\WindowsPowerShell\v1.0\powershell.exe")
}

pub fn probe() -> Vec<Device> {
    match output(
        &powershell(),
        &["-NoProfile", "-NonInteractive", "-Command", ALL_PS],
    ) {
        Some(text) => parse_all(&text),
        None => Vec::new(),
    }
}

/// Split the combined payload into CPU and adapters.
pub fn parse_all(text: &str) -> Vec<Device> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(text.trim()) else {
        return Vec::new();
    };
    let mut out = parse_cpu(&v["Cpu"].to_string());
    out.extend(parse_adapters(&v["Gpus"].to_string()));
    out
}

pub fn parse_cpu(text: &str) -> Vec<Device> {
    json_rows(text)
        .into_iter()
        .filter_map(|row| {
            let name = field_str(&row, "Name");
            if name.is_empty() {
                return None;
            }
            let cores = field_u64(&row, "Cores") as u32;
            let clock_khz = (field_u64(&row, "MaxClockMHz") * 1000) as u32;
            Some(Device::cpu(
                name,
                cores,
                clock_khz,
                field_u64(&row, "TotalMemory"),
            ))
        })
        .collect()
}

pub fn parse_adapters(text: &str) -> Vec<Device> {
    json_rows(text)
        .into_iter()
        .enumerate()
        .filter_map(|(i, row)| {
            let name = field_str(&row, "Name");
            if name.is_empty() {
                return None;
            }
            Some(Device::gpu(
                i as u32,
                name,
                field_str(&row, "DriverVersion"),
                vram(
                    field_u64(&row, "QwMemorySize"),
                    field_u64(&row, "AdapterRAM"),
                ),
            ))
        })
        .collect()
}

/// Pick the trustworthy figure. See [`VRAM_NOTE`].
pub fn vram(qw_memory_size: u64, adapter_ram: u64) -> u64 {
    if qw_memory_size > 0 {
        return qw_memory_size;
    }
    // A saturated AdapterRAM is not a measurement; report unknown instead of a
    // number that is wrong for every card larger than 4 GiB.
    if adapter_ram == ADAPTER_RAM_CAP {
        return 0;
    }
    adapter_ram
}

// ── The device fingerprint and profile (see crate::hwprobe::device) ──────────────

/// Everything the device profile needs from Windows, in one PowerShell.
///
/// Each source is its own `try`: a machine without a TPM, a battery or a
/// second disk answers without that part, never with nothing. The display
/// modes come from `EnumDisplaySettings`, because `Win32_VideoController`
/// holds one mode per adapter however many screens it drives.
///
/// CIM classes only, no cmdlet modules: `Get-NetAdapter`, the Storage cmdlets
/// and an `[adsi]` lookup took 27 s between them on a workstation, where the
/// CIM classes they wrap answer in about one.
const DEVICE_PS: &str = r#"
$ErrorActionPreference='SilentlyContinue'
function Try-Get($block) { try { & $block } catch { $null } }
$cs   = Get-CimInstance Win32_ComputerSystem
$csp  = Get-CimInstance Win32_ComputerSystemProduct
$bb   = Get-CimInstance Win32_BaseBoard | Select-Object -First 1
$bios = Get-CimInstance Win32_BIOS
$os   = Get-CimInstance Win32_OperatingSystem
$cpu  = Get-CimInstance Win32_Processor | Select-Object -First 1
$enc  = Get-CimInstance Win32_SystemEnclosure | Select-Object -First 1
$cv   = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
$guid = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Cryptography').MachineGuid
$sysDisk = Try-Get {
  $ld = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$env:SystemDrive'"
  $part = Get-CimAssociatedInstance -InputObject $ld -ResultClassName Win32_DiskPartition | Select-Object -First 1
  Get-CimAssociatedInstance -InputObject $part -ResultClassName Win32_DiskDrive | Select-Object -First 1
}
$tpm = Try-Get { (Get-TpmEndorsementKeyInfo -HashAlgorithm Sha256 -ErrorAction Stop).PublicKeyHash }
$reg = Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' |
  ForEach-Object { Get-ItemProperty $_.PSPath } | Where-Object { $_.DriverDesc }
$gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object {
  $name = $_.Name
  $match = $reg | Where-Object { $_.DriverDesc -eq $name } | Select-Object -First 1
  [pscustomobject]@{ Name = $name; DriverVersion = $_.DriverVersion; AdapterRAM = [string]$_.AdapterRAM
    QwMemorySize = [string]$match.'HardwareInformation.qwMemorySize'; Pnp = $_.PNPDeviceID }
})
$free = @{}
Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | ForEach-Object {
  $p = Get-CimAssociatedInstance -InputObject $_ -ResultClassName Win32_DiskPartition | Select-Object -First 1
  if ($p) { $free[[int]$p.DiskIndex] += [uint64]$_.FreeSpace }
}
$msft = @{}
Get-CimInstance -Namespace root\Microsoft\Windows\Storage -ClassName MSFT_PhysicalDisk |
  ForEach-Object { $msft[[int]$_.DeviceId] = $_ }
$disks = @(Get-CimInstance Win32_DiskDrive | Sort-Object Index | ForEach-Object {
  $m = $msft[[int]$_.Index]
  [pscustomobject]@{ Model = $_.Model; Size = [string]$_.Size; MediaType = [string]$m.MediaType
    BusType = [string]$m.BusType; Free = [string]$free[[int]$_.Index] }
})
# Built-in adapters only (PCI, or ACPI on SoC machines): USB tethering, docks
# and Bluetooth come and go, and an unstable adapter poisons matching.
$macs = @(Get-CimInstance Win32_NetworkAdapter -Filter "PhysicalAdapter=True" |
  Where-Object { $_.MACAddress -and $_.PNPDeviceID -match '^(PCI|ACPI)\\' } | ForEach-Object { $_.MACAddress })
$mem = @(Get-CimInstance Win32_PhysicalMemory | ForEach-Object { [pscustomobject]@{ Speed = $_.ConfiguredClockSpeed } })
# A UPS reports itself as a battery too: lead-acid (chemistry 3), by name.
$bat = @(Get-CimInstance Win32_Battery | Where-Object { $_.Chemistry -ne 3 -and $_.Name -notmatch 'UPS' }).Count
$mwh = if ($bat -gt 0) { (Get-CimInstance -Namespace root\wmi BatteryFullChargedCapacity | Measure-Object FullChargedCapacity -Sum).Sum } else { $null }
$displays = @()
try {
  Add-Type -ErrorAction Stop -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class NvsDisplayMode {
  [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
  public struct DEVMODE {
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string dmDeviceName;
    public short dmSpecVersion, dmDriverVersion, dmSize, dmDriverExtra; public int dmFields;
    public int dmPositionX, dmPositionY, dmDisplayOrientation, dmDisplayFixedOutput;
    public short dmColor, dmDuplex, dmYResolution, dmTTOption, dmCollate;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string dmFormName;
    public short dmLogPixels; public int dmBitsPerPel, dmPelsWidth, dmPelsHeight, dmDisplayFlags, dmDisplayFrequency;
    public int dmICMMethod, dmICMIntent, dmMediaType, dmDitherType, dmReserved1, dmReserved2, dmPanningWidth, dmPanningHeight;
  }
  [DllImport("user32.dll", CharSet = CharSet.Unicode)]
  public static extern bool EnumDisplaySettings(string name, int mode, ref DEVMODE dm);
}
'@
  Add-Type -AssemblyName System.Windows.Forms
  $displays = @([System.Windows.Forms.Screen]::AllScreens | ForEach-Object {
    $dm = New-Object NvsDisplayMode+DEVMODE
    $dm.dmSize = [System.Runtime.InteropServices.Marshal]::SizeOf($dm)
    [void][NvsDisplayMode]::EnumDisplaySettings($_.DeviceName, -1, [ref]$dm)
    [pscustomobject]@{ Width = $dm.dmPelsWidth; Height = $dm.dmPelsHeight; Hz = $dm.dmDisplayFrequency; Primary = $_.Primary }
  })
} catch {}
$dpi = (Get-ItemProperty 'HKCU:\Control Panel\Desktop\WindowMetrics').AppliedDPI
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
  [Security.Principal.WindowsBuiltInRole]::Administrator)
$full = (Get-CimInstance Win32_UserAccount -Filter "LocalAccount=True AND Name='$env:USERNAME'").FullName
[pscustomobject]@{
  SmbiosUuid = $csp.UUID; MachineGuid = $guid; BoardSerial = $bb.SerialNumber; BiosSerial = $bios.SerialNumber
  DiskSerial = $sysDisk.SerialNumber; CpuId = $cpu.ProcessorId; TpmEk = $tpm; Macs = $macs
  CpuVendor = $cpu.Manufacturer; CpuModel = $cpu.Name; CoresPhysical = $cpu.NumberOfCores
  CoresLogical = $cpu.NumberOfLogicalProcessors; CpuMaxMHz = $cpu.MaxClockSpeed
  RamTotal = [string]$cs.TotalPhysicalMemory; RamFreeKB = [string]$os.FreePhysicalMemory; RamModules = $mem
  Gpus = $gpus; Disks = $disks; Displays = $displays; AppliedDpi = $dpi
  ChassisTypes = @($enc.ChassisTypes); Batteries = $bat; BatteryMWh = [string]$mwh
  Caption = $os.Caption; Version = $os.Version; Ubr = $cv.UBR; DisplayVersion = $cv.DisplayVersion
  Locale = (Get-Culture).Name; TimeZone = (Get-TimeZone).Id; UiLanguage = (Get-UICulture).Name
  Hostname = $env:COMPUTERNAME; FullName = $full; PartOfDomain = $cs.PartOfDomain; Domain = $cs.Domain
  Workgroup = $cs.Workgroup; IsAdmin = $admin; Manufacturer = $cs.Manufacturer; Model = $cs.Model
} | ConvertTo-Json -Depth 4 -Compress
"#;

/// Collect the Windows half of the device profile into `p`.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn device(p: &mut crate::hwprobe::device::Profile) {
    if let Some(text) = output(
        &powershell(),
        &["-NoProfile", "-NonInteractive", "-Command", DEVICE_PS],
    ) {
        parse_device(&text, p);
    }
}

/// `10.0.26200` and update build `7462` → `10.0.26200.7462`; the edition is
/// the caption less its `Microsoft ` prefix. Pinned in the shared vector's
/// `formats`, since IronMonitor reads the same sources.
pub fn os_version(caption: &str, version: &str, ubr: u64) -> (String, String) {
    let version = if ubr > 0 {
        format!("{version}.{ubr}")
    } else {
        version.to_string()
    };
    let edition = caption
        .trim()
        .strip_prefix("Microsoft ")
        .unwrap_or(caption.trim())
        .to_string();
    (version, edition)
}

/// SMBIOS chassis types → `desktop` / `laptop` / `server`; `None` for the
/// types that say nothing (other, unknown).
pub fn chassis(types: &[u64]) -> Option<&'static str> {
    types.iter().find_map(|t| match t {
        3 | 4 | 5 | 6 | 7 | 13 | 15 | 16 | 24 | 35 | 36 => Some("desktop"),
        8 | 9 | 10 | 11 | 12 | 14 | 18 | 21 | 30 | 31 | 32 => Some("laptop"),
        17 | 22 | 23 | 25 | 28 | 29 => Some("server"),
        _ => None,
    })
}

/// The hypervisor a guest's own SMBIOS names, or `None` on bare metal.
pub fn virt(manufacturer: &str, model: &str) -> Option<&'static str> {
    let (m, md) = (
        manufacturer.to_ascii_lowercase(),
        model.to_ascii_lowercase(),
    );
    if md == "virtual machine" && m.contains("microsoft") {
        Some("hyperv")
    } else if m.contains("vmware") || md.starts_with("vmware") {
        Some("vmware")
    } else if m.contains("qemu") || md.contains("kvm") || md.starts_with("standard pc") {
        Some("kvm")
    } else if m.contains("innotek") || md.contains("virtualbox") {
        Some("virtualbox")
    } else if m.contains("xen") {
        Some("xen")
    } else {
        None
    }
}

/// `PCI\VEN_10DE&DEV_2203&SUBSYS…` → `10de:2203`.
pub fn pci_id(pnp: &str) -> Option<String> {
    let up = pnp.to_ascii_uppercase();
    let ven = up.split("VEN_").nth(1)?.get(..4)?;
    let dev = up.split("DEV_").nth(1)?.get(..4)?;
    Some(format!(
        "{}:{}",
        ven.to_ascii_lowercase(),
        dev.to_ascii_lowercase()
    ))
}

/// The pure half of [`device`], over the script's JSON.
pub fn parse_device(text: &str, p: &mut crate::hwprobe::device::Profile) {
    use serde_json::Value;
    let Ok(v) = serde_json::from_str::<Value>(text.trim()) else {
        return;
    };
    let put_str = |p: &mut crate::hwprobe::device::Profile, key: &str, field: &str| {
        let s = field_str(&v, field);
        if !s.is_empty() {
            p.insert(key.to_string(), s.into());
        }
    };
    // Identity, as reported: device::settle_identity decides what is one.
    for (key, field) in [
        ("device.smbios_uuid", "SmbiosUuid"),
        ("device.machine_guid", "MachineGuid"),
        ("device.board_serial", "BoardSerial"),
        ("device.bios_serial", "BiosSerial"),
        ("device.disk_serial", "DiskSerial"),
        ("device.cpu_id", "CpuId"),
        ("device.tpm_ek", "TpmEk"),
        ("device.cpu_vendor", "CpuVendor"),
        ("device.cpu_model", "CpuModel"),
        ("device.locale", "Locale"),
        ("device.timezone", "TimeZone"),
        ("device.ui_language", "UiLanguage"),
        ("device.hostname", "Hostname"),
        ("device.user_full_name", "FullName"),
    ] {
        put_str(p, key, field);
    }
    let macs: Vec<String> = json_rows(&v["Macs"].to_string())
        .iter()
        .filter_map(|m| m.as_str().map(str::to_string))
        .collect();
    if let Some(m) = crate::hwprobe::device::mac_addrs(macs.iter().map(String::as_str)) {
        p.insert("device.mac_addrs".into(), m.into());
    }
    for (key, field) in [
        ("device.cpu_cores_physical", "CoresPhysical"),
        ("device.cpu_cores_logical", "CoresLogical"),
        ("device.cpu_freq_max_mhz", "CpuMaxMHz"),
        ("device.ram_total_bytes", "RamTotal"),
    ] {
        let n = field_u64(&v, field);
        if n > 0 {
            p.insert(key.into(), n.into());
        }
    }
    let free_kb = field_u64(&v, "RamFreeKB");
    if free_kb > 0 {
        p.insert("device.ram_available_bytes".into(), (free_kb * 1024).into());
    }
    let modules = json_rows(&v["RamModules"].to_string());
    if !modules.is_empty() {
        p.insert("device.ram_modules".into(), (modules.len() as u64).into());
        let speed = modules
            .iter()
            .map(|m| field_u64(m, "Speed"))
            .max()
            .unwrap_or(0);
        if speed > 0 {
            p.insert("device.ram_speed_mhz".into(), speed.into());
        }
    }
    let gpus = json_rows(&v["Gpus"].to_string());
    p.insert("device.gpu_count".into(), (gpus.len() as u64).into());
    for (i, g) in gpus.iter().enumerate() {
        let name = field_str(g, "Name");
        p.insert(
            format!("device.gpu.{i}.vendor"),
            crate::hwprobe::vendor_of(&name).into(),
        );
        p.insert(format!("device.gpu.{i}.model"), name.into());
        let vram = vram(field_u64(g, "QwMemorySize"), field_u64(g, "AdapterRAM"));
        if vram > 0 {
            p.insert(format!("device.gpu.{i}.vram_bytes"), vram.into());
        }
        let driver = field_str(g, "DriverVersion");
        if !driver.is_empty() {
            p.insert(format!("device.gpu.{i}.driver_version"), driver.into());
        }
        if let Some(id) = pci_id(&field_str(g, "Pnp")) {
            p.insert(format!("device.gpu.{i}.pci_id"), id.into());
        }
    }
    for (i, d) in json_rows(&v["Disks"].to_string()).iter().enumerate() {
        p.insert(
            format!("device.disk.{i}.model"),
            field_str(d, "Model").into(),
        );
        let size = field_u64(d, "Size");
        if size > 0 {
            p.insert(format!("device.disk.{i}.size_bytes"), size.into());
        }
        let kind = match (
            field_str(d, "BusType").as_str(),
            field_str(d, "MediaType").as_str(),
        ) {
            ("NVMe", _) | ("17", _) => Some("nvme"),
            (_, "SSD") | (_, "4") => Some("ssd"),
            (_, "HDD") | (_, "3") => Some("hdd"),
            _ => None,
        };
        if let Some(kind) = kind {
            p.insert(format!("device.disk.{i}.kind"), kind.into());
        }
        if !field_str(d, "Free").is_empty() {
            p.insert(
                format!("device.disk.{i}.free_bytes"),
                field_u64(d, "Free").into(),
            );
        }
    }
    let displays = json_rows(&v["Displays"].to_string());
    p.insert(
        "device.display_count".into(),
        (displays.len() as u64).into(),
    );
    let dpi = field_u64(&v, "AppliedDpi");
    for (i, d) in displays.iter().enumerate() {
        for (key, field) in [
            ("width", "Width"),
            ("height", "Height"),
            ("refresh_hz", "Hz"),
        ] {
            let n = field_u64(d, field);
            if n > 0 {
                p.insert(format!("device.display.{i}.{key}"), n.into());
            }
        }
        // Windows keeps one scale per user for the primary screen; the others
        // may differ and are not claimed.
        if dpi > 0 && d["Primary"].as_bool() == Some(true) {
            p.insert(
                format!("device.display.{i}.scale"),
                (dpi as f64 / 96.0).into(),
            );
        }
    }
    let virt_type = virt(&field_str(&v, "Manufacturer"), &field_str(&v, "Model"));
    let types: Vec<u64> = json_rows(&v["ChassisTypes"].to_string())
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    if let Some(c) = virt_type.map(|_| "vm").or_else(|| chassis(&types)) {
        p.insert("device.chassis".into(), c.into());
    }
    p.insert(
        "device.virt_type".into(),
        virt_type.unwrap_or("none").into(),
    );
    if virt_type.is_some() {
        p.insert(
            "device.virt_vendor".into(),
            field_str(&v, "Manufacturer").into(),
        );
    }
    p.insert(
        "device.battery_present".into(),
        (field_u64(&v, "Batteries") > 0).into(),
    );
    let mwh = field_u64(&v, "BatteryMWh");
    if mwh > 0 {
        p.insert(
            "device.battery_capacity_wh".into(),
            (mwh as f64 / 1000.0).into(),
        );
    }
    let (version, edition) = os_version(
        &field_str(&v, "Caption"),
        &field_str(&v, "Version"),
        field_u64(&v, "Ubr"),
    );
    if !version.is_empty() {
        p.insert(
            "device.kernel_version".into(),
            field_str(&v, "Version").into(),
        );
        p.insert("device.os_version".into(), version.into());
    }
    if !edition.is_empty() {
        p.insert("device.os_edition".into(), edition.into());
    }
    let display_version = field_str(&v, "DisplayVersion");
    if !display_version.is_empty() {
        p.insert("device.os_release".into(), display_version.into());
    }
    if v["PartOfDomain"].as_bool() == Some(true) {
        put_str(p, "device.domain", "Domain");
    } else {
        put_str(p, "device.workgroup", "Workgroup");
    }
    if let Some(admin) = v["IsAdmin"].as_bool() {
        p.insert("device.is_admin".into(), admin.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic, in the script's shape: a real capture would put a machine's
    /// serial numbers in the repository.
    const DEVICE_SAMPLE: &str = r#"{"SmbiosUuid":"4C4C4544-0042-3510-8052-B4C04F4E3732","MachineGuid":"9f1e3a52-7c0d-4b8e-a1f2-3d4c5b6a7980","BoardSerial":"To be filled by O.E.M.","BiosSerial":"PF2K9X0L","DiskSerial":"0025_3881_31B2_8F26.","CpuId":"BFEBFBFF000906EA","TpmEk":null,"Macs":["A4-BB-6D-12-34-56","00-1A-2B-3C-4D-5E"],"CpuVendor":"AuthenticAMD","CpuModel":"AMD Ryzen 9 7950X 16-Core Processor","CoresPhysical":16,"CoresLogical":32,"CpuMaxMHz":4501,"RamTotal":"68719476736","RamFreeKB":"33554432","RamModules":[{"Speed":4800},{"Speed":6000}],"Gpus":[{"Name":"NVIDIA GeForce RTX 3090 Ti","DriverVersion":"32.0.15.8157","AdapterRAM":"4293918720","QwMemorySize":"25769803776","Pnp":"PCI\\VEN_10DE&DEV_2203&SUBSYS_88701043&REV_A1\\4&1"}],"Disks":[{"Model":"Samsung SSD 990 PRO 2TB","Size":"2000398934016","MediaType":"SSD","BusType":"NVMe","Free":"812345678901"},{"Model":"ST4000DM004","Size":"4000787030016","MediaType":"HDD","BusType":"SATA","Free":"1000"}],"Displays":{"Width":3840,"Height":2160,"Hz":144,"Primary":true},"AppliedDpi":144,"ChassisTypes":3,"Batteries":0,"BatteryMWh":"","Caption":"Microsoft Windows 11 Pro","Version":"10.0.26200","Ubr":7462,"DisplayVersion":"25H2","Locale":"en-US","TimeZone":"Pacific Standard Time","UiLanguage":"en-US","Hostname":"WORKSTATION-1","FullName":"","PartOfDomain":false,"Domain":"WORKGROUP","Workgroup":"WORKGROUP","IsAdmin":false,"Manufacturer":"ASUS","Model":"System Product Name"}"#;

    #[test]
    fn the_device_script_output_becomes_the_profile() {
        let mut p = crate::hwprobe::device::Profile::new();
        parse_device(DEVICE_SAMPLE, &mut p);
        crate::hwprobe::device::settle_identity(&mut p);
        let s = |k: &str| p[k].as_str().unwrap_or_default().to_string();
        assert_eq!(
            s("device.smbios_uuid"),
            "4C4C4544-0042-3510-8052-B4C04F4E3732"
        );
        assert!(
            !p.contains_key("device.board_serial"),
            "a placeholder is not identity"
        );
        assert_eq!(
            s("device.placeholder.board_serial"),
            "To be filled by O.E.M."
        );
        assert!(!p.contains_key("device.tpm_ek"));
        assert_eq!(s("device.mac_addrs"), "00:1a:2b:3c:4d:5e,a4:bb:6d:12:34:56");
        assert_eq!(p["device.cpu_cores_logical"], 32);
        assert_eq!(p["device.ram_available_bytes"], 33_554_432u64 * 1024);
        assert_eq!(p["device.ram_speed_mhz"], 6000);
        assert_eq!(p["device.ram_modules"], 2);
        assert_eq!(p["device.gpu_count"], 1);
        assert_eq!(s("device.gpu.0.vendor"), "NVIDIA");
        assert_eq!(p["device.gpu.0.vram_bytes"], 25_769_803_776u64);
        assert_eq!(s("device.gpu.0.pci_id"), "10de:2203");
        assert_eq!(s("device.disk.0.kind"), "nvme");
        assert_eq!(s("device.disk.1.kind"), "hdd");
        assert_eq!(
            p["device.display_count"], 1,
            "one screen arrives as an object"
        );
        assert_eq!(p["device.display.0.refresh_hz"], 144);
        assert_eq!(p["device.display.0.scale"], 1.5);
        assert_eq!(s("device.chassis"), "desktop");
        assert_eq!(s("device.virt_type"), "none");
        assert_eq!(p["device.battery_present"], false);
        assert!(!p.contains_key("device.battery_capacity_wh"));
        assert_eq!(s("device.os_version"), "10.0.26200.7462");
        assert_eq!(s("device.os_edition"), "Windows 11 Pro");
        assert_eq!(s("device.os_release"), "25H2");
        assert_eq!(s("device.workgroup"), "WORKGROUP");
        assert!(!p.contains_key("device.domain"));
        assert!(
            !p.contains_key("device.user_full_name"),
            "an empty name is not sent"
        );
        assert_eq!(p["device.is_admin"], false);
    }

    #[test]
    fn a_guest_says_which_hypervisor_it_is_under() {
        assert_eq!(
            virt("Microsoft Corporation", "Virtual Machine"),
            Some("hyperv")
        );
        assert_eq!(virt("VMware, Inc.", "VMware7,1"), Some("vmware"));
        assert_eq!(virt("QEMU", "Standard PC (Q35 + ICH9, 2009)"), Some("kvm"));
        assert_eq!(virt("Microsoft Corporation", "Surface Laptop 5"), None);
        assert_eq!(chassis(&[2, 10]), Some("laptop"));
        assert_eq!(chassis(&[1, 2]), None);
    }

    /// Captured from `Get-CimInstance Win32_VideoController` on a machine with
    /// a discrete card and the integrated display adapter.
    const ADAPTERS: &str = r#"[
      {"Name":"NVIDIA GeForce RTX 4090","DriverVersion":"31.0.15.3699",
       "AdapterRAM":"4293918720","QwMemorySize":"25757220864"},
      {"Name":"Intel(R) UHD Graphics 770","DriverVersion":"31.0.101.4502",
       "AdapterRAM":"1073741824","QwMemorySize":""}
    ]"#;

    const CPU: &str = r#"{"Name":"AMD Ryzen 9 7950X 16-Core Processor",
      "Cores":16,"MaxClockMHz":4501,"TotalMemory":"68719476736"}"#;

    #[test]
    fn adapters_are_parsed_with_vendor_and_driver() {
        let d = parse_adapters(ADAPTERS);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(d[0].vendor, "NVIDIA");
        assert_eq!(d[0].backend, "gpu");
        assert_eq!(d[0].arch, "31.0.15.3699");
        assert_eq!(d[1].vendor, "Intel");
        assert_eq!(d[1].ordinal, 1);
    }

    /// The bug this module exists to avoid: a 24 GiB card reported as 4 GiB.
    #[test]
    fn vram_comes_from_the_registry_not_the_saturated_wmi_field() {
        let d = parse_adapters(ADAPTERS);
        assert_eq!(
            d[0].total_memory_bytes, 25_757_220_864,
            "the 4090's VRAM must come from qwMemorySize, not the capped AdapterRAM"
        );
        // The integrated adapter has no registry entry, and its AdapterRAM is
        // below the cap, so it is believable and used.
        assert_eq!(d[1].total_memory_bytes, 1_073_741_824);
    }

    #[test]
    fn a_saturated_adapter_ram_with_no_registry_value_is_unknown_not_four_gigabytes() {
        assert_eq!(vram(0, ADAPTER_RAM_CAP), 0);
        assert_eq!(vram(0, 2_147_483_648), 2_147_483_648);
        assert_eq!(vram(25_757_220_864, ADAPTER_RAM_CAP), 25_757_220_864);
    }

    #[test]
    fn the_cpu_is_parsed_with_cores_clock_and_system_memory() {
        let d = parse_cpu(CPU);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].backend, "cpu");
        assert_eq!(d[0].vendor, "AMD");
        assert_eq!(d[0].multiprocessor_count, 16);
        assert_eq!(d[0].clock_khz, 4_501_000);
        assert_eq!(d[0].total_memory_bytes, 68_719_476_736);
    }

    #[test]
    fn empty_or_broken_output_yields_nothing_rather_than_a_bogus_device() {
        assert!(parse_adapters("").is_empty());
        assert!(parse_adapters("null").is_empty());
        assert!(parse_cpu(r#"{"Name":""}"#).is_empty());
    }

    /// A single adapter comes back as an object, not an array.
    /// The combined single-spawn payload, which is what `probe` actually reads.
    #[test]
    fn the_combined_payload_yields_the_cpu_and_every_adapter() {
        let combined = format!(r#"{{"Cpu":{CPU},"Gpus":{ADAPTERS}}}"#);
        let d = parse_all(&combined);
        assert_eq!(d.len(), 3, "one CPU and two adapters: {d:?}");
        assert_eq!(d[0].backend, "cpu");
        assert_eq!(d[1].backend, "gpu");
        assert_eq!(d[1].total_memory_bytes, 25_757_220_864);
        // Ordinals are per-adapter and must not inherit the CPU's slot.
        assert_eq!(d[1].ordinal, 0);
        assert_eq!(d[2].ordinal, 1);
    }

    #[test]
    fn a_combined_payload_missing_a_half_still_yields_the_other() {
        let only_cpu = format!(r#"{{"Cpu":{CPU},"Gpus":[]}}"#);
        assert_eq!(parse_all(&only_cpu).len(), 1);
        let only_gpus = format!(r#"{{"Cpu":null,"Gpus":{ADAPTERS}}}"#);
        assert_eq!(parse_all(&only_gpus).len(), 2);
        assert!(parse_all("garbage").is_empty());
    }

    #[test]
    fn one_adapter_is_still_found() {
        let one = r#"{"Name":"NVIDIA GeForce RTX 3060","DriverVersion":"1.2","AdapterRAM":"0","QwMemorySize":"12884901888"}"#;
        let d = parse_adapters(one);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].total_memory_bytes, 12_884_901_888);
    }
}
