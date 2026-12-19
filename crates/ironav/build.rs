fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "windows" && target_env == "msvc" {
        // Defer loading heavy Media Foundation, Direct3D/DXGI, COM/OLE, WinRT, User32,
        // and Winsock DLLs until a command actually invokes live capture, GUI/TUI, or networking.
        // Cuts ~10-15 ms off CLI cold startup (`version`, `probe`, `capabilities`, `convert`).
        println!("cargo:rustc-link-arg-bin=ironav=delayimp.lib");
        println!("cargo:rustc-link-arg-bin=ironav=/IGNORE:4199");
        for dll in [
            "mfplat.dll",
            "mf.dll",
            "mfreadwrite.dll",
            "d3d11.dll",
            "dxgi.dll",
            "dwmapi.dll",
            "ole32.dll",
            "combase.dll",
            "oleaut32.dll",
            "user32.dll",
            "ws2_32.dll",
            "bcrypt.dll",
            "api-ms-win-core-winrt-l1-1-0.dll",
            "api-ms-win-core-winrt-string-l1-1-0.dll",
        ] {
            println!("cargo:rustc-link-arg-bin=ironav=/DELAYLOAD:{dll}");
        }
    }
}
