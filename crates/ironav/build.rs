fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "windows" && target_env == "msvc" {
        // Defer loading heavy Media Foundation, Direct3D/DXGI, COM/OLE and WinRT DLLs until
        // a command actually invokes live capture or the GUI. Cuts CLI cold startup
        // (`version`, `probe`, `capabilities`, `convert`).
        //
        // Never delay-load a DLL that is imported through more than one import library
        // (for example by std's raw-dylib imports and by windows-sys or winapi). The
        // linker then keeps only one library's functions in the delay-import table, and
        // the others jump into the helper with no entry and crash on first call. That
        // is why ws2_32.dll (every socket call: WSAStartup, connect, getaddrinfo) and
        // user32.dll (crossterm's GetKeyboardLayout and ToUnicodeEx) are not listed.
        // `tests::socket_calls_work_in_the_cli_binary` guards the Winsock case.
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
            "bcrypt.dll",
            "api-ms-win-core-winrt-l1-1-0.dll",
            "api-ms-win-core-winrt-string-l1-1-0.dll",
        ] {
            println!("cargo:rustc-link-arg-bin=ironav=/DELAYLOAD:{dll}");
        }
    }
}
