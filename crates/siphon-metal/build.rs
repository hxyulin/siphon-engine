//! Build script for `siphon-metal`.
//!
//! On macOS targets, compiles the Objective-C ARC Metal bridge (`src/metal_bridge.m`) and links
//! against the system `Metal` and `Foundation` frameworks. On non-macOS targets (e.g. Linux),
//! does nothing so the crate builds cleanly as a portable stub.

fn main() {
    println!("cargo:rerun-if-changed=src/metal_bridge.m");
    println!("cargo:rerun-if-changed=src/kernels.metal");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        cc::Build::new()
            .file("src/metal_bridge.m")
            .flag("-fobjc-arc")
            .flag("-O2")
            .flag("-Wall")
            .flag("-Wextra")
            .compile("siphon_metal_bridge");

        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
