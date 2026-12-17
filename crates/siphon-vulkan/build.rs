//! Build-time Vulkan GLSL 4.60 shader emission via `siphon-kernels` (`laminar-core` Rust API).
//!
//! Emits Laminar's declarative Vulkan shaders into `OUT_DIR` and generates a static lookup table
//! (`laminar_shaders.rs`) plus `SIPHON_VULKAN_KERNELS_HASH` across Linux, macOS, and Windows.

use std::{env, fmt::Write as _, fs, path::PathBuf};

use siphon_kernels::{EngineTarget, ModelKernelProfile, emit::sha256_hex, emit_sources};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=SIPHON_KERNEL_PROFILE");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let shader_dir = out_dir.join("laminar_vulkan");
    let profile = ModelKernelProfile::from_env().unwrap_or_else(|err| {
        panic!("invalid SIPHON_KERNEL_PROFILE: {err}");
    });
    let units = emit_sources(&shader_dir, &EngineTarget::Vulkan, &profile)
        .unwrap_or_else(|err| panic!("siphon_kernels::emit_sources(Vulkan) failed: {err}"));

    let mut hash_input = Vec::new();
    let mut table = String::from(
        "/// Laminar-generated Vulkan 1.3 GLSL 4.60 compute shaders `(stem, glsl_source)`.\n\
         pub const LAMINAR_VULKAN_SHADERS: &[(&str, &str)] = &[\n",
    );
    for unit in &units {
        hash_input.extend_from_slice(unit.stem.as_bytes());
        hash_input.extend_from_slice(unit.source_sha256.as_bytes());
        let rel = unit
            .source_path
            .strip_prefix(&out_dir)
            .expect("emitted shader inside OUT_DIR")
            .to_string_lossy()
            .replace('\\', "/");
        let _ = writeln!(
            table,
            "    ({:?}, include_str!(concat!(env!(\"OUT_DIR\"), \"/{}\"))),",
            unit.stem, rel
        );
    }
    table.push_str("];\n");

    let manifest_rs = out_dir.join("laminar_shaders.rs");
    if fs::read(&manifest_rs).ok().as_deref() != Some(table.as_bytes()) {
        fs::write(&manifest_rs, table).expect("write laminar_shaders.rs");
    }

    let hash = &sha256_hex(&hash_input)[..16];
    println!("cargo::rustc-env=SIPHON_VULKAN_KERNELS_HASH={hash}");
}
