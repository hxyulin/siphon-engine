//! Build-time CPU C++20 SIMD kernel emission via `siphon-kernels` (`laminar-core` Rust API).
//!
//! Emits Laminar's declarative NEON / AVX2 / AVX-512 C++20 sources into `OUT_DIR` and exports
//! `SIPHON_CPU_KERNELS_HASH` plus a static source manifest (`laminar_cpu_kernels.rs`).

use std::{env, fmt::Write as _, fs, path::PathBuf};

use siphon_kernels::{CpuSimd, EngineTarget, ModelKernelProfile, emit::sha256_hex, emit_sources};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=SIPHON_KERNEL_PROFILE");
    println!("cargo::rerun-if-env-changed=SIPHON_CPU_SIMD");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let simd = match env::var("SIPHON_CPU_SIMD")
        .ok()
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("neon") => CpuSimd::Neon,
        Some("avx2") => CpuSimd::Avx2,
        Some("avx512" | "avx-512") => CpuSimd::Avx512,
        _ => match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
            Ok("aarch64") => CpuSimd::Neon,
            _ => CpuSimd::Avx2,
        },
    };
    let target = EngineTarget::Cpu { simd };
    let profile = ModelKernelProfile::from_env().unwrap_or_else(|err| {
        panic!("invalid SIPHON_KERNEL_PROFILE: {err}");
    });
    let kernel_dir = out_dir.join("laminar_cpu");
    let units = emit_sources(&kernel_dir, &target, &profile)
        .unwrap_or_else(|err| panic!("siphon_kernels::emit_sources(Cpu) failed: {err}"));

    let mut hash_input = Vec::new();
    let mut table = String::from(
        "/// Laminar-generated C++20 SIMD kernel sources `(stem, cpp_source)`.\n\
         pub const LAMINAR_CPU_KERNELS: &[(&str, &str)] = &[\n",
    );
    for unit in &units {
        hash_input.extend_from_slice(unit.stem.as_bytes());
        hash_input.extend_from_slice(unit.source_sha256.as_bytes());
        let rel = unit
            .source_path
            .strip_prefix(&out_dir)
            .expect("emitted cpu source inside OUT_DIR")
            .to_string_lossy()
            .replace('\\', "/");
        let _ = writeln!(
            table,
            "    ({:?}, include_str!(concat!(env!(\"OUT_DIR\"), \"/{}\"))),",
            unit.stem, rel
        );
    }
    table.push_str("];\n");

    let manifest_rs = out_dir.join("laminar_cpu_kernels.rs");
    if fs::read(&manifest_rs).ok().as_deref() != Some(table.as_bytes()) {
        fs::write(&manifest_rs, table).expect("write laminar_cpu_kernels.rs");
    }

    let hash = &sha256_hex(&hash_input)[..16];
    println!("cargo::rustc-env=SIPHON_CPU_KERNELS_HASH={hash}");
}
