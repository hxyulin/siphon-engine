//! Compiles the CUDA sources listed in `src/ops/cubins.txt` to cubins in `OUT_DIR`.
//! The prefix cache records the resulting `SIPHON_KERNELS_HASH`.
//!
//! Only runs when targeting Linux or Windows. Finds `nvcc` through `NVCC`, then `CUDA_HOME`,
//! then `CUDA_PATH`, then `PATH`. `SIPHON_CUDA_ARCH` overrides the target (`sm_120a` for Blackwell
//! RTX 50-series and RTX PRO Blackwell; `sm_89` for Ada RTX 40-series, which sets `cfg(sm89)` and
//! turns off Blackwell-only instructions). When `SIPHON_CUDA_ARCH` is unset on Linux or Windows,
//! `build.rs` probes `nvidia-smi` for the local GPU's compute capability and falls back to `sm_120a`.
//!
//! `SIPHON_CLUSTER16` (`1` or `0`) selects whether Blackwell `sm_120a` kernels use non-portable
//! 16-block thread-block clusters (requiring 16 SMs/GPC, i.e. GB202: RTX 5090 and RTX PRO 6000)
//! or portable mailbox exchanges compatible with every RTX 50-series die (RTX 5080, 5070 Ti,
//! 5070, 5060 Ti). When unset, `build.rs` enables `cluster16` for GB202 GPUs (or when no GPU
//! is detected) and disables it on smaller Blackwell GPUs. Always `0` on `sm_89`.
//! On docs.rs, writes placeholder cubins so rustdoc can check the Linux API without CUDA.

#[cfg_attr(
    not(feature = "aot-embed"),
    expect(
        dead_code,
        reason = "compiled for static typecheck; invoked only with --features aot-embed"
    )
)]
#[path = "build/cubins.rs"]
mod cubins;

use std::{env, path::PathBuf, process::Command};

/// Queries the first local GPU's `(compute_cap, name)` via `nvidia-smi`, if available.
fn detect_local_gpu() -> Option<(String, String)> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap,name", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let line = text.lines().next()?.trim();
    let (cc, name) = line.split_once(',')?;
    Some((cc.trim().to_owned(), name.trim().to_owned()))
}

/// Whether `name` is a Blackwell GB202 GPU (16 SMs/GPC) that supports 16-block clusters
/// even for high-shared-memory kernels (`message_gate_rows_*`, 60-76 KiB/CTA).
fn gpu_supports_cluster16(name: &str) -> bool {
    name.contains("RTX 5090") || name.contains("RTX PRO 6000")
}

/// Resolves `(arch, sm89, cublas_fallback, cluster16, fast_math)` from environment overrides and
/// local GPU detection (when targeting Linux or Windows outside docs.rs).
fn resolve_target(target_cuda: bool) -> (String, bool, bool, bool, bool) {
    let detected = if target_cuda && env::var_os("DOCS_RS").is_none() {
        detect_local_gpu()
    } else {
        None
    };
    let arch = env::var("SIPHON_CUDA_ARCH").unwrap_or_else(|_| match detected.as_ref() {
        Some((cc, _)) if cc == "8.0" => "sm_80".to_owned(),
        Some((cc, _)) if cc == "8.6" => "sm_86".to_owned(),
        Some((cc, _)) if cc == "8.9" => "sm_89".to_owned(),
        Some((cc, _)) if cc == "9.0" => "sm_90a".to_owned(),
        Some((cc, _)) if cc == "10.0" || cc == "10.3" => "sm_100a".to_owned(),
        Some((cc, _)) if cc == "12.0" => "sm_120a".to_owned(),
        Some((cc, _)) if cc == "12.1" => "sm_121a".to_owned(),
        Some((cc, _)) => format!("sm_{}", cc.replace('.', "")),
        None => "sm_120a".to_owned(),
    });
    // Only consumer/pro Blackwell (`sm_120a`/`sm_121a`) supports `mma.sync.kind::mxf4nvf4.block_scale`.
    // Datacenter Hopper (`sm_90a`), Datacenter Blackwell (`sm_100a`/`sm_103a`), Ada (`sm_89`),
    // and Ampere (`sm_80`/`sm_86`) stay in `sm89` mode so they never emit `sm_120a`-only PTX.
    let is_sm120_blackwell = matches!(arch.as_str(), "sm_120a" | "sm_121a");
    let cublas_fallback = !matches!(
        arch.as_str(),
        "sm_120a" | "sm_121a" | "sm_100a" | "sm_103a" | "sm_90a" | "sm_89" | "sm_86" | "sm_80"
    );
    let sm89 = !is_sm120_blackwell;
    let cluster16 = if sm89 || arch == "sm_121a" {
        false
    } else {
        match env::var("SIPHON_CLUSTER16").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            Ok(other) => panic!("SIPHON_CLUSTER16 must be 0 or 1, got {other:?}"),
            Err(_) => match detected.as_ref() {
                Some((_, name)) => gpu_supports_cluster16(name),
                None => true,
            },
        }
    };
    let fast_math = env::var("SIPHON_FAST_MATH").as_deref() == Ok("1");
    (arch, sm89, cublas_fallback, cluster16, fast_math)
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=build/cubins.rs");
    println!("cargo::rerun-if-changed=build/laminar.rs");
    println!("cargo::rerun-if-changed=build/nvcc.rs");
    for var in [
        "SIPHON_CUDA_ARCH",
        "SIPHON_CLUSTER16",
        "SIPHON_FAST_MATH",
        "SIPHON_KERNEL_PROFILE",
        "DOCS_RS",
    ] {
        println!("cargo::rerun-if-env-changed={var}");
    }
    let target_cuda = matches!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("linux" | "windows")
    );
    let (arch, sm89, cublas_fallback, cluster16, fast_math) = resolve_target(target_cuda);
    println!("cargo::rustc-env=SIPHON_CUDA_ARCH={arch}");
    println!("cargo::rustc-env=SIPHON_CLUSTER16={}", u8::from(cluster16));
    println!("cargo::rustc-check-cfg=cfg(sm89)");
    println!("cargo::rustc-check-cfg=cfg(cublas_fallback)");
    println!("cargo::rustc-check-cfg=cfg(cluster16)");
    println!("cargo::rustc-check-cfg=cfg(fast_math)");
    println!("cargo::rustc-check-cfg=cfg(has_cpu_moe_avx512)");
    if sm89 {
        println!("cargo::rustc-cfg=sm89");
    }
    if cublas_fallback {
        println!("cargo::rustc-cfg=cublas_fallback");
    }
    if cluster16 {
        println!("cargo::rustc-cfg=cluster16");
    }
    if fast_math {
        println!("cargo::rustc-cfg=fast_math");
    }
    if target_cuda {
        let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
        let target = siphon_kernels::EngineTarget::cuda(&arch, cluster16, fast_math);
        siphon_kernels::emit_qwen4_cuda_bindings(&out_dir, &target)
            .expect("emit Qwen4LaminarKernels bindings into OUT_DIR");
    }
    #[cfg(feature = "aot-embed")]
    let hash = if target_cuda {
        cubins::build(&arch, cluster16, fast_math)
    } else {
        "none".to_owned()
    };
    #[cfg(not(feature = "aot-embed"))]
    let hash = if target_cuda {
        format!("jit-{arch}-c{}", u8::from(cluster16))
    } else {
        "none".to_owned()
    };
    println!("cargo::rustc-env=SIPHON_KERNELS_HASH={hash}");

    let target_linux_x86_64 = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && env::var_os("DOCS_RS").is_none();
    if target_linux_x86_64 {
        build_cpu_moe_avx512();
    }

    let target_macos = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && env::var_os("DOCS_RS").is_none();
    if target_macos {
        build_metal_bridge();
    }
}

fn build_metal_bridge() {
    let src = "src/metal/bridge.mm";
    println!("cargo::rerun-if-changed={src}");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("siphon_metal_bridge.o");
    let lib = out_dir.join("libsiphon_metal_bridge.a");

    let status = Command::new("clang++")
        .args([
            "-std=c++17",
            "-O3",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-c",
            src,
            "-o",
        ])
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke `clang++` for {src}: {e}"));
    assert!(
        status.success(),
        "`clang++` failed to compile {src} (status: {status})"
    );

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to invoke `ar` to archive libsiphon_metal_bridge.a");
    assert!(
        ar_status.success(),
        "`ar` failed to archive {} (status: {ar_status})",
        lib.display()
    );

    println!("cargo::rustc-link-search=native={}", out_dir.display());
    println!("cargo::rustc-link-lib=static=siphon_metal_bridge");
    println!("cargo::rustc-link-lib=c++");
    println!("cargo::rustc-link-lib=framework=Metal");
    println!("cargo::rustc-link-lib=framework=Foundation");
}

fn build_cpu_moe_avx512() {
    let src = "src/ops/cpu_moe/cpu_moe_avx512.cpp";
    println!("cargo::rerun-if-changed={src}");
    println!("cargo::rerun-if-env-changed=CXX");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("cpu_moe_avx512.o");
    let lib = out_dir.join("libcpu_moe_avx512.a");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".to_owned());

    let status = Command::new(&cxx)
        .args([
            "-O3",
            "-fPIC",
            "-std=c++17",
            "-fno-exceptions",
            "-fno-rtti",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-c",
            src,
            "-o",
        ])
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke C++ compiler `{cxx}` for {src}: {e}"));
    assert!(
        status.success(),
        "`{cxx}` failed to compile {src} (status: {status})"
    );

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to invoke `ar` to archive libcpu_moe_avx512.a");
    assert!(
        ar_status.success(),
        "`ar` failed to archive {} (status: {ar_status})",
        lib.display()
    );

    println!("cargo::rustc-link-search=native={}", out_dir.display());
    println!("cargo::rustc-link-lib=static=cpu_moe_avx512");
    println!("cargo::rustc-cfg=has_cpu_moe_avx512");
}
