//! Compiles every `kernels/*.cu` file to a cubin in `OUT_DIR`, and hashes the cubins into
//! `SIPHON_KERNELS_HASH`, which the prefix cache's saved files record.
//!
//! Only runs when targeting Linux. Finds `nvcc` through `NVCC`, then `CUDA_HOME`,
//! then `PATH`. `SIPHON_CUDA_ARCH` overrides the target (`sm_120a` for Blackwell RTX 50-series
//! and RTX PRO Blackwell; `sm_89` for Ada RTX 40-series, which sets `cfg(sm89)` and turns off
//! Blackwell-only instructions). When `SIPHON_CUDA_ARCH` is unset on Linux, `build.rs` probes
//! `nvidia-smi` for the local GPU's compute capability and falls back to `sm_120a`.
//!
//! `SIPHON_CLUSTER16` (`1` or `0`) selects whether Blackwell `sm_120a` kernels use non-portable
//! 16-block thread-block clusters (requiring 16 SMs/GPC, i.e. GB202: RTX 5090 and RTX PRO 6000)
//! or portable mailbox exchanges compatible with every RTX 50-series die (RTX 5080, 5070 Ti,
//! 5070, 5060 Ti). When unset, `build.rs` enables `cluster16` for GB202 GPUs (or when no GPU
//! is detected) and disables it on smaller Blackwell GPUs. Always `0` on `sm_89`.
//! On docs.rs, writes placeholder cubins so rustdoc can check the Linux API without CUDA.

use std::{env, fs, path::PathBuf, process::Command};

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

/// Resolves `(arch, sm89, cluster16, fast_math)` from environment overrides and local GPU
/// detection (when targeting Linux outside docs.rs).
fn resolve_target(target_linux: bool) -> (String, bool, bool, bool) {
    let detected = if target_linux && env::var_os("DOCS_RS").is_none() {
        detect_local_gpu()
    } else {
        None
    };
    let arch = env::var("SIPHON_CUDA_ARCH").unwrap_or_else(|_| match detected.as_ref() {
        Some((cc, _)) if cc == "8.9" => "sm_89".to_owned(),
        Some((cc, _)) if cc == "12.0" => "sm_120a".to_owned(),
        _ => "sm_120a".to_owned(),
    });
    let sm89 = arch == "sm_89";
    let cluster16 = if sm89 {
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
    (arch, sm89, cluster16, fast_math)
}

fn main() {
    println!("cargo::rerun-if-changed=kernels");
    for var in [
        "NVCC",
        "CUDA_HOME",
        "SIPHON_CUDA_ARCH",
        "SIPHON_CLUSTER16",
        "SIPHON_FAST_MATH",
        "DOCS_RS",
    ] {
        println!("cargo::rerun-if-env-changed={var}");
    }
    let target_linux = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux");
    let (arch, sm89, cluster16, fast_math) = resolve_target(target_linux);
    println!("cargo::rustc-env=SIPHON_CUDA_ARCH={arch}");
    println!("cargo::rustc-env=SIPHON_CLUSTER16={}", u8::from(cluster16));
    println!("cargo::rustc-check-cfg=cfg(sm89)");
    println!("cargo::rustc-check-cfg=cfg(cluster16)");
    println!("cargo::rustc-check-cfg=cfg(fast_math)");
    if sm89 {
        println!("cargo::rustc-cfg=sm89");
    }
    if cluster16 {
        println!("cargo::rustc-cfg=cluster16");
    }
    if fast_math {
        println!("cargo::rustc-cfg=fast_math");
    }
    if !target_linux {
        println!("cargo::rustc-env=SIPHON_KERNELS_HASH=none");
        return;
    }

    let nvcc = match (env::var_os("NVCC"), env::var_os("CUDA_HOME")) {
        (Some(nvcc), _) => PathBuf::from(nvcc),
        (None, Some(home)) => PathBuf::from(home).join("bin/nvcc"),
        (None, None) => PathBuf::from("nvcc"),
    };
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));

    let mut sources: Vec<PathBuf> = fs::read_dir("kernels")
        .expect("kernels directory exists")
        .map(|entry| entry.expect("readable kernels entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "cu"))
        .collect();
    sources.sort();

    if env::var_os("DOCS_RS").is_some() {
        for source in sources {
            let name = source.file_stem().expect("kernel file has a name");
            fs::write(out_dir.join(name).with_extension("cubin"), [])
                .expect("write documentation cubin placeholder");
        }
        println!("cargo::rustc-env=SIPHON_KERNELS_HASH=docsrs");
        return;
    }

    // FNV-1a over every cubin's name and bytes.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut fnv = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for source in sources {
        let stem = source
            .file_stem()
            .expect("kernel file has a name")
            .to_owned();
        let cubin = out_dir.join(&stem).with_extension("cubin");
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-cubin", "-O3", "-std=c++20", "-lineinfo"])
            .arg(format!("-arch={arch}"))
            .arg(format!("-DSIPHON_CLUSTER16={}", u8::from(cluster16)))
            .args(["-I", "kernels"]);
        if fast_math {
            cmd.args(["--use_fast_math", "-DSIPHON_FAST_MATH=1"]);
        }
        let status = cmd
            .arg("-o")
            .arg(&cubin)
            .arg(&source)
            .status()
            .unwrap_or_else(|err| {
                panic!("running {}: {err}; set NVCC or CUDA_HOME", nvcc.display())
            });
        assert!(status.success(), "nvcc failed on {}", source.display());
        fnv(stem.as_encoded_bytes());
        fnv(&fs::read(&cubin).expect("nvcc wrote the cubin"));
    }
    println!("cargo::rustc-env=SIPHON_KERNELS_HASH={hash:016x}");
}
