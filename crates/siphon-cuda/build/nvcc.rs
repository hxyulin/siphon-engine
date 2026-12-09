//! Compiler selection and cubin flags shared by Cargo and kernel verification.

use std::{env, ffi::OsString, path::PathBuf};

pub(super) fn path() -> PathBuf {
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("CUDA_HOME")
                .or_else(|| env::var_os("CUDA_PATH"))
                .map(|root| PathBuf::from(root).join("bin").join(exe))
        })
        .unwrap_or_else(|| PathBuf::from(exe))
}

/// On Windows, ensures `nvcc` sees MSVC `cl.exe` and SDK `INCLUDE` paths even when Cargo is
/// invoked from a plain PowerShell/CMD/SSH session without `vcvars64.bat`.
#[cfg(windows)]
pub(super) fn host_env() -> Vec<(OsString, OsString)> {
    use std::{os::windows::process::CommandExt as _, process::Command};
    let has_cl = env::var_os("PATH")
        .is_some_and(|path| env::split_paths(&path).any(|dir| dir.join("cl.exe").is_file()));
    if has_cl && env::var_os("INCLUDE").is_some() {
        return Vec::new();
    }
    let Some(pf86) = env::var_os("ProgramFiles(x86)") else {
        return Vec::new();
    };
    let vswhere = PathBuf::from(pf86).join(r"Microsoft Visual Studio\Installer\vswhere.exe");
    if !vswhere.is_file() {
        return Vec::new();
    }
    let Ok(out) = Command::new(&vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let vs_root = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if vs_root.is_empty() {
        return Vec::new();
    }
    let vcvars = PathBuf::from(&vs_root).join(r"VC\Auxiliary\Build\vcvars64.bat");
    if !vcvars.is_file() {
        return Vec::new();
    }
    // `cmd.exe /s /c` strips the outer quotes once, preserving the inner quoted path with spaces.
    let raw = format!("/d /s /c \"\"{}\" >nul && set\"", vcvars.display());
    let Ok(env_out) = Command::new("cmd.exe").raw_arg(&raw).output() else {
        return Vec::new();
    };
    if !env_out.status.success() {
        return Vec::new();
    }
    let mut overrides = Vec::new();
    for line in String::from_utf8_lossy(&env_out.stdout).lines() {
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        if matches!(
            key.to_ascii_uppercase().as_str(),
            "PATH" | "INCLUDE" | "LIB" | "LIBPATH"
        ) {
            overrides.push((OsString::from(key), OsString::from(val)));
        }
    }
    overrides
}

#[cfg(not(windows))]
pub(super) fn host_env() -> Vec<(OsString, OsString)> {
    Vec::new()
}

pub(super) fn flags(arch: &str, cluster16: bool, fast_math: bool) -> Vec<String> {
    let sm89 = arch != "sm_120a";
    let mut flags = [
        "-cubin",
        "-O3",
        "-std=c++20",
        "-lineinfo",
        "-I",
        "src/ops/include",
    ]
    .map(str::to_owned)
    .to_vec();
    if cfg!(windows) {
        // CUDA 13.5 CCCL headers require MSVC's standard-conforming preprocessor.
        flags.push("-Xcompiler=/Zc:preprocessor".to_owned());
    }
    flags.push(format!("-arch={arch}"));
    flags.push(format!("-DSIPHON_SM89={}", u8::from(sm89)));
    flags.push(format!("-DSIPHON_CLUSTER16={}", u8::from(cluster16)));
    if fast_math {
        flags.extend([
            "--use_fast_math".to_owned(),
            "-DSIPHON_FAST_MATH=1".to_owned(),
        ]);
    }
    flags
}
