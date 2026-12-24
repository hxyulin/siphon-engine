//! In-process NVIDIA Runtime Compilation (`libnvrtc.so`) to native `.cubin` ELF binaries.
//!
//! Eliminates shelling out to the `nvcc` compiler driver at runtime when `libnvrtc.so` (12+/13+)
//! and CUDA device headers (`cuda_fp8.h`, `cuda_bf16.h`, CCCL) are available, cutting cold JIT
//! latency by ~4-5x and removing the host C++ compiler dependency.
//!
//! Controlled by `SIPHON_JIT_COMPILER`:
//! - `auto` (default): try in-process NVRTC -> `.cubin` first, falling back to `nvcc` if needed.
//! - `nvrtc`: require in-process NVRTC (fail without falling back to `nvcc`).
//! - `nvcc`: force out-of-process `nvcc -cubin`.

use std::{
    env,
    path::{Path, PathBuf},
};

#[cfg(unix)]
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    fs,
    sync::OnceLock,
};

#[cfg(unix)]
use anyhow::{Context as _, bail, ensure};

/// Environment variable selecting the CUDA JIT compiler (`auto`, `nvrtc`, or `nvcc`).
pub const ENV_JIT_COMPILER: &str = "SIPHON_JIT_COMPILER";

/// Environment variable specifying explicit path to `libnvrtc.so`.
pub const ENV_NVRTC_PATH: &str = "SIPHON_NVRTC";

/// CUDA JIT compiler backend policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaJitCompiler {
    /// Try in-process `libnvrtc` first; fall back to `nvcc` if unavailable or unsupported.
    Auto,
    /// Require in-process `libnvrtc` (no `nvcc` fallback).
    Nvrtc,
    /// Always use out-of-process `nvcc -cubin`.
    Nvcc,
}

impl CudaJitCompiler {
    /// Reads the compiler selection from `SIPHON_JIT_COMPILER` (defaults to [`Self::Auto`]).
    #[must_use]
    pub fn from_env() -> Self {
        match env::var(ENV_JIT_COMPILER)
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("nvrtc") => Self::Nvrtc,
            Some("nvcc") => Self::Nvcc,
            _ => Self::Auto,
        }
    }
}

/// Discovers CUDA header include directories (including CCCL on CUDA 13+) for NVRTC.
#[must_use]
pub fn find_cuda_include_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_if_dir = |p: PathBuf| {
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };
    if let Some(extra) = env::var_os("SIPHON_JIT_INCLUDE") {
        for p in env::split_paths(&extra) {
            push_if_dir(p);
        }
    }
    let mut push_cuda_root = |root: &Path| {
        for sub in [
            "targets/x86_64-linux/include",
            "targets/x86_64-linux/include/cccl",
            "targets/sbsa-linux/include",
            "targets/sbsa-linux/include/cccl",
            "include",
            "include/cccl",
        ] {
            push_if_dir(root.join(sub));
        }
    };

    for var in ["CUDA_HOME", "CUDA_PATH", "CONDA_PREFIX"] {
        if let Some(root) = env::var_os(var).filter(|v| !v.is_empty()) {
            push_cuda_root(Path::new(&root));
        }
    }
    if let Some(nvcc_path) = find_nvcc_on_path()
        && let Some(root) = nvcc_path.parent().and_then(Path::parent)
    {
        push_cuda_root(root);
    }
    push_cuda_root(Path::new("/usr/local/cuda"));
    dirs
}

fn find_nvcc_on_path() -> Option<PathBuf> {
    if let Some(p) = env::var_os("NVCC").filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join("nvcc");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Returns `(major, minor)` of the dynamically loaded `libnvrtc`, or `None` if unavailable.
#[must_use]
pub fn nvrtc_version() -> Option<(i32, i32)> {
    #[cfg(unix)]
    {
        NvrtcApi::get().ok().map(|api| api.version)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Compiles a `.cu` source file directly to a native `.cubin` ELF binary in-process via `libnvrtc`.
#[cfg(unix)]
pub fn compile_cubin_nvrtc(
    src_path: &Path,
    arch: &str,
    cluster16: bool,
    fast_math: bool,
) -> anyhow::Result<Vec<u8>> {
    let api = NvrtcApi::get().map_err(|e| anyhow::anyhow!("{e}"))?;
    let raw_src = fs::read_to_string(src_path)
        .with_context(|| format!("reading CUDA source {}", src_path.display()))?;
    let file_name = src_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("siphon_kernel.cu");

    // Prepend minimal virtual standard headers so NVRTC works without host C++ STL headers,
    // resetting `#line 1` so compiler diagnostics retain exact source line numbers.
    let wrapped = format!(
        "#include <cstdint>\n#include <cstddef>\n#include <cfloat>\n#include <cmath>\n#include <climits>\n#line 1 \"{file_name}\"\n{raw_src}"
    );
    let c_src = CString::new(wrapped).context("CUDA source contains interior NUL byte")?;
    let c_name = CString::new(file_name).context("CUDA filename contains interior NUL byte")?;

    let mut opts = vec![
        format!("--gpu-architecture={arch}"),
        "--std=c++20".to_owned(),
        format!("-DSIPHON_CLUSTER16={}", u8::from(cluster16)),
    ];
    if !matches!(arch, "sm_120a" | "sm_121a") {
        opts.push("-DSIPHON_SM89=1".to_owned());
    }
    if !matches!(
        arch,
        "sm_120a" | "sm_121a" | "sm_100a" | "sm_103a" | "sm_90a" | "sm_89" | "sm_86" | "sm_80"
    ) {
        opts.push("-DSIPHON_CUBLAS_FALLBACK=1".to_owned());
    }
    if fast_math {
        opts.push("--use_fast_math".to_owned());
    }
    for inc in find_cuda_include_dirs() {
        opts.push(format!("-I{}", inc.display()));
    }

    let c_opts: Vec<CString> = opts
        .iter()
        .map(|s| CString::new(s.as_str()).context("NVRTC option contains interior NUL"))
        .collect::<anyhow::Result<_>>()?;
    let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

    let (h_names, h_srcs) = virtual_headers();
    let name_ptrs: Vec<*const c_char> = h_names.iter().map(|s| s.as_ptr()).collect();
    let src_ptrs: Vec<*const c_char> = h_srcs.iter().map(|s| s.as_ptr()).collect();

    let mut prog: *mut c_void = std::ptr::null_mut();
    // SAFETY: All CStrings and pointer arrays stay live for the duration of every NVRTC call,
    // and `prog` is unconditionally destroyed before returning.
    unsafe {
        let rc = (api.create_program)(
            &raw mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            c_int::try_from(name_ptrs.len()).unwrap_or(0),
            src_ptrs.as_ptr(),
            name_ptrs.as_ptr(),
        );
        ensure!(rc == 0, "nvrtcCreateProgram failed with status {rc}");

        let num_opts = c_int::try_from(opt_ptrs.len()).unwrap_or(c_int::MAX);
        let compile_rc = (api.compile_program)(prog, num_opts, opt_ptrs.as_ptr());
        if compile_rc != 0 {
            let mut log_len: usize = 0;
            let _ = (api.get_log_size)(prog, &raw mut log_len);
            let mut log_buf = vec![0u8; log_len.max(1)];
            if log_len > 0 {
                let _ = (api.get_log)(prog, log_buf.as_mut_ptr().cast::<c_char>());
            }
            let _ = (api.destroy_program)(&raw mut prog);
            let log = String::from_utf8_lossy(&log_buf)
                .trim_end_matches('\0')
                .to_owned();
            bail!(
                "NVRTC compilation failed for {} (code {compile_rc}):\n{log}",
                src_path.display()
            );
        }

        let mut cubin_size: usize = 0;
        let sz_rc = (api.get_cubin_size)(prog, &raw mut cubin_size);
        if sz_rc != 0 || cubin_size == 0 {
            let _ = (api.destroy_program)(&raw mut prog);
            bail!(
                "nvrtcGetCUBINSize failed for {} (code {sz_rc}, size {cubin_size})",
                src_path.display()
            );
        }
        let mut cubin = vec![0u8; cubin_size];
        let get_rc = (api.get_cubin)(prog, cubin.as_mut_ptr().cast::<c_char>());
        let _ = (api.destroy_program)(&raw mut prog);
        ensure!(
            get_rc == 0,
            "nvrtcGetCUBIN failed for {} (code {get_rc})",
            src_path.display()
        );
        Ok(cubin)
    }
}

/// Non-Unix stub: returns an error so callers fall back to `nvcc`.
#[cfg(not(unix))]
pub fn compile_cubin_nvrtc(
    _src_path: &Path,
    _arch: &str,
    _cluster16: bool,
    _fast_math: bool,
) -> anyhow::Result<Vec<u8>> {
    anyhow::bail!("in-process NVRTC dynamic loading is only implemented on Unix")
}

#[cfg(unix)]
const VIRTUAL_HEADER_SPECS: &[(&str, &str)] = &[
    (
        "cstdint",
        r"#pragma once
typedef signed char int8_t;
typedef short int16_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long intptr_t;
typedef unsigned long long uintptr_t;
#define INT8_MIN (-128)
#define INT8_MAX 127
#define UINT8_MAX 255u
#define INT16_MIN (-32768)
#define INT16_MAX 32767
#define UINT16_MAX 65535u
#define INT32_MIN (-2147483647 - 1)
#define INT32_MAX 2147483647
#define UINT32_MAX 4294967295u
#define INT64_MIN (-9223372036854775807ll - 1)
#define INT64_MAX 9223372036854775807ll
#define UINT64_MAX 18446744073709551615ull
namespace std {
using ::int8_t; using ::int16_t; using ::int32_t; using ::int64_t;
using ::uint8_t; using ::uint16_t; using ::uint32_t; using ::uint64_t;
using ::intptr_t; using ::uintptr_t; using ::ptrdiff_t; using ::size_t;
}
",
    ),
    ("stdint.h", "#pragma once\n#include <cstdint>\n"),
    (
        "cstddef",
        r"#pragma once
#ifndef offsetof
#define offsetof(type, member) __builtin_offsetof(type, member)
#endif
namespace std { using ::size_t; using ::ptrdiff_t; }
",
    ),
    ("stddef.h", "#pragma once\n#include <cstddef>\n"),
    (
        "cfloat",
        r"#pragma once
#define FLT_MAX 3.40282346638528859812e+38f
#define FLT_MIN 1.17549435082228750797e-38f
#define FLT_EPSILON 1.1920928955078125e-07f
#define DBL_MAX 1.79769313486231570815e+308
",
    ),
    ("float.h", "#pragma once\n#include <cfloat>\n"),
    (
        "cmath",
        r"#pragma once
#ifndef INFINITY
#define INFINITY (__int_as_float(0x7f800000))
#endif
#ifndef NAN
#define NAN (__int_as_float(0x7fffffff))
#endif
namespace std {
using ::fabs; using ::fabsf; using ::sqrt; using ::sqrtf;
using ::exp; using ::expf; using ::log; using ::logf;
using ::sin; using ::sinf; using ::cos; using ::cosf;
using ::tanh; using ::tanhf; using ::floor; using ::floorf;
using ::ceil; using ::ceilf; using ::isfinite; using ::isnan; using ::isinf;
}
",
    ),
    ("math.h", "#pragma once\n#include <cmath>\n"),
    (
        "climits",
        r"#pragma once
#define INT_MAX 2147483647
#define INT_MIN (-2147483647 - 1)
#define UINT_MAX 4294967295u
#define LLONG_MAX 9223372036854775807ll
#define LLONG_MIN (-9223372036854775807ll - 1)
#define ULLONG_MAX 18446744073709551615ull
",
    ),
    ("limits.h", "#pragma once\n#include <climits>\n"),
];

#[cfg(unix)]
fn virtual_headers() -> &'static (Vec<CString>, Vec<CString>) {
    static CACHE: OnceLock<(Vec<CString>, Vec<CString>)> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut names = Vec::with_capacity(VIRTUAL_HEADER_SPECS.len());
        let mut srcs = Vec::with_capacity(VIRTUAL_HEADER_SPECS.len());
        for &(name, body) in VIRTUAL_HEADER_SPECS {
            names.push(CString::new(name).expect("static header name"));
            srcs.push(CString::new(body).expect("static header body"));
        }
        (names, srcs)
    })
}

#[cfg(unix)]
const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(all(unix, not(target_os = "macos")))]
const RTLD_LOCAL: c_int = 0x0;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(unix)]
struct DynLib {
    handle: *mut c_void,
}

#[cfg(unix)]
// SAFETY: `dlopen` handles are process-global and thread-safe for `dlsym`.
unsafe impl Send for DynLib {}
#[cfg(unix)]
// SAFETY: `dlopen` handles are process-global and thread-safe for `dlsym`.
unsafe impl Sync for DynLib {}

#[cfg(unix)]
impl DynLib {
    fn open(name: &str) -> anyhow::Result<Self> {
        let cstr = CString::new(name).context("library name contains interior NUL")?;
        // SAFETY: `cstr` is a valid NUL-terminated path or soname.
        let handle = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns a valid thread-local C string or null.
            let err = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_owned()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            bail!("dlopen({name:?}) failed: {err}");
        }
        Ok(Self { handle })
    }

    fn symbol(&self, name: &str) -> anyhow::Result<*mut c_void> {
        let cstr = CString::new(name).context("symbol name contains interior NUL")?;
        // SAFETY: `self.handle` is a live `dlopen` handle and `cstr` is NUL-terminated.
        let ptr = unsafe { dlsym(self.handle, cstr.as_ptr()) };
        if ptr.is_null() {
            bail!("dlsym({name:?}) failed");
        }
        Ok(ptr)
    }
}

#[cfg(unix)]
impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `dlopen` and is closed once.
            unsafe {
                let _ = dlclose(self.handle);
            }
        }
    }
}

#[cfg(unix)]
struct NvrtcApi {
    _lib: DynLib,
    version: (i32, i32),
    create_program: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    destroy_program: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    compile_program: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    get_cubin_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_cubin: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    get_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
}

#[cfg(unix)]
macro_rules! load_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let ptr = $lib.symbol($name)?;
        // SAFETY: Symbol signature matches the official NVIDIA NVRTC C header (`nvrtc.h`).
        unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
    }};
}

#[cfg(unix)]
impl NvrtcApi {
    fn get() -> Result<&'static Self, &'static str> {
        static API: OnceLock<Result<NvrtcApi, String>> = OnceLock::new();
        match API.get_or_init(|| Self::load().map_err(|e| e.to_string())) {
            Ok(api) => Ok(api),
            Err(msg) => Err(msg.as_str()),
        }
    }

    fn candidate_paths() -> Vec<String> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(explicit) = env::var(ENV_NVRTC_PATH)
            && !explicit.trim().is_empty()
        {
            candidates.push(explicit);
        }
        let mut push_root_libs = |root: &Path| {
            for libdir in [
                "lib64",
                "lib",
                "targets/x86_64-linux/lib",
                "targets/sbsa-linux/lib",
            ] {
                for soname in ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"] {
                    let p = root.join(libdir).join(soname);
                    if p.is_file() {
                        let s = p.to_string_lossy().into_owned();
                        if !candidates.contains(&s) {
                            candidates.push(s);
                        }
                    }
                }
            }
        };
        for var in ["CONDA_PREFIX", "CUDA_HOME", "CUDA_PATH"] {
            if let Some(root) = env::var_os(var).filter(|v| !v.is_empty()) {
                push_root_libs(Path::new(&root));
            }
        }
        if let Some(nvcc) = find_nvcc_on_path()
            && let Some(root) = nvcc.parent().and_then(Path::parent)
        {
            push_root_libs(root);
        }
        push_root_libs(Path::new("/usr/local/cuda"));
        for soname in ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"] {
            candidates.push(soname.to_owned());
        }
        candidates
    }

    fn load() -> anyhow::Result<Self> {
        let mut last_err = None;
        for cand in Self::candidate_paths() {
            match DynLib::open(&cand) {
                Ok(lib) => {
                    let nvrtc_version_fn = load_sym!(
                        lib,
                        "nvrtcVersion",
                        unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int
                    );
                    let mut major: c_int = 0;
                    let mut minor: c_int = 0;
                    // SAFETY: `nvrtcVersion` writes two integers into valid stack pointers.
                    let vrc = unsafe { nvrtc_version_fn(&raw mut major, &raw mut minor) };
                    ensure!(vrc == 0, "nvrtcVersion failed with status {vrc}");
                    return Ok(Self {
                        version: (major, minor),
                        create_program: load_sym!(
                            lib,
                            "nvrtcCreateProgram",
                            unsafe extern "C" fn(
                                *mut *mut c_void,
                                *const c_char,
                                *const c_char,
                                c_int,
                                *const *const c_char,
                                *const *const c_char,
                            ) -> c_int
                        ),
                        destroy_program: load_sym!(
                            lib,
                            "nvrtcDestroyProgram",
                            unsafe extern "C" fn(*mut *mut c_void) -> c_int
                        ),
                        compile_program: load_sym!(
                            lib,
                            "nvrtcCompileProgram",
                            unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int
                        ),
                        get_cubin_size: load_sym!(
                            lib,
                            "nvrtcGetCUBINSize",
                            unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int
                        ),
                        get_cubin: load_sym!(
                            lib,
                            "nvrtcGetCUBIN",
                            unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int
                        ),
                        get_log_size: load_sym!(
                            lib,
                            "nvrtcGetProgramLogSize",
                            unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int
                        ),
                        get_log: load_sym!(
                            lib,
                            "nvrtcGetProgramLog",
                            unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int
                        ),
                        _lib: lib,
                    });
                }
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("libnvrtc.so not available")))
    }
}
