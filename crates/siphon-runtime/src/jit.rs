//! Runtime NVRTC JIT compilation and per-kernel / per-module override loader.
//!
//! Enables Seismic-style autotuner / optimizer loops to drop compiled `.cubin`, `.ptx`,
//! or raw `.cu` kernel overrides into a directory without rebuilding the Rust binary.
//!
//! Overrides are opt-in and incur zero filesystem or runtime overhead unless either:
//! - `SIPHON_JIT_DIR` is set to a directory containing overrides (and optional `manifest.json`), or
//! - `SIPHON_JIT_CACHE=1` is set, which reads `$HOME/.cache/siphon/kernels/<KERNEL_ARCH>/`.
//!
//! Optional `SIPHON_JIT_INCLUDE` (path-list separated with `:` on Unix / `;` on Windows)
//! supplies additional include directories for NVRTC compilation of `.cu` sources.

use std::{
    collections::BTreeMap,
    env,
    ffi::OsStr,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    sync::RwLock,
    thread,
};

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use std::{cell::RefCell, collections::HashMap, sync::Arc};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaModule},
    nvrtc::{CompileError, CompileOptions, Ptx, compile_ptx_with_opts},
};

/// Build-time default CUDA target architecture (`SIPHON_CUDA_ARCH`, e.g. `sm_120a` or `sm_89`).
pub const KERNEL_ARCH: &str = env!("SIPHON_CUDA_ARCH");

fn active_cuda_arch() -> String {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        crate::gpu::runtime_arch_caps().arch_name()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        KERNEL_ARCH.to_owned()
    }
}

fn active_cuda_target() -> siphon_kernels::EngineTarget {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        crate::gpu::runtime_arch_caps().to_engine_target()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        siphon_kernels::EngineTarget::cuda(KERNEL_ARCH, cfg!(cluster16), cfg!(fast_math))
    }
}

/// Process-wide kernel bundle directory configured via CLI `--kernels <DIR>`.
static KERNEL_BUNDLE_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Process-wide directory populated by [`ModelJitPrewarm`] after background parallel JIT completes.
static PREWARMED_JIT_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Configures an explicit prebuilt kernel bundle directory (e.g. from `--kernels <DIR>`)
/// checked ahead of `SIPHON_JIT_DIR` and auto-JIT.
pub fn set_kernel_bundle_dir(dir: Option<PathBuf>) {
    if let Ok(mut guard) = KERNEL_BUNDLE_DIR.write() {
        *guard = dir;
    }
}

/// Returns the currently configured CLI kernel bundle directory, if any.
#[must_use]
pub fn kernel_bundle_dir() -> Option<PathBuf> {
    KERNEL_BUNDLE_DIR.read().ok().and_then(|g| g.clone())
}

fn prewarmed_jit_dir() -> Option<PathBuf> {
    PREWARMED_JIT_DIR.read().ok().and_then(|g| g.clone())
}

/// Handle to a background parallel Laminar JIT pre-warm running concurrently with weight loading.
pub struct ModelJitPrewarm {
    handle: thread::JoinHandle<anyhow::Result<siphon_kernels::JitBuildReport>>,
}

impl ModelJitPrewarm {
    /// Spawns background parallel JIT compilation for `<model_dir>/config.json` so cold kernel
    /// compilation overlaps with checkpoint weight I/O.
    ///
    /// Returns `None` immediately when `--features aot-embed` is active or an explicit
    /// `--kernels` / `SIPHON_JIT_DIR` / `SIPHON_JIT_CACHE` override is already configured.
    #[must_use]
    pub fn spawn(model_dir: &Path) -> Option<Self> {
        if cfg!(feature = "aot-embed") || kernel_bundle_dir().is_some() {
            return None;
        }
        if env::var(ENV_JIT_DIR).is_ok_and(|s| !s.trim().is_empty())
            || env_flag_enabled(env::var(ENV_JIT_CACHE).ok().as_deref())
        {
            return None;
        }
        let dir = model_dir.to_path_buf();
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let target = active_cuda_target();
        #[cfg(target_os = "macos")]
        let target = siphon_kernels::EngineTarget::Metal;
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        let target = siphon_kernels::EngineTarget::detect_host();

        let handle = thread::Builder::new()
            .name("siphon-jit-prewarm".to_owned())
            .spawn(move || {
                let cache = siphon_kernels::KernelJitCache::default_root();
                cache.build_for_model_dir(&dir, &target, true)
            })
            .ok()?;
        Some(Self { handle })
    }

    /// Waits for background JIT compilation to finish and registers the resulting manifest
    /// directory so subsequent operator/model loads hit it immediately.
    pub fn finish(self) -> anyhow::Result<siphon_kernels::JitBuildReport> {
        let report = self
            .handle
            .join()
            .map_err(|_| anyhow::anyhow!("background JIT prewarm thread panicked"))??;
        if report.cache_misses > 0 {
            eprintln!(
                "[siphon-jit] compiled {misses}/{total} {target} kernels ({profile}) in {ms} ms",
                misses = report.cache_misses,
                total = report.artifacts.len(),
                target = report.target,
                profile = report.profile,
                ms = report.elapsed_ms,
            );
        }
        if let Ok(mut guard) = PREWARMED_JIT_DIR.write() {
            *guard = Some(report.manifest_dir.clone());
        }
        Ok(report)
    }
}

/// Environment variable pointing directly at a directory of kernel overrides.
pub const ENV_JIT_DIR: &str = "SIPHON_JIT_DIR";

/// Environment variable enabling `$HOME/.cache/siphon/kernels/<KERNEL_ARCH>/`.
pub const ENV_JIT_CACHE: &str = "SIPHON_JIT_CACHE";

/// Environment variable specifying extra NVRTC include paths (`:`-separated on Unix).
pub const ENV_JIT_INCLUDE: &str = "SIPHON_JIT_INCLUDE";

/// Current `manifest.json` schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Subdirectory inside the override root used for content-addressed NVRTC PTX caching.
pub const NVRTC_CACHE_SUBDIR: &str = ".nvrtc_cache";

const fn default_schema_version() -> u32 {
    MANIFEST_SCHEMA_VERSION
}

/// Supported override artifact formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArtifactFormat {
    /// Pre-compiled CUDA binary ELF (`.cubin`).
    Cubin,
    /// Pre-compiled PTX assembly text (`.ptx`).
    Ptx,
    /// CUDA C++ source compiled at runtime via NVRTC (`.cu`).
    Cu,
}

impl ArtifactFormat {
    /// Infers the artifact format from a file extension.
    #[must_use]
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        if ext.eq_ignore_ascii_case("cubin") {
            Some(Self::Cubin)
        } else if ext.eq_ignore_ascii_case("ptx") {
            Some(Self::Ptx)
        } else if ext.eq_ignore_ascii_case("cu") {
            Some(Self::Cu)
        } else {
            None
        }
    }

    /// Concise loader label printed in `[siphon-jit]` stderr logs.
    #[must_use]
    pub const fn log_label(self) -> &'static str {
        match self {
            Self::Cubin => "cubin",
            Self::Ptx => "ptx",
            Self::Cu => "nvrtc",
        }
    }
}

/// Per-function override entry inside `manifest.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionOverrideEntry {
    /// Artifact path relative to the override directory (or an absolute path).
    pub artifact: String,
    /// Artifact format (`"cubin"`, `"ptx"`, or `"cu"`). Inferred from extension if omitted.
    #[serde(default)]
    pub format: Option<ArtifactFormat>,
    /// Optional dynamic shared memory limit applied via `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
    #[serde(default)]
    pub max_dynamic_smem: Option<usize>,
    /// Additional NVRTC compiler flags (e.g. `["--use_fast_math"]`).
    #[serde(default)]
    pub compile_opts: Vec<String>,
    /// Additional include paths specific to this function's `.cu` source.
    #[serde(default)]
    pub include_paths: Vec<String>,
    /// Provenance SHA-256 hex digest of the `.cu` source.
    #[serde(default)]
    pub source_sha256: Option<String>,
    /// Optional integrity SHA-256 hex digest verified against the loaded artifact bytes.
    #[serde(default)]
    pub artifact_sha256: Option<String>,
}

/// Per-module override entry inside `manifest.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleOverrideEntry {
    /// Artifact path relative to the override directory (or an absolute path).
    pub artifact: String,
    /// Artifact format (`"cubin"`, `"ptx"`, or `"cu"`). Inferred from extension if omitted.
    #[serde(default)]
    pub format: Option<ArtifactFormat>,
    /// Additional NVRTC compiler flags when `format` is `cu`.
    #[serde(default)]
    pub compile_opts: Vec<String>,
    /// Additional include paths when `format` is `cu`.
    #[serde(default)]
    pub include_paths: Vec<String>,
    /// Provenance SHA-256 hex digest of the `.cu` source.
    #[serde(default)]
    pub source_sha256: Option<String>,
    /// Optional integrity SHA-256 hex digest verified against the loaded artifact bytes.
    #[serde(default)]
    pub artifact_sha256: Option<String>,
}

/// Module override representation supporting either a bare path string or a structured entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ModuleOverrideSpec {
    /// Shorthand path string, e.g. `"qwen4": "qwen4.cubin"`.
    Path(String),
    /// Structured entry with explicit format and optional metadata.
    Detailed(ModuleOverrideEntry),
}

impl ModuleOverrideSpec {
    fn into_entry(self) -> ModuleOverrideEntry {
        match self {
            Self::Path(artifact) => ModuleOverrideEntry {
                artifact,
                ..ModuleOverrideEntry::default()
            },
            Self::Detailed(entry) => entry,
        }
    }
}

/// Optional `manifest.json` placed in a kernel override directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitManifest {
    /// Schema version (must equal [`MANIFEST_SCHEMA_VERSION`]).
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Target architecture (e.g. `"sm_120a"` or `"sm_89"`). Checked against the build arch when set.
    #[serde(default)]
    pub arch: Option<String>,
    /// Default NVRTC include paths shared by `.cu` entries in this manifest.
    #[serde(default)]
    pub include_paths: Vec<String>,
    /// Per-function overrides keyed by CUDA kernel symbol name.
    #[serde(default)]
    pub functions: BTreeMap<String, FunctionOverrideEntry>,
    /// Per-module overrides keyed by embedded cubin module name (e.g. `"qwen4"`).
    #[serde(default)]
    pub modules: BTreeMap<String, ModuleOverrideSpec>,
}

impl Default for JitManifest {
    fn default() -> Self {
        Self {
            schema_version: MANIFEST_SCHEMA_VERSION,
            arch: None,
            include_paths: Vec::new(),
            functions: BTreeMap::new(),
            modules: BTreeMap::new(),
        }
    }
}

impl JitManifest {
    /// Parses and validates a `manifest.json` payload for `expected_arch`.
    pub fn parse(json: &str, expected_arch: &str) -> anyhow::Result<Self> {
        let manifest: Self =
            serde_json::from_str(json).context("parsing kernel override manifest.json")?;
        ensure!(
            manifest.schema_version == MANIFEST_SCHEMA_VERSION,
            "unsupported manifest.json schema_version {} (expected {MANIFEST_SCHEMA_VERSION})",
            manifest.schema_version
        );
        if let Some(arch) = manifest.arch.as_deref()
            && !arch.is_empty()
        {
            ensure!(
                arch == expected_arch,
                "manifest.json targets {arch}, but this build targets {expected_arch}"
            );
        }
        Ok(manifest)
    }
}

/// Resolved kernel or module override ready to be loaded or NVRTC-compiled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedArtifact {
    /// Filesystem path to the `.cubin`, `.ptx`, or `.cu` file.
    pub path: PathBuf,
    /// Concise display name for stderr logging (relative to override root when possible).
    pub display_name: String,
    /// Detected or manifest-specified artifact format.
    pub format: ArtifactFormat,
    /// Optional dynamic shared memory limit override in bytes.
    pub max_dynamic_smem: Option<usize>,
    /// Extra NVRTC compiler flags.
    pub compile_opts: Vec<String>,
    /// Effective include paths for NVRTC compilation.
    pub include_paths: Vec<PathBuf>,
    /// Optional SHA-256 hex digest to verify against artifact bytes.
    pub artifact_sha256: Option<String>,
}

/// Computes the lowercase hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Computes the content-addressable NVRTC disk-cache key from `(source_bytes, arch, compile_flags)`.
#[must_use]
pub fn nvrtc_cache_key(source_bytes: &[u8], arch: &str, compile_flags: &[String]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"siphon-nvrtc-v1\0");
    hasher.update(arch.as_bytes());
    hasher.update(b"\0");
    for flag in compile_flags {
        hasher.update(flag.as_bytes());
        hasher.update(b"\0");
    }
    hasher.update((source_bytes.len() as u64).to_le_bytes());
    hasher.update(source_bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Maps a CUDA real architecture (e.g. `sm_120a`, `sm_89`) to the virtual compute target
/// (`compute_120a`, `compute_89`) expected by NVRTC when emitting PTX via `nvrtcGetPTX`.
#[must_use]
pub fn nvrtc_arch_target(arch: &str) -> String {
    if let Some(rest) = arch.strip_prefix("sm_") {
        format!("compute_{rest}")
    } else {
        arch.to_owned()
    }
}

/// Returns the default per-arch kernel cache directory: `<home>/.cache/siphon/kernels/<arch>`.
#[must_use]
pub fn default_cache_dir(home: &Path, arch: &str) -> PathBuf {
    home.join(".cache")
        .join("siphon")
        .join("kernels")
        .join(arch)
}

/// Parses an env-var flag (`"1"`, `"true"`, `"yes"`, case-insensitive).
#[must_use]
pub fn env_flag_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some(v) if v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    )
}

/// Resolves the override root directory from raw environment values (pure, host-testable).
///
/// Precedence:
/// 1. `SIPHON_JIT_DIR` when non-empty (returned even if absent so callers can report a clear error).
/// 2. `$HOME/.cache/siphon/kernels/<arch>` when `SIPHON_JIT_CACHE=1` and the directory exists.
/// 3. `None` (disabled, zero overhead).
#[must_use]
pub fn resolve_override_dir_from(
    jit_dir: Option<&str>,
    jit_cache: Option<&str>,
    home: Option<&Path>,
    arch: &str,
) -> Option<(PathBuf, bool /* explicit */)> {
    if let Some(raw) = jit_dir.map(str::trim).filter(|s| !s.is_empty()) {
        return Some((PathBuf::from(raw), true));
    }
    if env_flag_enabled(jit_cache)
        && let Some(home) = home
    {
        let dir = default_cache_dir(home, arch);
        if dir.is_dir() {
            return Some((dir, false));
        }
    }
    None
}

/// Parses `SIPHON_JIT_INCLUDE` into a list of non-empty include paths.
#[must_use]
pub fn parse_include_env(raw: Option<&OsStr>) -> Vec<PathBuf> {
    raw.map(|v| {
        env::split_paths(v)
            .filter(|p| !p.as_os_str().is_empty())
            .collect()
    })
    .unwrap_or_default()
}

/// Builds the full ordered NVRTC compiler option vector used both for NVRTC compilation and
/// for content-addressable cache key hashing.
#[must_use]
pub fn build_nvrtc_options(
    arch: &str,
    sm89: bool,
    cluster16: bool,
    fast_math: bool,
    include_paths: &[PathBuf],
    extra_opts: &[String],
) -> Vec<String> {
    let has_opt_prefix = |prefix: &str| extra_opts.iter().any(|o| o.starts_with(prefix));
    let mut opts = Vec::new();
    if !has_opt_prefix("--gpu-architecture") && !has_opt_prefix("-arch") {
        opts.push(format!("--gpu-architecture={}", nvrtc_arch_target(arch)));
    }
    if !has_opt_prefix("--std=") && !has_opt_prefix("-std=") {
        opts.push("--std=c++20".to_owned());
    }
    if !extra_opts.iter().any(|o| o.starts_with("-DSIPHON_SM89")) {
        opts.push(format!("-DSIPHON_SM89={}", u8::from(sm89)));
    }
    if !extra_opts
        .iter()
        .any(|o| o.starts_with("-DSIPHON_CLUSTER16"))
    {
        opts.push(format!("-DSIPHON_CLUSTER16={}", u8::from(cluster16)));
    }
    if fast_math
        && !extra_opts
            .iter()
            .any(|o| o.starts_with("-DSIPHON_FAST_MATH"))
    {
        opts.push("-DSIPHON_FAST_MATH=1".to_owned());
    }
    for dir in include_paths {
        opts.push(format!("--include-path={}", dir.display()));
    }
    opts.extend(extra_opts.iter().cloned());
    opts
}

fn home_dir_from_env() -> Option<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn push_unique_path(dst: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !dst.contains(&candidate) {
        dst.push(candidate);
    }
}

fn resolve_entry_path(root: &Path, artifact: &str) -> PathBuf {
    let p = Path::new(artifact);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

fn resolve_include_path(root: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let rel_to_root = root.join(p);
    if rel_to_root.is_dir() {
        rel_to_root
    } else {
        p.to_path_buf()
    }
}

/// Registry of runtime kernel and module overrides discovered from disk and `manifest.json`.
#[derive(Debug, Default)]
pub struct JitRegistry {
    root: Option<PathBuf>,
    arch: String,
    manifest: Option<JitManifest>,
    extra_includes: Vec<PathBuf>,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    cached_fn_modules: RefCell<HashMap<PathBuf, Arc<CudaModule>>>,
}

impl JitRegistry {
    /// Returns a disabled registry with zero filesystem or runtime overhead.
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Initializes a registry from `SIPHON_JIT_DIR`, `SIPHON_JIT_CACHE`, and `SIPHON_JIT_INCLUDE`.
    ///
    /// When neither `SIPHON_JIT_DIR` nor `SIPHON_JIT_CACHE=1` is set, returns a disabled registry
    /// immediately without touching the filesystem.
    pub fn from_env() -> anyhow::Result<Self> {
        let extra_includes = parse_include_env(env::var_os(ENV_JIT_INCLUDE).as_deref());
        let arch = active_cuda_arch();
        if let Some(dir) = kernel_bundle_dir() {
            if !dir.is_dir() {
                bail!(
                    "--kernels={} does not exist or is not a directory",
                    dir.display()
                );
            }
            return Self::from_dir(dir, &arch, extra_includes);
        }
        let jit_dir = env::var(ENV_JIT_DIR).ok();
        let jit_cache = env::var(ENV_JIT_CACHE).ok();
        if jit_dir.as_deref().is_none_or(|s| s.trim().is_empty())
            && !env_flag_enabled(jit_cache.as_deref())
        {
            if let Some(prewarmed) = prewarmed_jit_dir()
                && prewarmed.is_dir()
            {
                return Self::from_dir(prewarmed, &arch, extra_includes);
            }
            return Ok(Self::disabled());
        }
        let home = home_dir_from_env();
        let Some((dir, explicit)) = resolve_override_dir_from(
            jit_dir.as_deref(),
            jit_cache.as_deref(),
            home.as_deref(),
            &arch,
        ) else {
            return Ok(Self::disabled());
        };
        if !dir.is_dir() {
            if explicit {
                bail!(
                    "{ENV_JIT_DIR}={} does not exist or is not a directory",
                    dir.display()
                );
            }
            return Ok(Self::disabled());
        }
        Self::from_dir(dir, &arch, extra_includes)
    }

    /// Builds or fetches cached Laminar CUDA cubins specialized to `<model_dir>/config.json`
    /// via `siphon-kernels` (Mode B model-driven JIT) and returns a [`JitRegistry`] loaded from
    /// the resulting `manifest.json`.
    pub fn for_model_dir(
        model_dir: &Path,
    ) -> anyhow::Result<(Self, siphon_kernels::JitBuildReport)> {
        let target = active_cuda_target();
        let arch = active_cuda_arch();
        let cache = siphon_kernels::KernelJitCache::default_root();
        let report = cache.build_for_model_dir(model_dir, &target, true)?;
        let registry = Self::from_dir(&report.manifest_dir, &arch, Vec::new())?;
        Ok((registry, report))
    }

    /// Loads an override registry rooted at `dir` for target `arch`.
    pub fn from_dir(
        dir: impl Into<PathBuf>,
        arch: &str,
        extra_includes: Vec<PathBuf>,
    ) -> anyhow::Result<Self> {
        let root = dir.into();
        ensure!(
            root.is_dir(),
            "kernel override directory {} does not exist or is not a directory",
            root.display()
        );
        let manifest_path = root.join("manifest.json");
        let manifest = if manifest_path.is_file() {
            let text = fs::read_to_string(&manifest_path)
                .with_context(|| format!("reading {}", manifest_path.display()))?;
            Some(
                JitManifest::parse(&text, arch)
                    .with_context(|| format!("validating {}", manifest_path.display()))?,
            )
        } else {
            None
        };
        Ok(Self {
            root: Some(root),
            arch: arch.to_owned(),
            manifest,
            extra_includes,
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            cached_fn_modules: RefCell::new(HashMap::new()),
        })
    }

    /// Whether overrides are active.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.root.is_some()
    }

    /// Override root directory, if enabled.
    #[must_use]
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// Target architecture configured on this registry.
    #[must_use]
    pub fn arch(&self) -> &str {
        if self.arch.is_empty() {
            KERNEL_ARCH
        } else {
            &self.arch
        }
    }

    /// Parsed `manifest.json`, if present.
    #[must_use]
    pub const fn manifest(&self) -> Option<&JitManifest> {
        self.manifest.as_ref()
    }

    /// Disk cache directory for compiled NVRTC PTX (`<root>/.nvrtc_cache`).
    #[must_use]
    pub fn nvrtc_cache_dir(&self) -> Option<PathBuf> {
        self.root.as_ref().map(|r| r.join(NVRTC_CACHE_SUBDIR))
    }

    /// Returns `true` if `manifest.json` explicitly specifies `max_dynamic_smem` for `fn_name`.
    #[must_use]
    pub fn has_function_smem_override(&self, fn_name: &str) -> bool {
        self.manifest
            .as_ref()
            .and_then(|m| m.functions.get(fn_name))
            .is_some_and(|entry| entry.max_dynamic_smem.is_some())
    }

    fn collect_include_paths(&self, root: &Path, entry_includes: &[String]) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        for p in entry_includes {
            push_unique_path(&mut paths, resolve_include_path(root, p));
        }
        if let Some(manifest) = &self.manifest {
            for p in &manifest.include_paths {
                push_unique_path(&mut paths, resolve_include_path(root, p));
            }
        }
        for p in &self.extra_includes {
            push_unique_path(&mut paths, p.clone());
        }
        push_unique_path(&mut paths, root.to_path_buf());
        paths
    }

    /// Resolves a whole-module override (`<module>.cubin`, `<module>.ptx`, or `manifest.modules`).
    pub fn resolve_module(&self, module_name: &str) -> anyhow::Result<Option<ResolvedArtifact>> {
        let Some(root) = self.root.as_deref() else {
            return Ok(None);
        };
        if let Some(spec) = self
            .manifest
            .as_ref()
            .and_then(|m| m.modules.get(module_name))
            .cloned()
        {
            let entry = spec.into_entry();
            let path = resolve_entry_path(root, &entry.artifact);
            ensure!(
                path.is_file(),
                "manifest module override {module_name:?} references missing artifact {}",
                path.display()
            );
            let format = entry
                .format
                .or_else(|| ArtifactFormat::from_path(&path))
                .with_context(|| {
                    format!(
                        "cannot infer artifact format for module {module_name:?} ({})",
                        path.display()
                    )
                })?;
            return Ok(Some(ResolvedArtifact {
                path,
                display_name: entry.artifact,
                format,
                max_dynamic_smem: None,
                compile_opts: entry.compile_opts,
                include_paths: self.collect_include_paths(root, &entry.include_paths),
                artifact_sha256: entry.artifact_sha256,
            }));
        }
        for (ext, format) in [
            ("cubin", ArtifactFormat::Cubin),
            ("ptx", ArtifactFormat::Ptx),
        ] {
            let filename = format!("{module_name}.{ext}");
            let path = root.join(&filename);
            if path.is_file() {
                return Ok(Some(ResolvedArtifact {
                    path,
                    display_name: filename,
                    format,
                    max_dynamic_smem: None,
                    compile_opts: Vec::new(),
                    include_paths: self.collect_include_paths(root, &[]),
                    artifact_sha256: None,
                }));
            }
        }
        Ok(None)
    }

    /// Resolves a per-function override (`manifest.functions` or `<fn>.cubin`/`.ptx`/`.cu`).
    pub fn resolve_function(&self, fn_name: &str) -> anyhow::Result<Option<ResolvedArtifact>> {
        let Some(root) = self.root.as_deref() else {
            return Ok(None);
        };
        if let Some(entry) = self
            .manifest
            .as_ref()
            .and_then(|m| m.functions.get(fn_name))
        {
            let path = resolve_entry_path(root, &entry.artifact);
            ensure!(
                path.is_file(),
                "manifest function override {fn_name:?} references missing artifact {}",
                path.display()
            );
            let format = entry
                .format
                .or_else(|| ArtifactFormat::from_path(&path))
                .with_context(|| {
                    format!(
                        "cannot infer artifact format for function {fn_name:?} ({})",
                        path.display()
                    )
                })?;
            return Ok(Some(ResolvedArtifact {
                path,
                display_name: entry.artifact.clone(),
                format,
                max_dynamic_smem: entry.max_dynamic_smem,
                compile_opts: entry.compile_opts.clone(),
                include_paths: self.collect_include_paths(root, &entry.include_paths),
                artifact_sha256: entry.artifact_sha256.clone(),
            }));
        }
        for (ext, format) in [
            ("cubin", ArtifactFormat::Cubin),
            ("ptx", ArtifactFormat::Ptx),
            ("cu", ArtifactFormat::Cu),
        ] {
            let filename = format!("{fn_name}.{ext}");
            let path = root.join(&filename);
            if path.is_file() {
                return Ok(Some(ResolvedArtifact {
                    path,
                    display_name: filename,
                    format,
                    max_dynamic_smem: None,
                    compile_opts: Vec::new(),
                    include_paths: self.collect_include_paths(root, &[]),
                    artifact_sha256: None,
                }));
            }
        }
        Ok(None)
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn discover_system_include_paths() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut add_if_dir = |p: PathBuf| {
        if p.is_dir() {
            push_unique_path(&mut dirs, p);
        }
    };

    // Repo-local Siphon kernel headers when running from workspace root or crate dir.
    add_if_dir(PathBuf::from("crates/siphon-runtime/src/ops/include"));
    add_if_dir(PathBuf::from("src/ops/include"));

    // CUDA toolkit headers from env vars (pixi/conda, CUDA_HOME, CUDA_PATH, system default).
    let mut add_cuda_root = |root: &Path| {
        for sub in [
            "targets/x86_64-linux/include",
            "targets/x86_64-linux/include/cccl",
            "targets/sbsa-linux/include",
            "targets/sbsa-linux/include/cccl",
            "include",
            "include/cccl",
        ] {
            add_if_dir(root.join(sub));
        }
    };

    for var in ["CUDA_HOME", "CUDA_PATH", "CONDA_PREFIX"] {
        if let Some(root) = env::var_os(var).filter(|v| !v.is_empty()) {
            add_cuda_root(Path::new(&root));
        }
    }
    add_cuda_root(Path::new("/usr/local/cuda"));
    dirs
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn write_cache_atomic(cache_path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = cache_path.with_extension(format!("ptx.tmp.{}", std::process::id()));
    fs::write(&tmp, content)?;
    fs::rename(&tmp, cache_path)?;
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl JitRegistry {
    fn compile_cu_to_ptx(
        &self,
        source_bytes: &[u8],
        artifact: &ResolvedArtifact,
    ) -> anyhow::Result<(Ptx, bool /* cache_hit */)> {
        let mut include_paths = Vec::new();
        for p in &artifact.include_paths {
            if p.is_dir() {
                push_unique_path(&mut include_paths, p.clone());
            }
        }
        for p in discover_system_include_paths() {
            push_unique_path(&mut include_paths, p);
        }

        let caps = crate::gpu::runtime_arch_caps();
        let nvrtc_opts = build_nvrtc_options(
            self.arch(),
            caps.sm89_mode,
            caps.cluster16,
            caps.fast_math,
            &include_paths,
            &artifact.compile_opts,
        );
        let cache_key = nvrtc_cache_key(source_bytes, self.arch(), &nvrtc_opts);
        let cache_file = self
            .nvrtc_cache_dir()
            .map(|dir| dir.join(format!("{cache_key}.ptx")));

        if let Some(ref path) = cache_file
            && path.is_file()
            && let Ok(cached_ptx) = fs::read_to_string(path)
            && !cached_ptx.is_empty()
        {
            return Ok((Ptx::from_src(cached_ptx), true));
        }

        let source_str = std::str::from_utf8(source_bytes)
            .with_context(|| format!("{} is not valid UTF-8", artifact.path.display()))?;
        let opts = CompileOptions {
            options: nvrtc_opts,
            name: Some(artifact.display_name.clone()),
            ..CompileOptions::default()
        };
        let ptx = compile_ptx_with_opts(source_str, opts).map_err(|err| match err {
            CompileError::CompileError {
                nvrtc,
                options,
                log,
            } => {
                let log_str = log.to_string_lossy();
                anyhow::anyhow!(
                    "NVRTC failed compiling {} ({nvrtc:?}, opts={options:?}):\n{log_str}",
                    artifact.path.display()
                )
            }
            other => anyhow::anyhow!(
                "NVRTC failed compiling {}: {other}",
                artifact.path.display()
            ),
        })?;

        if let Some(ref path) = cache_file {
            let ptx_src = ptx.to_src();
            if let Err(err) = write_cache_atomic(path, &ptx_src) {
                eprintln!(
                    "[siphon-jit] warning: failed to write NVRTC cache {}: {err}",
                    path.display()
                );
            }
        }
        Ok((ptx, false))
    }

    fn load_artifact_module(
        &self,
        ctx: &Arc<CudaContext>,
        artifact: &ResolvedArtifact,
        label: &str,
    ) -> anyhow::Result<(Arc<CudaModule>, bool /* cache_hit */)> {
        let bytes = fs::read(&artifact.path)
            .with_context(|| format!("reading override artifact {}", artifact.path.display()))?;
        if let Some(expected) = artifact.artifact_sha256.as_deref() {
            let got = sha256_hex(&bytes);
            ensure!(
                got.eq_ignore_ascii_case(expected),
                "override artifact {} sha256 mismatch: expected {expected}, got {got}",
                artifact.path.display()
            );
        }
        let (ptx, cache_hit) = match artifact.format {
            ArtifactFormat::Cubin => {
                ensure!(
                    bytes.len() >= 64 && bytes.starts_with(b"\x7fELF"),
                    "{}: expected a CUDA cubin (ELF file)",
                    artifact.path.display()
                );
                (Ptx::from_binary(bytes), false)
            }
            ArtifactFormat::Ptx => {
                let text = String::from_utf8(bytes).with_context(|| {
                    format!("PTX artifact {} is not UTF-8", artifact.path.display())
                })?;
                (Ptx::from_src(text), false)
            }
            ArtifactFormat::Cu => self.compile_cu_to_ptx(&bytes, artifact)?,
        };
        let module = ctx.load_module(ptx).with_context(|| {
            format!("loading override {label} from {}", artifact.path.display())
        })?;
        Ok((module, cache_hit))
    }

    /// Loads a whole-module override from the JIT registry if one exists for `module_name`.
    pub(crate) fn load_module_override(
        &self,
        ctx: &Arc<CudaContext>,
        module_name: &str,
    ) -> anyhow::Result<Option<Arc<CudaModule>>> {
        let Some(artifact) = self.resolve_module(module_name)? else {
            return Ok(None);
        };
        let (module, cache_hit) = self.load_artifact_module(ctx, &artifact, module_name)?;
        let cache_note = if cache_hit { " [cache hit]" } else { "" };
        eprintln!(
            "[siphon-jit] overriding module {module_name} from {} ({}){cache_note}",
            artifact.display_name,
            artifact.format.log_label()
        );
        Ok(Some(module))
    }

    /// Loads a per-function override from the JIT registry if one exists for `fn_name`.
    pub(crate) fn load_function_override(
        &self,
        ctx: &Arc<CudaContext>,
        fn_name: &str,
    ) -> anyhow::Result<Option<CudaFunction>> {
        let Some(artifact) = self.resolve_function(fn_name)? else {
            return Ok(None);
        };
        let (module, cache_hit) =
            if let Some(cached) = self.cached_fn_modules.borrow().get(&artifact.path).cloned() {
                (cached, artifact.format == ArtifactFormat::Cu)
            } else {
                let (loaded, hit) = self.load_artifact_module(ctx, &artifact, fn_name)?;
                self.cached_fn_modules
                    .borrow_mut()
                    .insert(artifact.path.clone(), Arc::clone(&loaded));
                (loaded, hit)
            };
        let func = module.load_function(fn_name).with_context(|| {
            format!(
                "resolving overridden function {fn_name} from {}",
                artifact.path.display()
            )
        })?;
        if let Some(smem) = artifact.max_dynamic_smem {
            crate::ops::set_max_dynamic_smem(&func, smem).with_context(|| {
                format!("setting manifest max_dynamic_smem={smem} for {fn_name}")
            })?;
        }
        let cache_note = if cache_hit { " [cache hit]" } else { "" };
        eprintln!(
            "[siphon-jit] overriding function {fn_name} from {} ({}){cache_note}",
            artifact.display_name,
            artifact.format.log_label()
        );
        Ok(Some(func))
    }

    /// Returns all per-function override modules loaded through [`Self::load_function_override`]
    /// so callers can retain them for the lifetime of the bound `CudaFunction` handles.
    pub(crate) fn cached_override_modules(&self) -> Vec<Arc<CudaModule>> {
        self.cached_fn_modules.borrow().values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let dir = env::temp_dir().join(format!(
            "siphon_jit_test_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn manifest_parse_valid_and_rejects_bad_schema_or_arch() {
        let raw = r#"{
            "schema_version": 1,
            "arch": "sm_120a",
            "include_paths": ["crates/siphon-runtime/src/ops/include"],
            "functions": {
                "qwen4_rms_norm_1p": {
                    "artifact": "qwen4_rms_norm_1p.cu",
                    "format": "cu",
                    "max_dynamic_smem": 49152,
                    "compile_opts": ["--use_fast_math"],
                    "source_sha256": "deadbeef"
                }
            },
            "modules": {
                "qwen4": "qwen4.cubin",
                "norm": { "artifact": "norm.ptx", "format": "ptx" }
            }
        }"#;
        let parsed = JitManifest::parse(raw, "sm_120a").expect("valid manifest");
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(parsed.arch.as_deref(), Some("sm_120a"));
        assert_eq!(
            parsed.include_paths,
            vec!["crates/siphon-runtime/src/ops/include"]
        );
        let entry = &parsed.functions["qwen4_rms_norm_1p"];
        assert_eq!(entry.artifact, "qwen4_rms_norm_1p.cu");
        assert_eq!(entry.format, Some(ArtifactFormat::Cu));
        assert_eq!(entry.max_dynamic_smem, Some(49_152));
        assert_eq!(entry.compile_opts, vec!["--use_fast_math"]);
        assert_eq!(parsed.modules.len(), 2);

        // Arch mismatch fails.
        assert!(JitManifest::parse(raw, "sm_89").is_err());

        // Unsupported schema version fails.
        let bad_schema = r#"{"schema_version": 2}"#;
        assert!(JitManifest::parse(bad_schema, "sm_120a").is_err());
    }

    #[test]
    fn content_hash_is_deterministic_and_sensitive_to_inputs() {
        let src = b"extern \"C\" __global__ void k() {}";
        let flags_a = vec![
            "--gpu-architecture=compute_120a".to_owned(),
            "--std=c++20".to_owned(),
        ];
        let flags_b = vec![
            "--gpu-architecture=compute_120a".to_owned(),
            "--use_fast_math".to_owned(),
        ];

        let k1 = nvrtc_cache_key(src, "sm_120a", &flags_a);
        let k2 = nvrtc_cache_key(src, "sm_120a", &flags_a);
        let k_diff_arch = nvrtc_cache_key(src, "sm_89", &flags_a);
        let k_diff_flags = nvrtc_cache_key(src, "sm_120a", &flags_b);
        let k_diff_src =
            nvrtc_cache_key(b"extern \"C\" __global__ void k2() {}", "sm_120a", &flags_a);

        assert_eq!(k1.len(), 64);
        assert_eq!(k1, k2);
        assert_ne!(k1, k_diff_arch);
        assert_ne!(k1, k_diff_flags);
        assert_ne!(k1, k_diff_src);
    }

    #[test]
    fn arch_directory_and_env_selection() {
        let tmp = unique_temp_dir("env");
        let cache_120 = default_cache_dir(&tmp, "sm_120a");
        assert_eq!(cache_120, tmp.join(".cache/siphon/kernels/sm_120a"));
        assert_eq!(nvrtc_arch_target("sm_120a"), "compute_120a");
        assert_eq!(nvrtc_arch_target("sm_89"), "compute_89");
        assert_eq!(nvrtc_arch_target("compute_120a"), "compute_120a");

        // Disabled when neither env var is set.
        assert_eq!(
            resolve_override_dir_from(None, None, Some(&tmp), "sm_120a"),
            None
        );

        // Cache enabled, directory does not exist yet -> None.
        assert_eq!(
            resolve_override_dir_from(None, Some("1"), Some(&tmp), "sm_120a"),
            None
        );

        // Cache enabled, directory exists -> returns per-arch cache dir.
        fs::create_dir_all(&cache_120).expect("mkdir cache");
        assert_eq!(
            resolve_override_dir_from(None, Some("1"), Some(&tmp), "sm_120a"),
            Some((cache_120.clone(), false))
        );

        // Explicit SIPHON_JIT_DIR takes precedence over SIPHON_JIT_CACHE.
        let explicit = tmp.join("custom");
        assert_eq!(
            resolve_override_dir_from(explicit.to_str(), Some("1"), Some(&tmp), "sm_120a"),
            Some((explicit, true))
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn registry_discovers_manifest_and_conventional_artifacts() {
        let tmp = unique_temp_dir("discover");
        fs::write(tmp.join("qwen4_rms_norm_1p.cu"), "// cu").expect("write cu");
        fs::write(tmp.join("conv_fn.ptx"), "// ptx").expect("write ptx");
        fs::write(tmp.join("conv_fn.cu"), "// cu lower priority than ptx").expect("write cu2");
        fs::write(tmp.join("qwen4.cubin"), b"\x7fELF").expect("write cubin");
        fs::write(
            tmp.join("manifest.json"),
            r#"{
                "schema_version": 1,
                "arch": "sm_120a",
                "functions": {
                    "qwen4_rms_norm_1p": {
                        "artifact": "qwen4_rms_norm_1p.cu",
                        "format": "cu",
                        "max_dynamic_smem": 32768,
                        "compile_opts": ["--use_fast_math"]
                    }
                },
                "modules": {}
            }"#,
        )
        .expect("write manifest");

        let reg = JitRegistry::from_dir(&tmp, "sm_120a", Vec::new()).expect("load registry");
        assert!(reg.is_enabled());
        assert!(reg.has_function_smem_override("qwen4_rms_norm_1p"));
        assert!(!reg.has_function_smem_override("conv_fn"));

        let f1 = reg
            .resolve_function("qwen4_rms_norm_1p")
            .expect("resolve f1")
            .expect("f1 exists");
        assert_eq!(f1.format, ArtifactFormat::Cu);
        assert_eq!(f1.max_dynamic_smem, Some(32_768));
        assert_eq!(f1.compile_opts, vec!["--use_fast_math"]);

        // Conventional lookup prefers .ptx over .cu.
        let f2 = reg
            .resolve_function("conv_fn")
            .expect("resolve f2")
            .expect("f2 exists");
        assert_eq!(f2.format, ArtifactFormat::Ptx);
        assert_eq!(f2.display_name, "conv_fn.ptx");

        // Conventional module lookup finds qwen4.cubin.
        let m1 = reg
            .resolve_module("qwen4")
            .expect("resolve m1")
            .expect("m1 exists");
        assert_eq!(m1.format, ArtifactFormat::Cubin);
        assert_eq!(m1.display_name, "qwen4.cubin");

        assert!(reg.resolve_function("nonexistent").expect("ok").is_none());
        assert!(reg.resolve_module("nonexistent").expect("ok").is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nvrtc_options_builder_respects_overrides() {
        let includes = vec![PathBuf::from("/inc/a")];
        let opts = build_nvrtc_options(
            "sm_120a",
            false,
            true,
            false,
            &includes,
            &["--use_fast_math".to_owned()],
        );
        assert_eq!(
            opts,
            vec![
                "--gpu-architecture=compute_120a",
                "--std=c++20",
                "-DSIPHON_SM89=0",
                "-DSIPHON_CLUSTER16=1",
                "--include-path=/inc/a",
                "--use_fast_math",
            ]
        );
    }
}
