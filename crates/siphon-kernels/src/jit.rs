//! Mode B: Model-driven runtime JIT compilation and content-addressed disk cache.
//!
//! Given any checkpoint directory (`config.json`) and an [`EngineTarget`] (CUDA, Metal, Vulkan,
//! or CPU), synthesizes only the kernels that model requires, compiles missing units in parallel
//! into a content-addressed cache (`~/.cache/siphon/laminar/<target>/`), and writes a
//! `siphon-runtime`-compatible `manifest.json` so runtime loaders can hot-load the cached binaries
//! directly.

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::Instant,
};

use anyhow::{Context as _, bail};
use serde::{Deserialize, Serialize};

use crate::{
    catalog::{KernelUnit, plan_units},
    emit::{
        EmittedUnit, compile_metal_library, compile_vulkan_spirv, emit_sources_with_recipes,
        render_unit_source, resolve_metal_developer_dir, sha256_hex, write_if_changed,
    },
    nvrtc::{CudaJitCompiler, compile_cubin_nvrtc, nvrtc_version},
    profile::ModelKernelProfile,
    target::{EngineBackend, EngineTarget},
    tune::{apply_recipes_to_programs, load_effective_recipes},
};

/// Environment variable overriding the default JIT cache root directory.
pub const ENV_KERNEL_CACHE: &str = "SIPHON_KERNEL_CACHE";

/// Manifest schema version compatible with `siphon-runtime::jit::JitRegistry`.
pub const JIT_MANIFEST_SCHEMA_VERSION: u32 = 1;

/// One compiled/cached artifact produced by [`KernelJitCache::build_for_profile`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedKernelArtifact {
    /// Logical unit stem (e.g. `"laminar_qwen4"`, `"muse_glimmer"`).
    pub stem: String,
    /// Path to the emitted source file.
    pub source_path: PathBuf,
    /// Path to the compiled binary artifact (`.cubin`, `.metallib`, `.spv`, or `.cpp`).
    pub artifact_path: PathBuf,
    /// SHA-256 hex digest of the emitted device source.
    pub source_sha256: String,
    /// SHA-256 hex digest of the compiled artifact bytes.
    pub artifact_sha256: String,
    /// Compiled artifact byte size.
    pub artifact_bytes: u64,
    /// `true` when loaded directly from the on-disk cache without invoking the compiler.
    pub cache_hit: bool,
}

/// Summary returned by [`KernelJitCache::build_for_profile`] / [`KernelJitCache::build_for_model_dir`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitBuildReport {
    /// Target backend and architecture used.
    pub target: String,
    /// Model profile label (e.g. `"qwen4-h2048-e256-nvfp4"`).
    pub profile: String,
    /// Directory containing the generated `manifest.json` (pass as `SIPHON_JIT_DIR` for CUDA).
    pub manifest_dir: PathBuf,
    /// Path to `manifest.json`.
    pub manifest_path: PathBuf,
    /// All artifacts in deterministic stem order.
    pub artifacts: Vec<CachedKernelArtifact>,
    /// Number of units served from cache.
    pub cache_hits: usize,
    /// Number of units compiled on this run.
    pub cache_misses: usize,
    /// Total wall-clock elapsed time in milliseconds.
    pub elapsed_ms: u64,
}

/// Content-addressed cross-platform JIT kernel cache backed by `laminar-core`.
#[derive(Clone, Debug)]
pub struct KernelJitCache {
    root: PathBuf,
}

impl KernelJitCache {
    /// Opens a cache at an explicit root directory.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Resolves the default cache root from `$SIPHON_KERNEL_CACHE`, `$XDG_CACHE_HOME/siphon/laminar`,
    /// or `$HOME/.cache/siphon/laminar`.
    #[must_use]
    pub fn default_root() -> Self {
        if let Ok(dir) = env::var(ENV_KERNEL_CACHE)
            && !dir.trim().is_empty()
        {
            return Self::new(PathBuf::from(dir));
        }
        if let Ok(xdg) = env::var("XDG_CACHE_HOME")
            && !xdg.trim().is_empty()
        {
            return Self::new(PathBuf::from(xdg).join("siphon").join("laminar"));
        }
        if let Ok(home) = env::var("HOME")
            && !home.trim().is_empty()
        {
            return Self::new(
                PathBuf::from(home)
                    .join(".cache")
                    .join("siphon")
                    .join("laminar"),
            );
        }
        Self::new(env::temp_dir().join("siphon-laminar-cache"))
    }

    /// Returns the root directory of this cache.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Inspects `<model_dir>/config.json` and builds/fetches all cached kernels for `target`.
    pub fn build_for_model_dir(
        &self,
        model_dir: &Path,
        target: &EngineTarget,
        compile_binaries: bool,
    ) -> anyhow::Result<JitBuildReport> {
        let profile = ModelKernelProfile::from_model_dir(model_dir)?;
        self.build_for_profile(target, &profile, compile_binaries)
    }

    /// Compiles or fetches a single CUDA module by canonical `stem` (e.g. `"norm"`, `"linear_fp8"`,
    /// `"laminar_qwen4"`) into the content-addressed cache.
    ///
    /// Used by `siphon-runtime`'s default JIT-first loader when an individual operator or unit test
    /// loads one module without pre-warming an entire model profile.
    pub fn compile_cuda_module(
        &self,
        target: &EngineTarget,
        stem: &str,
    ) -> anyhow::Result<CachedKernelArtifact> {
        if target.backend() != EngineBackend::Cuda {
            bail!(
                "compile_cuda_module requires a CUDA target, got {}",
                target.backend()
            );
        }
        let target_key = target.cache_key();
        let target_dir = self.root.join(&target_key);
        let src_dir = target_dir.join("src").join("single");
        let obj_dir = target_dir.join("obj");
        fs::create_dir_all(&src_dir)?;
        fs::create_dir_all(&obj_dir)?;

        let all_units = plan_units(target, &ModelKernelProfile::All)?;
        let mut unit = all_units
            .into_iter()
            .find(|u| u.stem() == stem)
            .with_context(|| format!("unknown CUDA kernel module `{stem}`"))?;
        if let Some((recipes, _)) = load_effective_recipes(target, None, Some(&self.root))? {
            match &mut unit {
                KernelUnit::Programs { programs, .. } => {
                    let _ = apply_recipes_to_programs(programs, target, &recipes);
                }
                KernelUnit::CanonicalBundle { stem, spec } => {
                    let mut programs = laminar_core::dsl::select_canonical_decoder_programs(spec);
                    if apply_recipes_to_programs(&mut programs, target, &recipes) > 0 {
                        unit = KernelUnit::Programs {
                            stem: stem.clone(),
                            programs,
                        };
                    }
                }
            }
        }

        let source = render_unit_source(&unit, EngineBackend::Cuda, target.to_laminar_arch())?;
        let source_path = src_dir.join(format!("{stem}.cu"));
        let source_sha256 = sha256_hex(source.as_bytes());
        let source_bytes = source.len();
        write_if_changed(&source_path, source.as_bytes())?;

        let emitted = EmittedUnit {
            stem: stem.to_owned(),
            source_path,
            source_sha256,
            source_bytes,
        };
        let compiler_sig = detect_compiler_signature(target);
        compile_or_fetch_unit(&emitted, target, &obj_dir, &compiler_sig, true)
    }

    /// Emits, compiles, and caches one minimal canonical CUDA decoder bundle for `spec`
    /// directly via `laminar_core::dsl::emit_canonical_decoder_cuda_source`.
    ///
    /// Used by `siphon-runtime`'s `CudaDecoderBackend` so dense models (Llama 3, Gemma 3,
    /// Qwen 3, Mistral) compile ONLY the exact `laminar_*` kernels they actually launch.
    pub fn compile_canonical_cuda_bundle(
        &self,
        target: &EngineTarget,
        stem: &str,
        spec: &laminar_core::dsl::CanonicalBundleSpec,
    ) -> anyhow::Result<CachedKernelArtifact> {
        self.compile_canonical_cuda_bundle_with(target, stem, spec, &[])
    }

    /// Like [`Self::compile_canonical_cuda_bundle`], but adds the canonical kernels `extra` that
    /// `spec` cannot select one by one. An empty `extra` emits the same source.
    pub fn compile_canonical_cuda_bundle_with(
        &self,
        target: &EngineTarget,
        stem: &str,
        spec: &laminar_core::dsl::CanonicalBundleSpec,
        extra: &[&str],
    ) -> anyhow::Result<CachedKernelArtifact> {
        if target.backend() != EngineBackend::Cuda {
            bail!(
                "compile_canonical_cuda_bundle requires a CUDA target, got {}",
                target.backend()
            );
        }
        let target_key = target.cache_key();
        let target_dir = self.root.join(&target_key);
        let src_dir = target_dir.join("src").join("canonical");
        let obj_dir = target_dir.join("obj");
        fs::create_dir_all(&src_dir)?;
        fs::create_dir_all(&obj_dir)?;

        let mut programs = laminar_core::dsl::select_canonical_decoder_programs(spec);
        for name in extra {
            programs.push(
                laminar_core::dsl::embedded_program(name)
                    .with_context(|| format!("unknown canonical kernel `{name}`"))?,
            );
        }
        let source = laminar_core::dsl::emit_cuda_bundle(&programs, target.to_laminar_arch())
            .with_context(|| format!("emitting canonical CUDA bundle `{stem}` for {target_key}"))?;
        let source_sha256 = sha256_hex(source.as_bytes());
        let source_bytes = source.len();
        let short_hash = &source_sha256[..12];
        let source_path = src_dir.join(format!("{stem}-{short_hash}.cu"));
        write_if_changed(&source_path, source.as_bytes())?;

        let emitted = EmittedUnit {
            stem: stem.to_owned(),
            source_path,
            source_sha256,
            source_bytes,
        };
        let compiler_sig = detect_compiler_signature(target);
        compile_or_fetch_unit(&emitted, target, &obj_dir, &compiler_sig, true)
    }

    /// Emits and compiles (or fetches from the content-addressed disk cache) the canonical
    /// DoSA++ (`flash-indexer`) CUDA C++ kernel bundle (`laminar_dosa_indexer.cubin`) for `target`.
    pub fn compile_dosa_indexer_cuda_bundle(
        &self,
        target: &EngineTarget,
    ) -> anyhow::Result<CachedKernelArtifact> {
        if target.backend() != EngineBackend::Cuda {
            bail!(
                "compile_dosa_indexer_cuda_bundle requires a CUDA target, got {}",
                target.backend()
            );
        }
        let stem = "laminar_dosa_indexer";
        let target_key = target.cache_key();
        let target_dir = self.root.join(&target_key);
        let src_dir = target_dir.join("src").join("canonical");
        let obj_dir = target_dir.join("obj");
        fs::create_dir_all(&src_dir)?;
        fs::create_dir_all(&obj_dir)?;

        let source = laminar_core::dsl::emit_dosa_indexer_cuda_source(target.to_laminar_arch())
            .with_context(|| format!("emitting canonical DoSA++ CUDA bundle for {target_key}"))?;
        let source_sha256 = sha256_hex(source.as_bytes());
        let source_bytes = source.len();
        let short_hash = &source_sha256[..12];
        let source_path = src_dir.join(format!("{stem}-{short_hash}.cu"));
        write_if_changed(&source_path, source.as_bytes())?;

        let emitted = EmittedUnit {
            stem: stem.to_owned(),
            source_path,
            source_sha256,
            source_bytes,
        };
        let compiler_sig = detect_compiler_signature(target);
        compile_or_fetch_unit(&emitted, target, &obj_dir, &compiler_sig, true)
    }

    /// Emits and compiles (or fetches from the content-addressed disk cache) the canonical
    /// `TurboQuant` (`PolarQuant`/FWHT + Gaussian Lloyd-Max + `QJL`) CUDA C++ kernel bundle
    /// (`laminar_turboquant.cubin`) for `target`.
    pub fn compile_turboquant_cuda_bundle(
        &self,
        target: &EngineTarget,
    ) -> anyhow::Result<CachedKernelArtifact> {
        if target.backend() != EngineBackend::Cuda {
            bail!(
                "compile_turboquant_cuda_bundle requires a CUDA target, got {}",
                target.backend()
            );
        }
        let stem = "laminar_turboquant";
        let target_key = target.cache_key();
        let target_dir = self.root.join(&target_key);
        let src_dir = target_dir.join("src").join("canonical");
        let obj_dir = target_dir.join("obj");
        fs::create_dir_all(&src_dir)?;
        fs::create_dir_all(&obj_dir)?;

        let source = laminar_core::dsl::emit_turboquant_cuda_source(target.to_laminar_arch())
            .with_context(|| {
                format!("emitting canonical TurboQuant CUDA bundle for {target_key}")
            })?;
        let source_sha256 = sha256_hex(source.as_bytes());
        let source_bytes = source.len();
        let short_hash = &source_sha256[..12];
        let source_path = src_dir.join(format!("{stem}-{short_hash}.cu"));
        write_if_changed(&source_path, source.as_bytes())?;

        let emitted = EmittedUnit {
            stem: stem.to_owned(),
            source_path,
            source_sha256,
            source_bytes,
        };
        let compiler_sig = detect_compiler_signature(target);
        compile_or_fetch_unit(&emitted, target, &obj_dir, &compiler_sig, true)
    }

    /// Builds a self-contained, relocatable prebuilt kernel bundle in `bundle_dir` containing
    /// compiled binaries (`.cubin` / `.metallib` / `.spv`) and a relative-path `manifest.json`
    /// with SHA-256 provenance digests.
    ///
    /// The resulting directory can be distributed separately from the `siphon` engine binary and
    /// loaded directly via `--kernels <bundle_dir>` or `SIPHON_JIT_DIR=<bundle_dir>`.
    pub fn pack_bundle(
        &self,
        target: &EngineTarget,
        profile: &ModelKernelProfile,
        bundle_dir: &Path,
        compile_binaries: bool,
    ) -> anyhow::Result<JitBuildReport> {
        let mut report = self.build_for_profile(target, profile, compile_binaries)?;
        fs::create_dir_all(bundle_dir)
            .with_context(|| format!("creating kernel bundle dir {}", bundle_dir.display()))?;

        let mut packed_artifacts = Vec::with_capacity(report.artifacts.len());
        for art in &report.artifacts {
            let ext = art
                .artifact_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or(target.artifact_extension());
            let rel_name = format!("{}.{ext}", art.stem);
            let dest_path = bundle_dir.join(&rel_name);
            let bytes = fs::read(&art.artifact_path).with_context(|| {
                format!("reading cached artifact {}", art.artifact_path.display())
            })?;
            write_if_changed(&dest_path, &bytes)?;
            packed_artifacts.push(CachedKernelArtifact {
                stem: art.stem.clone(),
                source_path: art.source_path.clone(),
                artifact_path: PathBuf::from(rel_name),
                source_sha256: art.source_sha256.clone(),
                artifact_sha256: art.artifact_sha256.clone(),
                artifact_bytes: art.artifact_bytes,
                cache_hit: art.cache_hit,
            });
        }

        let manifest_arch = match target {
            EngineTarget::Cuda { arch, .. } => arch.as_str(),
            _ => report.target.as_str(),
        };
        let manifest_path = write_jit_manifest(
            bundle_dir,
            manifest_arch,
            &report.profile,
            target.backend(),
            &packed_artifacts,
        )?;
        // Resolve relative artifact paths back to bundle_dir in the returned report for display.
        for art in &mut packed_artifacts {
            art.artifact_path = bundle_dir.join(&art.artifact_path);
        }
        report.manifest_dir = bundle_dir.to_path_buf();
        report.manifest_path = manifest_path;
        report.artifacts = packed_artifacts;
        Ok(report)
    }

    /// Emits and (when `compile_binaries` is `true`) compiles & caches all units for `(target, profile)`.
    ///
    /// Automatically applies any local Laminar `recipes.json` (from `$SIPHON_RECIPES` or
    /// `<cache_root>/<target>/recipes.json` written by `siphon kernels tune`).
    pub fn build_for_profile(
        &self,
        target: &EngineTarget,
        profile: &ModelKernelProfile,
        compile_binaries: bool,
    ) -> anyhow::Result<JitBuildReport> {
        self.build_for_profile_with_recipes(target, profile, compile_binaries, None)
    }

    /// Emits and (when `compile_binaries` is `true`) compiles & caches all units for
    /// `(target, profile)` with an optional explicit `recipes_path` override.
    pub fn build_for_profile_with_recipes(
        &self,
        target: &EngineTarget,
        profile: &ModelKernelProfile,
        compile_binaries: bool,
        recipes_path: Option<&Path>,
    ) -> anyhow::Result<JitBuildReport> {
        let start = Instant::now();
        let target_key = target.cache_key();
        let profile_label = profile.label();

        let target_dir = self.root.join(&target_key);
        let src_dir = target_dir.join("src").join(&profile_label);
        let obj_dir = target_dir.join("obj");
        let manifest_dir = target_dir.join("models").join(&profile_label);
        fs::create_dir_all(&obj_dir)
            .with_context(|| format!("creating cache object dir {}", obj_dir.display()))?;
        fs::create_dir_all(&manifest_dir)
            .with_context(|| format!("creating manifest dir {}", manifest_dir.display()))?;

        let loaded_recipes = load_effective_recipes(target, recipes_path, Some(&self.root))?;
        let emitted = emit_sources_with_recipes(
            &src_dir,
            target,
            profile,
            loaded_recipes.as_ref().map(|(r, _)| r),
        )?;
        let compiler_sig = if compile_binaries {
            detect_compiler_signature(target)
        } else {
            "source-only".to_owned()
        };

        let results: Mutex<Vec<CachedKernelArtifact>> =
            Mutex::new(Vec::with_capacity(emitted.len()));
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

        let jobs = thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(1, emitted.len().max(1));

        let next_idx = Mutex::new(0usize);
        thread::scope(|scope| {
            for _ in 0..jobs {
                scope.spawn(|| {
                    loop {
                        if first_err.lock().expect("err lock").is_some() {
                            break;
                        }
                        let idx = {
                            let mut guard = next_idx.lock().expect("idx lock");
                            if *guard >= emitted.len() {
                                break;
                            }
                            let i = *guard;
                            *guard += 1;
                            i
                        };
                        let unit = &emitted[idx];
                        match compile_or_fetch_unit(
                            unit,
                            target,
                            &obj_dir,
                            &compiler_sig,
                            compile_binaries,
                        ) {
                            Ok(artifact) => {
                                results.lock().expect("res lock").push(artifact);
                            }
                            Err(err) => {
                                let mut guard = first_err.lock().expect("err lock");
                                if guard.is_none() {
                                    *guard = Some(err);
                                }
                                break;
                            }
                        }
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().expect("err lock") {
            return Err(err);
        }

        let mut artifacts = results.into_inner().expect("res lock");
        artifacts.sort_by(|a, b| a.stem.cmp(&b.stem));

        let cache_hits = artifacts.iter().filter(|a| a.cache_hit).count();
        let cache_misses = artifacts.len().saturating_sub(cache_hits);

        let manifest_arch = match target {
            EngineTarget::Cuda { arch, .. } => arch.as_str(),
            _ => target_key.as_str(),
        };
        let manifest_path = write_jit_manifest(
            &manifest_dir,
            manifest_arch,
            &profile_label,
            target.backend(),
            &artifacts,
        )?;

        Ok(JitBuildReport {
            target: target_key,
            profile: profile_label,
            manifest_dir,
            manifest_path,
            artifacts,
            cache_hits,
            cache_misses,
            elapsed_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }
}

fn compile_or_fetch_unit(
    unit: &EmittedUnit,
    target: &EngineTarget,
    obj_dir: &Path,
    compiler_sig: &str,
    compile_binaries: bool,
) -> anyhow::Result<CachedKernelArtifact> {
    let key_material = format!(
        "{}|{}|{}|{}",
        target.cache_key(),
        compiler_sig,
        unit.stem,
        unit.source_sha256
    );
    let key = &sha256_hex(key_material.as_bytes())[..16];

    if !compile_binaries || target.backend() == EngineBackend::Cpu {
        let artifact_path =
            obj_dir.join(format!("{}-{key}.{}", unit.stem, target.source_extension()));
        let cache_hit = artifact_path.is_file();
        if !cache_hit {
            let bytes = fs::read(&unit.source_path)?;
            write_atomic(&artifact_path, &bytes)?;
        }
        let bytes = fs::read(&artifact_path)?;
        return Ok(CachedKernelArtifact {
            stem: unit.stem.clone(),
            source_path: unit.source_path.clone(),
            artifact_path,
            source_sha256: unit.source_sha256.clone(),
            artifact_sha256: sha256_hex(&bytes),
            artifact_bytes: bytes.len() as u64,
            cache_hit,
        });
    }

    let ext = target.artifact_extension();
    let artifact_path = obj_dir.join(format!("{}-{key}.{ext}", unit.stem));
    let cache_hit =
        artifact_path.is_file() && fs::metadata(&artifact_path).is_ok_and(|m| m.len() > 0);

    if !cache_hit {
        match target {
            EngineTarget::Cuda {
                arch,
                cluster16,
                fast_math,
            } => {
                compile_cuda_cubin(
                    &unit.source_path,
                    &artifact_path,
                    arch,
                    *cluster16,
                    *fast_math,
                )?;
            }
            EngineTarget::Rocm { .. } => {
                let src = fs::read_to_string(&unit.source_path).with_context(|| {
                    format!("reading HIP source {}", unit.source_path.display())
                })?;
                let bytes = laminar_runtime::rocm::compile_hsaco_hiprtc(
                    &src,
                    target.to_laminar_arch(),
                    &[],
                )?;
                fs::write(&artifact_path, &bytes).with_context(|| {
                    format!("writing compiled hsaco {}", artifact_path.display())
                })?;
            }
            EngineTarget::Metal => {
                compile_metal_library(&unit.source_path, &artifact_path)?;
            }
            EngineTarget::Vulkan => {
                compile_vulkan_spirv(&unit.source_path, &artifact_path)?;
            }
            EngineTarget::Cpu { .. } => unreachable!(),
        }
    }

    let bytes = fs::read(&artifact_path)
        .with_context(|| format!("reading cached artifact {}", artifact_path.display()))?;
    Ok(CachedKernelArtifact {
        stem: unit.stem.clone(),
        source_path: unit.source_path.clone(),
        artifact_path,
        source_sha256: unit.source_sha256.clone(),
        artifact_sha256: sha256_hex(&bytes),
        artifact_bytes: bytes.len() as u64,
        cache_hit,
    })
}

fn detect_compiler_signature(target: &EngineTarget) -> String {
    match target {
        EngineTarget::Cuda {
            arch,
            cluster16,
            fast_math,
        } => {
            let policy = CudaJitCompiler::from_env();
            if policy != CudaJitCompiler::Nvcc
                && let Some((major, minor)) = nvrtc_version()
            {
                return sha256_hex(
                    format!("nvrtc|{major}.{minor}|{arch}|{cluster16}|{fast_math}").as_bytes(),
                );
            }
            let nvcc = find_nvcc();
            let ver = Command::new(&nvcc)
                .arg("--version")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                .unwrap_or_default();
            sha256_hex(format!("nvcc|{ver}|{arch}|{cluster16}|{fast_math}").as_bytes())
        }
        EngineTarget::Rocm { arch } => {
            let ver = Command::new("hipcc")
                .arg("--version")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                .unwrap_or_default();
            sha256_hex(format!("rocm|{ver}|{arch}").as_bytes())
        }
        EngineTarget::Metal => {
            let mut cmd = Command::new("xcrun");
            if let Some(dir) = resolve_metal_developer_dir() {
                cmd.env("DEVELOPER_DIR", dir);
            }
            let ver = cmd
                .args(["-sdk", "macosx", "metal", "--version"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                .unwrap_or_default();
            sha256_hex(format!("metal|{ver}").as_bytes())
        }
        EngineTarget::Vulkan => {
            let ver = Command::new("glslc")
                .arg("--version")
                .output()
                .or_else(|_| Command::new("glslangValidator").arg("--version").output())
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                .unwrap_or_default();
            sha256_hex(format!("vulkan|{ver}").as_bytes())
        }
        EngineTarget::Cpu { simd } => format!("cpu-{}", simd.as_str()),
    }
}

fn find_nvcc() -> PathBuf {
    if let Some(p) = env::var_os("NVCC").filter(|v| !v.is_empty()) {
        return PathBuf::from(p);
    }
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(root) = env::var_os(var).filter(|v| !v.is_empty()) {
            let cand = PathBuf::from(root).join("bin").join("nvcc");
            if cand.is_file() {
                return cand;
            }
        }
    }
    PathBuf::from("nvcc")
}

/// Compiles a standalone CUDA `.cu` source file to `.cubin` bytes for `target` via NVRTC
/// (falling back to `nvcc` according to `SIPHON_CUDA_JIT_COMPILER`).
///
/// Used by runtime kernel hot-reload when a `.cu` override is dropped into a JIT directory.
pub fn compile_cuda_source_to_cubin(src: &Path, target: &EngineTarget) -> anyhow::Result<Vec<u8>> {
    let EngineTarget::Cuda {
        arch,
        cluster16,
        fast_math,
    } = target
    else {
        bail!(
            "compile_cuda_source_to_cubin requires a CUDA target, got {}",
            target.backend()
        );
    };
    let policy = CudaJitCompiler::from_env();
    if policy != CudaJitCompiler::Nvcc {
        match compile_cubin_nvrtc(src, arch, *cluster16, *fast_math) {
            Ok(cubin) => return Ok(cubin),
            Err(err) if policy == CudaJitCompiler::Nvrtc => return Err(err),
            Err(err) => {
                eprintln!(
                    "[siphon-jit] NVRTC fallback to nvcc for {}: {err}",
                    src.file_name().and_then(|s| s.to_str()).unwrap_or("module")
                );
            }
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let out_cubin = env::temp_dir().join(format!(
        "siphon_hotreload_{}_{seq}.cubin",
        std::process::id()
    ));
    let res = compile_cuda_cubin_nvcc(src, &out_cubin, arch, *cluster16, *fast_math);
    let bytes = res.and_then(|()| {
        fs::read(&out_cubin)
            .with_context(|| format!("reading compiled cubin {}", out_cubin.display()))
    });
    let _ = fs::remove_file(&out_cubin);
    bytes
}

fn compile_cuda_cubin(
    src: &Path,
    out_cubin: &Path,
    arch: &str,
    cluster16: bool,
    fast_math: bool,
) -> anyhow::Result<()> {
    let policy = CudaJitCompiler::from_env();
    if policy != CudaJitCompiler::Nvcc {
        match compile_cubin_nvrtc(src, arch, cluster16, fast_math) {
            Ok(cubin) => return write_atomic(out_cubin, &cubin),
            Err(err) if policy == CudaJitCompiler::Nvrtc => return Err(err),
            Err(err) => {
                eprintln!(
                    "[siphon-jit] NVRTC fallback to nvcc for {}: {err}",
                    src.file_name().and_then(|s| s.to_str()).unwrap_or("module")
                );
            }
        }
    }
    compile_cuda_cubin_nvcc(src, out_cubin, arch, cluster16, fast_math)
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn compile_cuda_cubin_nvcc(
    src: &Path,
    out_cubin: &Path,
    arch: &str,
    cluster16: bool,
    fast_math: bool,
) -> anyhow::Result<()> {
    let nvcc = find_nvcc();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = out_cubin.with_extension(format!("cubin.tmp.{}.{seq}", std::process::id()));
    let mut cmd = Command::new(&nvcc);
    cmd.arg("-cubin")
        .arg("-std=c++20")
        .arg("-O3")
        .arg("--expt-relaxed-constexpr")
        .arg(format!("--gpu-architecture={arch}"))
        .arg(format!("-DSIPHON_CLUSTER16={}", u8::from(cluster16)));
    if !matches!(arch, "sm_120a" | "sm_121a") {
        cmd.arg("-DSIPHON_SM89=1");
    }
    if !matches!(
        arch,
        "sm_120a" | "sm_121a" | "sm_100a" | "sm_103a" | "sm_90a" | "sm_89" | "sm_86" | "sm_80"
    ) {
        cmd.arg("-DSIPHON_CUBLAS_FALLBACK=1");
    }
    if fast_math {
        cmd.arg("--use_fast_math");
    }
    cmd.arg(src).arg("-o").arg(&tmp);

    let out = cmd
        .output()
        .with_context(|| format!("invoking `{}` to compile {}", nvcc.display(), src.display()))?;
    if !out.status.success() {
        let _ = fs::remove_file(&tmp);
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("nvcc failed compiling {}:\n{stderr}", src.display());
    }
    fs::rename(&tmp, out_cubin)
        .with_context(|| format!("committing {} -> {}", tmp.display(), out_cubin.display()))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, path)
        .with_context(|| format!("renaming {} -> {}", tmp.display(), path.display()))
}

#[derive(Serialize)]
struct JitManifestModuleEntry<'a> {
    artifact: String,
    format: &'a str,
    source_sha256: &'a str,
    artifact_sha256: &'a str,
}

#[derive(Serialize)]
struct JitManifestFile<'a> {
    schema_version: u32,
    arch: &'a str,
    profile: &'a str,
    modules: BTreeMap<&'a str, JitManifestModuleEntry<'a>>,
}

fn write_jit_manifest(
    manifest_dir: &Path,
    target_key: &str,
    profile_label: &str,
    backend: EngineBackend,
    artifacts: &[CachedKernelArtifact],
) -> anyhow::Result<PathBuf> {
    let mut modules = BTreeMap::new();
    for art in artifacts {
        let format = match backend {
            EngineBackend::Cuda => {
                if art.artifact_path.extension().and_then(|e| e.to_str()) == Some("cubin") {
                    "cubin"
                } else {
                    "cu"
                }
            }
            EngineBackend::Rocm => "hsaco",
            EngineBackend::Metal => "metallib",
            EngineBackend::Vulkan => "spv",
            EngineBackend::Cpu => "cpp",
        };
        modules.insert(
            art.stem.as_str(),
            JitManifestModuleEntry {
                artifact: art.artifact_path.display().to_string(),
                format,
                source_sha256: art.source_sha256.as_str(),
                artifact_sha256: art.artifact_sha256.as_str(),
            },
        );
    }
    let manifest = JitManifestFile {
        schema_version: JIT_MANIFEST_SCHEMA_VERSION,
        arch: target_key,
        profile: profile_label,
        modules,
    };
    let json = serde_json::to_string_pretty(&manifest).context("serializing JIT manifest.json")?;
    let path = manifest_dir.join("manifest.json");
    write_if_changed(&path, json.as_bytes())?;
    Ok(path)
}
