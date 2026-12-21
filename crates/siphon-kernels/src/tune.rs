//! Hardware-aware Laminar tactic racing and `recipes.json` override integration.
//!
//! Lets users race declarative `ScalarKernel`, `Contract`, and stdlib kernel tactics on their
//! live GPU (`siphon kernels tune`), saves winning schedules into
//! `<cache_root>/<target>/recipes.json`, and automatically layers those recipes during every
//! subsequent JIT emission (`siphon kernels jit`, `siphon bench`, `siphon serve`).

#[cfg(feature = "tune")]
use std::time::Instant;
use std::{
    env,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, bail};
use laminar_core::{dsl::KernelProgram, recipes::RecipeSet};
#[cfg(feature = "tune")]
use laminar_core::{
    dsl::{KernelBody, KernelContract, TargetArch},
    recipes::RecipeOpKind,
};
#[cfg(feature = "tune")]
use laminar_runtime::{
    autotune::{AutotuneConfig, TacticTuneReport, autotune_contract, contract_from_program},
    cache::KernelCache,
    cuda::CudaRuntime,
};
#[cfg(all(feature = "tune", target_os = "macos"))]
use laminar_runtime::{metal::MetalRuntime, metal_tools::autotune_metal_contract};
use serde::{Deserialize, Serialize};

#[cfg(feature = "tune")]
use crate::{catalog::plan_units, target::EngineBackend};
use crate::{jit::KernelJitCache, profile::ModelKernelProfile, target::EngineTarget};

/// Environment variable pointing to an explicit Laminar `recipes.json` override file.
pub const ENV_RECIPES: &str = "SIPHON_RECIPES";

/// Default filename inside `<cache_root>/<target_key>/` storing locally tuned Laminar recipes.
pub const RECIPES_FILENAME: &str = "recipes.json";

/// Returns the default recipe file path for `target` inside `cache_root`.
#[must_use]
pub fn default_recipes_path(cache_root: &Path, target: &EngineTarget) -> PathBuf {
    cache_root.join(target.cache_key()).join(RECIPES_FILENAME)
}

/// Resolves and loads effective Laminar recipes for `target`, layering user overrides on top of
/// Laminar's built-in hardware recipe catalog.
///
/// Precedence:
/// 1. `explicit_path` (e.g. `--recipes <PATH>`)
/// 2. `$SIPHON_RECIPES` environment variable
/// 3. `<cache_root>/<target_key>/recipes.json` (written by `siphon kernels tune`)
///
/// Returns `Ok(None)` when no user recipe file exists at any checked location.
pub fn load_effective_recipes(
    target: &EngineTarget,
    explicit_path: Option<&Path>,
    cache_root: Option<&Path>,
) -> anyhow::Result<Option<(RecipeSet, PathBuf)>> {
    let candidate = if let Some(path) = explicit_path {
        Some((path.to_path_buf(), true))
    } else if let Some(env_path) = env::var_os(ENV_RECIPES).filter(|v| !v.is_empty()) {
        Some((PathBuf::from(env_path), true))
    } else {
        cache_root.map(|root| (default_recipes_path(root, target), false))
    };

    let Some((path, required)) = candidate else {
        return Ok(None);
    };
    if !path.is_file() {
        if required {
            bail!("Laminar recipe file {} does not exist", path.display());
        }
        return Ok(None);
    }
    let user = RecipeSet::from_file(&path)
        .with_context(|| format!("loading Laminar recipes from {}", path.display()))?;
    let merged = RecipeSet::builtin().with_overrides(user);
    Ok(Some((merged, path)))
}

/// Applies `recipes` to every non-intrinsic [`KernelProgram`] in `programs`, returning how many
/// kernels received a recipe override.
#[must_use]
pub fn apply_recipes_to_programs(
    programs: &mut [KernelProgram],
    target: &EngineTarget,
    recipes: &RecipeSet,
) -> usize {
    let spec = target.to_laminar_target_spec();
    recipes.apply_to_programs_for_target(&spec, programs)
}

/// Options controlling [`tune_profile`].
#[derive(Clone, Debug)]
pub struct TuneOptions {
    /// Maximum number of top ranked tactics to compile & time per kernel (default `8`).
    pub top_k: usize,
    /// Optional substring filter restricting which kernels are raced.
    pub filter: Option<String>,
    /// Explicit destination `recipes.json` path (defaults to `<cache_root>/<target>/recipes.json`).
    pub output_path: Option<PathBuf>,
    /// Skip live GPU execution and select purely from Laminar's analytical cost model.
    pub offline: bool,
    /// Include Laminar's canonical `ScalarKernel` & `Contract` benchmark descriptors alongside
    /// the profile's declarative kernels when tuning.
    pub include_descriptors: bool,
}

impl Default for TuneOptions {
    fn default() -> Self {
        Self {
            top_k: 8,
            filter: None,
            output_path: None,
            offline: false,
            include_descriptors: true,
        }
    }
}

/// Tuning result for a single declarative kernel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KernelTuneOutcome {
    /// Kernel name (e.g. `"tile_qwen4_rms_norm_1p"`).
    pub kernel: String,
    /// High-level op kind (`"scalar_kernel"`, `"contract"`, `"quant_gemv"`, etc.).
    pub op_kind: String,
    /// Number of tactic candidates evaluated.
    pub candidates_evaluated: usize,
    /// Winning tactic ID, if any passed audit + parity.
    pub best_tactic: Option<String>,
    /// Winning median latency in microseconds (when empirically timed on GPU).
    pub best_us: Option<f64>,
    /// Winning effective memory bandwidth in GB/s (when empirically timed on GPU).
    pub best_bw_gbs: Option<f64>,
    /// True if served from Laminar's persistent tactic timing cache.
    pub cache_hit: bool,
    /// True if measured empirically on live GPU hardware.
    pub empirical: bool,
    /// Whether a `RecipeEntry` was saved/upserted into `recipes.json`.
    pub recipe_saved: bool,
}

/// Aggregate report returned by [`tune_profile`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuneReport {
    /// Target cache key (`"cuda-sm_120a-c1-fm0"`, `"metal"`, etc.).
    pub target: String,
    /// Laminar target preset ID (`"rtx5090"`, `"apple-m5-max"`, etc.).
    pub target_id: String,
    /// Model profile label.
    pub profile: String,
    /// Path where the resulting `recipes.json` was written.
    pub recipes_path: PathBuf,
    /// Total recipes stored in `recipes.json` after upserting winners.
    pub total_recipes: usize,
    /// Per-kernel tactic-racing outcomes.
    pub kernels: Vec<KernelTuneOutcome>,
    /// Total wall-clock elapsed time in milliseconds.
    pub elapsed_ms: u64,
}

#[cfg(feature = "tune")]
fn collect_tunable_programs(
    target: &EngineTarget,
    profile: &ModelKernelProfile,
    opts: &TuneOptions,
) -> anyhow::Result<Vec<KernelProgram>> {
    let units = plan_units(target, profile)?;
    let mut programs = Vec::new();
    let mut seen = std::collections::BTreeSet::new();

    for unit in units {
        if let Some(unit_progs) = unit.into_programs() {
            for prog in unit_progs {
                if is_tunable_body(&prog.body) && seen.insert(prog.name.clone()) {
                    programs.push(prog);
                }
            }
        }
    }

    if opts.include_descriptors {
        for name in [
            "tile_qwen4_rms_norm_1p",
            "contract_qwen4_nvfp4_gemv_k2048",
            "contract_qwen4_fp8_gemv_k2048",
            "tiled_gemm_int8_scaled_64x128",
            "scan_gdn_conv1d_silu",
        ] {
            if let Some(prog) = laminar_core::dsl::embedded_program(name)
                && is_tunable_body(&prog.body)
                && seen.insert(prog.name.clone())
            {
                programs.push(prog);
            }
        }
    }

    if let Some(ref substr) = opts.filter {
        programs.retain(|p| p.name.contains(substr.as_str()));
    }
    Ok(programs)
}

#[cfg(feature = "tune")]
const fn is_tunable_body(body: &KernelBody) -> bool {
    matches!(
        body,
        KernelBody::ScalarKernel(_)
            | KernelBody::Contract(_)
            | KernelBody::TiledGemmDesc(_)
            | KernelBody::Scan(_)
            | KernelBody::QuantGemv { .. }
            | KernelBody::RmsNorm { .. }
            | KernelBody::SwiGluFused { .. }
    )
}

#[cfg(feature = "tune")]
fn build_contract_for_program(
    prog: &KernelProgram,
    target_spec: &laminar_core::target::TargetSpec,
    cfg: &AutotuneConfig,
) -> KernelContract {
    match prog.body {
        KernelBody::ScalarKernel(_)
        | KernelBody::Contract(_)
        | KernelBody::TiledGemmDesc(_)
        | KernelBody::Scan(_) => {
            let mut contract = KernelContract::from_program(&prog.name, prog.clone())
                .with_auto_tactics(target_spec)
                .require_pdl_safe(true);
            if cfg.reject_spills {
                contract = contract.require_zero_spills();
            }
            contract
        }
        _ => contract_from_program(prog, target_spec, cfg),
    }
}

/// Races hardware-aware Laminar tactics on the local GPU for declarative kernels in `(target,
/// profile)` and persists winning overrides into `<cache_root>/<target>/recipes.json`.
#[cfg(feature = "tune")]
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates cross-backend CUDA/Metal tactic racing and recipes.json persistence"
)]
pub fn tune_profile(
    cache: &KernelJitCache,
    target: &EngineTarget,
    profile: &ModelKernelProfile,
    opts: &TuneOptions,
) -> anyhow::Result<TuneReport> {
    let start = Instant::now();
    let target_spec = target.to_laminar_target_spec();
    let programs = collect_tunable_programs(target, profile, opts)?;
    let recipes_path = opts
        .output_path
        .clone()
        .unwrap_or_else(|| default_recipes_path(cache.root(), target));

    let mut recipe_set = if recipes_path.is_file() {
        RecipeSet::from_file(&recipes_path).unwrap_or_default()
    } else {
        RecipeSet::default()
    };

    let lam_cache = KernelCache::new(cache.root().join("laminar-autotune"))?;
    let cfg = AutotuneConfig {
        top_k: opts.top_k.max(1),
        ..AutotuneConfig::default()
    };

    let mut cuda_rt = if !opts.offline && target.backend() == EngineBackend::Cuda {
        match CudaRuntime::new(0, lam_cache.clone()) {
            Ok(rt) => Some(rt),
            Err(err) => {
                eprintln!("[siphon-tune] CUDA runtime unavailable ({err}); running offline");
                None
            }
        }
    } else {
        None
    };

    #[cfg(target_os = "macos")]
    let metal_rt = if !opts.offline && target.backend() == EngineBackend::Metal {
        match MetalRuntime::new(&lam_cache) {
            Ok(rt) => Some(rt),
            Err(err) => {
                eprintln!("[siphon-tune] Metal runtime unavailable ({err}); running offline");
                None
            }
        }
    } else {
        None
    };

    let mut outcomes = Vec::with_capacity(programs.len());
    for prog in &programs {
        let op_kind = RecipeOpKind::from_body(&prog.body);
        let contract = build_contract_for_program(prog, &target_spec, &cfg);
        let report_res: anyhow::Result<TacticTuneReport> = match target.backend() {
            EngineBackend::Cuda => {
                autotune_contract(cuda_rt.as_mut(), &lam_cache, &contract, &target_spec, &cfg)
            }
            EngineBackend::Metal => {
                #[cfg(target_os = "macos")]
                {
                    autotune_metal_contract(
                        metal_rt.as_ref(),
                        &lam_cache,
                        &contract,
                        &target_spec,
                        &cfg,
                    )
                }
                #[cfg(not(target_os = "macos"))]
                {
                    bail!("Metal tactic racing is only supported on macOS Apple Silicon hosts")
                }
            }
            other => bail!("live tactic racing is supported for cuda and metal, not {other}"),
        };

        let report = match report_res {
            Ok(r) => r,
            Err(err) => {
                eprintln!("[siphon-tune] skipping `{}`: {err}", prog.name);
                continue;
            }
        };

        let best = report
            .candidates
            .iter()
            .find(|c| c.rejected_reason.is_none());
        let mut recipe_saved = false;
        if let Some(entry) = report.to_recipe_entry(op_kind, 1000) {
            recipe_set.upsert_entry(entry);
            recipe_saved = true;
        }
        outcomes.push(KernelTuneOutcome {
            kernel: prog.name.clone(),
            op_kind: format!("{op_kind:?}"),
            candidates_evaluated: report.candidates.len(),
            best_tactic: report.best_tactic_id.clone(),
            best_us: best.and_then(|c| c.measured_us),
            best_bw_gbs: best.and_then(|c| c.achieved_bw_gbs),
            cache_hit: report.cache_hit,
            empirical: report.empirical,
            recipe_saved,
        });
    }

    if let Some(parent) = recipes_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    recipe_set
        .save_to_file(&recipes_path)
        .with_context(|| format!("saving Laminar recipes to {}", recipes_path.display()))?;

    // Ensure TargetArch import stays referenced on non-macOS builds too.
    let _ = TargetArch::Metal;

    Ok(TuneReport {
        target: target.cache_key(),
        target_id: target_spec.id,
        profile: profile.label(),
        recipes_path,
        total_recipes: recipe_set.recipes.len(),
        kernels: outcomes,
        elapsed_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}

/// Races hardware-aware Laminar tactics on the local GPU for declarative kernels in `(target,
/// profile)`.
///
/// Returns an error when `siphon-kernels` is built without the `tune` feature.
#[cfg(not(feature = "tune"))]
pub fn tune_profile(
    _cache: &KernelJitCache,
    _target: &EngineTarget,
    _profile: &ModelKernelProfile,
    _opts: &TuneOptions,
) -> anyhow::Result<TuneReport> {
    bail!("siphon-kernels was built without the `tune` feature")
}
