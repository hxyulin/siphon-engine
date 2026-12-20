//! Streaming sharded checkpoint packer for DeepSeek-V4.1-Flash producing ready-to-serve
//! Hugging Face directories (`*.safetensors` + `model.safetensors.index.json` + `dsv41_quant.json`).
//!
//! Supported recipes ([`Dsv41PackRecipe`]):
//! - **`spark-2x-3bpw`** (`Spark2x3Bpw`): Uniform max-quality — all 40 layers
//!   `w1/w3/w2 = AbsVq4d256` (`3.0625 bpw` g256, `GRID=9, CD=2`) -> `~193.8 GiB` MoE +
//!   `~9.3 GiB` untouched FP8/BF16 dense = `~203 GiB` across 2× DGX Sparks.
//! - **`spark-2x-2.9bpw`** / **`spark-2x-2.7bpw`** (`Spark2x29Bpw`): Extra headroom — protects
//!   sensitive `w2` (`3.8–4.5×` more sensitive than `w1/w3` on SwiGLU) with `w2 = AbsVq4d256`
//!   (`3.0625 bpw`) and `w1/w3 = AbsVq4096` (`2.5625 bpw`) -> `2.73 bpw`, `~173 GiB` MoE.
//! - **`spark-2x-w2-nvfp4`** (`Spark2xW2Nvfp4`): Zero quant loss on `w2` — `w2` kept 100%
//!   untouched native ModelOpt NVFP4 (`4.50 bpw`) + `w1/w3 = AbsVq4096` (`2.5625 bpw`) ->
//!   `3.21 bpw` avg, `~203 GiB` MoE.
//! - **`spark-2x-backheavy`** (`Spark2xBackHeavy`): Matches layer + `w2` sensitivity curve —
//!   front half (`0..N/2`) uses `w2 = AbsVq4d256` + `w1/w3 = AbsVq4096`, back half (`N/2..N`)
//!   uses `w2 = native NVFP4` + `w1/w3 = AbsVq4d256` -> `~3.14 bpw` avg, `~199 GiB` MoE.
//! - **`nvfp4`** (`Nvfp4`): Lossless contiguous-slab repack keeping ModelOpt NVFP4 intact
//!   (for 4× Sparks / multi-GPU nodes).
//!
//! Supports **stage-split output** (`stage: Option<(usize, usize)>`, e.g., `Some((0, 20))` for
//! Spark A + Engram shard symlinks, `Some((20, 40))` for Spark B + MTP + head + embed) and
//! streams one layer shard at a time so peak host RAM stays `< 16 GB`.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{BufWriter, Read as _, Seek as _, SeekFrom, Write as _},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    absvq::{MoeMatrixFormat, quantize_nvfp4_slab_to_absvq4d256, quantize_nvfp4_slab_to_absvq4096},
    engram::read_safetensors_header_json,
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::{
    absvq::{ABSVQ_4D256_CB, ABSVQ_4096_CB},
    gpu::{Gpu, KernelArgs, load_module},
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
struct GpuAbsVqPacker {
    gpu: Gpu,
    quant_4d256: cudarc::driver::CudaFunction,
    quant_4096: cudarc::driver::CudaFunction,
    cb_4d256: cudarc::driver::CudaSlice<u8>,
    cb_4096: cudarc::driver::CudaSlice<u8>,
    _module: std::sync::Arc<cudarc::driver::CudaModule>,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl GpuAbsVqPacker {
    fn new(device_ordinal: usize) -> Result<Self> {
        use siphon_kernels::{
            CanonicalBundleSpec, CanonicalKvPrecision, CanonicalMoeKind, KernelJitCache,
        };

        let gpu = Gpu::new(device_ordinal)
            .with_context(|| format!("opening CUDA device {device_ordinal} for AbsVQ packer"))?;
        let target = gpu.arch_caps().to_engine_target();
        let bundle_spec = CanonicalBundleSpec {
            weight_precisions: Vec::new(),
            kv_precision: CanonicalKvPrecision::Bf16,
            attention_modes: Vec::new(),
            moe: CanonicalMoeKind::None,
            include_dflash: false,
            include_nvfp4_embed: false,
            include_mamba2: false,
            include_frontier_ops: true,
        };
        let cache = KernelJitCache::default_root();
        let stem = "laminar_absvq_quant";
        let artifact = cache
            .compile_canonical_cuda_bundle(&target, stem, &bundle_spec)
            .context("compiling canonical AbsVQ quantizer CUDA bundle")?;
        let cubin_bytes = fs::read(&artifact.artifact_path).with_context(|| {
            format!(
                "reading compiled canonical cubin {}",
                artifact.artifact_path.display()
            )
        })?;
        let module = load_module(gpu.context(), stem, &cubin_bytes)?;
        let quant_4d256 = module
            .load_function("laminar_quant_nvfp4_to_absvq4d256")
            .context("loading laminar_quant_nvfp4_to_absvq4d256")?;
        let quant_4096 = module
            .load_function("laminar_quant_nvfp4_to_absvq4096")
            .context("loading laminar_quant_nvfp4_to_absvq4096")?;
        let stream = gpu.stream();
        let cb_4d256 = stream.clone_htod(ABSVQ_4D256_CB.as_slice())?;
        let cb_4096 = stream.clone_htod(ABSVQ_4096_CB.as_slice())?;
        Ok(Self {
            gpu,
            quant_4d256,
            quant_4096,
            cb_4d256,
            cb_4096,
            _module: module,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes one contiguous NVFP4 routed-expert slab on CUDA GPU in VRAM-bounded batches"
    )]
    fn quantize_slab(
        &self,
        fmt: MoeMatrixFormat,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        use cudarc::driver::{DevicePtr as _, LaunchConfig};

        ensure!(
            in_dim.is_multiple_of(256),
            "in_dim ({in_dim}) must be a multiple of 256"
        );
        ensure!(gs2.len() == n_experts);
        let n_chunks = in_dim / 256;
        let (func, cb_gpu, row_code_bytes) = match fmt {
            MoeMatrixFormat::AbsVq4d256 => (&self.quant_4d256, &self.cb_4d256, n_chunks * 96),
            MoeMatrixFormat::AbsVq4096 => (&self.quant_4096, &self.cb_4096, n_chunks * 80),
            other => bail!("GpuAbsVqPacker does not handle {other:?}"),
        };
        let row_scale_bytes = (in_dim >> group_shift) * 2;
        let q_exp_bytes = out_dim * (in_dim / 2);
        let in_scale_exp_bytes = out_dim * (in_dim / 16);
        let code_exp_bytes = out_dim * row_code_bytes;
        let out_scale_exp_bytes = out_dim * row_scale_bytes;

        let mut codes_all = vec![0u8; n_experts * code_exp_bytes];
        let mut scales_all = vec![0u8; n_experts * out_scale_exp_bytes];

        // Cap per-launch GPU working set at ~512 MiB so packing succeeds even on 8 GB GPUs
        // while keeping full RTX 5090 / DGX Spark SM saturation.
        let bytes_per_expert =
            q_exp_bytes + in_scale_exp_bytes + code_exp_bytes + out_scale_exp_bytes;
        let experts_per_batch = (512 * 1024 * 1024 / bytes_per_expert.max(1)).clamp(1, n_experts);
        let stream = self.gpu.stream();

        for e0 in (0..n_experts).step_by(experts_per_batch) {
            let e1 = (e0 + experts_per_batch).min(n_experts);
            let ce = e1 - e0;
            let rows = ce * out_dim;

            let weight_q_gpu = stream.clone_htod(&nvfp4_q[e0 * q_exp_bytes..e1 * q_exp_bytes])?;
            let weight_scale_gpu =
                stream.clone_htod(&nvfp4_s[e0 * in_scale_exp_bytes..e1 * in_scale_exp_bytes])?;
            let gs2_gpu = stream.clone_htod(&gs2[e0..e1])?;
            let codes_gpu = stream.alloc_zeros::<u8>(rows * row_code_bytes)?;
            let scales_gpu = stream.alloc_zeros::<u8>(rows * row_scale_bytes)?;

            let mut args = KernelArgs::default();
            args.arg(weight_q_gpu.device_ptr(stream).0)
                .arg(weight_scale_gpu.device_ptr(stream).0)
                .arg(gs2_gpu.device_ptr(stream).0)
                .arg(cb_gpu.device_ptr(stream).0)
                .arg(codes_gpu.device_ptr(stream).0)
                .arg(scales_gpu.device_ptr(stream).0)
                .arg(rows as u32)
                .arg(in_dim as u32)
                .arg(out_dim as u32)
                .arg(group_shift);
            let cfg = LaunchConfig {
                grid_dim: (((rows * n_chunks) as u32).div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: exact ABI match for `laminar_quant_nvfp4_to_absvq{4d256,4096}`.
            unsafe { args.launch(stream, func, cfg) }?;

            stream.memcpy_dtoh(
                &codes_gpu,
                &mut codes_all[e0 * code_exp_bytes..e1 * code_exp_bytes],
            )?;
            stream.memcpy_dtoh(
                &scales_gpu,
                &mut scales_all[e0 * out_scale_exp_bytes..e1 * out_scale_exp_bytes],
            )?;
        }

        Ok((codes_all, scales_all))
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
struct GpuAbsVqPacker;

/// Manifest format identifier stored in `dsv41_quant.json`.
pub const DSV41_MANIFEST_FORMAT: &str = "siphon-dsv41-v1";
/// Manifest filename written into packed output directories.
pub const DSV41_MANIFEST_FILENAME: &str = "dsv41_quant.json";
/// Maximum bytes per non-layer output shard (embed/head/mtp/vision).
const MAX_MISC_SHARD_BYTES: usize = 4_500_000_000;

/// Supported DeepSeek-V4.1 packing recipes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dsv41PackRecipe {
    /// Uniform max-quality: all layers `w1/w3/w2 = AbsVq4d256` (`3.0625 bpw` g256).
    #[serde(rename = "spark-2x-3bpw")]
    Spark2x3Bpw,
    /// Extra headroom (`w2`-protected): all layers `w2 = AbsVq4d256` (`3.0625 bpw`) +
    /// `w1/w3 = AbsVq4096` (`2.5625 bpw`, `2.73 bpw` avg, `~173 GiB` MoE).
    #[serde(rename = "spark-2x-2.9bpw")]
    Spark2x29Bpw,
    /// Zero quant loss on `w2`: all layers `w2 = native NVFP4` (`4.50 bpw`) +
    /// `w1/w3 = AbsVq4096` (`2.5625 bpw`, `3.21 bpw` avg, `~203 GiB` MoE).
    #[serde(rename = "spark-2x-w2-nvfp4")]
    Spark2xW2Nvfp4,
    /// Sensitivity-matched back-heavy split: front half (`layer < N/2`) uses `w2 = AbsVq4d256` +
    /// `w1/w3 = AbsVq4096`; back half (`layer >= N/2`) uses `w2 = native NVFP4` +
    /// `w1/w3 = AbsVq4d256` (`~3.14 bpw` avg, `~199 GiB` MoE).
    #[serde(rename = "spark-2x-backheavy")]
    Spark2xBackHeavy,
    /// Lossless contiguous-slab repack keeping ModelOpt NVFP4 intact.
    #[serde(rename = "nvfp4")]
    Nvfp4,
}

impl Dsv41PackRecipe {
    /// Parses a CLI `--recipe` string into a [`Dsv41PackRecipe`].
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "spark-2x-3bpw" | "3bpw" => Ok(Self::Spark2x3Bpw),
            "spark-2x-2.9bpw" | "spark-2x-2.7bpw" | "2.9bpw" | "2.7bpw" => Ok(Self::Spark2x29Bpw),
            "spark-2x-w2-nvfp4" | "w2-nvfp4" => Ok(Self::Spark2xW2Nvfp4),
            "spark-2x-backheavy" | "backheavy" => Ok(Self::Spark2xBackHeavy),
            "nvfp4" => Ok(Self::Nvfp4),
            other => bail!(
                "unknown DeepSeek-V4.1 pack recipe `{other}`; expected one of: \
                 spark-2x-3bpw, spark-2x-2.9bpw, spark-2x-2.7bpw, spark-2x-w2-nvfp4, \
                 spark-2x-backheavy, nvfp4"
            ),
        }
    }

    /// Canonical string identifier for manifests and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Spark2x3Bpw => "spark-2x-3bpw",
            Self::Spark2x29Bpw => "spark-2x-2.9bpw",
            Self::Spark2xW2Nvfp4 => "spark-2x-w2-nvfp4",
            Self::Spark2xBackHeavy => "spark-2x-backheavy",
            Self::Nvfp4 => "nvfp4",
        }
    }

    /// Log2 scale group size (`8` = g256 for AbsVQ recipes, `4` = block-16 for pure NVFP4).
    #[must_use]
    pub const fn group_shift(self) -> u32 {
        match self {
            Self::Spark2x3Bpw
            | Self::Spark2x29Bpw
            | Self::Spark2xW2Nvfp4
            | Self::Spark2xBackHeavy => 8,
            Self::Nvfp4 => 4,
        }
    }

    /// Returns `(w1_fmt, w3_fmt, w2_fmt)` for decoder layer `layer_id` out of `num_hidden_layers`.
    #[must_use]
    pub const fn layer_formats_for_layer(
        self,
        layer_id: usize,
        num_hidden_layers: usize,
    ) -> (MoeMatrixFormat, MoeMatrixFormat, MoeMatrixFormat) {
        match self {
            Self::Spark2x3Bpw => (
                MoeMatrixFormat::AbsVq4d256,
                MoeMatrixFormat::AbsVq4d256,
                MoeMatrixFormat::AbsVq4d256,
            ),
            Self::Spark2x29Bpw => (
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4d256,
            ),
            Self::Spark2xW2Nvfp4 => (
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::Nvfp4,
            ),
            Self::Spark2xBackHeavy => {
                if layer_id < num_hidden_layers / 2 {
                    (
                        MoeMatrixFormat::AbsVq4096,
                        MoeMatrixFormat::AbsVq4096,
                        MoeMatrixFormat::AbsVq4d256,
                    )
                } else {
                    (
                        MoeMatrixFormat::AbsVq4d256,
                        MoeMatrixFormat::AbsVq4d256,
                        MoeMatrixFormat::Nvfp4,
                    )
                }
            }
            Self::Nvfp4 => (
                MoeMatrixFormat::Nvfp4,
                MoeMatrixFormat::Nvfp4,
                MoeMatrixFormat::Nvfp4,
            ),
        }
    }

    /// Returns `(w1_fmt, w3_fmt, w2_fmt)` for uniform recipes (or front-half default for
    /// layer-varying recipes like [`Self::Spark2xBackHeavy`]).
    #[must_use]
    pub const fn layer_formats(self) -> (MoeMatrixFormat, MoeMatrixFormat, MoeMatrixFormat) {
        self.layer_formats_for_layer(0, 40)
    }
}

/// Options controlling [`pack_dsv41_checkpoint`].
#[derive(Debug, Clone)]
pub struct Dsv41PackOptions {
    /// Target expert quantization recipe.
    pub recipe: Dsv41PackRecipe,
    /// Optional pipeline-parallel stage layer range `[start_layer, end_layer)`.
    ///
    /// - `None`: packs the full checkpoint.
    /// - `Some((0, 20))`: Spark A stage (embed + vision + layers `0..20` + Engram layer symlinks in `0..20`).
    /// - `Some((20, 40))`: Spark B stage (embed + layers `20..40` + norm + head + MTP/DSpark).
    pub stage: Option<(usize, usize)>,
    /// Whether to preserve vision/aligner tensors on stage 0 / full pack (default `true`).
    pub include_vision: bool,
}

impl Dsv41PackOptions {
    /// Creates options for a full (non-split) pack with the given recipe.
    #[must_use]
    pub const fn full(recipe: Dsv41PackRecipe) -> Self {
        Self {
            recipe,
            stage: None,
            include_vision: true,
        }
    }

    /// Creates options for a pipeline stage `[start_layer, end_layer)`.
    #[must_use]
    pub const fn for_stage(recipe: Dsv41PackRecipe, start_layer: usize, end_layer: usize) -> Self {
        Self {
            recipe,
            stage: Some((start_layer, end_layer)),
            include_vision: start_layer == 0,
        }
    }
}

/// Per-layer MoE quantization descriptor recorded in `dsv41_quant.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41LayerQuantSpec {
    /// Format of `w1` (`[E, moe_inter, hidden]`).
    pub w1: MoeMatrixFormat,
    /// Format of `w3` (`[E, moe_inter, hidden]`).
    pub w3: MoeMatrixFormat,
    /// Format of `w2` (`[E, hidden, moe_inter]`).
    pub w2: MoeMatrixFormat,
    /// Log2 scale group size (`8` = g256, `4` = block-16 NVFP4).
    pub group_shift: u32,
}

/// Manifest written to `dsv41_quant.json` describing a packed DeepSeek-V4.1 checkpoint (or stage).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41QuantManifest {
    /// Format version tag (`"siphon-dsv41-v1"`).
    pub format: String,
    /// Recipe identifier (`"spark-2x-3bpw"`, `"spark-2x-2.9bpw"`, or `"nvfp4"`).
    pub recipe: Dsv41PackRecipe,
    /// Default log2 scale group size (`8` for g256 AbsVQ, `4` for NVFP4).
    pub moe_group_shift: u32,
    /// Whether routed MoE weights are packed as contiguous per-layer slabs
    /// (`layers.{L}.ffn.experts.w{1,2,3}.{weight,scale}`).
    pub contiguous_moe_slabs: bool,
    /// Total backbone layers in the full model (`40`).
    pub num_hidden_layers: usize,
    /// Optional stage layer range `[start, end)` contained in this directory (`None` = full model).
    #[serde(default)]
    pub stage: Option<(usize, usize)>,
    /// Per-layer MoE quantization specs keyed by decoder layer index.
    pub layers: BTreeMap<usize, Dsv41LayerQuantSpec>,
    /// Engram shard filenames (or paths) keyed by Engram decoder layer index (`1`, `14`).
    #[serde(default)]
    pub engram_shards: BTreeMap<usize, String>,
}

impl Dsv41QuantManifest {
    /// Loads `dsv41_quant.json` from `model_dir`, returning `Ok(None)` if absent.
    pub fn load_optional(model_dir: &Path) -> Result<Option<Self>> {
        let path = model_dir.join(DSV41_MANIFEST_FILENAME);
        if !path.is_file() {
            return Ok(None);
        }
        Self::load(model_dir).map(Some)
    }

    /// Loads and parses `dsv41_quant.json` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join(DSV41_MANIFEST_FILENAME);
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let parsed: Self =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(
            parsed.format == DSV41_MANIFEST_FORMAT,
            "unsupported dsv41 manifest format `{}` (expected `{DSV41_MANIFEST_FORMAT}`)",
            parsed.format
        );
        Ok(parsed)
    }
}

/// Summary returned by [`pack_dsv41_checkpoint`].
#[derive(Debug, Clone)]
pub struct Dsv41PackSummary {
    /// Packing recipe used.
    pub recipe: Dsv41PackRecipe,
    /// Optional stage range `[start, end)`.
    pub stage: Option<(usize, usize)>,
    /// Number of newly written `.safetensors` shards (excluding symlinked Engram shards).
    pub num_shards: usize,
    /// Number of symlinked/referenced Engram shards.
    pub num_engram_shards: usize,
    /// Total tensors recorded in `model.safetensors.index.json`.
    pub num_tensors: usize,
    /// Total tensor data bytes written across output shards.
    pub total_written_bytes: u64,
    /// Elapsed wall-clock seconds.
    pub elapsed_secs: f64,
}

// ---------------------------------------------------------------------------
// Header-only streaming source checkpoint index (0 mmap, 0 data pre-loaded)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SrcTensorLoc {
    shard_path: PathBuf,
    dtype: String,
    shape: Vec<usize>,
    abs_offset: u64,
    byte_len: usize,
}

struct StreamingSourceIndex {
    tensors: BTreeMap<String, SrcTensorLoc>,
}

impl StreamingSourceIndex {
    fn open(src_dir: &Path) -> Result<Self> {
        let mut shard_paths: BTreeSet<PathBuf> = BTreeSet::new();
        let index_path = src_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            if let Some(wm) = root.get("weight_map").and_then(Value::as_object) {
                for val in wm.values() {
                    if let Some(fname) = val.as_str() {
                        let p = Path::new(fname);
                        shard_paths.insert(if p.is_absolute() {
                            p.to_path_buf()
                        } else {
                            src_dir.join(fname)
                        });
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            for entry in
                fs::read_dir(src_dir).with_context(|| format!("listing {}", src_dir.display()))?
            {
                let path = entry?.path();
                if path.extension().is_some_and(|e| e == "safetensors") {
                    shard_paths.insert(path);
                }
            }
        }
        ensure!(
            !shard_paths.is_empty(),
            "no .safetensors files found in {}",
            src_dir.display()
        );

        let mut tensors = BTreeMap::new();
        for path in shard_paths {
            let (header, data_base) = read_safetensors_header_json(&path)?;
            for (name, val) in header {
                if name == "__metadata__" {
                    continue;
                }
                let obj = val.as_object().ok_or_else(|| {
                    anyhow::anyhow!("invalid header entry `{name}` in {}", path.display())
                })?;
                let dtype = obj
                    .get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing dtype for `{name}`"))?
                    .to_owned();
                let shape: Vec<usize> = obj
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing shape for `{name}`"))?
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|u| usize::try_from(u).ok())
                            .ok_or_else(|| anyhow::anyhow!("invalid shape dim for `{name}`"))
                    })
                    .collect::<Result<_>>()?;
                let offsets = obj
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| anyhow::anyhow!("missing data_offsets for `{name}`"))?;
                let start = offsets[0]
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("invalid start offset for `{name}`"))?;
                let end = offsets[1]
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("invalid end offset for `{name}`"))?;
                ensure!(end >= start, "invalid offsets for `{name}`");
                let loc = SrcTensorLoc {
                    shard_path: path.clone(),
                    dtype,
                    shape,
                    abs_offset: data_base + start,
                    byte_len: usize::try_from(end - start)?,
                };
                if tensors.insert(name.clone(), loc).is_some() {
                    bail!("duplicate tensor `{name}` across source shards");
                }
            }
        }
        Ok(Self { tensors })
    }
}

/// Short-lived handle cache opened per layer / per group and dropped immediately after flushing.
struct ShardReaderPool {
    files: HashMap<PathBuf, File>,
}

impl ShardReaderPool {
    fn new() -> Self {
        Self {
            files: HashMap::new(),
        }
    }

    fn read_tensor_bytes(&mut self, loc: &SrcTensorLoc) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; loc.byte_len];
        self.read_tensor_into(loc, &mut buf)?;
        Ok(buf)
    }

    fn read_tensor_into(&mut self, loc: &SrcTensorLoc, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() == loc.byte_len);
        let file = match self.files.entry(loc.shard_path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let f = File::open(&loc.shard_path)
                    .with_context(|| format!("opening {}", loc.shard_path.display()))?;
                e.insert(f)
            }
        };
        file.seek(SeekFrom::Start(loc.abs_offset))?;
        file.read_exact(dst)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Output Safetensors Shard Writer
// ---------------------------------------------------------------------------

struct PendingTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

#[derive(Serialize)]
struct HeaderEntry<'a> {
    dtype: &'a str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

#[derive(Serialize)]
struct IndexFile {
    metadata: IndexMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Serialize)]
struct IndexMetadata {
    total_size: u64,
}

struct StreamingShardWriter {
    dst_dir: PathBuf,
    pending: Vec<PendingTensor>,
    pending_bytes: usize,
    written_shards: Vec<(String, Vec<String>)>,
    external_weight_map: BTreeMap<String, String>,
    total_written_bytes: u64,
    total_tensors: usize,
}

impl StreamingShardWriter {
    fn new(dst_dir: &Path) -> Result<Self> {
        fs::create_dir_all(dst_dir)
            .with_context(|| format!("creating output directory {}", dst_dir.display()))?;
        Ok(Self {
            dst_dir: dst_dir.to_path_buf(),
            pending: Vec::new(),
            pending_bytes: 0,
            written_shards: Vec::new(),
            external_weight_map: BTreeMap::new(),
            total_written_bytes: 0,
            total_tensors: 0,
        })
    }

    fn push(&mut self, name: String, dtype: String, shape: Vec<usize>, data: Vec<u8>) {
        self.pending_bytes += data.len();
        self.pending.push(PendingTensor {
            name,
            dtype,
            shape,
            data,
        });
    }

    fn push_with_limit(
        &mut self,
        name: String,
        dtype: String,
        shape: Vec<usize>,
        data: Vec<u8>,
        max_bytes: usize,
    ) -> Result<()> {
        if !self.pending.is_empty() && self.pending_bytes + data.len() > max_bytes {
            self.flush_shard()?;
        }
        self.push(name, dtype, shape, data);
        Ok(())
    }

    fn register_external(&mut self, tensor_name: String, shard_filename: String) {
        self.external_weight_map.insert(tensor_name, shard_filename);
        self.total_tensors += 1;
    }

    fn flush_shard(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let shard_idx = self.written_shards.len() + 1;
        let tmp_name = format!("shard-{shard_idx:05}.tmp.safetensors");
        let tmp_path = self.dst_dir.join(&tmp_name);

        let mut header_map = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        meta.insert("format".to_owned(), Value::String("pt".to_owned()));
        header_map.insert("__metadata__".to_owned(), Value::Object(meta));

        let mut offset = 0usize;
        let mut names = Vec::with_capacity(self.pending.len());
        for t in &self.pending {
            let end = offset + t.data.len();
            let entry = HeaderEntry {
                dtype: &t.dtype,
                shape: &t.shape,
                data_offsets: [offset, end],
            };
            header_map.insert(t.name.clone(), serde_json::to_value(entry)?);
            names.push(t.name.clone());
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }

        let file = File::create(&tmp_path)
            .with_context(|| format!("creating shard {}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
        let hlen = u64::try_from(header_bytes.len())?;
        w.write_all(&hlen.to_le_bytes())?;
        w.write_all(&header_bytes)?;
        for t in &self.pending {
            w.write_all(&t.data)?;
        }
        w.flush()?;

        self.total_written_bytes += u64::try_from(offset)?;
        self.total_tensors += self.pending.len();
        self.written_shards.push((tmp_name, names));
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
    }

    fn finish(mut self) -> Result<(usize, usize, u64)> {
        self.flush_shard()?;
        let n = self.written_shards.len();
        let mut weight_map = self.external_weight_map;
        for (i, (tmp_name, names)) in self.written_shards.into_iter().enumerate() {
            let final_name = format!("model-{:05}-of-{n:05}.safetensors", i + 1);
            fs::rename(self.dst_dir.join(&tmp_name), self.dst_dir.join(&final_name))?;
            for name in names {
                weight_map.insert(name, final_name.clone());
            }
        }
        let index = IndexFile {
            metadata: IndexMetadata {
                total_size: self.total_written_bytes,
            },
            weight_map,
        };
        let index_json = serde_json::to_string_pretty(&index)?;
        fs::write(
            self.dst_dir.join("model.safetensors.index.json"),
            index_json,
        )?;
        Ok((n, self.total_tensors, self.total_written_bytes))
    }
}

// ---------------------------------------------------------------------------
// Tensor classification & layer packing helpers
// ---------------------------------------------------------------------------

fn parse_layer_index(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("layers.")?;
    let dot = rest.find('.')?;
    let idx: usize = rest[..dot].parse().ok()?;
    Some((idx, &rest[dot + 1..]))
}

/// Parses `ffn.experts.<E>.w{1,2,3}.<suffix>` returning `(expert_idx, proj, suffix)`.
fn parse_expert_subpath(subpath: &str) -> Option<(usize, &str, &str)> {
    let rest = subpath.strip_prefix("ffn.experts.")?;
    let dot1 = rest.find('.')?;
    let expert_idx: usize = rest[..dot1].parse().ok()?;
    let after_e = &rest[dot1 + 1..];
    let dot2 = after_e.find('.')?;
    let proj = &after_e[..dot2];
    if !matches!(proj, "w1" | "w2" | "w3") {
        return None;
    }
    Some((expert_idx, proj, &after_e[dot2 + 1..]))
}

fn read_config_layer_count(src_dir: &Path, discovered_max_layer: Option<usize>) -> Result<usize> {
    let cfg_path = src_dir.join("config.json");
    if cfg_path.is_file() {
        let text = fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let inner = root.get("text_config").unwrap_or(&root);
        if let Some(n) = inner
            .get("num_hidden_layers")
            .or_else(|| root.get("num_hidden_layers"))
            .and_then(Value::as_u64)
        {
            return Ok(usize::try_from(n)?);
        }
    }
    discovered_max_layer.map(|m| m + 1).ok_or_else(|| {
        anyhow::anyhow!(
            "cannot determine num_hidden_layers from {}",
            src_dir.display()
        )
    })
}

fn copy_metadata_assets(src_dir: &Path, dst_dir: &Path) -> Result<()> {
    const FILES: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "engram_token_map.bin",
    ];
    for fname in FILES {
        let src = src_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, dst_dir.join(fname))
                .with_context(|| format!("copying {} to {}", src.display(), dst_dir.display()))?;
        }
    }
    Ok(())
}

fn link_engram_shard(src_shard: &Path, dst_dir: &Path, layer_id: usize) -> String {
    let canonical = fs::canonicalize(src_shard).unwrap_or_else(|_| src_shard.to_path_buf());
    let link_name = format!("engram-layer-{layer_id}.safetensors");
    let link_path = dst_dir.join(&link_name);
    if link_path.exists() || link_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(&link_path);
    }
    #[cfg(unix)]
    {
        if std::os::unix::fs::symlink(&canonical, &link_path).is_ok() {
            return link_name;
        }
    }
    canonical.to_string_lossy().into_owned()
}

/// Packs a DeepSeek-V4.1-Flash ModelOpt NVFP4 checkpoint into an AbsVQ (`3.0625` / `2.9` bpw)
/// or contiguous NVFP4 directory, optionally split into a pipeline stage `Some((start, end))`.
///
/// Streams one decoder layer at a time so peak host RAM stays well below `16 GB` even on the
/// full 40-layer, 384-expert checkpoint, while preserving all dense FP8-32×32-UE8M0, BF16,
/// mHC, compressor/indexer, shared expert, and MTP/DSpark weights 100% untouched.
#[expect(
    clippy::too_many_lines,
    reason = "streams embed/vision, per-layer MoE quantization, head/MTP, engram symlinks, and manifest generation"
)]
pub fn pack_dsv41_checkpoint(
    src_dir: &Path,
    dst_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<Dsv41PackSummary> {
    let t0 = Instant::now();
    let src_index = StreamingSourceIndex::open(src_dir)?;

    // Classify every source tensor without reading any tensor payload bytes.
    let mut embed_keys: Vec<String> = Vec::new();
    let mut vision_keys: Vec<String> = Vec::new();
    let mut head_keys: Vec<String> = Vec::new();
    let mut mtp_keys: Vec<String> = Vec::new();
    let mut engram_keys_by_layer: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut layer_non_expert: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut layer_experts: BTreeMap<usize, BTreeMap<(usize, String, String), String>> =
        BTreeMap::new();
    let mut max_layer: Option<usize> = None;

    for name in src_index.tensors.keys() {
        if name == "embed.weight"
            || name == "image_start"
            || name == "image_end"
            || name == "image_newline"
        {
            embed_keys.push(name.clone());
        } else if name.starts_with("vision.") || name.starts_with("aligner.") {
            vision_keys.push(name.clone());
        } else if name == "head.weight" || name == "norm.weight" {
            head_keys.push(name.clone());
        } else if name.starts_with("mtp.") {
            mtp_keys.push(name.clone());
        } else if let Some((l, sub)) = parse_layer_index(name) {
            max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
            if sub.starts_with("engram.") {
                engram_keys_by_layer
                    .entry(l)
                    .or_default()
                    .push(name.clone());
            } else if let Some((e, proj, suf)) = parse_expert_subpath(sub) {
                layer_experts
                    .entry(l)
                    .or_default()
                    .insert((e, proj.to_owned(), suf.to_owned()), name.clone());
            } else {
                layer_non_expert.entry(l).or_default().push(name.clone());
            }
        } else {
            // Preserve unknown top-level metadata/tensors verbatim in stage 0 / full pack.
            embed_keys.push(name.clone());
        }
    }

    let num_hidden_layers = read_config_layer_count(src_dir, max_layer)?;
    let (stage_start, stage_end) = match opts.stage {
        None => (0, num_hidden_layers),
        Some((s, e)) => {
            ensure!(
                s < e && e <= num_hidden_layers,
                "invalid stage range ({s}, {e}) for num_hidden_layers={num_hidden_layers}"
            );
            (s, e)
        }
    };
    let is_first_stage = stage_start == 0;
    let is_last_stage = stage_end == num_hidden_layers;

    let mut writer = StreamingShardWriter::new(dst_dir)?;

    // Helper to copy a group of untouched tensors and flush.
    let copy_group = |keys: &[String], writer: &mut StreamingShardWriter| -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut pool = ShardReaderPool::new();
        for name in keys {
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            writer.push_with_limit(
                name.clone(),
                loc.dtype.clone(),
                loc.shape.clone(),
                data,
                MAX_MISC_SHARD_BYTES,
            )?;
        }
        writer.flush_shard()?;
        Ok(())
    };

    // 1. Embed (included on first stage AND last stage so Stage 1 DSpark/DFly-2 has local embed!)
    if is_first_stage {
        copy_group(&embed_keys, &mut writer)?;
        if opts.include_vision {
            copy_group(&vision_keys, &mut writer)?;
        }
    } else if is_last_stage {
        let embed_only: Vec<String> = embed_keys
            .iter()
            .filter(|k| k.as_str() == "embed.weight")
            .cloned()
            .collect();
        copy_group(&embed_only, &mut writer)?;
    }

    // 2. Stream each selected backbone layer one shard at a time.
    let group_shift = opts.recipe.group_shift();
    let gpu_packer: Option<GpuAbsVqPacker> = if opts.recipe == Dsv41PackRecipe::Nvfp4 {
        None
    } else {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            match GpuAbsVqPacker::new(0) {
                Ok(p) => {
                    eprintln!(
                        "[pack] using CUDA GPU canonical AbsVQ quantizer (laminar_quant_nvfp4_to_absvq*)"
                    );
                    Some(p)
                }
                Err(err) => {
                    eprintln!(
                        "[pack] CUDA GPU AbsVQ quantizer unavailable ({err:#}); falling back to CPU"
                    );
                    None
                }
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            None
        }
    };
    let mut manifest_layers = BTreeMap::new();
    let total_stage_layers = stage_end - stage_start;
    let layer_loop_t0 = Instant::now();

    for (done_idx, l) in (stage_start..stage_end).enumerate() {
        let layer_t0 = Instant::now();
        let (w1_fmt, w3_fmt, w2_fmt) = opts.recipe.layer_formats_for_layer(l, num_hidden_layers);
        let mut pool = ShardReaderPool::new();

        // 2a. Copy all dense FP8-32x32-UE8M0, BF16 norms, mHC, gate, shared_experts, compressor/indexer untouched.
        if let Some(non_exp) = layer_non_expert.get(&l) {
            for name in non_exp {
                let loc = &src_index.tensors[name];
                let data = pool.read_tensor_bytes(loc)?;
                writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
            }
        }

        // 2b. Quantize or repack routed NVFP4 experts into contiguous per-layer slabs.
        if let Some(exp_map) = layer_experts.get(&l) {
            let n_experts = exp_map
                .keys()
                .map(|(e, _, _)| *e)
                .max()
                .map_or(0, |m| m + 1);
            ensure!(n_experts > 0, "layer {l}: no routed experts found");

            for (proj, target_fmt) in [("w1", w1_fmt), ("w3", w3_fmt), ("w2", w2_fmt)] {
                pack_layer_expert_proj(
                    l,
                    proj,
                    n_experts,
                    target_fmt,
                    group_shift,
                    exp_map,
                    &src_index,
                    &mut pool,
                    &mut writer,
                    gpu_packer.as_ref(),
                )?;
            }

            manifest_layers.insert(
                l,
                Dsv41LayerQuantSpec {
                    w1: w1_fmt,
                    w3: w3_fmt,
                    w2: w2_fmt,
                    group_shift,
                },
            );
        }

        // Flush ONE output shard per decoder layer and immediately release RAM + file handles.
        writer.flush_shard()?;

        let layer_dt = layer_t0.elapsed().as_secs_f64();
        let completed = done_idx + 1;
        let rem_layers = total_stage_layers - completed;
        let avg_per_layer = layer_loop_t0.elapsed().as_secs_f64() / (completed as f64);
        let est_rem_min = (avg_per_layer * (rem_layers as f64)) / 60.0;
        eprintln!(
            "[pack] layer {completed}/{total_stage_layers} (L{l}) done in {layer_dt:.1}s (est remaining {est_rem_min:.1}m)"
        );
    }

    // 3. Head + final norm + MTP/DSpark (included on last stage / full pack, 100% untouched).
    if is_last_stage {
        copy_group(&head_keys, &mut writer)?;
        copy_group(&mtp_keys, &mut writer)?;
    }

    // 4. Engram shards (0-byte symlink/reference for every Engram layer within stage_start..stage_end).
    let mut engram_shards = BTreeMap::new();
    for (&l, keys) in &engram_keys_by_layer {
        if l < stage_start || l >= stage_end {
            continue;
        }
        let first_loc = &src_index.tensors[&keys[0]];
        let all_same_shard = keys
            .iter()
            .all(|k| src_index.tensors[k].shard_path == first_loc.shard_path);
        ensure!(
            all_same_shard,
            "layer {l} engram tensors span multiple source shards; expected one dedicated shard"
        );
        let shard_ref = link_engram_shard(&first_loc.shard_path, dst_dir, l);
        for k in keys {
            writer.register_external(k.clone(), shard_ref.clone());
        }
        engram_shards.insert(l, shard_ref);
    }

    let (num_shards, num_tensors, total_written_bytes) = writer.finish()?;

    // 5. Write `dsv41_quant.json` manifest and copy `config.json` / `tokenizer*`.
    let manifest = Dsv41QuantManifest {
        format: DSV41_MANIFEST_FORMAT.to_owned(),
        recipe: opts.recipe,
        moe_group_shift: group_shift,
        contiguous_moe_slabs: true,
        num_hidden_layers,
        stage: opts.stage,
        layers: manifest_layers,
        engram_shards,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(dst_dir.join(DSV41_MANIFEST_FILENAME), manifest_json)?;
    copy_metadata_assets(src_dir, dst_dir)?;

    Ok(Dsv41PackSummary {
        recipe: opts.recipe,
        stage: opts.stage,
        num_shards,
        num_engram_shards: manifest.engram_shards.len(),
        num_tensors,
        total_written_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "packs one (layer, proj) NVFP4 routed-expert slab into AbsVq4d256, AbsVq4096, or contiguous NVFP4"
)]
fn pack_layer_expert_proj(
    layer_id: usize,
    proj: &str,
    n_experts: usize,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    exp_map: &BTreeMap<(usize, String, String), String>,
    src_index: &StreamingSourceIndex,
    pool: &mut ShardReaderPool,
    writer: &mut StreamingShardWriter,
    gpu_packer: Option<&GpuAbsVqPacker>,
) -> Result<()> {
    let first_weight_key = exp_map
        .get(&(0, proj.to_owned(), "weight".to_owned()))
        .ok_or_else(|| anyhow::anyhow!("layer {layer_id}: missing expert 0 `{proj}.weight`"))?;
    let first_weight_loc = &src_index.tensors[first_weight_key];
    ensure!(
        first_weight_loc.shape.len() == 2,
        "layer {layer_id}: `{first_weight_key}` must be 2D (got {:?})",
        first_weight_loc.shape
    );
    let out_dim = first_weight_loc.shape[0];
    let packed_k = first_weight_loc.shape[1];
    let in_dim = packed_k * 2;
    let s_cols = in_dim / 16;

    let mut nvfp4_q = vec![0u8; n_experts * out_dim * packed_k];
    let mut nvfp4_s = vec![0u8; n_experts * out_dim * s_cols];
    let mut gs2 = vec![1.0f32; n_experts];

    for e in 0..n_experts {
        let wk = exp_map
            .get(&(e, proj.to_owned(), "weight".to_owned()))
            .ok_or_else(|| {
                anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight`")
            })?;
        let sk = exp_map
            .get(&(e, proj.to_owned(), "weight_scale".to_owned()))
            .ok_or_else(|| {
                anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight_scale`")
            })?;
        let g2k = exp_map
            .get(&(e, proj.to_owned(), "weight_scale_2".to_owned()))
            .ok_or_else(|| {
                anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight_scale_2`")
            })?;

        let w_loc = &src_index.tensors[wk];
        let s_loc = &src_index.tensors[sk];
        let g2_loc = &src_index.tensors[g2k];
        ensure!(
            w_loc.shape == [out_dim, packed_k],
            "layer {layer_id} expert {e} `{proj}.weight` shape {:?} != [{out_dim}, {packed_k}]",
            w_loc.shape
        );
        ensure!(
            s_loc.shape == [out_dim, s_cols],
            "layer {layer_id} expert {e} `{proj}.weight_scale` shape {:?} != [{out_dim}, {s_cols}]",
            s_loc.shape
        );
        ensure!(
            g2_loc.byte_len == 4,
            "layer {layer_id} expert {e} `{proj}.weight_scale_2` must be 4-byte F32"
        );

        let q_stride = out_dim * packed_k;
        let s_stride = out_dim * s_cols;
        pool.read_tensor_into(w_loc, &mut nvfp4_q[e * q_stride..(e + 1) * q_stride])?;
        pool.read_tensor_into(s_loc, &mut nvfp4_s[e * s_stride..(e + 1) * s_stride])?;
        let mut g2_buf = [0u8; 4];
        pool.read_tensor_into(g2_loc, &mut g2_buf)?;
        gs2[e] = f32::from_le_bytes(g2_buf);
    }

    let n_rows = n_experts * out_dim;
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let _ = gpu_packer;
    match target_fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            ensure!(
                in_dim.is_multiple_of(256),
                "layer {layer_id} `{proj}` in_dim ({in_dim}) must be a multiple of 256 for AbsVq4d256"
            );
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let (q_bytes, s_bytes) = if let Some(gpu) = gpu_packer {
                gpu.quantize_slab(
                    MoeMatrixFormat::AbsVq4d256,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )?
            } else {
                quantize_nvfp4_slab_to_absvq4d256(
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_rows,
                    in_dim,
                    group_shift,
                )
            };
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            let (q_bytes, s_bytes) = quantize_nvfp4_slab_to_absvq4d256(
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_rows,
                in_dim,
                group_shift,
            );
            writer.push(
                format!("layers.{layer_id}.ffn.experts.{proj}.weight"),
                "U8".to_owned(),
                vec![n_experts, out_dim, (in_dim / 256) * 96],
                q_bytes,
            );
            writer.push(
                format!("layers.{layer_id}.ffn.experts.{proj}.scale"),
                "F16".to_owned(),
                vec![n_experts, out_dim, in_dim >> group_shift],
                s_bytes,
            );
        }
        MoeMatrixFormat::AbsVq4096 => {
            ensure!(
                in_dim.is_multiple_of(256),
                "layer {layer_id} `{proj}` in_dim ({in_dim}) must be a multiple of 256 for AbsVq4096"
            );
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let (q_bytes, s_bytes) = if let Some(gpu) = gpu_packer {
                gpu.quantize_slab(
                    MoeMatrixFormat::AbsVq4096,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )?
            } else {
                quantize_nvfp4_slab_to_absvq4096(
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_rows,
                    in_dim,
                    group_shift,
                )
            };
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            let (q_bytes, s_bytes) = quantize_nvfp4_slab_to_absvq4096(
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_rows,
                in_dim,
                group_shift,
            );
            writer.push(
                format!("layers.{layer_id}.ffn.experts.{proj}.weight"),
                "U8".to_owned(),
                vec![n_experts, out_dim, (in_dim / 256) * 80],
                q_bytes,
            );
            writer.push(
                format!("layers.{layer_id}.ffn.experts.{proj}.scale"),
                "F16".to_owned(),
                vec![n_experts, out_dim, in_dim >> group_shift],
                s_bytes,
            );
        }
        MoeMatrixFormat::Nvfp4 => {
            let gs2_bytes: Vec<u8> = gs2.iter().flat_map(|v| v.to_le_bytes()).collect();
            writer.push(
                format!("layers.{layer_id}.ffn.experts.{proj}.weight"),
                "U8".to_owned(),
                vec![n_experts, out_dim, packed_k],
                nvfp4_q,
            );
            writer.push(
                format!("layers.{layer_id}.ffn.experts.{proj}.weight_scale"),
                "F8_E4M3".to_owned(),
                vec![n_experts, out_dim, s_cols],
                nvfp4_s,
            );
            writer.push(
                format!("layers.{layer_id}.ffn.experts.{proj}.weight_scale_2"),
                "F32".to_owned(),
                vec![n_experts],
                gs2_bytes,
            );
        }
        other => bail!("unsupported target MoE format {other:?} in DeepSeek-V4.1 packer"),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::EngramDiskStore;

    fn write_test_shard(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, data) in tensors {
            let end = offset + data.len();
            hdr.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
        f.flush().unwrap();
    }

    /// Synthesizes a tiny 4-layer, 2-expert DeepSeek-V4.1 checkpoint (hidden=256, moe_inter=256,
    /// engram on layer 1, MTP on mtp.0, vision stub, FP8-32x32-UE8M0 dense + ModelOpt NVFP4 experts).
    #[expect(
        clippy::too_many_lines,
        reason = "builds a complete multi-shard synthetic DeepSeek-V4.1 fixture covering vision, embed, 4 layers, head, MTP, and Engram"
    )]
    fn create_synthetic_dsv41_checkpoint(dir: &Path) {
        let hidden = 256usize;
        let moe_inter = 256usize;
        let vocab = 32usize;
        let n_layers = 4usize;
        let n_experts = 2usize;

        let mut weight_map = BTreeMap::new();
        let mut add_shard = |fname: &str, tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)>| {
            let owned_names: Vec<String> = tensors.iter().map(|t| t.0.to_owned()).collect();
            write_test_shard(&dir.join(fname), &tensors);
            for n in owned_names {
                weight_map.insert(n, fname.to_owned());
            }
        };

        // Shard 1: vision
        add_shard(
            "model-00001-of-00009.safetensors",
            vec![("vision.norm.weight", "BF16", vec![64], vec![0x80u8; 128])],
        );
        // Shard 2: embed
        add_shard(
            "model-00002-of-00009.safetensors",
            vec![
                (
                    "embed.weight",
                    "BF16",
                    vec![vocab, hidden],
                    vec![0x3Fu8; vocab * hidden * 2],
                ),
                (
                    "image_start",
                    "BF16",
                    vec![hidden],
                    vec![0x00u8; hidden * 2],
                ),
            ],
        );

        // Shards 3..6: layers 0..4
        for l in 0..n_layers {
            let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
            // Untouched FP8 + UE8M0 dense attention & shared experts + BF16 norm + F32 mHC
            ts.push((
                format!("layers.{l}.attn_norm.weight"),
                "BF16",
                vec![hidden],
                vec![0x80u8; hidden * 2],
            ));
            ts.push((
                format!("layers.{l}.attn.wq_a.weight"),
                "F8_E4M3",
                vec![64, hidden],
                vec![0x38u8; 64 * hidden],
            ));
            ts.push((
                format!("layers.{l}.attn.wq_a.scale"),
                "F8_E8M0",
                vec![2, hidden / 32],
                vec![127u8; 2 * (hidden / 32)],
            ));
            ts.push((
                format!("layers.{l}.hc_attn_base"),
                "F32",
                vec![24],
                vec![0u8; 24 * 4],
            ));
            ts.push((
                format!("layers.{l}.ffn.gate.weight"),
                "BF16",
                vec![n_experts, hidden],
                vec![0x3Cu8; n_experts * hidden * 2],
            ));
            ts.push((
                format!("layers.{l}.ffn.shared_experts.w1.weight"),
                "F8_E4M3",
                vec![moe_inter, hidden],
                vec![0x38u8; moe_inter * hidden],
            ));
            ts.push((
                format!("layers.{l}.ffn.shared_experts.w1.scale"),
                "F8_E8M0",
                vec![moe_inter / 32, hidden / 32],
                vec![127u8; (moe_inter / 32) * (hidden / 32)],
            ));

            // Routed NVFP4 experts
            for e in 0..n_experts {
                for (proj, rows, cols) in [
                    ("w1", moe_inter, hidden),
                    ("w3", moe_inter, hidden),
                    ("w2", hidden, moe_inter),
                ] {
                    let q_val = ((l * 17 + e * 5 + 3) & 0x77) as u8;
                    ts.push((
                        format!("layers.{l}.ffn.experts.{e}.{proj}.weight"),
                        "U8",
                        vec![rows, cols / 2],
                        vec![q_val; rows * (cols / 2)],
                    ));
                    ts.push((
                        format!("layers.{l}.ffn.experts.{e}.{proj}.weight_scale"),
                        "F8_E4M3",
                        vec![rows, cols / 16],
                        vec![0x38u8; rows * (cols / 16)],
                    ));
                    let gs2 = 0.5f32 + 0.25 * (e as f32);
                    ts.push((
                        format!("layers.{l}.ffn.experts.{e}.{proj}.weight_scale_2"),
                        "F32",
                        vec![],
                        gs2.to_le_bytes().to_vec(),
                    ));
                    ts.push((
                        format!("layers.{l}.ffn.experts.{e}.{proj}.input_scale"),
                        "F32",
                        vec![],
                        1.0f32.to_le_bytes().to_vec(),
                    ));
                }
            }

            let fname = format!("model-{:05}-of-00009.safetensors", l + 3);
            let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
                .iter()
                .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
                .collect();
            add_shard(&fname, refs);
        }

        // Shard 7: head + norm
        add_shard(
            "model-00007-of-00009.safetensors",
            vec![
                (
                    "norm.weight",
                    "BF16",
                    vec![hidden],
                    vec![0x80u8; hidden * 2],
                ),
                (
                    "head.weight",
                    "BF16",
                    vec![vocab, hidden],
                    vec![0x3Fu8; vocab * hidden * 2],
                ),
            ],
        );
        // Shard 8: MTP/DSpark
        add_shard(
            "model-00008-of-00009.safetensors",
            vec![
                (
                    "mtp.0.attn_norm.weight",
                    "BF16",
                    vec![hidden],
                    vec![0x80u8; hidden * 2],
                ),
                (
                    "mtp.0.main_proj.weight",
                    "F8_E4M3",
                    vec![hidden, hidden],
                    vec![0x38u8; hidden * hidden],
                ),
            ],
        );
        // Shard 9: Engram layer 1 (MXFP4)
        add_shard(
            "model-00009-of-00009.safetensors",
            vec![
                (
                    "layers.1.engram.embed.weight",
                    "U8",
                    vec![16, 32],
                    vec![0x22u8; 16 * 32],
                ),
                (
                    "layers.1.engram.embed.scale",
                    "F8_E8M0",
                    vec![16, 2],
                    vec![127u8; 16 * 2],
                ),
                (
                    "layers.1.engram.q_weight",
                    "BF16",
                    vec![4, hidden],
                    vec![0x80u8; 4 * hidden * 2],
                ),
            ],
        );

        let index = serde_json::json!({
            "metadata": { "total_size": 0 },
            "weight_map": weight_map,
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index).unwrap(),
        )
        .unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","text_config":{"num_hidden_layers":4,"hidden_size":256}}"#,
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), r#"{"model":{"vocab":{"a":0}}}"#).unwrap();
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies full pack (Spark2x3Bpw), stage-0/stage-1 split (Spark2x29Bpw), lossless NVFP4 repack, EngramDiskStore symlink, and manifest round-trip"
    )]
    fn pack_dsv41_full_and_stage_split_and_manifest_roundtrip() {
        let src_tmp = tempfile::tempdir().unwrap();
        create_synthetic_dsv41_checkpoint(src_tmp.path());

        // 1. Full pack with Spark2x3Bpw (all AbsVq4d256 g256)
        let full_tmp = tempfile::tempdir().unwrap();
        let full_sum = pack_dsv41_checkpoint(
            src_tmp.path(),
            full_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2x3Bpw),
        )
        .unwrap();
        assert_eq!(full_sum.recipe, Dsv41PackRecipe::Spark2x3Bpw);
        assert_eq!(full_sum.stage, None);
        assert_eq!(full_sum.num_engram_shards, 1);
        assert!(full_tmp.path().join("config.json").is_file());
        assert!(full_tmp.path().join("tokenizer.json").is_file());

        let full_manifest = Dsv41QuantManifest::load(full_tmp.path()).unwrap();
        assert_eq!(full_manifest.format, DSV41_MANIFEST_FORMAT);
        assert_eq!(full_manifest.recipe, Dsv41PackRecipe::Spark2x3Bpw);
        assert_eq!(full_manifest.moe_group_shift, 8);
        assert!(full_manifest.contiguous_moe_slabs);
        assert_eq!(full_manifest.layers.len(), 4);
        assert_eq!(full_manifest.layers[&0].w1, MoeMatrixFormat::AbsVq4d256);
        assert_eq!(full_manifest.layers[&0].w2, MoeMatrixFormat::AbsVq4d256);
        assert!(full_manifest.engram_shards.contains_key(&1));

        // Verify untouched FP8/UE8M0, MTP, and contiguous AbsVq4d256 slab shapes in index
        let full_idx = StreamingSourceIndex::open(full_tmp.path()).unwrap();
        assert_eq!(
            full_idx.tensors["layers.0.attn.wq_a.weight"].dtype,
            "F8_E4M3"
        );
        assert_eq!(
            full_idx.tensors["layers.0.attn.wq_a.scale"].dtype,
            "F8_E8M0"
        );
        assert!(full_idx.tensors.contains_key("mtp.0.main_proj.weight"));
        assert!(full_idx.tensors.contains_key("embed.weight"));
        assert!(full_idx.tensors.contains_key("head.weight"));
        assert_eq!(
            full_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 96]
        );
        assert_eq!(
            full_idx.tensors["layers.0.ffn.experts.w1.scale"].shape,
            vec![2, 256, 1]
        );

        // Verify EngramDiskStore can open directly from the packed directory via symlink!
        let engram_store =
            EngramDiskStore::open_from_dir(full_tmp.path(), &[1], 64 * 1024).unwrap();
        let row0 = engram_store.fetch_rows_bf16_vec(0, &[0]).unwrap();
        assert!((row0[0].to_f32() - 1.0).abs() < 1e-3);

        // 2. Stage-split pack with Spark2x29Bpw: Stage 0 = [0, 2), Stage 1 = [2, 4)
        let s0_tmp = tempfile::tempdir().unwrap();
        let s1_tmp = tempfile::tempdir().unwrap();

        let s0_sum = pack_dsv41_checkpoint(
            src_tmp.path(),
            s0_tmp.path(),
            &Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2x29Bpw, 0, 2),
        )
        .unwrap();
        let s1_sum = pack_dsv41_checkpoint(
            src_tmp.path(),
            s1_tmp.path(),
            &Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2x29Bpw, 2, 4),
        )
        .unwrap();
        assert_eq!(s0_sum.num_engram_shards, 1);
        assert_eq!(s1_sum.num_engram_shards, 0);

        let m0 = Dsv41QuantManifest::load(s0_tmp.path()).unwrap();
        let m1 = Dsv41QuantManifest::load(s1_tmp.path()).unwrap();
        assert_eq!(m0.stage, Some((0, 2)));
        assert_eq!(m1.stage, Some((2, 4)));
        assert_eq!(m0.layers.keys().copied().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(m1.layers.keys().copied().collect::<Vec<_>>(), vec![2, 3]);
        assert_eq!(m0.layers[&0].w1, MoeMatrixFormat::AbsVq4096);
        assert_eq!(m0.layers[&0].w3, MoeMatrixFormat::AbsVq4096);
        assert_eq!(m0.layers[&0].w2, MoeMatrixFormat::AbsVq4d256);

        let idx0 = StreamingSourceIndex::open(s0_tmp.path()).unwrap();
        assert!(idx0.tensors.contains_key("embed.weight"));
        assert!(idx0.tensors.contains_key("vision.norm.weight"));
        assert!(idx0.tensors.contains_key("layers.1.engram.embed.weight"));
        assert!(!idx0.tensors.contains_key("head.weight"));
        assert!(!idx0.tensors.contains_key("mtp.0.attn_norm.weight"));
        assert!(!idx0.tensors.contains_key("layers.2.attn_norm.weight"));
        assert_eq!(
            idx0.tensors["layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 80]
        );
        assert_eq!(
            idx0.tensors["layers.0.ffn.experts.w3.weight"].shape,
            vec![2, 256, 80]
        );
        assert_eq!(
            idx0.tensors["layers.0.ffn.experts.w2.weight"].shape,
            vec![2, 256, 96]
        );

        let idx1 = StreamingSourceIndex::open(s1_tmp.path()).unwrap();
        assert!(idx1.tensors.contains_key("embed.weight"));
        assert!(idx1.tensors.contains_key("head.weight"));
        assert!(idx1.tensors.contains_key("norm.weight"));
        assert!(idx1.tensors.contains_key("mtp.0.attn_norm.weight"));
        assert!(idx1.tensors.contains_key("layers.2.attn_norm.weight"));
        assert!(!idx1.tensors.contains_key("vision.norm.weight"));
        assert!(!idx1.tensors.contains_key("layers.0.attn_norm.weight"));
        assert!(!idx1.tensors.contains_key("layers.1.engram.embed.weight"));

        // 3. Lossless contiguous NVFP4 repack
        let nv_tmp = tempfile::tempdir().unwrap();
        pack_dsv41_checkpoint(
            src_tmp.path(),
            nv_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::Nvfp4),
        )
        .unwrap();
        let nv_m = Dsv41QuantManifest::load(nv_tmp.path()).unwrap();
        assert_eq!(nv_m.recipe, Dsv41PackRecipe::Nvfp4);
        assert_eq!(nv_m.moe_group_shift, 4);
        let nv_idx = StreamingSourceIndex::open(nv_tmp.path()).unwrap();
        assert_eq!(
            nv_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 128]
        );
        assert_eq!(
            nv_idx.tensors["layers.0.ffn.experts.w1.weight_scale"].shape,
            vec![2, 256, 16]
        );
        assert_eq!(
            nv_idx.tensors["layers.0.ffn.experts.w1.weight_scale_2"].shape,
            vec![2]
        );

        // 4. Spark2xW2Nvfp4: w1/w3 = AbsVq4096, w2 = untouched native NVFP4
        let w2nv_tmp = tempfile::tempdir().unwrap();
        pack_dsv41_checkpoint(
            src_tmp.path(),
            w2nv_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2xW2Nvfp4),
        )
        .unwrap();
        let w2nv_m = Dsv41QuantManifest::load(w2nv_tmp.path()).unwrap();
        assert_eq!(w2nv_m.recipe, Dsv41PackRecipe::Spark2xW2Nvfp4);
        assert_eq!(w2nv_m.moe_group_shift, 8);
        for l in 0..4 {
            assert_eq!(w2nv_m.layers[&l].w1, MoeMatrixFormat::AbsVq4096);
            assert_eq!(w2nv_m.layers[&l].w3, MoeMatrixFormat::AbsVq4096);
            assert_eq!(w2nv_m.layers[&l].w2, MoeMatrixFormat::Nvfp4);
        }
        let w2nv_idx = StreamingSourceIndex::open(w2nv_tmp.path()).unwrap();
        assert_eq!(
            w2nv_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 80]
        );
        assert_eq!(
            w2nv_idx.tensors["layers.0.ffn.experts.w2.weight"].shape,
            vec![2, 256, 128]
        );
        assert_eq!(
            w2nv_idx.tensors["layers.0.ffn.experts.w2.weight_scale"].shape,
            vec![2, 256, 16]
        );
        assert_eq!(
            w2nv_idx.tensors["layers.0.ffn.experts.w2.weight_scale_2"].shape,
            vec![2]
        );

        // 5. Spark2xBackHeavy: front half [0..2) w1/w3=AbsVq4096 w2=AbsVq4d256;
        //    back half [2..4) w1/w3=AbsVq4d256 w2=Nvfp4
        let bh_tmp = tempfile::tempdir().unwrap();
        pack_dsv41_checkpoint(
            src_tmp.path(),
            bh_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2xBackHeavy),
        )
        .unwrap();
        let bh_m = Dsv41QuantManifest::load(bh_tmp.path()).unwrap();
        assert_eq!(bh_m.recipe, Dsv41PackRecipe::Spark2xBackHeavy);
        for l in 0..2 {
            assert_eq!(bh_m.layers[&l].w1, MoeMatrixFormat::AbsVq4096);
            assert_eq!(bh_m.layers[&l].w3, MoeMatrixFormat::AbsVq4096);
            assert_eq!(bh_m.layers[&l].w2, MoeMatrixFormat::AbsVq4d256);
        }
        for l in 2..4 {
            assert_eq!(bh_m.layers[&l].w1, MoeMatrixFormat::AbsVq4d256);
            assert_eq!(bh_m.layers[&l].w3, MoeMatrixFormat::AbsVq4d256);
            assert_eq!(bh_m.layers[&l].w2, MoeMatrixFormat::Nvfp4);
        }
        let bh_idx = StreamingSourceIndex::open(bh_tmp.path()).unwrap();
        assert_eq!(
            bh_idx.tensors["layers.1.ffn.experts.w1.weight"].shape,
            vec![2, 256, 80]
        );
        assert_eq!(
            bh_idx.tensors["layers.1.ffn.experts.w2.weight"].shape,
            vec![2, 256, 96]
        );
        assert_eq!(
            bh_idx.tensors["layers.2.ffn.experts.w1.weight"].shape,
            vec![2, 256, 96]
        );
        assert_eq!(
            bh_idx.tensors["layers.2.ffn.experts.w2.weight"].shape,
            vec![2, 256, 128]
        );
    }

    #[test]
    fn recipe_parse_aliases_roundtrip() {
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-2.7bpw").unwrap(),
            Dsv41PackRecipe::Spark2x29Bpw
        );
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-w2-nvfp4").unwrap(),
            Dsv41PackRecipe::Spark2xW2Nvfp4
        );
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-backheavy").unwrap(),
            Dsv41PackRecipe::Spark2xBackHeavy
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end GPU vs CPU SQNR parity check across 4D-256, 8D-4096, and group_shift=7,8"
    )]
    #[test]
    fn gpu_absvq_packer_matches_cpu_sqnr() {
        use crate::{
            absvq::{dequant_nvfp4_row, dequant_row_absvq4d256, dequant_row_absvq4096},
            host_sampling::splitmix64_f32,
            nvfp4_host::fp8_e4m3_to_f32,
        };
        use half::f16;

        const E2M1_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];

        let n_experts = 4usize;
        let out_dim = 32usize;
        let in_dim = 512usize;
        let n_rows = n_experts * out_dim;
        let q_stride = in_dim / 2;
        let s_stride = in_dim / 16;

        // Synthesize realistic Gaussian NVFP4 weights across 4 experts with distinct gs2 scales.
        let mut rng = 0x51a0_c0de_1234_5678u64;
        let mut nvfp4_q = vec![0u8; n_rows * q_stride];
        let mut nvfp4_s = vec![0u8; n_rows * s_stride];
        let gs2 = vec![0.4f32, 0.85, 1.25, 0.6];
        let mut next_gauss = || -> f32 {
            let mut sum = 0.0f32;
            for _ in 0..12 {
                sum += splitmix64_f32(&mut rng);
            }
            sum - 6.0
        };
        let nearest_e2m1 = |v: f32| -> u8 {
            let mut best = 0u8;
            let mut best_d = f32::INFINITY;
            for (i, &c) in E2M1_LUT.iter().enumerate() {
                let d = (v - c).abs();
                if d < best_d {
                    best_d = d;
                    best = u8::try_from(i).unwrap_or(0);
                }
            }
            best
        };
        for r in 0..n_rows {
            let exp_gs = gs2[r / out_dim];
            for b in 0..s_stride {
                let mut blk = [0.0f32; 16];
                let mut amax = 0.0f32;
                for v in &mut blk {
                    *v = next_gauss() * exp_gs;
                    amax = amax.max(v.abs());
                }
                let target = (amax / (6.0 * exp_gs)).max(1e-4);
                let mut best_sb = 0x38u8;
                let mut best_diff = f32::INFINITY;
                for sb in 1u8..0x7Fu8 {
                    let diff = (fp8_e4m3_to_f32(sb) - target).abs();
                    if diff < best_diff {
                        best_diff = diff;
                        best_sb = sb;
                    }
                }
                nvfp4_s[r * s_stride + b] = best_sb;
                let inv_sc = 1.0 / (fp8_e4m3_to_f32(best_sb) * exp_gs).max(1e-12);
                for j in 0..8 {
                    let lo = nearest_e2m1(blk[j * 2] * inv_sc);
                    let hi = nearest_e2m1(blk[j * 2 + 1] * inv_sc);
                    nvfp4_q[r * q_stride + b * 8 + j] = lo | (hi << 4);
                }
            }
        }

        // Exact reference NVFP4 dequantized signal.
        let mut orig = vec![0.0f32; n_rows * in_dim];
        for r in 0..n_rows {
            let e = r / out_dim;
            dequant_nvfp4_row(
                &nvfp4_q[r * q_stride..(r + 1) * q_stride],
                &nvfp4_s[r * s_stride..(r + 1) * s_stride],
                gs2[e],
                &mut orig[r * in_dim..(r + 1) * in_dim],
            );
        }

        let compute_sqnr = |recon: &[f32]| -> f64 {
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for (&o, &r) in orig.iter().zip(recon) {
                let ov = f64::from(o);
                let dv = ov - f64::from(r);
                sig += ov * ov;
                err += dv * dv;
            }
            10.0 * (sig / err.max(1e-18)).log10()
        };

        let packer = GpuAbsVqPacker::new(0).expect("GpuAbsVqPacker init");
        for group_shift in [8u32, 7u32] {
            let n_chunks = in_dim / 256;
            let row_scales = in_dim >> group_shift;

            // 1. AbsVQ-4D-256
            let (host_codes_4d, host_scales_4d) = quantize_nvfp4_slab_to_absvq4d256(
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_rows,
                in_dim,
                group_shift,
            );
            let (dev_codes_4d, dev_scales_4d) = packer
                .quantize_slab(
                    MoeMatrixFormat::AbsVq4d256,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )
                .expect("GPU AbsVQ-4D-256 quant");
            assert_eq!(dev_codes_4d.len(), host_codes_4d.len());
            assert_eq!(dev_scales_4d.len(), host_scales_4d.len());
            let deq_4d = |q: &[u8], s: &[u8]| -> Vec<f32> {
                let s_f16: Vec<f16> = s
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                    .collect();
                let mut out = Vec::with_capacity(n_rows * in_dim);
                for r in 0..n_rows {
                    out.extend_from_slice(&dequant_row_absvq4d256(
                        &q[r * n_chunks * 96..(r + 1) * n_chunks * 96],
                        &s_f16[r * row_scales..(r + 1) * row_scales],
                        ABSVQ_4D256_CB,
                        group_shift,
                    ));
                }
                out
            };
            let host_sqnr_4d = compute_sqnr(&deq_4d(&host_codes_4d, &host_scales_4d));
            let dev_sqnr_4d = compute_sqnr(&deq_4d(&dev_codes_4d, &dev_scales_4d));
            eprintln!(
                "[gpu_absvq_packer] 4D-256 (g{}): cpu_sqnr={host_sqnr_4d:.2} dB, gpu_sqnr={dev_sqnr_4d:.2} dB",
                1usize << group_shift
            );
            let min_4d_sqnr = if group_shift <= 7 { 16.0 } else { 15.8 };
            assert!(
                dev_sqnr_4d > min_4d_sqnr,
                "GPU AbsVQ-4D-256 SQNR {dev_sqnr_4d:.2} dB <= {min_4d_sqnr:.1} dB"
            );
            assert!(
                (dev_sqnr_4d - host_sqnr_4d).abs() < 0.05,
                "GPU vs CPU AbsVQ-4D-256 SQNR mismatch: gpu={dev_sqnr_4d:.2} cpu={host_sqnr_4d:.2}"
            );

            // 2. AbsVQ-8D-4096
            let (host_codes_8d, host_scales_8d) = quantize_nvfp4_slab_to_absvq4096(
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_rows,
                in_dim,
                group_shift,
            );
            let (dev_codes_8d, dev_scales_8d) = packer
                .quantize_slab(
                    MoeMatrixFormat::AbsVq4096,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )
                .expect("GPU AbsVQ-8D-4096 quant");
            assert_eq!(dev_codes_8d.len(), host_codes_8d.len());
            assert_eq!(dev_scales_8d.len(), host_scales_8d.len());
            let deq_4096 = |q: &[u8], s: &[u8]| -> Vec<f32> {
                let s_f16: Vec<f16> = s
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                    .collect();
                let mut out = Vec::with_capacity(n_rows * in_dim);
                for r in 0..n_rows {
                    out.extend_from_slice(&dequant_row_absvq4096(
                        &q[r * n_chunks * 80..(r + 1) * n_chunks * 80],
                        &s_f16[r * row_scales..(r + 1) * row_scales],
                        ABSVQ_4096_CB,
                        group_shift,
                    ));
                }
                out
            };
            let host_sqnr_8d = compute_sqnr(&deq_4096(&host_codes_8d, &host_scales_8d));
            let dev_sqnr_8d = compute_sqnr(&deq_4096(&dev_codes_8d, &dev_scales_8d));
            eprintln!(
                "[gpu_absvq_packer] 8D-4096 (g{}): cpu_sqnr={host_sqnr_8d:.2} dB, gpu_sqnr={dev_sqnr_8d:.2} dB",
                1usize << group_shift
            );
            assert!(
                dev_sqnr_8d > 13.0,
                "GPU AbsVQ-8D-4096 SQNR {dev_sqnr_8d:.2} dB <= 13.0 dB"
            );
            assert!(
                (dev_sqnr_8d - host_sqnr_8d).abs() < 0.25,
                "GPU vs CPU AbsVQ-8D-4096 SQNR mismatch: gpu={dev_sqnr_8d:.2} cpu={host_sqnr_8d:.2}"
            );
        }
    }
}
