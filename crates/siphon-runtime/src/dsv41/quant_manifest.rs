//! Runtime manifest and codec metadata types for packed DeepSeek-V4.1 checkpoints
//! (`dsv41_quant.json`), plus lightweight streaming capture DTOs shared with `siphon-quant`.

use std::{collections::BTreeMap, path::Path};

use anyhow::{Context as _, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::absvq::MoeMatrixFormat;

/// Manifest format identifier stored in `dsv41_quant.json`.
pub const DSV41_MANIFEST_FORMAT: &str = "siphon-dsv41-v1";
/// Manifest filename written into packed output directories.
pub const DSV41_MANIFEST_FILENAME: &str = "dsv41_quant.json";

/// Codebook / state-width variant for `T16` trellis layers recorded in `dsv41_quant.json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum T16Codebook {
    /// Lookup-free `S=10` (1,024-state) Bates-2 byte-average codebook (`0 B` LUT, legacy default).
    #[default]
    #[serde(rename = "bates-s10")]
    BatesS10,
    /// `S=10` (1,024-state) 256-entry `INT8` Gaussian inverse-CDF codebook (`+0.20 dB` at K=3).
    #[serde(rename = "gauss-s10")]
    GaussS10,
    /// `S=12` (4,096-state) 256-entry `INT8` Gaussian inverse-CDF codebook (`+0.32 dB` at K=3).
    #[serde(rename = "gauss-s12")]
    GaussS12,
}

impl T16Codebook {
    /// Parses a CLI / JSON codebook name (`"bates-s10"`, `"gauss-s10"`, `"gauss-s12"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bates-s10" | "bates" | "s10" => Ok(Self::BatesS10),
            "gauss-s10" | "gaussian-s10" => Ok(Self::GaussS10),
            "gauss-s12" | "gaussian-s12" | "s12" => Ok(Self::GaussS12),
            other => bail!(
                "unknown T16 codebook `{other}` (expected `bates-s10`, `gauss-s10`, or `gauss-s12`)"
            ),
        }
    }

    /// Canonical string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BatesS10 => "bates-s10",
            Self::GaussS10 => "gauss-s10",
            Self::GaussS12 => "gauss-s12",
        }
    }

    /// Trellis state width in bits (`10` or `12`).
    #[must_use]
    pub const fn state_bits(self) -> u32 {
        match self {
            Self::BatesS10 | Self::GaussS10 => 10,
            Self::GaussS12 => 12,
        }
    }

    /// Bit-flag OR-ed into `group_shift` / `k_bits` for Laminar CUDA/Metal/CPU dispatch.
    #[must_use]
    pub const fn group_shift_flag(self) -> u32 {
        match self {
            Self::BatesS10 => 0,
            Self::GaussS10 => siphon_kernels::T16_GAUSS_S10_FLAG,
            Self::GaussS12 => siphon_kernels::T16_GAUSS_S12_FLAG,
        }
    }

    /// Resolves codebook from manifest metadata (100% backward-compatible with legacy manifests).
    #[must_use]
    pub const fn from_manifest(t16_codebook: Option<Self>, t16_state_bits: Option<u32>) -> Self {
        if let Some(cb) = t16_codebook {
            cb
        } else if matches!(t16_state_bits, Some(12)) {
            Self::GaussS12
        } else {
            Self::BatesS10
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
    /// Optional per-layer `T16` codebook override (populated from manifest `t16_codebook` on load).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_codebook: Option<T16Codebook>,
}

impl Dsv41LayerQuantSpec {
    /// Returns `group_shift` OR-ed with the `T16` codebook bit-flag (`T16_GAUSS_S10_FLAG` /
    /// `T16_GAUSS_S12_FLAG`) when `fmt` is a `T16` format.
    ///
    /// Note: 4,096-state `S=12` Gaussian Viterbi (`T16Codebook::GaussS12`) is emitted for
    /// `K=2, 3, 4`; higher bit-widths (`K >= 5`) are packed with `S=10` Gaussian
    /// (`T16Codebook::GaussS10`) and therefore resolve to `T16_GAUSS_S10_FLAG` at decode time.
    #[must_use]
    pub const fn effective_group_shift(&self, fmt: MoeMatrixFormat) -> u32 {
        let base = self.group_shift & 0x1FFF_FFFF;
        if fmt.is_t16() {
            let cb = match self.t16_codebook {
                Some(cb) => cb,
                None => T16Codebook::BatesS10,
            };
            let eff_cb = match (cb, fmt) {
                (
                    T16Codebook::GaussS12,
                    MoeMatrixFormat::T16K2 | MoeMatrixFormat::T16K3 | MoeMatrixFormat::T16K4,
                ) => T16Codebook::GaussS12,
                (T16Codebook::GaussS12, _) => T16Codebook::GaussS10,
                (other, _) => other,
            };
            base | eff_cb.group_shift_flag()
        } else {
            base
        }
    }
}

/// Manifest written to `dsv41_quant.json` describing a packed DeepSeek-V4.1 checkpoint (or stage).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41QuantManifest {
    /// Format version tag (`"siphon-dsv41-v1"`).
    pub format: String,
    /// Recipe identifier (e.g. `"t16-102g-mac-s12-v2"`, `"t16-120g-s12"`, `"nvfp4"`).
    pub recipe: String,
    /// Default log2 scale group size (`8` for g256 AbsVQ/T16, `4` for NVFP4).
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
    /// Per-MTP-layer MoE quantization specs keyed by MTP index (`0`, `1`, `2`, ...) when
    /// built-in DSpark routed experts (`mtp.{m}.ffn.experts.*`) are packed as contiguous slabs.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mtp_layers: BTreeMap<usize, Dsv41LayerQuantSpec>,
    /// Engram shard filenames (or paths) keyed by Engram decoder layer index (`1`, `14`).
    #[serde(default)]
    pub engram_shards: BTreeMap<usize, String>,
    /// `T16` trellis state bit-width (`10` or `12` when any layer uses `T16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_state_bits: Option<u32>,
    /// `T16` lookup-free LCG multiplier (`"0x9597"` when any layer uses `T16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_mul: Option<String>,
    /// `T16` codebook variant (`"bates-s10"`, `"gauss-s10"`, `"gauss-s12"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_codebook: Option<T16Codebook>,
    /// MSE-shrinkage output-gain correction mode applied during packing (e.g. `"data-free-var"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gain_correction: Option<String>,
}

impl Dsv41QuantManifest {
    /// Resolved default `T16` codebook for this manifest.
    #[must_use]
    pub const fn resolved_t16_codebook(&self) -> T16Codebook {
        T16Codebook::from_manifest(self.t16_codebook, self.t16_state_bits)
    }

    /// Loads `dsv41_quant.json` from `model_dir` (local or `http://...`), returning `Ok(None)` if absent.
    pub fn load_optional(model_dir: &Path) -> Result<Option<Self>> {
        let Some(bytes) =
            crate::dsv41::remote_shards::read_file_or_http(model_dir, DSV41_MANIFEST_FILENAME)?
        else {
            return Ok(None);
        };
        let text = String::from_utf8(bytes).context("dsv41_quant.json is not valid UTF-8")?;
        let mut parsed: Self = serde_json::from_str(&text).context("parsing dsv41_quant.json")?;
        ensure!(
            parsed.format == DSV41_MANIFEST_FORMAT,
            "unsupported dsv41 manifest format `{}` (expected `{DSV41_MANIFEST_FORMAT}`)",
            parsed.format
        );
        let default_cb = parsed.resolved_t16_codebook();
        if default_cb != T16Codebook::BatesS10 {
            for spec in parsed
                .layers
                .values_mut()
                .chain(parsed.mtp_layers.values_mut())
            {
                if spec.t16_codebook.is_none() {
                    spec.t16_codebook = Some(default_cb);
                }
            }
        }
        Ok(Some(parsed))
    }

    /// Loads and parses `dsv41_quant.json` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        Self::load_optional(model_dir)?.ok_or_else(|| {
            anyhow::anyhow!(
                "missing {} in {}",
                DSV41_MANIFEST_FILENAME,
                model_dir.display()
            )
        })
    }
}

/// GPU-captured MoE FFN activations (`x_ffn`, router top-K IDs/weights, and unweighted SwiGLU
/// hidden states) from a streaming CUDA forward pass for zero-CPU-matmul `H_w2` accumulation.
#[derive(Debug, Clone)]
pub struct GpuMoeSwigluCapture {
    /// Layer index (for `cfg.moe_counts_for_layer`).
    pub layer_id: usize,
    /// Total routed experts in the layer.
    pub num_experts: usize,
    /// MoE intermediate dimension (`inter`).
    pub inter_dim: usize,
    /// Number of captured calibration tokens.
    pub seq_len: usize,
    /// Flattened FFN input activations `[seq_len, hidden_size]`.
    pub x_ffn: Vec<f32>,
    /// Flattened GPU router top-K expert IDs `[seq_len * top_n]`.
    pub topk_ids: Vec<u32>,
    /// Flattened GPU router top-K scaling weights `[seq_len * top_n]`.
    pub topk_weights: Vec<f32>,
    /// Flattened GPU unweighted SwiGLU activations `[seq_len * top_n, inter_dim]`.
    pub expert_hidden: Vec<f32>,
}
