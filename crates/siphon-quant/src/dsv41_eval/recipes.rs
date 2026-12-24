//! Quantization override descriptors and checkpoint size/bandwidth estimators.

use std::{path::Path, sync::Arc};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use super::sensitivity::Dsv41LayerSchedule;
use crate::dsv41_pack::{Dsv41PackRecipe, Dsv41QuantManifest};
use siphon_runtime::{absvq::MoeMatrixFormat, dsv41::Dsv41Config};

// ---------------------------------------------------------------------------
// Quantization Override & Size Estimator
// ---------------------------------------------------------------------------

/// Precision mode applied to quantizable dense FP8-B32 matrices (`wq_b`, `wo_a`, `wo_b`,
/// `shared_experts`) during evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DenseQuantMode {
    /// Leave dense FP8-B32 matrices untouched (reference precision).
    #[default]
    Fp8,
    /// Simulate ModelOpt NVFP4 (`4.50 bpw`, block-16 FP8-E4M3 + tensor `gs2`).
    Nvfp4,
    /// Simulate `T16K8` (`4.0625 bpw`, `H_256` FWHT + `S=10` INT8 trellis `K=8`, `128B+2B / 256w`,
    /// `~22.5 dB` — `+3.5 dB` cleaner than NVFP4 while `0.44 bpw` smaller).
    T16K8,
}

/// On-the-fly in-memory quantization override applied to each streamed layer during evaluation
/// (zero disk writes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dsv41EvalQuantOverride {
    /// Applies a named [`Dsv41PackRecipe`] to routed MoE experts, optionally also simulating
    /// ModelOpt NVFP4 (`4.5 bpw`) on dense FP8-B32 matrices (`wq_b`, `wo_a`, `wo_b`,
    /// `shared_experts`).
    Recipe {
        recipe: Dsv41PackRecipe,
        dense_nvfp4: bool,
    },
    /// Keeps routed MoE experts completely untouched (reference checkpoint precision) and ONLY
    /// simulates ModelOpt NVFP4 (`4.5 bpw`) on dense matrices (`wq_b`, `wo_a`, `wo_b`,
    /// `shared_experts`) to isolate dense NVFP4 ΔPPL and KL.
    DenseNvfp4Only,
    /// Keeps routed MoE experts completely untouched (reference checkpoint precision) and ONLY
    /// simulates `T16K8` (`4.0625 bpw`, `~22.5 dB`) on dense matrices (`wq_b`, `wo_a`, `wo_b`,
    /// `shared_experts`) to isolate dense `T16K8` ΔPPL and KL.
    DenseT16K8Only,
    /// Arbitrary uniform MoE matrix formats + optional dense NVFP4 simulation.
    Custom {
        w1: MoeMatrixFormat,
        w3: MoeMatrixFormat,
        w2: MoeMatrixFormat,
        group_shift: u32,
        dense_nvfp4: bool,
    },
    /// Explicit per-layer mixed-precision schedule loaded from JSON (e.g. from knapsack solver).
    Schedule(Arc<Dsv41LayerSchedule>),
    /// Applies `T16K8` (`4.0625 bpw`) dense simulation (`wq_b`, `wo_a`, `wo_b`, `shared_experts`)
    /// on top of the inner quantization override.
    DenseT16K8(Box<Self>),
    /// Applies Hybrid Hessian LDLQ (`Full-Dim` shared-H for `W1`/`W3` + `Block-256` per-expert
    /// `H_w2` for `W2`, `0.00 bpw` extra) on top of the inner quantization override.
    Ldlq(Box<Self>),
}

impl Dsv41EvalQuantOverride {
    /// Parses a CLI recipe/override string (optionally suffixed with `+ldlq`, `+dense-t16k8`,
    /// or `+dense-nvfp4` in any order).
    /// `"raw"`, `"none"`, `"ref"`, or `"reference"` returns `Ok(None)`.
    pub fn parse(s: &str) -> Result<Option<Self>> {
        let trimmed = s.trim();
        if let Some(base) = trimmed.strip_suffix("+ldlq") {
            let Some(inner) = Self::parse(base)? else {
                bail!("cannot apply `+ldlq` to untouched reference recipe `{trimmed}`");
            };
            return Ok(Some(inner.with_ldlq(true)));
        }
        if let Some(base) = trimmed.strip_suffix("+dense-t16k8") {
            return match Self::parse(base)? {
                None => Ok(Some(Self::DenseT16K8Only)),
                Some(inner) => Ok(Some(inner.with_dense_t16k8(true))),
            };
        }
        if let Some(base) = trimmed.strip_suffix("+dense-nvfp4") {
            return match Self::parse(base)? {
                None => Ok(Some(Self::DenseNvfp4Only)),
                Some(inner) => Ok(Some(inner.with_dense_nvfp4(true))),
            };
        }
        match trimmed {
            "raw" | "none" | "ref" | "reference" => Ok(None),
            "dense-nvfp4-only" => Ok(Some(Self::DenseNvfp4Only)),
            "dense-t16k8-only" => Ok(Some(Self::DenseT16K8Only)),
            other if other.starts_with('@') => {
                let path = Path::new(&other[1..]);
                let sched = Dsv41LayerSchedule::load_json(path)?;
                Ok(Some(Self::Schedule(Arc::new(sched))))
            }
            other => {
                let recipe = Dsv41PackRecipe::parse(other)?;
                Ok(Some(Self::Recipe {
                    recipe,
                    dense_nvfp4: recipe.quantizes_dense_nvfp4(),
                }))
            }
        }
    }

    /// Enables or disables Hybrid Hessian LDLQ on MoE AbsVQ matrices.
    #[must_use]
    pub fn with_ldlq(self, enable: bool) -> Self {
        match (self, enable) {
            (Self::DenseNvfp4Only, _) => Self::DenseNvfp4Only,
            (Self::DenseT16K8Only, _) => Self::DenseT16K8Only,
            (Self::Ldlq(inner), true) => Self::Ldlq(inner),
            (Self::Ldlq(inner), false) => *inner,
            (Self::DenseT16K8(inner), e) => Self::DenseT16K8(Box::new(inner.with_ldlq(e))),
            (other, true) => Self::Ldlq(Box::new(other)),
            (other, false) => other,
        }
    }

    /// Whether Hybrid Hessian LDLQ is enabled for this override.
    #[must_use]
    pub fn uses_ldlq(&self) -> bool {
        match self {
            Self::Ldlq(_) => true,
            Self::DenseT16K8(inner) => inner.uses_ldlq(),
            _ => false,
        }
    }

    /// Enables or disables dense NVFP4 simulation (`wq_b`, `wo_a`, `wo_b`, `shared_experts`).
    #[must_use]
    pub fn with_dense_nvfp4(self, enable: bool) -> Self {
        match self {
            Self::Recipe { recipe, .. } => Self::Recipe {
                recipe,
                dense_nvfp4: enable,
            },
            Self::DenseNvfp4Only => Self::DenseNvfp4Only,
            Self::DenseT16K8Only => {
                if enable {
                    Self::DenseNvfp4Only
                } else {
                    Self::DenseT16K8Only
                }
            }
            Self::Custom {
                w1,
                w3,
                w2,
                group_shift,
                ..
            } => Self::Custom {
                w1,
                w3,
                w2,
                group_shift,
                dense_nvfp4: enable,
            },
            Self::Schedule(sched) => {
                let mut s = (*sched).clone();
                s.dense_nvfp4 = enable;
                if enable {
                    s.dense_t16k8 = false;
                }
                Self::Schedule(Arc::new(s))
            }
            Self::DenseT16K8(inner) => {
                if enable {
                    inner.with_dense_nvfp4(true)
                } else {
                    Self::DenseT16K8(inner)
                }
            }
            Self::Ldlq(inner) => Self::Ldlq(Box::new(inner.with_dense_nvfp4(enable))),
        }
    }

    /// Enables or disables dense `T16K8` (`4.0625 bpw`) simulation (`wq_b`, `wo_a`, `wo_b`,
    /// `shared_experts`).
    #[must_use]
    pub fn with_dense_t16k8(self, enable: bool) -> Self {
        match (self, enable) {
            (Self::DenseT16K8Only, _) | (Self::DenseNvfp4Only, true) => Self::DenseT16K8Only,
            (Self::DenseNvfp4Only, false) => Self::DenseNvfp4Only,
            (Self::Schedule(sched), e) => {
                let mut s = (*sched).clone();
                s.dense_t16k8 = e;
                if e {
                    s.dense_nvfp4 = false;
                }
                Self::Schedule(Arc::new(s))
            }
            (Self::DenseT16K8(inner), true) => Self::DenseT16K8(inner),
            (Self::DenseT16K8(inner), false) => *inner,
            (Self::Ldlq(inner), e) => Self::Ldlq(Box::new(inner.with_dense_t16k8(e))),
            (other, true) => Self::DenseT16K8(Box::new(other)),
            (other, false) => other,
        }
    }

    /// Active dense quantization mode (`Fp8`, `Nvfp4`, or `T16K8`) for quantizable FP8-B32
    /// matrices (`wq_b`, `wo_a`, `wo_b`, `shared_experts`).
    #[must_use]
    pub fn dense_mode(&self) -> DenseQuantMode {
        match self {
            Self::DenseT16K8Only | Self::DenseT16K8(_) => DenseQuantMode::T16K8,
            Self::DenseNvfp4Only => DenseQuantMode::Nvfp4,
            Self::Recipe { dense_nvfp4, .. } | Self::Custom { dense_nvfp4, .. } => {
                if *dense_nvfp4 {
                    DenseQuantMode::Nvfp4
                } else {
                    DenseQuantMode::Fp8
                }
            }
            Self::Schedule(sched) => sched.dense_mode(),
            Self::Ldlq(inner) => inner.dense_mode(),
        }
    }

    /// Whether dense FP8-B32 matrices (`wq_b`, `wo_a`, `wo_b`, `shared_experts`) are simulated in NVFP4.
    #[must_use]
    pub fn dense_nvfp4(&self) -> bool {
        self.dense_mode() == DenseQuantMode::Nvfp4
    }

    /// Whether dense FP8-B32 matrices (`wq_b`, `wo_a`, `wo_b`, `shared_experts`) are simulated in `T16K8`.
    #[must_use]
    pub fn dense_t16k8(&self) -> bool {
        self.dense_mode() == DenseQuantMode::T16K8
    }

    /// Returns target `(w1_fmt, w3_fmt, w2_fmt, group_shift)` for layer `layer_id`, or `None` if
    /// MoE experts should stay untouched.
    #[must_use]
    pub fn layer_moe_formats(
        &self,
        layer_id: usize,
        num_hidden_layers: usize,
    ) -> Option<(MoeMatrixFormat, MoeMatrixFormat, MoeMatrixFormat, u32)> {
        match self {
            Self::Recipe { recipe, .. } => {
                let (w1, w3, w2) = recipe.layer_formats_for_layer(layer_id, num_hidden_layers);
                Some((w1, w3, w2, recipe.group_shift()))
            }
            Self::DenseNvfp4Only | Self::DenseT16K8Only => None,
            Self::Custom {
                w1,
                w3,
                w2,
                group_shift,
                ..
            } => Some((*w1, *w3, *w2, *group_shift)),
            Self::Schedule(sched) => {
                let lf = sched.layers.get(layer_id).or_else(|| sched.layers.last())?;
                Some((lf.w1, lf.w3, lf.w2, sched.group_shift))
            }
            Self::DenseT16K8(inner) | Self::Ldlq(inner) => {
                inner.layer_moe_formats(layer_id, num_hidden_layers)
            }
        }
    }

    /// Human-readable label for reports and tables.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Recipe {
                recipe,
                dense_nvfp4,
            } => {
                if *dense_nvfp4 && !recipe.quantizes_dense_nvfp4() {
                    format!("{}+dense-nvfp4", recipe.as_str())
                } else {
                    recipe.as_str().to_owned()
                }
            }
            Self::DenseNvfp4Only => "dense-nvfp4-only".to_owned(),
            Self::DenseT16K8Only => "dense-t16k8-only".to_owned(),
            Self::Custom {
                w1,
                w3,
                w2,
                group_shift,
                dense_nvfp4,
            } => format!(
                "custom(w1={w1:?},w3={w3:?},w2={w2:?},g={},dense_nvfp4={dense_nvfp4})",
                1usize << group_shift
            ),
            Self::Schedule(sched) => sched.name.clone(),
            Self::DenseT16K8(inner) => format!("{}+dense-t16k8", inner.label()),
            Self::Ldlq(inner) => format!("{}+ldlq", inner.label()),
        }
    }
}

/// Exact analytical model footprint & per-token active memory traffic estimate.
#[derive(Debug, Clone)]
pub struct Dsv41SizeEstimate {
    /// Total routed MoE expert footprint across all backbone layers (GiB).
    pub moe_total_gib: f64,
    /// Total non-MoE backbone + embed + head + MTP footprint (GiB, excluding disk-offloaded Engram).
    pub dense_total_gib: f64,
    /// Combined VRAM/unified-RAM model footprint `moe_total_gib + dense_total_gib` (GiB).
    pub estimated_total_gib: f64,
    /// Estimated Stage 0 (`0..N/2`, Spark A) resident footprint (GiB).
    pub stage0_gib: f64,
    /// Estimated Stage 1 (`N/2..N` + norm + head + MTP + mirrored embed, Spark B) footprint (GiB).
    pub stage1_gib: f64,
    /// Active weight bytes read per single decode token (`batch = 1`, excluding KV cache).
    pub active_bytes_per_tok: u64,
    /// Average effective bits-per-weight across all routed MoE parameters.
    pub avg_moe_bpw: f64,
}

#[must_use]
fn moe_slab_bytes(
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    fmt: MoeMatrixFormat,
    group_shift: u32,
) -> u64 {
    let rows = (n_experts * out_dim) as u64;
    let in_u = in_dim as u64;
    let row_bytes = match fmt {
        MoeMatrixFormat::Nvfp4 => in_u / 2 + in_u / 16,
        MoeMatrixFormat::Mxfp4 => in_u / 2 + in_u / 32,
        MoeMatrixFormat::T16K8 => (in_u / 256) * 128 + (in_u >> group_shift) * 2,
        MoeMatrixFormat::QtipV2K7 | MoeMatrixFormat::T16K7 => {
            (in_u / 256) * 112 + (in_u >> group_shift) * 2
        }
        MoeMatrixFormat::AbsVq4d256 | MoeMatrixFormat::QtipV2K6 | MoeMatrixFormat::T16K6 => {
            (in_u / 256) * 96 + (in_u >> group_shift) * 2
        }
        MoeMatrixFormat::AbsVq4096 | MoeMatrixFormat::QtipV2K5 | MoeMatrixFormat::T16K5 => {
            (in_u / 256) * 80 + (in_u >> group_shift) * 2
        }
        MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::QtipV2K4 | MoeMatrixFormat::T16K4 => {
            (in_u / 256) * 64 + (in_u >> group_shift) * 2
        }
        MoeMatrixFormat::AbsVq8d16 | MoeMatrixFormat::QtipV2K3 | MoeMatrixFormat::T16K3 => {
            (in_u / 256) * 48 + (in_u >> group_shift) * 2
        }
        MoeMatrixFormat::T16K2 => (in_u / 256) * 32 + (in_u >> group_shift) * 2,
    };
    let gs2_extra = if fmt == MoeMatrixFormat::Nvfp4 {
        (n_experts as u64) * 4
    } else {
        0
    };
    rows * row_bytes + gs2_extra
}

#[must_use]
const fn fp8_b32_matrix_bytes(rows: usize, cols: usize) -> u64 {
    (rows as u64) * (cols as u64) + (rows.div_ceil(32) as u64) * (cols.div_ceil(32) as u64)
}

#[must_use]
const fn nvfp4_matrix_bytes(rows: usize, cols: usize) -> u64 {
    (rows as u64) * ((cols / 2) as u64 + (cols / 16) as u64) + 4
}

#[must_use]
const fn t16k8_matrix_bytes(rows: usize, cols: usize) -> u64 {
    let chunks = cols.div_ceil(256) as u64;
    (rows as u64) * (chunks * 128 + chunks * 2)
}

/// Estimates exact model memory footprint (`GiB`), 2-stage split (`Spark A` / `Spark B`), average
/// MoE bpw, and active bytes/token for `cfg` under `quant_override` (falling back to `manifest`
/// or raw ModelOpt NVFP4 when `quant_override` is `None`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "computes exact per-layer MoE, dense, 2-stage split, MTP, and active bytes/tok budgets"
)]
pub fn estimate_dsv41_size(
    cfg: &Dsv41Config,
    quant_override: Option<&Dsv41EvalQuantOverride>,
    manifest: Option<&Dsv41QuantManifest>,
) -> Dsv41SizeEstimate {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    let d = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let qr = cfg.q_lora_rank;
    let or = cfg.o_lora_rank;
    let og = cfg.o_groups;
    let hc = cfg.hc_mult;
    let n_layers = cfg.num_hidden_layers;
    let cut = n_layers / 2;
    let dense_mode = quant_override.map_or(DenseQuantMode::Fp8, Dsv41EvalQuantOverride::dense_mode);

    let dense_mat = |rows: usize, cols: usize, quantizable: bool| -> u64 {
        if !quantizable {
            return fp8_b32_matrix_bytes(rows, cols);
        }
        match dense_mode {
            DenseQuantMode::Fp8 => fp8_b32_matrix_bytes(rows, cols),
            DenseQuantMode::Nvfp4 => nvfp4_matrix_bytes(rows, cols),
            DenseQuantMode::T16K8 => t16k8_matrix_bytes(rows, cols),
        }
    };

    let mut moe_total_bytes = 0u64;
    let mut moe_total_elems = 0u64;
    let mut dense_total_bytes = 0u64;
    let mut stage0_bytes = 0u64;
    let mut stage1_bytes = 0u64;
    let mut active_bytes_per_tok = 0u64;

    let embed_bytes = (cfg.vocab_size as u64) * (d as u64) * 2;
    let head_bytes = (cfg.vocab_size as u64) * (d as u64) * 2;
    dense_total_bytes += embed_bytes + head_bytes + (d as u64) * 2;
    stage0_bytes += embed_bytes;
    // Stage 1 carries head + final norm + mirrored embed for local DSpark/DFly-2.
    stage1_bytes += embed_bytes + head_bytes + (d as u64) * 2;
    active_bytes_per_tok += head_bytes;

    for l in 0..n_layers {
        let (n_exp, topk) = cfg.moe_counts_for_layer(l);
        let (w1_f, w3_f, w2_f, gs) = if let Some(ov) = quant_override {
            ov.layer_moe_formats(l, n_layers).unwrap_or_else(|| {
                manifest.and_then(|m| m.layers.get(&l)).map_or(
                    (
                        MoeMatrixFormat::Nvfp4,
                        MoeMatrixFormat::Nvfp4,
                        MoeMatrixFormat::Nvfp4,
                        4,
                    ),
                    |s| (s.w1, s.w3, s.w2, s.group_shift),
                )
            })
        } else if let Some(s) = manifest.and_then(|m| m.layers.get(&l)) {
            (s.w1, s.w3, s.w2, s.group_shift)
        } else {
            (
                MoeMatrixFormat::Nvfp4,
                MoeMatrixFormat::Nvfp4,
                MoeMatrixFormat::Nvfp4,
                4,
            )
        };

        let w1_b = moe_slab_bytes(n_exp, mi, d, w1_f, gs);
        let w3_b = moe_slab_bytes(n_exp, mi, d, w3_f, gs);
        let w2_b = moe_slab_bytes(n_exp, d, mi, w2_f, gs);
        let layer_moe = w1_b + w3_b + w2_b;
        moe_total_bytes += layer_moe;
        moe_total_elems += 3 * (n_exp as u64) * (mi as u64) * (d as u64);

        // Dense attention + shared expert + router + mHC + norms + optional compressor/indexer.
        let mut layer_dense = 0u64;
        layer_dense += dense_mat(qr, d, false); // wq_a
        layer_dense += dense_mat(nh * hd, qr, true); // wq_b
        layer_dense += dense_mat(hd, d, false); // wkv
        layer_dense += dense_mat(og * or, (nh * hd) / og, true); // wo_a
        layer_dense += dense_mat(d, og * or, true); // wo_b
        layer_dense += dense_mat(mi, d, true); // shared w1
        layer_dense += dense_mat(mi, d, true); // shared w3
        layer_dense += dense_mat(d, mi, true); // shared w2
        layer_dense += (n_exp as u64) * (d as u64) * 2; // router gate BF16
        layer_dense += 2 * (((2 + hc) * hc * hc * d) as u64) * 4; // hc_attn + hc_ffn F32
        if cfg.is_kv_source(l) {
            layer_dense += fp8_b32_matrix_bytes(hd, d);
            if cfg.compress_ratio(l) > 1 {
                layer_dense += fp8_b32_matrix_bytes(hd, d);
            }
        }
        if cfg.is_index_source(l) {
            layer_dense += fp8_b32_matrix_bytes(cfg.index_n_heads * cfg.index_head_dim, qr);
            layer_dense += (cfg.index_n_heads as u64) * (d as u64) * 2;
            if cfg.is_kv_source(l) {
                layer_dense += fp8_b32_matrix_bytes(cfg.index_head_dim, hd);
            }
        }
        dense_total_bytes += layer_dense;

        if l < cut {
            stage0_bytes += layer_moe + layer_dense;
        } else {
            stage1_bytes += layer_moe + layer_dense;
        }

        let active_moe = if n_exp > 0 {
            (layer_moe / (n_exp as u64)) * (topk as u64)
        } else {
            0
        };
        active_bytes_per_tok += layer_dense + active_moe;
    }

    // Built-in DSpark MTP layers reside on Stage 1 (if enabled).
    if cfg.dspark_block_size > 0 && cfg.num_nextn_predict_layers > 0 {
        let mut mtp_bytes = 0u64;
        for m in 0..cfg.num_nextn_predict_layers {
            let (n_exp, _) = cfg.moe_counts_for_layer(n_layers + m);
            let w1_b = moe_slab_bytes(n_exp, mi, d, MoeMatrixFormat::Mxfp4, 5);
            let w3_b = moe_slab_bytes(n_exp, mi, d, MoeMatrixFormat::Mxfp4, 5);
            let w2_b = moe_slab_bytes(n_exp, d, mi, MoeMatrixFormat::Mxfp4, 5);
            mtp_bytes += w1_b + w3_b + w2_b;
            mtp_bytes += fp8_b32_matrix_bytes(qr, d)
                + fp8_b32_matrix_bytes(nh * hd, qr)
                + fp8_b32_matrix_bytes(hd, d)
                + fp8_b32_matrix_bytes(og * or, (nh * hd) / og)
                + fp8_b32_matrix_bytes(d, og * or)
                + 3 * fp8_b32_matrix_bytes(mi, d);
            if m == 0 {
                mtp_bytes += fp8_b32_matrix_bytes(d, cfg.dspark_target_layer_ids.len() * d);
            }
            if m + 1 == cfg.num_nextn_predict_layers {
                // markov_head embed + head (BF16)
                mtp_bytes += 2 * (cfg.vocab_size as u64) * (cfg.dspark_markov_rank as u64) * 2;
            }
        }
        dense_total_bytes += mtp_bytes;
        stage1_bytes += mtp_bytes;
    }

    let avg_moe_bpw = if moe_total_elems > 0 {
        (moe_total_bytes as f64) * 8.0 / (moe_total_elems as f64)
    } else {
        0.0
    };

    Dsv41SizeEstimate {
        moe_total_gib: (moe_total_bytes as f64) / GIB,
        dense_total_gib: (dense_total_bytes as f64) / GIB,
        estimated_total_gib: ((moe_total_bytes + dense_total_bytes) as f64) / GIB,
        stage0_gib: (stage0_bytes as f64) / GIB,
        stage1_gib: (stage1_bytes as f64) / GIB,
        active_bytes_per_tok,
        avg_moe_bpw,
    }
}
