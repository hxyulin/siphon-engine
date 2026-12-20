//! Zero-bandwidth 1-layer-at-a-time streaming Perplexity (PPL) & KL-Divergence quantization lab
//! for DeepSeek-V4.1-Flash and its speculative drafters (DFly-2 and DSpark).
//!
//! Streams a single decoder layer `l` at a time from a raw NVFP4 (or pre-packed) checkpoint on
//! local disk, optionally applies on-the-fly in-memory MoE (`AbsVQ-4D-256`, `AbsVQ-8D-4096`,
//! `AbsVQ-8D-256`, `AbsVQ-8D-16`, `NVFP4`) and/or dense `NVFP4` quantization with **zero disk
//! writes**, executes exact DeepSeek-V4.1 forward math (including Engram, SWA, `r=2`/`r=1`
//! Compressor, two-level Indexer, mHC Sinkhorn-Knopp, and MoE), and drops layer `l` immediately so
//! peak host RAM stays `< 15 GiB` even on the full 400 GiB checkpoint.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs::{self, File},
    io::{BufReader, BufWriter, Read as _, Write as _},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};

use crate::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_mxfp4_row, dequant_nvfp4_row, fwht_256_inplace, quantize_mxfp4_slab_to_absvq4d256,
    },
    decoder_engine::transport::f32_to_fp8_e4m3,
    dsv41::{
        Dsv41Config, Dsv41ScoringFunc,
        cpu::{
            apply_rope_inplace, grouped_wo_a_wo_b, hc_mixes, hc_post, hc_pre, moe_forward_token,
            precompute_rope_inv_freq, rms_norm_f32, select_candidate_blocks, sigmoid_f32,
            sparse_attn_single_token,
        },
        dfly2::{Dfly2Drafter, Dfly2TargetLayerContext, Dfly2Weights},
        dspark::DSparkDrafter,
        weights::{
            Dsv41ExpertWeight, Dsv41LayerWeights, Dsv41LinearWeight, Dsv41ModelWeights,
            Dsv41MoeWeights, SafetensorsShardIndex,
        },
    },
    dsv41_ldlq::{
        Dsv41LdlqConfig, LayerLdlqFactors, LdlqExpertProj, collect_layer_ldlq_factors,
        encode_expert_weight_hybrid_ldlq,
    },
    dsv41_pack::{
        AutoAbsVqQuantizer, DFLY2_DEFAULT_FP8_MIN_NUMEL, Dsv41PackRecipe, Dsv41QuantManifest,
        quantize_bf16_to_fp8_b32_ue8m0,
    },
    engram::{EngramDiskStore, NgramHashState, load_or_build_compressed_token_map},
    nvfp4_host::{E2M1_LUT, bf16_bits_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32},
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::dsv41::cuda::{Dsv41CudaStreamEval, Dsv41CudaStreamExpertSlab};

/// Default multi-domain calibration corpus (~380–450 tokens across most BPE tokenizers) covering
/// technical prose, Rust systems code, structured JSON tool calls, and STEM math/physics.
pub const DEFAULT_CALIBRATION_CORPUS: &str = r#"# Systems & Reasoning Calibration Prompt

In modern Mixture-of-Experts (MoE) language models, decoding latency is fundamentally bounded by
memory bandwidth rather than peak arithmetic throughput. When routing 6 out of 384 experts per
token, the down-projection matrix W2 carries higher quantization sensitivity than W1 or W3 because
SwiGLU multiplicative gating amplifies small perturbations right before accumulation into the
hyper-connected residual stream.

```rust
pub fn kl_divergence_exact(ref_logits: &[f32], quant_logits: &[f32]) -> f64 {
    assert_eq!(ref_logits.len(), quant_logits.len());
    let log_z = |xs: &[f32]| -> f64 {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + xs.iter().map(|&v| ((v as f64) - m).exp()).sum::<f64>().ln()
    };
    let (lz_p, lz_q) = (log_z(ref_logits), log_z(quant_logits));
    ref_logits
        .iter()
        .zip(quant_logits)
        .map(|(&p, &q)| {
            let lp = (p as f64) - lz_p;
            let lq = (q as f64) - lz_q;
            lp.exp() * (lp - lq)
        })
        .sum::<f64>()
        .max(0.0)
}
```

Tool call example:
```json
{
  "id": "call_01HZX9K2",
  "type": "function",
  "function": {
    "name": "benchmark_quant_recipe",
    "arguments": {
      "recipe": "spark-2x-heavy-2.6bpw",
      "dense_nvfp4": true,
      "stage_cut": [20, 40],
      "max_kl_budget": 0.035
    }
  }
}
```

Mathematics & Physics Derivation:
Consider the Gaussian integral I = integral_{-inf}^{inf} exp(-alpha * x^2) dx = sqrt(pi / alpha)
for alpha > 0. Differentiating with respect to alpha gives the second moment E[X^2] = 1/(2*alpha).
For an orthogonal Walsh-Hadamard transform H_n satisfying H_n^T H_n = I_n, rotating a heavy-tailed
weight vector w -> u = H_n w preserves the Euclidean norm ||u||_2 = ||w||_2 while concentrating
coordinates toward an isotropic Gaussian distribution N(0, sigma^2 I_n), reducing vector-quantizer
distortion D = (1/n) E[||u - Q(u)||_2^2] by more than 2.4 dB at 3 bits per weight.
"#;

const REF_LOGITS_MAGIC: &[u8; 8] = b"DS41REF1";
const DEFAULT_REF_TOP_K: usize = 256;

// ---------------------------------------------------------------------------
// Quantization Override & Size Estimator
// ---------------------------------------------------------------------------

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
    /// Arbitrary uniform MoE matrix formats + optional dense NVFP4 simulation.
    Custom {
        w1: MoeMatrixFormat,
        w3: MoeMatrixFormat,
        w2: MoeMatrixFormat,
        group_shift: u32,
        dense_nvfp4: bool,
    },
    /// Applies Hybrid Hessian LDLQ (`Full-Dim` shared-H for `W1`/`W3` + `Block-256` per-expert
    /// `H_w2` for `W2`, `0.00 bpw` extra) on top of the inner quantization override.
    Ldlq(Box<Self>),
}

impl Dsv41EvalQuantOverride {
    /// Parses a CLI recipe/override string (optionally suffixed with `+ldlq`).
    /// `"raw"`, `"none"`, `"ref"`, or `"reference"` returns `Ok(None)`.
    pub fn parse(s: &str) -> Result<Option<Self>> {
        let trimmed = s.trim();
        if let Some(base) = trimmed.strip_suffix("+ldlq") {
            let Some(inner) = Self::parse(base)? else {
                bail!("cannot apply `+ldlq` to untouched reference recipe `{trimmed}`");
            };
            return Ok(Some(inner.with_ldlq(true)));
        }
        match trimmed {
            "raw" | "none" | "ref" | "reference" => Ok(None),
            "dense-nvfp4-only" => Ok(Some(Self::DenseNvfp4Only)),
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
            (Self::Ldlq(inner), true) => Self::Ldlq(inner),
            (Self::Ldlq(inner), false) => *inner,
            (other, true) => Self::Ldlq(Box::new(other)),
            (other, false) => other,
        }
    }

    /// Whether Hybrid Hessian LDLQ is enabled for this override.
    #[must_use]
    pub const fn uses_ldlq(&self) -> bool {
        matches!(self, Self::Ldlq(_))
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
            Self::Ldlq(inner) => Self::Ldlq(Box::new(inner.with_dense_nvfp4(enable))),
        }
    }

    /// Whether dense FP8-B32 matrices (`wq_b`, `wo_a`, `wo_b`, `shared_experts`) are simulated in NVFP4.
    #[must_use]
    pub fn dense_nvfp4(&self) -> bool {
        match self {
            Self::Recipe { dense_nvfp4, .. } | Self::Custom { dense_nvfp4, .. } => *dense_nvfp4,
            Self::DenseNvfp4Only => true,
            Self::Ldlq(inner) => inner.dense_nvfp4(),
        }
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
            Self::DenseNvfp4Only => None,
            Self::Custom {
                w1,
                w3,
                w2,
                group_shift,
                ..
            } => Some((*w1, *w3, *w2, *group_shift)),
            Self::Ldlq(inner) => inner.layer_moe_formats(layer_id, num_hidden_layers),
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
        MoeMatrixFormat::AbsVq4d256 => (in_u / 256) * 96 + (in_u >> group_shift) * 2,
        MoeMatrixFormat::AbsVq4096 => (in_u / 256) * 80 + (in_u >> group_shift) * 2,
        MoeMatrixFormat::AbsVq8d256 => (in_u / 256) * 64 + (in_u >> group_shift) * 2,
        MoeMatrixFormat::AbsVq8d16 => (in_u / 256) * 48 + (in_u >> group_shift) * 2,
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
    let dense_nvfp4 = quant_override.is_some_and(Dsv41EvalQuantOverride::dense_nvfp4);

    let dense_mat = |rows: usize, cols: usize, quantizable: bool| -> u64 {
        if dense_nvfp4 && quantizable {
            nvfp4_matrix_bytes(rows, cols)
        } else {
            fp8_b32_matrix_bytes(rows, cols)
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

// ---------------------------------------------------------------------------
// Compact Reference Logits Cache (Top-256 + Tail Mass + Exact NLL)
// ---------------------------------------------------------------------------

/// Compact reference logit statistics for one next-token prediction position `t`.
#[derive(Debug, Clone)]
pub struct Dsv41RefPosition {
    /// Ground-truth next token ID `tokens[t + 1]`.
    pub target_token: u32,
    /// Exact reference negative log-likelihood `-log P_ref(target_token)`.
    pub nll: f32,
    /// Exact reference log-partition function `logsumexp(logits_ref)`.
    pub log_z: f32,
    /// Remaining probability mass outside `top_indices` (`(1 - sum_top p_ref).max(0)`).
    pub tail_prob: f32,
    /// Top-K token indices sorted by descending probability (`top_indices[0]` = argmax).
    pub top_indices: Vec<u32>,
    /// Exact reference log-probabilities `logit[idx] - log_z` corresponding to `top_indices`.
    pub top_log_probs: Vec<f32>,
}

/// Compact reference evaluation snapshot (~1 MB for 512 tokens × top-256) saved to disk on a
/// reference run and reloaded for exact `KL(P_ref || P_quant)`, `ΔPPL`, and `Top-1 / Top-5`
/// agreement against any quantized candidate.
#[derive(Debug, Clone)]
pub struct Dsv41RefLogits {
    pub vocab_size: usize,
    pub tokens: Vec<u32>,
    pub top_k: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    pub positions: Vec<Dsv41RefPosition>,
}

impl Dsv41RefLogits {
    /// Extracts compact top-`top_k` reference statistics from full `[seq_len * vocab_size]` logits.
    pub fn from_full_logits(
        tokens: &[u32],
        full_logits: &[f32],
        vocab_size: usize,
        top_k: usize,
    ) -> Result<Self> {
        ensure!(
            tokens.len() >= 2,
            "need at least 2 tokens to compute perplexity (got {})",
            tokens.len()
        );
        ensure!(
            full_logits.len() == tokens.len() * vocab_size,
            "full_logits len ({}) != seq_len * vocab_size ({})",
            full_logits.len(),
            tokens.len() * vocab_size
        );
        let k = top_k.max(1).min(vocab_size);
        let n_pos = tokens.len() - 1;
        let mut positions = Vec::with_capacity(n_pos);
        let mut nll_sum = 0.0_f64;

        for t in 0..n_pos {
            let row = &full_logits[t * vocab_size..(t + 1) * vocab_size];
            let target = tokens[t + 1];
            ensure!(
                (target as usize) < vocab_size,
                "target token {target} out of range for vocab_size={vocab_size}"
            );
            let log_z = logsumexp_f64(row);
            let nll = -(f64::from(row[target as usize]) - log_z);
            nll_sum += nll;

            // Select top-k indices by descending logit (tie-break by smaller index).
            let mut idx_vals: Vec<(u32, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            if k < idx_vals.len() {
                idx_vals.select_nth_unstable_by(k, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                idx_vals.truncate(k);
            }
            idx_vals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut top_indices = Vec::with_capacity(k);
            let mut top_log_probs = Vec::with_capacity(k);
            let mut top_prob_sum = 0.0_f64;
            for (idx, val) in idx_vals {
                let lp = f64::from(val) - log_z;
                top_prob_sum += lp.exp();
                top_indices.push(idx);
                top_log_probs.push(lp as f32);
            }
            let tail_prob = (1.0 - top_prob_sum).max(0.0) as f32;
            positions.push(Dsv41RefPosition {
                target_token: target,
                nll: nll as f32,
                log_z: log_z as f32,
                tail_prob,
                top_indices,
                top_log_probs,
            });
        }

        let mean_nll = nll_sum / (n_pos as f64);
        Ok(Self {
            vocab_size,
            tokens: tokens.to_vec(),
            top_k: k,
            mean_nll,
            ppl: mean_nll.exp(),
            positions,
        })
    }

    /// Saves compact binary reference logits to `path` (`~1 MB` for 512 tokens × top-256).
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("creating ref logits file {}", path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(REF_LOGITS_MAGIC)?;
        w.write_all(&u32::try_from(self.vocab_size)?.to_le_bytes())?;
        w.write_all(&u32::try_from(self.top_k)?.to_le_bytes())?;
        w.write_all(&u32::try_from(self.tokens.len())?.to_le_bytes())?;
        w.write_all(&u32::try_from(self.positions.len())?.to_le_bytes())?;
        w.write_all(&self.mean_nll.to_le_bytes())?;
        w.write_all(&self.ppl.to_le_bytes())?;
        for &tok in &self.tokens {
            w.write_all(&tok.to_le_bytes())?;
        }
        for pos in &self.positions {
            w.write_all(&pos.target_token.to_le_bytes())?;
            w.write_all(&pos.nll.to_le_bytes())?;
            w.write_all(&pos.log_z.to_le_bytes())?;
            w.write_all(&pos.tail_prob.to_le_bytes())?;
            w.write_all(&u32::try_from(pos.top_indices.len())?.to_le_bytes())?;
            for &idx in &pos.top_indices {
                w.write_all(&idx.to_le_bytes())?;
            }
            for &lp in &pos.top_log_probs {
                w.write_all(&lp.to_le_bytes())?;
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Loads compact binary reference logits from `path`.
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("opening ref logits file {}", path.display()))?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(
            &magic == REF_LOGITS_MAGIC,
            "invalid ref logits magic in {} (expected DS41REF1)",
            path.display()
        );
        let next_u32 = |r: &mut BufReader<File>| -> Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let next_single = |r: &mut BufReader<File>| -> Result<f32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(f32::from_le_bytes(b))
        };
        let next_double = |r: &mut BufReader<File>| -> Result<f64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(f64::from_le_bytes(b))
        };

        let vocab_size = next_u32(&mut r)? as usize;
        let top_k = next_u32(&mut r)? as usize;
        let num_tokens = next_u32(&mut r)? as usize;
        let num_positions = next_u32(&mut r)? as usize;
        let mean_nll = next_double(&mut r)?;
        let ppl = next_double(&mut r)?;

        let mut tokens = Vec::with_capacity(num_tokens);
        for _ in 0..num_tokens {
            tokens.push(next_u32(&mut r)?);
        }
        let mut positions = Vec::with_capacity(num_positions);
        for _ in 0..num_positions {
            let target_token = next_u32(&mut r)?;
            let nll = next_single(&mut r)?;
            let log_z = next_single(&mut r)?;
            let tail_prob = next_single(&mut r)?;
            let k = next_u32(&mut r)? as usize;
            let mut top_indices = Vec::with_capacity(k);
            for _ in 0..k {
                top_indices.push(next_u32(&mut r)?);
            }
            let mut top_log_probs = Vec::with_capacity(k);
            for _ in 0..k {
                top_log_probs.push(next_single(&mut r)?);
            }
            positions.push(Dsv41RefPosition {
                target_token,
                nll,
                log_z,
                tail_prob,
                top_indices,
                top_log_probs,
            });
        }
        Ok(Self {
            vocab_size,
            tokens,
            top_k,
            mean_nll,
            ppl,
            positions,
        })
    }
}

#[inline]
fn logsumexp_f64(row: &[f32]) -> f64 {
    let max_v = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum_e: f64 = row.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
    max_v + sum_e.ln()
}

#[inline]
#[expect(
    clippy::float_cmp,
    reason = "exact bit tie-break by smaller token index"
)]
fn argmax_u32(row: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        let iu = i as u32;
        if v > best_v || (v == best_v && iu < best_i) {
            best_v = v;
            best_i = iu;
        }
    }
    best_i
}

/// Metrics returned by comparing candidate logits against a saved [`Dsv41RefLogits`].
#[derive(Debug, Clone)]
pub struct Dsv41LogitMetrics {
    pub mean_nll: f64,
    pub ppl: f64,
    pub ref_ppl: f64,
    pub delta_ppl: f64,
    pub mean_kl: f64,
    pub max_kl: f64,
    /// Percentage of positions where `argmax(P_quant) == argmax(P_ref)`.
    pub top1_agree_pct: f64,
    /// Percentage of positions where `argmax(P_quant)` lies within the top-5 of `P_ref`.
    pub top5_agree_pct: f64,
}

/// Computes exact NLL, PPL, ΔPPL, `KL(P_ref || P_quant)` (over top-256 + tail bucket), and
/// `Top-1 / Top-5` agreement from full candidate logits against `ref_logits`.
pub fn compare_logits_against_ref(
    ref_logits: &Dsv41RefLogits,
    quant_logits: &[f32],
) -> Result<Dsv41LogitMetrics> {
    let vocab = ref_logits.vocab_size;
    let n_pos = ref_logits.positions.len();
    ensure!(
        quant_logits.len() >= n_pos * vocab,
        "quant_logits len ({}) < {} * {vocab}",
        quant_logits.len(),
        n_pos
    );

    let mut nll_sum = 0.0_f64;
    let mut kl_sum = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;

    for (t, rpos) in ref_logits.positions.iter().enumerate() {
        let q_row = &quant_logits[t * vocab..(t + 1) * vocab];
        let norm_z = logsumexp_f64(q_row);
        let nll = -(f64::from(q_row[rpos.target_token as usize]) - norm_z);
        nll_sum += nll;

        let mut kl = 0.0_f64;
        let mut q_top_sum = 0.0_f64;
        for (&idx, &lp_ref_f32) in rpos.top_indices.iter().zip(&rpos.top_log_probs) {
            let lp_ref = f64::from(lp_ref_f32);
            let p_ref = lp_ref.exp();
            let cand_lp = f64::from(q_row[idx as usize]) - norm_z;
            kl += p_ref * (lp_ref - cand_lp);
            q_top_sum += cand_lp.exp();
        }
        let p_tail = f64::from(rpos.tail_prob).max(0.0);
        if p_tail > 1e-12 {
            let q_tail = (1.0 - q_top_sum).clamp(1e-30, 1.0);
            kl += p_tail * (p_tail.ln() - q_tail.ln());
        }
        // Guard tiny negative rounding noise when distributions are identical.
        let kl_clean = if kl.abs() < 1e-11 { 0.0 } else { kl.max(0.0) };
        kl_sum += kl_clean;
        max_kl = max_kl.max(kl_clean);

        let q_top1 = argmax_u32(q_row);
        if !rpos.top_indices.is_empty() && q_top1 == rpos.top_indices[0] {
            top1_hits += 1;
        }
        let top5_end = rpos.top_indices.len().min(5);
        if rpos.top_indices[..top5_end].contains(&q_top1) {
            top5_hits += 1;
        }
    }

    let mean_nll = nll_sum / (n_pos as f64);
    let ppl = mean_nll.exp();
    Ok(Dsv41LogitMetrics {
        mean_nll,
        ppl,
        ref_ppl: ref_logits.ppl,
        delta_ppl: ppl - ref_logits.ppl,
        mean_kl: kl_sum / (n_pos as f64),
        max_kl,
        top1_agree_pct: 100.0 * (top1_hits as f64) / (n_pos as f64),
        top5_agree_pct: 100.0 * (top5_hits as f64) / (n_pos as f64),
    })
}

/// Computes exact full-vocabulary `KL(P_ref || P_quant)`, `top1_agree`, and `top5_agree` for one
/// pair of logit vectors (used for drafter evaluation).
fn exact_kl_and_top_hits(ref_row: &[f32], quant_row: &[f32]) -> Result<(f64, bool, bool)> {
    ensure!(
        ref_row.len() == quant_row.len() && !ref_row.is_empty(),
        "logit row length mismatch ({} vs {})",
        ref_row.len(),
        quant_row.len()
    );
    let lz_p = logsumexp_f64(ref_row);
    let lz_q = logsumexp_f64(quant_row);
    let mut kl = 0.0_f64;
    for (&rp, &rq) in ref_row.iter().zip(quant_row) {
        let lp = f64::from(rp) - lz_p;
        let lq = f64::from(rq) - lz_q;
        kl += lp.exp() * (lp - lq);
    }
    let kl_clean = if kl.abs() < 1e-11 { 0.0 } else { kl.max(0.0) };

    let q_top1 = argmax_u32(quant_row);
    // Find top-5 indices of ref_row without allocating full vocab sort.
    let mut top5: [(u32, f32); 5] = [(0, f32::NEG_INFINITY); 5];
    let k_eff = ref_row.len().min(5);
    for (i, &v) in ref_row.iter().enumerate() {
        let iu = i as u32;
        if v > top5[k_eff - 1].1 {
            top5[k_eff - 1] = (iu, v);
            let mut j = k_eff - 1;
            while j > 0
                && (top5[j].1 > top5[j - 1].1
                    || (top5[j].1.to_bits() == top5[j - 1].1.to_bits()
                        && top5[j].0 < top5[j - 1].0))
            {
                top5.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    let top1_hit = q_top1 == top5[0].0;
    let top5_hit = top5[..k_eff].iter().any(|&(idx, _)| idx == q_top1);
    Ok((kl_clean, top1_hit, top5_hit))
}

// ---------------------------------------------------------------------------
// On-the-Fly In-Memory Quantization Simulators (NVFP4 Dense, INT8, AbsVQ)
// ---------------------------------------------------------------------------

#[inline]
fn nearest_e2m1_code(v: f32) -> u8 {
    let sign = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let mag: u8 = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

fn dequant_linear_to_f32(lin: &Dsv41LinearWeight) -> Vec<f32> {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    match lin {
        Dsv41LinearWeight::Fp32 { data, .. } => data.clone(),
        Dsv41LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_bits_to_f32(b)).collect(),
        Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => {
            let s_cols = in_dim.div_ceil(32);
            let mut out = vec![0.0_f32; out_dim * in_dim];
            for r in 0..out_dim {
                let s_row = (r / 32) * s_cols;
                let w_row = &weight[r * in_dim..(r + 1) * in_dim];
                let o_row = &mut out[r * in_dim..(r + 1) * in_dim];
                for c in 0..in_dim {
                    let sc = ue8m0_to_f32(scale[s_row + c / 32]);
                    o_row[c] = fp8_e4m3_to_f32(w_row[c]) * sc;
                }
            }
            out
        }
    }
}

/// Simulates exact ModelOpt **NVFP4 (`E2M1` + block-16 `FP8-E4M3` + per-tensor `f32` `gs2`)**
/// quantization on any [`Dsv41LinearWeight`] (e.g. dense `wq_b`, `wo_a`, `wo_b`, `shared_experts`),
/// returning the exact dequantized [`Dsv41LinearWeight::Fp32`] with zero extra BF16 rounding.
#[must_use]
pub fn simulate_linear_nvfp4(lin: &Dsv41LinearWeight) -> Dsv41LinearWeight {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    let mut vals = dequant_linear_to_f32(lin);
    let mut tensor_amax = 0.0_f32;
    for &v in &vals {
        let a = v.abs();
        if a.is_finite() && a > tensor_amax {
            tensor_amax = a;
        }
    }
    if tensor_amax <= 0.0 {
        return Dsv41LinearWeight::Fp32 {
            data: vals,
            out_dim,
            in_dim,
        };
    }
    let gs2 = (tensor_amax / (6.0_f32 * 448.0_f32)).max(1e-12_f32);
    let inv_gs2 = 1.0_f32 / gs2;

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(out_dim.max(1));
    let chunk_rows = out_dim.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut rem = vals.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < out_dim {
            let take = chunk_rows.min(out_dim - r0);
            let (chunk, next) = rem.split_at_mut(take * in_dim);
            rem = next;
            r0 += take;
            scope.spawn(move || {
                for r in 0..take {
                    let row = &mut chunk[r * in_dim..(r + 1) * in_dim];
                    let mut c = 0usize;
                    while c < in_dim {
                        let c1 = (c + 16).min(in_dim);
                        let mut amax = 0.0_f32;
                        for &v in &row[c..c1] {
                            amax = amax.max(v.abs());
                        }
                        if amax <= 0.0 {
                            c = c1;
                            continue;
                        }
                        let raw_s = (amax / 6.0_f32) * inv_gs2;
                        let s_byte = f32_to_fp8_e4m3(raw_s);
                        let sc = fp8_e4m3_to_f32(s_byte) * gs2;
                        if sc <= 0.0 {
                            for v in &mut row[c..c1] {
                                *v = 0.0;
                            }
                        } else {
                            let inv_sc = 1.0_f32 / sc;
                            for v in &mut row[c..c1] {
                                let code = nearest_e2m1_code(*v * inv_sc);
                                *v = E2M1_LUT[usize::from(code)] * sc;
                            }
                        }
                        c = c1;
                    }
                }
            });
        }
    });

    Dsv41LinearWeight::Fp32 {
        data: vals,
        out_dim,
        in_dim,
    }
}

/// Simulates exact symmetric per-row **INT8** quantization on a [`Dsv41LinearWeight`]
/// (e.g. DSpark `markov_head.{embed,head}`), returning exact dequantized `Dsv41LinearWeight::Fp32`.
#[must_use]
pub fn simulate_linear_int8_per_row(lin: &Dsv41LinearWeight) -> Dsv41LinearWeight {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    let mut vals = dequant_linear_to_f32(lin);
    for r in 0..out_dim {
        let row = &mut vals[r * in_dim..(r + 1) * in_dim];
        let amax = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        if amax <= 0.0 {
            continue;
        }
        let sc = (amax / 127.0_f32).max(1e-12_f32);
        let inv_sc = 1.0_f32 / sc;
        for v in row.iter_mut() {
            let q = (*v * inv_sc).round().clamp(-127.0_f32, 127.0_f32);
            *v = q * sc;
        }
    }
    Dsv41LinearWeight::Fp32 {
        data: vals,
        out_dim,
        in_dim,
    }
}

/// Fast zero-allocation parallel dequantizer converting GPU/CPU-encoded `AbsVQ-8D-256`
/// (`64 B/chunk`) or `AbsVQ-8D-16` (`48 B/chunk`) slabs directly into a full `[n_experts, out_dim,
/// in_dim]` BF16 buffer (writing only `active_list` experts if compacted, leaving inactive experts
/// zeroed, with zero intermediate heap buffers).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "zero-alloc parallel dequantization of AbsVQ-8D-256/8D-16 slabs directly into BF16 expert slots"
)]
fn dequant_absvq8d_slab_to_bf16(
    codes: &[u8],
    s_bytes: &[u8],
    is_16: bool,
    n_experts: usize,
    active_list: Option<&[usize]>,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
) -> Vec<u16> {
    let e_elems = out_dim * in_dim;
    let mut bf16_out = vec![0u16; n_experts * e_elems];
    let ce = active_list.map_or(n_experts, <[usize]>::len);
    if ce == 0 || out_dim == 0 || in_dim == 0 {
        return bf16_out;
    }

    let cb_u8: &[u8] = if is_16 { ABSVQ_8D16_CB } else { ABSVQ_8D256_CB };
    let cb_k = cb_u8.len() / 8;
    let mut cb_f32 = vec![[0.0_f32; 8]; cb_k];
    for (i, dst) in cb_f32.iter_mut().enumerate() {
        for j in 0..8 {
            dst[j] = f32::from(cb_u8[i * 8 + j]) * (1.0 / 64.0);
        }
    }

    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * if is_16 { 48 } else { 64 };
    let row_scale_elems = in_dim >> group_shift;
    let row_scale_bytes = row_scale_elems * 2;
    let group_lanes = 1usize << (group_shift - 3);

    // Collect disjoint mutable expert slices directly inside `bf16_out` (zero extra 9 GiB copy).
    let mut dst_experts: Vec<(usize, &mut [u16])> = Vec::with_capacity(ce);
    match active_list {
        Some(active) => {
            let mut active_pos = 0usize;
            for (e, slice) in bf16_out.chunks_exact_mut(e_elems).enumerate() {
                if active_pos < active.len() && active[active_pos] == e {
                    dst_experts.push((active_pos, slice));
                    active_pos += 1;
                }
            }
        }
        None => {
            for (e, slice) in bf16_out.chunks_exact_mut(e_elems).enumerate() {
                dst_experts.push((e, slice));
            }
        }
    }

    let dequant_row =
        |row_codes: &[u8], row_scales: &[u8], row_dst: &mut [u16], cb: &[[f32; 8]]| {
            let mut buf = [0.0_f32; 256];
            for ch in 0..n_chunks {
                if is_16 {
                    let ch_q = &row_codes[ch * 48..(ch + 1) * 48];
                    let mut g_lane = 0usize;
                    while g_lane < 32 {
                        let s_idx = (ch * 256 + g_lane * 8) >> group_shift;
                        let sc = f16::from_bits(u16::from_le_bytes([
                            row_scales[s_idx * 2],
                            row_scales[s_idx * 2 + 1],
                        ]))
                        .to_f32();
                        for lane in g_lane..g_lane + group_lanes {
                            let nib_b = ch_q[lane >> 1];
                            let idx = usize::from(if (lane & 1) != 0 {
                                nib_b >> 4
                            } else {
                                nib_b & 0x0f
                            });
                            let sgn = ch_q[16 + lane];
                            let c = &cb[idx];
                            let base = lane * 8;
                            for j in 0..8 {
                                let mag = c[j] * sc;
                                buf[base + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
                            }
                        }
                        g_lane += group_lanes;
                    }
                } else {
                    let ch_q = &row_codes[ch * 64..(ch + 1) * 64];
                    let mut g_lane = 0usize;
                    while g_lane < 32 {
                        let s_idx = (ch * 256 + g_lane * 8) >> group_shift;
                        let sc = f16::from_bits(u16::from_le_bytes([
                            row_scales[s_idx * 2],
                            row_scales[s_idx * 2 + 1],
                        ]))
                        .to_f32();
                        for lane in g_lane..g_lane + group_lanes {
                            let idx = usize::from(ch_q[lane * 2]);
                            let sgn = ch_q[lane * 2 + 1];
                            let c = &cb[idx];
                            let base = lane * 8;
                            for j in 0..8 {
                                let mag = c[j] * sc;
                                buf[base + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
                            }
                        }
                        g_lane += group_lanes;
                    }
                }
                fwht_256_inplace(&mut buf);
                let dst_ch = &mut row_dst[ch * 256..(ch + 1) * 256];
                for j in 0..256 {
                    dst_ch[j] = bf16::from_f32(buf[j]).to_bits();
                }
            }
        };

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min((ce * out_dim).max(1));

    if ce >= n_threads {
        let chunk_e = ce.div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut rem = dst_experts.as_mut_slice();
            let cb_ref = cb_f32.as_slice();
            while !rem.is_empty() {
                let take = chunk_e.min(rem.len());
                let (chunk, next) = rem.split_at_mut(take);
                rem = next;
                scope.spawn(move || {
                    for &mut (sub_e, ref mut exp_dst) in chunk {
                        for r in 0..out_dim {
                            let gr = sub_e * out_dim + r;
                            dequant_row(
                                &codes[gr * row_code_bytes..(gr + 1) * row_code_bytes],
                                &s_bytes[gr * row_scale_bytes..(gr + 1) * row_scale_bytes],
                                &mut exp_dst[r * in_dim..(r + 1) * in_dim],
                                cb_ref,
                            );
                        }
                    }
                });
            }
        });
    } else {
        let mut dst_rows: Vec<(usize, &mut [u16])> = Vec::with_capacity(ce * out_dim);
        for (sub_e, exp_dst) in dst_experts {
            for (r, row_slice) in exp_dst.chunks_exact_mut(in_dim).enumerate() {
                dst_rows.push((sub_e * out_dim + r, row_slice));
            }
        }
        let chunk_r = dst_rows.len().div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut rem = dst_rows.as_mut_slice();
            let cb_ref = cb_f32.as_slice();
            while !rem.is_empty() {
                let take = chunk_r.min(rem.len());
                let (chunk, next) = rem.split_at_mut(take);
                rem = next;
                scope.spawn(move || {
                    for &mut (gr, ref mut row_dst) in chunk {
                        dequant_row(
                            &codes[gr * row_code_bytes..(gr + 1) * row_code_bytes],
                            &s_bytes[gr * row_scale_bytes..(gr + 1) * row_scale_bytes],
                            row_dst,
                            cb_ref,
                        );
                    }
                });
            }
        });
    }

    bf16_out
}

/// Converts a single BF16/FP32 expert slab into contiguous ModelOpt NVFP4 so it can share the
/// exact GPU/CPU AbsVQ encoders.
fn encode_bf16_experts_to_nvfp4(
    data: &[u16],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let packed_k = in_dim / 2;
    let s_cols = in_dim / 16;
    let mut weight = vec![0u8; num_experts * out_dim * packed_k];
    let mut weight_scale = vec![0u8; num_experts * out_dim * s_cols];
    let mut gs2 = vec![1.0_f32; num_experts];

    for (e, gs2_slot) in gs2.iter_mut().enumerate().take(num_experts) {
        let e_base = e * out_dim * in_dim;
        let e_slice = &data[e_base..e_base + out_dim * in_dim];
        let mut amax = 0.0_f32;
        for &b in e_slice {
            amax = amax.max(bf16_bits_to_f32(b).abs());
        }
        let g = (amax / (6.0_f32 * 448.0_f32)).max(1e-12_f32);
        *gs2_slot = g;
        let inv_g = 1.0_f32 / g;

        for r in 0..out_dim {
            let gr = e * out_dim + r;
            let row = &data[gr * in_dim..(gr + 1) * in_dim];
            let q_dst = &mut weight[gr * packed_k..(gr + 1) * packed_k];
            let s_dst = &mut weight_scale[gr * s_cols..(gr + 1) * s_cols];
            for b in 0..s_cols {
                let mut b_amax = 0.0_f32;
                for j in 0..16 {
                    b_amax = b_amax.max(bf16_bits_to_f32(row[b * 16 + j]).abs());
                }
                let s_byte = if b_amax <= 0.0 {
                    0u8
                } else {
                    f32_to_fp8_e4m3((b_amax / 6.0_f32) * inv_g)
                };
                s_dst[b] = s_byte;
                let sc = fp8_e4m3_to_f32(s_byte) * g;
                let inv_sc = if sc > 0.0 { 1.0_f32 / sc } else { 0.0_f32 };
                for j in 0..8 {
                    let lo = nearest_e2m1_code(bf16_bits_to_f32(row[b * 16 + j * 2]) * inv_sc);
                    let hi = nearest_e2m1_code(bf16_bits_to_f32(row[b * 16 + j * 2 + 1]) * inv_sc);
                    q_dst[b * 8 + j] = lo | (hi << 4);
                }
            }
        }
    }
    (weight, weight_scale, gs2)
}

/// Dequantizes a single row `(expert_idx, row_in_expert)` of a [`Dsv41ExpertWeight`] into `out`.
fn dequant_expert_row_to_f32(w: &Dsv41ExpertWeight, expert_idx: usize, r: usize, out: &mut [f32]) {
    let in_dim = w.in_dim();
    let out_dim = w.out_dim();
    let gr = expert_idx * out_dim + r;
    match w {
        Dsv41ExpertWeight::Bf16 { data, .. } => {
            let src = &data[gr * in_dim..(gr + 1) * in_dim];
            for (d, &b) in out.iter_mut().zip(src) {
                *d = bf16_bits_to_f32(b);
            }
        }
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => {
            let q_stride = in_dim / 2;
            let s_stride = in_dim / 16;
            dequant_nvfp4_row(
                &weight[gr * q_stride..(gr + 1) * q_stride],
                &weight_scale[gr * s_stride..(gr + 1) * s_stride],
                weight_scale_2[expert_idx],
                out,
            );
        }
        Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => {
            let q_stride = in_dim / 2;
            let s_stride = in_dim / 32;
            dequant_mxfp4_row(
                &weight[gr * q_stride..(gr + 1) * q_stride],
                &scale[gr * s_stride..(gr + 1) * s_stride],
                out,
            );
        }
        Dsv41ExpertWeight::AbsVq4d256 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let n_chunks = in_dim / 256;
            let q_stride = n_chunks * 96;
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::absvq::dequant_row_absvq4d256(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                ABSVQ_4D256_CB,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::AbsVq4096 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let n_chunks = in_dim / 256;
            let q_stride = n_chunks * 80;
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::absvq::dequant_row_absvq4096(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                ABSVQ_4096_CB,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
    }
}

/// Compact encoded AbsVQ slab returned by [`encode_expert_slab_absvq_on_the_fly`].
struct EncodedAbsVqSlab {
    codes: Vec<u8>,
    scales: Vec<u8>,
    active_list: Option<Vec<usize>>,
}

/// Encodes `w` into compact AbsVQ (`AbsVq4d256`, `AbsVq4096`, `AbsVq8d256`, or `AbsVq8d16`)
/// bytes using Hybrid Hessian LDLQ when `ldlq_ctx` is `Some` or `auto_quant` (GPU on
/// Linux/Windows, CPU fallback otherwise) when `ldlq_ctx` is `None`, compacting to
/// `active_experts` when strictly fewer than `n_experts`.
#[expect(
    clippy::too_many_lines,
    reason = "handles Hybrid LDLQ dispatch, NVFP4/BF16 source conversion, and active-expert compaction"
)]
fn encode_expert_slab_absvq_on_the_fly(
    w: &Dsv41ExpertWeight,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    auto_quant: &AutoAbsVqQuantizer,
    active_experts: Option<&[bool]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
) -> Result<EncodedAbsVqSlab> {
    let n_experts = w.num_experts();
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();
    ensure!(
        in_dim.is_multiple_of(256),
        "in_dim ({in_dim}) must be a multiple of 256 for {target_fmt:?}"
    );

    let active_list: Option<Vec<usize>> = active_experts.and_then(|mask| {
        let list: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(e, &on)| on.then_some(e))
            .collect();
        (list.len() < n_experts).then_some(list)
    });

    if let Some((proj, layer_factors)) = ldlq_ctx {
        let (codes, scales) = encode_expert_weight_hybrid_ldlq(
            w,
            proj,
            target_fmt,
            group_shift,
            layer_factors,
            active_list.as_deref(),
        )?;
        return Ok(EncodedAbsVqSlab {
            codes,
            scales,
            active_list,
        });
    }

    // Convert source slab to NVFP4 view (zero-copy when already NVFP4!).
    let owned_nvfp4;
    let (nv_q, nv_s, nv_g2): (&[u8], &[u8], &[f32]) = match w {
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => (
            weight.as_slice(),
            weight_scale.as_slice(),
            weight_scale_2.as_slice(),
        ),
        Dsv41ExpertWeight::Bf16 { data, .. } => {
            owned_nvfp4 = encode_bf16_experts_to_nvfp4(data, n_experts, out_dim, in_dim);
            (&owned_nvfp4.0, &owned_nvfp4.1, &owned_nvfp4.2)
        }
        other => {
            let mut bf16_all = vec![0u16; n_experts * out_dim * in_dim];
            let mut frow = vec![0.0_f32; in_dim];
            for e in 0..n_experts {
                for r in 0..out_dim {
                    dequant_expert_row_to_f32(other, e, r, &mut frow);
                    let gr = e * out_dim + r;
                    for (dst, &v) in bf16_all[gr * in_dim..(gr + 1) * in_dim]
                        .iter_mut()
                        .zip(&frow)
                    {
                        *dst = bf16::from_f32(v).to_bits();
                    }
                }
            }
            owned_nvfp4 = encode_bf16_experts_to_nvfp4(&bf16_all, n_experts, out_dim, in_dim);
            (&owned_nvfp4.0, &owned_nvfp4.1, &owned_nvfp4.2)
        }
    };

    let (encoded_codes, encoded_scales) = if let Some(ref active) = active_list {
        let ce = active.len();
        if ce == 0 {
            (Vec::new(), Vec::new())
        } else {
            let q_exp = out_dim * (in_dim / 2);
            let s_exp = out_dim * (in_dim / 16);
            let mut sub_q = vec![0u8; ce * q_exp];
            let mut sub_s = vec![0u8; ce * s_exp];
            let mut sub_g2 = vec![1.0_f32; ce];
            for (i, &e) in active.iter().enumerate() {
                sub_q[i * q_exp..(i + 1) * q_exp]
                    .copy_from_slice(&nv_q[e * q_exp..(e + 1) * q_exp]);
                sub_s[i * s_exp..(i + 1) * s_exp]
                    .copy_from_slice(&nv_s[e * s_exp..(e + 1) * s_exp]);
                sub_g2[i] = nv_g2[e];
            }
            auto_quant.quantize_nvfp4_slab(
                target_fmt,
                &sub_q,
                &sub_s,
                &sub_g2,
                ce,
                out_dim,
                in_dim,
                group_shift,
            )?
        }
    } else {
        auto_quant.quantize_nvfp4_slab(
            target_fmt,
            nv_q,
            nv_s,
            nv_g2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
        )?
    };

    Ok(EncodedAbsVqSlab {
        codes: encoded_codes,
        scales: encoded_scales,
        active_list,
    })
}

/// Quantizes one routed-expert slab on-the-fly in memory to `target_fmt` (`group_shift`).
///
/// When `active_experts` is `Some(mask)` and strictly fewer than all experts are active, only
/// experts with `mask[e] == true` are quantized to avoid wasted compute on unrouted experts.
#[expect(
    clippy::too_many_lines,
    reason = "handles Nvfp4/Mxfp4/Bf16 source slabs to AbsVq4d256, AbsVq4096, AbsVq8d256, AbsVq8d16, and Nvfp4 targets with optional Hybrid LDLQ"
)]
fn quantize_expert_slab_on_the_fly(
    w: &Dsv41ExpertWeight,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    auto_quant: &AutoAbsVqQuantizer,
    active_experts: Option<&[bool]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
) -> Result<Dsv41ExpertWeight> {
    let n_experts = w.num_experts();
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();

    // Fast path: already in the exact requested format (when not applying LDLQ).
    if ldlq_ctx.is_none() {
        match (w, target_fmt) {
            (Dsv41ExpertWeight::Nvfp4 { .. }, MoeMatrixFormat::Nvfp4)
            | (Dsv41ExpertWeight::Mxfp4 { .. }, MoeMatrixFormat::Mxfp4) => return Ok(w.clone()),
            (
                Dsv41ExpertWeight::AbsVq4d256 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::AbsVq4d256,
            )
            | (
                Dsv41ExpertWeight::AbsVq4096 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::AbsVq4096,
            ) if *gs == group_shift => return Ok(w.clone()),
            _ => {}
        }
    }

    match target_fmt {
        MoeMatrixFormat::Nvfp4 => {
            if let Dsv41ExpertWeight::Bf16 { data, .. } = w {
                let (weight, weight_scale, weight_scale_2) =
                    encode_bf16_experts_to_nvfp4(data, n_experts, out_dim, in_dim);
                Ok(Dsv41ExpertWeight::Nvfp4 {
                    weight,
                    weight_scale,
                    weight_scale_2,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                })
            } else {
                let mut bf16_all = vec![0u16; n_experts * out_dim * in_dim];
                let mut frow = vec![0.0_f32; in_dim];
                for e in 0..n_experts {
                    for r in 0..out_dim {
                        dequant_expert_row_to_f32(w, e, r, &mut frow);
                        let gr = e * out_dim + r;
                        for (dst, &v) in bf16_all[gr * in_dim..(gr + 1) * in_dim]
                            .iter_mut()
                            .zip(&frow)
                        {
                            *dst = bf16::from_f32(v).to_bits();
                        }
                    }
                }
                let (weight, weight_scale, weight_scale_2) =
                    encode_bf16_experts_to_nvfp4(&bf16_all, n_experts, out_dim, in_dim);
                Ok(Dsv41ExpertWeight::Nvfp4 {
                    weight,
                    weight_scale,
                    weight_scale_2,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                })
            }
        }
        MoeMatrixFormat::AbsVq4d256
        | MoeMatrixFormat::AbsVq4096
        | MoeMatrixFormat::AbsVq8d256
        | MoeMatrixFormat::AbsVq8d16 => {
            ensure!(
                in_dim.is_multiple_of(256),
                "in_dim ({in_dim}) must be a multiple of 256 for {target_fmt:?}"
            );
            // Fast MXFP4 -> AbsVq4d256 path (e.g. DSpark / DFly-2) when not using LDLQ.
            if ldlq_ctx.is_none()
                && let Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } = w
                && target_fmt == MoeMatrixFormat::AbsVq4d256
            {
                let (codes, s_bytes) = quantize_mxfp4_slab_to_absvq4d256(
                    weight,
                    scale,
                    n_experts * out_dim,
                    in_dim,
                    group_shift,
                );
                let scales: Vec<u16> = s_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                return Ok(Dsv41ExpertWeight::AbsVq4d256 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                });
            }

            let EncodedAbsVqSlab {
                codes: encoded_codes,
                scales: encoded_scales,
                active_list,
            } = encode_expert_slab_absvq_on_the_fly(
                w,
                target_fmt,
                group_shift,
                auto_quant,
                active_experts,
                ldlq_ctx,
            )?;

            let row_code_bytes = match target_fmt {
                MoeMatrixFormat::AbsVq4d256 => (in_dim / 256) * 96,
                MoeMatrixFormat::AbsVq4096 => (in_dim / 256) * 80,
                MoeMatrixFormat::AbsVq8d256 => (in_dim / 256) * 64,
                MoeMatrixFormat::AbsVq8d16 => (in_dim / 256) * 48,
                _ => unreachable!(),
            };
            let row_scale_elems = in_dim >> group_shift;

            // AbsVQ-8D-256 / AbsVQ-8D-16: fast zero-alloc parallel dequant of GPU-encoded bytes
            // directly into BF16 expert slots (no runtime 8D-256/8D-16 SwiGLU kernels yet).
            if matches!(
                target_fmt,
                MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::AbsVq8d16
            ) {
                let bf16_out = dequant_absvq8d_slab_to_bf16(
                    &encoded_codes,
                    &encoded_scales,
                    target_fmt == MoeMatrixFormat::AbsVq8d16,
                    n_experts,
                    active_list.as_deref(),
                    out_dim,
                    in_dim,
                    group_shift,
                );
                return Ok(Dsv41ExpertWeight::Bf16 {
                    data: bf16_out,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                });
            }

            let (codes, s_bytes) = if let Some(ref active) = active_list {
                let mut codes_full = vec![0u8; n_experts * out_dim * row_code_bytes];
                let mut scales_full = vec![0u8; n_experts * out_dim * row_scale_elems * 2];
                let code_exp = out_dim * row_code_bytes;
                let out_scale_exp = out_dim * row_scale_elems * 2;
                for (i, &e) in active.iter().enumerate() {
                    codes_full[e * code_exp..(e + 1) * code_exp]
                        .copy_from_slice(&encoded_codes[i * code_exp..(i + 1) * code_exp]);
                    scales_full[e * out_scale_exp..(e + 1) * out_scale_exp].copy_from_slice(
                        &encoded_scales[i * out_scale_exp..(i + 1) * out_scale_exp],
                    );
                }
                (codes_full, scales_full)
            } else {
                (encoded_codes, encoded_scales)
            };

            let scales: Vec<u16> = s_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            if target_fmt == MoeMatrixFormat::AbsVq4d256 {
                Ok(Dsv41ExpertWeight::AbsVq4d256 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                })
            } else {
                Ok(Dsv41ExpertWeight::AbsVq4096 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                })
            }
        }
        MoeMatrixFormat::Mxfp4 => bail!("on-the-fly quantization to MXFP4 is not supported"),
    }
}

/// Computes which routed experts in `lw.ffn` are selected by at least one token in `x_ffn`
/// (`[seq_len * hidden_size]`).
fn detect_active_experts(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    x_ffn: &[f32],
    seq_len: usize,
) -> Vec<bool> {
    let d = cfg.hidden_size;
    let n_exp = lw.ffn.gate_weight.out_dim();
    let (_, topk) = cfg.moe_counts_for_layer(lw.layer_id);
    let top_n = topk.min(n_exp);
    let mut active = vec![false; n_exp];
    let mut scores = vec![0.0_f32; n_exp];
    let inv_t = 1.0 / cfg.gate_temp.max(1e-6);

    for t in 0..seq_len {
        let xt = &x_ffn[t * d..(t + 1) * d];
        lw.ffn.gate_weight.matvec(xt, &mut scores);
        for s in &mut scores {
            *s *= inv_t;
        }
        match cfg.scoring_func {
            Dsv41ScoringFunc::SqrtSoftplus => {
                for s in &mut scores {
                    let sp = if *s > 20.0 {
                        *s
                    } else if *s < -20.0 {
                        s.exp()
                    } else {
                        s.exp().ln_1p()
                    };
                    *s = sp.sqrt();
                }
            }
            Dsv41ScoringFunc::Sigmoid => {
                for s in &mut scores {
                    *s = sigmoid_f32(*s);
                }
            }
            Dsv41ScoringFunc::Softmax => {
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for s in &mut scores {
                    *s /= sum;
                }
            }
        }
        let mut sel: Vec<(usize, f32)> = scores
            .iter()
            .zip(&lw.ffn.gate_bias)
            .enumerate()
            .map(|(i, (&s, &b))| (i, s + b))
            .collect();
        sel.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(exp_id, _) in &sel[..top_n] {
            active[exp_id] = true;
        }
    }
    active
}

// ---------------------------------------------------------------------------
// 1-Layer-at-a-Time Streaming Forward Engine
// ---------------------------------------------------------------------------

/// Pre-computed dense NVFP4 simulated weights shared across all recipes with `dense_nvfp4 == true`
/// at one layer on CPU (zero cloning of routed expert slabs).
struct CpuDenseNvfp4Overrides {
    wq_b: Dsv41LinearWeight,
    wo_a: Dsv41LinearWeight,
    wo_b: Dsv41LinearWeight,
    shared_w1: Dsv41LinearWeight,
    shared_w2: Dsv41LinearWeight,
    shared_w3: Dsv41LinearWeight,
}

impl CpuDenseNvfp4Overrides {
    fn from_layer(lw: &Dsv41LayerWeights) -> Self {
        Self {
            wq_b: simulate_linear_nvfp4(&lw.attn.wq_b),
            wo_a: simulate_linear_nvfp4(&lw.attn.wo_a),
            wo_b: simulate_linear_nvfp4(&lw.attn.wo_b),
            shared_w1: simulate_linear_nvfp4(&lw.ffn.shared_w1),
            shared_w2: simulate_linear_nvfp4(&lw.ffn.shared_w2),
            shared_w3: simulate_linear_nvfp4(&lw.ffn.shared_w3),
        }
    }
}

/// Intermediate per-recipe activation state between CPU pre-MoE and MoE execution.
struct CpuPreMoeState {
    x_in: Vec<f32>,
    next_pre_mix: Vec<f32>,
    ffn_posts: Vec<f32>,
    ffn_combs: Vec<f32>,
    active_mask: Vec<bool>,
}

struct StreamingDsv41Runner {
    seq_len: usize,
    h: Vec<f32>,
    pre_mix: Vec<f32>,
    swa_inv_freq: Vec<f32>,
    compress_inv_freq: Vec<f32>,
    engram_hashes: Option<Vec<Vec<u64>>>,
    active_compress_kv: Vec<f32>,
    active_index_k: Vec<f32>,
    active_topk_idxs: Vec<Vec<usize>>,
    active_candidates: Vec<Vec<bool>>,
}

impl StreamingDsv41Runner {
    fn new(
        cfg: &Dsv41Config,
        embed: &Dsv41LinearWeight,
        tokens: &[u32],
        engram_token_map: Option<&(Vec<i32>, usize)>,
    ) -> Result<Self> {
        let seq_len = tokens.len();
        ensure!(seq_len > 0, "tokens must be non-empty");
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;

        let mut h = vec![0.0_f32; seq_len * hc * d];
        let mut row = vec![0.0_f32; d];
        for (t, &tok) in tokens.iter().enumerate() {
            embed.embed_row(tok as usize, &mut row)?;
            for c in 0..hc {
                h[(t * hc + c) * d..(t * hc + c + 1) * d].copy_from_slice(&row);
            }
        }
        let mut pre_mix = vec![0.0_f32; seq_len * hc];
        for t in 0..seq_len {
            pre_mix[t * hc] = 1.0;
        }

        let swa_inv_freq = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            cfg.rope_theta,
            0,
            1.0,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );
        let compress_inv_freq = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            cfg.compress_rope_theta,
            cfg.rope_scaling.original_max_position_embeddings,
            cfg.rope_scaling.factor,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );

        let engram_hashes = if let Some(layout) = cfg.engram_layout()? {
            let (token_map, compressed_vocab) = engram_token_map
                .ok_or_else(|| anyhow::anyhow!("engram layers configured without token map"))?;
            let mut hash_state = NgramHashState::new(
                layout,
                token_map.clone(),
                *compressed_vocab,
                cfg.engram_pad_token_id,
            )?;
            Some(hash_state.hash_tokens(tokens, 0, None)?)
        } else {
            None
        };

        Ok(Self {
            seq_len,
            h,
            pre_mix,
            swa_inv_freq,
            compress_inv_freq,
            engram_hashes,
            active_compress_kv: Vec::new(),
            active_index_k: Vec::new(),
            active_topk_idxs: vec![Vec::new(); seq_len],
            active_candidates: vec![Vec::new(); seq_len],
        })
    }

    /// Executes one backbone layer `lw` across all `seq_len` tokens with optional on-the-fly
    /// quantization (including Hybrid Hessian LDLQ), updating `self.h`, `self.pre_mix`, and
    /// active shared KV/indexer state.
    fn run_layer(
        &mut self,
        cfg: &Dsv41Config,
        lw: &mut Dsv41LayerWeights,
        quant_override: Option<&Dsv41EvalQuantOverride>,
        auto_quant: &AutoAbsVqQuantizer,
        ldlq_cfg: &Dsv41LdlqConfig,
    ) -> Result<()> {
        let layer_id = lw.layer_id;
        if quant_override.is_some_and(Dsv41EvalQuantOverride::dense_nvfp4) {
            lw.attn.wq_b = simulate_linear_nvfp4(&lw.attn.wq_b);
            lw.attn.wo_a = simulate_linear_nvfp4(&lw.attn.wo_a);
            lw.attn.wo_b = simulate_linear_nvfp4(&lw.attn.wo_b);
            lw.ffn.shared_w1 = simulate_linear_nvfp4(&lw.ffn.shared_w1);
            lw.ffn.shared_w2 = simulate_linear_nvfp4(&lw.ffn.shared_w2);
            lw.ffn.shared_w3 = simulate_linear_nvfp4(&lw.ffn.shared_w3);
        }
        let pre = self.run_layer_pre_moe(cfg, lw, None)?;
        if let Some(ov) = quant_override
            && let Some((w1_f, w3_f, w2_f, gs)) =
                ov.layer_moe_formats(layer_id, cfg.num_hidden_layers)
        {
            let use_ldlq = ldlq_cfg.enabled || ov.uses_ldlq();
            let needs_ldlq = use_ldlq
                && [w1_f, w3_f, w2_f].iter().any(|&f| {
                    matches!(
                        f,
                        MoeMatrixFormat::AbsVq4d256
                            | MoeMatrixFormat::AbsVq4096
                            | MoeMatrixFormat::AbsVq8d256
                            | MoeMatrixFormat::AbsVq8d16
                    )
                });
            let ldlq_factors = if needs_ldlq {
                let cal_len = self.seq_len.min(ldlq_cfg.cal_tokens.max(1));
                Some(collect_layer_ldlq_factors(
                    cfg,
                    lw,
                    &pre.x_in[..cal_len * cfg.hidden_size],
                    cal_len,
                    ldlq_cfg.damp,
                    ldlq_cfg.min_expert_tokens,
                    Some(&pre.active_mask),
                ))
            } else {
                None
            };
            lw.ffn.experts_w1 = quantize_expert_slab_on_the_fly(
                &lw.ffn.experts_w1,
                w1_f,
                gs,
                auto_quant,
                Some(&pre.active_mask),
                ldlq_factors.as_ref().map(|f| (LdlqExpertProj::W1, f)),
            )?;
            lw.ffn.experts_w3 = quantize_expert_slab_on_the_fly(
                &lw.ffn.experts_w3,
                w3_f,
                gs,
                auto_quant,
                Some(&pre.active_mask),
                ldlq_factors.as_ref().map(|f| (LdlqExpertProj::W3, f)),
            )?;
            lw.ffn.experts_w2 = quantize_expert_slab_on_the_fly(
                &lw.ffn.experts_w2,
                w2_f,
                gs,
                auto_quant,
                Some(&pre.active_mask),
                ldlq_factors.as_ref().map(|f| (LdlqExpertProj::W2, f)),
            )?;
        }
        self.run_layer_moe(cfg, &lw.ffn, layer_id, pre);
        Ok(())
    }

    /// Runs Engram + Attention + Post-Attn + FFN pre-norm + router active-expert detection on CPU
    /// without mutating `lw` (reusable across multiple recipes at layer `l`).
    #[expect(
        clippy::too_many_lines,
        reason = "implements exact 1-layer DeepSeek-V4.1 streaming pre-MoE forward (Engram + mHC + SWA/Compressor/Indexer + grouped Wo + FFN pre-norm) matching Dsv41CpuEngine"
    )]
    fn run_layer_pre_moe(
        &mut self,
        cfg: &Dsv41Config,
        lw: &Dsv41LayerWeights,
        dense_ov: Option<&CpuDenseNvfp4Overrides>,
    ) -> Result<CpuPreMoeState> {
        let layer_id = lw.layer_id;
        let seq_len = self.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr_dim = cfg.q_lora_rank;
        let win = cfg.sliding_window;
        let scale = 1.0 / (hd as f32).sqrt();
        let query_b_w = dense_ov.map_or(&lw.attn.wq_b, |o| &o.wq_b);
        let o_proj_first = dense_ov.map_or(&lw.attn.wo_a, |o| &o.wo_a);
        let o_proj_second = dense_ov.map_or(&lw.attn.wo_b, |o| &o.wo_b);

        // 1. Engram (exact match to Dsv41CpuEngine).
        if let Some(ref eng) = lw.engram {
            let hashes = self
                .engram_hashes
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer_id}: missing engram hashes"))?
                [eng.layer_hash_index]
                .as_slice();
            let n_cols = hashes.len() / seq_len;
            let e_hd = cfg.engram_head_dim;
            let mut rows_f32 = vec![0.0_f32; hashes.len() * e_hd];
            eng.table.fetch_rows_f32(hashes, &mut rows_f32)?;
            let mut kv_out = vec![0.0_f32; (hc + 1) * d];
            let inv_sqrt_d = 1.0 / (d as f32).sqrt();
            for t in 0..seq_len {
                let emb_slice = &rows_f32[t * n_cols * e_hd..(t + 1) * n_cols * e_hd];
                eng.wkv.matvec(emb_slice, &mut kv_out);
                let value = &kv_out[hc * d..(hc + 1) * d];
                for c in 0..hc {
                    let key_c = &kv_out[c * d..(c + 1) * d];
                    let h_c = &mut self.h[(t * hc + c) * d..(t * hc + c + 1) * d];
                    let qw = &eng.q_weight[c * d..(c + 1) * d];
                    let kw = &eng.k_weight[c * d..(c + 1) * d];
                    let mut h_ss = 0.0_f32;
                    let mut k_ss = 0.0_f32;
                    let mut dot = 0.0_f32;
                    for j in 0..d {
                        h_ss = h_c[j].mul_add(h_c[j], h_ss);
                        k_ss = key_c[j].mul_add(key_c[j], k_ss);
                        dot += h_c[j] * (qw[j] * kw[j]) * key_c[j];
                    }
                    let rstd = (h_ss / (d as f32) + cfg.rms_norm_eps).sqrt().recip()
                        * (k_ss / (d as f32) + cfg.rms_norm_eps).sqrt().recip();
                    let scaled = dot * rstd * inv_sqrt_d;
                    let gate = sigmoid_f32(scaled.abs().max(1e-6).sqrt().copysign(scaled));
                    for j in 0..d {
                        h_c[j] += gate * value[j];
                    }
                }
            }
        }

        // 2. Attention pre-projections (parallel over tokens t).
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_src = cfg.is_kv_source(layer_id);
        let is_idx_src = cfg.is_index_source(layer_id);
        let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
        let uses_cands = cfg
            .candidate_source_layer_id
            .is_some_and(|src| src < layer_id);
        let inv_freq: &[f32] = if ratio > 0 {
            &self.compress_inv_freq
        } else {
            &self.swa_inv_freq
        };

        let mut attn_pres = vec![0.0_f32; seq_len * hc];
        let mut attn_posts = vec![0.0_f32; seq_len * hc];
        let mut attn_combs = vec![0.0_f32; seq_len * hc * hc];
        let mut x_in = vec![0.0_f32; seq_len * d];
        let mut q_lora_all = vec![0.0_f32; seq_len * qr_dim];
        let mut query_all = vec![0.0_f32; seq_len * nh * hd];
        let mut swa_kv_all = vec![0.0_f32; seq_len * hd];

        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(seq_len.max(1));
        let chunk_t = seq_len.div_ceil(n_threads);

        {
            let h_ref = &self.h;
            let pre_mix_ref = &self.pre_mix;
            let lw_ref = lw;
            std::thread::scope(|scope| {
                let mut pre_rem = attn_pres.as_mut_slice();
                let mut post_rem = attn_posts.as_mut_slice();
                let mut comb_rem = attn_combs.as_mut_slice();
                let mut xin_rem = x_in.as_mut_slice();
                let mut q_lora_rem = q_lora_all.as_mut_slice();
                let mut query_rem = query_all.as_mut_slice();
                let mut kv_rem = swa_kv_all.as_mut_slice();
                let mut t0 = 0usize;
                while t0 < seq_len {
                    let take = chunk_t.min(seq_len - t0);
                    let (pre_chunk, pre_next) = pre_rem.split_at_mut(take * hc);
                    let (post_chunk, post_next) = post_rem.split_at_mut(take * hc);
                    let (comb_chunk, comb_next) = comb_rem.split_at_mut(take * hc * hc);
                    let (xin_chunk, xin_next) = xin_rem.split_at_mut(take * d);
                    let (q_lora_chunk, q_lora_next) = q_lora_rem.split_at_mut(take * qr_dim);
                    let (query_chunk, query_next) = query_rem.split_at_mut(take * nh * hd);
                    let (kv_chunk, kv_next) = kv_rem.split_at_mut(take * hd);
                    pre_rem = pre_next;
                    post_rem = post_next;
                    comb_rem = comb_next;
                    xin_rem = xin_next;
                    q_lora_rem = q_lora_next;
                    query_rem = query_next;
                    kv_rem = kv_next;
                    let start_t = t0;
                    t0 += take;
                    scope.spawn(move || {
                        let mut norm_tmp = vec![0.0_f32; d];
                        let mut qr_raw = vec![0.0_f32; qr_dim];
                        let mut wkv_raw = vec![0.0_f32; hd];
                        for lt in 0..take {
                            let pos = start_t + lt;
                            let ht = &h_ref[pos * hc * d..(pos + 1) * hc * d];
                            let (ap, apo, ac) = hc_mixes(
                                ht,
                                hc,
                                &lw_ref.hc_attn,
                                cfg.hc_sinkhorn_iters,
                                cfg.hc_eps,
                                cfg.rms_norm_eps,
                            );
                            pre_chunk[lt * hc..(lt + 1) * hc].copy_from_slice(&ap);
                            post_chunk[lt * hc..(lt + 1) * hc].copy_from_slice(&apo);
                            comb_chunk[lt * hc * hc..(lt + 1) * hc * hc].copy_from_slice(&ac);

                            hc_pre(
                                ht,
                                &pre_mix_ref[pos * hc..(pos + 1) * hc],
                                hc,
                                d,
                                &mut norm_tmp,
                            );
                            let xt = &mut xin_chunk[lt * d..(lt + 1) * d];
                            rms_norm_f32(&norm_tmp, &lw_ref.attn_norm, cfg.rms_norm_eps, xt);

                            lw_ref.attn.wq_a.matvec(xt, &mut qr_raw);
                            let qrt = &mut q_lora_chunk[lt * qr_dim..(lt + 1) * qr_dim];
                            rms_norm_f32(&qr_raw, &lw_ref.attn.q_norm, cfg.rms_norm_eps, qrt);
                            let qt = &mut query_chunk[lt * nh * hd..(lt + 1) * nh * hd];
                            query_b_w.matvec(qrt, qt);
                            for head_i in 0..nh {
                                apply_rope_inplace(
                                    &mut qt[head_i * hd..(head_i + 1) * hd],
                                    inv_freq,
                                    pos,
                                    false,
                                );
                            }

                            lw_ref.attn.wkv.matvec(xt, &mut wkv_raw);
                            let kvt = &mut kv_chunk[lt * hd..(lt + 1) * hd];
                            rms_norm_f32(&wkv_raw, &lw_ref.attn.kv_norm, cfg.rms_norm_eps, kvt);
                            apply_rope_inplace(kvt, inv_freq, pos, false);
                        }
                    });
                }
            });
        }

        // 3. Build shared compressed KV & Indexer K when `is_kv_src`, then compute topk_idxs when `is_idx_src`.
        if ratio > 0 {
            if is_kv_src {
                let comp = lw.attn.compressor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                })?;
                let indexer_k = if is_idx_src {
                    lw.attn.indexer.as_ref().filter(|ix| ix.owns_k)
                } else {
                    None
                };
                self.active_compress_kv.clear();
                self.active_index_k.clear();

                let mut comp_kv_state = if ratio > 1 {
                    vec![0.0_f32; ratio * hd]
                } else {
                    Vec::new()
                };
                let mut comp_score_state = if ratio > 1 {
                    vec![f32::NEG_INFINITY; ratio * hd]
                } else {
                    Vec::new()
                };

                for t in 0..seq_len {
                    let xt = &x_in[t * d..(t + 1) * d];
                    let mut pre_rope_latent: Option<Vec<f32>> = None;
                    if ratio == 1 {
                        let mut raw = vec![0.0_f32; hd];
                        let mut normed = vec![0.0_f32; hd];
                        comp.wkv.matvec(xt, &mut raw);
                        rms_norm_f32(&raw, &comp.norm, cfg.rms_norm_eps, &mut normed);
                        pre_rope_latent = Some(normed);
                    } else {
                        let wgate = comp
                            .wgate
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                        let mut kv_t = vec![0.0_f32; hd];
                        let mut sc_t = vec![0.0_f32; hd];
                        comp.wkv.matvec(xt, &mut kv_t);
                        wgate.matvec(xt, &mut sc_t);
                        let c_slot = t % ratio;
                        comp_kv_state[c_slot * hd..(c_slot + 1) * hd].copy_from_slice(&kv_t);
                        comp_score_state[c_slot * hd..(c_slot + 1) * hd].copy_from_slice(&sc_t);
                        if (t + 1).is_multiple_of(ratio) {
                            let mut pooled = vec![0.0_f32; hd];
                            for j in 0..hd {
                                let mut m = f32::NEG_INFINITY;
                                for s in 0..ratio {
                                    m = m.max(comp_score_state[s * hd + j]);
                                }
                                let mut sum = 0.0_f32;
                                let mut val = 0.0_f32;
                                for s in 0..ratio {
                                    let e = (comp_score_state[s * hd + j] - m).exp();
                                    sum += e;
                                    val += e * comp_kv_state[s * hd + j];
                                }
                                pooled[j] = val / sum;
                            }
                            let mut normed = vec![0.0_f32; hd];
                            rms_norm_f32(&pooled, &comp.norm, cfg.rms_norm_eps, &mut normed);
                            pre_rope_latent = Some(normed);
                        }
                    }

                    if let Some(mut latent) = pre_rope_latent {
                        if let Some(ix) = indexer_k {
                            let idx_hd = cfg.index_head_dim;
                            let wk = ix.wk.as_ref().expect("indexer owns wk");
                            let kn = ix.k_norm.as_ref().expect("indexer owns k_norm");
                            let mut k_raw = vec![0.0_f32; idx_hd];
                            let mut k_vec = vec![0.0_f32; idx_hd];
                            wk.matvec(&latent, &mut k_raw);
                            rms_norm_f32(&k_raw, kn, cfg.rms_norm_eps, &mut k_vec);
                            apply_rope_inplace(&mut k_vec, inv_freq, t + 1 - ratio, false);
                            self.active_index_k.extend_from_slice(&k_vec);
                        }
                        apply_rope_inplace(&mut latent, inv_freq, t + 1 - ratio, false);
                        self.active_compress_kv.extend_from_slice(&latent);
                    }
                }
            }

            if is_idx_src {
                let indexer = lw.attn.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("index source layer {layer_id} missing indexer")
                })?;
                let idx_hd = cfg.index_head_dim;
                let idx_nh = cfg.index_n_heads;
                let w_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                let index_k_ref = &self.active_index_k;
                let x_in_ref = &x_in;
                let qr_all_ref = &q_lora_all;
                let cands_read = &self.active_candidates;

                let mut new_topks = vec![Vec::new(); seq_len];
                let mut new_cands = if is_cand_src {
                    vec![Vec::new(); seq_len]
                } else {
                    Vec::new()
                };

                std::thread::scope(|scope| {
                    let mut tk_rem = new_topks.as_mut_slice();
                    let mut cd_rem = new_cands.as_mut_slice();
                    let mut t0 = 0usize;
                    while t0 < seq_len {
                        let take = chunk_t.min(seq_len - t0);
                        let (tk_c, tk_n) = tk_rem.split_at_mut(take);
                        tk_rem = tk_n;
                        let cd_c = if is_cand_src {
                            let (c, n) = cd_rem.split_at_mut(take);
                            cd_rem = n;
                            Some(c)
                        } else {
                            None
                        };
                        let start_t = t0;
                        t0 += take;
                        scope.spawn(move || {
                            let mut iq = vec![0.0_f32; idx_nh * idx_hd];
                            let mut iw = vec![0.0_f32; idx_nh];
                            let mut cd_c = cd_c;
                            for lt in 0..take {
                                let pos = start_t + lt;
                                let comp_len = (pos + 1) / ratio;
                                if comp_len == 0 {
                                    continue;
                                }
                                let qrt = &qr_all_ref[pos * qr_dim..(pos + 1) * qr_dim];
                                let xt = &x_in_ref[pos * d..(pos + 1) * d];
                                indexer.wq_b.matvec(qrt, &mut iq);
                                for head_i in 0..idx_nh {
                                    apply_rope_inplace(
                                        &mut iq[head_i * idx_hd..(head_i + 1) * idx_hd],
                                        inv_freq,
                                        pos,
                                        false,
                                    );
                                }
                                indexer.weights_proj.matvec(xt, &mut iw);
                                for w in &mut iw {
                                    *w *= w_scale;
                                }
                                let mut scores = vec![0.0_f32; comp_len];
                                for j in 0..comp_len {
                                    let kj = &index_k_ref[j * idx_hd..(j + 1) * idx_hd];
                                    let mut s = 0.0_f32;
                                    for head_i in 0..idx_nh {
                                        let qh = &iq[head_i * idx_hd..(head_i + 1) * idx_hd];
                                        let mut dot = 0.0_f32;
                                        for (&qv, &kv) in qh.iter().zip(kj) {
                                            dot = qv.mul_add(kv, dot);
                                        }
                                        if dot > 0.0 {
                                            s = dot.mul_add(iw[head_i], s);
                                        }
                                    }
                                    scores[j] = s;
                                }
                                if let Some(ref mut cands_slice) = cd_c {
                                    cands_slice[lt] = select_candidate_blocks(
                                        &scores,
                                        comp_len,
                                        cfg.candidate_topk_blocks,
                                        cfg.candidate_block_size,
                                    );
                                } else if uses_cands {
                                    let cands = &cands_read[pos];
                                    for (j, sc) in scores.iter_mut().enumerate().take(comp_len) {
                                        if !cands.get(j).copied().unwrap_or(false) {
                                            *sc = f32::NEG_INFINITY;
                                        }
                                    }
                                }
                                let mut ranked: Vec<(usize, f32)> = scores
                                    .iter()
                                    .copied()
                                    .enumerate()
                                    .filter(|&(_, s)| s.is_finite())
                                    .collect();
                                ranked.sort_by(|a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                let keep = cfg.index_topk.min(ranked.len());
                                let mut picks: Vec<usize> =
                                    ranked[..keep].iter().map(|&(idx, _)| idx).collect();
                                picks.sort_unstable();
                                tk_c[lt] = picks;
                            }
                        });
                    }
                });
                self.active_topk_idxs = new_topks;
                if is_cand_src {
                    self.active_candidates = new_cands;
                }
            }
        }

        // 4. Sparse attention + inverse RoPE + grouped wo_a/wo_b + hc_post (parallel over tokens).
        let mut h_next = vec![0.0_f32; seq_len * hc * d];
        {
            let h_ref = &self.h;
            let q_ref = &query_all;
            let swa_ref = &swa_kv_all;
            let comp_ref = &self.active_compress_kv;
            let topk_ref = &self.active_topk_idxs;
            let apo_ref = &attn_posts;
            let ac_ref = &attn_combs;
            let lw_ref = lw;

            std::thread::scope(|scope| {
                let mut hn_rem = h_next.as_mut_slice();
                let mut t0 = 0usize;
                while t0 < seq_len {
                    let take = chunk_t.min(seq_len - t0);
                    let (hn_c, hn_n) = hn_rem.split_at_mut(take * hc * d);
                    hn_rem = hn_n;
                    let start_t = t0;
                    t0 += take;
                    scope.spawn(move || {
                        let mut attn_o = vec![0.0_f32; nh * hd];
                        let mut sub_out = vec![0.0_f32; d];
                        for lt in 0..take {
                            let pos = start_t + lt;
                            let win_valid = (pos + 1).min(win);
                            let comp_picks: &[usize] = if ratio > 0 { &topk_ref[pos] } else { &[] };
                            let mut key_slices: Vec<&[f32]> =
                                Vec::with_capacity(win_valid + comp_picks.len());
                            // Match Dsv41CpuEngine's exact ring-buffer slot order 0..win_valid!
                            for s in 0..win_valid {
                                let src_pos = if pos < win {
                                    s
                                } else {
                                    // Most recent position <= pos with (p % win) == s.
                                    let rem = pos % win;
                                    if s <= rem {
                                        pos - (rem - s)
                                    } else {
                                        pos - (win - (s - rem))
                                    }
                                };
                                key_slices.push(&swa_ref[src_pos * hd..(src_pos + 1) * hd]);
                            }
                            for &c_idx in comp_picks {
                                key_slices.push(&comp_ref[c_idx * hd..(c_idx + 1) * hd]);
                            }
                            sparse_attn_single_token(
                                &q_ref[pos * nh * hd..(pos + 1) * nh * hd],
                                nh,
                                hd,
                                &key_slices,
                                &lw_ref.attn.attn_sink,
                                scale,
                                &mut attn_o,
                            );
                            grouped_wo_a_wo_b(
                                &mut attn_o,
                                nh,
                                hd,
                                inv_freq,
                                pos,
                                cfg.o_groups,
                                cfg.o_lora_rank,
                                o_proj_first,
                                o_proj_second,
                                &mut sub_out,
                            );
                            hc_post(
                                &sub_out,
                                &h_ref[pos * hc * d..(pos + 1) * hc * d],
                                &apo_ref[pos * hc..(pos + 1) * hc],
                                &ac_ref[pos * hc * hc..(pos + 1) * hc * hc],
                                hc,
                                d,
                                &mut hn_c[lt * hc * d..(lt + 1) * hc * d],
                            );
                        }
                    });
                }
            });
        }
        std::mem::swap(&mut self.h, &mut h_next);

        // 5. FFN/MoE pre-norm + router detection -> optional on-the-fly MoE quantization -> parallel MoE!
        let mut next_pre_mix = vec![0.0_f32; seq_len * hc];
        let mut ffn_posts = vec![0.0_f32; seq_len * hc];
        let mut ffn_combs = vec![0.0_f32; seq_len * hc * hc];
        let mut norm_tmp = vec![0.0_f32; d];
        for t in 0..seq_len {
            let ht = &self.h[t * hc * d..(t + 1) * hc * d];
            let (fp, fpo, fc) = hc_mixes(
                ht,
                hc,
                &lw.hc_ffn,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            );
            next_pre_mix[t * hc..(t + 1) * hc].copy_from_slice(&fp);
            ffn_posts[t * hc..(t + 1) * hc].copy_from_slice(&fpo);
            ffn_combs[t * hc * hc..(t + 1) * hc * hc].copy_from_slice(&fc);
            hc_pre(ht, &attn_pres[t * hc..(t + 1) * hc], hc, d, &mut norm_tmp);
            rms_norm_f32(
                &norm_tmp,
                &lw.ffn_norm,
                cfg.rms_norm_eps,
                &mut x_in[t * d..(t + 1) * d],
            );
        }

        let active_mask = detect_active_experts(cfg, lw, &x_in, seq_len);
        Ok(CpuPreMoeState {
            x_in,
            next_pre_mix,
            ffn_posts,
            ffn_combs,
            active_mask,
        })
    }

    /// Runs parallel CPU MoE + FFN residual `hc_post` consuming `pre` from [`Self::run_layer_pre_moe`].
    fn run_layer_moe(
        &mut self,
        cfg: &Dsv41Config,
        ffn: &Dsv41MoeWeights,
        layer_id: usize,
        pre: CpuPreMoeState,
    ) {
        let seq_len = self.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let (_, topk_exp) = cfg.moe_counts_for_layer(layer_id);
        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(seq_len.max(1));
        let chunk_t = seq_len.div_ceil(n_threads);
        let mut h_next = vec![0.0_f32; seq_len * hc * d];
        {
            let h_ref = &self.h;
            let x_ref = &pre.x_in;
            let fpo_ref = &pre.ffn_posts;
            let fc_ref = &pre.ffn_combs;
            std::thread::scope(|scope| {
                let mut hn_rem = h_next.as_mut_slice();
                let mut t0 = 0usize;
                while t0 < seq_len {
                    let take = chunk_t.min(seq_len - t0);
                    let (hn_c, hn_n) = hn_rem.split_at_mut(take * hc * d);
                    hn_rem = hn_n;
                    let start_t = t0;
                    t0 += take;
                    scope.spawn(move || {
                        let mut sub_out = vec![0.0_f32; d];
                        for lt in 0..take {
                            let pos = start_t + lt;
                            moe_forward_token(
                                &x_ref[pos * d..(pos + 1) * d],
                                ffn,
                                topk_exp,
                                cfg.scoring_func,
                                cfg.gate_temp,
                                cfg.norm_topk_prob,
                                cfg.routed_scaling_factor,
                                cfg.swiglu_limit,
                                &mut sub_out,
                            );
                            hc_post(
                                &sub_out,
                                &h_ref[pos * hc * d..(pos + 1) * hc * d],
                                &fpo_ref[pos * hc..(pos + 1) * hc],
                                &fc_ref[pos * hc * hc..(pos + 1) * hc * hc],
                                hc,
                                d,
                                &mut hn_c[lt * hc * d..(lt + 1) * hc * d],
                            );
                        }
                    });
                }
            });
        }
        std::mem::swap(&mut self.h, &mut h_next);
        self.pre_mix = pre.next_pre_mix;
    }

    fn finish_logits(
        &self,
        cfg: &Dsv41Config,
        norm_w: &[f32],
        head_w: &Dsv41LinearWeight,
    ) -> Vec<f32> {
        let seq_len = self.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let vocab = cfg.vocab_size;
        let mut logits = vec![0.0_f32; seq_len * vocab];

        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(seq_len.max(1));
        let chunk_t = seq_len.div_ceil(n_threads);
        let h_ref = &self.h;
        let pm_ref = &self.pre_mix;

        std::thread::scope(|scope| {
            let mut l_rem = logits.as_mut_slice();
            let mut t0 = 0usize;
            while t0 < seq_len {
                let take = chunk_t.min(seq_len - t0);
                let (l_c, l_n) = l_rem.split_at_mut(take * vocab);
                l_rem = l_n;
                let start_t = t0;
                t0 += take;
                scope.spawn(move || {
                    let mut collapsed = vec![0.0_f32; d];
                    let mut normed = vec![0.0_f32; d];
                    for lt in 0..take {
                        let pos = start_t + lt;
                        hc_pre(
                            &h_ref[pos * hc * d..(pos + 1) * hc * d],
                            &pm_ref[pos * hc..(pos + 1) * hc],
                            hc,
                            d,
                            &mut collapsed,
                        );
                        rms_norm_f32(&collapsed, norm_w, cfg.rms_norm_eps, &mut normed);
                        head_w.matvec(&normed, &mut l_c[lt * vocab..(lt + 1) * vocab]);
                    }
                });
            }
        });
        logits
    }
}

// ---------------------------------------------------------------------------
// Reusable 1-Layer Calibration Activation Streamer (for `siphon pack --ldlq`)
// ---------------------------------------------------------------------------

/// Streams calibration tokens 1 layer at a time through a DeepSeek-V4.1 checkpoint directory
/// (`< 15 GiB` peak host RAM) and collects Hybrid Hessian LDLQ factors (`H_ffn` + per-expert
/// Block-256 `H_w2`) for each requested decoder layer.
pub(crate) struct Dsv41CalibStreamer {
    cfg: Dsv41Config,
    manifest: Option<Dsv41QuantManifest>,
    reader: SafetensorsShardIndex,
    engram_layers: Vec<usize>,
    engram_store: Option<Arc<EngramDiskStore>>,
    runner: StreamingDsv41Runner,
    next_layer: usize,
}

impl Dsv41CalibStreamer {
    /// Opens `model_dir` and embeds `cal_tokens` (dropping `embed` immediately).
    pub(crate) fn open(
        model_dir: &Path,
        cal_tokens: &[u32],
        engram_cache_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            !cal_tokens.is_empty(),
            "calibration token slice must be non-empty"
        );
        let cfg = Dsv41Config::from_dir(model_dir)?;
        let manifest = Dsv41QuantManifest::load_optional(model_dir)?;
        let mut reader = SafetensorsShardIndex::open(model_dir)?;
        let engram_layers = cfg.engram_layer_ids.clone();
        let engram_store = if engram_layers.is_empty() {
            None
        } else {
            Some(Arc::new(EngramDiskStore::open_from_dir(
                model_dir,
                &engram_layers,
                engram_cache_bytes,
            )?))
        };
        let engram_token_map = if engram_layers.is_empty() {
            None
        } else {
            Some(load_or_build_compressed_token_map(model_dir)?)
        };
        let runner = {
            let embed = reader.load_linear("embed")?;
            StreamingDsv41Runner::new(&cfg, &embed, cal_tokens, engram_token_map.as_ref())?
        };
        Ok(Self {
            cfg,
            manifest,
            reader,
            engram_layers,
            engram_store,
            runner,
            next_layer: 0,
        })
    }

    /// Streams any skipped layers `self.next_layer..layer_id`, then collects Hybrid Hessian LDLQ
    /// factors at `layer_id` and advances the hidden state through `layer_id`.
    pub(crate) fn collect_layer_factors(
        &mut self,
        layer_id: usize,
        damp: f32,
        min_expert_tokens: usize,
    ) -> Result<LayerLdlqFactors> {
        ensure!(
            layer_id >= self.next_layer && layer_id < self.cfg.num_hidden_layers,
            "Dsv41CalibStreamer cannot step backwards to layer {layer_id} (at {})",
            self.next_layer
        );
        while self.next_layer < layer_id {
            let l = self.next_layer;
            let lw = self.reader.load_single_layer(
                l,
                &self.cfg,
                self.manifest.as_ref(),
                self.engram_store.as_ref(),
                &self.engram_layers,
            )?;
            let pre = self.runner.run_layer_pre_moe(&self.cfg, &lw, None)?;
            self.runner.run_layer_moe(&self.cfg, &lw.ffn, l, pre);
            drop(lw);
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                let keep =
                    self.reader
                        .shard_paths_needed_after(l + 1, self.cfg.num_hidden_layers, false);
                self.reader.evict_shard_files_not_in(&keep);
            }
            self.next_layer += 1;
        }

        let lw = self.reader.load_single_layer(
            layer_id,
            &self.cfg,
            self.manifest.as_ref(),
            self.engram_store.as_ref(),
            &self.engram_layers,
        )?;
        let pre = self.runner.run_layer_pre_moe(&self.cfg, &lw, None)?;
        let factors = collect_layer_ldlq_factors(
            &self.cfg,
            &lw,
            &pre.x_in,
            self.runner.seq_len,
            damp,
            min_expert_tokens,
            None,
        );
        self.runner.run_layer_moe(&self.cfg, &lw.ffn, layer_id, pre);
        drop(lw);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let keep = self.reader.shard_paths_needed_after(
                layer_id + 1,
                self.cfg.num_hidden_layers,
                false,
            );
            self.reader.evict_shard_files_not_in(&keep);
        }
        self.next_layer = layer_id + 1;
        Ok(factors)
    }
}

// ---------------------------------------------------------------------------
// Public Streaming Evaluator API
// ---------------------------------------------------------------------------

/// Configuration for [`eval_dsv41_streaming`] / [`eval_dsv41_streaming_cpu`] /
/// `eval_dsv41_streaming_gpu`.
#[derive(Debug, Clone)]
pub struct Dsv41StreamingEvalConfig {
    /// Raw NVFP4 or packed DeepSeek-V4.1 checkpoint directory.
    pub model_dir: PathBuf,
    /// Optional on-the-fly quantization override (`None` = exact checkpoint reference).
    pub quant_override: Option<Dsv41EvalQuantOverride>,
    /// Optional compact reference logits file (`~1 MB` for 512 tokens):
    /// - When `quant_override.is_none()`: writes reference logits to this path.
    /// - When `quant_override.is_some()`: reads reference logits from this path to compute exact
    ///   `KL(P_ref || P_quant)`, `ΔPPL`, `Top-1 %`, and `Top-5 %`.
    pub ref_logits_path: Option<PathBuf>,
    /// LRU byte budget for disk-offloaded Engram tables (default `64 MiB`).
    pub engram_cache_bytes: usize,
    /// Whether to use CUDA 1-layer GPU forward on Linux/Windows when available (default `true`).
    pub use_gpu_forward: bool,
    /// Whether to use CUDA GPU AbsVQ quantizer on Linux/Windows when available (default `true`).
    pub use_gpu_quant: bool,
    /// Hybrid Hessian LDLQ configuration (default disabled for backward compatibility).
    pub ldlq: Dsv41LdlqConfig,
    /// Emit per-layer timing/progress logs to stderr.
    pub verbose: bool,
}

impl Dsv41StreamingEvalConfig {
    /// Creates a streaming evaluation config for `model_dir` with sensible defaults.
    #[must_use]
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            quant_override: None,
            ref_logits_path: None,
            engram_cache_bytes: 64 * 1024 * 1024,
            use_gpu_forward: true,
            use_gpu_quant: true,
            ldlq: Dsv41LdlqConfig::default(),
            verbose: true,
        }
    }
}

/// Configuration for single-pass multi-recipe streaming evaluation
/// ([`eval_dsv41_multi_recipe_streaming`]).
#[derive(Debug, Clone)]
pub struct Dsv41MultiRecipeEvalConfig {
    /// Raw NVFP4 or packed DeepSeek-V4.1 checkpoint directory.
    pub model_dir: PathBuf,
    /// Ordered list of recipes to evaluate in ONE NVMe read pass (`None` = untouched raw/reference).
    pub recipes: Vec<Option<Dsv41EvalQuantOverride>>,
    /// Optional compact reference logits file (`~1 MB`): written if any recipe is `None` (raw/ref),
    /// otherwise loaded if present on disk to compute `KL(P_ref || P_quant)`, `ΔPPL`, `Top-1 %`,
    /// and `Top-5 %`.
    pub ref_logits_path: Option<PathBuf>,
    /// LRU byte budget for disk-offloaded Engram tables (default `64 MiB`).
    pub engram_cache_bytes: usize,
    /// Whether to use CUDA 1-layer GPU forward on Linux/Windows when available (default `true`).
    pub use_gpu_forward: bool,
    /// Whether to use CUDA GPU AbsVQ quantizer on Linux/Windows when available (default `true`).
    pub use_gpu_quant: bool,
    /// Hybrid Hessian LDLQ configuration (default disabled for backward compatibility; when
    /// `ldlq.enabled == true`, applies Hybrid LDLQ to every quantized recipe in the sweep;
    /// individual `+ldlq` recipes always use `ldlq.damp` / `ldlq.cal_tokens`).
    pub ldlq: Dsv41LdlqConfig,
    /// Emit per-layer timing/progress logs to stderr.
    pub verbose: bool,
}

impl Dsv41MultiRecipeEvalConfig {
    /// Creates a single-pass multi-recipe streaming config for `model_dir` and `recipes`.
    #[must_use]
    pub fn new(
        model_dir: impl Into<PathBuf>,
        recipes: Vec<Option<Dsv41EvalQuantOverride>>,
    ) -> Self {
        Self {
            model_dir: model_dir.into(),
            recipes,
            ref_logits_path: None,
            engram_cache_bytes: 64 * 1024 * 1024,
            use_gpu_forward: true,
            use_gpu_quant: true,
            ldlq: Dsv41LdlqConfig::default(),
            verbose: true,
        }
    }
}

/// Complete Perplexity, KL-Divergence, agreement, and footprint report for one evaluation run.
#[derive(Debug, Clone)]
pub struct Dsv41StreamingEvalReport {
    pub label: String,
    pub num_tokens: usize,
    pub num_scored_positions: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    pub ref_ppl: Option<f64>,
    pub delta_ppl: Option<f64>,
    pub mean_kl: Option<f64>,
    pub max_kl: Option<f64>,
    pub top1_agree_pct: Option<f64>,
    pub top5_agree_pct: Option<f64>,
    pub size_estimate: Dsv41SizeEstimate,
    pub elapsed_secs: f64,
}

/// Evaluates Perplexity & KL-Divergence on a disk DeepSeek-V4.1 checkpoint by streaming **1 layer
/// at a time**, auto-selecting the CUDA GPU 1-layer streaming engine on Linux/Windows when
/// `eval_cfg.use_gpu_forward` is enabled and a CUDA device is available, with automatic fallback
/// to [`eval_dsv41_streaming_cpu`].
pub fn eval_dsv41_streaming(
    eval_cfg: &Dsv41StreamingEvalConfig,
    tokens: &[u32],
) -> Result<Dsv41StreamingEvalReport> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if eval_cfg.use_gpu_forward {
        match eval_dsv41_streaming_gpu(eval_cfg, tokens) {
            Ok(rep) => return Ok(rep),
            Err(err) => {
                if eval_cfg.verbose {
                    eprintln!(
                        "[eval-dsv41] CUDA 1-layer GPU streaming unavailable ({err:#}); falling back to CPU"
                    );
                }
            }
        }
    }
    eval_dsv41_streaming_cpu(eval_cfg, tokens)
}

/// Evaluates Perplexity & KL-Divergence on a disk DeepSeek-V4.1 checkpoint by streaming **1 layer
/// at a time** on CUDA GPU (`~0.1s` GPU compute/layer, `< 15 GiB` peak GPU RAM for compact slabs,
/// 100% reuse of verified Laminar CUDA kernels).
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub fn eval_dsv41_streaming_gpu(
    eval_cfg: &Dsv41StreamingEvalConfig,
    tokens: &[u32],
) -> Result<Dsv41StreamingEvalReport> {
    let multi_cfg = Dsv41MultiRecipeEvalConfig {
        model_dir: eval_cfg.model_dir.clone(),
        recipes: vec![eval_cfg.quant_override.clone()],
        ref_logits_path: eval_cfg.ref_logits_path.clone(),
        engram_cache_bytes: eval_cfg.engram_cache_bytes,
        use_gpu_forward: true,
        use_gpu_quant: eval_cfg.use_gpu_quant,
        ldlq: eval_cfg.ldlq.clone(),
        verbose: eval_cfg.verbose,
    };
    let mut reps = eval_dsv41_multi_recipe_streaming_inner(&multi_cfg, tokens, true)?;
    Ok(reps.remove(0))
}

/// Canonical per-projection routed-expert slab identity at one decoder layer so identical
/// `(proj, format, group_shift, ldlq)` slabs are quantized and uploaded ONCE across all recipes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum MoeSlabKey {
    Raw,
    Quant {
        fmt: MoeMatrixFormat,
        group_shift: u32,
        ldlq: bool,
    },
}

const fn is_absvq_format(fmt: MoeMatrixFormat) -> bool {
    matches!(
        fmt,
        MoeMatrixFormat::AbsVq4d256
            | MoeMatrixFormat::AbsVq4096
            | MoeMatrixFormat::AbsVq8d256
            | MoeMatrixFormat::AbsVq8d16
    )
}

fn canonical_slab_key(
    raw: &Dsv41ExpertWeight,
    req: Option<(MoeMatrixFormat, u32)>,
    use_ldlq: bool,
) -> MoeSlabKey {
    let ldlq = use_ldlq && req.is_some_and(|(fmt, _)| is_absvq_format(fmt));
    match (raw, req) {
        (_, None)
        | (Dsv41ExpertWeight::Nvfp4 { .. }, Some((MoeMatrixFormat::Nvfp4, _)))
        | (Dsv41ExpertWeight::Mxfp4 { .. }, Some((MoeMatrixFormat::Mxfp4, _))) => MoeSlabKey::Raw,
        (
            Dsv41ExpertWeight::AbsVq4d256 { group_shift, .. },
            Some((MoeMatrixFormat::AbsVq4d256, gs)),
        )
        | (
            Dsv41ExpertWeight::AbsVq4096 { group_shift, .. },
            Some((MoeMatrixFormat::AbsVq4096, gs)),
        ) if *group_shift == gs && !ldlq => MoeSlabKey::Raw,
        (_, Some((fmt, gs))) => MoeSlabKey::Quant {
            fmt,
            group_shift: gs,
            ldlq,
        },
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
const fn is_bf16_sim_key(key: MoeSlabKey) -> bool {
    matches!(
        key,
        MoeSlabKey::Quant {
            fmt: MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::AbsVq8d16,
            ..
        }
    )
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
const fn slab_triple_priority(triple: (MoeSlabKey, MoeSlabKey, MoeSlabKey)) -> u8 {
    if is_bf16_sim_key(triple.0) || is_bf16_sim_key(triple.1) || is_bf16_sim_key(triple.2) {
        2
    } else if matches!(triple, (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw)) {
        0
    } else {
        1
    }
}

fn recipe_slab_triple(
    lw: &Dsv41LayerWeights,
    ov: Option<&Dsv41EvalQuantOverride>,
    num_hidden_layers: usize,
) -> (MoeSlabKey, MoeSlabKey, MoeSlabKey) {
    if let Some(ov) = ov
        && let Some((w1_f, w3_f, w2_f, gs)) = ov.layer_moe_formats(lw.layer_id, num_hidden_layers)
    {
        let use_ldlq = ov.uses_ldlq();
        (
            canonical_slab_key(&lw.ffn.experts_w1, Some((w1_f, gs)), use_ldlq),
            canonical_slab_key(&lw.ffn.experts_w3, Some((w3_f, gs)), use_ldlq),
            canonical_slab_key(&lw.ffn.experts_w2, Some((w2_f, gs)), use_ldlq),
        )
    } else {
        (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw)
    }
}

const fn proj_from_idx(p_idx: u8) -> LdlqExpertProj {
    match p_idx {
        0 => LdlqExpertProj::W1,
        1 => LdlqExpertProj::W3,
        2 => LdlqExpertProj::W2,
        _ => unreachable!(),
    }
}

fn merge_active_mask(dst: &mut Vec<bool>, src: &[bool]) {
    if dst.is_empty() {
        dst.extend_from_slice(src);
    } else {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d |= s;
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn build_init_h_bf16(
    cfg: &Dsv41Config,
    embed: &Dsv41LinearWeight,
    tokens: &[u32],
) -> Result<Vec<u16>> {
    let seq_len = tokens.len();
    let d = cfg.hidden_size;
    let hc = cfg.hc_mult;
    let mut init_h = vec![0u16; seq_len * hc * d];
    let mut row = vec![0.0_f32; d];
    let mut row_bf16 = vec![0u16; d];
    for (t, &tok) in tokens.iter().enumerate() {
        embed.embed_row(tok as usize, &mut row)?;
        for (dst, &v) in row_bf16.iter_mut().zip(&row) {
            *dst = bf16::from_f32(v).to_bits();
        }
        for c in 0..hc {
            init_h[(t * hc + c) * d..(t * hc + c + 1) * d].copy_from_slice(&row_bf16);
        }
    }
    Ok(init_h)
}

/// Runs ONE decoder layer `lw` across all `R` recipes on CPU, sharing every unique
/// `(proj, format, group_shift, ldlq)` quantized expert slab, LayerLdlqFactors, and dense NVFP4
/// simulation ONCE.
#[expect(
    clippy::too_many_lines,
    reason = "coordinates per-recipe pre-MoE, shared Hybrid LDLQ factor collection, deduplicated slab quantization, and O(1) swap MoE execution"
)]
fn run_multi_recipe_layer_cpu(
    cfg: &Dsv41Config,
    lw: &mut Dsv41LayerWeights,
    recipes: &[Option<Dsv41EvalQuantOverride>],
    runners: &mut [StreamingDsv41Runner],
    auto_quant: &AutoAbsVqQuantizer,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<(f64, f64)> {
    let layer_id = lw.layer_id;
    let r_count = recipes.len();
    let dense_flags: Vec<bool> = recipes
        .iter()
        .map(|r| r.as_ref().is_some_and(Dsv41EvalQuantOverride::dense_nvfp4))
        .collect();
    let any_dense_nvfp4 = dense_flags.iter().any(|&f| f);

    let q_t0 = Instant::now();
    let mut dense_ov = any_dense_nvfp4.then(|| CpuDenseNvfp4Overrides::from_layer(lw));
    let mut quant_secs = q_t0.elapsed().as_secs_f64();

    // 1. Pre-MoE (Engram + Attention + Post-Attn + FFN pre-norm + active-expert detection).
    let fwd_t0 = Instant::now();
    let mut pre_states = Vec::with_capacity(r_count);
    for r in 0..r_count {
        let ov_ref = if dense_flags[r] {
            dense_ov.as_ref()
        } else {
            None
        };
        pre_states.push(runners[r].run_layer_pre_moe(cfg, lw, ov_ref)?);
    }
    let mut fwd_secs = fwd_t0.elapsed().as_secs_f64();

    // 2. Collect unique quantized `(proj, key)` slabs and union their active-expert masks.
    let triples: Vec<(MoeSlabKey, MoeSlabKey, MoeSlabKey)> = recipes
        .iter()
        .map(|r| recipe_slab_triple(lw, r.as_ref(), cfg.num_hidden_layers))
        .collect();
    let mut union_active: BTreeMap<(u8, MoeSlabKey), Vec<bool>> = BTreeMap::new();
    let mut any_ldlq = false;
    let mut w2_ldlq_active: Vec<bool> = Vec::new();
    for (r, &(k1, k3, k2)) in triples.iter().enumerate() {
        for (p_idx, key) in [(0u8, k1), (1u8, k3), (2u8, k2)] {
            if key != MoeSlabKey::Raw {
                merge_active_mask(
                    union_active.entry((p_idx, key)).or_default(),
                    &pre_states[r].active_mask,
                );
                if matches!(key, MoeSlabKey::Quant { ldlq: true, .. }) {
                    any_ldlq = true;
                    if p_idx == 2 {
                        merge_active_mask(&mut w2_ldlq_active, &pre_states[r].active_mask);
                    }
                }
            }
        }
    }

    // Build shared Hybrid LDLQ factors ONCE per layer if any recipe uses LDLQ.
    let q_t1 = Instant::now();
    let ldlq_factors = if any_ldlq {
        let ref_idx = recipes.iter().position(Option::is_none).unwrap_or(0);
        let cal_len = runners[ref_idx].seq_len.min(ldlq_cfg.cal_tokens.max(1));
        let w2_mask = (!w2_ldlq_active.is_empty()).then_some(w2_ldlq_active.as_slice());
        Some(collect_layer_ldlq_factors(
            cfg,
            lw,
            &pre_states[ref_idx].x_in[..cal_len * cfg.hidden_size],
            cal_len,
            ldlq_cfg.damp,
            ldlq_cfg.min_expert_tokens,
            w2_mask,
        ))
    } else {
        None
    };

    // Quantize every unique `(proj, fmt, gs, ldlq)` slab ONCE at this layer.
    let mut quant_slabs: BTreeMap<(u8, MoeSlabKey), Dsv41ExpertWeight> = BTreeMap::new();
    for ((p_idx, key), mask) in &union_active {
        if let MoeSlabKey::Quant {
            fmt,
            group_shift: gs,
            ldlq,
        } = *key
        {
            let src_slab = match *p_idx {
                0 => &lw.ffn.experts_w1,
                1 => &lw.ffn.experts_w3,
                2 => &lw.ffn.experts_w2,
                _ => unreachable!(),
            };
            let ldlq_ctx = if ldlq {
                ldlq_factors.as_ref().map(|f| (proj_from_idx(*p_idx), f))
            } else {
                None
            };
            let q = quantize_expert_slab_on_the_fly(
                src_slab,
                fmt,
                gs,
                auto_quant,
                Some(mask),
                ldlq_ctx,
            )?;
            quant_slabs.insert((*p_idx, *key), q);
        }
    }
    quant_secs += q_t1.elapsed().as_secs_f64();

    // 3. Run MoE for every recipe via O(1) slab swap into `lw.ffn` (zero cloning!).
    let fwd_t1 = Instant::now();
    for (r, (pre, &(k1, k3, k2))) in pre_states.into_iter().zip(&triples).enumerate() {
        let swapped_dense = dense_flags[r];
        if swapped_dense && let Some(ref mut dov) = dense_ov {
            std::mem::swap(&mut lw.ffn.shared_w1, &mut dov.shared_w1);
            std::mem::swap(&mut lw.ffn.shared_w2, &mut dov.shared_w2);
            std::mem::swap(&mut lw.ffn.shared_w3, &mut dov.shared_w3);
        }
        if let Some(q1) = quant_slabs.get_mut(&(0, k1)) {
            std::mem::swap(&mut lw.ffn.experts_w1, q1);
        }
        if let Some(q3) = quant_slabs.get_mut(&(1, k3)) {
            std::mem::swap(&mut lw.ffn.experts_w3, q3);
        }
        if let Some(q2) = quant_slabs.get_mut(&(2, k2)) {
            std::mem::swap(&mut lw.ffn.experts_w2, q2);
        }

        runners[r].run_layer_moe(cfg, &lw.ffn, layer_id, pre);

        if let Some(q2) = quant_slabs.get_mut(&(2, k2)) {
            std::mem::swap(&mut lw.ffn.experts_w2, q2);
        }
        if let Some(q3) = quant_slabs.get_mut(&(1, k3)) {
            std::mem::swap(&mut lw.ffn.experts_w3, q3);
        }
        if let Some(q1) = quant_slabs.get_mut(&(0, k1)) {
            std::mem::swap(&mut lw.ffn.experts_w1, q1);
        }
        if swapped_dense && let Some(ref mut dov) = dense_ov {
            std::mem::swap(&mut lw.ffn.shared_w1, &mut dov.shared_w1);
            std::mem::swap(&mut lw.ffn.shared_w2, &mut dov.shared_w2);
            std::mem::swap(&mut lw.ffn.shared_w3, &mut dov.shared_w3);
        }
    }
    fwd_secs += fwd_t1.elapsed().as_secs_f64();
    Ok((quant_secs, fwd_secs))
}

/// Runs ONE decoder layer `lw` across all `R` recipes on CUDA GPU, uploading each dense variant
/// and each unique `(proj, format, group_shift, ldlq)` routed-expert slab ONCE and evicting GPU
/// slabs immediately after their last group finishes (`< 15 GiB` peak GPU RAM for compact slabs).
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "coordinates GPU dense upload, per-recipe pre-MoE + router active masks, optional Hybrid LDLQ calibration, VRAM-ordered slab sharing, and immediate GPU slab eviction"
)]
fn run_multi_recipe_layer_gpu(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    recipes: &[Option<Dsv41EvalQuantOverride>],
    cuda_eval: &mut Dsv41CudaStreamEval,
    recipe_states: &mut [crate::dsv41::cuda::Dsv41CudaStreamRecipeState],
    auto_quant: &AutoAbsVqQuantizer,
    ldlq_cfg: &Dsv41LdlqConfig,
    cal_runner: Option<&mut StreamingDsv41Runner>,
) -> Result<(f64, f64)> {
    let r_count = recipes.len();
    let dense_flags: Vec<bool> = recipes
        .iter()
        .map(|r| r.as_ref().is_some_and(Dsv41EvalQuantOverride::dense_nvfp4))
        .collect();
    let need_dense_raw = dense_flags.iter().any(|&f| !f);
    let need_dense_nvfp4 = dense_flags.iter().any(|&f| f);

    let q_t0 = Instant::now();
    let dense_raw = if need_dense_raw {
        Some(cuda_eval.upload_dense_layer(lw, false)?)
    } else {
        None
    };
    let dense_nvfp4 = if need_dense_nvfp4 {
        Some(cuda_eval.upload_dense_layer(lw, true)?)
    } else {
        None
    };
    let mut quant_secs = q_t0.elapsed().as_secs_f64();

    // 1. Run GPU pre-MoE for every recipe, collecting exact active-expert masks from GPU router.
    let fwd_t0 = Instant::now();
    let mut active_masks = Vec::with_capacity(r_count);
    for r in 0..r_count {
        let dense = if dense_flags[r] {
            dense_nvfp4.as_ref().expect("dense_nvfp4 uploaded")
        } else {
            dense_raw.as_ref().expect("dense_raw uploaded")
        };
        active_masks.push(cuda_eval.run_layer_pre_moe(dense, &mut recipe_states[r])?);
    }
    let mut fwd_secs = fwd_t0.elapsed().as_secs_f64();

    // 2. Group recipes by `(w1_key, w3_key, w2_key)`, ordered Raw -> Compact -> Bf16Sim so
    //    compact slabs are evicted before any large simulated BF16 slab (`AbsVq8d256/8d16`).
    let mut group_map: BTreeMap<(u8, MoeSlabKey, MoeSlabKey, MoeSlabKey), Vec<usize>> =
        BTreeMap::new();
    for (r, ov) in recipes.iter().enumerate() {
        let t = recipe_slab_triple(lw, ov.as_ref(), cfg.num_hidden_layers);
        let prio = slab_triple_priority(t);
        group_map.entry((prio, t.0, t.1, t.2)).or_default().push(r);
    }
    let groups: Vec<((MoeSlabKey, MoeSlabKey, MoeSlabKey), Vec<usize>)> = group_map
        .into_iter()
        .map(|((_, k1, k3, k2), rs)| ((k1, k3, k2), rs))
        .collect();

    // Compute active-expert union and last-use group index for every `(proj_idx, key)`.
    let mut union_active: BTreeMap<(u8, MoeSlabKey), Vec<bool>> = BTreeMap::new();
    let mut last_group: BTreeMap<(u8, MoeSlabKey), usize> = BTreeMap::new();
    let mut any_ldlq = false;
    let mut w2_ldlq_active: Vec<bool> = Vec::new();
    for (gi, &((k1, k3, k2), ref rs)) in groups.iter().enumerate() {
        for (p_idx, key) in [(0u8, k1), (1u8, k3), (2u8, k2)] {
            last_group.insert((p_idx, key), gi);
            if key != MoeSlabKey::Raw {
                let entry = union_active.entry((p_idx, key)).or_default();
                for &r in rs {
                    merge_active_mask(entry, &active_masks[r]);
                }
                if matches!(key, MoeSlabKey::Quant { ldlq: true, .. }) {
                    any_ldlq = true;
                    if p_idx == 2 {
                        for &r in rs {
                            merge_active_mask(&mut w2_ldlq_active, &active_masks[r]);
                        }
                    }
                }
            }
        }
    }

    // Collect Hybrid LDLQ factors once per layer when any recipe in the sweep uses LDLQ.
    let ldlq_factors = if let Some(cal) = cal_runner {
        let qt = Instant::now();
        let cal_pre = cal.run_layer_pre_moe(cfg, lw, None)?;
        let factors = if any_ldlq {
            let w2_mask = (!w2_ldlq_active.is_empty()).then_some(w2_ldlq_active.as_slice());
            Some(collect_layer_ldlq_factors(
                cfg,
                lw,
                &cal_pre.x_in,
                cal.seq_len,
                ldlq_cfg.damp,
                ldlq_cfg.min_expert_tokens,
                w2_mask,
            ))
        } else {
            None
        };
        cal.run_layer_moe(cfg, &lw.ffn, lw.layer_id, cal_pre);
        quant_secs += qt.elapsed().as_secs_f64();
        factors
    } else {
        None
    };

    // 3. Execute each group, quantizing & uploading each unique slab ONCE and dropping as soon as
    //    its last consumer group completes.
    let mut gpu_slabs: BTreeMap<(u8, MoeSlabKey), Dsv41CudaStreamExpertSlab> = BTreeMap::new();
    for (gi, &((k1, k3, k2), ref rs)) in groups.iter().enumerate() {
        for (p_idx, key) in [(0u8, k1), (1u8, k3), (2u8, k2)] {
            if let std::collections::btree_map::Entry::Vacant(entry) = gpu_slabs.entry((p_idx, key))
            {
                let src_slab = match p_idx {
                    0 => &lw.ffn.experts_w1,
                    1 => &lw.ffn.experts_w3,
                    2 => &lw.ffn.experts_w2,
                    _ => unreachable!(),
                };
                let qt = Instant::now();
                let uploaded = match key {
                    MoeSlabKey::Raw => cuda_eval.upload_expert_slab(src_slab)?,
                    MoeSlabKey::Quant {
                        fmt: fmt @ (MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::AbsVq8d16),
                        group_shift: gs,
                        ldlq,
                    } => {
                        let mask = union_active.get(&(p_idx, key)).map(Vec::as_slice);
                        let ldlq_ctx = if ldlq {
                            ldlq_factors.as_ref().map(|f| (proj_from_idx(p_idx), f))
                        } else {
                            None
                        };
                        let enc = encode_expert_slab_absvq_on_the_fly(
                            src_slab, fmt, gs, auto_quant, mask, ldlq_ctx,
                        )?;
                        cuda_eval.upload_absvq8d_as_bf16(
                            &enc.codes,
                            &enc.scales,
                            fmt == MoeMatrixFormat::AbsVq8d16,
                            src_slab.num_experts(),
                            enc.active_list.as_deref(),
                            src_slab.out_dim(),
                            src_slab.in_dim(),
                            gs,
                        )?
                    }
                    MoeSlabKey::Quant {
                        fmt,
                        group_shift: gs,
                        ldlq,
                    } => {
                        let mask = union_active.get(&(p_idx, key)).map(Vec::as_slice);
                        let ldlq_ctx = if ldlq {
                            ldlq_factors.as_ref().map(|f| (proj_from_idx(p_idx), f))
                        } else {
                            None
                        };
                        let q_host = quantize_expert_slab_on_the_fly(
                            src_slab, fmt, gs, auto_quant, mask, ldlq_ctx,
                        )?;
                        let slab = cuda_eval.upload_expert_slab(&q_host)?;
                        drop(q_host);
                        slab
                    }
                };
                quant_secs += qt.elapsed().as_secs_f64();
                entry.insert(uploaded);
            }
        }

        let ft = Instant::now();
        let w1_gpu = &gpu_slabs[&(0, k1)];
        let w3_gpu = &gpu_slabs[&(1, k3)];
        let w2_gpu = &gpu_slabs[&(2, k2)];
        for &r in rs {
            let dense = if dense_flags[r] {
                dense_nvfp4.as_ref().expect("dense_nvfp4 uploaded")
            } else {
                dense_raw.as_ref().expect("dense_raw uploaded")
            };
            cuda_eval.run_layer_moe(dense, w1_gpu, w2_gpu, w3_gpu, &mut recipe_states[r])?;
        }
        cuda_eval.synchronize()?;
        fwd_secs += ft.elapsed().as_secs_f64();

        // Immediately evict slabs whose last consumer group was `gi`.
        let evict_keys: Vec<(u8, MoeSlabKey)> = gpu_slabs
            .keys()
            .copied()
            .filter(|k| last_group.get(k).copied() == Some(gi))
            .collect();
        for ek in evict_keys {
            gpu_slabs.remove(&ek);
        }
    }

    cuda_eval.synchronize()?;
    drop(gpu_slabs);
    drop(dense_raw);
    drop(dense_nvfp4);
    Ok((quant_secs, fwd_secs))
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes final PPL/KL/Top-1/Top-5 reports for all recipes from shared logits and optional reference"
)]
fn finalize_multi_recipe_reports(
    cfg: &Dsv41Config,
    manifest: Option<&Dsv41QuantManifest>,
    tokens: &[u32],
    recipes: &[Option<Dsv41EvalQuantOverride>],
    all_logits: &[Vec<f32>],
    explicit_ref: Option<&Dsv41RefLogits>,
    ref_logits_path: Option<&Path>,
    elapsed_secs: f64,
) -> Result<Vec<Dsv41StreamingEvalReport>> {
    ensure!(recipes.len() == all_logits.len());

    let raw_idx = recipes.iter().position(Option::is_none);
    let owned_ref: Option<Dsv41RefLogits> = if explicit_ref.is_some() {
        None
    } else if let Some(ri) = raw_idx {
        let ref_obj = Dsv41RefLogits::from_full_logits(
            tokens,
            &all_logits[ri],
            cfg.vocab_size,
            DEFAULT_REF_TOP_K,
        )?;
        if let Some(p) = ref_logits_path {
            ref_obj.save(p)?;
        }
        Some(ref_obj)
    } else if let Some(p) = ref_logits_path
        && p.is_file()
    {
        let ref_obj = Dsv41RefLogits::load(p)?;
        ensure!(
            ref_obj.tokens == tokens,
            "token sequence mismatch between current run (len {}) and ref logits {} (len {})",
            tokens.len(),
            p.display(),
            ref_obj.tokens.len()
        );
        Some(ref_obj)
    } else {
        None
    };
    let active_ref = explicit_ref.or(owned_ref.as_ref());

    let mut reports = Vec::with_capacity(recipes.len());
    for (r, ov) in recipes.iter().enumerate() {
        let size_estimate = estimate_dsv41_size(cfg, ov.as_ref(), manifest);
        let label = ov
            .as_ref()
            .map_or_else(|| "reference".to_owned(), Dsv41EvalQuantOverride::label);
        let is_self_ref = explicit_ref.is_none() && raw_idx == Some(r);

        let (mean_nll, ppl, ref_ppl, delta_ppl, mean_kl, max_kl, top1_agree_pct, top5_agree_pct) =
            if is_self_ref && let Some(ref_obj) = active_ref {
                (
                    ref_obj.mean_nll,
                    ref_obj.ppl,
                    Some(ref_obj.ppl),
                    Some(0.0),
                    Some(0.0),
                    Some(0.0),
                    Some(100.0),
                    Some(100.0),
                )
            } else if let Some(ref_obj) = active_ref {
                let m = compare_logits_against_ref(ref_obj, &all_logits[r])?;
                (
                    m.mean_nll,
                    m.ppl,
                    Some(m.ref_ppl),
                    Some(m.delta_ppl),
                    Some(m.mean_kl),
                    Some(m.max_kl),
                    Some(m.top1_agree_pct),
                    Some(m.top5_agree_pct),
                )
            } else {
                let obj = Dsv41RefLogits::from_full_logits(
                    tokens,
                    &all_logits[r],
                    cfg.vocab_size,
                    DEFAULT_REF_TOP_K,
                )?;
                (obj.mean_nll, obj.ppl, None, None, None, None, None, None)
            };

        reports.push(Dsv41StreamingEvalReport {
            label,
            num_tokens: tokens.len(),
            num_scored_positions: tokens.len() - 1,
            mean_nll,
            ppl,
            ref_ppl,
            delta_ppl,
            mean_kl,
            max_kl,
            top1_agree_pct,
            top5_agree_pct,
            size_estimate,
            elapsed_secs,
        });
    }
    Ok(reports)
}

/// Evaluates multiple quantization recipes in **ONE single NVMe read pass** over a disk
/// DeepSeek-V4.1 checkpoint (streaming 1 layer at a time, sharing every unique quantized expert
/// slab and dense variant across recipes, auto-selecting CUDA GPU forward on Linux/Windows unless
/// `eval_cfg.use_gpu_forward == false`).
pub fn eval_dsv41_multi_recipe_streaming(
    eval_cfg: &Dsv41MultiRecipeEvalConfig,
    tokens: &[u32],
) -> Result<Vec<Dsv41StreamingEvalReport>> {
    eval_dsv41_multi_recipe_streaming_inner(eval_cfg, tokens, false)
}

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates single-pass multi-recipe NVMe streaming on CUDA GPU or CPU with shard eviction and unified reference scoring"
)]
fn eval_dsv41_multi_recipe_streaming_inner(
    eval_cfg: &Dsv41MultiRecipeEvalConfig,
    tokens: &[u32],
    require_gpu: bool,
) -> Result<Vec<Dsv41StreamingEvalReport>> {
    let t0 = Instant::now();
    ensure!(
        tokens.len() >= 2,
        "streaming eval requires at least 2 tokens (got {})",
        tokens.len()
    );
    ensure!(
        !eval_cfg.recipes.is_empty(),
        "multi-recipe eval requires at least one recipe"
    );

    let cfg = Dsv41Config::from_dir(&eval_cfg.model_dir)?;
    let manifest = Dsv41QuantManifest::load_optional(&eval_cfg.model_dir)?;
    let mut reader = SafetensorsShardIndex::open(&eval_cfg.model_dir)?;

    let engram_layers = cfg.engram_layer_ids.clone();
    let engram_store = if engram_layers.is_empty() {
        None
    } else {
        Some(Arc::new(EngramDiskStore::open_from_dir(
            &eval_cfg.model_dir,
            &engram_layers,
            eval_cfg.engram_cache_bytes,
        )?))
    };
    let engram_token_map = if engram_layers.is_empty() {
        None
    } else {
        Some(load_or_build_compressed_token_map(&eval_cfg.model_dir)?)
    };

    let effective_recipes: Vec<Option<Dsv41EvalQuantOverride>> = eval_cfg
        .recipes
        .iter()
        .map(|opt| {
            opt.as_ref().map(|ov| {
                if eval_cfg.ldlq.enabled {
                    ov.clone().with_ldlq(true)
                } else {
                    ov.clone()
                }
            })
        })
        .collect();
    let any_quant = effective_recipes.iter().any(Option::is_some);
    let any_ldlq = effective_recipes
        .iter()
        .any(|r| r.as_ref().is_some_and(Dsv41EvalQuantOverride::uses_ldlq));
    let auto_quant = AutoAbsVqQuantizer::new(eval_cfg.use_gpu_quant && any_quant);

    // Load `embed` ONCE, initialize GPU or CPU recipe states, drop `embed` immediately.
    let embed = reader.load_linear("embed")?;

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let mut gpu_ctx = if eval_cfg.use_gpu_forward {
        match Dsv41CudaStreamEval::new(&cfg, tokens, engram_token_map.as_ref(), 0) {
            Ok(eval) => {
                let init_h = build_init_h_bf16(&cfg, &embed, tokens)?;
                let mut states = Vec::with_capacity(effective_recipes.len());
                for _ in 0..effective_recipes.len() {
                    states.push(eval.new_recipe_state(&init_h)?);
                }
                let cal_runner = if any_ldlq {
                    let cal_len = tokens.len().min(eval_cfg.ldlq.cal_tokens.max(1));
                    Some(StreamingDsv41Runner::new(
                        &cfg,
                        &embed,
                        &tokens[..cal_len],
                        engram_token_map.as_ref(),
                    )?)
                } else {
                    None
                };
                Some((eval, states, cal_runner))
            }
            Err(err) => {
                if require_gpu {
                    return Err(err);
                }
                if eval_cfg.verbose {
                    eprintln!(
                        "[eval-dsv41] CUDA 1-layer GPU streaming unavailable ({err:#}); falling back to CPU"
                    );
                }
                None
            }
        }
    } else {
        None
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = any_ldlq;
        if require_gpu {
            bail!("CUDA 1-layer GPU streaming is only supported on Linux/Windows");
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let mut cpu_runners = if gpu_ctx.is_none() {
        let mut rs = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            rs.push(StreamingDsv41Runner::new(
                &cfg,
                &embed,
                tokens,
                engram_token_map.as_ref(),
            )?);
        }
        Some(rs)
    } else {
        None
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let mut cpu_runners = {
        let mut rs = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            rs.push(StreamingDsv41Runner::new(
                &cfg,
                &embed,
                tokens,
                engram_token_map.as_ref(),
            )?);
        }
        Some(rs)
    };
    drop(embed);

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let backend_tag = if gpu_ctx.is_some() { "GPU" } else { "CPU" };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let backend_tag = "CPU";

    // Stream 1 layer at a time (`l = 0..num_hidden_layers`), reading NVMe ONCE for all recipes.
    for l in 0..cfg.num_hidden_layers {
        let lt0 = Instant::now();
        let mut lw = reader.load_single_layer(
            l,
            &cfg,
            manifest.as_ref(),
            engram_store.as_ref(),
            &engram_layers,
        )?;
        let io_secs = lt0.elapsed().as_secs_f64();

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let (quant_secs, fwd_secs) =
            if let Some((ref mut cuda_eval, ref mut states, ref mut cal_runner)) = gpu_ctx {
                run_multi_recipe_layer_gpu(
                    &cfg,
                    &lw,
                    &effective_recipes,
                    cuda_eval,
                    states,
                    &auto_quant,
                    &eval_cfg.ldlq,
                    cal_runner.as_mut(),
                )?
            } else {
                let runners = cpu_runners.as_mut().expect("cpu runners initialized");
                run_multi_recipe_layer_cpu(
                    &cfg,
                    &mut lw,
                    &effective_recipes,
                    runners,
                    &auto_quant,
                    &eval_cfg.ldlq,
                )?
            };
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let (quant_secs, fwd_secs) = {
            let runners = cpu_runners.as_mut().expect("cpu runners initialized");
            run_multi_recipe_layer_cpu(
                &cfg,
                &mut lw,
                &effective_recipes,
                runners,
                &auto_quant,
                &eval_cfg.ldlq,
            )?
        };
        drop(lw);

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let keep = reader.shard_paths_needed_after(l + 1, cfg.num_hidden_layers, true);
            reader.evict_shard_files_not_in(&keep);
        }

        if eval_cfg.verbose {
            eprintln!(
                "[eval-dsv41] layer {}/{} ({} recipe{}, {backend_tag}) done in {:.2}s (nvme={io_secs:.2}s quant={quant_secs:.2}s fwd={fwd_secs:.2}s, elapsed {:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                effective_recipes.len(),
                if effective_recipes.len() == 1 {
                    ""
                } else {
                    "s"
                },
                lt0.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Load `norm.weight` + `head` ONCE after layer N-1, compute exact [T, V] logits for all recipes.
    let norm_w = reader.load_f32_vec("norm.weight")?;
    let head_w = reader.load_linear("head")?;

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let all_logits: Vec<Vec<f32>> = if let Some((ref mut cuda_eval, ref mut states, _)) = gpu_ctx {
        cuda_eval.finish_logits(&norm_w, &head_w, states)?
    } else {
        let runners = cpu_runners.as_ref().expect("cpu runners initialized");
        runners
            .iter()
            .map(|r| r.finish_logits(&cfg, &norm_w, &head_w))
            .collect()
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let all_logits: Vec<Vec<f32>> = {
        let runners = cpu_runners.as_ref().expect("cpu runners initialized");
        runners
            .iter()
            .map(|r| r.finish_logits(&cfg, &norm_w, &head_w))
            .collect()
    };

    finalize_multi_recipe_reports(
        &cfg,
        manifest.as_ref(),
        tokens,
        &effective_recipes,
        &all_logits,
        None,
        eval_cfg.ref_logits_path.as_deref(),
        t0.elapsed().as_secs_f64(),
    )
}

/// Formats a clean comparison table (`recipe | GiB | active_GB/tok | PPL | ΔPPL | mean_KL |
/// max_KL | top1% | top5%`) for multi-recipe streaming evaluation reports.
#[must_use]
pub fn format_multi_recipe_table(reports: &[Dsv41StreamingEvalReport]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<24} | {:>6} | {:>13} | {:>8} | {:>8} | {:>8} | {:>8} | {:>6} | {:>6}",
        "recipe", "GiB", "active_GB/tok", "PPL", "ΔPPL", "mean_KL", "max_KL", "top1%", "top5%"
    );
    let _ = writeln!(
        out,
        "{:-<24}-+-{:-<6}-+-{:-<13}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<6}-+-{:-<6}",
        "", "", "", "", "", "", "", "", ""
    );
    for r in reports {
        let active_gb = (r.size_estimate.active_bytes_per_tok as f64) / 1e9;
        let dppl = r
            .delta_ppl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:+.4}"));
        let mkl = r
            .mean_kl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"));
        let xkl = r
            .max_kl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"));
        let t1 = r
            .top1_agree_pct
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1}%"));
        let t5 = r
            .top5_agree_pct
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1}%"));
        let _ = writeln!(
            out,
            "{:<24} | {:>6.1} | {:>13.3} | {:>8.4} | {:>8} | {:>8} | {:>8} | {:>6} | {:>6}",
            r.label, r.size_estimate.estimated_total_gib, active_gb, r.ppl, dppl, mkl, xkl, t1, t5
        );
    }
    out
}

/// Evaluates an in-memory [`Dsv41ModelWeights`] on CUDA GPU by streaming 1 layer at a time.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub fn eval_dsv41_streaming_weights_gpu(
    model: &Dsv41ModelWeights,
    tokens: &[u32],
    quant_override: Option<&Dsv41EvalQuantOverride>,
    ref_logits: Option<&Dsv41RefLogits>,
) -> Result<(Dsv41StreamingEvalReport, Vec<f32>)> {
    let recipes = vec![quant_override.cloned()];
    let (mut reps, mut logits) =
        eval_dsv41_multi_recipe_weights(model, tokens, &recipes, ref_logits, true)?;
    Ok((reps.remove(0), logits.remove(0)))
}

/// Evaluates multiple recipes in ONE single pass over an in-memory [`Dsv41ModelWeights`] (on CUDA
/// GPU when `use_gpu == true` on Linux/Windows, or on CPU otherwise), returning both reports and
/// full `[seq_len * vocab_size]` logits per recipe.
pub fn eval_dsv41_multi_recipe_weights(
    model: &Dsv41ModelWeights,
    tokens: &[u32],
    recipes: &[Option<Dsv41EvalQuantOverride>],
    ref_logits: Option<&Dsv41RefLogits>,
    use_gpu: bool,
) -> Result<(Vec<Dsv41StreamingEvalReport>, Vec<Vec<f32>>)> {
    eval_dsv41_multi_recipe_weights_with_ldlq(
        model,
        tokens,
        recipes,
        ref_logits,
        use_gpu,
        &Dsv41LdlqConfig::default(),
    )
}

/// Evaluates multiple recipes in ONE single pass over an in-memory [`Dsv41ModelWeights`] with
/// explicit [`Dsv41LdlqConfig`].
#[expect(
    clippy::too_many_lines,
    reason = "runs multi-recipe streaming evaluation over in-memory model weights on CUDA GPU or CPU with optional Hybrid LDLQ"
)]
pub fn eval_dsv41_multi_recipe_weights_with_ldlq(
    model: &Dsv41ModelWeights,
    tokens: &[u32],
    recipes: &[Option<Dsv41EvalQuantOverride>],
    ref_logits: Option<&Dsv41RefLogits>,
    use_gpu: bool,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<(Vec<Dsv41StreamingEvalReport>, Vec<Vec<f32>>)> {
    let t0 = Instant::now();
    let cfg = &model.config;
    ensure!(!recipes.is_empty(), "recipes must be non-empty");
    ensure!(
        model.stage_start == 0 && model.stage_end == cfg.num_hidden_layers,
        "eval_dsv41_multi_recipe_weights requires full model layers 0..{}",
        cfg.num_hidden_layers
    );
    let embed = model
        .embed
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing embed"))?;
    let norm_w = model
        .norm
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing final norm"))?;
    let head_w = model
        .head
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing head"))?;

    let effective_recipes: Vec<Option<Dsv41EvalQuantOverride>> = recipes
        .iter()
        .map(|opt| {
            opt.as_ref().map(|ov| {
                if ldlq_cfg.enabled {
                    ov.clone().with_ldlq(true)
                } else {
                    ov.clone()
                }
            })
        })
        .collect();
    let any_quant = effective_recipes.iter().any(Option::is_some);
    let any_ldlq = effective_recipes
        .iter()
        .any(|r| r.as_ref().is_some_and(Dsv41EvalQuantOverride::uses_ldlq));
    let auto_quant = AutoAbsVqQuantizer::new(use_gpu && any_quant);

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let all_logits: Vec<Vec<f32>> = if use_gpu {
        let mut cuda_eval =
            Dsv41CudaStreamEval::new(cfg, tokens, model.engram_token_map.as_ref(), 0)?;
        let init_h = build_init_h_bf16(cfg, embed, tokens)?;
        let mut states = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            states.push(cuda_eval.new_recipe_state(&init_h)?);
        }
        let mut cal_runner = if any_ldlq {
            let cal_len = tokens.len().min(ldlq_cfg.cal_tokens.max(1));
            Some(StreamingDsv41Runner::new(
                cfg,
                embed,
                &tokens[..cal_len],
                model.engram_token_map.as_ref(),
            )?)
        } else {
            None
        };
        for layer in model.layers.iter().take(cfg.num_hidden_layers) {
            run_multi_recipe_layer_gpu(
                cfg,
                layer,
                &effective_recipes,
                &mut cuda_eval,
                &mut states,
                &auto_quant,
                ldlq_cfg,
                cal_runner.as_mut(),
            )?;
        }
        cuda_eval.finish_logits(norm_w, head_w, &mut states)?
    } else {
        let mut runners = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            runners.push(StreamingDsv41Runner::new(
                cfg,
                embed,
                tokens,
                model.engram_token_map.as_ref(),
            )?);
        }
        for layer in model.layers.iter().take(cfg.num_hidden_layers) {
            let mut lw = layer.clone();
            run_multi_recipe_layer_cpu(
                cfg,
                &mut lw,
                &effective_recipes,
                &mut runners,
                &auto_quant,
                ldlq_cfg,
            )?;
        }
        runners
            .iter()
            .map(|r| r.finish_logits(cfg, norm_w, head_w))
            .collect()
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let all_logits: Vec<Vec<f32>> = {
        let _ = any_ldlq;
        ensure!(!use_gpu, "CUDA GPU eval is only supported on Linux/Windows");
        let mut runners = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            runners.push(StreamingDsv41Runner::new(
                cfg,
                embed,
                tokens,
                model.engram_token_map.as_ref(),
            )?);
        }
        for layer in model.layers.iter().take(cfg.num_hidden_layers) {
            let mut lw = layer.clone();
            run_multi_recipe_layer_cpu(
                cfg,
                &mut lw,
                &effective_recipes,
                &mut runners,
                &auto_quant,
                ldlq_cfg,
            )?;
        }
        runners
            .iter()
            .map(|r| r.finish_logits(cfg, norm_w, head_w))
            .collect()
    };

    let reports = finalize_multi_recipe_reports(
        cfg,
        None,
        tokens,
        &effective_recipes,
        &all_logits,
        ref_logits,
        None,
        t0.elapsed().as_secs_f64(),
    )?;
    Ok((reports, all_logits))
}

/// Evaluates Perplexity & KL-Divergence on a disk DeepSeek-V4.1 checkpoint by streaming **1 layer
/// at a time** on CPU (`< 15 GiB` peak RAM, zero extra disk writes for quantized recipes).
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates header-only index, embed, 1-layer-at-a-time streaming with OS page cache eviction, LM head, and ref-logits save/compare"
)]
pub fn eval_dsv41_streaming_cpu(
    eval_cfg: &Dsv41StreamingEvalConfig,
    tokens: &[u32],
) -> Result<Dsv41StreamingEvalReport> {
    let t0 = Instant::now();
    ensure!(
        tokens.len() >= 2,
        "streaming eval requires at least 2 tokens (got {})",
        tokens.len()
    );

    let cfg = Dsv41Config::from_dir(&eval_cfg.model_dir)?;
    let manifest = Dsv41QuantManifest::load_optional(&eval_cfg.model_dir)?;
    let mut reader = SafetensorsShardIndex::open(&eval_cfg.model_dir)?;

    let engram_layers = cfg.engram_layer_ids.clone();
    let engram_store = if engram_layers.is_empty() {
        None
    } else {
        Some(Arc::new(EngramDiskStore::open_from_dir(
            &eval_cfg.model_dir,
            &engram_layers,
            eval_cfg.engram_cache_bytes,
        )?))
    };
    let engram_token_map = if engram_layers.is_empty() {
        None
    } else {
        Some(load_or_build_compressed_token_map(&eval_cfg.model_dir)?)
    };

    // Load `embed` once, embed prompt, drop `embed` immediately.
    let mut runner = {
        let embed = reader.load_linear("embed")?;
        StreamingDsv41Runner::new(&cfg, &embed, tokens, engram_token_map.as_ref())?
    };

    let effective_override = eval_cfg.quant_override.as_ref().map(|ov| {
        if eval_cfg.ldlq.enabled {
            ov.clone().with_ldlq(true)
        } else {
            ov.clone()
        }
    });
    let auto_quant =
        AutoAbsVqQuantizer::new(eval_cfg.use_gpu_quant && effective_override.is_some());

    // Stream 1 layer at a time (`l = 0..num_hidden_layers`), dropping each layer immediately.
    for l in 0..cfg.num_hidden_layers {
        let lt0 = Instant::now();
        let mut lw = reader.load_single_layer(
            l,
            &cfg,
            manifest.as_ref(),
            engram_store.as_ref(),
            &engram_layers,
        )?;
        runner.run_layer(
            &cfg,
            &mut lw,
            effective_override.as_ref(),
            &auto_quant,
            &eval_cfg.ldlq,
        )?;
        drop(lw);

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let keep = reader.shard_paths_needed_after(l + 1, cfg.num_hidden_layers, true);
            reader.evict_shard_files_not_in(&keep);
        }

        if eval_cfg.verbose {
            eprintln!(
                "[eval-dsv41] layer {}/{} done in {:.2}s (elapsed {:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                lt0.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Load final norm + head once at the end.
    let norm_w = reader.load_f32_vec("norm.weight")?;
    let head_w = reader.load_linear("head")?;
    let full_logits = runner.finish_logits(&cfg, &norm_w, &head_w);

    let size_estimate = estimate_dsv41_size(&cfg, effective_override.as_ref(), manifest.as_ref());
    let label = effective_override
        .as_ref()
        .map_or_else(|| "reference".to_owned(), Dsv41EvalQuantOverride::label);

    let (mean_nll, ppl, ref_ppl, delta_ppl, mean_kl, max_kl, top1_agree_pct, top5_agree_pct) =
        if eval_cfg.quant_override.is_none() {
            let ref_obj = Dsv41RefLogits::from_full_logits(
                tokens,
                &full_logits,
                cfg.vocab_size,
                DEFAULT_REF_TOP_K,
            )?;
            if let Some(ref p) = eval_cfg.ref_logits_path {
                ref_obj.save(p)?;
            }
            (
                ref_obj.mean_nll,
                ref_obj.ppl,
                Some(ref_obj.ppl),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(100.0),
                Some(100.0),
            )
        } else if let Some(ref p) = eval_cfg.ref_logits_path
            && p.is_file()
        {
            let ref_obj = Dsv41RefLogits::load(p)?;
            ensure!(
                ref_obj.tokens == tokens,
                "token sequence mismatch between current run (len {}) and ref logits {} (len {})",
                tokens.len(),
                p.display(),
                ref_obj.tokens.len()
            );
            let m = compare_logits_against_ref(&ref_obj, &full_logits)?;
            (
                m.mean_nll,
                m.ppl,
                Some(m.ref_ppl),
                Some(m.delta_ppl),
                Some(m.mean_kl),
                Some(m.max_kl),
                Some(m.top1_agree_pct),
                Some(m.top5_agree_pct),
            )
        } else {
            let obj = Dsv41RefLogits::from_full_logits(
                tokens,
                &full_logits,
                cfg.vocab_size,
                DEFAULT_REF_TOP_K,
            )?;
            (obj.mean_nll, obj.ppl, None, None, None, None, None, None)
        };

    Ok(Dsv41StreamingEvalReport {
        label,
        num_tokens: tokens.len(),
        num_scored_positions: tokens.len() - 1,
        mean_nll,
        ppl,
        ref_ppl,
        delta_ppl,
        mean_kl,
        max_kl,
        top1_agree_pct,
        top5_agree_pct,
        size_estimate,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Evaluates an in-memory [`Dsv41ModelWeights`] by streaming 1 layer at a time (cloning and
/// immediately dropping 1 layer per iteration), returning both the [`Dsv41StreamingEvalReport`]
/// and the full `[seq_len * vocab_size]` FP32 logits.
pub fn eval_dsv41_streaming_weights(
    model: &Dsv41ModelWeights,
    tokens: &[u32],
    quant_override: Option<&Dsv41EvalQuantOverride>,
    ref_logits: Option<&Dsv41RefLogits>,
) -> Result<(Dsv41StreamingEvalReport, Vec<f32>)> {
    let t0 = Instant::now();
    let cfg = &model.config;
    ensure!(
        model.stage_start == 0 && model.stage_end == cfg.num_hidden_layers,
        "eval_dsv41_streaming_weights requires full model layers 0..{}",
        cfg.num_hidden_layers
    );
    let embed = model
        .embed
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing embed"))?;
    let norm_w = model
        .norm
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing final norm"))?;
    let head_w = model
        .head
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing head"))?;

    let mut runner =
        StreamingDsv41Runner::new(cfg, embed, tokens, model.engram_token_map.as_ref())?;
    let auto_quant = AutoAbsVqQuantizer::new(false);
    let default_ldlq = Dsv41LdlqConfig::default();

    for layer in model.layers.iter().take(cfg.num_hidden_layers) {
        let mut lw = layer.clone();
        runner.run_layer(cfg, &mut lw, quant_override, &auto_quant, &default_ldlq)?;
        drop(lw);
    }

    let full_logits = runner.finish_logits(cfg, norm_w, head_w);
    let size_estimate = estimate_dsv41_size(cfg, quant_override, None);
    let label =
        quant_override.map_or_else(|| "reference".to_owned(), Dsv41EvalQuantOverride::label);

    let (mean_nll, ppl, ref_ppl, delta_ppl, mean_kl, max_kl, top1_agree_pct, top5_agree_pct) =
        if let Some(ref_obj) = ref_logits {
            let m = compare_logits_against_ref(ref_obj, &full_logits)?;
            (
                m.mean_nll,
                m.ppl,
                Some(m.ref_ppl),
                Some(m.delta_ppl),
                Some(m.mean_kl),
                Some(m.max_kl),
                Some(m.top1_agree_pct),
                Some(m.top5_agree_pct),
            )
        } else {
            let obj = Dsv41RefLogits::from_full_logits(
                tokens,
                &full_logits,
                cfg.vocab_size,
                DEFAULT_REF_TOP_K,
            )?;
            (
                obj.mean_nll,
                obj.ppl,
                Some(obj.ppl),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(100.0),
                Some(100.0),
            )
        };

    Ok((
        Dsv41StreamingEvalReport {
            label,
            num_tokens: tokens.len(),
            num_scored_positions: tokens.len() - 1,
            mean_nll,
            ppl,
            ref_ppl,
            delta_ppl,
            mean_kl,
            max_kl,
            top1_agree_pct,
            top5_agree_pct,
            size_estimate,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        },
        full_logits,
    ))
}

// ---------------------------------------------------------------------------
// Drafter Quantization Evaluator (DFly-2 & DSpark)
// ---------------------------------------------------------------------------

/// DFly-2 quantization variants supported by [`eval_dfly2_quant_in_memory`] and
/// [`eval_dfly2_quant_dirs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dfly2QuantEvalVariant {
    /// Dense BF16 linears -> FP8-B32 UE8M0 (`pack_dfly2_dir(..., false)`).
    Fp8DenseOnly,
    /// Dense BF16 linears -> FP8-B32 UE8M0 AND routed experts -> `AbsVq4d256` (`pack_dfly2_dir(..., true)`).
    Fp8DenseAndAbsVq4d256Experts,
    /// Routed experts -> `AbsVq4d256` only (dense BF16 untouched).
    AbsVq4d256ExpertsOnly,
}

impl Dfly2QuantEvalVariant {
    /// Parses a CLI `--drafter-variant` string for DFly-2.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "fp8" | "fp8-dense" => Ok(Self::Fp8DenseOnly),
            "fp8-absvq" | "fp8-dense-absvq" => Ok(Self::Fp8DenseAndAbsVq4d256Experts),
            "absvq" | "absvq-experts" => Ok(Self::AbsVq4d256ExpertsOnly),
            other => bail!(
                "unknown DFly-2 quant variant `{other}`; expected one of: fp8, fp8-absvq, absvq"
            ),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8DenseOnly => "dfly2-fp8-b32-dense",
            Self::Fp8DenseAndAbsVq4d256Experts => "dfly2-fp8-b32+absvq4d256",
            Self::AbsVq4d256ExpertsOnly => "dfly2-absvq4d256-experts",
        }
    }
}

/// DSpark (`mtp.0..2`) quantization variants supported by [`eval_dspark_quant_in_memory`] and
/// [`eval_dspark_quant_from_dir`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSparkQuantEvalVariant {
    /// Quantize `mtp.{m}.ffn.experts.{w1,w2,w3}` -> `AbsVq4d256` (g256).
    AbsVq4d256Experts,
    /// Quantize `markov_head.{embed,head}` -> per-row symmetric INT8.
    Int8MarkovHead,
    /// Both `AbsVq4d256` experts AND INT8 `markov_head`.
    AbsVq4d256ExpertsAndInt8MarkovHead,
}

impl DSparkQuantEvalVariant {
    /// Parses a CLI `--drafter-variant` string for DSpark.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "absvq" | "absvq-experts" => Ok(Self::AbsVq4d256Experts),
            "int8-markov" | "markov-int8" => Ok(Self::Int8MarkovHead),
            "absvq-int8-markov" | "both" => Ok(Self::AbsVq4d256ExpertsAndInt8MarkovHead),
            other => bail!(
                "unknown DSpark quant variant `{other}`; expected one of: \
                 absvq, int8-markov, absvq-int8-markov"
            ),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AbsVq4d256Experts => "dspark-absvq4d256-experts",
            Self::Int8MarkovHead => "dspark-int8-markov-head",
            Self::AbsVq4d256ExpertsAndInt8MarkovHead => "dspark-absvq4d256+int8-markov",
        }
    }
}

/// One evaluation probe for DFly-2 draft-logit parity.
#[derive(Debug, Clone)]
pub struct Dfly2EvalProbe {
    pub anchor_tok: u32,
    pub anchor_pos: usize,
    pub target_last_hidden: Vec<f32>,
    pub target_contexts: Vec<Dfly2TargetLayerContext>,
}

/// One evaluation probe for DSpark draft-logit parity.
#[derive(Debug, Clone)]
pub struct DSparkEvalProbe {
    pub anchor_tok: u32,
    pub last_pos: usize,
    pub anchor_main_hidden: Vec<f32>,
}

/// Exact KL-Divergence and draft-token agreement report for DFly-2 or DSpark quantization.
#[derive(Debug, Clone)]
pub struct DrafterQuantEvalReport {
    pub drafter_name: String,
    pub variant_label: String,
    pub num_rounds: usize,
    pub num_slots: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub per_slot_mean_kl: Vec<f64>,
    pub top1_agree_pct: f64,
    pub top5_agree_pct: f64,
    pub per_slot_top1_agree_pct: Vec<f64>,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub size_reduction_pct: f64,
}

fn linear_weight_bytes(lin: &Dsv41LinearWeight) -> u64 {
    match lin {
        Dsv41LinearWeight::Bf16 { data, .. } => (data.len() as u64) * 2,
        Dsv41LinearWeight::Fp32 { data, .. } => (data.len() as u64) * 4,
        Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => (weight.len() + scale.len()) as u64,
    }
}

fn expert_weight_bytes(w: &Dsv41ExpertWeight) -> u64 {
    match w {
        Dsv41ExpertWeight::Bf16 { data, .. } => (data.len() as u64) * 2,
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => (weight.len() + weight_scale.len() + weight_scale_2.len() * 4) as u64,
        Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => (weight.len() + scale.len()) as u64,
        Dsv41ExpertWeight::AbsVq4d256 { codes, scales, .. }
        | Dsv41ExpertWeight::AbsVq4096 { codes, scales, .. } => {
            (codes.len() + scales.len() * 2) as u64
        }
    }
}

fn quantize_linear_bf16_to_fp8_if_qualifies(
    lin: &Dsv41LinearWeight,
    min_numel: usize,
) -> Result<Dsv41LinearWeight> {
    let Dsv41LinearWeight::Bf16 {
        data,
        out_dim,
        in_dim,
    } = lin
    else {
        return Ok(lin.clone());
    };
    if !in_dim.is_multiple_of(32) || out_dim.saturating_mul(*in_dim) < min_numel {
        return Ok(lin.clone());
    }
    let bytes: Vec<u8> = data.iter().flat_map(|b| b.to_le_bytes()).collect();
    let (q, s, _) = quantize_bf16_to_fp8_b32_ue8m0(&bytes, *out_dim, *in_dim)?;
    Ok(Dsv41LinearWeight::Fp8B32Ue8m0 {
        weight: q,
        scale: s,
        out_dim: *out_dim,
        in_dim: *in_dim,
    })
}

fn dfly2_weights_bytes(w: &Dfly2Weights) -> u64 {
    let mut total = 0u64;
    if let Some(ref mf) = w.mtp_fusion {
        total += linear_weight_bytes(&mf.eh_proj);
    }
    for l in &w.layers {
        total += linear_weight_bytes(&l.attn.wq_a)
            + linear_weight_bytes(&l.attn.wq_b)
            + linear_weight_bytes(&l.attn.wkv)
            + linear_weight_bytes(&l.attn.wo_a)
            + linear_weight_bytes(&l.attn.wo_b)
            + linear_weight_bytes(&l.ffn.gate_weight)
            + linear_weight_bytes(&l.ffn.shared_w1)
            + linear_weight_bytes(&l.ffn.shared_w2)
            + linear_weight_bytes(&l.ffn.shared_w3)
            + expert_weight_bytes(&l.ffn.experts_w1)
            + expert_weight_bytes(&l.ffn.experts_w2)
            + expert_weight_bytes(&l.ffn.experts_w3);
    }
    if let Some(ref hc) = w.hidden_correction {
        total += linear_weight_bytes(&hc.gate_proj)
            + linear_weight_bytes(&hc.up_proj)
            + linear_weight_bytes(&hc.down_proj);
        if let Some(ref a) = hc.attention {
            total += linear_weight_bytes(&a.q_in)
                + linear_weight_bytes(&a.wq_b)
                + linear_weight_bytes(&a.wo_a)
                + linear_weight_bytes(&a.wo_b);
            if let Some(ref kv) = a.kv_in {
                total += linear_weight_bytes(kv);
            }
            if let Some(ref bg) = a.block_gate {
                total += linear_weight_bytes(bg);
            }
        }
    }
    total
}

/// Applies `variant` in-memory to a cloned [`Dfly2Weights`].
pub fn quantize_dfly2_weights_in_memory(
    src: &Dfly2Weights,
    variant: Dfly2QuantEvalVariant,
    min_fp8_numel: usize,
) -> Result<Dfly2Weights> {
    let mut dst = src.clone();
    let do_fp8 = matches!(
        variant,
        Dfly2QuantEvalVariant::Fp8DenseOnly | Dfly2QuantEvalVariant::Fp8DenseAndAbsVq4d256Experts
    );
    let do_absvq = matches!(
        variant,
        Dfly2QuantEvalVariant::Fp8DenseAndAbsVq4d256Experts
            | Dfly2QuantEvalVariant::AbsVq4d256ExpertsOnly
    );
    let auto_quant = AutoAbsVqQuantizer::new(do_absvq);

    if do_fp8 {
        if let Some(ref mut mf) = dst.mtp_fusion {
            mf.eh_proj = quantize_linear_bf16_to_fp8_if_qualifies(&mf.eh_proj, min_fp8_numel)?;
        }
        if let Some(ref mut hc) = dst.hidden_correction {
            hc.gate_proj = quantize_linear_bf16_to_fp8_if_qualifies(&hc.gate_proj, min_fp8_numel)?;
            hc.up_proj = quantize_linear_bf16_to_fp8_if_qualifies(&hc.up_proj, min_fp8_numel)?;
            hc.down_proj = quantize_linear_bf16_to_fp8_if_qualifies(&hc.down_proj, min_fp8_numel)?;
            if let Some(ref mut a) = hc.attention {
                a.q_in = quantize_linear_bf16_to_fp8_if_qualifies(&a.q_in, min_fp8_numel)?;
                a.wq_b = quantize_linear_bf16_to_fp8_if_qualifies(&a.wq_b, min_fp8_numel)?;
                a.wo_a = quantize_linear_bf16_to_fp8_if_qualifies(&a.wo_a, min_fp8_numel)?;
                a.wo_b = quantize_linear_bf16_to_fp8_if_qualifies(&a.wo_b, min_fp8_numel)?;
                if let Some(ref mut kv) = a.kv_in {
                    *kv = quantize_linear_bf16_to_fp8_if_qualifies(kv, min_fp8_numel)?;
                }
                if let Some(ref mut bg) = a.block_gate {
                    *bg = quantize_linear_bf16_to_fp8_if_qualifies(bg, min_fp8_numel)?;
                }
            }
        }
    }

    for l in &mut dst.layers {
        if do_fp8 {
            l.attn.wq_a = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wq_a, min_fp8_numel)?;
            l.attn.wq_b = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wq_b, min_fp8_numel)?;
            l.attn.wkv = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wkv, min_fp8_numel)?;
            l.attn.wo_a = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wo_a, min_fp8_numel)?;
            l.attn.wo_b = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wo_b, min_fp8_numel)?;
            l.ffn.shared_w1 =
                quantize_linear_bf16_to_fp8_if_qualifies(&l.ffn.shared_w1, min_fp8_numel)?;
            l.ffn.shared_w2 =
                quantize_linear_bf16_to_fp8_if_qualifies(&l.ffn.shared_w2, min_fp8_numel)?;
            l.ffn.shared_w3 =
                quantize_linear_bf16_to_fp8_if_qualifies(&l.ffn.shared_w3, min_fp8_numel)?;
        }
        if do_absvq {
            l.ffn.experts_w1 = quantize_expert_slab_on_the_fly(
                &l.ffn.experts_w1,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
            l.ffn.experts_w2 = quantize_expert_slab_on_the_fly(
                &l.ffn.experts_w2,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
            l.ffn.experts_w3 = quantize_expert_slab_on_the_fly(
                &l.ffn.experts_w3,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
        }
    }
    Ok(dst)
}

/// Evaluates DFly-2 quantization (`KL(P_ref_draft || P_quant_draft)` and `Top-1 / Top-5` draft
/// token agreement) in memory against `ref_dfly2` across `probes`.
pub fn eval_dfly2_quant_in_memory(
    target_weights: Arc<Dsv41ModelWeights>,
    ref_dfly2: &Dfly2Weights,
    quant_dfly2_override: Option<Dfly2Weights>,
    variant: Dfly2QuantEvalVariant,
    probes: &[Dfly2EvalProbe],
    min_fp8_numel: usize,
) -> Result<DrafterQuantEvalReport> {
    ensure!(!probes.is_empty(), "probes must be non-empty");
    let bytes_before = dfly2_weights_bytes(ref_dfly2);
    let quant_dfly2 = match quant_dfly2_override {
        Some(w) => w,
        None => quantize_dfly2_weights_in_memory(ref_dfly2, variant, min_fp8_numel)?,
    };
    let bytes_after = dfly2_weights_bytes(&quant_dfly2);

    let ref_drafter = Dfly2Drafter::new(Arc::clone(&target_weights), ref_dfly2.clone())?;
    let quant_drafter = Dfly2Drafter::new(target_weights, quant_dfly2)?;
    let n_slots = ref_drafter.config().block_size - 1;

    let mut per_slot_kl_sum = vec![0.0_f64; n_slots];
    let mut per_slot_top1_hits = vec![0usize; n_slots];
    let mut total_kl = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut total_top1 = 0usize;
    let mut total_top5 = 0usize;
    let mut total_preds = 0usize;

    for probe in probes {
        let mut rng_r = 0u64;
        let mut rng_q = 0u64;
        let out_r = ref_drafter.draft_block(
            probe.anchor_tok,
            &probe.target_last_hidden,
            &probe.target_contexts,
            probe.anchor_pos,
            0.0,
            &mut rng_r,
        )?;
        let out_q = quant_drafter.draft_block(
            probe.anchor_tok,
            &probe.target_last_hidden,
            &probe.target_contexts,
            probe.anchor_pos,
            0.0,
            &mut rng_q,
        )?;
        for s in 0..n_slots {
            let (kl, t1, t5) = exact_kl_and_top_hits(&out_r.logits[s], &out_q.logits[s])?;
            per_slot_kl_sum[s] += kl;
            if t1 {
                per_slot_top1_hits[s] += 1;
                total_top1 += 1;
            }
            if t5 {
                total_top5 += 1;
            }
            total_kl += kl;
            max_kl = max_kl.max(kl);
            total_preds += 1;
        }
    }

    let rounds_f = probes.len() as f64;
    let preds_f = total_preds as f64;
    let size_reduction_pct = if bytes_before > 0 {
        100.0 * (1.0 - (bytes_after as f64) / (bytes_before as f64))
    } else {
        0.0
    };
    Ok(DrafterQuantEvalReport {
        drafter_name: "DFly-2".to_owned(),
        variant_label: variant.as_str().to_owned(),
        num_rounds: probes.len(),
        num_slots: n_slots,
        mean_kl: total_kl / preds_f,
        max_kl,
        per_slot_mean_kl: per_slot_kl_sum.into_iter().map(|v| v / rounds_f).collect(),
        top1_agree_pct: 100.0 * (total_top1 as f64) / preds_f,
        top5_agree_pct: 100.0 * (total_top5 as f64) / preds_f,
        per_slot_top1_agree_pct: per_slot_top1_hits
            .into_iter()
            .map(|h| 100.0 * (h as f64) / rounds_f)
            .collect(),
        bytes_before,
        bytes_after,
        size_reduction_pct,
    })
}

/// Evaluates DFly-2 quantization directly from disk directories (`target_dir` supplies ONLY
/// `embed` + `head`, `< 1.5 GiB` RAM, zero backbone layers loaded!).
///
/// If `quant_dfly2_dir` is `Some(dir)`, compares `ref_dfly2_dir` against the pre-packed
/// `pack_dfly2_dir` directory; otherwise quantizes `ref_dfly2_dir` on-the-fly with `variant`.
pub fn eval_dfly2_quant_dirs(
    target_dir: &Path,
    ref_dfly2_dir: &Path,
    quant_dfly2_dir: Option<&Path>,
    variant: Dfly2QuantEvalVariant,
    tokens: &[u32],
) -> Result<DrafterQuantEvalReport> {
    let target_cfg = Dsv41Config::from_dir(target_dir)?;
    let mut reader = SafetensorsShardIndex::open(target_dir)?;
    let embed = reader.load_linear("embed")?;
    let head = reader.load_linear("head")?;
    let target_stub = Arc::new(Dsv41ModelWeights {
        config: target_cfg.clone(),
        stage_start: 0,
        stage_end: 0,
        embed: Some(embed),
        layers: Vec::new(),
        norm: None,
        head: Some(head),
        mtp: Vec::new(),
        engram_token_map: None,
    });

    let ref_dfly2 = Dfly2Weights::load_dir(ref_dfly2_dir)?;
    let quant_override = quant_dfly2_dir.map(Dfly2Weights::load_dir).transpose()?;

    // Build deterministic realistic target hidden/KV probes from `tokens` + `embed`.
    let n_probes = tokens.len().clamp(1, 8);
    let d = ref_dfly2.config.hidden_size;
    let hd = ref_dfly2.config.head_dim;
    let n_layers = ref_dfly2.layers.len();
    let mut probes = Vec::with_capacity(n_probes);
    let emb_ref = target_stub.embed.as_ref().expect("embed present");

    for (p_idx, &tok) in tokens.iter().take(n_probes).enumerate() {
        let mut hidden = vec![0.0_f32; d];
        emb_ref.embed_row(tok as usize, &mut hidden)?;
        let n_keys = (p_idx + 4).min(16);
        let mut contexts = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let mut keys = vec![0.0_f32; n_keys * hd];
            for k in 0..n_keys {
                let src_tok = tokens[(p_idx + k) % tokens.len()];
                let mut row = vec![0.0_f32; d];
                emb_ref.embed_row(src_tok as usize, &mut row)?;
                let phase = ((l + 1) as f32) * 0.17;
                for j in 0..hd {
                    keys[k * hd + j] = row[(j * 7 + l * 13) % d] * (1.0 + phase);
                }
            }
            contexts.push(Dfly2TargetLayerContext {
                keys,
                num_keys: n_keys,
                head_dim: hd,
            });
        }
        probes.push(Dfly2EvalProbe {
            anchor_tok: tok,
            anchor_pos: p_idx + 1,
            target_last_hidden: hidden,
            target_contexts: contexts,
        });
    }

    eval_dfly2_quant_in_memory(
        target_stub,
        &ref_dfly2,
        quant_override,
        variant,
        &probes,
        DFLY2_DEFAULT_FP8_MIN_NUMEL,
    )
}

fn dspark_mtp_bytes(model: &Dsv41ModelWeights) -> u64 {
    let mut total = 0u64;
    for m in &model.mtp {
        if let Some(ref mp) = m.main_proj {
            total += linear_weight_bytes(mp);
        }
        total += linear_weight_bytes(&m.attn.wq_a)
            + linear_weight_bytes(&m.attn.wq_b)
            + linear_weight_bytes(&m.attn.wkv)
            + linear_weight_bytes(&m.attn.wo_a)
            + linear_weight_bytes(&m.attn.wo_b)
            + linear_weight_bytes(&m.ffn.gate_weight)
            + linear_weight_bytes(&m.ffn.shared_w1)
            + linear_weight_bytes(&m.ffn.shared_w2)
            + linear_weight_bytes(&m.ffn.shared_w3)
            + expert_weight_bytes(&m.ffn.experts_w1)
            + expert_weight_bytes(&m.ffn.experts_w2)
            + expert_weight_bytes(&m.ffn.experts_w3);
        if let Some(ref mh) = m.markov_head {
            total += linear_weight_bytes(&mh.embed) + linear_weight_bytes(&mh.head);
        }
    }
    total
}

/// Evaluates DSpark (`mtp.0..2`) quantization (`AbsVq4d256` experts and/or INT8 `markov_head`)
/// in memory, returning exact `KL(P_ref_draft || P_quant_draft)` and `Top-1 / Top-5` agreement.
#[expect(
    clippy::too_many_lines,
    reason = "quantizes MTP experts/markov_head, runs reference and quantized DSparkDrafter across probes, and aggregates exact per-slot KL & Top-1/Top-5"
)]
pub fn eval_dspark_quant_in_memory(
    ref_weights: &Arc<Dsv41ModelWeights>,
    variant: DSparkQuantEvalVariant,
    probes: &[DSparkEvalProbe],
) -> Result<DrafterQuantEvalReport> {
    ensure!(!probes.is_empty(), "probes must be non-empty");
    let bytes_before = dspark_mtp_bytes(ref_weights);

    let do_absvq = matches!(
        variant,
        DSparkQuantEvalVariant::AbsVq4d256Experts
            | DSparkQuantEvalVariant::AbsVq4d256ExpertsAndInt8MarkovHead
    );
    let do_int8_markov = matches!(
        variant,
        DSparkQuantEvalVariant::Int8MarkovHead
            | DSparkQuantEvalVariant::AbsVq4d256ExpertsAndInt8MarkovHead
    );

    let mut q_weights = (**ref_weights).clone();
    let auto_quant = AutoAbsVqQuantizer::new(do_absvq);
    let mut markov_saved_bytes = 0u64;

    for mtp_layer in &mut q_weights.mtp {
        if do_absvq {
            mtp_layer.ffn.experts_w1 = quantize_expert_slab_on_the_fly(
                &mtp_layer.ffn.experts_w1,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
            mtp_layer.ffn.experts_w2 = quantize_expert_slab_on_the_fly(
                &mtp_layer.ffn.experts_w2,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
            mtp_layer.ffn.experts_w3 = quantize_expert_slab_on_the_fly(
                &mtp_layer.ffn.experts_w3,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
        }
        if do_int8_markov && let Some(ref mut mh) = mtp_layer.markov_head {
            let orig_b = linear_weight_bytes(&mh.embed) + linear_weight_bytes(&mh.head);
            let int8_b = (mh.embed.out_dim() * mh.embed.in_dim()
                + mh.embed.out_dim() * 4
                + mh.head.out_dim() * mh.head.in_dim()
                + mh.head.out_dim() * 4) as u64;
            markov_saved_bytes += orig_b.saturating_sub(int8_b);
            mh.embed = simulate_linear_int8_per_row(&mh.embed);
            mh.head = simulate_linear_int8_per_row(&mh.head);
        }
    }

    // Compute realistic post-quant byte footprint (accounting for simulated INT8 markov_head being
    // stored as Fp32 in memory for exact dequantized evaluation).
    let raw_after = dspark_mtp_bytes(&q_weights);
    let bytes_after = if do_int8_markov {
        let mut markov_fp32_extra = 0u64;
        for (r_m, q_m) in ref_weights.mtp.iter().zip(&q_weights.mtp) {
            if let (Some(rmh), Some(qmh)) = (&r_m.markov_head, &q_m.markov_head) {
                let r_b = linear_weight_bytes(&rmh.embed) + linear_weight_bytes(&rmh.head);
                let q_b = linear_weight_bytes(&qmh.embed) + linear_weight_bytes(&qmh.head);
                markov_fp32_extra += q_b.saturating_sub(r_b);
            }
        }
        raw_after
            .saturating_sub(markov_fp32_extra)
            .saturating_sub(markov_saved_bytes)
    } else {
        raw_after
    };

    let ref_drafter = DSparkDrafter::new(Arc::clone(ref_weights))?;
    let quant_drafter = DSparkDrafter::new(Arc::new(q_weights))?;
    let mut ref_state = ref_drafter.new_state();
    let mut quant_state = quant_drafter.new_state();

    let n_slots = ref_weights.config.dspark_block_size;
    let mut per_slot_kl_sum = vec![0.0_f64; n_slots];
    let mut per_slot_top1_hits = vec![0usize; n_slots];
    let mut total_kl = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut total_top1 = 0usize;
    let mut total_top5 = 0usize;
    let mut total_preds = 0usize;

    for probe in probes {
        let mut rng_r = 0u64;
        let mut rng_q = 0u64;
        let out_r = ref_drafter.draft_block(
            &mut ref_state,
            probe.anchor_tok,
            &probe.anchor_main_hidden,
            probe.last_pos,
            0.0,
            None,
            &mut rng_r,
        )?;
        let out_q = quant_drafter.draft_block(
            &mut quant_state,
            probe.anchor_tok,
            &probe.anchor_main_hidden,
            probe.last_pos,
            0.0,
            None,
            &mut rng_q,
        )?;
        for s in 0..n_slots {
            let (kl, t1, t5) = exact_kl_and_top_hits(&out_r.logits[s], &out_q.logits[s])?;
            per_slot_kl_sum[s] += kl;
            if t1 {
                per_slot_top1_hits[s] += 1;
                total_top1 += 1;
            }
            if t5 {
                total_top5 += 1;
            }
            total_kl += kl;
            max_kl = max_kl.max(kl);
            total_preds += 1;
        }
    }

    let rounds_f = probes.len() as f64;
    let preds_f = total_preds as f64;
    let size_reduction_pct = if bytes_before > 0 {
        100.0 * (1.0 - (bytes_after as f64) / (bytes_before as f64))
    } else {
        0.0
    };
    Ok(DrafterQuantEvalReport {
        drafter_name: "DSpark".to_owned(),
        variant_label: variant.as_str().to_owned(),
        num_rounds: probes.len(),
        num_slots: n_slots,
        mean_kl: total_kl / preds_f,
        max_kl,
        per_slot_mean_kl: per_slot_kl_sum.into_iter().map(|v| v / rounds_f).collect(),
        top1_agree_pct: 100.0 * (total_top1 as f64) / preds_f,
        top5_agree_pct: 100.0 * (total_top5 as f64) / preds_f,
        per_slot_top1_agree_pct: per_slot_top1_hits
            .into_iter()
            .map(|h| 100.0 * (h as f64) / rounds_f)
            .collect(),
        bytes_before,
        bytes_after,
        size_reduction_pct,
    })
}

/// Evaluates DSpark (`mtp.0..2`) quantization directly from `model_dir` by loading ONLY
/// `embed`, `head`, and `mtp.*` (`< 4 GiB` RAM, zero backbone layers loaded!).
pub fn eval_dspark_quant_from_dir(
    model_dir: &Path,
    variant: DSparkQuantEvalVariant,
    tokens: &[u32],
) -> Result<DrafterQuantEvalReport> {
    let cfg = Dsv41Config::from_dir(model_dir)?;
    ensure!(
        cfg.dspark_block_size > 0 && cfg.num_nextn_predict_layers > 0,
        "{} does not configure DSpark MTP layers",
        model_dir.display()
    );
    let mut reader = SafetensorsShardIndex::open(model_dir)?;
    let embed = reader.load_linear("embed")?;
    let head = reader.load_linear("head")?;
    let n_mtp = cfg.num_nextn_predict_layers;
    let mut mtp = Vec::with_capacity(n_mtp);
    for m in 0..n_mtp {
        mtp.push(reader.load_single_mtp_layer(m, n_mtp, &cfg)?);
    }

    let d = cfg.hidden_size;
    let n_targets = cfg.dspark_target_layer_ids.len().max(1);
    let n_probes = tokens.len().clamp(1, 8);
    let mut probes = Vec::with_capacity(n_probes);
    for (p_idx, &tok) in tokens.iter().take(n_probes).enumerate() {
        let mut emb_row = vec![0.0_f32; d];
        embed.embed_row(tok as usize, &mut emb_row)?;
        let mut main_hidden = vec![0.0_f32; n_targets * d];
        for ti in 0..n_targets {
            let scale = 1.0 + 0.1 * (ti as f32);
            for j in 0..d {
                main_hidden[ti * d + j] = emb_row[(j + ti * 11) % d] * scale;
            }
        }
        probes.push(DSparkEvalProbe {
            anchor_tok: tok,
            last_pos: p_idx,
            anchor_main_hidden: main_hidden,
        });
    }

    let stub = Arc::new(Dsv41ModelWeights {
        config: cfg,
        stage_start: 0,
        stage_end: 0,
        embed: Some(embed),
        layers: Vec::new(),
        norm: None,
        head: Some(head),
        mtp,
        engram_token_map: None,
    });
    eval_dspark_quant_in_memory(&stub, variant, &probes)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::{Dsv41CaptureOpts, Dsv41CpuEngine, Dsv41RopeScaling, dfly2::Dfly2Config};

    /// 4-layer synthetic DeepSeek-V4.1 config with `hidden_size = 256` & `moe_intermediate_size = 256`
    /// (exact multiples of 256 for real `AbsVq4d256` / `AbsVq4096` / `AbsVq8d256` / `AbsVq8d16`!),
    /// Engram on layer 1, SWA (`win = 8`) + `r = 2` Compressor on layer 2 + `r = 1` on layer 3 +
    /// two-level candidate blocks + built-in DSpark `mtp.0..2`.
    fn synthetic_4layer_256_config() -> Dsv41Config {
        Dsv41Config {
            vocab_size: 64,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            image_token_id: 63,
            hidden_size: 256,
            moe_intermediate_size: 256,
            num_hidden_layers: 4,
            num_nextn_predict_layers: 2,
            num_attention_heads: 4,
            head_dim: 32,
            qk_rope_head_dim: 8,
            q_lora_rank: 32,
            o_lora_rank: 32,
            o_groups: 2,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 4096,
            sliding_window: 8,
            compress_ratios: vec![0, 0, 2, 2, 0, 0],
            kv_source_layer_ids: vec![2],
            index_source_layer_ids: vec![2, 3],
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            rope_scaling: Dsv41RopeScaling {
                original_max_position_embeddings: 65_536,
                factor: 16.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
            },
            index_n_heads: 4,
            index_head_dim: 16,
            index_topk: 6,
            candidate_source_layer_id: Some(2),
            candidate_topk_blocks: 3,
            candidate_block_size: 2,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            n_routed_experts: 4,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            scoring_func: Dsv41ScoringFunc::SqrtSoftplus,
            gate_temp: 1.0,
            norm_topk_prob: true,
            routed_scaling_factor: 1.5,
            swiglu_limit: 10.0,
            engram_layer_ids: vec![1],
            engram_num_embeddings: Vec::new(),
            engram_max_ngram_size: 3,
            engram_vocab_size: 16,
            engram_n_heads: 2,
            engram_head_dim: 32,
            engram_pad_token_id: 2,
            engram_compressed_vocab_size: 64,
            dspark_block_size: 4,
            dspark_noise_token_id: 62,
            dspark_target_layer_ids: vec![2, 3],
            dspark_markov_rank: 16,
            dspark_n_routed_experts: 4,
            dspark_num_experts_per_tok: 2,
        }
    }

    #[test]
    fn streaming_1layer_matches_full_cpu_engine_and_measures_quant_kl() {
        let cfg = synthetic_4layer_256_config();
        let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0x41_0001));
        // 14 tokens > sliding_window(8) so SWA ring wraps AND r=2 compressor + candidate blocks fire!
        let tokens: Vec<u32> = vec![0, 5, 11, 23, 7, 19, 31, 4, 15, 28, 9, 42, 3, 17];

        // 1. Full-model Dsv41CpuEngine reference forward pass.
        let engine = Dsv41CpuEngine::new(Arc::clone(&weights)).unwrap();
        let mut state = engine.new_state().unwrap();
        let capture = Dsv41CaptureOpts {
            full_logits: true,
            ..Dsv41CaptureOpts::default()
        };
        let full_out = engine
            .forward_tokens(&mut state, &tokens, 0, &capture)
            .unwrap();
        let full_logits = full_out.logits.expect("full logits");

        // 2. 1-layer-at-a-time streaming reference run.
        let ref_obj =
            Dsv41RefLogits::from_full_logits(&tokens, &full_logits, cfg.vocab_size, 64).unwrap();
        let (stream_ref_rep, stream_ref_logits) =
            eval_dsv41_streaming_weights(&weights, &tokens, None, Some(&ref_obj)).unwrap();

        let max_abs_diff = full_logits
            .iter()
            .zip(&stream_ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!(
            "[streaming parity] max_abs_diff={max_abs_diff:.3e}, ppl={:.4}, kl={:.6}, top1={:.1}%",
            stream_ref_rep.ppl,
            stream_ref_rep.mean_kl.unwrap(),
            stream_ref_rep.top1_agree_pct.unwrap()
        );
        assert!(
            max_abs_diff < 1e-5,
            "1-layer streaming logits diverged from Dsv41CpuEngine: max_abs_diff={max_abs_diff}"
        );
        assert!(
            stream_ref_rep.mean_kl.unwrap() < 1e-7,
            "expected KL ~= 0.0 for reference, got {}",
            stream_ref_rep.mean_kl.unwrap()
        );
        assert!(
            (stream_ref_rep.top1_agree_pct.unwrap() - 100.0).abs() < 1e-9,
            "expected Top-1 == 100.0%, got {}",
            stream_ref_rep.top1_agree_pct.unwrap()
        );

        // 3. Compact Dsv41RefLogits binary save/load round-trip.
        let tmp = tempfile::tempdir().unwrap();
        let ref_path = tmp.path().join("ref_logits.bin");
        ref_obj.save(&ref_path).unwrap();
        let loaded_ref = Dsv41RefLogits::load(&ref_path).unwrap();
        assert_eq!(loaded_ref.tokens, tokens);
        assert_eq!(loaded_ref.vocab_size, cfg.vocab_size);
        let rt_metrics = compare_logits_against_ref(&loaded_ref, &stream_ref_logits).unwrap();
        assert!(rt_metrics.mean_kl < 1e-7);
        assert!((rt_metrics.top1_agree_pct - 100.0).abs() < 1e-9);

        // 4. On-the-fly quantized `Spark2x3Bpw` (AbsVq4d256), `DenseNvfp4Only`, and `Spark1xExtreme`.
        for ov in [
            Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark2x3Bpw,
                dense_nvfp4: false,
            },
            Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark2xHeavy26Bpw,
                dense_nvfp4: false,
            },
            Dsv41EvalQuantOverride::DenseNvfp4Only,
            Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark1xExtreme,
                dense_nvfp4: true,
            },
        ] {
            let (rep, _) =
                eval_dsv41_streaming_weights(&weights, &tokens, Some(&ov), Some(&loaded_ref))
                    .unwrap();
            let kl = rep.mean_kl.unwrap();
            let top1 = rep.top1_agree_pct.unwrap();
            let dppl = rep.delta_ppl.unwrap();
            eprintln!(
                "[streaming quant] {}: ppl={:.4} (delta={:+.4}), mean_kl={:.6}, max_kl={:.6}, top1={:.1}%, top5={:.1}%",
                rep.label,
                rep.ppl,
                dppl,
                kl,
                rep.max_kl.unwrap(),
                top1,
                rep.top5_agree_pct.unwrap()
            );
            assert!(
                kl.is_finite() && kl > 0.0,
                "expected finite nonzero KL for {}",
                rep.label
            );
            assert!(rep.ppl.is_finite() && rep.ppl > 0.0);
            assert!((0.0..=100.0).contains(&top1));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs full 40-layer DeepSeek-V4.1 config and checks size estimates across all 6 recipes"
    )]
    fn size_estimator_matches_real_dsv41_40layer_budgets() {
        let cfg = Dsv41Config {
            vocab_size: 129_280,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            image_token_id: 129_264,
            hidden_size: 5120,
            moe_intermediate_size: 2304,
            num_hidden_layers: 40,
            num_nextn_predict_layers: 3,
            num_attention_heads: 64,
            head_dim: 512,
            qk_rope_head_dim: 64,
            q_lora_rank: 1280,
            o_lora_rank: 1024,
            o_groups: 8,
            rms_norm_eps: 1e-20,
            max_position_embeddings: 1_048_576,
            sliding_window: 128,
            compress_ratios: vec![1; 40],
            kv_source_layer_ids: vec![2, 8, 14, 20],
            index_source_layer_ids: vec![2, 8, 14, 20, 24, 28, 32, 36],
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            rope_scaling: Dsv41RopeScaling::default(),
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 512,
            candidate_source_layer_id: Some(20),
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            n_routed_experts: 384,
            n_shared_experts: 1,
            num_experts_per_tok: 6,
            scoring_func: Dsv41ScoringFunc::SqrtSoftplus,
            gate_temp: 1.0,
            norm_topk_prob: true,
            routed_scaling_factor: 1.5,
            swiglu_limit: 10.0,
            engram_layer_ids: vec![1, 14],
            engram_num_embeddings: Vec::new(),
            engram_max_ngram_size: 4,
            engram_vocab_size: 129_280,
            engram_n_heads: 8,
            engram_head_dim: 128,
            engram_pad_token_id: 2,
            engram_compressed_vocab_size: 99_092,
            dspark_block_size: 5,
            dspark_noise_token_id: 128_799,
            dspark_target_layer_ids: vec![28, 32, 36],
            dspark_markov_rank: 256,
            dspark_n_routed_experts: 128,
            dspark_num_experts_per_tok: 6,
        };

        let s_ref = estimate_dsv41_size(&cfg, None, None);
        let s_3bpw = estimate_dsv41_size(
            &cfg,
            Some(&Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark2x3Bpw,
                dense_nvfp4: false,
            }),
            None,
        );
        let s_bh = estimate_dsv41_size(
            &cfg,
            Some(&Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark2xBackHeavy,
                dense_nvfp4: false,
            }),
            None,
        );
        let s_heavy = estimate_dsv41_size(
            &cfg,
            Some(&Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark2xHeavy26Bpw,
                dense_nvfp4: false,
            }),
            None,
        );
        let s_dense_nv = estimate_dsv41_size(
            &cfg,
            Some(&Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark2xDenseNvfp4,
                dense_nvfp4: true,
            }),
            None,
        );
        let s_24asym = estimate_dsv41_size(
            &cfg,
            Some(&Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark2x24BpwAsym,
                dense_nvfp4: false,
            }),
            None,
        );
        let s_1x_2bpw = estimate_dsv41_size(
            &cfg,
            Some(&Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark1x2Bpw,
                dense_nvfp4: true,
            }),
            None,
        );
        let s_1x = estimate_dsv41_size(
            &cfg,
            Some(&Dsv41EvalQuantOverride::Recipe {
                recipe: Dsv41PackRecipe::Spark1xExtreme,
                dense_nvfp4: true,
            }),
            None,
        );

        assert!((s_ref.moe_total_gib - 284.77).abs() < 0.5);
        assert!((s_3bpw.moe_total_gib - 193.80).abs() < 0.5);
        assert!((s_bh.moe_total_gib - 198.42).abs() < 0.5);
        assert!((s_heavy.moe_total_gib - 187.88).abs() < 0.5);
        assert!(
            (s_24asym.moe_total_gib - 151.61).abs() < 0.5,
            "spark-2x-2.4bpw-asym MoE {:.2} GiB != ~151.61 GiB",
            s_24asym.moe_total_gib
        );
        assert!(
            (s_24asym.avg_moe_bpw - 2.3958).abs() < 0.002,
            "spark-2x-2.4bpw-asym avg_moe_bpw {:.4} != 2.3958",
            s_24asym.avg_moe_bpw
        );
        assert!(
            (s_3bpw.estimated_total_gib - s_24asym.estimated_total_gib - 42.19).abs() < 0.5,
            "spark-2x-2.4bpw-asym should be ~42.2 GiB smaller than spark-2x-3bpw (got {:.2} vs {:.2})",
            s_24asym.estimated_total_gib,
            s_3bpw.estimated_total_gib
        );
        assert!(
            (s_1x_2bpw.moe_total_gib - 130.52).abs() < 0.5,
            "spark-1x-2bpw MoE {:.2} GiB != ~130.52 GiB",
            s_1x_2bpw.moe_total_gib
        );
        assert!(
            s_1x_2bpw.estimated_total_gib < 146.0 && s_1x_2bpw.estimated_total_gib > 135.0,
            "spark-1x-2bpw total {:.2} GiB out of expected ~144 GiB budget",
            s_1x_2bpw.estimated_total_gib
        );
        assert!(
            s_heavy.stage1_gib < s_bh.stage1_gib - 10.0,
            "spark-2x-heavy-2.6bpw should save > 10 GiB on Spark B vs backheavy"
        );
        assert!(
            s_dense_nv.active_bytes_per_tok < s_bh.active_bytes_per_tok,
            "dense NVFP4 must reduce active bytes/tok"
        );
        assert!(
            s_1x.estimated_total_gib < 126.0,
            "spark-1x-extreme ({:.1} GiB) must fit 1x 128 GiB Spark / Axiom M5 Max",
            s_1x.estimated_total_gib
        );
    }

    #[test]
    fn drafter_quant_evaluators_measure_dfly2_and_dspark_kl_and_agreement() {
        let cfg = synthetic_4layer_256_config();
        let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0x41_0002));
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;

        // 1. DSpark quantization eval (AbsVq4d256 experts + INT8 markov_head).
        let n_targets = cfg.dspark_target_layer_ids.len();
        let dspark_probes: Vec<DSparkEvalProbe> = (0..4usize)
            .map(|p| {
                let mut h = vec![0.0_f32; n_targets * d];
                for (i, slot) in h.iter_mut().enumerate() {
                    *slot = (((i + p * 7) % 19) as f32 - 9.0) * 0.05;
                }
                DSparkEvalProbe {
                    anchor_tok: (p as u32 + 3) % (cfg.vocab_size as u32),
                    last_pos: p,
                    anchor_main_hidden: h,
                }
            })
            .collect();
        for variant in [
            DSparkQuantEvalVariant::AbsVq4d256Experts,
            DSparkQuantEvalVariant::Int8MarkovHead,
            DSparkQuantEvalVariant::AbsVq4d256ExpertsAndInt8MarkovHead,
        ] {
            let rep = eval_dspark_quant_in_memory(&weights, variant, &dspark_probes).unwrap();
            eprintln!(
                "[dspark quant] {}: mean_kl={:.6}, top1={:.1}%, shrink={:.1}%",
                rep.variant_label, rep.mean_kl, rep.top1_agree_pct, rep.size_reduction_pct
            );
            assert!(rep.mean_kl.is_finite() && rep.mean_kl > 0.0);
            assert_eq!(rep.num_slots, cfg.dspark_block_size);
            assert!(rep.bytes_after < rep.bytes_before);
        }

        // 2. DFly-2 quantization eval (FP8-B32 dense + optional AbsVq4d256 experts).
        let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![2, 3]);
        let dfly_w = Dfly2Weights::new_synthetic(&dfly_cfg, 0xdf_0001);
        let dfly_probes: Vec<Dfly2EvalProbe> = (0..3usize)
            .map(|p| Dfly2EvalProbe {
                anchor_tok: (p as u32 + 5) % (cfg.vocab_size as u32),
                anchor_pos: p + 1,
                target_last_hidden: (0..d)
                    .map(|i| (((i + p * 13) % 23) as f32 - 11.0) * 0.04)
                    .collect(),
                target_contexts: (0..dfly_cfg.num_draft_layers)
                    .map(|l| Dfly2TargetLayerContext {
                        keys: (0..4 * hd)
                            .map(|i| (((i + l * 5 + p) % 17) as f32 - 8.0) * 0.05)
                            .collect(),
                        num_keys: 4,
                        head_dim: hd,
                    })
                    .collect(),
            })
            .collect();

        // Use min_fp8_numel = 1024 so synthetic 256x256 linears exercise FP8-B32 quantization!
        for variant in [
            Dfly2QuantEvalVariant::Fp8DenseOnly,
            Dfly2QuantEvalVariant::Fp8DenseAndAbsVq4d256Experts,
        ] {
            let rep = eval_dfly2_quant_in_memory(
                Arc::clone(&weights),
                &dfly_w,
                None,
                variant,
                &dfly_probes,
                1024,
            )
            .unwrap();
            eprintln!(
                "[dfly2 quant] {}: mean_kl={:.6}, top1={:.1}%, shrink={:.1}%",
                rep.variant_label, rep.mean_kl, rep.top1_agree_pct, rep.size_reduction_pct
            );
            assert!(rep.mean_kl.is_finite() && rep.mean_kl > 0.0);
            assert_eq!(rep.num_slots, dfly_cfg.block_size - 1);
            assert!(rep.bytes_after < rep.bytes_before);
        }
    }

    #[test]
    fn multi_recipe_single_pass_matches_independent_runs_cpu() {
        let cfg = synthetic_4layer_256_config();
        let weights = Dsv41ModelWeights::new_synthetic(&cfg, 0x41_0003);
        let tokens: Vec<u32> = vec![0, 5, 11, 23, 7, 19, 31, 4, 15, 28, 9, 42, 3, 17];

        let recipe_names = [
            "raw",
            "spark-2x-3bpw",
            "spark-2x-backheavy",
            "spark-2x-heavy-2.6bpw",
            "dense-nvfp4-only",
            "spark-2x-dense-nvfp4",
            "spark-1x-2bpw",
            "spark-1x-extreme",
        ];
        let recipes: Vec<Option<Dsv41EvalQuantOverride>> = recipe_names
            .iter()
            .map(|name| Dsv41EvalQuantOverride::parse(name).unwrap())
            .collect();

        let (multi_reps, multi_logits) =
            eval_dsv41_multi_recipe_weights(&weights, &tokens, &recipes, None, false).unwrap();
        assert_eq!(multi_reps.len(), recipes.len());

        let ref_obj =
            Dsv41RefLogits::from_full_logits(&tokens, &multi_logits[0], cfg.vocab_size, 64)
                .unwrap();

        for (i, ov) in recipes.iter().enumerate() {
            let (single_rep, single_logits) =
                eval_dsv41_streaming_weights(&weights, &tokens, ov.as_ref(), Some(&ref_obj))
                    .unwrap();
            let max_diff = multi_logits[i]
                .iter()
                .zip(&single_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "multi-recipe CPU logits for `{}` diverged from single-recipe run: max_diff={max_diff}",
                recipe_names[i]
            );
            assert!(
                (multi_reps[i].ppl - single_rep.ppl).abs() < 1e-6,
                "PPL mismatch for `{}`: {} vs {}",
                recipe_names[i],
                multi_reps[i].ppl,
                single_rep.ppl
            );
            assert!(
                (multi_reps[i].mean_kl.unwrap() - single_rep.mean_kl.unwrap()).abs() < 1e-7,
                "KL mismatch for `{}`",
                recipe_names[i]
            );
        }

        let table = format_multi_recipe_table(&multi_reps);
        eprintln!("\n[multi-recipe CPU table]\n{table}");
        assert!(table.contains("recipe"));
        assert!(table.contains("spark-2x-3bpw"));
        assert!(table.contains("spark-1x-2bpw"));
        assert!(table.contains("spark-1x-extreme"));
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn gpu_1layer_streaming_matches_cpu_and_multi_recipe_matches_single() {
        use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaOptions};

        let cfg = synthetic_4layer_256_config();
        let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0x41_0004));
        // 14 tokens > sliding_window(8) so SWA wrap + r=2 compressor + candidate blocks all run!
        let tokens: Vec<u32> = vec![0, 5, 11, 23, 7, 19, 31, 4, 15, 28, 9, 42, 3, 17];

        // 1. CPU reference streaming run.
        let (cpu_ref_rep, cpu_ref_logits) =
            eval_dsv41_streaming_weights(&weights, &tokens, None, None).unwrap();
        let cpu_ref_obj =
            Dsv41RefLogits::from_full_logits(&tokens, &cpu_ref_logits, cfg.vocab_size, 64).unwrap();

        // 2. Full Dsv41CudaEngine (BF16 KV & BF16 head) vs 1-layer GPU streaming.
        let opts = Dsv41CudaOptions {
            kv_nvfp4: false,
            int8_lm_head: false,
            host_embed: true,
        };
        let full_cuda = Dsv41CudaEngine::new_with_options(Arc::clone(&weights), 0, opts).unwrap();
        let mut cuda_state = full_cuda.new_state().unwrap();
        let full_cuda_logits = full_cuda
            .forward_tokens_cuda(
                &mut cuda_state,
                &tokens,
                0,
                &Dsv41CaptureOpts {
                    full_logits: true,
                    ..Dsv41CaptureOpts::default()
                },
            )
            .unwrap()
            .logits
            .expect("full cuda logits");

        let (gpu_ref_rep, gpu_ref_logits) =
            eval_dsv41_streaming_weights_gpu(&weights, &tokens, None, Some(&cpu_ref_obj)).unwrap();

        let gpu_vs_full_cuda_diff = gpu_ref_logits
            .iter()
            .zip(&full_cuda_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let gpu_vs_cpu_kl = gpu_ref_rep.mean_kl.unwrap();
        let gpu_vs_cpu_top1 = gpu_ref_rep.top1_agree_pct.unwrap();
        eprintln!(
            "[gpu streaming parity] gpu_vs_full_cuda_max_diff={gpu_vs_full_cuda_diff:.3e}, \
             gpu_vs_cpu_kl={gpu_vs_cpu_kl:.6}, gpu_vs_cpu_top1={gpu_vs_cpu_top1:.1}%, \
             cpu_ppl={:.4}, gpu_ppl={:.4}",
            cpu_ref_rep.ppl, gpu_ref_rep.ppl
        );
        assert!(
            gpu_vs_full_cuda_diff < 1e-4,
            "GPU 1-layer streaming diverged from full Dsv41CudaEngine: max_diff={gpu_vs_full_cuda_diff}"
        );
        assert!(
            gpu_vs_cpu_kl < 1e-4,
            "GPU 1-layer streaming KL vs CPU too large: {gpu_vs_cpu_kl}"
        );
        assert!(
            (gpu_vs_cpu_top1 - 100.0).abs() < 1e-9,
            "GPU 1-layer streaming Top-1 vs CPU expected 100%, got {gpu_vs_cpu_top1}%"
        );

        // 3. Single-pass GPU multi-recipe sweep across all 7 recipes vs independent single-recipe GPU runs.
        let recipe_names = [
            "raw",
            "spark-2x-3bpw",
            "spark-2x-backheavy",
            "spark-2x-heavy-2.6bpw",
            "dense-nvfp4-only",
            "spark-2x-dense-nvfp4",
            "spark-1x-2bpw",
            "spark-1x-extreme",
        ];
        let recipes: Vec<Option<Dsv41EvalQuantOverride>> = recipe_names
            .iter()
            .map(|name| Dsv41EvalQuantOverride::parse(name).unwrap())
            .collect();

        let (multi_reps, multi_logits) =
            eval_dsv41_multi_recipe_weights(&weights, &tokens, &recipes, None, true).unwrap();
        assert_eq!(multi_reps.len(), recipes.len());

        let gpu_ref_obj =
            Dsv41RefLogits::from_full_logits(&tokens, &multi_logits[0], cfg.vocab_size, 64)
                .unwrap();
        for (i, ov) in recipes.iter().enumerate() {
            let (single_rep, single_logits) = eval_dsv41_streaming_weights_gpu(
                &weights,
                &tokens,
                ov.as_ref(),
                Some(&gpu_ref_obj),
            )
            .unwrap();
            let max_diff = multi_logits[i]
                .iter()
                .zip(&single_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "GPU multi-recipe logits for `{}` diverged from single-recipe GPU run: max_diff={max_diff}",
                recipe_names[i]
            );
            assert!(
                (multi_reps[i].ppl - single_rep.ppl).abs() < 1e-5,
                "GPU PPL mismatch for `{}`: {} vs {}",
                recipe_names[i],
                multi_reps[i].ppl,
                single_rep.ppl
            );
            assert!(
                (multi_reps[i].mean_kl.unwrap() - single_rep.mean_kl.unwrap()).abs() < 1e-6,
                "GPU KL mismatch for `{}`",
                recipe_names[i]
            );
        }

        let table = format_multi_recipe_table(&multi_reps);
        eprintln!("\n[multi-recipe GPU table]\n{table}");
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn gpu_absvq8d_on_the_fly_speed_and_sqnr() {
        let auto_quant = AutoAbsVqQuantizer::new(true);
        // 32 experts x 2304 x 5120 = 1/12th of a full 748B layer (384 experts) ->
        // fast to run in CI while accurately measuring full-SM RTX 5090 throughput.
        let n_experts = 32usize;
        let out_dim = 2304usize;
        let in_dim = 5120usize;
        let q_bytes = n_experts * out_dim * (in_dim / 2);
        let s_bytes = n_experts * out_dim * (in_dim / 16);
        let weight = vec![0x35u8; q_bytes];
        let weight_scale = vec![0x38u8; s_bytes];
        let weight_scale_2 = vec![0.75f32; n_experts];
        let slab = Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            num_experts: n_experts,
            out_dim,
            in_dim,
        };

        // Warmup JIT/cubin load.
        let _ = quantize_expert_slab_on_the_fly(
            &slab,
            MoeMatrixFormat::AbsVq8d16,
            8,
            &auto_quant,
            Some(&{
                let mut m = vec![false; n_experts];
                m[0] = true;
                m
            }),
            None,
        )
        .unwrap();

        let t0 = Instant::now();
        let enc_16 = encode_expert_slab_absvq_on_the_fly(
            &slab,
            MoeMatrixFormat::AbsVq8d16,
            8,
            &auto_quant,
            None,
            None,
        )
        .unwrap();
        let dt_8d16_enc_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let enc_256 = encode_expert_slab_absvq_on_the_fly(
            &slab,
            MoeMatrixFormat::AbsVq8d256,
            8,
            &auto_quant,
            None,
            None,
        )
        .unwrap();
        let dt_8d256_enc_ms = t1.elapsed().as_secs_f64() * 1e3;

        let mut cfg_tiny = synthetic_4layer_256_config();
        cfg_tiny.engram_layer_ids.clear();
        let cuda_eval = Dsv41CudaStreamEval::new(&cfg_tiny, &[0, 1], None, 0).unwrap();
        let t_deq16 = Instant::now();
        let gpu_16 = cuda_eval
            .upload_absvq8d_as_bf16(
                &enc_16.codes,
                &enc_16.scales,
                true,
                n_experts,
                None,
                out_dim,
                in_dim,
                8,
            )
            .unwrap();
        let dt_8d16_deq_ms = t_deq16.elapsed().as_secs_f64() * 1e3;
        drop(gpu_16);

        let t_deq256 = Instant::now();
        let gpu_256 = cuda_eval
            .upload_absvq8d_as_bf16(
                &enc_256.codes,
                &enc_256.scales,
                false,
                n_experts,
                None,
                out_dim,
                in_dim,
                8,
            )
            .unwrap();
        let dt_8d256_deq_ms = t_deq256.elapsed().as_secs_f64() * 1e3;
        drop(gpu_256);

        let t2 = Instant::now();
        let q_4096 = quantize_expert_slab_on_the_fly(
            &slab,
            MoeMatrixFormat::AbsVq4096,
            8,
            &auto_quant,
            None,
            None,
        )
        .unwrap();
        let dt_4096_ms = t2.elapsed().as_secs_f64() * 1e3;
        assert!(matches!(q_4096, Dsv41ExpertWeight::AbsVq4096 { .. }));
        drop(q_4096);

        let scale = 384.0 / (n_experts as f64);
        let dt_8d16_total = dt_8d16_enc_ms + dt_8d16_deq_ms;
        let dt_8d256_total = dt_8d256_enc_ms + dt_8d256_deq_ms;
        let est_extreme_layer_s = ((2.0 * dt_8d16_total + dt_8d256_total) * scale) / 1e3;
        eprintln!(
            "[gpu_absvq8d_speed] 32x2304x5120: 8d16={dt_8d16_enc_ms:.1}+{dt_8d16_deq_ms:.1} ms (384e={:.0} ms), \
             8d256={dt_8d256_enc_ms:.1}+{dt_8d256_deq_ms:.1} ms (384e={:.0} ms), \
             4096={dt_4096_ms:.1} ms (384e={:.0} ms) -> \
             est full-384e spark-1x-extreme (w1+w3+w2)={est_extreme_layer_s:.2} s/layer",
            dt_8d16_total * scale,
            dt_8d256_total * scale,
            dt_4096_ms * scale,
        );
        assert!(
            est_extreme_layer_s < 10.0,
            "unexpectedly slow spark-1x-extreme: {est_extreme_layer_s:.2} s/layer"
        );
    }

    /// Writes a full synthetic 4-layer `Dsv41ModelWeights` (with NVFP4 per-expert routed slabs)
    /// to `dir` so both `eval_dsv41_multi_recipe_streaming` and `pack_dsv41_checkpoint --ldlq`
    /// can be tested end-to-end on disk.
    #[expect(
        clippy::too_many_lines,
        reason = "serializes synthetic 4-layer DeepSeek-V4.1 checkpoint tensors + config.json for end-to-end streaming eval & LDLQ pack tests"
    )]
    fn write_synthetic_4layer_nvfp4_dir(model: &Dsv41ModelWeights, dir: &Path) {
        use crate::dsv41::weights::Dsv41LinearWeight;
        fs::create_dir_all(dir).unwrap();
        let cfg = &model.config;
        let mut tc = serde_json::Map::new();
        tc.insert("vocab_size".into(), cfg.vocab_size.into());
        tc.insert("bos_token_id".into(), cfg.bos_token_id.into());
        tc.insert("eos_token_id".into(), cfg.eos_token_id.into());
        tc.insert("pad_token_id".into(), cfg.pad_token_id.into());
        tc.insert("image_token_id".into(), cfg.image_token_id.into());
        tc.insert("hidden_size".into(), cfg.hidden_size.into());
        tc.insert(
            "moe_intermediate_size".into(),
            cfg.moe_intermediate_size.into(),
        );
        tc.insert("num_hidden_layers".into(), cfg.num_hidden_layers.into());
        tc.insert("num_nextn_predict_layers".into(), 0.into());
        tc.insert("num_attention_heads".into(), cfg.num_attention_heads.into());
        tc.insert("head_dim".into(), cfg.head_dim.into());
        tc.insert("qk_rope_head_dim".into(), cfg.qk_rope_head_dim.into());
        tc.insert("q_lora_rank".into(), cfg.q_lora_rank.into());
        tc.insert("o_lora_rank".into(), cfg.o_lora_rank.into());
        tc.insert("o_groups".into(), cfg.o_groups.into());
        tc.insert("rms_norm_eps".into(), cfg.rms_norm_eps.into());
        tc.insert(
            "max_position_embeddings".into(),
            cfg.max_position_embeddings.into(),
        );
        tc.insert("sliding_window".into(), cfg.sliding_window.into());
        tc.insert(
            "compress_ratios".into(),
            serde_json::to_value(&cfg.compress_ratios).unwrap(),
        );
        tc.insert(
            "kv_source_layer_ids".into(),
            serde_json::to_value(&cfg.kv_source_layer_ids).unwrap(),
        );
        tc.insert(
            "index_source_layer_ids".into(),
            serde_json::to_value(&cfg.index_source_layer_ids).unwrap(),
        );
        tc.insert("rope_theta".into(), cfg.rope_theta.into());
        tc.insert("compress_rope_theta".into(), cfg.compress_rope_theta.into());
        tc.insert("index_n_heads".into(), cfg.index_n_heads.into());
        tc.insert("index_head_dim".into(), cfg.index_head_dim.into());
        tc.insert("index_topk".into(), cfg.index_topk.into());
        tc.insert(
            "candidate_source_layer_id".into(),
            serde_json::to_value(cfg.candidate_source_layer_id).unwrap(),
        );
        tc.insert(
            "candidate_topk_blocks".into(),
            cfg.candidate_topk_blocks.into(),
        );
        tc.insert(
            "candidate_block_size".into(),
            cfg.candidate_block_size.into(),
        );
        tc.insert("hc_mult".into(), cfg.hc_mult.into());
        tc.insert("hc_sinkhorn_iters".into(), cfg.hc_sinkhorn_iters.into());
        tc.insert("hc_eps".into(), cfg.hc_eps.into());
        tc.insert("n_routed_experts".into(), cfg.n_routed_experts.into());
        tc.insert("n_shared_experts".into(), cfg.n_shared_experts.into());
        tc.insert("num_experts_per_tok".into(), cfg.num_experts_per_tok.into());
        tc.insert("scoring_func".into(), "sqrtsoftplus".into());
        tc.insert("gate_temp".into(), cfg.gate_temp.into());
        tc.insert("norm_topk_prob".into(), cfg.norm_topk_prob.into());
        tc.insert(
            "routed_scaling_factor".into(),
            cfg.routed_scaling_factor.into(),
        );
        tc.insert("swiglu_limit".into(), cfg.swiglu_limit.into());
        tc.insert(
            "engram_layer_ids".into(),
            serde_json::Value::Array(Vec::new()),
        );
        let cfg_json = serde_json::json!({
            "model_type": "deepseek_v41",
            "text_config": serde_json::Value::Object(tc),
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_json).unwrap(),
        )
        .unwrap();

        let mut entries: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let push_f32 =
            |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, v: &[f32]| {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                entries.push((name, "F32".to_owned(), vec![v.len()], bytes));
            };
        let push_lin = |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                        prefix: &str,
                        lin: &Dsv41LinearWeight| {
            let f = dequant_linear_to_f32(lin);
            let b: Vec<u8> = f
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            entries.push((
                format!("{prefix}.weight"),
                "BF16".to_owned(),
                vec![lin.out_dim(), lin.in_dim()],
                b,
            ));
        };
        let push_hc = |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                       prefix: &str,
                       hc: &crate::dsv41::weights::Dsv41HcWeights| {
            push_f32(entries, format!("{prefix}_fn"), &hc.fn_w);
            push_f32(entries, format!("{prefix}_base"), &hc.base);
            push_f32(entries, format!("{prefix}_scale"), &hc.scale);
        };
        let push_experts_nvfp4 = |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                                  layer_id: usize,
                                  proj: &str,
                                  ew: &Dsv41ExpertWeight| {
            let n_exp = ew.num_experts();
            let out_d = ew.out_dim();
            let in_d = ew.in_dim();
            let mut bf16_all = vec![0u16; n_exp * out_d * in_d];
            let mut frow = vec![0.0f32; in_d];
            for e in 0..n_exp {
                for r in 0..out_d {
                    dequant_expert_row_to_f32(ew, e, r, &mut frow);
                    let gr = e * out_d + r;
                    for (dst, &v) in bf16_all[gr * in_d..(gr + 1) * in_d].iter_mut().zip(&frow) {
                        *dst = bf16::from_f32(v).to_bits();
                    }
                }
            }
            let (q, s, g2) = encode_bf16_experts_to_nvfp4(&bf16_all, n_exp, out_d, in_d);
            let q_exp = out_d * (in_d / 2);
            let s_exp = out_d * (in_d / 16);
            for e in 0..n_exp {
                entries.push((
                    format!("layers.{layer_id}.ffn.experts.{e}.{proj}.weight"),
                    "U8".to_owned(),
                    vec![out_d, in_d / 2],
                    q[e * q_exp..(e + 1) * q_exp].to_vec(),
                ));
                entries.push((
                    format!("layers.{layer_id}.ffn.experts.{e}.{proj}.weight_scale"),
                    "F8_E4M3".to_owned(),
                    vec![out_d, in_d / 16],
                    s[e * s_exp..(e + 1) * s_exp].to_vec(),
                ));
                entries.push((
                    format!("layers.{layer_id}.ffn.experts.{e}.{proj}.weight_scale_2"),
                    "F32".to_owned(),
                    vec![1],
                    g2[e].to_le_bytes().to_vec(),
                ));
            }
        };

        push_lin(&mut entries, "embed", model.embed.as_ref().unwrap());
        push_f32(
            &mut entries,
            "norm.weight".to_owned(),
            model.norm.as_ref().unwrap(),
        );
        push_lin(&mut entries, "head", model.head.as_ref().unwrap());

        for lw in &model.layers {
            let l = lw.layer_id;
            let p = format!("layers.{l}");
            push_hc(&mut entries, &format!("{p}.hc_attn"), &lw.hc_attn);
            push_hc(&mut entries, &format!("{p}.hc_ffn"), &lw.hc_ffn);
            push_f32(&mut entries, format!("{p}.attn_norm.weight"), &lw.attn_norm);
            push_f32(&mut entries, format!("{p}.ffn_norm.weight"), &lw.ffn_norm);
            push_f32(
                &mut entries,
                format!("{p}.attn.attn_sink"),
                &lw.attn.attn_sink,
            );
            push_lin(&mut entries, &format!("{p}.attn.wq_a"), &lw.attn.wq_a);
            push_f32(
                &mut entries,
                format!("{p}.attn.q_norm.weight"),
                &lw.attn.q_norm,
            );
            push_lin(&mut entries, &format!("{p}.attn.wq_b"), &lw.attn.wq_b);
            push_lin(&mut entries, &format!("{p}.attn.wkv"), &lw.attn.wkv);
            push_f32(
                &mut entries,
                format!("{p}.attn.kv_norm.weight"),
                &lw.attn.kv_norm,
            );
            push_lin(&mut entries, &format!("{p}.attn.wo_a"), &lw.attn.wo_a);
            push_lin(&mut entries, &format!("{p}.attn.wo_b"), &lw.attn.wo_b);
            if let Some(ref comp) = lw.attn.compressor {
                let cp = format!("{p}.attn.compressor");
                push_lin(&mut entries, &format!("{cp}.wkv"), &comp.wkv);
                push_f32(&mut entries, format!("{cp}.norm.weight"), &comp.norm);
                if let Some(ref wg) = comp.wgate {
                    push_lin(&mut entries, &format!("{cp}.wgate"), wg);
                }
            }
            if let Some(ref ix) = lw.attn.indexer {
                let ip = format!("{p}.attn.indexer");
                push_lin(&mut entries, &format!("{ip}.wq_b"), &ix.wq_b);
                push_lin(
                    &mut entries,
                    &format!("{ip}.weights_proj"),
                    &ix.weights_proj,
                );
                if let Some(ref wk) = ix.wk {
                    push_lin(&mut entries, &format!("{ip}.wk"), wk);
                }
                if let Some(ref kn) = ix.k_norm {
                    push_f32(&mut entries, format!("{ip}.k_norm.weight"), kn);
                }
            }
            push_lin(&mut entries, &format!("{p}.ffn.gate"), &lw.ffn.gate_weight);
            push_f32(
                &mut entries,
                format!("{p}.ffn.gate.bias"),
                &lw.ffn.gate_bias,
            );
            push_lin(
                &mut entries,
                &format!("{p}.ffn.shared_experts.w1"),
                &lw.ffn.shared_w1,
            );
            push_lin(
                &mut entries,
                &format!("{p}.ffn.shared_experts.w2"),
                &lw.ffn.shared_w2,
            );
            push_lin(
                &mut entries,
                &format!("{p}.ffn.shared_experts.w3"),
                &lw.ffn.shared_w3,
            );
            push_experts_nvfp4(&mut entries, l, "w1", &lw.ffn.experts_w1);
            push_experts_nvfp4(&mut entries, l, "w2", &lw.ffn.experts_w2);
            push_experts_nvfp4(&mut entries, l, "w3", &lw.ffn.experts_w3);
        }

        // Write single safetensors shard + model.safetensors.index.json.
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut weight_map = serde_json::Map::new();
        for (name, dtype, shape, data) in &entries {
            let end = offset + data.len();
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            weight_map.insert(
                name.clone(),
                serde_json::Value::String("model.safetensors".to_owned()),
            );
            offset = end;
        }
        let mut hbytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while !hbytes.len().is_multiple_of(8) {
            hbytes.push(b' ');
        }
        let mut f = File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hbytes).unwrap();
        for (_, _, _, data) in &entries {
            f.write_all(data).unwrap();
        }
        let idx = serde_json::json!({
            "metadata": { "total_size": offset },
            "weight_map": weight_map,
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&idx).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn multi_recipe_streaming_with_ldlq_reduces_kl_on_synthetic_4layer() {
        use crate::dsv41_pack::{Dsv41PackOptions, pack_dsv41_checkpoint};

        let mut cfg = synthetic_4layer_256_config();
        cfg.engram_layer_ids.clear();
        let mut model = Dsv41ModelWeights::new_synthetic(&cfg, 0x41_1d19);
        // Inject realistic channel outliers into `ffn_norm` across all 4 layers so activations
        // have strong anisotropic structure (matching real LLM residual streams!).
        for lw in &mut model.layers {
            for (c, w) in lw.ffn_norm.iter_mut().enumerate() {
                if c.is_multiple_of(16) {
                    *w *= 12.0;
                }
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        write_synthetic_4layer_nvfp4_dir(&model, tmp.path());

        let tokens: Vec<u32> = vec![0, 5, 11, 23, 7, 19, 31, 4, 15, 28, 9, 42, 3, 17, 6, 12];
        let recipes: Vec<Option<Dsv41EvalQuantOverride>> = [
            "raw",
            "spark-2x-2.4bpw-asym",
            "spark-2x-2.4bpw-asym+ldlq",
            "spark-2x-3bpw",
            "spark-2x-3bpw+ldlq",
        ]
        .iter()
        .map(|s| Dsv41EvalQuantOverride::parse(s).unwrap())
        .collect();

        // 1. Disk-backed `eval_dsv41_multi_recipe_streaming` (auto-selects CUDA GPU on Linux, CPU on macOS).
        let mut mcfg = Dsv41MultiRecipeEvalConfig::new(tmp.path(), recipes.clone());
        mcfg.verbose = false;
        mcfg.ldlq = Dsv41LdlqConfig {
            enabled: false, // explicit `+ldlq` recipes use Hybrid LDLQ while plain recipes stay plain!
            damp: 0.20,
            cal_tokens: 64,
            min_expert_tokens: 4,
        };
        let reps = eval_dsv41_multi_recipe_streaming(&mcfg, &tokens).unwrap();
        let table = format_multi_recipe_table(&reps);
        eprintln!("\n[multi-recipe streaming plain vs +ldlq]\n{table}");
        assert_eq!(reps.len(), 5);
        assert_eq!(reps[1].label, "spark-2x-2.4bpw-asym");
        assert_eq!(reps[2].label, "spark-2x-2.4bpw-asym+ldlq");
        assert_eq!(reps[3].label, "spark-2x-3bpw");
        assert_eq!(reps[4].label, "spark-2x-3bpw+ldlq");

        let kl_24_plain = reps[1].mean_kl.unwrap();
        let kl_24_ldlq = reps[2].mean_kl.unwrap();
        let kl_30_plain = reps[3].mean_kl.unwrap();
        let kl_30_ldlq = reps[4].mean_kl.unwrap();
        eprintln!(
            "[ldlq 4-layer KL] 2.4bpw-asym: {kl_24_plain:.6} -> {kl_24_ldlq:.6} ({:+.1}%); 3bpw: {kl_30_plain:.6} -> {kl_30_ldlq:.6} ({:+.1}%)",
            100.0 * (kl_24_ldlq - kl_24_plain) / kl_24_plain.max(1e-12),
            100.0 * (kl_30_ldlq - kl_30_plain) / kl_30_plain.max(1e-12),
        );
        assert!(
            kl_24_ldlq < kl_24_plain,
            "expected Hybrid LDLQ to reduce KL for spark-2x-2.4bpw-asym ({kl_24_ldlq:.6} vs {kl_24_plain:.6})"
        );
        assert!(
            kl_30_ldlq < kl_30_plain,
            "expected Hybrid LDLQ to reduce KL for spark-2x-3bpw ({kl_30_ldlq:.6} vs {kl_30_plain:.6})"
        );

        // 2. Global `--ldlq` flag on `eval_dsv41_multi_recipe_streaming` applies LDLQ to all quantized recipes.
        let mut global_cfg = Dsv41MultiRecipeEvalConfig::new(
            tmp.path(),
            vec![
                None,
                Dsv41EvalQuantOverride::parse("spark-2x-2.4bpw-asym").unwrap(),
            ],
        );
        global_cfg.verbose = false;
        global_cfg.ldlq = Dsv41LdlqConfig {
            enabled: true,
            damp: 0.20,
            cal_tokens: 64,
            min_expert_tokens: 4,
        };
        let global_reps = eval_dsv41_multi_recipe_streaming(&global_cfg, &tokens).unwrap();
        assert_eq!(global_reps[1].label, "spark-2x-2.4bpw-asym+ldlq");
        assert!(
            (global_reps[1].mean_kl.unwrap() - kl_24_ldlq).abs() < 1e-6,
            "global --ldlq KL ({}) should match explicit +ldlq KL ({kl_24_ldlq})",
            global_reps[1].mean_kl.unwrap()
        );

        // 3. End-to-end `pack_dsv41_checkpoint` with `Spark2x24BpwAsym` + `--ldlq`.
        let packed_tmp = tempfile::tempdir().unwrap();
        let pack_opts = Dsv41PackOptions::full(Dsv41PackRecipe::Spark2x24BpwAsym)
            .with_ldlq(Dsv41LdlqConfig::enabled(0.20, 16))
            .with_ldlq_tokens(tokens.clone());
        let pack_sum = pack_dsv41_checkpoint(tmp.path(), packed_tmp.path(), &pack_opts).unwrap();
        assert_eq!(pack_sum.recipe, Dsv41PackRecipe::Spark2x24BpwAsym);
        let manifest = Dsv41QuantManifest::load(packed_tmp.path()).unwrap();
        assert_eq!(manifest.recipe, Dsv41PackRecipe::Spark2x24BpwAsym);
        assert_eq!(manifest.layers[&0].w1, MoeMatrixFormat::AbsVq8d256);
        assert_eq!(manifest.layers[&0].w3, MoeMatrixFormat::AbsVq8d256);
        assert_eq!(manifest.layers[&0].w2, MoeMatrixFormat::AbsVq4d256);
    }
}
