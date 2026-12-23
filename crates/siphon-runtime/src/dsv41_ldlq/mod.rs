//! Hybrid Hessian LDLQ (`0.00 bpw` extra, 100% drop-in compatible with `AbsVQ`) for
//! DeepSeek-V4.1 routed MoE experts (`W1/W3` Full-Dim Shared-H LDLQ + `W2` Block-256 Per-Expert
//! LDLQ with pooled fallback for `< 8`-token experts).
//!
//! # Algorithm
//!
//! 1. **`W1` & `W3` (`in_dim = 5120`, shared across all 384 experts)**:
//!    - Collect empirical second-moment matrix `H_ffn = (X_ffn^T X_ffn) / N` in `f64` from
//!      calibration activations (`T = 512..1024`).
//!    - Rotate into the block-256 Walsh-Hadamard domain: `H_rot = H_256 H_ffn H_256^T`.
//!    - Apply relative diagonal damping `lambda * mean(diag(H_rot))` (default `lambda = 0.20`) and
//!      compute ONE lower-triangular `f64` Cholesky `H_rot = L L^T` per layer (reused for both
//!      `W1` and `W3` and across every recipe in a multi-recipe sweep).
//!    - Quantize right-to-left across 256-col chunks (`ch = n_chunks - 1 .. 0`):
//!      subtract cross-chunk residual `W_tilde_ch = W_orig_ch - r_cross_ch @ L_{ch,ch}^{-1}`,
//!      run intra-chunk Block-4 (`AbsVq4d256`) or Block-8 (`AbsVq4096` / `AbsVq8d256` /
//!      `AbsVq8d16`) LDLQ with `L_{ch,ch}` (`GRID=9` + exact `H`-optimal `f16` scale), compute
//!      residual `E_orig_ch = Q_ch - W_orig_ch`, and update remaining chunks `0..ch*256` via
//!      cache-tiled GEMM `r_cross[:, 0..ch*256] += E_orig_ch @ L[ch*256..(ch+1)*256, 0..ch*256]`.
//!
//! 2. **`W2` (`in_dim = 2304`, `9` chunks of `256`, expert-specific SwiGLU activations)**:
//!    - Route calibration tokens through the layer gate and compute exact routed SwiGLU
//!      activations `act = silu(W1[e] x) * (W3[e] x) * route_w` per expert `e`.
//!    - Accumulate per-expert block-diagonal `n_chunks x [256, 256]` Hessians `H_w2[e][c]` AND a
//!      global pooled `pooled_h_w2[c]` across all routed token-expert pairs.
//!    - Experts with `< min_expert_tokens` (default `8`) cleanly fall back to `pooled_h_w2` so
//!      zero experts ever have singular or under-determined Hessians.
//!    - Rotate each `256x256` block by `H_256`, damp by `lambda * mean(diag)`, compute `n_chunks`
//!      tiny `256x256` Cholesky factors per qualified expert (plus one shared pooled factor set),
//!      and run intra-chunk right-to-left LDLQ across the `64` (4D) or `32` (8D) sub-vectors.

use half::f16;

#[cfg(test)]
use crate::absvq::{MoeMatrixFormat, fwht_256_inplace};
pub use crate::dsv41_ldlq_post::OutputGainMode;
use crate::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, dequant_mxfp4_row,
        dequant_nvfp4_row,
    },
    dsv41::{
        Dsv41Config, Dsv41ScoringFunc,
        cpu::sigmoid_f32,
        weights::{Dsv41ExpertWeight, Dsv41LayerWeights},
    },
    nvfp4_host::bf16_bits_to_f32,
};

/// Default relative diagonal damping `lambda` for Hybrid Hessian LDLQ (`0.20`).
pub const DEFAULT_LDLQ_DAMP: f32 = 0.20;

/// Default calibration token count for Hybrid Hessian LDLQ (`512`).
pub const DEFAULT_LDLQ_CAL_TOKENS: usize = 512;

/// Minimum routed calibration tokens required for an expert to use its own per-expert `H_w2`
/// when legacy hard fallback (`hw2_shrinkage <= 0.0`) is selected (`8`).
pub const DEFAULT_MIN_EXPERT_TOKENS: usize = 8;

/// Default Smooth Empirical-Bayes `H_w2` shrinkage strength `alpha` (`16.0`):
/// `H_eff[e] = (H_sum[e] + alpha * H_shared) / (count[e] + alpha)`.
/// Set `<= 0.0` to opt out back to the legacy hard `count < min_expert_tokens` cliff.
pub const DEFAULT_LDLQ_HW2_SHRINKAGE: f64 = 16.0;

/// Default blending strength `alpha` for Cross-Layer Ridge Drift Compensation (`0.75`).
pub const DEFAULT_LDLQ_COMP_ALPHA: f32 = 0.75;

/// Default relative diagonal ridge damping on `H_qq` for shrinkage-safe drift compensation (`1.0`).
pub const DEFAULT_LDLQ_COMP_DAMP: f32 = 1.0;

/// Diverse multi-domain calibration corpus (~1,150+ tokens across BPE tokenizers) spanning
/// systems engineering prose, Rust & Python code, JSON tool schemas, mathematics/physics,
/// and general out-of-domain narrative/science text so Hybrid LDLQ Hessians generalize cleanly
/// to strict OOD prompts without overfitting.
pub const DEFAULT_LDLQ_CALIBRATION_CORPUS: &str = r#"# Multi-Domain Calibration Corpus for Hessian LDLQ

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
      "recipe": "spark-2x-2.4bpw-asym",
      "ldlq": true,
      "ldlq_damp": 0.20,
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

## Numerical Linear Algebra & Cholesky Error Feedback

Given a positive-definite Hessian proxy H = (1/N) X^T X + lambda * (tr(H)/d) I, let H = L L^T be
its lower-triangular Cholesky factorization. Minimizing the expected squared output perturbation
E[||(Q - W) x||_2^2] = tr((Q - W) H (Q - W)^T) = ||(Q - W) L||_F^2 can be decomposed right-to-left
across columns or blocks. Because column j of (Q - W) L depends only on entries i >= j, quantizing
block b and immediately feeding back its residual into earlier columns 0..b cancels low-frequency
correlated errors that otherwise compound across active activation directions.

```python
import math
from dataclasses import dataclass

@dataclass
class ScheduleState:
    step: int
    tokens_per_sec: float
    kv_utilization: float
    pending_requests: list[str]

def adaptive_batch_limit(state: ScheduleState, vram_gb: float = 32.0) -> int:
    headroom = max(0.05, 1.0 - state.kv_utilization)
    budget = int(math.floor((vram_gb * headroom) / 0.42))
    return max(1, min(budget, max(1, len(state.pending_requests))))
```

## Natural Science, History & Everyday Narrative (OOD Mix)

Marine biologists studying deep-sea hydrothermal vents along the East Pacific Rise observed that
chemosynthetic tubeworms thrive without sunlight by hosting sulfur-oxidizing bacteria inside a
specialized organ called the trophosome. Water emerging from mineral chimneys can exceed 350
degrees Celsius, yet the surrounding abyssal ocean remains near 2 degrees Celsius, creating a sharp
thermal gradient within a few centimeters.

In the fifteenth century, Venetian glassmakers on the island of Murano refined cristallo, a clear
soda-lime glass decolorized with manganese dioxide. By controlling furnace temperatures and raw
quartz purity, workshops produced mirrors, lenses, and goblets exported across Europe and the
Mediterranean basin.

User: Can you summarize why a sourdough starter sometimes slows down in winter and how to recover it?
Assistant: Cooler kitchen temperatures slow both wild yeast fermentation and lactic acid bacteria
metabolism. Move the jar to a steady 24-26 C spot, feed it a 1:2:2 ratio with unbleached bread
flour and 20% whole-rye flour using lukewarm water, and wait for consistent doubling over two
consecutive refresh cycles before baking.

```json
{
  "cluster": "dual-dgx-spark-gb10",
  "interconnect": "200GbE-RoCEv2",
  "pipeline_stages": [
    {"stage": 0, "layers": [0, 20], "resident_gib": 85.4},
    {"stage": 1, "layers": [20, 40], "resident_gib": 82.4}
  ],
  "engram_offload": {"enabled": true, "cache_mib": 256, "compressed_vocab": 99092}
}
```
"#;

/// Configuration controlling Hybrid Hessian LDLQ during packing or streaming evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct Dsv41LdlqConfig {
    /// Whether Hybrid Hessian LDLQ is enabled (default `false` for backward compatibility).
    pub enabled: bool,
    /// Relative diagonal damping `lambda * mean(diag(H))` for `W1`/`W3` (and `W2` when `w2_damp` is `None`; default `0.20`).
    pub damp: f32,
    /// Optional separate relative diagonal damping for `W2` Block-256 Hessians (defaults to `damp` when `None`).
    pub w2_damp: Option<f32>,
    /// Maximum calibration tokens used to accumulate layer Hessians (default `512`).
    pub cal_tokens: usize,
    /// Minimum routed calibration tokens for an expert to use its own `H_w2` when legacy hard
    /// fallback (`hw2_shrinkage <= 0.0`) is selected (default `8`).
    pub min_expert_tokens: usize,
    /// Smooth Empirical-Bayes `H_w2` shrinkage strength `alpha` (`H_eff[e] = (H_sum[e] + alpha * H_shared) / (count[e] + alpha)`).
    /// Default `16.0`; set `<= 0.0` to opt out back to legacy hard `min_expert_tokens` fallback.
    pub hw2_shrinkage: f64,
    /// Whether Cross-Layer & Intra-Layer Ridge Drift Compensation (`W* = W (I + alpha * M_delta^T)`)
    /// is enabled (default `false` for backward compatibility).
    pub compensated: bool,
    /// Blending strength `alpha` in `[0.0, 1.0]` for drift compensation (default `0.75`).
    pub comp_alpha: f32,
    /// Relative diagonal ridge damping on `H_qq` for shrinkage-safe drift compensation
    /// (`M_delta -> 0` as `comp_damp -> inf`, never shrinking `W -> 0`; default `1.0`).
    pub comp_damp: f32,
    /// MSE-Shrinkage Output-Gain Correction mode (`0.00 bpw`, folded into `f16` scales; default `Off`).
    pub output_gain: OutputGainMode,
    /// Joint Cross-Chunk H-Optimal Scale Refit (`0.00 bpw`, solves `n_chunks x n_chunks` SPD system
    /// per row after quantization; default `false`).
    pub joint_scale_refit: bool,
    /// Block-wise post-SwiGLU scale distillation mode (`0.00 bpw`, folded into `f16` scales; default `Off`).
    pub scale_distill: crate::dsv41_scale_distill::ScaleDistillMode,
}

impl Default for Dsv41LdlqConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl Dsv41LdlqConfig {
    /// Creates a disabled Hybrid LDLQ config with default hyperparameters (`const`-friendly).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            damp: DEFAULT_LDLQ_DAMP,
            w2_damp: None,
            cal_tokens: DEFAULT_LDLQ_CAL_TOKENS,
            min_expert_tokens: DEFAULT_MIN_EXPERT_TOKENS,
            hw2_shrinkage: DEFAULT_LDLQ_HW2_SHRINKAGE,
            compensated: false,
            comp_alpha: DEFAULT_LDLQ_COMP_ALPHA,
            comp_damp: DEFAULT_LDLQ_COMP_DAMP,
            output_gain: OutputGainMode::Off,
            joint_scale_refit: false,
            scale_distill: crate::dsv41_scale_distill::ScaleDistillMode::Off,
        }
    }

    /// Creates an enabled Hybrid LDLQ config with the given damping and calibration token count.
    #[must_use]
    pub const fn enabled(damp: f32, cal_tokens: usize) -> Self {
        Self {
            enabled: true,
            damp,
            w2_damp: None,
            cal_tokens,
            min_expert_tokens: DEFAULT_MIN_EXPERT_TOKENS,
            hw2_shrinkage: DEFAULT_LDLQ_HW2_SHRINKAGE,
            compensated: false,
            comp_alpha: DEFAULT_LDLQ_COMP_ALPHA,
            comp_damp: DEFAULT_LDLQ_COMP_DAMP,
            output_gain: OutputGainMode::Off,
            joint_scale_refit: false,
            scale_distill: crate::dsv41_scale_distill::ScaleDistillMode::Off,
        }
    }

    /// Returns the effective `W2` damping (`w2_damp.unwrap_or(damp)`).
    #[inline]
    #[must_use]
    pub fn effective_w2_damp(&self) -> f32 {
        self.w2_damp.unwrap_or(self.damp)
    }

    /// Sets an explicit `W2` damping override.
    #[must_use]
    pub const fn with_w2_damp(mut self, w2_damp: Option<f32>) -> Self {
        self.w2_damp = w2_damp;
        self
    }

    /// Sets the Smooth Empirical-Bayes `H_w2` shrinkage strength `alpha` (`<= 0.0` = legacy hard cliff).
    #[must_use]
    pub const fn with_hw2_shrinkage(mut self, alpha: f64) -> Self {
        self.hw2_shrinkage = alpha;
        self
    }

    /// Sets MSE-Shrinkage Output-Gain Correction mode (`Off`, `DataFree`, or `Hessian`).
    #[must_use]
    pub const fn with_output_gain(mut self, mode: OutputGainMode) -> Self {
        self.output_gain = mode;
        self
    }

    /// Enables or disables Joint Cross-Chunk H-Optimal Scale Refit (`0.00 bpw`).
    #[must_use]
    pub const fn with_joint_scale_refit(mut self, enabled: bool) -> Self {
        self.joint_scale_refit = enabled;
        self
    }

    /// Sets `0.00 bpw` block-wise post-SwiGLU scale distillation mode (`Off`, `W2Row`, or `BlockAdam`).
    #[must_use]
    pub const fn with_scale_distill(
        mut self,
        mode: crate::dsv41_scale_distill::ScaleDistillMode,
    ) -> Self {
        self.scale_distill = mode;
        self
    }

    /// Enables Cross-Layer & Intra-Layer Ridge Drift Compensation with the given blending strength
    /// `comp_alpha` (`[0.0, 1.0]`) and relative ridge damping `comp_damp`.
    #[must_use]
    pub const fn with_compensated(mut self, comp_alpha: f32, comp_damp: f32) -> Self {
        self.compensated = true;
        self.comp_alpha = comp_alpha;
        self.comp_damp = comp_damp;
        self
    }
}

/// Which expert projection is being quantized (selects Full-Dim shared `H_ffn` vs Block-256
/// per-expert `H_w2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LdlqExpertProj {
    /// Gate projection `W1` (`in_dim = hidden_size`, shared `H_ffn`).
    W1,
    /// Up projection `W3` (`in_dim = hidden_size`, shared `H_ffn`).
    W3,
    /// Down projection `W2` (`in_dim = moe_intermediate_size`, per-expert Block-256 `H_w2`).
    W2,
}

mod encode;
pub mod feed;
mod hessian;
#[cfg(test)]
mod tests;

#[cfg(test)]
use encode::{absvq_chunk_bytes, accum_cross_chunk_gemm, apply_cross_chunk_correction};
pub use encode::{
    encode_expert_weight_hybrid_ldlq, quantize_f32_rows_block256_ldlq, quantize_f32_rows_full_ldlq,
    quantize_nvfp4_slab_block256_ldlq, quantize_nvfp4_slab_full_ldlq,
};
pub use feed::{
    FeedConfig, FeedSynthesisResult, collect_layer_feed_ldlq_factors, synthesize_feed_activations,
};
use hessian::compute_full_dim_comp_rot_from_hqq_f32;
pub use hessian::{
    Block256LdlqFactors, FullDimLdlqFactors, LayerLdlqFactors, apply_comp_rot_cpu,
    collect_h_ffn_f64, compute_full_dim_comp_rot_f32,
};
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
pub(crate) use hessian::{
    cholesky_lower_f64_inplace_cpu, collect_cross_cov_f64_cpu, collect_h_ffn_f64_cpu,
    compute_full_dim_comp_rot_from_hqq_f32_cpu,
};
#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Dequantizes row `(expert_idx, r)` of `w` into `out` (`out.len() == w.in_dim()`).
#[expect(
    clippy::too_many_lines,
    reason = "dispatches BF16, NVFP4, MXFP4, and all 4 AbsVQ expert formats"
)]
pub(crate) fn dequant_expert_weight_row(
    w: &Dsv41ExpertWeight,
    expert_idx: usize,
    r: usize,
    out: &mut [f32],
) {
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
            let q_stride = (in_dim / 256) * 96;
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
            let q_stride = (in_dim / 256) * 80;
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
        Dsv41ExpertWeight::AbsVq8d256 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let q_stride = (in_dim / 256) * 64;
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let u16_codes: Vec<u16> = codes[gr * q_stride..(gr + 1) * q_stride]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            let deq = crate::absvq::dequant_row_absvq256(
                &u16_codes,
                &s_f16,
                ABSVQ_8D256_CB,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::AbsVq8d16 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let q_stride = (in_dim / 256) * 48;
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::absvq::dequant_row_absvq8d16(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                ABSVQ_8D16_CB,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::QtipV2K3 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K4 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K5 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K6 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K7 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let k_bits = match w {
                Dsv41ExpertWeight::QtipV2K3 { .. } => 3u32,
                Dsv41ExpertWeight::QtipV2K4 { .. } => 4u32,
                Dsv41ExpertWeight::QtipV2K5 { .. } => 5u32,
                Dsv41ExpertWeight::QtipV2K6 { .. } => 6u32,
                Dsv41ExpertWeight::QtipV2K7 { .. } => 7u32,
                _ => unreachable!(),
            };
            let q_stride = (in_dim / 256) * crate::qtip::qtip_v2_chunk_bytes(k_bits);
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::qtip::dequant_qtip_v2_row(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                k_bits,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::T16K2 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K3 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K4 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K5 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K6 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K7 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K8 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let k_bits = match w {
                Dsv41ExpertWeight::T16K2 { .. } => 2u32,
                Dsv41ExpertWeight::T16K3 { .. } => 3u32,
                Dsv41ExpertWeight::T16K4 { .. } => 4u32,
                Dsv41ExpertWeight::T16K5 { .. } => 5u32,
                Dsv41ExpertWeight::T16K6 { .. } => 6u32,
                Dsv41ExpertWeight::T16K7 { .. } => 7u32,
                Dsv41ExpertWeight::T16K8 { .. } => 8u32,
                _ => unreachable!(),
            };
            let q_stride = (in_dim / 256) * crate::t16::t16_chunk_bytes(k_bits);
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::t16::dequant_t16_row(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                k_bits,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
    }
}

type ExpertHSumBatch = Vec<(usize, usize, Vec<Vec<f64>>)>;

/// Finalizes pooled + per-expert Block-256 `W2` Cholesky factors from per-expert unnormalized
/// `H_sum[e]` blocks and token counts `counts[e]`.
///
/// - When `hw2_shrinkage > 0.0`: applies Smooth Empirical-Bayes shrinkage
///   `H_eff[e] = (H_sum[e] + alpha * H_shared) / (count[e] + alpha)` for every active expert with
///   `count[e] > 0` (eliminating the hard `< 8`-token fallback cliff!). Experts with `count[e] == 0`
///   cleanly share `w2_pooled` (`H_eff == H_shared`).
/// - When `hw2_shrinkage <= 0.0`: legacy hard threshold (`count[e] >= min_expert_tokens` uses
///   `H_sum[e] / count[e]`, otherwise falls back to `w2_pooled`).
#[expect(
    clippy::too_many_lines,
    reason = "computes pooled H_shared, Smooth Empirical-Bayes H_eff shrinkage, optional GPU batched 2D FWHT, and parallel per-expert Block-256 Cholesky"
)]
fn finalize_w2_factors_from_expert_sums(
    per_exp_sums: Vec<Option<(usize, Vec<Vec<f64>>)>>,
    inter: usize,
    w2_damp: f32,
    min_expert_tokens: usize,
    hw2_shrinkage: f64,
    active_experts: Option<&[bool]>,
) -> (
    Block256LdlqFactors,
    Vec<Option<Block256LdlqFactors>>,
    usize,
    usize,
) {
    let n_exp = per_exp_sums.len();
    let n_w2_chunks = inter / 256;
    let mut total_routed_pairs = 0usize;
    let mut pooled_sum: Vec<Vec<f64>> = (0..n_w2_chunks).map(|_| vec![0.0f64; 256 * 256]).collect();
    for entry in per_exp_sums.iter().flatten() {
        total_routed_pairs += entry.0;
        for ch in 0..n_w2_chunks {
            for (dst, &src) in pooled_sum[ch].iter_mut().zip(&entry.1[ch]) {
                *dst += src;
            }
        }
    }

    let h_shared: Vec<Vec<f64>> = if total_routed_pairs > 0 {
        #[expect(clippy::cast_precision_loss, reason = "total_routed_pairs fits f64")]
        let inv_tot = 1.0 / (total_routed_pairs as f64);
        pooled_sum
            .into_iter()
            .map(|mut blk| {
                for v in &mut blk {
                    *v *= inv_tot;
                }
                blk
            })
            .collect()
    } else {
        let mut id = vec![0.0f64; 256 * 256];
        for i in 0..256 {
            id[i * 256 + i] = 1.0;
        }
        vec![id; n_w2_chunks]
    };

    let w2_pooled = Block256LdlqFactors::from_blocks_f64(&h_shared, w2_damp);

    // Select active experts that get dedicated (shrunk or empirical) Block-256 factors.
    let use_eb = hw2_shrinkage > 0.0;
    let mut targets: Vec<(usize, Vec<Vec<f64>>)> = Vec::new();
    for (e, opt) in per_exp_sums.into_iter().enumerate() {
        if active_experts.is_some_and(|m| !m.get(e).copied().unwrap_or(false)) {
            continue;
        }
        let Some((nt, h_sum)) = opt else {
            continue;
        };
        if use_eb {
            if nt == 0 {
                continue;
            }
            #[expect(clippy::cast_precision_loss, reason = "nt fits f64")]
            let denom = (nt as f64) + hw2_shrinkage;
            let inv_denom = 1.0 / denom;
            let h_eff: Vec<Vec<f64>> = h_sum
                .into_iter()
                .zip(&h_shared)
                .map(|(mut blk, sh)| {
                    for (v, &s) in blk.iter_mut().zip(sh) {
                        *v = (*v + hw2_shrinkage * s) * inv_denom;
                    }
                    blk
                })
                .collect();
            targets.push((e, h_eff));
        } else if nt >= min_expert_tokens {
            #[expect(clippy::cast_precision_loss, reason = "nt fits f64")]
            let inv_nt = 1.0 / (nt as f64);
            let h_mean: Vec<Vec<f64>> = h_sum
                .into_iter()
                .map(|mut blk| {
                    for v in &mut blk {
                        *v *= inv_nt;
                    }
                    blk
                })
                .collect();
            targets.push((e, h_mean));
        }
    }

    let mut w2_experts: Vec<Option<Block256LdlqFactors>> = vec![None; n_exp];
    if !targets.is_empty() {
        let total_blocks = targets.len() * n_w2_chunks;
        // Batched GPU 2D FWHT for all active experts' blocks in ONE cuBLAS pass when available!
        let gpu_rotated: Option<(Vec<Vec<f64>>, Vec<f64>)> =
            if total_blocks >= 32 && crate::dsv41_ldlq_linalg::cublas_linalg_available() {
                let mut all_blks = Vec::with_capacity(total_blocks);
                let mut all_diags = Vec::with_capacity(total_blocks);
                for (_, h_eff) in &targets {
                    for blk in h_eff {
                        let mut tr = 0.0f64;
                        for r in 0..256 {
                            tr += blk[r * 256 + r];
                        }
                        all_diags.push(f64::from(w2_damp.max(1e-6)) * (tr / 256.0).max(1e-8));
                        all_blks.push(blk.clone());
                    }
                }
                crate::dsv41_ldlq_linalg::gpu_fwht_2d_blocks_256_f64(&all_blks)
                    .ok()
                    .map(|rot| (rot, all_diags))
            } else {
                None
            };

        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(targets.len());
        let per_t = targets.len().div_ceil(n_threads);
        let mut results: Vec<Vec<(usize, Block256LdlqFactors)>> = vec![Vec::new(); n_threads];

        if let Some((rot_all, diag_all)) = gpu_rotated {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let gpu_chol_l: Option<Vec<f32>> = {
                let mut chol_buf = vec![0.0_f32; total_blocks * 256 * 256];
                for (b, (h_rot, &diag_add)) in rot_all.iter().zip(&diag_all).enumerate() {
                    let dst = &mut chol_buf[b * 256 * 256..(b + 1) * 256 * 256];
                    for i in 0..256 {
                        let row_i = i * 256;
                        for j in 0..256 {
                            let mut v = f64::midpoint(h_rot[row_i + j], h_rot[j * 256 + i]);
                            if i == j {
                                v += diag_add;
                            }
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "damped symmetric Hessian block fits f32 for batched GPU Cholesky"
                            )]
                            {
                                dst[row_i + j] = v as f32;
                            }
                        }
                    }
                }
                crate::dsv41_ldlq_gpu::gpu_batched_chol256_f32(&mut chol_buf, total_blocks, 1e-12)
                    .ok()
                    .map(|()| chol_buf)
            };
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            let gpu_chol_l: Option<Vec<f32>> = None;

            if let Some(chol_all) = gpu_chol_l {
                std::thread::scope(|scope| {
                    let mut off = 0usize;
                    for out_vec in &mut results {
                        if off >= targets.len() {
                            break;
                        }
                        let take = per_t.min(targets.len() - off);
                        let start = off;
                        off += take;
                        let tgt_ref = &targets;
                        let chol_ref = &chol_all;
                        scope.spawn(move || {
                            for (idx, &(e, _)) in tgt_ref.iter().enumerate().skip(start).take(take)
                            {
                                let b0 = idx * n_w2_chunks;
                                let l_blocks: Vec<Vec<f32>> = (0..n_w2_chunks)
                                    .map(|ch| {
                                        let blk_off = (b0 + ch) * 256 * 256;
                                        chol_ref[blk_off..blk_off + 256 * 256].to_vec()
                                    })
                                    .collect();
                                let f = Block256LdlqFactors::from_lower_l_blocks_f32(
                                    &l_blocks, w2_damp,
                                );
                                out_vec.push((e, f));
                            }
                        });
                    }
                });
            } else {
                std::thread::scope(|scope| {
                    let mut off = 0usize;
                    for out_vec in &mut results {
                        if off >= targets.len() {
                            break;
                        }
                        let take = per_t.min(targets.len() - off);
                        let start = off;
                        off += take;
                        let tgt_ref = &targets;
                        let rot_ref = &rot_all;
                        let diag_ref = &diag_all;
                        scope.spawn(move || {
                            for (idx, &(e, _)) in tgt_ref.iter().enumerate().skip(start).take(take)
                            {
                                let b0 = idx * n_w2_chunks;
                                let f = Block256LdlqFactors::from_rotated_blocks_f64(
                                    &rot_ref[b0..b0 + n_w2_chunks],
                                    &diag_ref[b0..b0 + n_w2_chunks],
                                    w2_damp,
                                );
                                out_vec.push((e, f));
                            }
                        });
                    }
                });
            }
        } else {
            std::thread::scope(|scope| {
                let mut off = 0usize;
                for out_vec in &mut results {
                    if off >= targets.len() {
                        break;
                    }
                    let take = per_t.min(targets.len() - off);
                    let slice = &targets[off..off + take];
                    off += take;
                    scope.spawn(move || {
                        for (e, h_eff) in slice {
                            let f = Block256LdlqFactors::from_blocks_f64(h_eff, w2_damp);
                            out_vec.push((*e, f));
                        }
                    });
                }
            });
        }

        for batch in results {
            for (e, f) in batch {
                w2_experts[e] = Some(f);
            }
        }
    }

    let num_dedicated_w2_experts = w2_experts.iter().filter(|x| x.is_some()).count();
    let num_pooled_w2_experts = n_exp - num_dedicated_w2_experts;
    (
        w2_pooled,
        w2_experts,
        num_dedicated_w2_experts,
        num_pooled_w2_experts,
    )
}

/// Collects `H_ffn` (`[hidden, hidden]`) + per-expert block-256 `H_w2` using legacy hard
/// `min_expert_tokens` fallback (`hw2_shrinkage = 0.0` for backward compatibility).
/// Prefer [`collect_layer_ldlq_factors_with_config`] to enable Smooth Empirical-Bayes `H_w2`
/// shrinkage and separate `w2_damp`.
#[must_use]
pub fn collect_layer_ldlq_factors(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    x_ffn: &[f32],
    seq_len: usize,
    damp: f32,
    min_expert_tokens: usize,
    active_experts: Option<&[bool]>,
) -> LayerLdlqFactors {
    let ldlq_cfg = Dsv41LdlqConfig {
        enabled: true,
        damp,
        min_expert_tokens,
        hw2_shrinkage: 0.0,
        ..Dsv41LdlqConfig::default()
    };
    collect_layer_ldlq_factors_with_config(cfg, lw, x_ffn, seq_len, &ldlq_cfg, active_experts)
}

/// Collects `H_ffn` (`[hidden, hidden]`) + per-expert block-256 `H_w2` (with Smooth Empirical-Bayes
/// shrinkage when `ldlq_cfg.hw2_shrinkage > 0.0`, or legacy hard `min_expert_tokens` fallback when
/// `<= 0.0`) from layer calibration activations `x_ffn` (`[seq_len, hidden]`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "collects shared H_ffn, routes tokens, computes exact SwiGLU per-expert block-256 H_w2 in parallel, and builds pooled + EB-shrunk Cholesky factors"
)]
pub fn collect_layer_ldlq_factors_with_config(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    x_ffn: &[f32],
    seq_len: usize,
    ldlq_cfg: &Dsv41LdlqConfig,
    active_experts: Option<&[bool]>,
) -> LayerLdlqFactors {
    let d = cfg.hidden_size;
    let inter = lw.ffn.experts_w1.out_dim();
    let n_exp = lw.ffn.experts_w1.num_experts();
    let n_w2_chunks = inter / 256;
    assert_eq!(x_ffn.len(), seq_len * d);
    assert_eq!(d % 256, 0);
    assert_eq!(inter % 256, 0);

    // 1. Shared Full-Dim H_ffn + ONE Cholesky for W1/W3 (fused on GPU when cuBLAS available!).
    let w13 = FullDimLdlqFactors::from_activations_f32(x_ffn, seq_len, d, ldlq_cfg.damp);

    // 2. Route all `seq_len` calibration tokens through exact layer gate.
    let (_, topk) = cfg.moe_counts_for_layer(lw.layer_id);
    let top_n = topk.min(n_exp);
    let inv_t = 1.0 / cfg.gate_temp.max(1e-6);
    let mut routed_by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
    let mut scores = vec![0.0f32; n_exp];

    for t in 0..seq_len {
        let xt = &x_ffn[t * d..(t + 1) * d];
        lw.ffn.gate_weight.matvec(xt, &mut scores);
        for s in &mut scores {
            *s *= inv_t;
        }
        match cfg.scoring_func {
            Dsv41ScoringFunc::SqrtSoftplus => {
                for s in &mut scores {
                    *s = softplus_f32(*s).sqrt();
                }
            }
            Dsv41ScoringFunc::Sigmoid => {
                for s in &mut scores {
                    *s = sigmoid_f32(*s);
                }
            }
            Dsv41ScoringFunc::Softmax => {
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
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

        let mut weights: Vec<f32> = sel[..top_n].iter().map(|&(e, _)| scores[e]).collect();
        if cfg.norm_topk_prob && top_n > 1 {
            let sum: f32 = weights.iter().sum();
            let denom = sum + 1e-20;
            for w in &mut weights {
                *w /= denom;
            }
        }
        for (idx, &(exp_id, _)) in sel[..top_n].iter().enumerate() {
            routed_by_exp[exp_id].push((t, weights[idx] * cfg.routed_scaling_factor));
        }
    }

    // 3. Parallel per-expert SwiGLU activation + unnormalized Block-256 H_w2 sum accumulation.
    let non_empty_experts: Vec<usize> = (0..n_exp)
        .filter(|&e| !routed_by_exp[e].is_empty())
        .collect();
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(non_empty_experts.len().max(1));

    let chunk_e = non_empty_experts.len().div_ceil(n_threads);
    let mut thread_outputs: Vec<ExpertHSumBatch> = vec![Vec::new(); n_threads];

    std::thread::scope(|scope| {
        let mut off = 0usize;
        for out_vec in &mut thread_outputs {
            if off >= non_empty_experts.len() {
                break;
            }
            let take = chunk_e.min(non_empty_experts.len() - off);
            let exp_slice = &non_empty_experts[off..off + take];
            off += take;
            let routed_ref = &routed_by_exp;
            let w1_ref = &lw.ffn.experts_w1;
            let w3_ref = &lw.ffn.experts_w3;
            let swiglu_limit = cfg.swiglu_limit;
            scope.spawn(move || {
                let mut row_w1 = vec![0.0f32; d];
                let mut row_w3 = vec![0.0f32; d];
                for &e in exp_slice {
                    let toks = &routed_ref[e];
                    let nt = toks.len();
                    let mut acts = vec![0.0f32; nt * inter];

                    for r in 0..inter {
                        dequant_expert_weight_row(w1_ref, e, r, &mut row_w1);
                        dequant_expert_weight_row(w3_ref, e, r, &mut row_w3);
                        for (lt, &(tok_idx, route_w)) in toks.iter().enumerate() {
                            let xt = &x_ffn[tok_idx * d..(tok_idx + 1) * d];
                            let mut g = 0.0f32;
                            let mut u = 0.0f32;
                            for j in 0..d {
                                let xj = xt[j];
                                g = row_w1[j].mul_add(xj, g);
                                u = row_w3[j].mul_add(xj, u);
                            }
                            let gv = if swiglu_limit > 0.0 {
                                g.min(swiglu_limit)
                            } else {
                                g
                            };
                            let uv = if swiglu_limit > 0.0 {
                                u.clamp(-swiglu_limit, swiglu_limit)
                            } else {
                                u
                            };
                            acts[lt * inter + r] = silu_f32(gv) * uv * route_w;
                        }
                    }

                    let mut h_sum: Vec<Vec<f64>> =
                        (0..n_w2_chunks).map(|_| vec![0.0f64; 256 * 256]).collect();
                    for lt in 0..nt {
                        let a_row = &acts[lt * inter..(lt + 1) * inter];
                        for ch in 0..n_w2_chunks {
                            let ac = &a_row[ch * 256..(ch + 1) * 256];
                            let hb = &mut h_sum[ch];
                            for i in 0..256 {
                                let ai = f64::from(ac[i]);
                                let row_h = &mut hb[i * 256..(i + 1) * 256];
                                for j in 0..=i {
                                    row_h[j] += ai * f64::from(ac[j]);
                                }
                            }
                        }
                    }
                    for hb in &mut h_sum {
                        for i in 0..256 {
                            for j in 0..i {
                                hb[j * 256 + i] = hb[i * 256 + j];
                            }
                        }
                    }
                    out_vec.push((e, nt, h_sum));
                }
            });
        }
    });

    let mut per_exp_sums: Vec<Option<(usize, Vec<Vec<f64>>)>> = vec![None; n_exp];
    for batch in thread_outputs {
        for (e, nt, h_sum) in batch {
            per_exp_sums[e] = Some((nt, h_sum));
        }
    }

    let (w2_pooled, w2_experts, num_dedicated_w2_experts, num_pooled_w2_experts) =
        finalize_w2_factors_from_expert_sums(
            per_exp_sums,
            inter,
            ldlq_cfg.effective_w2_damp(),
            ldlq_cfg.min_expert_tokens,
            ldlq_cfg.hw2_shrinkage,
            active_experts,
        );

    LayerLdlqFactors {
        w13,
        w2_pooled,
        w2_experts,
        num_dedicated_w2_experts,
        num_pooled_w2_experts,
    }
}

/// GPU-captured routed SwiGLU activations and router assignments for one calibration layer,
/// avoiding CPU `W1`/`W3` NVFP4 dequantization and matmul during Hybrid LDLQ factor collection.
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

/// Builds compensated Full-Dim `W1`/`W3` LDLQ factors from drifted activations `x_q` and
/// reference activations `x_ref`:
/// - Uses `H_qq = (1/N) X_q^T X_q` for the Full-Dim Cholesky factor, and
/// - Reuses `H_qq` to build `comp_rot = H_256 (I + alpha * M_delta^T) H_256` (returning `None`
///   with zero extra work when `||X_q - X_ref||_F^2 <= 1e-12 * ||X_ref||_F^2`).
#[must_use]
pub fn collect_w13_ldlq_factors_compensated(
    x_q: &[f32],
    x_ref: &[f32],
    seq_len: usize,
    dim: usize,
    damp: f32,
    comp_alpha: f32,
    comp_damp: f32,
) -> FullDimLdlqFactors {
    assert_eq!(x_q.len(), seq_len * dim);
    assert_eq!(x_ref.len(), seq_len * dim);
    assert!(dim.is_multiple_of(256));
    let h_qq = collect_h_ffn_f64(x_q, seq_len, dim);
    let comp_rot = compute_full_dim_comp_rot_from_hqq_f32(
        &h_qq, x_q, x_ref, seq_len, dim, comp_alpha, comp_damp,
    );
    FullDimLdlqFactors::from_hessian_f64(&h_qq, dim, damp).with_comp_rot(comp_rot)
}

/// Collects per-expert Block-256 `W2` LDLQ factors using legacy hard `min_expert_tokens` fallback
/// (`hw2_shrinkage = 0.0`). Prefer [`collect_w2_ldlq_factors_from_gpu_swiglu_with_config`] for
/// Smooth Empirical-Bayes shrinkage and configurable `w2_damp`.
#[must_use]
pub fn collect_w2_ldlq_factors_from_gpu_swiglu(
    cfg: &Dsv41Config,
    capture: &GpuMoeSwigluCapture,
    damp: f32,
    min_expert_tokens: usize,
    active_experts: Option<&[bool]>,
) -> (
    Block256LdlqFactors,
    Vec<Option<Block256LdlqFactors>>,
    usize,
    usize,
) {
    let ldlq_cfg = Dsv41LdlqConfig {
        enabled: true,
        damp,
        min_expert_tokens,
        hw2_shrinkage: 0.0,
        ..Dsv41LdlqConfig::default()
    };
    collect_w2_ldlq_factors_from_gpu_swiglu_with_config(cfg, capture, &ldlq_cfg, active_experts)
}

/// Collects per-expert Block-256 `W2` LDLQ factors (plus pooled fallback) directly from a
/// GPU-captured routed SwiGLU activation buffer (`GpuMoeSwigluCapture`), honoring Smooth
/// Empirical-Bayes `hw2_shrinkage` and `w2_damp` from `ldlq_cfg`.
#[must_use]
pub fn collect_w2_ldlq_factors_from_gpu_swiglu_with_config(
    cfg: &Dsv41Config,
    capture: &GpuMoeSwigluCapture,
    ldlq_cfg: &Dsv41LdlqConfig,
    active_experts: Option<&[bool]>,
) -> (
    Block256LdlqFactors,
    Vec<Option<Block256LdlqFactors>>,
    usize,
    usize,
) {
    let inter = capture.inter_dim;
    let n_exp = capture.num_experts;
    let seq_len = capture.seq_len;
    let (_, topk) = cfg.moe_counts_for_layer(capture.layer_id);
    let top_n = topk.min(n_exp);
    let n_slots = seq_len * top_n;
    assert_eq!(capture.topk_ids.len(), n_slots);
    assert_eq!(capture.topk_weights.len(), n_slots);
    assert_eq!(capture.expert_hidden.len(), n_slots * inter);
    assert!(inter.is_multiple_of(256));

    let mut routed_by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
    for (slot, (&eid, &rw)) in capture
        .topk_ids
        .iter()
        .zip(&capture.topk_weights)
        .enumerate()
    {
        let e = eid as usize;
        if e < n_exp {
            routed_by_exp[e].push((slot, rw));
        }
    }

    let non_empty_experts: Vec<usize> = (0..n_exp)
        .filter(|&e| !routed_by_exp[e].is_empty())
        .collect();
    let expert_sums = crate::dsv41_ldlq_linalg::accumulate_w2_diag_blocks_auto_f64(
        capture.expert_hidden.as_slice(),
        inter,
        &routed_by_exp,
        &non_empty_experts,
    );

    let mut per_exp_sums: Vec<Option<(usize, Vec<Vec<f64>>)>> = vec![None; n_exp];
    for (e, nt, h_sum) in expert_sums {
        per_exp_sums[e] = Some((nt, h_sum));
    }

    finalize_w2_factors_from_expert_sums(
        per_exp_sums,
        inter,
        ldlq_cfg.effective_w2_damp(),
        ldlq_cfg.min_expert_tokens,
        ldlq_cfg.hw2_shrinkage,
        active_experts,
    )
}

/// Collects `H_ffn` + per-expert block-256 `H_w2` Cholesky factors directly from GPU-captured
/// routed SwiGLU activations (`GpuMoeSwigluCapture`) using legacy hard `min_expert_tokens`
/// fallback (`hw2_shrinkage = 0.0`).
#[must_use]
pub fn collect_layer_ldlq_factors_from_gpu_swiglu(
    cfg: &Dsv41Config,
    capture: &GpuMoeSwigluCapture,
    damp: f32,
    min_expert_tokens: usize,
    active_experts: Option<&[bool]>,
) -> LayerLdlqFactors {
    let ldlq_cfg = Dsv41LdlqConfig {
        enabled: true,
        damp,
        min_expert_tokens,
        hw2_shrinkage: 0.0,
        ..Dsv41LdlqConfig::default()
    };
    collect_layer_ldlq_factors_from_gpu_swiglu_with_config(cfg, capture, &ldlq_cfg, active_experts)
}

/// Collects `H_ffn` + per-expert block-256 `H_w2` Cholesky factors directly from GPU-captured
/// routed SwiGLU activations (`GpuMoeSwigluCapture`), honoring all [`Dsv41LdlqConfig`]
/// hyperparameters (`damp`, `w2_damp`, `hw2_shrinkage`, `min_expert_tokens`).
#[must_use]
pub fn collect_layer_ldlq_factors_from_gpu_swiglu_with_config(
    cfg: &Dsv41Config,
    capture: &GpuMoeSwigluCapture,
    ldlq_cfg: &Dsv41LdlqConfig,
    active_experts: Option<&[bool]>,
) -> LayerLdlqFactors {
    let d = cfg.hidden_size;
    assert_eq!(capture.x_ffn.len(), capture.seq_len * d);
    assert!(d.is_multiple_of(256));

    let w13 =
        FullDimLdlqFactors::from_activations_f32(&capture.x_ffn, capture.seq_len, d, ldlq_cfg.damp);
    let (w2_pooled, w2_experts, num_dedicated_w2_experts, num_pooled_w2_experts) =
        collect_w2_ldlq_factors_from_gpu_swiglu_with_config(cfg, capture, ldlq_cfg, active_experts);

    LayerLdlqFactors {
        w13,
        w2_pooled,
        w2_experts,
        num_dedicated_w2_experts,
        num_pooled_w2_experts,
    }
}

/// Collects Cross-Layer & Intra-Layer Ridge Drift Compensated Hybrid LDLQ factors directly from
/// GPU-captured drifted routed SwiGLU activations (`capture_q`, evaluated on `X_q`) and reference
/// (unquantized) layer FFN inputs `x_ref`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "accepts drifted GPU capture, reference inputs, and LDLQ + ridge compensation hyperparameters"
)]
pub fn collect_layer_ldlq_factors_compensated_from_gpu_swiglu(
    cfg: &Dsv41Config,
    capture_q: &GpuMoeSwigluCapture,
    x_ref: &[f32],
    damp: f32,
    min_expert_tokens: usize,
    comp_alpha: f32,
    comp_damp: f32,
    active_experts: Option<&[bool]>,
) -> LayerLdlqFactors {
    let ldlq_cfg = Dsv41LdlqConfig {
        enabled: true,
        damp,
        min_expert_tokens,
        hw2_shrinkage: 0.0,
        compensated: true,
        comp_alpha,
        comp_damp,
        ..Dsv41LdlqConfig::default()
    };
    collect_layer_ldlq_factors_compensated_from_gpu_swiglu_with_config(
        cfg,
        capture_q,
        x_ref,
        &ldlq_cfg,
        active_experts,
    )
}

/// Collects Cross-Layer & Intra-Layer Ridge Drift Compensated Hybrid LDLQ factors directly from
/// GPU-captured drifted routed SwiGLU activations (`capture_q`) and reference inputs `x_ref`,
/// honoring all [`Dsv41LdlqConfig`] hyperparameters (`damp`, `w2_damp`, `hw2_shrinkage`, etc.).
#[must_use]
pub fn collect_layer_ldlq_factors_compensated_from_gpu_swiglu_with_config(
    cfg: &Dsv41Config,
    capture_q: &GpuMoeSwigluCapture,
    x_ref: &[f32],
    ldlq_cfg: &Dsv41LdlqConfig,
    active_experts: Option<&[bool]>,
) -> LayerLdlqFactors {
    let d = cfg.hidden_size;
    let seq_len = capture_q.seq_len;
    assert_eq!(capture_q.x_ffn.len(), seq_len * d);
    assert_eq!(x_ref.len(), seq_len * d);

    let w13 = collect_w13_ldlq_factors_compensated(
        &capture_q.x_ffn,
        x_ref,
        seq_len,
        d,
        ldlq_cfg.damp,
        ldlq_cfg.comp_alpha,
        ldlq_cfg.comp_damp,
    );
    let (w2_pooled, w2_experts, num_dedicated_w2_experts, num_pooled_w2_experts) =
        collect_w2_ldlq_factors_from_gpu_swiglu_with_config(
            cfg,
            capture_q,
            ldlq_cfg,
            active_experts,
        );

    LayerLdlqFactors {
        w13,
        w2_pooled,
        w2_experts,
        num_dedicated_w2_experts,
        num_pooled_w2_experts,
    }
}
