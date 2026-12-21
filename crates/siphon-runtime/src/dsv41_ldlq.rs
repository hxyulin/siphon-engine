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

use std::sync::OnceLock;

use anyhow::{Result, bail, ensure};
use half::f16;

pub use crate::dsv41_ldlq_post::OutputGainMode;
use crate::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_mxfp4_row, dequant_nvfp4_row, fwht_256_inplace,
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

// ---------------------------------------------------------------------------
// Pre-transposed SoA Codebooks (SIMD-vectorized nearest-prototype search)
// ---------------------------------------------------------------------------

struct AbsVq4dSoa {
    c0: [f32; 256],
    c1: [f32; 256],
    c2: [f32; 256],
    c3: [f32; 256],
}

impl AbsVq4dSoa {
    fn get() -> &'static Self {
        static CB: OnceLock<AbsVq4dSoa> = OnceLock::new();
        CB.get_or_init(|| {
            let mut c0 = [0.0f32; 256];
            let mut c1 = [0.0f32; 256];
            let mut c2 = [0.0f32; 256];
            let mut c3 = [0.0f32; 256];
            for k in 0..256 {
                c0[k] = f32::from(ABSVQ_4D256_CB[k * 4]) * (1.0 / 64.0);
                c1[k] = f32::from(ABSVQ_4D256_CB[k * 4 + 1]) * (1.0 / 64.0);
                c2[k] = f32::from(ABSVQ_4D256_CB[k * 4 + 2]) * (1.0 / 64.0);
                c3[k] = f32::from(ABSVQ_4D256_CB[k * 4 + 3]) * (1.0 / 64.0);
            }
            Self { c0, c1, c2, c3 }
        })
    }

    /// Exact right-to-left `L_{j,j}`-metric Block-4 prototype & sign search minimizing
    /// `||(c * s - w_tgt) L_{j,j}||_2^2` over all 256 prototypes (matches Laminar CUDA).
    #[inline]
    fn nearest_l_metric(&self, w_tgt: &[f32; 4], l_256: &[f32], c0: usize, s: f32) -> (usize, u8) {
        let (w0, w1, w2, w3) = (w_tgt[0], w_tgt[1], w_tgt[2], w_tgt[3]);
        let l00 = l_256[c0 * 256 + c0];
        let l10 = l_256[(c0 + 1) * 256 + c0];
        let l11 = l_256[(c0 + 1) * 256 + (c0 + 1)];
        let l20 = l_256[(c0 + 2) * 256 + c0];
        let l21 = l_256[(c0 + 2) * 256 + (c0 + 1)];
        let l22 = l_256[(c0 + 2) * 256 + (c0 + 2)];
        let l30 = l_256[(c0 + 3) * 256 + c0];
        let l31 = l_256[(c0 + 3) * 256 + (c0 + 1)];
        let l32 = l_256[(c0 + 3) * 256 + (c0 + 2)];
        let l33 = l_256[(c0 + 3) * 256 + (c0 + 3)];

        let mut best_d = f32::INFINITY;
        let mut best_idx = 0usize;
        let mut best_sgn = 0u8;
        for ci in 0..256 {
            let mut sgn = 0u8;
            let p3 = self.c3[ci] * s;
            let (e3p, e3m) = (p3 - w3, -p3 - w3);
            let (d3p, d3m) = (e3p * l33, e3m * l33);
            let (e3, mut d_tot) = if d3p * d3p <= d3m * d3m {
                (e3p, d3p * d3p)
            } else {
                sgn |= 8;
                (e3m, d3m * d3m)
            };

            let p2 = self.c2[ci] * s;
            let rem2 = e3 * l32;
            let (e2p, e2m) = (p2 - w2, -p2 - w2);
            let (d2p, d2m) = (e2p.mul_add(l22, rem2), e2m.mul_add(l22, rem2));
            let e2 = if d2p * d2p <= d2m * d2m {
                d_tot = d2p.mul_add(d2p, d_tot);
                e2p
            } else {
                sgn |= 4;
                d_tot = d2m.mul_add(d2m, d_tot);
                e2m
            };

            let p1 = self.c1[ci] * s;
            let rem1 = e3.mul_add(l31, e2 * l21);
            let (e1p, e1m) = (p1 - w1, -p1 - w1);
            let (d1p, d1m) = (e1p.mul_add(l11, rem1), e1m.mul_add(l11, rem1));
            let e1 = if d1p * d1p <= d1m * d1m {
                d_tot = d1p.mul_add(d1p, d_tot);
                e1p
            } else {
                sgn |= 2;
                d_tot = d1m.mul_add(d1m, d_tot);
                e1m
            };

            let p0 = self.c0[ci] * s;
            let rem0 = e3.mul_add(l30, e2.mul_add(l20, e1 * l10));
            let (e0p, e0m) = (p0 - w0, -p0 - w0);
            let (d0p, d0m) = (e0p.mul_add(l00, rem0), e0m.mul_add(l00, rem0));
            if d0p * d0p <= d0m * d0m {
                d_tot = d0p.mul_add(d0p, d_tot);
            } else {
                sgn |= 1;
                d_tot = d0m.mul_add(d0m, d_tot);
            }

            if d_tot < best_d {
                best_d = d_tot;
                best_idx = ci;
                best_sgn = sgn;
            }
        }
        (best_idx, best_sgn)
    }
}

struct AbsVq8dSoa {
    k: usize,
    c: [Vec<f32>; 8],
    hn2: Vec<f32>,
}

impl AbsVq8dSoa {
    fn from_u8_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len() % 8, 0);
        let k = bytes.len() / 8;
        let mut c: [Vec<f32>; 8] = std::array::from_fn(|_| vec![0.0f32; k]);
        let mut hn2 = vec![0.0f32; k];
        for i in 0..k {
            let mut n2 = 0.0f32;
            for j in 0..8 {
                let v = f32::from(bytes[i * 8 + j]) * (1.0 / 64.0);
                c[j][i] = v;
                n2 += v * v;
            }
            hn2[i] = 0.5 * n2;
        }
        Self { k, c, hn2 }
    }

    fn get_16() -> &'static Self {
        static CB: OnceLock<AbsVq8dSoa> = OnceLock::new();
        CB.get_or_init(|| Self::from_u8_bytes(ABSVQ_8D16_CB))
    }

    fn get_256() -> &'static Self {
        static CB: OnceLock<AbsVq8dSoa> = OnceLock::new();
        CB.get_or_init(|| Self::from_u8_bytes(ABSVQ_8D256_CB))
    }

    fn get_4096() -> &'static Self {
        static CB: OnceLock<AbsVq8dSoa> = OnceLock::new();
        CB.get_or_init(|| Self::from_u8_bytes(ABSVQ_4096_CB))
    }

    /// Evaluates one 8D candidate `cand_i` under exact right-to-left `L_{j,j}` sign + Cholesky
    /// metric `||(c * s - w_tgt) L_{j,j}||_2^2`.
    #[inline]
    fn score_l_metric_8d(
        &self,
        cand_i: usize,
        w_tgt: &[f32; 8],
        l_256: &[f32],
        c0: usize,
        s: f32,
    ) -> (f32, u8) {
        let mut ev = [0.0f32; 8];
        let mut d_tot = 0.0f32;
        let mut sgn = 0u8;
        for col in (0..8).rev() {
            let mut rem = 0.0f32;
            for rr in (col + 1)..8 {
                rem = ev[rr].mul_add(l_256[(c0 + rr) * 256 + (c0 + col)], rem);
            }
            let diag = l_256[(c0 + col) * 256 + (c0 + col)];
            let ps = self.c[col][cand_i] * s;
            let wt_c = w_tgt[col];
            let ep = ps - wt_c;
            let em = -ps - wt_c;
            let dp = ep.mul_add(diag, rem);
            let dm = em.mul_add(diag, rem);
            if dp * dp <= dm * dm {
                ev[col] = ep;
                d_tot = dp.mul_add(dp, d_tot);
            } else {
                sgn |= 1u8 << col;
                ev[col] = em;
                d_tot = dm.mul_add(dm, d_tot);
            }
        }
        (d_tot, sgn)
    }

    /// Exact `L_{j,j}`-metric Block-8 search:
    /// - For `K <= 256` (`AbsVq8d16`, `AbsVq8d256`): exhaustive over all prototypes.
    /// - For `K == 4096` (`AbsVq4096`): mirrors the GPU TC kernel's 16 strided 256-entry
    ///   Euclidean buckets (`bucket = (((idx & 63) >> 4) << 2) | ((idx & 7) >> 1)`) and
    ///   re-ranks those 16 candidates with the exact 8-step `L_{j,j}` sign/metric scorer.
    #[inline]
    fn nearest_l_metric(
        &self,
        w_tgt: &[f32; 8],
        l_256: &[f32],
        c0: usize,
        s: f32,
        inv_s: f32,
    ) -> (usize, u8) {
        let mut best_d = f32::INFINITY;
        let mut best_idx = 0usize;
        let mut best_sgn = 0u8;
        if self.k <= 256 {
            for cand_i in 0..self.k {
                let (d_tot, sgn) = self.score_l_metric_8d(cand_i, w_tgt, l_256, c0, s);
                if d_tot < best_d {
                    best_d = d_tot;
                    best_idx = cand_i;
                    best_sgn = sgn;
                }
            }
            return (best_idx, best_sgn);
        }

        // 4096-entry codebook: 16-bucket Euclidean shortlist (exact match to GPU TC shortlist)
        let u0 = w_tgt[0].abs() * inv_s;
        let u1 = w_tgt[1].abs() * inv_s;
        let u2 = w_tgt[2].abs() * inv_s;
        let u3 = w_tgt[3].abs() * inv_s;
        let u4 = w_tgt[4].abs() * inv_s;
        let u5 = w_tgt[5].abs() * inv_s;
        let u6 = w_tgt[6].abs() * inv_s;
        let u7 = w_tgt[7].abs() * inv_s;
        let c0s = self.c[0].as_slice();
        let c1s = self.c[1].as_slice();
        let c2s = self.c[2].as_slice();
        let c3s = self.c[3].as_slice();
        let c4s = self.c[4].as_slice();
        let c5s = self.c[5].as_slice();
        let c6s = self.c[6].as_slice();
        let c7s = self.c[7].as_slice();
        let hn2 = self.hn2.as_slice();

        let mut bucket_best = [f32::NEG_INFINITY; 16];
        let mut bucket_idx = [0usize; 16];
        let mut tile = [0.0f32; 64];
        let mut base = 0usize;
        while base + 64 <= self.k {
            for (t, slot) in tile.iter_mut().enumerate() {
                let idx = base + t;
                let d0 = u0.mul_add(c0s[idx], u1 * c1s[idx]);
                let d1 = u2.mul_add(c2s[idx], u3 * c3s[idx]);
                let d2 = u4.mul_add(c4s[idx], u5 * c5s[idx]);
                let d3 = u6.mul_add(c6s[idx], u7 * c7s[idx]);
                *slot = (d0 + d1) + (d2 + d3) - hn2[idx];
            }
            for (t, &sc) in tile.iter().enumerate() {
                let b = ((t >> 4) << 2) | ((t & 7) >> 1);
                if sc > bucket_best[b] {
                    bucket_best[b] = sc;
                    bucket_idx[b] = base + t;
                }
            }
            base += 64;
        }
        for &cand_i in &bucket_idx {
            let (d_tot, sgn) = self.score_l_metric_8d(cand_i, w_tgt, l_256, c0, s);
            if d_tot < best_d || (d_tot.to_bits() == best_d.to_bits() && cand_i < best_idx) {
                best_d = d_tot;
                best_idx = cand_i;
                best_sgn = sgn;
            }
        }
        (best_idx, best_sgn)
    }

    #[inline]
    fn proto(&self, idx: usize) -> [f32; 8] {
        [
            self.c[0][idx],
            self.c[1][idx],
            self.c[2][idx],
            self.c[3][idx],
            self.c[4][idx],
            self.c[5][idx],
            self.c[6][idx],
            self.c[7][idx],
        ]
    }
}

// ---------------------------------------------------------------------------
// Double-Precision FWHT-256 & Hessian / Cholesky Builders
// ---------------------------------------------------------------------------

/// In-place normalized 256-point Fast Walsh-Hadamard Transform in `f64`
/// (`H_256 = H_256^T = H_256^{-1}`).
#[inline]
fn fwht_256_inplace_f64(vec: &mut [f64; 256]) {
    let mut stride = 1usize;
    while stride < 256 {
        let mut base = 0usize;
        while base < 256 {
            for idx in base..base + stride {
                let lo = vec[idx];
                let hi = vec[idx + stride];
                vec[idx] = lo + hi;
                vec[idx + stride] = lo - hi;
            }
            base += 2 * stride;
        }
        stride <<= 1;
    }
    for elem in vec.iter_mut() {
        *elem *= 0.0625;
    }
}

/// Computes the symmetric empirical Hessian `H = (X^T X) / seq_len` (`[dim, dim]` in `f64`),
/// offloading to GPU `cublasDgemm_v2` on CUDA hosts when `dim >= 512` and falling back to
/// cache-tiled parallel CPU outer products otherwise. Falls back to the identity matrix when `seq_len == 0`.
#[must_use]
pub fn collect_h_ffn_f64(x_ffn: &[f32], seq_len: usize, dim: usize) -> Vec<f64> {
    assert_eq!(x_ffn.len(), seq_len * dim);
    if seq_len > 0
        && dim >= 512
        && crate::dsv41_ldlq_linalg::cublas_linalg_available()
        && let Ok(h) = crate::dsv41_ldlq_linalg::gpu_collect_h_ffn_f64(x_ffn, seq_len, dim)
    {
        return h;
    }
    collect_h_ffn_f64_cpu(x_ffn, seq_len, dim)
}

/// Pure-CPU reference implementation of `H = (X^T X) / seq_len` (`[dim, dim]` in `f64`).
#[must_use]
pub(crate) fn collect_h_ffn_f64_cpu(x_ffn: &[f32], seq_len: usize, dim: usize) -> Vec<f64> {
    const TILE: usize = 64;
    assert_eq!(x_ffn.len(), seq_len * dim);
    let mut h = vec![0.0f64; dim * dim];
    if seq_len == 0 {
        for i in 0..dim {
            h[i * dim + i] = 1.0;
        }
        return h;
    }

    let n_tiles = dim.div_ceil(TILE);
    let mut tile_pairs: Vec<(usize, usize)> = Vec::with_capacity(n_tiles * (n_tiles + 1) / 2);
    for ti in 0..n_tiles {
        for tj in 0..=ti {
            tile_pairs.push((ti, tj));
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(tile_pairs.len().max(1));
    let pairs_per_thread = tile_pairs.len().div_ceil(n_threads);
    #[expect(clippy::cast_precision_loss, reason = "seq_len fits cleanly in f64")]
    let inv_n = 1.0 / (seq_len as f64);

    let mut tile_results: Vec<Vec<(usize, usize, Vec<f64>)>> = vec![Vec::new(); n_threads];

    std::thread::scope(|scope| {
        let mut pair_offset = 0usize;
        for out_vec in &mut tile_results {
            if pair_offset >= tile_pairs.len() {
                break;
            }
            let take = pairs_per_thread.min(tile_pairs.len() - pair_offset);
            let slice = &tile_pairs[pair_offset..pair_offset + take];
            pair_offset += take;
            scope.spawn(move || {
                for &(ti, tj) in slice {
                    let i0 = ti * TILE;
                    let i1 = (i0 + TILE).min(dim);
                    let j0 = tj * TILE;
                    let j1 = (j0 + TILE).min(dim);
                    let rows = i1 - i0;
                    let cols = j1 - j0;
                    let mut acc = vec![0.0f64; rows * cols];
                    for t in 0..seq_len {
                        let base = t * dim;
                        let xi = &x_ffn[base + i0..base + i1];
                        let xj = &x_ffn[base + j0..base + j1];
                        for li in 0..rows {
                            let vi = f64::from(xi[li]);
                            let acc_row = &mut acc[li * cols..(li + 1) * cols];
                            for lj in 0..cols {
                                acc_row[lj] += vi * f64::from(xj[lj]);
                            }
                        }
                    }
                    for v in &mut acc {
                        *v *= inv_n;
                    }
                    out_vec.push((ti, tj, acc));
                }
            });
        }
    });

    for batch in tile_results {
        for (ti, tj, acc) in batch {
            let i0 = ti * TILE;
            let i1 = (i0 + TILE).min(dim);
            let j0 = tj * TILE;
            let j1 = (j0 + TILE).min(dim);
            let rows = i1 - i0;
            let cols = j1 - j0;
            for li in 0..rows {
                let gi = i0 + li;
                for lj in 0..cols {
                    let gj = j0 + lj;
                    let val = acc[li * cols + lj];
                    h[gi * dim + gj] = val;
                    h[gj * dim + gi] = val;
                }
            }
        }
    }
    h
}

/// Pure-CPU reference cross-covariance `C = (A^T B) / seq_len` (`[dim, dim]` row-major `f64`).
pub(crate) fn collect_cross_cov_f64_cpu(
    a: &[f32],
    b: &[f32],
    seq_len: usize,
    dim: usize,
) -> Vec<f64> {
    const TILE: usize = 64;
    assert_eq!(a.len(), seq_len * dim);
    assert_eq!(b.len(), seq_len * dim);
    let mut c_mat = vec![0.0f64; dim * dim];
    if seq_len == 0 || dim == 0 {
        return c_mat;
    }

    let n_tiles = dim.div_ceil(TILE);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_tiles.max(1));
    let tiles_per_t = n_tiles.div_ceil(n_threads);
    #[expect(clippy::cast_precision_loss, reason = "seq_len fits cleanly in f64")]
    let inv_n = 1.0 / (seq_len as f64);

    std::thread::scope(|scope| {
        let mut rem = c_mat.as_mut_slice();
        let mut ti0 = 0usize;
        while ti0 < n_tiles {
            let take_tiles = tiles_per_t.min(n_tiles - ti0);
            let i_start = ti0 * TILE;
            let i_end = ((ti0 + take_tiles) * TILE).min(dim);
            let band_rows = i_end - i_start;
            let (band, next) = rem.split_at_mut(band_rows * dim);
            rem = next;
            let start_ti = ti0;
            ti0 += take_tiles;
            scope.spawn(move || {
                let mut acc = vec![0.0f64; TILE * TILE];
                for lti in 0..take_tiles {
                    let gti = start_ti + lti;
                    let i0 = gti * TILE;
                    let i1 = (i0 + TILE).min(dim);
                    let rows = i1 - i0;
                    let local_i0 = i0 - i_start;
                    for tj in 0..n_tiles {
                        let j0 = tj * TILE;
                        let j1 = (j0 + TILE).min(dim);
                        let cols = j1 - j0;
                        acc[..rows * cols].fill(0.0);
                        for t in 0..seq_len {
                            let base = t * dim;
                            let ai = &a[base + i0..base + i1];
                            let bj = &b[base + j0..base + j1];
                            for li in 0..rows {
                                let vi = f64::from(ai[li]);
                                let acc_row = &mut acc[li * cols..(li + 1) * cols];
                                for lj in 0..cols {
                                    acc_row[lj] += vi * f64::from(bj[lj]);
                                }
                            }
                        }
                        for li in 0..rows {
                            let dst_row =
                                &mut band[(local_i0 + li) * dim + j0..(local_i0 + li) * dim + j1];
                            let src_row = &acc[li * cols..(li + 1) * cols];
                            for (dst, &v) in dst_row.iter_mut().zip(src_row) {
                                *dst = v * inv_n;
                            }
                        }
                    }
                }
            });
        }
    });

    c_mat
}

/// Parallel right-looking in-place lower-triangular Cholesky factorization (`A = L L^T`) on
/// `[dim, dim]` row-major `l_mat` whose lower triangle contains the symmetric positive-definite
/// matrix `A`.
pub(crate) fn cholesky_lower_f64_inplace_cpu(l_mat: &mut [f64], dim: usize) {
    assert_eq!(l_mat.len(), dim * dim);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(dim.max(1));
    let mut col_k = vec![0.0f64; dim];
    for k in 0..dim {
        let diag = l_mat[k * dim + k].max(1e-18).sqrt();
        l_mat[k * dim + k] = diag;
        let inv_diag = 1.0 / diag;
        let rem_rows = dim - (k + 1);
        if rem_rows == 0 {
            break;
        }
        for i_off in 0..rem_rows {
            let v = l_mat[(k + 1 + i_off) * dim + k] * inv_diag;
            l_mat[(k + 1 + i_off) * dim + k] = v;
            col_k[i_off] = v;
        }
        if rem_rows >= 256 && n_threads > 1 {
            let chunk = rem_rows.div_ceil(n_threads);
            let l_rest = &mut l_mat[(k + 1) * dim..];
            let col_slice = &col_k[..rem_rows];
            std::thread::scope(|scope| {
                let mut slice = l_rest;
                let mut r0 = 0usize;
                while r0 < rem_rows {
                    let take = chunk.min(rem_rows - r0);
                    let (part, next) = slice.split_at_mut(take * dim);
                    slice = next;
                    let start = r0;
                    r0 += take;
                    scope.spawn(move || {
                        for lr in 0..take {
                            let i_off = start + lr;
                            let li = col_slice[i_off];
                            let row_slice =
                                &mut part[lr * dim + (k + 1)..=lr * dim + k + 1 + i_off];
                            for (dst, &lj) in row_slice.iter_mut().zip(&col_slice[..=i_off]) {
                                *dst -= li * lj;
                            }
                        }
                    });
                }
            });
        } else {
            let col_slice = &col_k[..rem_rows];
            for i_off in 0..rem_rows {
                let li = col_slice[i_off];
                let row_start = (k + 1 + i_off) * dim + (k + 1);
                let row_slice = &mut l_mat[row_start..=row_start + i_off];
                for (dst, &lj) in row_slice.iter_mut().zip(&col_slice[..=i_off]) {
                    *dst -= li * lj;
                }
            }
        }
    }
}

/// Computes `T_rot = H_256 (I + alpha * M_delta^T) H_256` (`[dim, dim]`, row-major `f32`) given
/// a precomputed `h_qq = (1/N) X_q^T X_q`, offloading to GPU `libcublas` when available.
fn compute_full_dim_comp_rot_from_hqq_f32(
    h_qq: &[f64],
    x_q: &[f32],
    x_ref: &[f32],
    seq_len: usize,
    dim: usize,
    alpha: f32,
    comp_damp: f32,
) -> Option<Vec<f32>> {
    if seq_len > 0
        && dim >= 512
        && alpha > 0.0
        && crate::dsv41_ldlq_linalg::cublas_linalg_available()
        && let Ok(res) = crate::dsv41_ldlq_linalg::gpu_compute_full_dim_comp_rot_f32(
            Some(h_qq),
            x_q,
            x_ref,
            seq_len,
            dim,
            alpha,
            comp_damp,
        )
    {
        return res;
    }
    compute_full_dim_comp_rot_from_hqq_f32_cpu(h_qq, x_q, x_ref, seq_len, dim, alpha, comp_damp)
}

#[expect(
    clippy::too_many_lines,
    reason = "computes cross-covariance, parallel damped Cholesky, parallel L L^T solve for M_delta, and two-sided block-256 FWHT into T_rot"
)]
pub(crate) fn compute_full_dim_comp_rot_from_hqq_f32_cpu(
    h_qq: &[f64],
    x_q: &[f32],
    x_ref: &[f32],
    seq_len: usize,
    dim: usize,
    alpha: f32,
    comp_damp: f32,
) -> Option<Vec<f32>> {
    assert_eq!(h_qq.len(), dim * dim);
    assert_eq!(x_q.len(), seq_len * dim);
    assert_eq!(x_ref.len(), seq_len * dim);
    assert!(dim.is_multiple_of(256));
    if seq_len == 0 || dim == 0 || alpha <= 0.0 {
        return None;
    }

    let mut dx = vec![0.0f32; seq_len * dim];
    let mut dx_norm2 = 0.0f64;
    let mut xref_norm2 = 0.0f64;
    for ((dst, &xq), &xr) in dx.iter_mut().zip(x_q).zip(x_ref) {
        let d = xq - xr;
        *dst = d;
        dx_norm2 += f64::from(d) * f64::from(d);
        xref_norm2 += f64::from(xr) * f64::from(xr);
    }
    if xref_norm2 <= 0.0 || dx_norm2 <= 1e-12 * xref_norm2 {
        return None;
    }

    let c_qd = collect_cross_cov_f64_cpu(x_q, &dx, seq_len, dim);
    drop(dx);

    // Build damped lower-triangular Cholesky `H_qq + comp_damp * mean(diag(H_qq)) * I = L L^T`.
    let mut trace = 0.0f64;
    for r in 0..dim {
        trace += h_qq[r * dim + r];
    }
    #[expect(clippy::cast_precision_loss, reason = "dim fits cleanly in f64")]
    let diag_add = f64::from(comp_damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);
    let mut l_mat = vec![0.0f64; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut v = f64::midpoint(h_qq[i * dim + j], h_qq[j * dim + i]);
            if i == j {
                v += diag_add;
            }
            l_mat[i * dim + j] = v;
        }
    }
    cholesky_lower_f64_inplace_cpu(&mut l_mat, dim);

    let n_chunks = dim / 256;
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(dim.max(1));
    let alpha_f64 = f64::from(alpha);

    // Solve `L L^T m_j = -C_qd[:, j]` in parallel across columns `j in 0..dim`.
    // Notice `m_j[i] = M_delta[i, j] = M_delta^T[j, i]`, so row `j` of `T = I + alpha * M_delta^T`
    // is formed directly in-place and immediately transformed by row-wise block-256 FWHT (`T H_256`).
    let mut tmp = vec![0.0f64; dim * dim];
    {
        let cols_per_t = dim.div_ceil(n_threads);
        let l_ref = &l_mat;
        let c_ref = &c_qd;
        std::thread::scope(|scope| {
            let mut rem = tmp.as_mut_slice();
            let mut j0 = 0usize;
            while j0 < dim {
                let take = cols_per_t.min(dim - j0);
                let (part, next) = rem.split_at_mut(take * dim);
                rem = next;
                let start_j = j0;
                j0 += take;
                scope.spawn(move || {
                    let mut y = vec![0.0f64; dim];
                    let mut blk = [0.0f64; 256];
                    for lj in 0..take {
                        let gj = start_j + lj;
                        // Forward substitution: `L y = -C_qd[:, gj]` (contiguous row reads of `L`).
                        for i in 0..dim {
                            let l_row = &l_ref[i * dim..i * dim + i];
                            let mut sum = -c_ref[i * dim + gj];
                            for (lv, &yk) in l_row.iter().zip(&y[..i]) {
                                sum -= lv * yk;
                            }
                            let diag = l_ref[i * dim + i];
                            y[i] = if diag > 1e-18 { sum / diag } else { 0.0 };
                        }
                        // Column-oriented back-substitution: `L^T m = y` (contiguous row reads of `L`).
                        for i in (0..dim).rev() {
                            let diag = l_ref[i * dim + i];
                            let mi = if diag > 1e-18 { y[i] / diag } else { 0.0 };
                            y[i] = mi;
                            let l_row = &l_ref[i * dim..i * dim + i];
                            for (yk, &lv) in y[..i].iter_mut().zip(l_row) {
                                *yk -= mi * lv;
                            }
                        }
                        // Form row `gj` of `T = I + alpha * M_delta^T` and apply row-wise block-256 FWHT.
                        for v in &mut y {
                            *v *= alpha_f64;
                        }
                        y[gj] += 1.0;
                        let dst_row = &mut part[lj * dim..(lj + 1) * dim];
                        for ch in 0..n_chunks {
                            let off = ch * 256;
                            blk.copy_from_slice(&y[off..off + 256]);
                            fwht_256_inplace_f64(&mut blk);
                            dst_row[off..off + 256].copy_from_slice(&blk);
                        }
                    }
                });
            }
        });
    }
    drop(l_mat);
    drop(c_qd);

    // Column-wise block-256 FWHT: `T_rot = H_256 (T H_256)` cast to `f32`, parallel across chunk-rows.
    let mut t_rot = vec![0.0f32; dim * dim];
    {
        let ch_per_t = n_chunks.div_ceil(n_threads);
        let tmp_ref = &tmp;
        std::thread::scope(|scope| {
            let mut rem = t_rot.as_mut_slice();
            let mut ch0 = 0usize;
            while ch0 < n_chunks {
                let take_ch = ch_per_t.min(n_chunks - ch0);
                let (part, next) = rem.split_at_mut(take_ch * 256 * dim);
                rem = next;
                let start_ch = ch0;
                ch0 += take_ch;
                scope.spawn(move || {
                    let mut col = [0.0f64; 256];
                    for lch in 0..take_ch {
                        let gch = start_ch + lch;
                        let r_base = gch * 256;
                        for c in 0..dim {
                            for r in 0..256 {
                                col[r] = tmp_ref[(r_base + r) * dim + c];
                            }
                            fwht_256_inplace_f64(&mut col);
                            for r in 0..256 {
                                #[expect(
                                    clippy::cast_possible_truncation,
                                    reason = "rotated compensation matrix fits f32"
                                )]
                                {
                                    part[(lch * 256 + r) * dim + c] = col[r] as f32;
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    Some(t_rot)
}

/// Computes the shrinkage-safe Cross-Layer Ridge Drift Compensation matrix in block-256 FWHT
/// space:
/// `T_rot = H_256 (I + alpha * M_delta^T) H_256` (`[dim, dim]` row-major `f32`),
/// where `M_delta` solves `(H_qq + comp_damp * mean(diag(H_qq)) * I) M_delta = -C_qd` with
/// `H_qq = (1/N) X_q^T X_q`, `Delta_X = X_q - X_ref`, and `C_qd = (1/N) X_q^T Delta_X`.
///
/// Applying `W_rot* = W_rot @ T_rot` shifts `W* = W (I + alpha * M_delta^T)` so `X_q (W*)^T`
/// tracks `X_ref W^T` while `comp_damp -> inf` shrinks `Delta W -> 0` (never shrinking `W -> 0`).
///
/// Returns `None` when `seq_len == 0`, `alpha <= 0.0`, or
/// `||X_q - X_ref||_F^2 <= 1e-12 * ||X_ref||_F^2` (zero overhead at layer 0!).
#[must_use]
pub fn compute_full_dim_comp_rot_f32(
    x_q: &[f32],
    x_ref: &[f32],
    seq_len: usize,
    dim: usize,
    alpha: f32,
    comp_damp: f32,
) -> Option<Vec<f32>> {
    assert_eq!(x_q.len(), seq_len * dim);
    assert_eq!(x_ref.len(), seq_len * dim);
    assert!(dim.is_multiple_of(256));
    if seq_len == 0 || dim == 0 || alpha <= 0.0 {
        return None;
    }

    // Fast layer-0 / zero-drift early exit before allocating or computing `H_qq`.
    let mut dx_norm2 = 0.0f64;
    let mut xref_norm2 = 0.0f64;
    for (&xq, &xr) in x_q.iter().zip(x_ref) {
        let d = f64::from(xq) - f64::from(xr);
        dx_norm2 += d * d;
        xref_norm2 += f64::from(xr) * f64::from(xr);
    }
    if xref_norm2 <= 0.0 || dx_norm2 <= 1e-12 * xref_norm2 {
        return None;
    }

    let h_qq = collect_h_ffn_f64(x_q, seq_len, dim);
    compute_full_dim_comp_rot_from_hqq_f32(&h_qq, x_q, x_ref, seq_len, dim, alpha, comp_damp)
}

/// Applies rotated-space compensation `w_rot <- w_rot @ t_rot` in-place to a contiguous batch of
/// rotated weight rows (`w_rot.len() == n_rows * dim`, `t_rot.len() == dim * dim`, row-major `f32`).
pub fn apply_comp_rot_cpu(w_rot: &mut [f32], t_rot: &[f32], dim: usize) {
    assert!(dim > 0 && w_rot.len().is_multiple_of(dim));
    assert_eq!(t_rot.len(), dim * dim);
    let n_rows = w_rot.len() / dim;
    if n_rows == 0 {
        return;
    }

    let mut out = vec![0.0f32; n_rows * dim];
    let mut r = 0usize;
    while r + 4 <= n_rows {
        let s0 = &w_rot[r * dim..(r + 1) * dim];
        let s1 = &w_rot[(r + 1) * dim..(r + 2) * dim];
        let s2 = &w_rot[(r + 2) * dim..(r + 3) * dim];
        let s3 = &w_rot[(r + 3) * dim..(r + 4) * dim];
        let (d0, rest) = out[r * dim..].split_at_mut(dim);
        let (d1, rest) = rest.split_at_mut(dim);
        let (d2, rest) = rest.split_at_mut(dim);
        let d3 = &mut rest[..dim];
        for k in 0..dim {
            let (v0, v1, v2, v3) = (s0[k], s1[k], s2[k], s3[k]);
            let mat_row = &t_rot[k * dim..(k + 1) * dim];
            for c in 0..dim {
                let tv = mat_row[c];
                d0[c] = v0.mul_add(tv, d0[c]);
                d1[c] = v1.mul_add(tv, d1[c]);
                d2[c] = v2.mul_add(tv, d2[c]);
                d3[c] = v3.mul_add(tv, d3[c]);
            }
        }
        r += 4;
    }
    while r < n_rows {
        let sr = &w_rot[r * dim..(r + 1) * dim];
        let dr = &mut out[r * dim..(r + 1) * dim];
        for k in 0..dim {
            let vk = sr[k];
            let mat_row = &t_rot[k * dim..(k + 1) * dim];
            for c in 0..dim {
                dr[c] = vk.mul_add(mat_row[c], dr[c]);
            }
        }
        r += 1;
    }
    w_rot.copy_from_slice(&out);
}

/// Inverts a lower-triangular `n x n` matrix stored row-major inside `l_src` (stride `l_stride`,
/// starting at `(row0, col0)`), returning the lower-triangular inverse as `f32` (`n * n`).
fn invert_lower_tri_block_f64_to_f32(
    l_src: &[f64],
    l_stride: usize,
    row0: usize,
    col0: usize,
    n: usize,
) -> Vec<f32> {
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        let diag = l_src[(row0 + i) * l_stride + (col0 + i)];
        let inv_diag = if diag.abs() > 1e-18 { 1.0 / diag } else { 0.0 };
        inv[i * n + i] = inv_diag;
        for j in 0..i {
            let mut s = 0.0f64;
            for k in j..i {
                s += l_src[(row0 + i) * l_stride + (col0 + k)] * inv[k * n + j];
            }
            inv[i * n + j] = -s * inv_diag;
        }
    }
    #[expect(clippy::cast_possible_truncation, reason = "inverse factor fits f32")]
    inv.into_iter().map(|v| v as f32).collect()
}

/// Extracts `256 / blk_sz` small lower-triangular diagonal block inverses (`blk_sz in {4, 8}`)
/// from a `256 x 256` lower-triangular `f32` matrix (e.g. produced by GPU batched Cholesky),
/// performing the tiny `4x4` / `8x8` inversion in `f64` for full precision.
fn extract_sub_inv_diag_256_f32(l_256: &[f32], blk_sz: usize) -> Vec<f32> {
    let n_blks = 256 / blk_sz;
    let blk_elems = blk_sz * blk_sz;
    let mut out = Vec::with_capacity(n_blks * blk_elems);
    let mut sub = vec![0.0_f64; blk_elems];
    for b in 0..n_blks {
        let off = b * blk_sz;
        for i in 0..blk_sz {
            for j in 0..=i {
                sub[i * blk_sz + j] = f64::from(l_256[(off + i) * 256 + (off + j)]);
            }
            for j in (i + 1)..blk_sz {
                sub[i * blk_sz + j] = 0.0;
            }
        }
        let inv = invert_lower_tri_block_f64_to_f32(&sub, blk_sz, 0, 0, blk_sz);
        out.extend_from_slice(&inv);
    }
    out
}

/// Extracts `256 / blk_sz` small lower-triangular diagonal block inverses (`blk_sz in {4, 8}`)
/// from a `256 x 256` lower-triangular matrix in `f64`.
fn extract_sub_inv_diag_256(
    l_256: &[f64],
    l_stride: usize,
    base: usize,
    blk_sz: usize,
) -> Vec<f32> {
    let n_blks = 256 / blk_sz;
    let blk_elems = blk_sz * blk_sz;
    let mut out = Vec::with_capacity(n_blks * blk_elems);
    for b in 0..n_blks {
        let off = base + b * blk_sz;
        let inv = invert_lower_tri_block_f64_to_f32(l_256, l_stride, off, off, blk_sz);
        out.extend_from_slice(&inv);
    }
    out
}

/// Precomputed Full-Dim (`dim x dim`, e.g. `5120 x 5120`) Cholesky LDLQ factors in the block-256
/// Walsh-Hadamard domain, shared across all experts (`W1` and `W3`) and all recipes at one layer.
#[derive(Debug, Clone)]
pub struct FullDimLdlqFactors {
    pub dim: usize,
    pub n_chunks: usize,
    pub damp: f32,
    /// Per-chunk `256 x 256` lower-triangular diagonal block `L_{ch, ch}` (`f32`, row-major).
    l_diag: Vec<Vec<f32>>,
    /// Per-chunk `256 x 256` lower-triangular inverse `L_{ch, ch}^{-1}` (`f32`, row-major).
    l_diag_inv: Vec<Vec<f32>>,
    /// Per-chunk `64 x (4 x 4)` lower-triangular sub-block inverses for `AbsVq4d256`.
    inv_diag_4: Vec<Vec<f32>>,
    /// Per-chunk `32 x (8 x 8)` lower-triangular sub-block inverses for `AbsVq4096/8d256/8d16`.
    inv_diag_8: Vec<Vec<f32>>,
    /// Per-chunk off-diagonal block `L[ch*256..(ch+1)*256, 0..ch*256]` (`[256, ch*256]` row-major).
    l_off: Vec<Vec<f32>>,
    /// Per-chunk pre-multiplied off-diagonal block `L_off_eff[ch][:, c*256..(c+1)*256] =
    /// L_off[ch][:, c*256..(c+1)*256] @ L_inv[c]` (`[256, ch*256]` row-major), so
    /// `E_later @ L_off_eff == (E_later @ L_off) @ L_inv` with ZERO extra GEMMs and allows
    /// `T16` CUDA kernels to skip `t16_ltri_vec256_elem` (`l_inv = nullptr`).
    l_off_linv: Vec<Vec<f32>>,
    /// Optional rotated-space Cross-Layer Ridge Drift Compensation matrix
    /// `T_rot = H_256 (I + alpha * M_delta^T) H_256` (`[dim, dim]`, row-major `f32`).
    /// When `Some`, both CPU and GPU Full-Dim LDLQ apply `W_rot* = W_rot @ T_rot` prior to
    /// right-to-left quantization.
    pub comp_rot: Option<Vec<f32>>,
}

impl FullDimLdlqFactors {
    /// Attaches an optional rotated-space drift compensation matrix `T_rot` (`[dim, dim]`,
    /// row-major `f32`) to this Full-Dim factor set.
    #[must_use]
    pub fn with_comp_rot(mut self, comp_rot: Option<Vec<f32>>) -> Self {
        if let Some(ref t) = comp_rot {
            assert_eq!(
                t.len(),
                self.dim * self.dim,
                "comp_rot length ({}) must equal dim * dim ({})",
                t.len(),
                self.dim * self.dim
            );
        }
        self.comp_rot = comp_rot;
        self
    }

    /// Returns the optional rotated-space drift compensation matrix `T_rot` (`[dim, dim]`).
    #[inline]
    #[must_use]
    pub fn comp_rot(&self) -> Option<&[f32]> {
        self.comp_rot.as_deref()
    }

    /// Per-chunk `256 x 256` lower-triangular diagonal blocks `L_{ch, ch}` (cross-platform).
    #[inline]
    #[must_use]
    pub(crate) fn l_diag_blocks(&self) -> &[Vec<f32>] {
        &self.l_diag
    }

    /// Per-chunk off-diagonal blocks `L[ch*256..(ch+1)*256, 0..ch*256]` (cross-platform).
    #[inline]
    #[must_use]
    pub(crate) fn l_off_blocks(&self) -> &[Vec<f32>] {
        &self.l_off
    }

    /// Per-chunk pre-multiplied off-diagonal blocks `L_off[ch][:, c*256..] @ L_inv[c]` (cross-platform).
    #[inline]
    #[must_use]
    pub fn l_off_linv_blocks(&self) -> &[Vec<f32>] {
        &self.l_off_linv
    }

    /// Per-chunk `256 x 256` lower-triangular diagonal blocks `L_{ch, ch}`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_diag(&self) -> &[Vec<f32>] {
        &self.l_diag
    }

    /// Per-chunk `256 x 256` lower-triangular inverses `L_{ch, ch}^{-1}`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_diag_inv(&self) -> &[Vec<f32>] {
        &self.l_diag_inv
    }

    /// Per-chunk `64 x (4 x 4)` sub-block inverses for `AbsVq4d256`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn inv_diag_4(&self) -> &[Vec<f32>] {
        &self.inv_diag_4
    }

    /// Per-chunk `32 x (8 x 8)` sub-block inverses for `AbsVq4096/8d256/8d16`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn inv_diag_8(&self) -> &[Vec<f32>] {
        &self.inv_diag_8
    }

    /// Per-chunk off-diagonal blocks `L[ch*256..(ch+1)*256, 0..ch*256]`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_off(&self) -> &[Vec<f32>] {
        &self.l_off
    }

    /// Per-chunk pre-multiplied off-diagonal blocks `L_off[ch][:, c*256..] @ L_inv[c]`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_off_linv(&self) -> &[Vec<f32>] {
        &self.l_off_linv
    }

    /// Builds full `[dim, dim]` Hadamard-domain Cholesky factors from symmetric `h_orig` (`f64`)
    /// with relative diagonal damping `damp * mean(diag(h_orig))`.
    /// Offloads 2D Block-256 FWHT + Blocked Cholesky to GPU `libcublas` when `dim >= 512` on CUDA hosts.
    #[must_use]
    pub fn from_hessian_f64(h_orig: &[f64], dim: usize, damp: f32) -> Self {
        assert_eq!(h_orig.len(), dim * dim);
        assert_eq!(dim % 256, 0);
        if dim >= 512
            && crate::dsv41_ldlq_linalg::cublas_linalg_available()
            && let Ok(l_mat) =
                crate::dsv41_ldlq_linalg::gpu_build_full_dim_cholesky_from_h_f64(h_orig, dim, damp)
        {
            return Self::extract_from_lower_l_f64(&l_mat, dim, damp);
        }
        Self::from_hessian_f64_cpu(h_orig, dim, damp)
    }

    /// Builds full `[dim, dim]` Hadamard-domain Cholesky factors directly from activations
    /// `x_ffn` (`[seq_len, dim]`), keeping `H_ffn -> 2D FWHT -> damped Blocked Cholesky` 100%
    /// resident on GPU when `libcublas` is available and `dim >= 512`.
    #[must_use]
    pub fn from_activations_f32(x_ffn: &[f32], seq_len: usize, dim: usize, damp: f32) -> Self {
        assert_eq!(x_ffn.len(), seq_len * dim);
        assert_eq!(dim % 256, 0);
        if seq_len > 0
            && dim >= 512
            && crate::dsv41_ldlq_linalg::cublas_linalg_available()
            && let Ok(l_mat) = crate::dsv41_ldlq_linalg::gpu_build_full_dim_cholesky_from_x_f32(
                x_ffn, seq_len, dim, damp,
            )
        {
            return Self::extract_from_lower_l_f64(&l_mat, dim, damp);
        }
        let h_ffn = collect_h_ffn_f64(x_ffn, seq_len, dim);
        Self::from_hessian_f64(&h_ffn, dim, damp)
    }

    fn from_hessian_f64_cpu(h_orig: &[f64], dim: usize, damp: f32) -> Self {
        let n_chunks = dim / 256;
        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(dim.max(1));

        // 1. Row-wise block-256 FWHT (parallel across rows).
        let mut tmp = vec![0.0f64; dim * dim];
        {
            let rows_per_t = dim.div_ceil(n_threads);
            std::thread::scope(|scope| {
                let mut rem = tmp.as_mut_slice();
                let mut r0 = 0usize;
                while r0 < dim {
                    let take = rows_per_t.min(dim - r0);
                    let (part, next) = rem.split_at_mut(take * dim);
                    rem = next;
                    let start = r0;
                    r0 += take;
                    scope.spawn(move || {
                        let mut blk = [0.0f64; 256];
                        for lr in 0..take {
                            let gr = start + lr;
                            for ch in 0..n_chunks {
                                let off = ch * 256;
                                blk.copy_from_slice(&h_orig[gr * dim + off..gr * dim + off + 256]);
                                fwht_256_inplace_f64(&mut blk);
                                part[lr * dim + off..lr * dim + off + 256].copy_from_slice(&blk);
                            }
                        }
                    });
                }
            });
        }

        // 2. Column-wise block-256 FWHT (parallel across chunk-rows).
        let mut h_rot = vec![0.0f64; dim * dim];
        {
            let ch_per_t = n_chunks.div_ceil(n_threads);
            let tmp_ref = &tmp;
            std::thread::scope(|scope| {
                let mut rem = h_rot.as_mut_slice();
                let mut ch0 = 0usize;
                while ch0 < n_chunks {
                    let take_ch = ch_per_t.min(n_chunks - ch0);
                    let (part, next) = rem.split_at_mut(take_ch * 256 * dim);
                    rem = next;
                    let start_ch = ch0;
                    ch0 += take_ch;
                    scope.spawn(move || {
                        let mut col = [0.0f64; 256];
                        for lch in 0..take_ch {
                            let gch = start_ch + lch;
                            let r_base = gch * 256;
                            for c in 0..dim {
                                for r in 0..256 {
                                    col[r] = tmp_ref[(r_base + r) * dim + c];
                                }
                                fwht_256_inplace_f64(&mut col);
                                for r in 0..256 {
                                    part[(lch * 256 + r) * dim + c] = col[r];
                                }
                            }
                        }
                    });
                }
            });
        }
        drop(tmp);

        let mut trace = 0.0f64;
        for r in 0..dim {
            trace += h_orig[r * dim + r];
        }
        #[expect(clippy::cast_precision_loss, reason = "dim fits f64")]
        let diag_add = f64::from(damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);

        // 3. Symmetrize lower triangle + add relative diagonal damping, then parallel right-looking Cholesky.
        let mut l_mat = vec![0.0f64; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let mut v = f64::midpoint(h_rot[i * dim + j], h_rot[j * dim + i]);
                if i == j {
                    v += diag_add;
                }
                l_mat[i * dim + j] = v;
            }
        }
        drop(h_rot);

        cholesky_lower_f64_inplace_cpu(&mut l_mat, dim);
        Self::extract_from_lower_l_f64(&l_mat, dim, damp)
    }

    fn extract_from_lower_l_f64(l_mat: &[f64], dim: usize, damp: f32) -> Self {
        let n_chunks = dim / 256;
        // 4. Extract compact per-chunk diagonal blocks, their 256x256 inverses, 4x4/8x8 sub-inverses,
        //    and off-diagonal L blocks.
        let mut l_diag = Vec::with_capacity(n_chunks);
        let mut l_diag_inv = Vec::with_capacity(n_chunks);
        let mut inv_diag_4 = Vec::with_capacity(n_chunks);
        let mut inv_diag_8 = Vec::with_capacity(n_chunks);
        let mut l_off = Vec::with_capacity(n_chunks);

        for ch in 0..n_chunks {
            let b0 = ch * 256;
            let mut diag_blk = vec![0.0f32; 256 * 256];
            for r in 0..256 {
                for c in 0..=r {
                    #[expect(clippy::cast_possible_truncation, reason = "Cholesky factor fits f32")]
                    {
                        diag_blk[r * 256 + c] = l_mat[(b0 + r) * dim + (b0 + c)] as f32;
                    }
                }
            }
            let diag_inv = invert_lower_tri_block_f64_to_f32(l_mat, dim, b0, b0, 256);
            let inv4 = extract_sub_inv_diag_256(l_mat, dim, b0, 4);
            let inv8 = extract_sub_inv_diag_256(l_mat, dim, b0, 8);
            let off_blk = if b0 > 0 {
                let mut off = vec![0.0f32; 256 * b0];
                for r in 0..256 {
                    let src_row = &l_mat[(b0 + r) * dim..(b0 + r) * dim + b0];
                    let dst_row = &mut off[r * b0..(r + 1) * b0];
                    for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "Cholesky factor fits f32"
                        )]
                        {
                            *dst = src as f32;
                        }
                    }
                }
                off
            } else {
                Vec::new()
            };

            l_diag.push(diag_blk);
            l_diag_inv.push(diag_inv);
            inv_diag_4.push(inv4);
            inv_diag_8.push(inv8);
            l_off.push(off_blk);
        }

        // Pre-multiply each column-block `c` of `l_off[ch]` (`ch > c`) on the right by
        // `l_diag_inv[c]` so `r_cross_eff = E_later @ L_off_eff == (E_later @ L_off) @ L_inv`
        // with ZERO extra GEMMs (uses GPU cuBLAS / parallel CPU per column-strip `c`).
        let mut l_off_linv: Vec<Vec<f32>> = (0..n_chunks)
            .map(|ch| vec![0.0_f32; 256 * ch * 256])
            .collect();
        for (c, inv_c) in l_diag_inv
            .iter()
            .enumerate()
            .take(n_chunks.saturating_sub(1))
        {
            let n_below = n_chunks - 1 - c;
            let rows_below = n_below * 256;
            let mut strip = vec![0.0_f32; rows_below * 256];
            for (bi, ch) in ((c + 1)..n_chunks).enumerate() {
                let b0 = ch * 256;
                let src = &l_off[ch];
                for r in 0..256 {
                    let s_off = r * b0 + c * 256;
                    let d_off = (bi * 256 + r) * 256;
                    strip[d_off..d_off + 256].copy_from_slice(&src[s_off..s_off + 256]);
                }
            }
            let prod =
                crate::dsv41_ldlq_linalg::matmul_f32_auto(&strip, inv_c, rows_below, 256, 256);
            for (bi, ch) in ((c + 1)..n_chunks).enumerate() {
                let b0 = ch * 256;
                let dst = &mut l_off_linv[ch];
                for r in 0..256 {
                    let s_off = (bi * 256 + r) * 256;
                    let d_off = r * b0 + c * 256;
                    dst[d_off..d_off + 256].copy_from_slice(&prod[s_off..s_off + 256]);
                }
            }
        }

        Self {
            dim,
            n_chunks,
            damp,
            l_diag,
            l_diag_inv,
            inv_diag_4,
            inv_diag_8,
            l_off,
            l_off_linv,
            comp_rot: None,
        }
    }

    /// Builds an identity-Hessian factor (`H = I_dim`, useful for testing equivalence to unweighted
    /// `AbsVQ`).
    #[must_use]
    pub fn identity(dim: usize, damp: f32) -> Self {
        let mut h = vec![0.0f64; dim * dim];
        for i in 0..dim {
            h[i * dim + i] = 1.0;
        }
        Self::from_hessian_f64(&h, dim, damp)
    }
}

/// Precomputed Block-256 (`n_chunks` independent `256 x 256` blocks) Cholesky LDLQ factors in the
/// Walsh-Hadamard domain (used for per-expert `W2` and pooled fallback `W2`).
#[derive(Debug, Clone)]
pub struct Block256LdlqFactors {
    pub dim: usize,
    pub n_chunks: usize,
    pub damp: f32,
    l_diag: Vec<Vec<f32>>,
    inv_diag_4: Vec<Vec<f32>>,
    inv_diag_8: Vec<Vec<f32>>,
}

impl Block256LdlqFactors {
    /// Per-chunk `256 x 256` lower-triangular diagonal blocks `L_{ch, ch}` (cross-platform).
    #[inline]
    #[must_use]
    pub(crate) fn l_diag_blocks(&self) -> &[Vec<f32>] {
        &self.l_diag
    }

    /// Per-chunk `256 x 256` lower-triangular diagonal blocks `L_{ch, ch}`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_diag(&self) -> &[Vec<f32>] {
        &self.l_diag
    }

    /// Per-chunk `64 x (4 x 4)` sub-block inverses for `AbsVq4d256`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn inv_diag_4(&self) -> &[Vec<f32>] {
        &self.inv_diag_4
    }

    /// Per-chunk `32 x (8 x 8)` sub-block inverses for `AbsVq4096/8d256/8d16`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn inv_diag_8(&self) -> &[Vec<f32>] {
        &self.inv_diag_8
    }

    /// Builds `n_chunks` independent `256 x 256` Hadamard-domain Cholesky factors from already
    /// rotated `h_rot_blocks` (`n_chunks` slices of `[256 * 256]` `f64` matrices in `H_256` space)
    /// and their corresponding diagonal damping offsets `diag_adds`.
    fn from_rotated_blocks_f64(h_rot_blocks: &[Vec<f64>], diag_adds: &[f64], damp: f32) -> Self {
        let n_chunks = h_rot_blocks.len();
        let dim = n_chunks * 256;
        let mut l_diag = Vec::with_capacity(n_chunks);
        let mut inv_diag_4 = Vec::with_capacity(n_chunks);
        let mut inv_diag_8 = Vec::with_capacity(n_chunks);
        let mut l_mat = vec![0.0f64; 256 * 256];

        for (h_rot, &diag_add) in h_rot_blocks.iter().zip(diag_adds) {
            assert_eq!(h_rot.len(), 256 * 256);
            l_mat.fill(0.0);
            for i in 0..256 {
                let row_i = i * 256;
                for j in 0..=i {
                    let mut sum = f64::midpoint(h_rot[row_i + j], h_rot[j * 256 + i]);
                    if i == j {
                        sum += diag_add;
                    }
                    let row_j = j * 256;
                    for k in 0..j {
                        sum -= l_mat[row_i + k] * l_mat[row_j + k];
                    }
                    if i == j {
                        l_mat[row_i + j] = sum.max(1e-18).sqrt();
                    } else {
                        l_mat[row_i + j] = sum / l_mat[row_j + j];
                    }
                }
            }
            #[expect(clippy::cast_possible_truncation, reason = "Cholesky factor fits f32")]
            let l_f32: Vec<f32> = l_mat.iter().map(|&v| v as f32).collect();
            let inv4 = extract_sub_inv_diag_256(&l_mat, 256, 0, 4);
            let inv8 = extract_sub_inv_diag_256(&l_mat, 256, 0, 8);
            l_diag.push(l_f32);
            inv_diag_4.push(inv4);
            inv_diag_8.push(inv8);
        }

        Self {
            dim,
            n_chunks,
            damp,
            l_diag,
            inv_diag_4,
            inv_diag_8,
        }
    }

    /// Builds `Block256LdlqFactors` directly from pre-factorized `256 x 256` lower-triangular
    /// `f32` Cholesky blocks (e.g. computed in parallel on CUDA via
    /// `laminar_ldlq_batched_chol256_f32`).
    #[must_use]
    pub fn from_lower_l_blocks_f32(l_blocks: &[Vec<f32>], damp: f32) -> Self {
        let n_chunks = l_blocks.len();
        let dim = n_chunks * 256;
        let mut l_diag = Vec::with_capacity(n_chunks);
        let mut inv_diag_4 = Vec::with_capacity(n_chunks);
        let mut inv_diag_8 = Vec::with_capacity(n_chunks);
        for l_blk in l_blocks {
            assert_eq!(l_blk.len(), 256 * 256);
            inv_diag_4.push(extract_sub_inv_diag_256_f32(l_blk, 4));
            inv_diag_8.push(extract_sub_inv_diag_256_f32(l_blk, 8));
            l_diag.push(l_blk.clone());
        }
        Self {
            dim,
            n_chunks,
            damp,
            l_diag,
            inv_diag_4,
            inv_diag_8,
        }
    }

    /// Builds `n_chunks` independent `256 x 256` Hadamard-domain Cholesky factors from
    /// `h_blocks` (`n_chunks` slices of `[256 * 256]` symmetric `f64` Hessians).
    #[must_use]
    pub fn from_blocks_f64(h_blocks: &[Vec<f64>], damp: f32) -> Self {
        let diag_adds: Vec<f64> = h_blocks
            .iter()
            .map(|h_blk| {
                assert_eq!(h_blk.len(), 256 * 256);
                let mut trace = 0.0f64;
                for r in 0..256 {
                    trace += h_blk[r * 256 + r];
                }
                f64::from(damp.max(1e-6)) * (trace / 256.0).max(1e-8)
            })
            .collect();

        if h_blocks.len() >= 16
            && crate::dsv41_ldlq_linalg::cublas_linalg_available()
            && let Ok(rot) = crate::dsv41_ldlq_linalg::gpu_fwht_2d_blocks_256_f64(h_blocks)
        {
            return Self::from_rotated_blocks_f64(&rot, &diag_adds, damp);
        }

        let mut tmp = vec![0.0f64; 256 * 256];
        let mut h_rot_blocks = Vec::with_capacity(h_blocks.len());
        let mut row = [0.0f64; 256];
        let mut col = [0.0f64; 256];
        for h_blk in h_blocks {
            for r in 0..256 {
                row.copy_from_slice(&h_blk[r * 256..(r + 1) * 256]);
                fwht_256_inplace_f64(&mut row);
                tmp[r * 256..(r + 1) * 256].copy_from_slice(&row);
            }
            let mut h_rot = vec![0.0f64; 256 * 256];
            for c in 0..256 {
                for r in 0..256 {
                    col[r] = tmp[r * 256 + c];
                }
                fwht_256_inplace_f64(&mut col);
                for r in 0..256 {
                    h_rot[r * 256 + c] = col[r];
                }
            }
            h_rot_blocks.push(h_rot);
        }

        Self::from_rotated_blocks_f64(&h_rot_blocks, &diag_adds, damp)
    }

    /// Builds Block-256 factors from the diagonal `256 x 256` blocks of a full `[dim, dim]` Hessian.
    #[must_use]
    pub fn from_full_hessian_f64(h_full: &[f64], dim: usize, damp: f32) -> Self {
        assert_eq!(h_full.len(), dim * dim);
        assert_eq!(dim % 256, 0);
        let n_chunks = dim / 256;
        let mut blocks = Vec::with_capacity(n_chunks);
        for ch in 0..n_chunks {
            let b0 = ch * 256;
            let mut blk = vec![0.0f64; 256 * 256];
            for r in 0..256 {
                blk[r * 256..(r + 1) * 256]
                    .copy_from_slice(&h_full[(b0 + r) * dim + b0..(b0 + r) * dim + b0 + 256]);
            }
            blocks.push(blk);
        }
        Self::from_blocks_f64(&blocks, damp)
    }

    /// Builds identity Block-256 factors (`n_chunks` copies of `I_256`).
    #[must_use]
    pub fn identity(dim: usize, damp: f32) -> Self {
        assert_eq!(dim % 256, 0);
        let n_chunks = dim / 256;
        let mut id = vec![0.0f64; 256 * 256];
        for i in 0..256 {
            id[i * 256 + i] = 1.0;
        }
        let blocks = vec![id; n_chunks];
        Self::from_blocks_f64(&blocks, damp)
    }
}

/// Complete Hybrid Hessian LDLQ factors for one DeepSeek-V4.1 decoder layer:
/// - `w13`: ONE shared Full-Dim `[hidden, hidden]` Cholesky factor for `W1` & `W3`,
/// - `w2_pooled`: ONE pooled Block-256 factor for fallback (`< min_expert_tokens` experts),
/// - `w2_experts`: per-expert Block-256 factors (`None` => cleanly fall back to `w2_pooled`).
#[derive(Debug, Clone)]
pub struct LayerLdlqFactors {
    pub w13: FullDimLdlqFactors,
    pub w2_pooled: Block256LdlqFactors,
    pub w2_experts: Vec<Option<Block256LdlqFactors>>,
    /// Diagnostic count of experts with `>= min_expert_tokens` calibration tokens.
    pub num_dedicated_w2_experts: usize,
    /// Diagnostic count of experts falling back to pooled `H_w2`.
    pub num_pooled_w2_experts: usize,
}

impl LayerLdlqFactors {
    /// Returns the Block-256 factor for expert `e` (falling back to `&self.w2_pooled`).
    #[inline]
    #[must_use]
    pub fn w2_factors_for_expert(&self, e: usize) -> &Block256LdlqFactors {
        self.w2_experts
            .get(e)
            .and_then(Option::as_ref)
            .unwrap_or(&self.w2_pooled)
    }

    /// Returns the optional `W1`/`W3` rotated-space drift compensation matrix `T_rot`.
    #[inline]
    #[must_use]
    pub fn w13_comp_rot(&self) -> Option<&[f32]> {
        self.w13.comp_rot()
    }
}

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

// ---------------------------------------------------------------------------
// Fast Intra-Chunk Right-to-Left LDLQ Encoders (4d256, 4096, 8d256, 8d16)
// ---------------------------------------------------------------------------

/// Computes `out[c] = sum_{r = c..256} v[r] * l_256[r * 256 + c]` for lower-triangular `l_256`.
#[inline]
fn vec_mul_lower_tri_256(v: &[f32; 256], l_256: &[f32], out: &mut [f32; 256]) {
    out.fill(0.0);
    for r in 0..256 {
        let vr = v[r];
        let l_row = &l_256[r * 256..=r * 256 + r];
        for (dst, &lv) in out[..=r].iter_mut().zip(l_row) {
            *dst = vr.mul_add(lv, *dst);
        }
    }
}

/// Unrolled 4-row `r_acc[0..c0] += sum_{a=0..4} e_j[a] * l_256[(c0 + a) * 256 + 0..c0]`.
#[inline]
fn update_r_acc_4(r_acc: &mut [f32; 256], e_j: &[f32; 4], l_256: &[f32], c0: usize) {
    let (e0, e1, e2, e3) = (e_j[0], e_j[1], e_j[2], e_j[3]);
    let r0 = &l_256[c0 * 256..c0 * 256 + c0];
    let r1 = &l_256[(c0 + 1) * 256..(c0 + 1) * 256 + c0];
    let r2 = &l_256[(c0 + 2) * 256..(c0 + 2) * 256 + c0];
    let r3 = &l_256[(c0 + 3) * 256..(c0 + 3) * 256 + c0];
    for col in 0..c0 {
        let d0 = e0.mul_add(r0[col], e1 * r1[col]);
        let d1 = e2.mul_add(r2[col], e3 * r3[col]);
        r_acc[col] += d0 + d1;
    }
}

/// Unrolled 8-row `r_acc[0..c0] += sum_{a=0..8} e_j[a] * l_256[(c0 + a) * 256 + 0..c0]`.
#[inline]
fn update_r_acc_8(r_acc: &mut [f32; 256], e_j: &[f32; 8], l_256: &[f32], c0: usize) {
    let (e0, e1, e2, e3, e4, e5, e6, e7) = (
        e_j[0], e_j[1], e_j[2], e_j[3], e_j[4], e_j[5], e_j[6], e_j[7],
    );
    let r0 = &l_256[c0 * 256..c0 * 256 + c0];
    let r1 = &l_256[(c0 + 1) * 256..(c0 + 1) * 256 + c0];
    let r2 = &l_256[(c0 + 2) * 256..(c0 + 2) * 256 + c0];
    let r3 = &l_256[(c0 + 3) * 256..(c0 + 3) * 256 + c0];
    let r4 = &l_256[(c0 + 4) * 256..(c0 + 4) * 256 + c0];
    let r5 = &l_256[(c0 + 5) * 256..(c0 + 5) * 256 + c0];
    let r6 = &l_256[(c0 + 6) * 256..(c0 + 6) * 256 + c0];
    let r7 = &l_256[(c0 + 7) * 256..(c0 + 7) * 256 + c0];
    for col in 0..c0 {
        let d0 = e0.mul_add(r0[col], e1 * r1[col]);
        let d1 = e2.mul_add(r2[col], e3 * r3[col]);
        let d2 = e4.mul_add(r4[col], e5 * r5[col]);
        let d3 = e6.mul_add(r6[col], e7 * r7[col]);
        r_acc[col] += (d0 + d1) + (d2 + d3);
    }
}

/// 5-point scale search grid shared by both CPU and Laminar GPU Hybrid LDLQ chunk encoders.
const ABSVQ_LDLQ_SCALE_GRID5: [f32; 5] = [0.84, 0.92, 1.00, 1.08, 1.18];

/// Encodes one rotated 256-dim target chunk `w_tilde` into `AbsVq4d256` (`96 B` + `f16` scale)
/// using Block-4 right-to-left LDLQ with `l_256` and `inv_diag_4`. Also writes reconstructed
/// rotated weights `q_rot = best_c_signed * best_sc` when `q_rot_out` is `Some`.
fn encode_chunk_ldlq_4d256(
    w_tilde: &[f32; 256],
    l_256: &[f32],
    inv_diag_4: &[f32],
    cb: &AbsVq4dSoa,
    out_96: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    let mut wl = [0.0f32; 256];
    vec_mul_lower_tri_256(w_tilde, l_256, &mut wl);
    let sum_sq: f32 = w_tilde.iter().map(|&v| v * v).sum();
    let rms = (sum_sq / 256.0).sqrt().max(1e-8);

    let mut best_idxs = [0u8; 64];
    let mut best_sgns = [0u8; 32];
    let mut best_sc = f16::from_f32(rms);
    let mut best_err = f64::INFINITY;
    let mut best_c_signed = [0.0f32; 256];

    let mut cur_idxs = [0u8; 64];
    let mut cur_sgns = [0u8; 32];
    let mut c_signed = [0.0f32; 256];
    let mut r_acc = [0.0f32; 256];
    let mut cl = [0.0f32; 256];

    for &mult in &ABSVQ_LDLQ_SCALE_GRID5 {
        let s = f16::from_f32(rms * mult).to_f32();
        r_acc.fill(0.0);
        cur_sgns.fill(0);

        for j in (0..64).rev() {
            let c0 = j * 4;
            let mut w_tgt = [0.0f32; 4];
            if j < 63 {
                let inv_j = &inv_diag_4[j * 16..(j + 1) * 16];
                for k in 0..4 {
                    let mut corr = 0.0f32;
                    for a in k..4 {
                        corr = r_acc[c0 + a].mul_add(inv_j[a * 4 + k], corr);
                    }
                    w_tgt[k] = w_tilde[c0 + k] - corr;
                }
            } else {
                w_tgt.copy_from_slice(&w_tilde[c0..c0 + 4]);
            }

            let (idx, sgn4) = cb.nearest_l_metric(&w_tgt, l_256, c0, s);
            #[expect(clippy::cast_possible_truncation, reason = "codebook size is 256")]
            {
                cur_idxs[j] = idx as u8;
            }
            let lane = j >> 1;
            if (j & 1) == 0 {
                cur_sgns[lane] |= sgn4;
            } else {
                cur_sgns[lane] |= sgn4 << 4;
            }

            let proto = [cb.c0[idx], cb.c1[idx], cb.c2[idx], cb.c3[idx]];
            let mut e_j = [0.0f32; 4];
            for k in 0..4 {
                let cs = if (sgn4 & (1u8 << k)) != 0 {
                    -proto[k]
                } else {
                    proto[k]
                };
                c_signed[c0 + k] = cs;
                e_j[k] = cs.mul_add(s, -w_tilde[c0 + k]);
            }
            if j > 0 {
                update_r_acc_4(&mut r_acc, &e_j, l_256, c0);
            }
        }

        vec_mul_lower_tri_256(&c_signed, l_256, &mut cl);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for c in 0..256 {
            num += f64::from(wl[c]) * f64::from(cl[c]);
            den += f64::from(cl[c]) * f64::from(cl[c]);
        }
        #[expect(clippy::cast_possible_truncation, reason = "optimal scale fits f32")]
        let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
        let s_opt_h = f16::from_f32(opt_s);
        let s_opt = s_opt_h.to_f32();
        let mut err = 0.0f64;
        for c in 0..256 {
            let d = f64::from(cl[c].mul_add(s_opt, -wl[c]));
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_sc = s_opt_h;
            best_idxs = cur_idxs;
            best_sgns = cur_sgns;
            if q_rot_out.is_some() {
                best_c_signed.copy_from_slice(&c_signed);
            }
        }
    }

    out_96[..64].copy_from_slice(&best_idxs);
    out_96[64..96].copy_from_slice(&best_sgns);
    if let Some(q_out) = q_rot_out {
        let s_fin = best_sc.to_f32();
        for i in 0..256 {
            q_out[i] = best_c_signed[i] * s_fin;
        }
    }
    best_sc
}

/// Encodes one rotated 256-dim target chunk `w_tilde` into any 8D AbsVQ format (`AbsVq4096`,
/// `AbsVq8d256`, or `AbsVq8d16`) using Block-8 right-to-left LDLQ with `l_256` and `inv_diag_8`.
#[expect(
    clippy::too_many_lines,
    reason = "tight Block-8 LDLQ loop handling 4096, 8d256, and 8d16 bit-packing"
)]
fn encode_chunk_ldlq_8d(
    fmt: MoeMatrixFormat,
    w_tilde: &[f32; 256],
    l_256: &[f32],
    inv_diag_8: &[f32],
    cb: &AbsVq8dSoa,
    out_bytes: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    let mut wl = [0.0f32; 256];
    vec_mul_lower_tri_256(w_tilde, l_256, &mut wl);
    let sum_sq: f32 = w_tilde.iter().map(|&v| v * v).sum();
    let rms = (sum_sq / 256.0).sqrt().max(1e-8);

    let mut best_idxs = [0u16; 32];
    let mut best_sgns = [0u8; 32];
    let mut best_sc = f16::from_f32(rms);
    let mut best_err = f64::INFINITY;
    let mut best_c_signed = [0.0f32; 256];

    let mut cur_idxs = [0u16; 32];
    let mut cur_sgns = [0u8; 32];
    let mut c_signed = [0.0f32; 256];
    let mut r_acc = [0.0f32; 256];
    let mut cl = [0.0f32; 256];

    for &mult in &ABSVQ_LDLQ_SCALE_GRID5 {
        let s = f16::from_f32(rms * mult).to_f32();
        let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
        r_acc.fill(0.0);

        for j in (0..32).rev() {
            let c0 = j * 8;
            let mut w_tgt = [0.0f32; 8];
            if j < 31 {
                let inv_j = &inv_diag_8[j * 64..(j + 1) * 64];
                for k in 0..8 {
                    let mut corr = 0.0f32;
                    for a in k..8 {
                        corr = r_acc[c0 + a].mul_add(inv_j[a * 8 + k], corr);
                    }
                    w_tgt[k] = w_tilde[c0 + k] - corr;
                }
            } else {
                w_tgt.copy_from_slice(&w_tilde[c0..c0 + 8]);
            }

            let (idx, sgn) = cb.nearest_l_metric(&w_tgt, l_256, c0, s, inv_s);
            #[expect(clippy::cast_possible_truncation, reason = "codebook size <= 4096")]
            {
                cur_idxs[j] = idx as u16;
            }
            cur_sgns[j] = sgn;

            let proto = cb.proto(idx);
            let mut e_j = [0.0f32; 8];
            for k in 0..8 {
                let cs = if (sgn & (1u8 << k)) != 0 {
                    -proto[k]
                } else {
                    proto[k]
                };
                c_signed[c0 + k] = cs;
                e_j[k] = cs.mul_add(s, -w_tilde[c0 + k]);
            }
            if j > 0 {
                update_r_acc_8(&mut r_acc, &e_j, l_256, c0);
            }
        }

        vec_mul_lower_tri_256(&c_signed, l_256, &mut cl);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for c in 0..256 {
            num += f64::from(wl[c]) * f64::from(cl[c]);
            den += f64::from(cl[c]) * f64::from(cl[c]);
        }
        #[expect(clippy::cast_possible_truncation, reason = "optimal scale fits f32")]
        let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
        let s_opt_h = f16::from_f32(opt_s);
        let s_opt = s_opt_h.to_f32();
        let mut err = 0.0f64;
        for c in 0..256 {
            let d = f64::from(cl[c].mul_add(s_opt, -wl[c]));
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_sc = s_opt_h;
            best_idxs = cur_idxs;
            best_sgns = cur_sgns;
            if q_rot_out.is_some() {
                best_c_signed.copy_from_slice(&c_signed);
            }
        }
    }

    match fmt {
        MoeMatrixFormat::AbsVq4096 => {
            for p in 0..16 {
                let a = best_idxs[2 * p];
                let b = best_idxs[2 * p + 1];
                out_bytes[p * 3] = (a & 0xFF) as u8;
                out_bytes[p * 3 + 1] = ((a >> 8) as u8 & 0x0F) | (((b & 0x0F) as u8) << 4);
                out_bytes[p * 3 + 2] = (b >> 4) as u8;
            }
            out_bytes[48..80].copy_from_slice(&best_sgns);
        }
        MoeMatrixFormat::AbsVq8d256 => {
            for j in 0..32 {
                out_bytes[2 * j] = (best_idxs[j] & 0xFF) as u8;
                out_bytes[2 * j + 1] = best_sgns[j];
            }
        }
        MoeMatrixFormat::AbsVq8d16 => {
            for p in 0..16 {
                let a = (best_idxs[2 * p] & 0x0F) as u8;
                let b = (best_idxs[2 * p + 1] & 0x0F) as u8;
                out_bytes[p] = a | (b << 4);
            }
            out_bytes[16..48].copy_from_slice(&best_sgns);
        }
        _ => unreachable!("encode_chunk_ldlq_8d only handles 8D AbsVQ formats"),
    }

    if let Some(q_out) = q_rot_out {
        let s_fin = best_sc.to_f32();
        for i in 0..256 {
            q_out[i] = best_c_signed[i] * s_fin;
        }
    }
    best_sc
}

#[inline]
const fn absvq_chunk_bytes(fmt: MoeMatrixFormat) -> Option<usize> {
    fmt.rotated_chunk_bytes()
}

/// Encodes one 256-dim chunk `w_tilde` dispatching to the requested `AbsVq` or `QTIP V=2` format.
#[inline]
fn encode_chunk_ldlq_dispatch(
    fmt: MoeMatrixFormat,
    w_tilde: &[f32; 256],
    l_256: &[f32],
    inv_diag_4: &[f32],
    inv_diag_8: &[f32],
    out_chunk: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => encode_chunk_ldlq_4d256(
            w_tilde,
            l_256,
            inv_diag_4,
            AbsVq4dSoa::get(),
            out_chunk,
            q_rot_out,
        ),
        MoeMatrixFormat::AbsVq4096 => encode_chunk_ldlq_8d(
            fmt,
            w_tilde,
            l_256,
            inv_diag_8,
            AbsVq8dSoa::get_4096(),
            out_chunk,
            q_rot_out,
        ),
        MoeMatrixFormat::AbsVq8d256 => encode_chunk_ldlq_8d(
            fmt,
            w_tilde,
            l_256,
            inv_diag_8,
            AbsVq8dSoa::get_256(),
            out_chunk,
            q_rot_out,
        ),
        MoeMatrixFormat::AbsVq8d16 => encode_chunk_ldlq_8d(
            fmt,
            w_tilde,
            l_256,
            inv_diag_8,
            AbsVq8dSoa::get_16(),
            out_chunk,
            q_rot_out,
        ),
        MoeMatrixFormat::QtipV2K3 => {
            crate::qtip::encode_chunk_ldlq_qtip_v2(3, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::QtipV2K4 => {
            crate::qtip::encode_chunk_ldlq_qtip_v2(4, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::QtipV2K5 => {
            crate::qtip::encode_chunk_ldlq_qtip_v2(5, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::QtipV2K6 => {
            crate::qtip::encode_chunk_ldlq_qtip_v2(6, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::QtipV2K7 => {
            crate::qtip::encode_chunk_ldlq_qtip_v2(7, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::T16K2 => {
            crate::t16::encode_chunk_ldlq_t16(2, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::T16K3 => {
            crate::t16::encode_chunk_ldlq_t16(3, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::T16K4 => {
            crate::t16::encode_chunk_ldlq_t16(4, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::T16K5 => {
            crate::t16::encode_chunk_ldlq_t16(5, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::T16K6 => {
            crate::t16::encode_chunk_ldlq_t16(6, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::T16K7 => {
            crate::t16::encode_chunk_ldlq_t16(7, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::T16K8 => {
            crate::t16::encode_chunk_ldlq_t16(8, w_tilde, l_256, out_chunk, q_rot_out)
        }
        MoeMatrixFormat::Nvfp4 | MoeMatrixFormat::Mxfp4 => {
            unreachable!("encode_chunk_ldlq_dispatch requires an AbsVQ, QTIP, or T16 format")
        }
    }
}

/// Applies `w_tilde[k] = w_orig[k] - sum_{a = k..256} r_cross[a] * l_diag_inv[a * 256 + k]`.
#[inline]
fn apply_cross_chunk_correction(
    w_orig: &[f32],
    r_cross: &[f32],
    l_diag_inv: &[f32],
    w_tilde: &mut [f32; 256],
) {
    w_tilde.copy_from_slice(w_orig);
    for a in 0..256 {
        let ra = r_cross[a];
        let inv_row = &l_diag_inv[a * 256..=a * 256 + a];
        for (wt, &iv) in w_tilde[..=a].iter_mut().zip(inv_row) {
            *wt = (-ra).mul_add(iv, *wt);
        }
    }
}

/// Cache-blocked GEMM update:
/// `r_cross[0..b_rows, 0..b0] += e_orig[0..b_rows, 0..256] @ l_off[256, 0..b0]`,
/// processing 4 rows of `r_cross` simultaneously so `l_off` is streamed once per 4 rows.
fn accum_cross_chunk_gemm(
    r_cross: &mut [f32],
    r_stride: usize,
    e_orig: &[f32],
    l_off: &[f32],
    b_rows: usize,
    b0: usize,
) {
    let mut row = 0usize;
    while row + 4 <= b_rows {
        let e0 = &e_orig[row * 256..(row + 1) * 256];
        let e1 = &e_orig[(row + 1) * 256..(row + 2) * 256];
        let e2 = &e_orig[(row + 2) * 256..(row + 3) * 256];
        let e3 = &e_orig[(row + 3) * 256..(row + 4) * 256];
        let (rc0, rest) = r_cross[row * r_stride..].split_at_mut(r_stride);
        let (rc1, rest) = rest.split_at_mut(r_stride);
        let (rc2, rest) = rest.split_at_mut(r_stride);
        let rc3 = &mut rest[..b0];
        let rc0 = &mut rc0[..b0];
        let rc1 = &mut rc1[..b0];
        let rc2 = &mut rc2[..b0];
        for k in 0..256 {
            let (v0, v1, v2, v3) = (e0[k], e1[k], e2[k], e3[k]);
            let l_row = &l_off[k * b0..(k + 1) * b0];
            for col in 0..b0 {
                let lv = l_row[col];
                rc0[col] = v0.mul_add(lv, rc0[col]);
                rc1[col] = v1.mul_add(lv, rc1[col]);
                rc2[col] = v2.mul_add(lv, rc2[col]);
                rc3[col] = v3.mul_add(lv, rc3[col]);
            }
        }
        row += 4;
    }
    while row < b_rows {
        let er = &e_orig[row * 256..(row + 1) * 256];
        let rc = &mut r_cross[row * r_stride..row * r_stride + b0];
        for k in 0..256 {
            let vk = er[k];
            let l_row = &l_off[k * b0..(k + 1) * b0];
            for col in 0..b0 {
                rc[col] = vk.mul_add(l_row[col], rc[col]);
            }
        }
        row += 1;
    }
}

// ---------------------------------------------------------------------------
// Public Full-Dim & Block-256 Slab Quantizers (FP32, NVFP4, Dsv41ExpertWeight)
// ---------------------------------------------------------------------------

/// Quantizes `n_rows` FP32 weight rows (`[n_rows, in_dim]`) into `fmt` (`group_shift == 8`, g256)
/// using right-to-left Full-Dim Cholesky LDLQ (`factors`).
#[expect(
    clippy::too_many_lines,
    reason = "parallel row-tiled right-to-left Full-Dim LDLQ with cache-blocked cross-chunk GEMM"
)]
pub fn quantize_f32_rows_full_ldlq(
    fmt: MoeMatrixFormat,
    weights: &[f32],
    n_rows: usize,
    in_dim: usize,
    group_shift: u32,
    factors: &FullDimLdlqFactors,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let Some(chunk_bytes) = absvq_chunk_bytes(fmt) else {
        bail!("quantize_f32_rows_full_ldlq does not handle {fmt:?}");
    };
    ensure!(
        group_shift == 8,
        "Hybrid LDLQ requires g256 (group_shift == 8, got {group_shift})"
    );
    ensure!(in_dim == factors.dim && in_dim.is_multiple_of(256));
    ensure!(weights.len() == n_rows * in_dim);

    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * chunk_bytes;
    let mut codes = vec![0u8; n_rows * row_code_bytes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    if n_rows == 0 {
        return Ok((codes, Vec::new()));
    }

    // Ensure OnceLock codebook is initialized before spawning worker threads.
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let _ = AbsVq4dSoa::get();
        }
        MoeMatrixFormat::AbsVq4096 => {
            let _ = AbsVq8dSoa::get_4096();
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let _ = AbsVq8dSoa::get_256();
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let _ = AbsVq8dSoa::get_16();
        }
        MoeMatrixFormat::QtipV2K3
        | MoeMatrixFormat::QtipV2K4
        | MoeMatrixFormat::QtipV2K5
        | MoeMatrixFormat::QtipV2K6
        | MoeMatrixFormat::QtipV2K7
        | MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {}
        _ => unreachable!(),
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = rows_per_t.min(n_rows - r0);
            let (c_part, c_next) = c_rem.split_at_mut(take * row_code_bytes);
            let (s_part, s_next) = s_rem.split_at_mut(take * n_chunks);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                const TILE_ROWS: usize = 32;
                let mut w_rot_tile = vec![0.0f32; TILE_ROWS * in_dim];
                let mut r_cross_tile = vec![0.0f32; TILE_ROWS * in_dim];
                let mut e_orig_tile = vec![0.0f32; TILE_ROWS * 256];
                let mut w_tilde = [0.0f32; 256];
                let mut q_rot = [0.0f32; 256];

                let mut lr0 = 0usize;
                while lr0 < take {
                    let b_rows = TILE_ROWS.min(take - lr0);
                    for br in 0..b_rows {
                        let gr = start + lr0 + br;
                        let src_row = &weights[gr * in_dim..(gr + 1) * in_dim];
                        let dst_rot = &mut w_rot_tile[br * in_dim..(br + 1) * in_dim];
                        for ch in 0..n_chunks {
                            let mut blk = [0.0f32; 256];
                            blk.copy_from_slice(&src_row[ch * 256..(ch + 1) * 256]);
                            fwht_256_inplace(&mut blk);
                            dst_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                        }
                    }
                    if let Some(t_rot) = factors.comp_rot() {
                        apply_comp_rot_cpu(&mut w_rot_tile[..b_rows * in_dim], t_rot, in_dim);
                    }
                    r_cross_tile[..b_rows * in_dim].fill(0.0);

                    for ch in (0..n_chunks).rev() {
                        let b0 = ch * 256;
                        let l_diag = &factors.l_diag[ch];
                        let l_diag_inv = &factors.l_diag_inv[ch];
                        let inv4 = &factors.inv_diag_4[ch];
                        let inv8 = &factors.inv_diag_8[ch];

                        for br in 0..b_rows {
                            let w_orig_ch = &w_rot_tile[br * in_dim + b0..br * in_dim + b0 + 256];
                            if ch + 1 < n_chunks {
                                let rc_ch = &r_cross_tile[br * in_dim + b0..br * in_dim + b0 + 256];
                                apply_cross_chunk_correction(
                                    w_orig_ch,
                                    rc_ch,
                                    l_diag_inv,
                                    &mut w_tilde,
                                );
                            } else {
                                w_tilde.copy_from_slice(w_orig_ch);
                            }

                            let local_r = lr0 + br;
                            let out_chunk = &mut c_part[local_r * row_code_bytes + ch * chunk_bytes
                                ..local_r * row_code_bytes + (ch + 1) * chunk_bytes];
                            let sc = encode_chunk_ldlq_dispatch(
                                fmt,
                                &w_tilde,
                                l_diag,
                                inv4,
                                inv8,
                                out_chunk,
                                if ch > 0 { Some(&mut q_rot) } else { None },
                            );
                            s_part[local_r * n_chunks + ch] = sc;

                            if ch > 0 {
                                let eo = &mut e_orig_tile[br * 256..(br + 1) * 256];
                                for c in 0..256 {
                                    eo[c] = q_rot[c] - w_orig_ch[c];
                                }
                            }
                        }

                        if ch > 0 {
                            accum_cross_chunk_gemm(
                                &mut r_cross_tile,
                                in_dim,
                                &e_orig_tile,
                                &factors.l_off[ch],
                                b_rows,
                                b0,
                            );
                        }
                    }

                    lr0 += b_rows;
                }
            });
        }
    });

    let mut s_bytes = Vec::with_capacity(scales.len() * 2);
    for sc in scales {
        s_bytes.extend_from_slice(&sc.to_le_bytes());
    }
    Ok((codes, s_bytes))
}

/// Quantizes `n_rows` FP32 weight rows (`[n_rows, in_dim]`) into `fmt` (`group_shift == 8`, g256)
/// using intra-chunk Block-256 right-to-left LDLQ (`factors`).
pub fn quantize_f32_rows_block256_ldlq(
    fmt: MoeMatrixFormat,
    weights: &[f32],
    n_rows: usize,
    in_dim: usize,
    group_shift: u32,
    factors: &Block256LdlqFactors,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let Some(chunk_bytes) = absvq_chunk_bytes(fmt) else {
        bail!("quantize_f32_rows_block256_ldlq does not handle {fmt:?}");
    };
    ensure!(
        group_shift == 8,
        "Hybrid LDLQ requires g256 (group_shift == 8, got {group_shift})"
    );
    ensure!(in_dim == factors.dim && in_dim.is_multiple_of(256));
    ensure!(weights.len() == n_rows * in_dim);

    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * chunk_bytes;
    let mut codes = vec![0u8; n_rows * row_code_bytes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    if n_rows == 0 {
        return Ok((codes, Vec::new()));
    }

    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let _ = AbsVq4dSoa::get();
        }
        MoeMatrixFormat::AbsVq4096 => {
            let _ = AbsVq8dSoa::get_4096();
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let _ = AbsVq8dSoa::get_256();
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let _ = AbsVq8dSoa::get_16();
        }
        MoeMatrixFormat::QtipV2K3
        | MoeMatrixFormat::QtipV2K4
        | MoeMatrixFormat::QtipV2K5
        | MoeMatrixFormat::QtipV2K6
        | MoeMatrixFormat::QtipV2K7
        | MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {}
        _ => unreachable!(),
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = rows_per_t.min(n_rows - r0);
            let (c_part, c_next) = c_rem.split_at_mut(take * row_code_bytes);
            let (s_part, s_next) = s_rem.split_at_mut(take * n_chunks);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                let mut blk = [0.0f32; 256];
                for lr in 0..take {
                    let gr = start + lr;
                    let src_row = &weights[gr * in_dim..(gr + 1) * in_dim];
                    for ch in 0..n_chunks {
                        blk.copy_from_slice(&src_row[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        let out_chunk = &mut c_part[lr * row_code_bytes + ch * chunk_bytes
                            ..lr * row_code_bytes + (ch + 1) * chunk_bytes];
                        let sc = encode_chunk_ldlq_dispatch(
                            fmt,
                            &blk,
                            &factors.l_diag[ch],
                            &factors.inv_diag_4[ch],
                            &factors.inv_diag_8[ch],
                            out_chunk,
                            None,
                        );
                        s_part[lr * n_chunks + ch] = sc;
                    }
                }
            });
        }
    });

    let mut s_bytes = Vec::with_capacity(scales.len() * 2);
    for sc in scales {
        s_bytes.extend_from_slice(&sc.to_le_bytes());
    }
    Ok((codes, s_bytes))
}

/// Quantizes a contiguous NVFP4 expert slab (`[n_experts, out_dim, in_dim]`) into `fmt` (`g256`)
/// using Full-Dim shared-H LDLQ (`W1`/`W3`), optionally compacting to `active_list`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "quantizes contiguous NVFP4 slab with Full-Dim shared Cholesky factors and optional active-expert compaction"
)]
pub fn quantize_nvfp4_slab_full_ldlq(
    fmt: MoeMatrixFormat,
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    gs2: &[f32],
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
    factors: &FullDimLdlqFactors,
    active_list: Option<&[usize]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let Some(chunk_bytes) = absvq_chunk_bytes(fmt) else {
        bail!("quantize_nvfp4_slab_full_ldlq does not handle {fmt:?}");
    };
    ensure!(
        group_shift == 8,
        "Hybrid LDLQ requires g256 (group_shift == 8, got {group_shift})"
    );
    ensure!(in_dim == factors.dim && in_dim.is_multiple_of(256));
    ensure!(gs2.len() == n_experts);

    let ce = active_list.map_or(n_experts, <[usize]>::len);
    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * chunk_bytes;
    let total_rows = ce * out_dim;
    let mut codes = vec![0u8; total_rows * row_code_bytes];
    let mut scales = vec![f16::ZERO; total_rows * n_chunks];
    if total_rows == 0 {
        return Ok((codes, Vec::new()));
    }

    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let _ = AbsVq4dSoa::get();
        }
        MoeMatrixFormat::AbsVq4096 => {
            let _ = AbsVq8dSoa::get_4096();
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let _ = AbsVq8dSoa::get_256();
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let _ = AbsVq8dSoa::get_16();
        }
        MoeMatrixFormat::QtipV2K3
        | MoeMatrixFormat::QtipV2K4
        | MoeMatrixFormat::QtipV2K5
        | MoeMatrixFormat::QtipV2K6
        | MoeMatrixFormat::QtipV2K7
        | MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {}
        _ => unreachable!(),
    }

    let q_row_stride = in_dim / 2;
    let s_row_stride = in_dim / 16;
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(total_rows);
    let rows_per_t = total_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < total_rows {
            let take = rows_per_t.min(total_rows - r0);
            let (c_part, c_next) = c_rem.split_at_mut(take * row_code_bytes);
            let (s_part, s_next) = s_rem.split_at_mut(take * n_chunks);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                const TILE_ROWS: usize = 32;
                let mut frow = vec![0.0f32; in_dim];
                let mut w_rot_tile = vec![0.0f32; TILE_ROWS * in_dim];
                let mut r_cross_tile = vec![0.0f32; TILE_ROWS * in_dim];
                let mut e_orig_tile = vec![0.0f32; TILE_ROWS * 256];
                let mut w_tilde = [0.0f32; 256];
                let mut q_rot = [0.0f32; 256];

                let mut lr0 = 0usize;
                while lr0 < take {
                    let b_rows = TILE_ROWS.min(take - lr0);
                    for br in 0..b_rows {
                        let out_gr = start + lr0 + br;
                        let comp_e = out_gr / out_dim;
                        let r_in_e = out_gr % out_dim;
                        let src_e = active_list.map_or(comp_e, |al| al[comp_e]);
                        let src_gr = src_e * out_dim + r_in_e;
                        dequant_nvfp4_row(
                            &nvfp4_q[src_gr * q_row_stride..(src_gr + 1) * q_row_stride],
                            &nvfp4_s[src_gr * s_row_stride..(src_gr + 1) * s_row_stride],
                            gs2[src_e],
                            &mut frow,
                        );
                        let dst_rot = &mut w_rot_tile[br * in_dim..(br + 1) * in_dim];
                        for ch in 0..n_chunks {
                            let mut blk = [0.0f32; 256];
                            blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                            fwht_256_inplace(&mut blk);
                            dst_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                        }
                    }
                    if let Some(t_rot) = factors.comp_rot() {
                        apply_comp_rot_cpu(&mut w_rot_tile[..b_rows * in_dim], t_rot, in_dim);
                    }
                    r_cross_tile[..b_rows * in_dim].fill(0.0);

                    for ch in (0..n_chunks).rev() {
                        let b0 = ch * 256;
                        let l_diag = &factors.l_diag[ch];
                        let l_diag_inv = &factors.l_diag_inv[ch];
                        let inv4 = &factors.inv_diag_4[ch];
                        let inv8 = &factors.inv_diag_8[ch];

                        for br in 0..b_rows {
                            let w_orig_ch = &w_rot_tile[br * in_dim + b0..br * in_dim + b0 + 256];
                            if ch + 1 < n_chunks {
                                let rc_ch = &r_cross_tile[br * in_dim + b0..br * in_dim + b0 + 256];
                                apply_cross_chunk_correction(
                                    w_orig_ch,
                                    rc_ch,
                                    l_diag_inv,
                                    &mut w_tilde,
                                );
                            } else {
                                w_tilde.copy_from_slice(w_orig_ch);
                            }

                            let local_r = lr0 + br;
                            let out_chunk = &mut c_part[local_r * row_code_bytes + ch * chunk_bytes
                                ..local_r * row_code_bytes + (ch + 1) * chunk_bytes];
                            let sc = encode_chunk_ldlq_dispatch(
                                fmt,
                                &w_tilde,
                                l_diag,
                                inv4,
                                inv8,
                                out_chunk,
                                if ch > 0 { Some(&mut q_rot) } else { None },
                            );
                            s_part[local_r * n_chunks + ch] = sc;

                            if ch > 0 {
                                let eo = &mut e_orig_tile[br * 256..(br + 1) * 256];
                                for c in 0..256 {
                                    eo[c] = q_rot[c] - w_orig_ch[c];
                                }
                            }
                        }

                        if ch > 0 {
                            accum_cross_chunk_gemm(
                                &mut r_cross_tile,
                                in_dim,
                                &e_orig_tile,
                                &factors.l_off[ch],
                                b_rows,
                                b0,
                            );
                        }
                    }

                    lr0 += b_rows;
                }
            });
        }
    });

    let mut s_bytes = Vec::with_capacity(scales.len() * 2);
    for sc in scales {
        s_bytes.extend_from_slice(&sc.to_le_bytes());
    }
    Ok((codes, s_bytes))
}

/// Quantizes a contiguous NVFP4 `W2` expert slab (`[n_experts, out_dim, in_dim]`) into `fmt`
/// (`g256`) using per-expert Block-256 LDLQ (with clean pooled fallback for `< 8`-token experts),
/// optionally compacting to `active_list`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "quantizes contiguous NVFP4 W2 slab with per-expert Block-256 Cholesky factors and optional active-expert compaction"
)]
pub fn quantize_nvfp4_slab_block256_ldlq(
    fmt: MoeMatrixFormat,
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    gs2: &[f32],
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
    layer_factors: &LayerLdlqFactors,
    active_list: Option<&[usize]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let Some(chunk_bytes) = absvq_chunk_bytes(fmt) else {
        bail!("quantize_nvfp4_slab_block256_ldlq does not handle {fmt:?}");
    };
    ensure!(
        group_shift == 8,
        "Hybrid LDLQ requires g256 (group_shift == 8, got {group_shift})"
    );
    ensure!(in_dim == layer_factors.w2_pooled.dim && in_dim.is_multiple_of(256));
    ensure!(gs2.len() == n_experts);

    let ce = active_list.map_or(n_experts, <[usize]>::len);
    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * chunk_bytes;
    let total_rows = ce * out_dim;
    let mut codes = vec![0u8; total_rows * row_code_bytes];
    let mut scales = vec![f16::ZERO; total_rows * n_chunks];
    if total_rows == 0 {
        return Ok((codes, Vec::new()));
    }

    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let _ = AbsVq4dSoa::get();
        }
        MoeMatrixFormat::AbsVq4096 => {
            let _ = AbsVq8dSoa::get_4096();
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let _ = AbsVq8dSoa::get_256();
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let _ = AbsVq8dSoa::get_16();
        }
        MoeMatrixFormat::QtipV2K3
        | MoeMatrixFormat::QtipV2K4
        | MoeMatrixFormat::QtipV2K5
        | MoeMatrixFormat::QtipV2K6
        | MoeMatrixFormat::QtipV2K7
        | MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {}
        _ => unreachable!(),
    }

    let q_row_stride = in_dim / 2;
    let s_row_stride = in_dim / 16;
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(total_rows);
    let rows_per_t = total_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < total_rows {
            let take = rows_per_t.min(total_rows - r0);
            let (c_part, c_next) = c_rem.split_at_mut(take * row_code_bytes);
            let (s_part, s_next) = s_rem.split_at_mut(take * n_chunks);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; in_dim];
                let mut blk = [0.0f32; 256];
                for lr in 0..take {
                    let out_gr = start + lr;
                    let comp_e = out_gr / out_dim;
                    let r_in_e = out_gr % out_dim;
                    let src_e = active_list.map_or(comp_e, |al| al[comp_e]);
                    let src_gr = src_e * out_dim + r_in_e;
                    dequant_nvfp4_row(
                        &nvfp4_q[src_gr * q_row_stride..(src_gr + 1) * q_row_stride],
                        &nvfp4_s[src_gr * s_row_stride..(src_gr + 1) * s_row_stride],
                        gs2[src_e],
                        &mut frow,
                    );
                    let w2_f = layer_factors.w2_factors_for_expert(src_e);
                    for ch in 0..n_chunks {
                        blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        let out_chunk = &mut c_part[lr * row_code_bytes + ch * chunk_bytes
                            ..lr * row_code_bytes + (ch + 1) * chunk_bytes];
                        let sc = encode_chunk_ldlq_dispatch(
                            fmt,
                            &blk,
                            &w2_f.l_diag[ch],
                            &w2_f.inv_diag_4[ch],
                            &w2_f.inv_diag_8[ch],
                            out_chunk,
                            None,
                        );
                        s_part[lr * n_chunks + ch] = sc;
                    }
                }
            });
        }
    });

    let mut s_bytes = Vec::with_capacity(scales.len() * 2);
    for sc in scales {
        s_bytes.extend_from_slice(&sc.to_le_bytes());
    }
    Ok((codes, s_bytes))
}

/// Encodes any [`Dsv41ExpertWeight`] (`Nvfp4`, `Bf16`, `Mxfp4`, etc.) into compact AbsVQ bytes
/// using Hybrid Hessian LDLQ (`Full-Dim` for `W1`/`W3`, `Block-256` for `W2`), optionally
/// compacting to `active_list`.
pub fn encode_expert_weight_hybrid_ldlq(
    w: &Dsv41ExpertWeight,
    proj: LdlqExpertProj,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    layer_factors: &LayerLdlqFactors,
    active_list: Option<&[usize]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let n_experts = w.num_experts();
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();
    if let Dsv41ExpertWeight::Nvfp4 {
        weight,
        weight_scale,
        weight_scale_2,
        ..
    } = w
    {
        return match proj {
            LdlqExpertProj::W1 | LdlqExpertProj::W3 => quantize_nvfp4_slab_full_ldlq(
                target_fmt,
                weight,
                weight_scale,
                weight_scale_2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                &layer_factors.w13,
                active_list,
            ),
            LdlqExpertProj::W2 => quantize_nvfp4_slab_block256_ldlq(
                target_fmt,
                weight,
                weight_scale,
                weight_scale_2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                layer_factors,
                active_list,
            ),
        };
    }

    // Generic path for Bf16 / Mxfp4 / synthetic test weights: dequantize active rows into FP32.
    let ce = active_list.map_or(n_experts, <[usize]>::len);
    match proj {
        LdlqExpertProj::W1 | LdlqExpertProj::W3 => {
            let mut weights_f32 = vec![0.0f32; ce * out_dim * in_dim];
            for comp_e in 0..ce {
                let src_e = active_list.map_or(comp_e, |al| al[comp_e]);
                for r in 0..out_dim {
                    let dst = &mut weights_f32
                        [(comp_e * out_dim + r) * in_dim..(comp_e * out_dim + r + 1) * in_dim];
                    dequant_expert_weight_row(w, src_e, r, dst);
                }
            }
            quantize_f32_rows_full_ldlq(
                target_fmt,
                &weights_f32,
                ce * out_dim,
                in_dim,
                group_shift,
                &layer_factors.w13,
            )
        }
        LdlqExpertProj::W2 => {
            let Some(chunk_bytes) = absvq_chunk_bytes(target_fmt) else {
                bail!("encode_expert_weight_hybrid_ldlq does not handle {target_fmt:?}");
            };
            let n_chunks = in_dim / 256;
            let row_code_bytes = n_chunks * chunk_bytes;
            let mut codes_all = Vec::with_capacity(ce * out_dim * row_code_bytes);
            let mut scales_all = Vec::with_capacity(ce * out_dim * n_chunks * 2);
            let mut exp_w = vec![0.0f32; out_dim * in_dim];
            for comp_e in 0..ce {
                let src_e = active_list.map_or(comp_e, |al| al[comp_e]);
                for r in 0..out_dim {
                    dequant_expert_weight_row(
                        w,
                        src_e,
                        r,
                        &mut exp_w[r * in_dim..(r + 1) * in_dim],
                    );
                }
                let f = layer_factors.w2_factors_for_expert(src_e);
                let (c_e, s_e) = quantize_f32_rows_block256_ldlq(
                    target_fmt,
                    &exp_w,
                    out_dim,
                    in_dim,
                    group_shift,
                    f,
                )?;
                codes_all.extend_from_slice(&c_e);
                scales_all.extend_from_slice(&s_e);
            }
            Ok((codes_all, scales_all))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, AbsVq4dCodebook,
        AbsVqCodebook, dequant_row_absvq4d256, dequant_row_absvq8d16, dequant_row_absvq256,
        dequant_row_absvq4096, encode_row_absvq4d256, encode_row_absvq8d16, encode_row_absvq256,
        encode_row_absvq4096_grid9_cd2,
    };

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn rand_normal(state: &mut u64) -> f32 {
        let u1 = ((splitmix64(state) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = ((splitmix64(state) >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    fn dequant_absvq_slab_f32(
        fmt: MoeMatrixFormat,
        codes: &[u8],
        scales_bytes: &[u8],
        n_rows: usize,
        in_dim: usize,
    ) -> Vec<f32> {
        let n_chunks = in_dim / 256;
        let chunk_b = absvq_chunk_bytes(fmt).expect("absvq fmt");
        let row_b = n_chunks * chunk_b;
        let scales_f16: Vec<f16> = scales_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c))
            .collect();
        let mut out = vec![0.0f32; n_rows * in_dim];
        for r in 0..n_rows {
            let c_row = &codes[r * row_b..(r + 1) * row_b];
            let s_row = &scales_f16[r * n_chunks..(r + 1) * n_chunks];
            let deq = match fmt {
                MoeMatrixFormat::AbsVq4d256 => {
                    dequant_row_absvq4d256(c_row, s_row, ABSVQ_4D256_CB, 8)
                }
                MoeMatrixFormat::AbsVq4096 => dequant_row_absvq4096(c_row, s_row, ABSVQ_4096_CB, 8),
                MoeMatrixFormat::AbsVq8d256 => {
                    let u16_codes: Vec<u16> = c_row
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect();
                    dequant_row_absvq256(&u16_codes, s_row, ABSVQ_8D256_CB, 8)
                }
                MoeMatrixFormat::AbsVq8d16 => dequant_row_absvq8d16(c_row, s_row, ABSVQ_8D16_CB, 8),
                MoeMatrixFormat::QtipV2K3 => crate::qtip::dequant_qtip_v2_row(c_row, s_row, 3, 8),
                MoeMatrixFormat::QtipV2K4 => crate::qtip::dequant_qtip_v2_row(c_row, s_row, 4, 8),
                MoeMatrixFormat::QtipV2K5 => crate::qtip::dequant_qtip_v2_row(c_row, s_row, 5, 8),
                MoeMatrixFormat::QtipV2K6 => crate::qtip::dequant_qtip_v2_row(c_row, s_row, 6, 8),
                MoeMatrixFormat::QtipV2K7 => crate::qtip::dequant_qtip_v2_row(c_row, s_row, 7, 8),
                MoeMatrixFormat::T16K2 => crate::t16::dequant_t16_row(c_row, s_row, 2, 8),
                MoeMatrixFormat::T16K3 => crate::t16::dequant_t16_row(c_row, s_row, 3, 8),
                MoeMatrixFormat::T16K4 => crate::t16::dequant_t16_row(c_row, s_row, 4, 8),
                MoeMatrixFormat::T16K5 => crate::t16::dequant_t16_row(c_row, s_row, 5, 8),
                MoeMatrixFormat::T16K6 => crate::t16::dequant_t16_row(c_row, s_row, 6, 8),
                MoeMatrixFormat::T16K7 => crate::t16::dequant_t16_row(c_row, s_row, 7, 8),
                MoeMatrixFormat::T16K8 => crate::t16::dequant_t16_row(c_row, s_row, 8, 8),
                _ => unreachable!(),
            };
            out[r * in_dim..(r + 1) * in_dim].copy_from_slice(&deq);
        }
        out
    }

    fn encode_unweighted_slab(
        fmt: MoeMatrixFormat,
        weights: &[f32],
        n_rows: usize,
        in_dim: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let n_chunks = in_dim / 256;
        let chunk_b = absvq_chunk_bytes(fmt).expect("absvq fmt");
        let row_b = n_chunks * chunk_b;
        let mut codes = vec![0u8; n_rows * row_b];
        let mut scales = vec![f16::ZERO; n_rows * n_chunks];
        match fmt {
            MoeMatrixFormat::AbsVq4d256 => {
                let cb = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
                for r in 0..n_rows {
                    encode_row_absvq4d256(
                        &weights[r * in_dim..(r + 1) * in_dim],
                        &cb,
                        8,
                        &mut codes[r * row_b..(r + 1) * row_b],
                        &mut scales[r * n_chunks..(r + 1) * n_chunks],
                    );
                }
            }
            MoeMatrixFormat::AbsVq4096 => {
                let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
                for r in 0..n_rows {
                    encode_row_absvq4096_grid9_cd2(
                        &weights[r * in_dim..(r + 1) * in_dim],
                        &cb,
                        8,
                        &mut codes[r * row_b..(r + 1) * row_b],
                        &mut scales[r * n_chunks..(r + 1) * n_chunks],
                    );
                }
            }
            MoeMatrixFormat::AbsVq8d256 => {
                let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D256_CB);
                let mut u16_row = vec![0u16; in_dim / 8];
                for r in 0..n_rows {
                    encode_row_absvq256(
                        &weights[r * in_dim..(r + 1) * in_dim],
                        &cb,
                        8,
                        &mut u16_row,
                        &mut scales[r * n_chunks..(r + 1) * n_chunks],
                    );
                    let dst = &mut codes[r * row_b..(r + 1) * row_b];
                    for (j, &w) in u16_row.iter().enumerate() {
                        dst[2 * j..2 * j + 2].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
            MoeMatrixFormat::AbsVq8d16 => {
                let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
                for r in 0..n_rows {
                    encode_row_absvq8d16(
                        &weights[r * in_dim..(r + 1) * in_dim],
                        &cb,
                        8,
                        &mut codes[r * row_b..(r + 1) * row_b],
                        &mut scales[r * n_chunks..(r + 1) * n_chunks],
                    );
                }
            }
            MoeMatrixFormat::QtipV2K3
            | MoeMatrixFormat::QtipV2K4
            | MoeMatrixFormat::QtipV2K5
            | MoeMatrixFormat::QtipV2K6
            | MoeMatrixFormat::QtipV2K7 => {
                let k_bits = fmt.qtip_v2_k_bits().expect("qtip k_bits");
                for r in 0..n_rows {
                    crate::qtip::encode_row_qtip_v2(
                        k_bits,
                        &weights[r * in_dim..(r + 1) * in_dim],
                        8,
                        &mut codes[r * row_b..(r + 1) * row_b],
                        &mut scales[r * n_chunks..(r + 1) * n_chunks],
                    );
                }
            }
            MoeMatrixFormat::T16K2
            | MoeMatrixFormat::T16K3
            | MoeMatrixFormat::T16K4
            | MoeMatrixFormat::T16K5
            | MoeMatrixFormat::T16K6
            | MoeMatrixFormat::T16K7
            | MoeMatrixFormat::T16K8 => {
                let k_bits = fmt.t16_k_bits().expect("t16 k_bits");
                for r in 0..n_rows {
                    crate::t16::encode_row_t16(
                        k_bits,
                        &weights[r * in_dim..(r + 1) * in_dim],
                        8,
                        &mut codes[r * row_b..(r + 1) * row_b],
                        &mut scales[r * n_chunks..(r + 1) * n_chunks],
                    );
                }
            }
            _ => unreachable!(),
        }
        let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        (codes, s_bytes)
    }

    fn sqnr_db_slices(a: &[f32], b: &[f32]) -> f64 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let fx = f64::from(x);
            let d = fx - f64::from(y);
            sig += fx * fx;
            err += d * d;
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    fn output_sqnr_db(
        w_ref: &[f32],
        w_q: &[f32],
        x_eval: &[f32],
        n_rows: usize,
        in_dim: usize,
        n_tok: usize,
    ) -> f64 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for t in 0..n_tok {
            let xt = &x_eval[t * in_dim..(t + 1) * in_dim];
            for r in 0..n_rows {
                let wr = &w_ref[r * in_dim..(r + 1) * in_dim];
                let wq = &w_q[r * in_dim..(r + 1) * in_dim];
                let mut y_ref = 0.0f64;
                let mut y_q = 0.0f64;
                for c in 0..in_dim {
                    let xc = f64::from(xt[c]);
                    y_ref += f64::from(wr[c]) * xc;
                    y_q += f64::from(wq[c]) * xc;
                }
                let d = y_ref - y_q;
                sig += y_ref * y_ref;
                err += d * d;
            }
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    #[test]
    fn cholesky_ldlq_identity_reproduces_unweighted_absvq() {
        let mut rng = 0x51a0_0001_u64;
        let n_rows = 32usize;
        let in_dim = 512usize;
        let weights: Vec<f32> = (0..n_rows * in_dim)
            .map(|_| rand_normal(&mut rng) * 0.05)
            .collect();

        let full_id = FullDimLdlqFactors::identity(in_dim, DEFAULT_LDLQ_DAMP);
        let blk_id = Block256LdlqFactors::identity(in_dim, DEFAULT_LDLQ_DAMP);

        for fmt in [
            MoeMatrixFormat::AbsVq4d256,
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq8d16,
            MoeMatrixFormat::QtipV2K3,
            MoeMatrixFormat::QtipV2K4,
            MoeMatrixFormat::QtipV2K5,
            MoeMatrixFormat::QtipV2K6,
            MoeMatrixFormat::QtipV2K7,
            MoeMatrixFormat::T16K2,
            MoeMatrixFormat::T16K3,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K5,
            MoeMatrixFormat::T16K6,
            MoeMatrixFormat::T16K7,
            MoeMatrixFormat::T16K8,
        ] {
            let (base_c, base_s) = encode_unweighted_slab(fmt, &weights, n_rows, in_dim);
            let (full_c, full_s) =
                quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &full_id).unwrap();
            let (blk_c, blk_s) =
                quantize_f32_rows_block256_ldlq(fmt, &weights, n_rows, in_dim, 8, &blk_id).unwrap();

            // Exact 0.00 bpw extra and bit-exact parity between Full-Dim(I) and Block-256(I).
            assert_eq!(full_c.len(), base_c.len());
            assert_eq!(full_s.len(), base_s.len());
            assert_eq!(
                full_c, blk_c,
                "{fmt:?}: Full-Dim(H=I) codes must match Block-256(H=I) bit-for-bit"
            );
            assert_eq!(
                full_s, blk_s,
                "{fmt:?}: Full-Dim(H=I) scales must match Block-256(H=I) bit-for-bit"
            );

            let w_base = dequant_absvq_slab_f32(fmt, &base_c, &base_s, n_rows, in_dim);
            let w_ldlq = dequant_absvq_slab_f32(fmt, &full_c, &full_s, n_rows, in_dim);
            let snr_base = sqnr_db_slices(&weights, &w_base);
            let snr_ldlq = sqnr_db_slices(&weights, &w_ldlq);
            let diff_db = (snr_ldlq - snr_base).abs();
            eprintln!(
                "[ldlq identity] {fmt:?}: unweighted={snr_base:.3} dB, LDLQ(I)={snr_ldlq:.3} dB, |diff|={diff_db:.3} dB"
            );
            assert!(
                diff_db < 0.15,
                "{fmt:?}: LDLQ(H=I) ({snr_ldlq:.3} dB) diverged from unweighted AbsVQ ({snr_base:.3} dB)"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "evaluates held-out correlated outlier H-SQNR across all 4 AbsVQ + 3 QTIP V=2 formats"
    )]
    fn hybrid_ldlq_improves_heldout_sqnr_on_correlated_outliers() {
        let mut rng = 0x51a0_0002_u64;
        let n_rows = 48usize;
        let in_dim = 512usize;
        let rank = 24usize;
        let n_cal = 512usize;
        let n_eval = 128usize;

        // Build correlated low-rank + heavy-outlier channel structure (`max / med >= 20x`).
        let mut basis = vec![0.0f32; rank * in_dim];
        for v in &mut basis {
            *v = rand_normal(&mut rng) / (rank as f32).sqrt();
        }
        let mut col_scale = vec![1.0f32; in_dim];
        for c in (0..in_dim).step_by(32) {
            col_scale[c] = 20.0; // 20x outlier channels across chunks
        }

        let gen_acts = |n_tok: usize, rng: &mut u64| -> Vec<f32> {
            let mut x = vec![0.0f32; n_tok * in_dim];
            for t in 0..n_tok {
                let mut z = vec![0.0f32; rank];
                for zv in &mut z {
                    *zv = rand_normal(rng);
                }
                for c in 0..in_dim {
                    let mut val = 0.0f32;
                    for k in 0..rank {
                        val += z[k] * basis[k * in_dim + c];
                    }
                    // Add small isotropic floor + 20x channel outliers.
                    x[t * in_dim + c] = (val + 0.15 * rand_normal(rng)) * col_scale[c];
                }
            }
            x
        };

        let x_cal = gen_acts(n_cal, &mut rng);
        let x_eval = gen_acts(n_eval, &mut rng);

        // Verify max/med channel RMS ratio >= 20x.
        let mut rms: Vec<f32> = (0..in_dim)
            .map(|c| {
                let ss: f32 = (0..n_cal)
                    .map(|t| x_cal[t * in_dim + c] * x_cal[t * in_dim + c])
                    .sum();
                (ss / (n_cal as f32)).sqrt()
            })
            .collect();
        rms.sort_by(f32::total_cmp);
        let max_over_med = rms[in_dim - 1] / rms[in_dim / 2];
        assert!(
            max_over_med >= 18.0,
            "expected outlier max/med ~ 20x, got {max_over_med:.2}x"
        );

        let weights: Vec<f32> = (0..n_rows * in_dim)
            .map(|_| rand_normal(&mut rng) * 0.04)
            .collect();

        let h_cal = collect_h_ffn_f64(&x_cal, n_cal, in_dim);
        let full_f = FullDimLdlqFactors::from_hessian_f64(&h_cal, in_dim, DEFAULT_LDLQ_DAMP);
        let blk_f = Block256LdlqFactors::from_full_hessian_f64(&h_cal, in_dim, DEFAULT_LDLQ_DAMP);

        for fmt in [
            MoeMatrixFormat::AbsVq4d256,
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq8d16,
            MoeMatrixFormat::QtipV2K3,
            MoeMatrixFormat::QtipV2K4,
            MoeMatrixFormat::QtipV2K5,
            MoeMatrixFormat::QtipV2K6,
            MoeMatrixFormat::QtipV2K7,
            MoeMatrixFormat::T16K2,
            MoeMatrixFormat::T16K3,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K5,
            MoeMatrixFormat::T16K6,
            MoeMatrixFormat::T16K7,
            MoeMatrixFormat::T16K8,
        ] {
            let (base_c, base_s) = encode_unweighted_slab(fmt, &weights, n_rows, in_dim);
            let (full_c, full_s) =
                quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &full_f).unwrap();
            let (blk_c, blk_s) =
                quantize_f32_rows_block256_ldlq(fmt, &weights, n_rows, in_dim, 8, &blk_f).unwrap();

            // Exact 0.00 bpw extra!
            assert_eq!(full_c.len(), base_c.len());
            assert_eq!(full_s.len(), base_s.len());
            assert_eq!(blk_c.len(), base_c.len());
            assert_eq!(blk_s.len(), base_s.len());

            let w_base = dequant_absvq_slab_f32(fmt, &base_c, &base_s, n_rows, in_dim);
            let w_full = dequant_absvq_slab_f32(fmt, &full_c, &full_s, n_rows, in_dim);
            let w_blk = dequant_absvq_slab_f32(fmt, &blk_c, &blk_s, n_rows, in_dim);

            let snr_base = output_sqnr_db(&weights, &w_base, &x_eval, n_rows, in_dim, n_eval);
            let snr_full = output_sqnr_db(&weights, &w_full, &x_eval, n_rows, in_dim, n_eval);
            let snr_blk = output_sqnr_db(&weights, &w_blk, &x_eval, n_rows, in_dim, n_eval);
            let gain_full = snr_full - snr_base;
            let gain_blk = snr_blk - snr_base;
            eprintln!(
                "[ldlq correlated max/med={max_over_med:.1}x] {fmt:?}: base={snr_base:.2} dB, Blk256={snr_blk:.2} dB ({gain_blk:+.2} dB), FullDim={snr_full:.2} dB ({gain_full:+.2} dB)"
            );
            if matches!(
                fmt,
                MoeMatrixFormat::AbsVq4d256
                    | MoeMatrixFormat::AbsVq4096
                    | MoeMatrixFormat::AbsVq8d256
                    | MoeMatrixFormat::QtipV2K4
                    | MoeMatrixFormat::QtipV2K5
                    | MoeMatrixFormat::QtipV2K6
                    | MoeMatrixFormat::QtipV2K7
            ) {
                assert!(
                    gain_full >= 2.0,
                    "{fmt:?}: expected Full-Dim LDLQ gain >= +2.0 dB on held-out activations, got {gain_full:+.2} dB"
                );
                assert!(
                    gain_blk >= 1.5,
                    "{fmt:?}: expected Block-256 LDLQ gain >= +1.5 dB on held-out activations, got {gain_blk:+.2} dB"
                );
            } else if fmt.is_t16() {
                // T16 uses diagonal L_diag^2 intra-chunk Viterbi/scale + exact cross-chunk L_off LDLQ.
                assert!(
                    gain_full >= 1.5,
                    "{fmt:?}: expected Full-Dim T16 LDLQ gain >= +1.5 dB, got {gain_full:+.2} dB"
                );
                assert!(
                    gain_blk >= -0.75,
                    "{fmt:?}: expected Block-256 T16 diagonal LDLQ >= -0.75 dB, got {gain_blk:+.2} dB"
                );
            } else {
                assert!(
                    gain_full >= 1.5,
                    "{fmt:?}: expected Full-Dim LDLQ gain >= +1.5 dB, got {gain_full:+.2} dB"
                );
            }
        }
    }

    #[test]
    fn w2_pooled_fallback_handles_sparse_experts_cleanly() {
        use crate::dsv41::{Dsv41Config, Dsv41ModelWeights, Dsv41RopeScaling, Dsv41ScoringFunc};

        let cfg = Dsv41Config {
            vocab_size: 32,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            image_token_id: 31,
            hidden_size: 256,
            moe_intermediate_size: 256,
            num_hidden_layers: 1,
            num_nextn_predict_layers: 0,
            num_attention_heads: 4,
            head_dim: 32,
            qk_rope_head_dim: 8,
            q_lora_rank: 32,
            o_lora_rank: 32,
            o_groups: 2,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 1024,
            sliding_window: 8,
            compress_ratios: vec![0],
            kv_source_layer_ids: Vec::new(),
            index_source_layer_ids: Vec::new(),
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            rope_scaling: Dsv41RopeScaling::default(),
            index_n_heads: 4,
            index_head_dim: 16,
            index_topk: 4,
            candidate_source_layer_id: None,
            candidate_topk_blocks: 2,
            candidate_block_size: 2,
            hc_mult: 4,
            hc_sinkhorn_iters: 10,
            hc_eps: 1e-6,
            n_routed_experts: 8,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            scoring_func: Dsv41ScoringFunc::SqrtSoftplus,
            gate_temp: 1.0,
            norm_topk_prob: true,
            routed_scaling_factor: 1.5,
            swiglu_limit: 10.0,
            engram_layer_ids: Vec::new(),
            engram_num_embeddings: Vec::new(),
            engram_max_ngram_size: 3,
            engram_vocab_size: 16,
            engram_n_heads: 2,
            engram_head_dim: 32,
            engram_pad_token_id: 2,
            engram_compressed_vocab_size: 32,
            dspark_block_size: 0,
            dspark_noise_token_id: 30,
            dspark_target_layer_ids: Vec::new(),
            dspark_markov_rank: 0,
            dspark_n_routed_experts: 0,
            dspark_num_experts_per_tok: 0,
        };
        let model = Dsv41ModelWeights::new_synthetic(&cfg, 0x51a0_0003);
        let lw = &model.layers[0];
        let mut rng = 0x51a0_0004_u64;
        // Only 10 tokens with 8 experts & topk=2 => total 20 token-expert assignments (< 8 for most experts!).
        let seq_len = 10usize;
        let x_ffn: Vec<f32> = (0..seq_len * cfg.hidden_size)
            .map(|_| rand_normal(&mut rng))
            .collect();

        let factors = collect_layer_ldlq_factors(
            &cfg,
            lw,
            &x_ffn,
            seq_len,
            DEFAULT_LDLQ_DAMP,
            DEFAULT_MIN_EXPERT_TOKENS,
            None,
        );
        assert_eq!(
            factors.num_dedicated_w2_experts + factors.num_pooled_w2_experts,
            cfg.n_routed_experts
        );
        assert!(
            factors.num_pooled_w2_experts > 0,
            "sparse routing should exercise pooled W2 fallback"
        );
        // Every expert (dedicated or pooled fallback) must quantize cleanly with finite scales.
        let (codes, scales) = encode_expert_weight_hybrid_ldlq(
            &lw.ffn.experts_w2,
            LdlqExpertProj::W2,
            MoeMatrixFormat::AbsVq4d256,
            8,
            &factors,
            None,
        )
        .unwrap();
        assert_eq!(codes.len(), cfg.n_routed_experts * 256 * 96);
        assert_eq!(scales.len(), cfg.n_routed_experts * 256 * 2);
        for chunk in scales.as_chunks::<2>().0 {
            let v = f16::from_le_bytes(*chunk).to_f32();
            assert!(v.is_finite(), "non-finite f16 scale produced by fallback");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies layer-0 None fast path, exact algebraic recovery of non-symmetric drift, shrinkage safety, and held-out drifted MSE reduction across AbsVQ formats"
    )]
    fn cross_layer_ridge_drift_compensation_reduces_drifted_output_mse() {
        let mut rng = 0x51a0_0005_u64;
        let n_rows = 32usize;
        let in_dim = 512usize;
        let n_cal = 512usize;
        let n_eval = 128usize;

        // Build non-symmetric linear drift `X_q = X_ref A` (per-channel scale + asymmetric
        // cross-chunk low-rank shear) so both transpose order and cross-chunk FWHT are stressed.
        let mut col_gain = vec![1.0f32; in_dim];
        for (c, g) in col_gain.iter_mut().enumerate() {
            *g = if (c & 1) == 0 { 1.25 } else { 0.78 };
        }
        let drift_rank = 16usize;
        let mut u_dir = vec![0.0f32; drift_rank * in_dim];
        let mut v_dir = vec![0.0f32; drift_rank * in_dim];
        let scale_uv = 0.35 / (in_dim as f32).sqrt();
        for x in &mut u_dir {
            *x = rand_normal(&mut rng) * scale_uv;
        }
        for x in &mut v_dir {
            *x = rand_normal(&mut rng) * scale_uv;
        }
        let apply_drift = |xr: &[f32], xq: &mut [f32], noise_std: f32, rng: &mut u64| {
            let mut proj = [0.0f32; 16];
            for (r, p) in proj.iter_mut().enumerate() {
                let mut dot = 0.0f32;
                for c in 0..in_dim {
                    dot += xr[c] * u_dir[r * in_dim + c];
                }
                *p = dot;
            }
            for c in 0..in_dim {
                let mut shear = 0.0f32;
                for (r, &p) in proj.iter().enumerate() {
                    shear += p * v_dir[r * in_dim + c];
                }
                let noise = if noise_std > 0.0 {
                    noise_std * rand_normal(rng)
                } else {
                    0.0
                };
                xq[c] = xr[c] * col_gain[c] + shear + noise;
            }
        };

        let weights: Vec<f32> = (0..n_rows * in_dim)
            .map(|_| rand_normal(&mut rng) * 0.05)
            .collect();

        // 1. Exact algebraic check (over-determined `N = 1024 > d = 512`, noiseless non-symmetric
        //    drift, `alpha = 1.0`, tiny `comp_damp = 1e-6`): verifies sign, transpose, Cholesky
        //    solve, and two-sided FWHT-256 `T_rot` recover `X_q (W*)^T == X_ref W^T` to < 1e-6!
        let n_exact = 1024usize;
        let mut x_ref_ex = vec![0.0f32; n_exact * in_dim];
        let mut x_q_ex = vec![0.0f32; n_exact * in_dim];
        for t in 0..n_exact {
            let xr = &mut x_ref_ex[t * in_dim..(t + 1) * in_dim];
            for v in xr.iter_mut() {
                *v = rand_normal(&mut rng);
            }
            apply_drift(xr, &mut x_q_ex[t * in_dim..(t + 1) * in_dim], 0.0, &mut rng);
        }
        let t_rot_exact =
            compute_full_dim_comp_rot_f32(&x_q_ex, &x_ref_ex, n_exact, in_dim, 1.0, 1e-6)
                .expect("expected Some(T_rot) for exact linear drift");
        // Rotate W -> W_rot, apply `apply_comp_rot_cpu`, de-rotate back -> W*.
        let mut w_rot_ex = weights.clone();
        for r in 0..n_rows {
            for ch in 0..(in_dim / 256) {
                let mut blk = [0.0f32; 256];
                let off = r * in_dim + ch * 256;
                blk.copy_from_slice(&w_rot_ex[off..off + 256]);
                fwht_256_inplace(&mut blk);
                w_rot_ex[off..off + 256].copy_from_slice(&blk);
            }
        }
        apply_comp_rot_cpu(&mut w_rot_ex, &t_rot_exact, in_dim);
        for r in 0..n_rows {
            for ch in 0..(in_dim / 256) {
                let mut blk = [0.0f32; 256];
                let off = r * in_dim + ch * 256;
                blk.copy_from_slice(&w_rot_ex[off..off + 256]);
                fwht_256_inplace(&mut blk);
                w_rot_ex[off..off + 256].copy_from_slice(&blk);
            }
        }
        let mut exact_err2 = 0.0f64;
        let mut exact_ref2 = 0.0f64;
        for t in 0..64 {
            let xr = &x_ref_ex[t * in_dim..(t + 1) * in_dim];
            let xq = &x_q_ex[t * in_dim..(t + 1) * in_dim];
            for r in 0..n_rows {
                let wr = &weights[r * in_dim..(r + 1) * in_dim];
                let ws = &w_rot_ex[r * in_dim..(r + 1) * in_dim];
                let mut y_ref = 0.0f64;
                let mut y_star = 0.0f64;
                for c in 0..in_dim {
                    y_ref += f64::from(wr[c]) * f64::from(xr[c]);
                    y_star += f64::from(ws[c]) * f64::from(xq[c]);
                }
                exact_ref2 += y_ref * y_ref;
                exact_err2 += (y_star - y_ref) * (y_star - y_ref);
            }
        }
        let rel_exact_err = exact_err2 / exact_ref2.max(1e-30);
        eprintln!(
            "[ldlq compensated] exact noiseless non-symmetric drift rel MSE = {rel_exact_err:.3e}"
        );
        assert!(
            rel_exact_err < 1e-6,
            "exact algebraic drift recovery failed: rel MSE = {rel_exact_err:.3e}"
        );

        // 2. Realistic low-rank + outlier LLM activations (`rank = 32`, `n_cal = 512`, `n_eval = 128`)
        //    with noisy cross-layer drift, tested with default `comp_alpha` & `comp_damp`.
        let act_rank = 32usize;
        let mut basis = vec![0.0f32; act_rank * in_dim];
        for v in &mut basis {
            *v = rand_normal(&mut rng) / (act_rank as f32).sqrt();
        }
        let make_pair = |n_tok: usize, rng: &mut u64| -> (Vec<f32>, Vec<f32>) {
            let mut x_ref = vec![0.0f32; n_tok * in_dim];
            let mut x_q = vec![0.0f32; n_tok * in_dim];
            for t in 0..n_tok {
                let mut z = [0.0f32; 32];
                for zv in &mut z {
                    *zv = rand_normal(rng);
                }
                let xr = &mut x_ref[t * in_dim..(t + 1) * in_dim];
                for c in 0..in_dim {
                    let mut val = 0.0f32;
                    for (k, &zv) in z.iter().enumerate() {
                        val += zv * basis[k * in_dim + c];
                    }
                    xr[c] = val + 0.10 * rand_normal(rng);
                }
                apply_drift(xr, &mut x_q[t * in_dim..(t + 1) * in_dim], 0.02, rng);
            }
            (x_ref, x_q)
        };

        let (x_ref_cal, x_q_cal) = make_pair(n_cal, &mut rng);
        let (x_ref_eval, x_q_eval) = make_pair(n_eval, &mut rng);

        // 3. Zero-drift early exit (`X_q == X_ref` -> `None`, zero work at layer 0!).
        assert!(
            compute_full_dim_comp_rot_f32(
                &x_ref_cal,
                &x_ref_cal,
                n_cal,
                in_dim,
                DEFAULT_LDLQ_COMP_ALPHA,
                DEFAULT_LDLQ_COMP_DAMP,
            )
            .is_none(),
            "expected None when X_q == X_ref"
        );
        assert!(
            compute_full_dim_comp_rot_f32(
                &x_q_cal,
                &x_ref_cal,
                n_cal,
                in_dim,
                0.0,
                DEFAULT_LDLQ_COMP_DAMP,
            )
            .is_none(),
            "expected None when alpha == 0.0"
        );

        // 4. Shrinkage safety (`comp_damp -> huge` shrinks `Delta W -> 0`, i.e. `T_rot -> I`,
        //    never shrinking `W -> 0`).
        let t_rot_high_damp =
            compute_full_dim_comp_rot_f32(&x_q_cal, &x_ref_cal, n_cal, in_dim, 1.0, 1e6)
                .expect("expected Some(T_rot) for drifted activations");
        let mut max_id_err = 0.0f32;
        for r in 0..in_dim {
            for c in 0..in_dim {
                let target = if r == c { 1.0f32 } else { 0.0f32 };
                max_id_err = max_id_err.max((t_rot_high_damp[r * in_dim + c] - target).abs());
            }
        }
        assert!(
            max_id_err < 1e-4,
            "shrinkage-safety violated: huge comp_damp should shrink Delta W -> 0 (T_rot -> I), got max |T_rot - I| = {max_id_err}"
        );

        // 5. Quantized held-out drifted output MSE: compensated LDLQ vs uncompensated LDLQ.
        let h_qq = collect_h_ffn_f64(&x_q_cal, n_cal, in_dim);
        let uncomp_factors = FullDimLdlqFactors::from_hessian_f64(&h_qq, in_dim, DEFAULT_LDLQ_DAMP);
        let comp_factors = collect_w13_ldlq_factors_compensated(
            &x_q_cal,
            &x_ref_cal,
            n_cal,
            in_dim,
            DEFAULT_LDLQ_DAMP,
            DEFAULT_LDLQ_COMP_ALPHA,
            DEFAULT_LDLQ_COMP_DAMP,
        );
        assert!(comp_factors.comp_rot().is_some());

        let eval_drifted_mse = |w_q: &[f32]| -> f64 {
            let mut mse = 0.0f64;
            for t in 0..n_eval {
                let xr = &x_ref_eval[t * in_dim..(t + 1) * in_dim];
                let xq = &x_q_eval[t * in_dim..(t + 1) * in_dim];
                for r in 0..n_rows {
                    let wr = &weights[r * in_dim..(r + 1) * in_dim];
                    let wqr = &w_q[r * in_dim..(r + 1) * in_dim];
                    let mut y_ref = 0.0f64;
                    let mut y_q = 0.0f64;
                    for c in 0..in_dim {
                        y_ref += f64::from(wr[c]) * f64::from(xr[c]);
                        y_q += f64::from(wqr[c]) * f64::from(xq[c]);
                    }
                    let d = y_q - y_ref;
                    mse += d * d;
                }
            }
            mse / ((n_eval * n_rows) as f64)
        };

        for fmt in [
            MoeMatrixFormat::AbsVq4d256,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::QtipV2K4,
        ] {
            let (uc_c, uc_s) =
                quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &uncomp_factors)
                    .unwrap();
            let (co_c, co_s) =
                quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &comp_factors)
                    .unwrap();
            assert_eq!(uc_c.len(), co_c.len());
            assert_eq!(uc_s.len(), co_s.len());

            let w_uncomp = dequant_absvq_slab_f32(fmt, &uc_c, &uc_s, n_rows, in_dim);
            let w_comp = dequant_absvq_slab_f32(fmt, &co_c, &co_s, n_rows, in_dim);
            let mse_uncomp = eval_drifted_mse(&w_uncomp);
            let mse_comp = eval_drifted_mse(&w_comp);
            let reduction_pct = 100.0 * (1.0 - mse_comp / mse_uncomp.max(1e-30));
            eprintln!(
                "[ldlq compensated] {fmt:?}: held-out drifted MSE {mse_uncomp:.6} -> {mse_comp:.6} (-{reduction_pct:.1}%)"
            );
            assert!(
                mse_comp < mse_uncomp * 0.55,
                "{fmt:?}: expected compensated LDLQ to cut held-out drifted MSE by >45%, got {mse_uncomp:.6} -> {mse_comp:.6} (-{reduction_pct:.1}%)"
            );
        }
    }

    #[test]
    fn full_dim_l_off_linv_matches_r_cross_times_l_inv_exact() {
        let dim = 1024usize;
        let n_chunks = dim / 256;
        let mut rng = 0x51a0_e11f_u64;

        // Build correlated SPD Hessian `H` (`rank = 32` + channel outliers) and extract factors.
        let n_cal = 256usize;
        let mut x = vec![0.0_f32; n_cal * dim];
        for t in 0..n_cal {
            let mut z = [0.0_f32; 32];
            for zv in &mut z {
                *zv = rand_normal(&mut rng);
            }
            for c in 0..dim {
                let s = if c % 32 == 0 { 8.0 } else { 1.0 };
                let v = z[c % 32] * 0.6 + 0.3 * rand_normal(&mut rng);
                x[t * dim + c] = v * s;
            }
        }
        let h_cal = collect_h_ffn_f64(&x, n_cal, dim);
        let factors = FullDimLdlqFactors::from_hessian_f64(&h_cal, dim, 0.20);

        // Simulate realistic right-to-left error feedback for 16 rows and compare:
        // Path A: `r_cross += e @ L_off`, then `corr_A = r_cross_c @ L_inv[c]`
        // Path B: `r_cross_eff += e @ L_off_linv`, then `corr_B = r_cross_eff_c` (ZERO L_inv matvec!)
        let rows = 16usize;
        let mut r_cross = vec![0.0_f32; rows * dim];
        let mut r_cross_eff = vec![0.0_f32; rows * dim];
        let mut w_orig = vec![0.0_f32; rows * dim];
        for v in &mut w_orig {
            *v = rand_normal(&mut rng) * 0.05;
        }
        let mut max_abs_diff = 0.0_f32;
        for ch in (0..n_chunks).rev() {
            let mut wt_a = [0.0_f32; 256];
            let mut e_orig = vec![0.0_f32; rows * 256];
            for r in 0..rows {
                let off = r * dim + ch * 256;
                apply_cross_chunk_correction(
                    &w_orig[off..off + 256],
                    &r_cross[off..off + 256],
                    &factors.l_diag_inv[ch],
                    &mut wt_a,
                );
                for k in 0..256 {
                    let wt_b = w_orig[off + k] - r_cross_eff[off + k];
                    max_abs_diff = max_abs_diff.max((wt_a[k] - wt_b).abs());
                }
                for k in 0..256 {
                    e_orig[r * 256 + k] = rand_normal(&mut rng) * 0.01;
                }
            }
            if ch > 0 {
                let b0 = ch * 256;
                accum_cross_chunk_gemm(&mut r_cross, dim, &e_orig, &factors.l_off[ch], rows, b0);
                accum_cross_chunk_gemm(
                    &mut r_cross_eff,
                    dim,
                    &e_orig,
                    &factors.l_off_linv[ch],
                    rows,
                    b0,
                );
            }
        }
        eprintln!(
            "[l_off_linv parity] dim={dim}, rows={rows}: max_abs_diff((E@L_off)@L_inv vs E@L_off_eff) = {max_abs_diff:.3e}"
        );
        // TF32 Tensor Core SGEMM (`10`-bit mantissa) yields ~4e-5 vs CPU FP32 ~2e-7.
        assert!(
            max_abs_diff < 1e-4,
            "L_off_eff equivalence violated: max_abs_diff={max_abs_diff:.3e}"
        );
    }

    #[test]
    fn block256_from_lower_l_blocks_f32_matches_f64_sub_inverses() {
        let mut rng = 0x51a0_c012_u64;
        let dim = 512usize;
        let n_cal = 128usize;
        let mut x = vec![0.0_f32; n_cal * dim];
        for v in &mut x {
            *v = rand_normal(&mut rng);
        }
        let h_cal = collect_h_ffn_f64(&x, n_cal, dim);
        let ref_f = Block256LdlqFactors::from_full_hessian_f64(&h_cal, dim, 0.20);
        let from_f32 = Block256LdlqFactors::from_lower_l_blocks_f32(&ref_f.l_diag, 0.20);
        assert_eq!(ref_f.l_diag, from_f32.l_diag);
        let mut max_inv4 = 0.0_f32;
        let mut max_inv8 = 0.0_f32;
        for ch in 0..ref_f.n_chunks {
            for (&a, &b) in ref_f.inv_diag_4[ch].iter().zip(&from_f32.inv_diag_4[ch]) {
                max_inv4 = max_inv4.max((a - b).abs());
            }
            for (&a, &b) in ref_f.inv_diag_8[ch].iter().zip(&from_f32.inv_diag_8[ch]) {
                max_inv8 = max_inv8.max((a - b).abs());
            }
        }
        assert!(
            max_inv4 < 1e-5 && max_inv8 < 1e-5,
            "from_lower_l_blocks_f32 sub-inverse mismatch: inv4={max_inv4:.3e}, inv8={max_inv8:.3e}"
        );
    }
}
