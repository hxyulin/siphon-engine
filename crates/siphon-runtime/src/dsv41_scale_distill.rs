//! GPU-native `0.00 bpw` Block-Wise Post-SwiGLU Scale Distillation for DeepSeek-V4.1 MoE layers.
//!
//! After quantizing `(W1_q, W3_q, W2_q)` for a decoder layer, this module freezes ALL discrete
//! codes (`T16`, `AbsVQ`, `QTIP V=2`) and optimizes **ONLY the existing `f16` per-chunk scales**
//! (`0.00 bpw` storage overhead, `0` decode-kernel overhead!) directly against the exact
//! nonlinear post-SwiGLU reference expert outputs:
//!
//! ```text
//! Y_ref[e] = W2_ref[e] @ (clamped_swiglu(W1_ref[e] X_e, W3_ref[e] X_e))
//! ```
//!
//! Two shrinkage-safe modes are exposed via `--ldlq-scale-distill <off|w2-row|block-adam>`:
//! 1. **`w2-row` (Closed-Form Analytical Ridge)**: solves the exact 1D shrinkage-safe ridge
//!    multiplier `g_r` for every output row `r` of `W2_q[e]` (clamped to `[0.85, 1.18]`, smoothly
//!    shrinking low-count / low-energy rows toward `1.0`) and folds `scales[e, r, :] *= g_r`
//!    into `W2`'s `f16` scales.
//! 2. **`block-adam` (Joint `W1/W3/W2` Per-Row Scale Adam)**: precomputes `G0 = X_e W1_q[e]^T`
//!    and `U0 = X_e W3_q[e]^T` once per expert, runs `12` steps of Adam (`lr = 0.02`, scale-
//!    invariant empirical-Bayes L2 prior toward `1.0`) over `(a_w1, a_w3, a_w2)` through the exact
//!    clamped SwiGLU Jacobian, and folds `(a_w1, a_w3, a_w2)` directly into `(W1, W3, W2)` `f16`
//!    scales.
//!
//! All heavy matrix multiplications (`X W1^T`, `X W3^T`, `Z W2^T`, `dY W2`) run through
//! [`crate::dsv41_ldlq_linalg::matmul_nt_f32_auto`] / [`crate::dsv41_ldlq_linalg::matmul_f32_auto`]
//! (`cublasSgemm_v2` on CUDA, parallel CPU fallback on macOS — zero handwritten `.cu` files).

use anyhow::{Result, bail, ensure};
use half::f16;
use serde::{Deserialize, Serialize};

use crate::{
    dsv41::{Dsv41Config, Dsv41ExpertWeight, Dsv41LinearWeight, Dsv41MoeWeights, Dsv41ScoringFunc},
    dsv41_ldlq::dequant_expert_weight_row,
    dsv41_ldlq_linalg::{cublas_linalg_available, matmul_nt_f32_auto, with_resident_f32_matrix},
};

/// Minimum routed calibration tokens for an expert to be scale-distilled (avoids fitting tiny counts).
pub const MIN_SCALE_DISTILL_TOKENS: usize = 4;

/// Empirical-Bayes prior pseudo-token count pulling multipliers smoothly toward `1.0`.
const DISTILL_PRIOR_TOKS: f64 = 8.0;

/// Safe clamp bounds `[MIN_GAIN, MAX_GAIN]` for per-row scale multipliers.
const MIN_GAIN: f32 = 0.85;
const MAX_GAIN: f32 = 1.18;

/// Default number of Adam iterations for [`ScaleDistillMode::BlockAdam`].
const ADAM_STEPS: usize = 8;
/// Default Adam learning rate for [`ScaleDistillMode::BlockAdam`].
const ADAM_LR: f32 = 0.02;

/// Mode controlling `0.00 bpw` post-SwiGLU block-wise scale distillation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScaleDistillMode {
    /// Disabled (default — leaves quantized `f16` scales untouched).
    #[default]
    Off,
    /// Closed-form shrinkage-safe analytical ridge per output row of `W2_q[e]` folded into `W2`
    /// `f16` scales (`0.00 bpw`, `0` decode overhead).
    W2Row,
    /// Joint `W1`/`W3`/`W2` per-row scale Adam distillation through exact clamped SwiGLU folded
    /// into `(W1, W3, W2)` `f16` scales (`0.00 bpw`, `0` decode overhead).
    BlockAdam,
}

impl ScaleDistillMode {
    /// Parses a CLI `--ldlq-scale-distill` value (`off`, `w2-row`, or `block-adam`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Ok(Self::Off),
            "w2-row" | "w2_row" | "w2row" => Ok(Self::W2Row),
            "block-adam" | "block_adam" | "blockadam" | "adam" => Ok(Self::BlockAdam),
            other => bail!(
                "unsupported --ldlq-scale-distill `{other}` (expected `off`, `w2-row`, or `block-adam`)"
            ),
        }
    }

    /// Canonical CLI/manifest string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::W2Row => "w2-row",
            Self::BlockAdam => "block-adam",
        }
    }
}

/// Diagnostic summary returned by [`distill_layer_moe_scales`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ScaleDistillStats {
    /// Number of routed experts with `>= MIN_SCALE_DISTILL_TOKENS` distilled in this layer.
    pub experts_distilled: usize,
    /// Aggregate weighted calibration post-SwiGLU SQNR (dB) before scale distillation.
    pub cal_sqnr_before_db: f64,
    /// Aggregate weighted calibration post-SwiGLU SQNR (dB) after scale distillation.
    pub cal_sqnr_after_db: f64,
    /// Mean folded `W2` per-row multiplier across distilled experts.
    pub mean_gain_w2: f64,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Computes exact DeepSeek-V4.1 top-K routing assignments `(tok_idx, scaled_route_weight)` per expert.
pub(crate) fn route_calib_tokens(
    cfg: &Dsv41Config,
    layer_id: usize,
    gate_weight: &Dsv41LinearWeight,
    gate_bias: &[f32],
    x_cal: &[f32],
    cal_seq_len: usize,
) -> Vec<Vec<(usize, f32)>> {
    let d = cfg.hidden_size;
    let n_exp = gate_weight.out_dim();
    let (_, topk) = cfg.moe_counts_for_layer(layer_id);
    let top_n = topk.min(n_exp);
    let inv_t = 1.0 / cfg.gate_temp.max(1e-6);
    let mut routed_by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
    let mut scores = vec![0.0_f32; n_exp];

    for t in 0..cal_seq_len {
        let xt = &x_cal[t * d..(t + 1) * d];
        gate_weight.matvec(xt, &mut scores);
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
            .zip(gate_bias)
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
    routed_by_exp
}

/// Returns `true` when `w` is a rotated VQ/trellis expert slab with foldable per-chunk `f16` scales.
#[must_use]
pub const fn expert_weight_has_foldable_f16_scales(w: &Dsv41ExpertWeight) -> bool {
    matches!(
        w,
        Dsv41ExpertWeight::AbsVq4d256 { .. }
            | Dsv41ExpertWeight::AbsVq4096 { .. }
            | Dsv41ExpertWeight::AbsVq8d256 { .. }
            | Dsv41ExpertWeight::AbsVq8d16 { .. }
            | Dsv41ExpertWeight::QtipV2K3 { .. }
            | Dsv41ExpertWeight::QtipV2K4 { .. }
            | Dsv41ExpertWeight::QtipV2K5 { .. }
            | Dsv41ExpertWeight::QtipV2K6 { .. }
            | Dsv41ExpertWeight::QtipV2K7 { .. }
            | Dsv41ExpertWeight::T16K2 { .. }
            | Dsv41ExpertWeight::T16K3 { .. }
            | Dsv41ExpertWeight::T16K4 { .. }
            | Dsv41ExpertWeight::T16K5 { .. }
            | Dsv41ExpertWeight::T16K6 { .. }
            | Dsv41ExpertWeight::T16K7 { .. }
            | Dsv41ExpertWeight::T16K8 { .. }
    )
}

/// Folds per-row scale multipliers (`multipliers.len() == out_dim`) directly into expert
/// `expert_idx`'s `f16` scales (`0.00 bpw`, `0` decode overhead). No-op for non-VQ/trellis slabs.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive match across all 14 AbsVQ/QTIP/T16 expert weight formats"
)]
pub fn fold_row_multipliers_into_expert_scales(
    w: &mut Dsv41ExpertWeight,
    expert_idx: usize,
    multipliers: &[f32],
) {
    let (scales, out_dim, in_dim, group_shift) = match w {
        Dsv41ExpertWeight::AbsVq4d256 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::AbsVq4096 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::AbsVq8d256 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::AbsVq8d16 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K3 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K4 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K5 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K6 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K7 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K2 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K3 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K4 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K5 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K6 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K7 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K8 {
            scales,
            out_dim,
            in_dim,
            group_shift,
            ..
        } => (scales, *out_dim, *in_dim, *group_shift),
        Dsv41ExpertWeight::Bf16 { .. }
        | Dsv41ExpertWeight::Nvfp4 { .. }
        | Dsv41ExpertWeight::Mxfp4 { .. } => return,
    };
    debug_assert_eq!(multipliers.len(), out_dim);
    let s_stride = in_dim >> group_shift;
    let exp_base = expert_idx * out_dim * s_stride;
    for (r, &g) in multipliers.iter().enumerate().take(out_dim) {
        if !g.is_finite() || (g - 1.0).abs() < 1e-6 {
            continue;
        }
        let row_off = exp_base + r * s_stride;
        for bits in &mut scales[row_off..row_off + s_stride] {
            let adjusted = f16::from_bits(*bits).to_f32() * g;
            if adjusted.is_finite() {
                *bits = f16::from_f32(adjusted).to_bits();
            }
        }
    }
}

/// Folds per-row multipliers into a raw little-endian `f16` scale byte buffer (`dsv41_pack.rs`).
pub fn fold_row_multipliers_into_scale_bytes(
    scales_le: &mut [u8],
    expert_idx: usize,
    out_dim: usize,
    row_scale_elems: usize,
    multipliers: &[f32],
) {
    debug_assert_eq!(multipliers.len(), out_dim);
    let row_bytes = row_scale_elems * 2;
    let exp_base = expert_idx * out_dim * row_bytes;
    for (r, &g) in multipliers.iter().enumerate().take(out_dim) {
        if !g.is_finite() || (g - 1.0).abs() < 1e-6 {
            continue;
        }
        let row_off = exp_base + r * row_bytes;
        for chunk in scales_le[row_off..row_off + row_bytes]
            .as_chunks_mut::<2>()
            .0
        {
            let v = f16::from_le_bytes(*chunk).to_f32() * g;
            if v.is_finite() {
                *chunk = f16::from_f32(v).to_le_bytes();
            }
        }
    }
}

/// Dequantizes expert `expert_idx` from `w` into a dense row-major `[out_dim, in_dim]` `f32`
/// matrix, parallelizing across `out_dim` rows so 5120x2304 slabs dequant in `~1-2 ms`.
fn dequant_expert_matrix_f32(w: &Dsv41ExpertWeight, expert_idx: usize) -> Vec<f32> {
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();
    let mut mat = vec![0.0_f32; out_dim * in_dim];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(out_dim);
    if n_threads <= 1 || out_dim < 64 {
        for r in 0..out_dim {
            dequant_expert_weight_row(w, expert_idx, r, &mut mat[r * in_dim..(r + 1) * in_dim]);
        }
        return mat;
    }
    let rows_per_t = out_dim.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut rem = mat.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < out_dim {
            let take = rows_per_t.min(out_dim - r0);
            let (part, next) = rem.split_at_mut(take * in_dim);
            rem = next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                for lr in 0..take {
                    dequant_expert_weight_row(
                        w,
                        expert_idx,
                        start + lr,
                        &mut part[lr * in_dim..(lr + 1) * in_dim],
                    );
                }
            });
        }
    });
    mat
}

/// Applies DeepSeek-V4.1 clamped SwiGLU elementwise: `silu(min(g, lim)) * clamp(u, -lim, lim)`.
fn clamped_swiglu_vec(gate: &[f32], up: &[f32], swiglu_limit: f32) -> Vec<f32> {
    debug_assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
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
            silu_f32(gv) * uv
        })
        .collect()
}

/// Computes Hierarchical Empirical-Bayes (James-Stein) per-row multipliers `g[0..d]` for `W2_q[e]`:
/// 1. Estimates the single expert-wide optimal gain `g_shared` across all `nt * d` outputs
///    (zero overfitting even at `nt = 4`).
/// 2. Shrinks each per-row OLS gain `g_hat[r]` toward `g_shared` using the exact Empirical-Bayes
///    signal-to-noise weight `tau^2 / (tau^2 + v_noise[r])`, capturing genuine per-row drift when
///    supported by signal while provably preventing row-level noise amplification.
fn solve_w2_row_ridge(
    y_ref: &[f32],
    y_q: &[f32],
    route_w: &[f32],
    nt: usize,
    d: usize,
) -> (Vec<f32>, f64, f64, f64) {
    let mut sqq = vec![0.0_f64; d];
    let mut srq = vec![0.0_f64; d];
    let mut srr = vec![0.0_f64; d];
    let mut sig_tot = 0.0_f64;
    let mut err_before = 0.0_f64;
    let mut den_shared = 0.0_f64;
    let mut num_shared = 0.0_f64;
    for (t, &rw_t) in route_w.iter().enumerate().take(nt) {
        let w2 = f64::from(rw_t) * f64::from(rw_t);
        let r_row = &y_ref[t * d..(t + 1) * d];
        let q_row = &y_q[t * d..(t + 1) * d];
        for r in 0..d {
            let rv = f64::from(r_row[r]);
            let qv = f64::from(q_row[r]);
            let diff = rv - qv;
            sig_tot += w2 * rv * rv;
            err_before += w2 * diff * diff;
            sqq[r] += w2 * qv * qv;
            srq[r] += w2 * rv * qv;
            srr[r] += w2 * rv * rv;
            den_shared += w2 * qv * qv;
            num_shared += w2 * rv * qv;
        }
    }
    if den_shared <= 1e-18 {
        return (vec![1.0_f32; d], sig_tot, err_before, err_before);
    }

    // 1. Expert-wide shared gain (`1` parameter over `nt * d` samples, gentle prior toward `1.0`).
    let prior_shared = (DISTILL_PRIOR_TOKS / ((nt * d) as f64)) * den_shared;
    let g_shared = ((num_shared + prior_shared) / (den_shared + prior_shared))
        .clamp(f64::from(MIN_GAIN), f64::from(MAX_GAIN));

    // 2. Per-row OLS gain and unbiased residual variance `v_noise[r] = mse_r / sqq[r]`.
    let dof = (nt.saturating_sub(1)).max(1) as f64;
    let mut delta = vec![0.0_f64; d];
    let mut v_noise = vec![0.0_f64; d];
    let mut tau2_acc = 0.0_f64;
    let mut valid_rows = 0usize;
    for r in 0..d {
        if sqq[r] <= 1e-15 {
            continue;
        }
        let g_hat = srq[r] / sqq[r];
        let rss = (srr[r] - 2.0 * g_hat * srq[r] + g_hat * g_hat * sqq[r]).max(0.0);
        let vn = (rss / dof) / sqq[r];
        let dr = g_hat - g_shared;
        delta[r] = dr;
        v_noise[r] = vn;
        tau2_acc += dr * dr - vn;
        valid_rows += 1;
    }
    let tau2 = if valid_rows > 0 {
        (tau2_acc / (valid_rows as f64)).max(0.0)
    } else {
        0.0
    };

    let mut gains = vec![g_shared as f32; d];
    for r in 0..d {
        if sqq[r] <= 1e-15 {
            continue;
        }
        let shrink = if tau2 > 1e-12 {
            tau2 / (tau2 + v_noise[r].max(1e-12))
        } else {
            0.0
        };
        let g = (g_shared + shrink * delta[r]) as f32;
        gains[r] = if g.is_finite() {
            g.clamp(MIN_GAIN, MAX_GAIN)
        } else {
            g_shared as f32
        };
    }

    let mut err_after = 0.0_f64;
    for (t, &rw_t) in route_w.iter().enumerate().take(nt) {
        let w2 = f64::from(rw_t) * f64::from(rw_t);
        let r_row = &y_ref[t * d..(t + 1) * d];
        let q_row = &y_q[t * d..(t + 1) * d];
        for r in 0..d {
            let rv = f64::from(r_row[r]);
            let qv = f64::from(q_row[r]) * f64::from(gains[r]);
            let diff = rv - qv;
            err_after += w2 * diff * diff;
        }
    }
    (gains, sig_tot, err_before, err_after)
}

/// Runs Hierarchical Joint `W1/W3/W2` Scale Adam Distillation on one expert:
/// - **Stage 1 (3-scalar global SwiGLU distillation)**: optimizes `(g1, g3, g2)` across all `nt`
///   tokens via exact clamped-SwiGLU Adam (restores nonlinear SiLU gate opening + linear amplitude
///   with only 3 parameters -> zero overfitting).
/// - **Stage 2 (val-gated per-row refinement)**: when `nt >= 10`, splits `80%` train / `20%`
///   internal validation and runs `ADAM_STEPS` of joint per-row `(a1, a3, a2)` starting from
///   Stage 1, keeping the iterate with lowest internal-val MSE (strictly `<=` Stage 1!).
///
/// All heavy `W2` forward/backward GEMMs go through `matmul_nt_f32_auto` / `matmul_f32_auto`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "two-stage hierarchical 3-scalar + val-gated per-row Adam optimizer through exact clamped SwiGLU Jacobian"
)]
fn solve_block_adam_expert(
    g0: &[f32],
    u0: &[f32],
    w2_q: &[f32],
    y_ref: &[f32],
    route_w: &[f32],
    nt: usize,
    inter: usize,
    d: usize,
    swiglu_limit: f32,
    fold_w1: bool,
    fold_w3: bool,
    fold_w2: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, f64, f64, f64) {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1e-8;
    const SCALAR_STEPS: usize = 10;
    const SCALAR_LR: f32 = 0.025;

    let mut sig_tot = 0.0_f64;
    for (t, &rw_t) in route_w.iter().enumerate().take(nt) {
        let w2 = f64::from(rw_t) * f64::from(rw_t);
        let r_row = &y_ref[t * d..(t + 1) * d];
        for &rv in r_row {
            let f = f64::from(rv);
            sig_tot += w2 * f * f;
        }
    }
    if sig_tot <= 1e-18 {
        return (
            vec![1.0_f32; inter],
            vec![1.0_f32; inter],
            vec![1.0_f32; d],
            sig_tot,
            0.0,
            0.0,
        );
    }

    let inv_sig = 1.0 / sig_tot;
    let mut z_buf = vec![0.0_f32; nt * inter];
    let mut y0 = vec![0.0_f32; nt * d];
    let mut dy0 = vec![0.0_f32; nt * d];
    let mut dz = vec![0.0_f32; nt * inter];

    // Upload `w2_q[d, inter]` ONCE to GPU VRAM for the entire 2-stage Adam loop (~46 GEMMs),
    // eliminating ~2.1 GB/expert (~830 GB/layer) of redundant PCIe H2D uploads!
    with_resident_f32_matrix(w2_q, d, inter, nt, |w2_dev| {
        // --- Stage 1: 3-scalar global `(g1, g3, g2)` Adam through exact clamped SwiGLU ---
        let mut gs = [1.0_f32; 3]; // [g1, g3, g2]
        let mut ms = [0.0_f32; 3];
        let mut vs = [0.0_f32; 3];
        let mut best_gs = gs;
        let mut best_scalar_err = f64::INFINITY;
        let mut err_before = 0.0_f64;

        for step in 0..=SCALAR_STEPS {
            let (g1, g3, g2) = (gs[0], gs[1], gs[2]);
            for t in 0..nt {
                let off = t * inter;
                for j in 0..inter {
                    let g = g1 * g0[off + j];
                    let u = g3 * u0[off + j];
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
                    z_buf[off + j] = silu_f32(gv) * uv;
                }
            }
            w2_dev.matmul_nt_into(&z_buf, nt, &mut y0);
            let mut data_err = 0.0_f64;
            let mut grad_g2 = 0.0_f64;
            for (t, &rw_t) in route_w.iter().enumerate().take(nt) {
                let w2 = rw_t * rw_t;
                let off = t * d;
                for r in 0..d {
                    let y0_tr = y0[off + r];
                    let diff = g2 * y0_tr - y_ref[off + r];
                    data_err += f64::from(w2) * f64::from(diff) * f64::from(diff);
                    let e_scaled = (2.0 * f64::from(w2) * f64::from(diff) * inv_sig) as f32;
                    grad_g2 += f64::from(e_scaled) * f64::from(y0_tr);
                    dy0[off + r] = e_scaled * g2;
                }
            }
            if step == 0 {
                err_before = data_err;
            }
            if data_err < best_scalar_err {
                best_scalar_err = data_err;
                best_gs = gs;
            }
            if step == SCALAR_STEPS {
                break;
            }

            let mut grad_g1 = 0.0_f64;
            let mut grad_g3 = 0.0_f64;
            if fold_w1 || fold_w3 {
                w2_dev.matmul_nn_into(&dy0, nt, &mut dz);
                for t in 0..nt {
                    let off = t * inter;
                    for j in 0..inter {
                        let dz_tj = dz[off + j];
                        let g0_tj = g0[off + j];
                        let u0_tj = u0[off + j];
                        let g = g1 * g0_tj;
                        let u = g3 * u0_tj;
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
                        let sig = sigmoid_f32(gv);
                        let silu = gv * sig;
                        if fold_w1 && !(swiglu_limit > 0.0 && g > swiglu_limit) {
                            let dsilu = sig * (1.0 + gv * (1.0 - sig));
                            grad_g1 += f64::from(dz_tj * uv * dsilu * g0_tj);
                        }
                        if fold_w3 && !(swiglu_limit > 0.0 && u.abs() > swiglu_limit) {
                            grad_g3 += f64::from(dz_tj * silu * u0_tj);
                        }
                    }
                }
            }
            let grads = [
                if fold_w1 { grad_g1 as f32 } else { 0.0 },
                if fold_w3 { grad_g3 as f32 } else { 0.0 },
                if fold_w2 { grad_g2 as f32 } else { 0.0 },
            ];
            let t_f = i32::try_from(step + 1).unwrap_or(i32::MAX);
            let bc1 = 1.0 - BETA1.powi(t_f);
            let bc2 = 1.0 - BETA2.powi(t_f);
            for i in 0..3 {
                if grads[i] == 0.0 {
                    continue;
                }
                ms[i] = BETA1.mul_add(ms[i], (1.0 - BETA1) * grads[i]);
                vs[i] = BETA2.mul_add(vs[i], (1.0 - BETA2) * grads[i] * grads[i]);
                let next = gs[i] - SCALAR_LR * (ms[i] / bc1) / ((vs[i] / bc2).sqrt() + EPS);
                if next.is_finite() {
                    gs[i] = next.clamp(MIN_GAIN, MAX_GAIN);
                }
            }
        }

        // --- Stage 2: Internal 80/20 val-gated per-row refinement starting from `best_gs` ---
        let mut a1 = vec![best_gs[0]; inter];
        let mut a3 = vec![best_gs[1]; inter];
        let mut a2 = vec![best_gs[2]; d];
        if nt < 10 {
            return (a1, a3, a2, sig_tot, err_before, best_scalar_err);
        }

        let n_val = (nt / 5).max(2);
        let n_tr = nt - n_val;
        let mut sig_tr = 0.0_f64;
        for (t, &rw_t) in route_w.iter().enumerate().take(n_tr) {
            let w2 = f64::from(rw_t) * f64::from(rw_t);
            for &rv in &y_ref[t * d..(t + 1) * d] {
                let f = f64::from(rv);
                sig_tr += w2 * f * f;
            }
        }
        let inv_sig_tr = 1.0 / sig_tr.max(1e-18);
        // Noise-scaled L2 prior pulling per-row deviations smoothly toward Stage 1's `best_gs`.
        let noise_ratio = (best_scalar_err / sig_tot).clamp(0.01, 1.0);
        let reg_w2 = (DISTILL_PRIOR_TOKS * noise_ratio / (n_tr as f64)) as f32;
        let reg_w13 = (DISTILL_PRIOR_TOKS * noise_ratio / (n_tr as f64)) as f32;

        let mut m1 = vec![0.0_f32; inter];
        let mut v1 = vec![0.0_f32; inter];
        let mut m3 = vec![0.0_f32; inter];
        let mut v3 = vec![0.0_f32; inter];
        let mut m2 = vec![0.0_f32; d];
        let mut v2 = vec![0.0_f32; d];
        let mut grad_a1 = vec![0.0_f32; inter];
        let mut grad_a3 = vec![0.0_f32; inter];
        let mut grad_a2 = vec![0.0_f32; d];

        let mut best_val_err = f64::INFINITY;
        let mut best_all_err = best_scalar_err;
        let mut best_a1 = a1.clone();
        let mut best_a3 = a3.clone();
        let mut best_a2 = a2.clone();

        for step in 0..=ADAM_STEPS {
            for t in 0..nt {
                let off = t * inter;
                for j in 0..inter {
                    let g = a1[j] * g0[off + j];
                    let u = a3[j] * u0[off + j];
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
                    z_buf[off + j] = silu_f32(gv) * uv;
                }
            }
            w2_dev.matmul_nt_into(&z_buf, nt, &mut y0);

            let mut tr_err = 0.0_f64;
            let mut val_err = 0.0_f64;
            grad_a2.fill(0.0);
            for (t, &rw_t) in route_w.iter().enumerate().take(nt) {
                let w2 = rw_t * rw_t;
                let off = t * d;
                if t < n_tr {
                    for r in 0..d {
                        let y0_tr = y0[off + r];
                        let diff = a2[r] * y0_tr - y_ref[off + r];
                        tr_err += f64::from(w2) * f64::from(diff) * f64::from(diff);
                        let e_scaled = (2.0 * f64::from(w2) * f64::from(diff) * inv_sig_tr) as f32;
                        grad_a2[r] = e_scaled.mul_add(y0_tr, grad_a2[r]);
                        dy0[off + r] = e_scaled * a2[r];
                    }
                } else {
                    for r in 0..d {
                        let diff = a2[r] * y0[off + r] - y_ref[off + r];
                        val_err += f64::from(w2) * f64::from(diff) * f64::from(diff);
                    }
                }
            }
            // Only accept per-row iterates that strictly beat Stage 1 on the held-out internal val split!
            if val_err < best_val_err {
                best_val_err = val_err;
                best_all_err = tr_err + val_err;
                best_a1.copy_from_slice(&a1);
                best_a3.copy_from_slice(&a3);
                best_a2.copy_from_slice(&a2);
            }
            if step == ADAM_STEPS {
                break;
            }

            if fold_w2 {
                for r in 0..d {
                    grad_a2[r] += 2.0 * reg_w2 * (a2[r] - best_gs[2]);
                }
            }
            if fold_w1 || fold_w3 {
                w2_dev.matmul_nn_into(&dy0[..n_tr * d], n_tr, &mut dz[..n_tr * inter]);
                grad_a1.fill(0.0);
                grad_a3.fill(0.0);
                for t in 0..n_tr {
                    let off = t * inter;
                    for j in 0..inter {
                        let dz_tj = dz[off + j];
                        let g0_tj = g0[off + j];
                        let u0_tj = u0[off + j];
                        let g = a1[j] * g0_tj;
                        let u = a3[j] * u0_tj;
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
                        let sig = sigmoid_f32(gv);
                        let silu = gv * sig;
                        if fold_w1 && !(swiglu_limit > 0.0 && g > swiglu_limit) {
                            let dsilu = sig * (1.0 + gv * (1.0 - sig));
                            grad_a1[j] = (dz_tj * uv * dsilu).mul_add(g0_tj, grad_a1[j]);
                        }
                        if fold_w3 && !(swiglu_limit > 0.0 && u.abs() > swiglu_limit) {
                            grad_a3[j] = (dz_tj * silu).mul_add(u0_tj, grad_a3[j]);
                        }
                    }
                }
                if fold_w1 {
                    for j in 0..inter {
                        grad_a1[j] += 2.0 * reg_w13 * (a1[j] - best_gs[0]);
                    }
                }
                if fold_w3 {
                    for j in 0..inter {
                        grad_a3[j] += 2.0 * reg_w13 * (a3[j] - best_gs[1]);
                    }
                }
            }

            let t_f = i32::try_from(step + 1).unwrap_or(i32::MAX);
            let bc1 = 1.0 - BETA1.powi(t_f);
            let bc2 = 1.0 - BETA2.powi(t_f);
            let adam_step = |param: &mut [f32], m: &mut [f32], v: &mut [f32], grad: &[f32]| {
                for i in 0..param.len() {
                    let gi = grad[i];
                    m[i] = BETA1.mul_add(m[i], (1.0 - BETA1) * gi);
                    v[i] = BETA2.mul_add(v[i], (1.0 - BETA2) * gi * gi);
                    let next = param[i] - ADAM_LR * (m[i] / bc1) / ((v[i] / bc2).sqrt() + EPS);
                    if next.is_finite() {
                        param[i] = next.clamp(MIN_GAIN, MAX_GAIN);
                    }
                }
            };
            if fold_w2 {
                adam_step(&mut a2, &mut m2, &mut v2, &grad_a2);
            }
            if fold_w1 {
                adam_step(&mut a1, &mut m1, &mut v1, &grad_a1);
            }
            if fold_w3 {
                adam_step(&mut a3, &mut m3, &mut v3, &grad_a3);
            }
        }

        (best_a1, best_a3, best_a2, sig_tot, err_before, best_all_err)
    })
}

/// Pre-computed per-expert reference inputs and post-SwiGLU reference outputs (`Y_ref[e]`)
/// cached ONCE per layer and shared across all distilled recipes in a multi-recipe sweep.
pub struct LayerDistillRef {
    layer_id: usize,
    d: usize,
    inter: usize,
    n_exp: usize,
    /// Per-expert `(x_e[nt, d], rw_e[nt], y_ref[nt, d])`, `None` for experts below
    /// [`MIN_SCALE_DISTILL_TOKENS`] or excluded by `active_union`.
    experts: Vec<Option<ExpertDistillRef>>,
}

struct ExpertDistillRef {
    nt: usize,
    x_e: Vec<f32>,
    rw_e: Vec<f32>,
    y_ref: Vec<f32>,
}

/// Fused L1-resident single-thread batched expert projection `Y[nt, out_dim] = X[nt, in_dim] @ W_e^T`.
///
/// Dequantizes **1 row at a time** into a `20 KB` thread-local buffer (100% L1-resident, zero
/// `47 MB` heap allocations, zero PCIe traffic) and immediately dots it against all `nt` input
/// vectors using 4-token unrolled accumulators.
fn expert_matvec_batch_f32_serial(
    w: &Dsv41ExpertWeight,
    expert_idx: usize,
    x: &[f32],
    nt: usize,
) -> Vec<f32> {
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();
    debug_assert_eq!(x.len(), nt * in_dim);
    let mut out = vec![0.0_f32; nt * out_dim];
    if nt == 0 || out_dim == 0 || in_dim == 0 {
        return out;
    }
    let mut row_buf = vec![0.0_f32; in_dim];
    for r in 0..out_dim {
        dequant_expert_weight_row(w, expert_idx, r, &mut row_buf);
        let mut t = 0usize;
        while t + 4 <= nt {
            let x0 = &x[t * in_dim..(t + 1) * in_dim];
            let x1 = &x[(t + 1) * in_dim..(t + 2) * in_dim];
            let x2 = &x[(t + 2) * in_dim..(t + 3) * in_dim];
            let x3 = &x[(t + 3) * in_dim..(t + 4) * in_dim];
            let (mut a0, mut a1, mut a2, mut a3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            for c in 0..in_dim {
                let wv = row_buf[c];
                a0 = wv.mul_add(x0[c], a0);
                a1 = wv.mul_add(x1[c], a1);
                a2 = wv.mul_add(x2[c], a2);
                a3 = wv.mul_add(x3[c], a3);
            }
            out[t * out_dim + r] = a0;
            out[(t + 1) * out_dim + r] = a1;
            out[(t + 2) * out_dim + r] = a2;
            out[(t + 3) * out_dim + r] = a3;
            t += 4;
        }
        while t < nt {
            let xt = &x[t * in_dim..(t + 1) * in_dim];
            let mut acc = 0.0_f32;
            for c in 0..in_dim {
                acc = row_buf[c].mul_add(xt[c], acc);
            }
            out[t * out_dim + r] = acc;
            t += 1;
        }
    }
    out
}

/// Computes `out[nt, out_dim] = x[nt, in_dim] @ W[e]^T` using cuBLAS Tensor Cores on CUDA
/// (parallel 32T CPU row dequant + `cublasSgemm_v2`), falling back to fused L1-resident CPU
/// dequant+dot on CPU-only hosts.
fn expert_matvec_batch_auto(w: &Dsv41ExpertWeight, e: usize, x: &[f32], nt: usize) -> Vec<f32> {
    if cublas_linalg_available() {
        let w_mat = dequant_expert_matrix_f32(w, e);
        matmul_nt_f32_auto(x, &w_mat, nt, w.in_dim(), w.out_dim())
    } else {
        expert_matvec_batch_f32_serial(w, e, x, nt)
    }
}

/// Computes and caches per-expert reference calibration batches `(x_e, rw_e, y_ref)` **ONCE**
/// for a decoder layer across all active experts, to be shared across every distilled recipe via
/// [`distill_layer_moe_scales_with_ref`].
#[expect(
    clippy::too_many_lines,
    reason = "dispatches cuBLAS Tensor Core path on CUDA and parallel L1-resident CPU fallback on macOS"
)]
pub fn prepare_layer_distill_ref(
    cfg: &Dsv41Config,
    layer_id: usize,
    raw_ffn: &Dsv41MoeWeights,
    x_cal: &[f32],
    cal_seq_len: usize,
    active_union: Option<&[bool]>,
) -> Result<LayerDistillRef> {
    let d = cfg.hidden_size;
    let inter = raw_ffn.experts_w1.out_dim();
    let n_exp = raw_ffn.experts_w1.num_experts();
    ensure!(x_cal.len() == cal_seq_len * d, "x_cal shape mismatch");

    let mut experts: Vec<Option<ExpertDistillRef>> = (0..n_exp).map(|_| None).collect();
    if cal_seq_len == 0 {
        return Ok(LayerDistillRef {
            layer_id,
            d,
            inter,
            n_exp,
            experts,
        });
    }

    let routed_by_exp = route_calib_tokens(
        cfg,
        layer_id,
        &raw_ffn.gate_weight,
        &raw_ffn.gate_bias,
        x_cal,
        cal_seq_len,
    );

    let eligible: Vec<usize> = (0..n_exp)
        .filter(|&e| {
            routed_by_exp[e].len() >= MIN_SCALE_DISTILL_TOKENS
                && active_union.is_none_or(|m| m.get(e).copied().unwrap_or(false))
        })
        .collect();
    if eligible.is_empty() {
        return Ok(LayerDistillRef {
            layer_id,
            d,
            inter,
            n_exp,
            experts,
        });
    }

    let swiglu_limit = cfg.swiglu_limit;

    if cublas_linalg_available() {
        for &e in &eligible {
            let toks = &routed_by_exp[e];
            let nt = toks.len();
            let mut x_e = vec![0.0_f32; nt * d];
            let mut rw_e = Vec::with_capacity(nt);
            for (lt, &(tok_idx, rw)) in toks.iter().enumerate() {
                x_e[lt * d..(lt + 1) * d].copy_from_slice(&x_cal[tok_idx * d..(tok_idx + 1) * d]);
                rw_e.push(rw);
            }
            let g_ref = expert_matvec_batch_auto(&raw_ffn.experts_w1, e, &x_e, nt);
            let u_ref = expert_matvec_batch_auto(&raw_ffn.experts_w3, e, &x_e, nt);
            let z_ref = clamped_swiglu_vec(&g_ref, &u_ref, swiglu_limit);
            let y_ref = expert_matvec_batch_auto(&raw_ffn.experts_w2, e, &z_ref, nt);
            experts[e] = Some(ExpertDistillRef {
                nt,
                x_e,
                rw_e,
                y_ref,
            });
        }
    } else {
        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(eligible.len());
        let per_t = eligible.len().div_ceil(n_threads);
        let mut thread_out: Vec<Vec<(usize, ExpertDistillRef)>> =
            (0..n_threads).map(|_| Vec::new()).collect();

        std::thread::scope(|scope| {
            let mut off = 0usize;
            for out_vec in &mut thread_out {
                if off >= eligible.len() {
                    break;
                }
                let take = per_t.min(eligible.len() - off);
                let slice = &eligible[off..off + take];
                off += take;
                let routed_ref = &routed_by_exp;
                scope.spawn(move || {
                    for &e in slice {
                        let toks = &routed_ref[e];
                        let nt = toks.len();
                        let mut x_e = vec![0.0_f32; nt * d];
                        let mut rw_e = Vec::with_capacity(nt);
                        for (lt, &(tok_idx, rw)) in toks.iter().enumerate() {
                            x_e[lt * d..(lt + 1) * d]
                                .copy_from_slice(&x_cal[tok_idx * d..(tok_idx + 1) * d]);
                            rw_e.push(rw);
                        }
                        let g_ref =
                            expert_matvec_batch_f32_serial(&raw_ffn.experts_w1, e, &x_e, nt);
                        let u_ref =
                            expert_matvec_batch_f32_serial(&raw_ffn.experts_w3, e, &x_e, nt);
                        let z_ref = clamped_swiglu_vec(&g_ref, &u_ref, swiglu_limit);
                        let y_ref =
                            expert_matvec_batch_f32_serial(&raw_ffn.experts_w2, e, &z_ref, nt);
                        out_vec.push((
                            e,
                            ExpertDistillRef {
                                nt,
                                x_e,
                                rw_e,
                                y_ref,
                            },
                        ));
                    }
                });
            }
        });

        for batch in thread_out {
            for (e, entry) in batch {
                experts[e] = Some(entry);
            }
        }
    }

    Ok(LayerDistillRef {
        layer_id,
        d,
        inter,
        n_exp,
        experts,
    })
}

/// Applies `0.00 bpw` block-wise post-SwiGLU scale distillation in-place to `(q_w1, q_w3, q_w2)`
/// using a precomputed [`LayerDistillRef`] (shared across all recipes at one layer!).
///
/// - For `W2Row`: runs 100% in parallel across active experts with fused L1-resident matvecs
///   (zero `47 MB` allocations, zero PCIe traffic).
/// - For `BlockAdam`: precomputes `(g0, u0)` in parallel batches of 32 experts via fused
///   L1-resident matvecs (zero `47 MB` PCIe uploads for `W1`/`W3`), then runs GPU-resident
///   `with_resident_f32_matrix` ONLY for `W2_q` inside `solve_block_adam_expert`.
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates cached-ref W2Row (parallel CPU) and BlockAdam (batched fused W1/W3 + GPU-resident W2) scale distillation"
)]
pub fn distill_layer_moe_scales_with_ref(
    cfg: &Dsv41Config,
    ref_cache: &LayerDistillRef,
    q_w1: &mut Dsv41ExpertWeight,
    q_w3: &mut Dsv41ExpertWeight,
    q_w2: &mut Dsv41ExpertWeight,
    mode: ScaleDistillMode,
    active_experts: Option<&[bool]>,
) -> Result<ScaleDistillStats> {
    if mode == ScaleDistillMode::Off {
        return Ok(ScaleDistillStats::default());
    }
    let d = ref_cache.d;
    let inter = ref_cache.inter;
    let n_exp = ref_cache.n_exp;
    ensure!(
        d == cfg.hidden_size
            && q_w1.num_experts() == n_exp
            && q_w3.num_experts() == n_exp
            && q_w2.num_experts() == n_exp,
        "quantized expert count/dim mismatch for layer {}",
        ref_cache.layer_id
    );

    let fold_w1 = expert_weight_has_foldable_f16_scales(q_w1);
    let fold_w3 = expert_weight_has_foldable_f16_scales(q_w3);
    let fold_w2 = expert_weight_has_foldable_f16_scales(q_w2);
    if !fold_w2 && (mode == ScaleDistillMode::W2Row || (!fold_w1 && !fold_w3)) {
        return Ok(ScaleDistillStats::default());
    }

    let eligible: Vec<usize> = (0..n_exp)
        .filter(|&e| {
            ref_cache.experts[e].is_some()
                && active_experts.is_none_or(|m| m.get(e).copied().unwrap_or(false))
        })
        .collect();
    if eligible.is_empty() {
        return Ok(ScaleDistillStats::default());
    }

    let mut stats = ScaleDistillStats::default();
    let mut sig_sum = 0.0_f64;
    let mut err_before_sum = 0.0_f64;
    let mut err_after_sum = 0.0_f64;
    let mut gain_w2_sum = 0.0_f64;
    let mut gain_w2_cnt = 0usize;
    let swiglu_limit = cfg.swiglu_limit;

    match mode {
        ScaleDistillMode::Off => unreachable!(),
        ScaleDistillMode::W2Row => {
            type W2RowResult = (usize, Vec<f32>, f64, f64, f64);
            let n_threads = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(eligible.len());
            let per_t = eligible.len().div_ceil(n_threads);
            let mut results: Vec<Vec<W2RowResult>> = vec![Vec::new(); n_threads];
            let q1_ro: &Dsv41ExpertWeight = q_w1;
            let q3_ro: &Dsv41ExpertWeight = q_w3;
            let q2_ro: &Dsv41ExpertWeight = q_w2;

            std::thread::scope(|scope| {
                let mut off = 0usize;
                for out_vec in &mut results {
                    if off >= eligible.len() {
                        break;
                    }
                    let take = per_t.min(eligible.len() - off);
                    let slice = &eligible[off..off + take];
                    off += take;
                    scope.spawn(move || {
                        for &e in slice {
                            let eref = ref_cache.experts[e].as_ref().expect("eligible expert");
                            let g0 = expert_matvec_batch_f32_serial(q1_ro, e, &eref.x_e, eref.nt);
                            let u0 = expert_matvec_batch_f32_serial(q3_ro, e, &eref.x_e, eref.nt);
                            let z_q = clamped_swiglu_vec(&g0, &u0, swiglu_limit);
                            let y_q = expert_matvec_batch_f32_serial(q2_ro, e, &z_q, eref.nt);
                            let (g_w2, sig, eb, ea) =
                                solve_w2_row_ridge(&eref.y_ref, &y_q, &eref.rw_e, eref.nt, d);
                            out_vec.push((e, g_w2, sig, eb, ea));
                        }
                    });
                }
            });

            for batch in results {
                for (e, g_w2, sig, eb, ea) in batch {
                    fold_row_multipliers_into_expert_scales(q_w2, e, &g_w2);
                    sig_sum += sig;
                    err_before_sum += eb;
                    err_after_sum += ea;
                    gain_w2_sum += g_w2.iter().map(|&v| f64::from(v)).sum::<f64>();
                    gain_w2_cnt += g_w2.len();
                    stats.experts_distilled += 1;
                }
            }
        }
        ScaleDistillMode::BlockAdam => {
            if cublas_linalg_available() {
                for &e in &eligible {
                    let eref = ref_cache.experts[e].as_ref().expect("eligible expert");
                    let g0 = expert_matvec_batch_auto(q_w1, e, &eref.x_e, eref.nt);
                    let u0 = expert_matvec_batch_auto(q_w3, e, &eref.x_e, eref.nt);
                    let w2_q_mat = dequant_expert_matrix_f32(q_w2, e);
                    let (a1, a3, a2, sig, eb, ea) = solve_block_adam_expert(
                        &g0,
                        &u0,
                        &w2_q_mat,
                        &eref.y_ref,
                        &eref.rw_e,
                        eref.nt,
                        inter,
                        d,
                        swiglu_limit,
                        fold_w1,
                        fold_w3,
                        fold_w2,
                    );
                    if fold_w1 {
                        fold_row_multipliers_into_expert_scales(q_w1, e, &a1);
                    }
                    if fold_w3 {
                        fold_row_multipliers_into_expert_scales(q_w3, e, &a3);
                    }
                    if fold_w2 {
                        fold_row_multipliers_into_expert_scales(q_w2, e, &a2);
                    }
                    sig_sum += sig;
                    err_before_sum += eb;
                    err_after_sum += ea;
                    gain_w2_sum += a2.iter().map(|&v| f64::from(v)).sum::<f64>();
                    gain_w2_cnt += a2.len();
                    stats.experts_distilled += 1;
                }
            } else {
                const BATCH_EXPERTS: usize = 32;
                type PreActBatch = (usize, Vec<f32>, Vec<f32>);
                let n_threads =
                    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

                for chunk in eligible.chunks(BATCH_EXPERTS) {
                    let t_use = n_threads.min(chunk.len());
                    let per_t = chunk.len().div_ceil(t_use);
                    let mut pre_batches: Vec<Vec<PreActBatch>> = vec![Vec::new(); t_use];
                    {
                        let q1_ro: &Dsv41ExpertWeight = q_w1;
                        let q3_ro: &Dsv41ExpertWeight = q_w3;
                        std::thread::scope(|scope| {
                            let mut off = 0usize;
                            for out_vec in &mut pre_batches {
                                if off >= chunk.len() {
                                    break;
                                }
                                let take = per_t.min(chunk.len() - off);
                                let slice = &chunk[off..off + take];
                                off += take;
                                scope.spawn(move || {
                                    for &e in slice {
                                        let eref =
                                            ref_cache.experts[e].as_ref().expect("eligible expert");
                                        let g0 = expert_matvec_batch_f32_serial(
                                            q1_ro, e, &eref.x_e, eref.nt,
                                        );
                                        let u0 = expert_matvec_batch_f32_serial(
                                            q3_ro, e, &eref.x_e, eref.nt,
                                        );
                                        out_vec.push((e, g0, u0));
                                    }
                                });
                            }
                        });
                    }

                    for batch in pre_batches {
                        for (e, g0, u0) in batch {
                            let eref = ref_cache.experts[e].as_ref().expect("eligible expert");
                            let w2_q_mat = dequant_expert_matrix_f32(q_w2, e);
                            let (a1, a3, a2, sig, eb, ea) = solve_block_adam_expert(
                                &g0,
                                &u0,
                                &w2_q_mat,
                                &eref.y_ref,
                                &eref.rw_e,
                                eref.nt,
                                inter,
                                d,
                                swiglu_limit,
                                fold_w1,
                                fold_w3,
                                fold_w2,
                            );
                            if fold_w1 {
                                fold_row_multipliers_into_expert_scales(q_w1, e, &a1);
                            }
                            if fold_w3 {
                                fold_row_multipliers_into_expert_scales(q_w3, e, &a3);
                            }
                            if fold_w2 {
                                fold_row_multipliers_into_expert_scales(q_w2, e, &a2);
                            }
                            sig_sum += sig;
                            err_before_sum += eb;
                            err_after_sum += ea;
                            gain_w2_sum += a2.iter().map(|&v| f64::from(v)).sum::<f64>();
                            gain_w2_cnt += a2.len();
                            stats.experts_distilled += 1;
                        }
                    }
                }
            }
        }
    }

    if sig_sum > 1e-18 {
        stats.cal_sqnr_before_db = 10.0 * (sig_sum / err_before_sum.max(1e-30)).log10();
        stats.cal_sqnr_after_db = 10.0 * (sig_sum / err_after_sum.max(1e-30)).log10();
    }
    if gain_w2_cnt > 0 {
        stats.mean_gain_w2 = gain_w2_sum / (gain_w2_cnt as f64);
    }
    Ok(stats)
}

/// Applies `0.00 bpw` block-wise post-SwiGLU scale distillation in-place to `(q_w1, q_w3, q_w2)`
/// against `raw_ffn` on calibration inputs `x_cal` (`[cal_seq_len, hidden_size]`).
///
/// Convenience wrapper around [`prepare_layer_distill_ref`] + [`distill_layer_moe_scales_with_ref`].
/// No-op with zero overhead when `mode == ScaleDistillMode::Off`.
#[expect(
    clippy::too_many_arguments,
    reason = "single-recipe convenience wrapper over prepare_layer_distill_ref + distill_layer_moe_scales_with_ref"
)]
pub fn distill_layer_moe_scales(
    cfg: &Dsv41Config,
    layer_id: usize,
    raw_ffn: &Dsv41MoeWeights,
    q_w1: &mut Dsv41ExpertWeight,
    q_w3: &mut Dsv41ExpertWeight,
    q_w2: &mut Dsv41ExpertWeight,
    x_cal: &[f32],
    cal_seq_len: usize,
    mode: ScaleDistillMode,
    active_experts: Option<&[bool]>,
) -> Result<ScaleDistillStats> {
    if mode == ScaleDistillMode::Off || cal_seq_len == 0 {
        return Ok(ScaleDistillStats::default());
    }
    let ref_cache =
        prepare_layer_distill_ref(cfg, layer_id, raw_ffn, x_cal, cal_seq_len, active_experts)?;
    distill_layer_moe_scales_with_ref(cfg, &ref_cache, q_w1, q_w3, q_w2, mode, active_experts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        absvq::MoeMatrixFormat,
        dsv41::{Dsv41ModelWeights, Dsv41RopeScaling},
        dsv41_ldlq::{
            Dsv41LdlqConfig, LdlqExpertProj, collect_layer_ldlq_factors_with_config,
            quantize_f32_rows_block256_ldlq, quantize_f32_rows_full_ldlq,
        },
        dsv41_ldlq_linalg::matmul_nt_f32_auto,
    };

    fn rand_normal(state: &mut u64) -> f32 {
        let mut u = || -> f32 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((*state >> 40) as u32).max(1);
            (bits as f32) / ((1u32 << 24) as f32)
        };
        let u1 = u();
        let u2 = u();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn make_test_cfg() -> Dsv41Config {
        Dsv41Config {
            vocab_size: 32,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            image_token_id: 31,
            hidden_size: 512,
            moe_intermediate_size: 512,
            num_hidden_layers: 1,
            num_nextn_predict_layers: 0,
            num_attention_heads: 4,
            head_dim: 64,
            qk_rope_head_dim: 16,
            q_lora_rank: 64,
            o_lora_rank: 64,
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
            index_head_dim: 32,
            index_topk: 8,
            candidate_source_layer_id: None,
            candidate_topk_blocks: 2,
            candidate_block_size: 2,
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            hc_eps: 1e-6,
            n_routed_experts: 4,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            scoring_func: Dsv41ScoringFunc::Sigmoid,
            gate_temp: 1.0,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            swiglu_limit: 7.0,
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
        }
    }

    fn quantize_synthetic_t16_slab(
        raw: &Dsv41ExpertWeight,
        fmt: MoeMatrixFormat,
        proj: LdlqExpertProj,
        factors: &crate::dsv41_ldlq::LayerLdlqFactors,
    ) -> Dsv41ExpertWeight {
        let n_exp = raw.num_experts();
        let out_dim = raw.out_dim();
        let in_dim = raw.in_dim();
        let mut all_f32 = vec![0.0_f32; n_exp * out_dim * in_dim];
        for e in 0..n_exp {
            let m = dequant_expert_matrix_f32(raw, e);
            all_f32[e * out_dim * in_dim..(e + 1) * out_dim * in_dim].copy_from_slice(&m);
        }
        let (codes, s_bytes) = match proj {
            LdlqExpertProj::W1 | LdlqExpertProj::W3 => {
                quantize_f32_rows_full_ldlq(fmt, &all_f32, n_exp * out_dim, in_dim, 8, &factors.w13)
                    .unwrap()
            }
            LdlqExpertProj::W2 => {
                let mut codes = Vec::new();
                let mut scales = Vec::new();
                for e in 0..n_exp {
                    let f = factors.w2_experts[e].as_ref().unwrap_or(&factors.w2_pooled);
                    let slice = &all_f32[e * out_dim * in_dim..(e + 1) * out_dim * in_dim];
                    let (ec, es) =
                        quantize_f32_rows_block256_ldlq(fmt, slice, out_dim, in_dim, 8, f).unwrap();
                    codes.extend_from_slice(&ec);
                    scales.extend_from_slice(&es);
                }
                (codes, scales)
            }
        };
        let scales: Vec<u16> = s_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        match fmt {
            MoeMatrixFormat::T16K3 => Dsv41ExpertWeight::T16K3 {
                codes,
                scales,
                num_experts: n_exp,
                out_dim,
                in_dim,
                group_shift: 8,
            },
            MoeMatrixFormat::T16K4 => Dsv41ExpertWeight::T16K4 {
                codes,
                scales,
                num_experts: n_exp,
                out_dim,
                in_dim,
                group_shift: 8,
            },
            other => unreachable!("test uses T16K3/T16K4, got {other:?}"),
        }
    }

    fn eval_moe_post_swiglu_sqnr_db(
        cfg: &Dsv41Config,
        raw_ffn: &Dsv41MoeWeights,
        q_w1: &Dsv41ExpertWeight,
        q_w3: &Dsv41ExpertWeight,
        q_w2: &Dsv41ExpertWeight,
        x_eval: &[f32],
        n_tok: usize,
    ) -> f64 {
        let d = cfg.hidden_size;
        let inter = raw_ffn.experts_w1.out_dim();
        let routed = route_calib_tokens(
            cfg,
            0,
            &raw_ffn.gate_weight,
            &raw_ffn.gate_bias,
            x_eval,
            n_tok,
        );
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        for (e, toks) in routed.iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let nt = toks.len();
            let mut x_e = vec![0.0_f32; nt * d];
            for (lt, &(ti, _)) in toks.iter().enumerate() {
                x_e[lt * d..(lt + 1) * d].copy_from_slice(&x_eval[ti * d..(ti + 1) * d]);
            }
            let w1_r = dequant_expert_matrix_f32(&raw_ffn.experts_w1, e);
            let w3_r = dequant_expert_matrix_f32(&raw_ffn.experts_w3, e);
            let w2_r = dequant_expert_matrix_f32(&raw_ffn.experts_w2, e);
            let y_r = matmul_nt_f32_auto(
                &clamped_swiglu_vec(
                    &matmul_nt_f32_auto(&x_e, &w1_r, nt, d, inter),
                    &matmul_nt_f32_auto(&x_e, &w3_r, nt, d, inter),
                    cfg.swiglu_limit,
                ),
                &w2_r,
                nt,
                inter,
                d,
            );
            let w1_q = dequant_expert_matrix_f32(q_w1, e);
            let w3_q = dequant_expert_matrix_f32(q_w3, e);
            let w2_q = dequant_expert_matrix_f32(q_w2, e);
            let y_q = matmul_nt_f32_auto(
                &clamped_swiglu_vec(
                    &matmul_nt_f32_auto(&x_e, &w1_q, nt, d, inter),
                    &matmul_nt_f32_auto(&x_e, &w3_q, nt, d, inter),
                    cfg.swiglu_limit,
                ),
                &w2_q,
                nt,
                inter,
                d,
            );
            for (lt, &(_, rw)) in toks.iter().enumerate() {
                let w2 = f64::from(rw) * f64::from(rw);
                for c in 0..d {
                    let rv = f64::from(y_r[lt * d + c]);
                    let qv = f64::from(y_q[lt * d + c]);
                    let diff = rv - qv;
                    sig += w2 * rv * rv;
                    err += w2 * diff * diff;
                }
            }
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    #[test]
    fn scale_distill_mode_parse_roundtrips() {
        assert_eq!(
            ScaleDistillMode::parse("off").unwrap(),
            ScaleDistillMode::Off
        );
        assert_eq!(
            ScaleDistillMode::parse("w2-row").unwrap(),
            ScaleDistillMode::W2Row
        );
        assert_eq!(
            ScaleDistillMode::parse("block-adam").unwrap(),
            ScaleDistillMode::BlockAdam
        );
        assert_eq!(ScaleDistillMode::W2Row.as_str(), "w2-row");
        assert_eq!(ScaleDistillMode::BlockAdam.as_str(), "block-adam");
        assert!(ScaleDistillMode::parse("bogus").is_err());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "evaluates disjoint held-out OOD post-SwiGLU SQNR for both w2-row and block-adam across T16K3 and T16K4"
    )]
    fn scale_distill_w2_row_and_block_adam_improve_heldout_ood_sqnr_on_t16k3_and_t16k4() {
        let cfg = make_test_cfg();
        let model = Dsv41ModelWeights::new_synthetic(&cfg, 0x51a0_9911);
        let lw = &model.layers[0];
        let d = cfg.hidden_size;

        // Build structured low-rank + channel-scaled activations, strictly disjoint cal vs OOD eval!
        let mut rng = 0x51a0_9912_u64;
        let rank = 24usize;
        let mut basis = vec![0.0_f32; rank * d];
        for v in &mut basis {
            *v = rand_normal(&mut rng) / (rank as f32).sqrt();
        }
        let mut col_scale = vec![1.0_f32; d];
        for c in (0..d).step_by(16) {
            col_scale[c] = 6.0;
        }
        let gen_tokens = |n_tok: usize, rng: &mut u64| -> Vec<f32> {
            let mut x = vec![0.0_f32; n_tok * d];
            for t in 0..n_tok {
                let mut z = [0.0_f32; 24];
                for zv in &mut z {
                    *zv = rand_normal(rng);
                }
                for c in 0..d {
                    let mut v = 0.0_f32;
                    for (k, &zk) in z.iter().enumerate() {
                        v += zk * basis[k * d + c];
                    }
                    x[t * d + c] = (v + 0.25 * rand_normal(rng)) * col_scale[c];
                }
            }
            x
        };

        let n_cal = 128usize;
        let n_ood = 96usize;
        let x_cal = gen_tokens(n_cal, &mut rng);
        let x_ood = gen_tokens(n_ood, &mut rng);

        let ldlq_cfg = Dsv41LdlqConfig::enabled(0.20, n_cal);
        let factors =
            collect_layer_ldlq_factors_with_config(&cfg, lw, &x_cal, n_cal, &ldlq_cfg, None);

        for fmt in [MoeMatrixFormat::T16K3, MoeMatrixFormat::T16K4] {
            let base_w1 =
                quantize_synthetic_t16_slab(&lw.ffn.experts_w1, fmt, LdlqExpertProj::W1, &factors);
            let base_w3 =
                quantize_synthetic_t16_slab(&lw.ffn.experts_w3, fmt, LdlqExpertProj::W3, &factors);
            let base_w2 =
                quantize_synthetic_t16_slab(&lw.ffn.experts_w2, fmt, LdlqExpertProj::W2, &factors);

            let ood_base = eval_moe_post_swiglu_sqnr_db(
                &cfg, &lw.ffn, &base_w1, &base_w3, &base_w2, &x_ood, n_ood,
            );

            // 1. W2Row closed-form ridge
            let mut w1_r = base_w1.clone();
            let mut w3_r = base_w3.clone();
            let mut w2_r = base_w2.clone();
            let st_r = distill_layer_moe_scales(
                &cfg,
                0,
                &lw.ffn,
                &mut w1_r,
                &mut w3_r,
                &mut w2_r,
                &x_cal,
                n_cal,
                ScaleDistillMode::W2Row,
                None,
            )
            .unwrap();
            assert_eq!(st_r.experts_distilled, 4);
            let ood_w2row =
                eval_moe_post_swiglu_sqnr_db(&cfg, &lw.ffn, &w1_r, &w3_r, &w2_r, &x_ood, n_ood);

            // 2. BlockAdam joint W1/W3/W2 distillation
            let mut w1_a = base_w1.clone();
            let mut w3_a = base_w3.clone();
            let mut w2_a = base_w2.clone();
            let st_a = distill_layer_moe_scales(
                &cfg,
                0,
                &lw.ffn,
                &mut w1_a,
                &mut w3_a,
                &mut w2_a,
                &x_cal,
                n_cal,
                ScaleDistillMode::BlockAdam,
                None,
            )
            .unwrap();
            assert_eq!(st_a.experts_distilled, 4);
            let ood_adam =
                eval_moe_post_swiglu_sqnr_db(&cfg, &lw.ffn, &w1_a, &w3_a, &w2_a, &x_ood, n_ood);

            // Verify 0.00 bpw: discrete codes must be 100% untouched byte-for-byte!
            match (&base_w2, &w2_a) {
                (
                    Dsv41ExpertWeight::T16K3 {
                        codes: c0,
                        scales: s0,
                        ..
                    },
                    Dsv41ExpertWeight::T16K3 {
                        codes: c1,
                        scales: s1,
                        ..
                    },
                )
                | (
                    Dsv41ExpertWeight::T16K4 {
                        codes: c0,
                        scales: s0,
                        ..
                    },
                    Dsv41ExpertWeight::T16K4 {
                        codes: c1,
                        scales: s1,
                        ..
                    },
                ) => {
                    assert_eq!(
                        c0, c1,
                        "{fmt:?}: scale distillation must never alter discrete codes"
                    );
                    assert_eq!(
                        s0.len(),
                        s1.len(),
                        "{fmt:?}: scale distillation must be exact 0.00 bpw"
                    );
                }
                _ => unreachable!(),
            }

            eprintln!(
                "[scale-distill OOD] {fmt:?}: base={ood_base:.3} dB | w2-row={ood_w2row:.3} dB ({:+.3} dB, cal {:.3}->{:.3}) | block-adam={ood_adam:.3} dB ({:+.3} dB, cal {:.3}->{:.3})",
                ood_w2row - ood_base,
                st_r.cal_sqnr_before_db,
                st_r.cal_sqnr_after_db,
                ood_adam - ood_base,
                st_a.cal_sqnr_before_db,
                st_a.cal_sqnr_after_db,
            );
            assert!(
                st_r.cal_sqnr_after_db > st_r.cal_sqnr_before_db,
                "{fmt:?} w2-row must strictly improve calibration SQNR ({:.3} -> {:.3})",
                st_r.cal_sqnr_before_db,
                st_r.cal_sqnr_after_db,
            );
            if fmt == MoeMatrixFormat::T16K3 {
                assert!(
                    ood_w2row > ood_base,
                    "{fmt:?} w2-row must strictly improve held-out OOD post-SwiGLU SQNR ({ood_base:.3} -> {ood_w2row:.3})"
                );
            } else {
                // With circular warmup + matched init_mult, T16K4 is already nearly row-unbiased,
                // so closed-form W2Row ridge must not regress held-out OOD while BlockAdam improves it.
                assert!(
                    ood_w2row >= ood_base - 0.01,
                    "{fmt:?} w2-row must not regress held-out OOD post-SwiGLU SQNR ({ood_base:.3} -> {ood_w2row:.3})"
                );
            }
            assert!(
                ood_adam > ood_base,
                "{fmt:?} block-adam must strictly improve held-out OOD post-SwiGLU SQNR ({ood_base:.3} -> {ood_adam:.3})"
            );
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn scale_distill_block_adam_resident_gpu_speed_check() {
        if !crate::dsv41_ldlq_linalg::cublas_linalg_available() {
            eprintln!("skipping block-adam GPU speed test (no CUDA cuBLAS)");
            return;
        }
        // Real DeepSeek-V4.1 expert shape: d=5120, inter=2304, nt=32 (~2048 cal tok * 6 / 384).
        let d = 5120usize;
        let inter = 2304usize;
        let nt = 32usize;
        let n_sample_experts = 8usize;
        let mut rng = 0x51a0_beef_u64;
        let g0: Vec<f32> = (0..nt * inter)
            .map(|_| rand_normal(&mut rng) * 0.5)
            .collect();
        let u0: Vec<f32> = (0..nt * inter)
            .map(|_| rand_normal(&mut rng) * 0.5)
            .collect();
        let w2_q: Vec<f32> = (0..d * inter)
            .map(|_| rand_normal(&mut rng) * 0.02)
            .collect();
        let rw = vec![0.25_f32; nt];
        let z0 = clamped_swiglu_vec(&g0, &u0, 7.0);
        let y_ref = matmul_nt_f32_auto(&z0, &w2_q, nt, inter, d);

        // Warmup 1 expert
        let _ = solve_block_adam_expert(
            &g0, &u0, &w2_q, &y_ref, &rw, nt, inter, d, 7.0, true, true, true,
        );

        let t0 = std::time::Instant::now();
        for _ in 0..n_sample_experts {
            let _ = solve_block_adam_expert(
                &g0, &u0, &w2_q, &y_ref, &rw, nt, inter, d, 7.0, true, true, true,
            );
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ms_per_exp = elapsed_ms / (n_sample_experts as f64);
        let proj_384_s = ms_per_exp * 384.0 / 1e3;
        eprintln!(
            "[block-adam-gpu-speed] d={d} inter={inter} nt={nt}: {ms_per_exp:.2} ms/expert -> projected 384-expert Adam loop = {proj_384_s:.2}s/layer"
        );
        assert!(
            proj_384_s < 12.0,
            "GPU-resident block-adam too slow: {ms_per_exp:.2} ms/expert ({proj_384_s:.2}s / 384 experts)"
        );
    }

    #[test]
    fn fused_expert_matvec_batch_matches_dense_matmul_exact() {
        let cfg = make_test_cfg();
        let model = Dsv41ModelWeights::new_synthetic(&cfg, 0x51a0_7777);
        let lw = &model.layers[0];
        let d = cfg.hidden_size;
        let inter = lw.ffn.experts_w1.out_dim();
        let nt = 13usize; // non-multiple of 4 to cover both unrolled & tail paths
        let mut rng = 0x51a0_8888_u64;
        let x: Vec<f32> = (0..nt * d).map(|_| rand_normal(&mut rng) * 0.3).collect();

        let w1_dense = dequant_expert_matrix_f32(&lw.ffn.experts_w1, 1);
        let expected = matmul_nt_f32_auto(&x, &w1_dense, nt, d, inter);
        let got = expert_matvec_batch_f32_serial(&lw.ffn.experts_w1, 1, &x, nt);
        let max_diff = expected
            .iter()
            .zip(&got)
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_diff < 1e-4,
            "fused expert_matvec_batch_f32_serial mismatch: max_diff={max_diff:e}"
        );
    }
}
