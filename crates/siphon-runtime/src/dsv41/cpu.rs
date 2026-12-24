//! Exact FP32/BF16 CPU reference engine for DeepSeek-V4.1-Flash supporting single-node full
//! execution, arbitrary pipeline stage ranges (`stage_start..stage_end`), Engram, SWA + `r=2`/`r=1`
//! Compressor + two-level Indexer, mHC Sinkhorn-Knopp, MoE, DFly-2 target KV/index sharing,
//! DFlash-2 tap capture, and 100% lossless speculative cache rollback.

use std::{collections::BTreeMap, f32::consts::PI, sync::Arc};

use anyhow::{Result, ensure};

use crate::{
    dsv41::{
        Dsv41Config, Dsv41ScoringFunc,
        dfly2::Dfly2TargetLayerContext,
        weights::{
            Dsv41AttentionWeights, Dsv41HcWeights, Dsv41LinearWeight, Dsv41ModelWeights,
            Dsv41MoeWeights,
        },
    },
    engram::NgramHashState,
    nvme_sparse_kv::NvmeSparseKvPool,
};

// ---------------------------------------------------------------------------
// Core Mathematical Primitives (Shared by Backbone, DSpark, and DFly-2)
// ---------------------------------------------------------------------------

#[inline]
#[must_use]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
#[must_use]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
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

/// Exact RMSNorm in FP32 matching `model.py::RMSNorm`.
pub fn rms_norm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let mut ss = 0.0f32;
    for &v in x {
        ss = v.mul_add(v, ss);
    }
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for ((dst, &xv), &wv) in out.iter_mut().zip(x).zip(weight) {
        *dst = xv * inv * wv;
    }
}

/// Exact Sinkhorn-Knopp mHC split matching `kernel.py::hc_split_sinkhorn_kernel` and
/// `dsv41_mhc.py::hc_split_sinkhorn`:
/// - Iter 0: row-softmax (`dim=-1`) + `eps`, then column-norm (`dim=-2`).
/// - Iters `1..iters`: row-norm (`dim=-1`) then column-norm (`dim=-2`).
///
/// Returns `(pre[hc_mult], post[hc_mult], comb[hc_mult * hc_mult])` in row-major `[j, k]`.
#[must_use]
pub fn hc_split_sinkhorn(
    mixes: &[f32],
    scale: &[f32; 3],
    base: &[f32],
    hc_mult: usize,
    iters: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut pre = vec![0.0f32; hc_mult];
    let mut post = vec![0.0f32; hc_mult];
    let mut comb = vec![0.0f32; hc_mult * hc_mult];

    for j in 0..hc_mult {
        pre[j] = sigmoid_f32(mixes[j] * scale[0] + base[j]) + eps;
        post[j] = 2.0 * sigmoid_f32(mixes[hc_mult + j] * scale[1] + base[hc_mult + j]);
    }
    let c_off = 2 * hc_mult;
    for j in 0..hc_mult {
        let mut row_max = f32::NEG_INFINITY;
        for k in 0..hc_mult {
            let v = mixes[c_off + j * hc_mult + k] * scale[2] + base[c_off + j * hc_mult + k];
            comb[j * hc_mult + k] = v;
            row_max = row_max.max(v);
        }
        let mut row_sum = 0.0f32;
        for k in 0..hc_mult {
            let e = (comb[j * hc_mult + k] - row_max).exp();
            comb[j * hc_mult + k] = e;
            row_sum += e;
        }
        for k in 0..hc_mult {
            comb[j * hc_mult + k] = comb[j * hc_mult + k] / row_sum + eps;
        }
    }

    // First column normalization (iter 0).
    for k in 0..hc_mult {
        let mut col_sum = 0.0f32;
        for j in 0..hc_mult {
            col_sum += comb[j * hc_mult + k];
        }
        let denom = col_sum + eps;
        for j in 0..hc_mult {
            comb[j * hc_mult + k] /= denom;
        }
    }

    // Remaining iterations: row norm then column norm.
    for _ in 1..iters {
        for j in 0..hc_mult {
            let mut row_sum = 0.0f32;
            for k in 0..hc_mult {
                row_sum += comb[j * hc_mult + k];
            }
            let denom = row_sum + eps;
            for k in 0..hc_mult {
                comb[j * hc_mult + k] /= denom;
            }
        }
        for k in 0..hc_mult {
            let mut col_sum = 0.0f32;
            for j in 0..hc_mult {
                col_sum += comb[j * hc_mult + k];
            }
            let denom = col_sum + eps;
            for j in 0..hc_mult {
                comb[j * hc_mult + k] /= denom;
            }
        }
    }

    (pre, post, comb)
}

/// Computes `(pre, post, comb)` from flattened stream `h: [hc_mult * dim]`.
#[must_use]
pub fn hc_mixes(
    h: &[f32],
    hc_mult: usize,
    hc_w: &Dsv41HcWeights,
    iters: usize,
    hc_eps: f32,
    norm_eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let hc_dim = h.len();
    let mix_hc = (2 + hc_mult) * hc_mult;
    let mut ss = 0.0f32;
    for &v in h {
        ss = v.mul_add(v, ss);
    }
    let rsqrt = 1.0 / (ss / (hc_dim as f32) + norm_eps).sqrt();
    let mut mixes = vec![0.0f32; mix_hc];
    for r in 0..mix_hc {
        let row = &hc_w.fn_w[r * hc_dim..(r + 1) * hc_dim];
        let mut acc = 0.0f32;
        for (&w, &xv) in row.iter().zip(h) {
            acc = w.mul_add(xv, acc);
        }
        mixes[r] = acc * rsqrt;
    }
    hc_split_sinkhorn(&mixes, &hc_w.scale, &hc_w.base, hc_mult, iters, hc_eps)
}

/// Collapses `hc_mult` copies `h: [hc_mult * dim]` via `pre_mix: [hc_mult]` -> `out: [dim]`.
pub fn hc_pre(h: &[f32], pre_mix: &[f32], hc_mult: usize, dim: usize, out: &mut [f32]) {
    out.fill(0.0);
    for (j, &w) in pre_mix.iter().enumerate().take(hc_mult) {
        let src = &h[j * dim..(j + 1) * dim];
        for (dst, &hv) in out.iter_mut().zip(src) {
            *dst = w.mul_add(hv, *dst);
        }
    }
}

/// Expands sublayer output `x: [dim]` into `hc_mult` copies and mixes `residual: [hc_mult * dim]`
/// through column `k` of `comb[j, k]`: `out[k, d] = post[k] * x[d] + sum_j comb[j, k] * residual[j, d]`.
pub fn hc_post(
    x: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
    hc_mult: usize,
    dim: usize,
    out: &mut [f32],
) {
    for k in 0..hc_mult {
        let dst = &mut out[k * dim..(k + 1) * dim];
        let pk = post[k];
        for (d_slot, &xv) in dst.iter_mut().zip(x) {
            *d_slot = pk * xv;
        }
        for j in 0..hc_mult {
            let c = comb[j * hc_mult + k];
            let res_j = &residual[j * dim..(j + 1) * dim];
            for (d_slot, &rv) in dst.iter_mut().zip(res_j) {
                *d_slot = c.mul_add(rv, *d_slot);
            }
        }
    }
}

/// Computes YaRN (when `original_seq_len > 0`) or plain rotary inverse frequencies of length `rope_dim / 2`.
#[must_use]
pub fn precompute_rope_inv_freq(
    rope_dim: usize,
    base: f32,
    original_seq_len: usize,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f32 / (rope_dim as f32);
        freqs.push(1.0 / base.powf(exp));
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            (rope_dim as f32) * ((original_seq_len as f32) / (rotations * 2.0 * PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((rope_dim - 1) as f32);
        let denom = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low) / denom).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + *f * smooth;
        }
    }
    freqs
}

/// Rotates the trailing `2 * inv_freq.len()` channels of `vec` in-place using interleaved pairs.
/// Setting `inverse = true` applies the conjugate rotation (`sin -> -sin`).
pub fn apply_rope_inplace(vec: &mut [f32], inv_freq: &[f32], pos: usize, inverse: bool) {
    let rope_dim = inv_freq.len() * 2;
    let start = vec.len() - rope_dim;
    let tail = &mut vec[start..];
    let pos_f = pos as f32;
    for (i, &freq) in inv_freq.iter().enumerate() {
        let angle = pos_f * freq;
        let cos = angle.cos();
        let sin = if inverse { -angle.sin() } else { angle.sin() };
        let r = tail[2 * i];
        let im = tail[2 * i + 1];
        tail[2 * i] = r * cos - im * sin;
        tail[2 * i + 1] = r * sin + im * cos;
    }
}

/// Level-1 candidate block selection matching `model.py::select_candidate_blocks`.
/// Always pins the block containing the newest compressed position `(compress_len - 1) / block_size`.
#[must_use]
pub fn select_candidate_blocks(
    scores: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    if compress_len == 0 || block_size == 0 || topk_blocks == 0 {
        return vec![false; compress_len];
    }
    let num_blocks = compress_len.div_ceil(block_size);
    let mut block_scores = vec![f32::NEG_INFINITY; num_blocks];
    for (idx, &s) in scores.iter().enumerate().take(compress_len) {
        let b = idx / block_size;
        if s > block_scores[b] {
            block_scores[b] = s;
        }
    }
    let last_block = (compress_len - 1) / block_size;
    block_scores[last_block] = f32::INFINITY;

    let mut ranked: Vec<(usize, f32)> = block_scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let keep_n = topk_blocks.min(num_blocks);
    let mut keep_block = vec![false; num_blocks];
    for &(b, s) in ranked.iter().take(keep_n) {
        if s > f32::NEG_INFINITY {
            keep_block[b] = true;
        }
    }
    let mut mask = vec![false; compress_len];
    for (idx, m) in mask.iter_mut().enumerate() {
        *m = keep_block[idx / block_size];
    }
    mask
}

/// Latent MQA sparse attention for one query token (`q: [n_heads * head_dim]`) over `keys`
/// (with `K == V == key`) and per-head `attn_sink`. Yields all-zero output if `keys` is empty.
pub fn sparse_attn_single_token(
    q: &[f32],
    n_heads: usize,
    head_dim: usize,
    keys: &[&[f32]],
    attn_sink: &[f32],
    scale: f32,
    out: &mut [f32],
) {
    out.fill(0.0);
    if keys.is_empty() {
        return;
    }
    let mut scores = vec![0.0f32; keys.len()];
    for h in 0..n_heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut m = attn_sink[h];
        for (ki, key) in keys.iter().enumerate() {
            let mut dot = 0.0f32;
            for (&qv, &kv) in qh.iter().zip(*key) {
                dot = qv.mul_add(kv, dot);
            }
            let s = dot * scale;
            scores[ki] = s;
            if s > m {
                m = s;
            }
        }
        let mut sum_exp = (attn_sink[h] - m).exp();
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        for (ki, key) in keys.iter().enumerate() {
            let w = (scores[ki] - m).exp();
            sum_exp += w;
            for (od, &kv) in oh.iter_mut().zip(*key) {
                *od = w.mul_add(kv, *od);
            }
        }
        let inv = 1.0 / sum_exp;
        for od in oh.iter_mut() {
            *od *= inv;
        }
    }
}

/// Applies inverse RoPE to attention output `o: [n_heads * head_dim]`, grouped `wo_a`, and `wo_b`.
#[expect(
    clippy::too_many_arguments,
    reason = "grouped attention output projection parameters"
)]
pub fn grouped_wo_a_wo_b(
    o: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    inv_freq: &[f32],
    pos: usize,
    n_groups: usize,
    o_lora_rank: usize,
    wo_a: &Dsv41LinearWeight,
    wo_b: &Dsv41LinearWeight,
    out: &mut [f32],
) {
    for h in 0..n_heads {
        apply_rope_inplace(
            &mut o[h * head_dim..(h + 1) * head_dim],
            inv_freq,
            pos,
            true,
        );
    }
    let mut proj = vec![0.0f32; n_groups * o_lora_rank];
    wo_a.grouped_matvec(o, n_groups, o_lora_rank, &mut proj);
    wo_b.matvec(&proj, out);
}

/// Exact MoE forward for one token matching `model.py::Gate`, `Expert`, and `MoE`.
#[expect(
    clippy::too_many_arguments,
    reason = "MoE routing and activation parameters match model.py"
)]
pub fn moe_forward_token(
    x: &[f32],
    moe: &Dsv41MoeWeights,
    topk: usize,
    scoring: Dsv41ScoringFunc,
    gate_temp: f32,
    norm_topk_prob: bool,
    route_scale: f32,
    swiglu_limit: f32,
    out: &mut [f32],
) {
    let n_exp = moe.gate_weight.out_dim();
    let dim = x.len();
    let inter = moe.experts_w1.out_dim();
    let mut scores = vec![0.0f32; n_exp];
    moe.gate_weight.matvec(x, &mut scores);
    let inv_t = 1.0 / gate_temp.max(1e-6);
    for s in &mut scores {
        *s *= inv_t;
    }
    match scoring {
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

    // Bias steers selection only; weights come from raw unbiased scores.
    let mut sel: Vec<(usize, f32)> = scores
        .iter()
        .zip(&moe.gate_bias)
        .enumerate()
        .map(|(i, (&s, &b))| (i, s + b))
        .collect();
    sel.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let top_n = topk.min(n_exp);
    let mut weights: Vec<f32> = sel[..top_n].iter().map(|&(e, _)| scores[e]).collect();
    if norm_topk_prob && top_n > 1 {
        let sum: f32 = weights.iter().sum();
        let denom = sum + 1e-20;
        for w in &mut weights {
            *w /= denom;
        }
    }
    for w in &mut weights {
        *w *= route_scale;
    }

    out.fill(0.0);
    let mut gate = vec![0.0f32; inter];
    let mut up = vec![0.0f32; inter];
    let mut act = vec![0.0f32; inter];
    let mut tmp = vec![0.0f32; dim];

    for (idx, &(exp_id, _)) in sel[..top_n].iter().enumerate() {
        let route_w = weights[idx];
        moe.experts_w1.expert_matvec(exp_id, x, &mut gate);
        moe.experts_w3.expert_matvec(exp_id, x, &mut up);
        for i in 0..inter {
            let gv = if swiglu_limit > 0.0 {
                gate[i].min(swiglu_limit)
            } else {
                gate[i]
            };
            let uv = if swiglu_limit > 0.0 {
                up[i].clamp(-swiglu_limit, swiglu_limit)
            } else {
                up[i]
            };
            act[i] = silu_f32(gv) * uv * route_w;
        }
        moe.experts_w2.expert_matvec(exp_id, &act, &mut tmp);
        for (o, &tv) in out.iter_mut().zip(&tmp) {
            *o += tv;
        }
    }

    // Shared expert (no routing weight).
    moe.shared_w1.matvec(x, &mut gate);
    moe.shared_w3.matvec(x, &mut up);
    for i in 0..inter {
        let g = if swiglu_limit > 0.0 {
            gate[i].min(swiglu_limit)
        } else {
            gate[i]
        };
        let u = if swiglu_limit > 0.0 {
            up[i].clamp(-swiglu_limit, swiglu_limit)
        } else {
            up[i]
        };
        act[i] = silu_f32(g) * u;
    }
    moe.shared_w2.matvec(&act, &mut tmp);
    for (o, &tv) in out.iter_mut().zip(&tmp) {
        *o += tv;
    }
}

// ---------------------------------------------------------------------------
// Pipeline Stage Boundary, Capture Options, Cache State & Lossless Rollback
// ---------------------------------------------------------------------------

/// Activation payload transferred across a pipeline stage cut (`stage_start..stage_end`).
#[derive(Debug, Clone)]
pub struct Dsv41StageBoundary {
    /// `[seq_len * hc_mult * dim]` mHC residual streams.
    pub h: Vec<f32>,
    /// `[seq_len * hc_mult]` staggered `pre_mix` produced by the previous stage's final FFN.
    pub pre_mix: Vec<f32>,
    pub seq_len: usize,
    pub hc_mult: usize,
    pub dim: usize,
}

/// Optional captures & rollback recording for a forward pass.
#[derive(Debug, Clone, Default)]
pub struct Dsv41CaptureOpts {
    /// Return logits for every token in the batch (`[seq_len * vocab_size]`), not just the last.
    pub full_logits: bool,
    /// Capture concatenated `h.mean(dim=hc)` from `dspark_target_layer_ids`.
    pub capture_dspark_hidden: bool,
    /// Capture `h.mean(dim=hc)` at these backbone layer IDs (for DFlash-2!).
    pub dflash_tap_layers: Vec<usize>,
    /// Capture per-token `topk_idxs` at these backbone layer IDs (for DFly-2!).
    pub capture_dfly2_target_layers: Vec<usize>,
    /// Record exact SWA/Compressor/DFly-2 undo records so `state.rollback_to(new_len)` is lossless.
    pub record_rollback_snapshot: bool,
}

/// Output of one pipeline stage (`forward_stage`).
#[derive(Debug, Clone)]
pub struct Dsv41StageOutput {
    pub boundary: Dsv41StageBoundary,
    /// Present when `stage_end == num_hidden_layers`.
    pub logits: Option<Vec<f32>>,
    /// Post-`final_norm` hidden states `[seq_len * dim]` when `stage_end == num_hidden_layers`.
    pub final_norm_hidden: Option<Vec<f32>>,
    /// Concatenated `[seq_len, n_targets * dim]` hidden states for DSpark when requested.
    pub dspark_main_hidden: Option<Vec<f32>>,
    /// Per-requested-tap `[seq_len * dim]` tensors for DFlash-2.
    pub dflash_taps: Vec<Vec<f32>>,
    /// Per-requested DFly-2 target layer: `[seq_len][topk]` compressed KV indices.
    pub dfly2_topk_idxs_per_layer: BTreeMap<usize, Vec<Vec<u32>>>,
}

/// Alias for full-model forward output.
pub type Dsv41StepOutput = Dsv41StageOutput;

/// Snapshot of target KV latents + last hidden state consumed by DFly-2 (zero drafter KV cache).
#[derive(Debug, Clone)]
pub struct Dsv41Dfly2TargetState {
    pub last_final_norm_hidden: Vec<f32>,
    pub layer_contexts: Vec<Dfly2TargetLayerContext>,
}

/// Public snapshot descriptor for one target layer's KV state.
#[derive(Debug, Clone)]
pub struct Dsv41TargetLayerKvSnapshot {
    pub layer_id: usize,
    pub window_kv: Vec<f32>,
    pub window_len: usize,
    pub topk_idxs: Vec<u32>,
}

#[derive(Debug, Clone)]
struct LayerKvState {
    layer_id: usize,
    compress_ratio: usize,
    window_size: usize,
    head_dim: usize,
    /// `[window_size * head_dim]` ring buffer (slot = `pos % window_size`).
    window_kv: Vec<f32>,
    /// `[compress_len * head_dim]` post-RoPE compressed KV latents (owned if `is_kv_source`).
    compress_kv: Vec<f32>,
    /// `[compress_len * index_head_dim]` post-RoPE indexer keys (owned if `is_kv_source`).
    index_k: Vec<f32>,
    /// Partial `r > 1` compressor group buffers (`[r * head_dim]`).
    comp_kv_state: Vec<f32>,
    comp_score_state: Vec<f32>,
}

impl LayerKvState {
    fn new(cfg: &Dsv41Config, layer_id: usize) -> Self {
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_src = cfg.is_kv_source(layer_id);
        let (comp_kv_state, comp_score_state) = if is_kv_src && ratio > 1 {
            (
                vec![0.0f32; ratio * cfg.head_dim],
                vec![f32::NEG_INFINITY; ratio * cfg.head_dim],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            layer_id,
            compress_ratio: ratio,
            window_size: cfg.sliding_window,
            head_dim: cfg.head_dim,
            window_kv: vec![0.0f32; cfg.sliding_window * cfg.head_dim],
            compress_kv: Vec::new(),
            index_k: Vec::new(),
            comp_kv_state,
            comp_score_state,
        }
    }

    fn reset(&mut self) {
        self.window_kv.fill(0.0);
        self.compress_kv.clear();
        self.index_k.clear();
        self.comp_kv_state.fill(0.0);
        self.comp_score_state.fill(f32::NEG_INFINITY);
    }
}

/// Lossless rollback snapshot captured during a multi-token verify forward pass.
#[derive(Debug, Clone)]
pub struct Dsv41CacheSnapshot {
    pub start_pos: usize,
    pub end_pos: usize,
    /// Per local stage layer: `(slot, overwritten_kv)` for each step `t in 0..(end_pos - start_pos)`.
    win_undo: Vec<Vec<(usize, Vec<f32>)>>,
    /// Per local stage layer (`is_kv_source && ratio > 1`): `(kv_state, score_state)` at every
    /// `delta in 0..=(end_pos - start_pos)`.
    comp_states: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    prev_dfly2_topk_idxs: BTreeMap<usize, Vec<u32>>,
    prev_final_norm_hidden: Vec<f32>,
    dfly2_topk_history: BTreeMap<usize, Vec<Vec<u32>>>,
    final_norm_history: Vec<Vec<f32>>,
}

impl Dsv41CacheSnapshot {
    /// Truncates this snapshot in place so it covers `[self.start_pos..new_end]` after a partial
    /// rollback to `new_end` (`self.start_pos <= new_end <= self.end_pos`).
    pub fn truncate_to(&mut self, new_end: usize) {
        if new_end >= self.end_pos {
            return;
        }
        let delta = new_end.saturating_sub(self.start_pos);
        for layer_undo in &mut self.win_undo {
            layer_undo.truncate(delta);
        }
        for comp in &mut self.comp_states {
            if !comp.is_empty() {
                comp.truncate(delta + 1);
            }
        }
        for hist in self.dfly2_topk_history.values_mut() {
            hist.truncate(delta);
        }
        self.final_norm_history.truncate(delta);
        self.end_pos = self.start_pos + delta;
    }
}

/// Mutable per-sequence inference state for one DeepSeek-V4.1 pipeline stage (or full model).
#[derive(Debug, Clone)]
pub struct Dsv41State {
    pub seq_len: usize,
    pub stage_start: usize,
    pub stage_end: usize,
    layers: Vec<LayerKvState>,
    pub engram_hash: Option<NgramHashState>,
    /// Last committed `topk_idxs` per DFly-2 target layer.
    pub dfly2_last_topk_idxs: BTreeMap<usize, Vec<u32>>,
    /// Last committed post-`final_norm` hidden state (`[dim]`).
    pub dfly2_last_final_norm_hidden: Vec<f32>,
    /// Undo log for the most recent `forward_stage` call with `record_rollback_snapshot = true`.
    pub last_snapshot: Option<Dsv41CacheSnapshot>,
    /// Optional MFlashKV-inspired NVMe block-sparse KV tier for `kv_source` layers (`None` by
    /// default for zero overhead when unused).
    pub nvme_kv_pool: Option<Arc<NvmeSparseKvPool>>,
}

impl Dsv41State {
    /// Attaches an [`NvmeSparseKvPool`] so `kv_source` layers spill/gather compressed KV blocks
    /// through the NVMe tier and `candidate_source_layer_id` triggers MFlashKV lookahead prefetch.
    pub fn attach_nvme_kv_pool(&mut self, pool: Arc<NvmeSparseKvPool>) {
        self.nvme_kv_pool = Some(pool);
    }

    /// Clears all KV, Compressor, Indexer, Engram, DFly-2, and attached NVMe sparse KV caches for
    /// a fresh sequence.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        for l in &mut self.layers {
            l.reset();
            if let Some(ref pool) = self.nvme_kv_pool
                && pool.layer_len(l.layer_id) > 0
            {
                let _ = pool.truncate(l.layer_id, 0);
            }
        }
        if let Some(ref mut eh) = self.engram_hash {
            eh.reset();
        }
        self.dfly2_last_topk_idxs.clear();
        self.dfly2_last_final_norm_hidden.clear();
        self.last_snapshot = None;
    }

    /// Rewinds SWA rings, compressed KV, indexer K, `r=2` Compressor partial state, Engram n-gram
    /// cursor, and DFly-2 last-token state back to `new_len` — 100% lossless!
    pub fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        if new_len == self.seq_len {
            return Ok(());
        }
        let snap = self
            .last_snapshot
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("rollback_to({new_len}) called without snapshot"))?;
        ensure!(
            new_len >= snap.start_pos && new_len <= snap.end_pos && self.seq_len == snap.end_pos,
            "rollback_to({new_len}) outside snapshot range [{}..={}] (seq_len={})",
            snap.start_pos,
            snap.end_pos,
            self.seq_len
        );
        let delta = new_len - snap.start_pos;
        let steps = snap.end_pos - snap.start_pos;

        for (li, layer) in self.layers.iter_mut().enumerate() {
            // Replay overwritten SWA ring slots in reverse order for steps delta..steps.
            for t in (delta..steps).rev() {
                let (slot, ref prev) = snap.win_undo[li][t];
                let hd = layer.head_dim;
                layer.window_kv[slot * hd..(slot + 1) * hd].copy_from_slice(prev);
            }
            if let Some(target_comp) = new_len.checked_div(layer.compress_ratio) {
                let hd = layer.head_dim;
                if layer.compress_kv.len() > target_comp * hd {
                    layer.compress_kv.truncate(target_comp * hd);
                }
                if !layer.index_k.is_empty()
                    && let Some(old_comp) = snap.end_pos.checked_div(layer.compress_ratio)
                    && let Some(idx_hd) = layer.index_k.len().checked_div(old_comp)
                {
                    layer.index_k.truncate(target_comp * idx_hd);
                }
                if !snap.comp_states[li].is_empty() {
                    let (ref kvs, ref scs) = snap.comp_states[li][delta];
                    layer.comp_kv_state.copy_from_slice(kvs);
                    layer.comp_score_state.copy_from_slice(scs);
                }
                if let Some(ref pool) = self.nvme_kv_pool
                    && pool.layer_len(layer.layer_id) > target_comp
                {
                    pool.truncate(layer.layer_id, target_comp)?;
                }
            }
        }

        if let Some(ref mut eh) = self.engram_hash {
            eh.truncate(new_len);
        }

        if delta == 0 {
            self.dfly2_last_topk_idxs = snap.prev_dfly2_topk_idxs.clone();
            self.dfly2_last_final_norm_hidden = snap.prev_final_norm_hidden.clone();
        } else {
            self.dfly2_last_topk_idxs.clear();
            for (&layer_id, hist) in &snap.dfly2_topk_history {
                self.dfly2_last_topk_idxs
                    .insert(layer_id, hist[delta - 1].clone());
            }
            if !snap.final_norm_history.is_empty() {
                self.dfly2_last_final_norm_hidden = snap.final_norm_history[delta - 1].clone();
            }
        }

        self.seq_len = new_len;
        self.last_snapshot = None;
        Ok(())
    }

    /// Compares all internal KV, Compressor, Indexer, and Engram caches against `other` within `tol`.
    #[must_use]
    pub fn max_cache_diff(&self, other: &Self) -> f32 {
        if self.seq_len != other.seq_len || self.layers.len() != other.layers.len() {
            return f32::INFINITY;
        }
        let mut max_d = 0.0f32;
        for (a, b) in self.layers.iter().zip(&other.layers) {
            if a.compress_kv.len() != b.compress_kv.len() || a.index_k.len() != b.index_k.len() {
                return f32::INFINITY;
            }
            for (&x, &y) in a.window_kv.iter().zip(&b.window_kv) {
                max_d = max_d.max((x - y).abs());
            }
            for (&x, &y) in a.compress_kv.iter().zip(&b.compress_kv) {
                max_d = max_d.max((x - y).abs());
            }
            for (&x, &y) in a.index_k.iter().zip(&b.index_k) {
                max_d = max_d.max((x - y).abs());
            }
            for (&x, &y) in a.comp_kv_state.iter().zip(&b.comp_kv_state) {
                max_d = max_d.max((x - y).abs());
            }
            for (&x, &y) in a.comp_score_state.iter().zip(&b.comp_score_state) {
                if x.is_finite() || y.is_finite() {
                    max_d = max_d.max((x - y).abs());
                }
            }
        }
        max_d
    }
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 CPU Engine (Full Model & Pipeline Stage)
// ---------------------------------------------------------------------------

/// Exact CPU reference engine for a full DeepSeek-V4.1 model or pipeline stage `[stage_start..stage_end)`.
pub struct Dsv41CpuEngine {
    weights: Arc<Dsv41ModelWeights>,
    swa_inv_freq: Vec<f32>,
    compress_inv_freq: Vec<f32>,
}

impl Dsv41CpuEngine {
    /// Builds a [`Dsv41CpuEngine`] from loaded or synthetic weights.
    pub fn new(weights: Arc<Dsv41ModelWeights>) -> Result<Self> {
        let cfg = &weights.config;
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
        Ok(Self {
            weights,
            swa_inv_freq,
            compress_inv_freq,
        })
    }

    #[must_use]
    pub fn config(&self) -> &Dsv41Config {
        &self.weights.config
    }

    #[must_use]
    pub fn weights(&self) -> &Arc<Dsv41ModelWeights> {
        &self.weights
    }

    /// Allocates fresh per-sequence state for this stage.
    pub fn new_state(&self) -> Result<Dsv41State> {
        let cfg = &self.weights.config;
        let layers = (self.weights.stage_start..self.weights.stage_end)
            .map(|l| LayerKvState::new(cfg, l))
            .collect();
        let has_stage_engram = self.weights.layers.iter().any(|l| l.engram.is_some());
        let engram_hash = if has_stage_engram {
            let layout = cfg
                .engram_layout()?
                .ok_or_else(|| anyhow::anyhow!("engram layer present without valid layout"))?;
            let (token_map, compressed_vocab) = self
                .weights
                .engram_token_map
                .clone()
                .ok_or_else(|| anyhow::anyhow!("missing engram_token_map"))?;
            Some(NgramHashState::new(
                layout,
                token_map,
                compressed_vocab,
                cfg.engram_pad_token_id,
            )?)
        } else {
            None
        };
        Ok(Dsv41State {
            seq_len: 0,
            stage_start: self.weights.stage_start,
            stage_end: self.weights.stage_end,
            layers,
            engram_hash,
            dfly2_last_topk_idxs: BTreeMap::new(),
            dfly2_last_final_norm_hidden: Vec::new(),
            last_snapshot: None,
            nvme_kv_pool: None,
        })
    }

    /// Runs this stage over `seq_len` tokens starting at `start_pos`.
    ///
    /// - For Stage 0 (`stage_start == 0`), pass `input_ids = Some(tokens)` and `boundary_in = None`.
    /// - For downstream stages (`stage_start > 0`), pass `boundary_in = Some(&prev_output.boundary)`
    ///   (and `input_ids = Some(tokens)` only if this stage owns an Engram layer!).
    #[expect(
        clippy::too_many_lines,
        reason = "implements full stage forward pass with Engram, SWA+Compressor+Indexer, mHC, MoE, captures, and rollback snapshotting"
    )]
    pub fn forward_stage(
        &self,
        state: &mut Dsv41State,
        input_ids: Option<&[u32]>,
        boundary_in: Option<&Dsv41StageBoundary>,
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StageOutput> {
        let cfg = &self.weights.config;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let is_first = self.weights.stage_start == 0;
        let is_last = self.weights.stage_end == cfg.num_hidden_layers;

        ensure!(
            start_pos == state.seq_len,
            "start_pos ({start_pos}) != state.seq_len ({})",
            state.seq_len
        );
        if let Some(ref pool) = state.nvme_kv_pool {
            ensure!(
                pool.format().head_dim() == hd,
                "attached NvmeSparseKvPool head_dim ({}) != model head_dim ({hd})",
                pool.format().head_dim()
            );
        }

        let (seq_len, mut h, mut pre_mix) = if is_first {
            let toks = input_ids.ok_or_else(|| anyhow::anyhow!("stage 0 requires input_ids"))?;
            let embed = self
                .weights
                .embed
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("stage 0 missing embed"))?;
            let sl = toks.len();
            let mut h_buf = vec![0.0f32; sl * hc * d];
            let mut row = vec![0.0f32; d];
            for (t, &tok) in toks.iter().enumerate() {
                embed.embed_row(tok as usize, &mut row)?;
                for c in 0..hc {
                    h_buf[(t * hc + c) * d..(t * hc + c + 1) * d].copy_from_slice(&row);
                }
            }
            let mut pm = vec![0.0f32; sl * hc];
            for t in 0..sl {
                pm[t * hc] = 1.0;
            }
            (sl, h_buf, pm)
        } else {
            let b = boundary_in
                .ok_or_else(|| anyhow::anyhow!("downstream stage requires boundary_in"))?;
            ensure!(
                b.hc_mult == hc && b.dim == d,
                "stage boundary shape mismatch"
            );
            (b.seq_len, b.h.clone(), b.pre_mix.clone())
        };
        ensure!(seq_len > 0, "seq_len must be positive");

        // Compute Engram hashes once if this stage owns any Engram layer.
        let engram_hashes = if let Some(ref mut eh) = state.engram_hash {
            let toks =
                input_ids.ok_or_else(|| anyhow::anyhow!("stage with Engram requires input_ids"))?;
            ensure!(toks.len() == seq_len);
            Some(eh.hash_tokens(toks, start_pos, None)?)
        } else {
            None
        };

        // Snapshot buffers for lossless rollback if requested.
        let n_local = self.weights.layers.len();
        let mut win_undo: Vec<Vec<(usize, Vec<f32>)>> = if capture.record_rollback_snapshot {
            vec![Vec::with_capacity(seq_len); n_local]
        } else {
            Vec::new()
        };
        let mut comp_states: Vec<Vec<(Vec<f32>, Vec<f32>)>> = if capture.record_rollback_snapshot {
            (0..n_local)
                .map(|li| {
                    let ls = &state.layers[li];
                    if cfg.is_kv_source(ls.layer_id) && ls.compress_ratio > 1 {
                        let mut v = Vec::with_capacity(seq_len + 1);
                        v.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        v
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let prev_dfly2_topk_idxs = state.dfly2_last_topk_idxs.clone();
        let prev_final_norm_hidden = state.dfly2_last_final_norm_hidden.clone();

        // Capture accumulators.
        let mut dspark_per_target: Vec<Vec<f32>> = Vec::new();
        let mut dflash_taps: Vec<Vec<f32>> = vec![Vec::new(); capture.dflash_tap_layers.len()];
        let mut dfly2_topk_idxs_per_layer: BTreeMap<usize, Vec<Vec<u32>>> = BTreeMap::new();

        // Intra-stage shared attention state (matches `model.py::SharedAttentionRuntime`).
        let mut active_kv_source_local: Option<usize> = None;
        let mut active_topk_idxs: Vec<Vec<usize>> = vec![Vec::new(); seq_len];
        let mut active_candidates: Vec<Vec<bool>> = vec![Vec::new(); seq_len];

        let mut x_in = vec![0.0f32; seq_len * d];
        let mut sub_out = vec![0.0f32; seq_len * d];
        let mut h_next = vec![0.0f32; seq_len * hc * d];

        for (li, lw) in self.weights.layers.iter().enumerate() {
            let layer_id = lw.layer_id;

            // 1. Engram (BEFORE target taps and BEFORE attention, matching model.py).
            if let Some(ref eng) = lw.engram {
                let hashes = engram_hashes.as_ref().expect("engram_hashes present")
                    [eng.layer_hash_index]
                    .as_slice();
                let n_cols = hashes.len() / seq_len;
                let e_hd = cfg.engram_head_dim;
                let mut rows_f32 = vec![0.0f32; hashes.len() * e_hd];
                eng.table.fetch_rows_f32(hashes, &mut rows_f32)?;
                let mut kv_out = vec![0.0f32; (hc + 1) * d];
                let inv_sqrt_d = 1.0 / (d as f32).sqrt();
                for t in 0..seq_len {
                    let emb_slice = &rows_f32[t * n_cols * e_hd..(t + 1) * n_cols * e_hd];
                    eng.wkv.matvec(emb_slice, &mut kv_out);
                    let value = &kv_out[hc * d..(hc + 1) * d];
                    for c in 0..hc {
                        let key_c = &kv_out[c * d..(c + 1) * d];
                        let h_c = &mut h[(t * hc + c) * d..(t * hc + c + 1) * d];
                        let qw = &eng.q_weight[c * d..(c + 1) * d];
                        let kw = &eng.k_weight[c * d..(c + 1) * d];
                        let mut h_ss = 0.0f32;
                        let mut k_ss = 0.0f32;
                        let mut dot = 0.0f32;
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

            // 2. DSpark target layer tap (h.mean(dim=hc) BEFORE block runs).
            if capture.capture_dspark_hidden && cfg.dspark_target_layer_ids.contains(&layer_id) {
                let mut mean_h = vec![0.0f32; seq_len * d];
                let inv_hc = 1.0 / (hc as f32);
                for t in 0..seq_len {
                    for c in 0..hc {
                        let src = &h[(t * hc + c) * d..(t * hc + c + 1) * d];
                        let dst = &mut mean_h[t * d..(t + 1) * d];
                        for (dv, &sv) in dst.iter_mut().zip(src) {
                            *dv += sv * inv_hc;
                        }
                    }
                }
                dspark_per_target.push(mean_h);
            }

            // 3. DFlash-2 configurable tap capture (h.mean(dim=hc)).
            if let Some(tap_slot) = capture
                .dflash_tap_layers
                .iter()
                .position(|&id| id == layer_id)
            {
                let mut mean_h = vec![0.0f32; seq_len * d];
                let inv_hc = 1.0 / (hc as f32);
                for t in 0..seq_len {
                    for c in 0..hc {
                        let src = &h[(t * hc + c) * d..(t * hc + c + 1) * d];
                        let dst = &mut mean_h[t * d..(t + 1) * d];
                        for (dv, &sv) in dst.iter_mut().zip(src) {
                            *dv += sv * inv_hc;
                        }
                    }
                }
                dflash_taps[tap_slot] = mean_h;
            }

            // 4. Attention sub-block: hc_mixes -> hc_pre -> attn_norm -> Attention -> hc_post.
            let mut attn_pres = vec![0.0f32; seq_len * hc];
            let mut attn_posts = vec![0.0f32; seq_len * hc];
            let mut attn_combs = vec![0.0f32; seq_len * hc * hc];
            let mut norm_tmp = vec![0.0f32; d];
            for t in 0..seq_len {
                let ht = &h[t * hc * d..(t + 1) * hc * d];
                let (ap, apo, ac) = hc_mixes(
                    ht,
                    hc,
                    &lw.hc_attn,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                attn_pres[t * hc..(t + 1) * hc].copy_from_slice(&ap);
                attn_posts[t * hc..(t + 1) * hc].copy_from_slice(&apo);
                attn_combs[t * hc * hc..(t + 1) * hc * hc].copy_from_slice(&ac);

                hc_pre(ht, &pre_mix[t * hc..(t + 1) * hc], hc, d, &mut norm_tmp);
                rms_norm_f32(
                    &norm_tmp,
                    &lw.attn_norm,
                    cfg.rms_norm_eps,
                    &mut x_in[t * d..(t + 1) * d],
                );
            }

            let ratio = cfg.compress_ratio(layer_id);
            let is_kv_src = cfg.is_kv_source(layer_id);
            let is_idx_src = cfg.is_index_source(layer_id);
            if is_kv_src {
                active_kv_source_local = Some(li);
            }
            let inv_freq = if ratio > 0 {
                &self.compress_inv_freq
            } else {
                &self.swa_inv_freq
            };

            let mut step_topk_for_dfly = if capture.capture_dfly2_target_layers.contains(&layer_id)
            {
                Some(Vec::with_capacity(seq_len))
            } else {
                None
            };

            self.run_layer_attention(
                &lw.attn,
                layer_id,
                li,
                ratio,
                is_kv_src,
                is_idx_src,
                active_kv_source_local,
                inv_freq,
                &x_in,
                seq_len,
                start_pos,
                &mut state.layers,
                state.nvme_kv_pool.as_deref(),
                &mut active_topk_idxs,
                &mut active_candidates,
                if capture.record_rollback_snapshot {
                    Some(&mut win_undo[li])
                } else {
                    None
                },
                if capture.record_rollback_snapshot && is_kv_src && ratio > 1 {
                    Some(&mut comp_states[li])
                } else {
                    None
                },
                step_topk_for_dfly.as_mut(),
                &mut sub_out,
            )?;

            if let Some(per_tok) = step_topk_for_dfly {
                if let Some(last) = per_tok.last() {
                    state.dfly2_last_topk_idxs.insert(layer_id, last.clone());
                }
                dfly2_topk_idxs_per_layer.insert(layer_id, per_tok);
            }

            for t in 0..seq_len {
                hc_post(
                    &sub_out[t * d..(t + 1) * d],
                    &h[t * hc * d..(t + 1) * hc * d],
                    &attn_posts[t * hc..(t + 1) * hc],
                    &attn_combs[t * hc * hc..(t + 1) * hc * hc],
                    hc,
                    d,
                    &mut h_next[t * hc * d..(t + 1) * hc * d],
                );
            }
            std::mem::swap(&mut h, &mut h_next);

            // 5. FFN/MoE sub-block: hc_mixes -> hc_pre(attn_pre) -> ffn_norm -> MoE -> hc_post.
            let (_, topk_exp) = cfg.moe_counts_for_layer(layer_id);
            let mut next_pre_mix = vec![0.0f32; seq_len * hc];
            for t in 0..seq_len {
                let ht = &h[t * hc * d..(t + 1) * hc * d];
                let (fp, fpo, fc) = hc_mixes(
                    ht,
                    hc,
                    &lw.hc_ffn,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                next_pre_mix[t * hc..(t + 1) * hc].copy_from_slice(&fp);
                hc_pre(ht, &attn_pres[t * hc..(t + 1) * hc], hc, d, &mut norm_tmp);
                rms_norm_f32(
                    &norm_tmp,
                    &lw.ffn_norm,
                    cfg.rms_norm_eps,
                    &mut x_in[t * d..(t + 1) * d],
                );
                moe_forward_token(
                    &x_in[t * d..(t + 1) * d],
                    &lw.ffn,
                    topk_exp,
                    cfg.scoring_func,
                    cfg.gate_temp,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                    cfg.swiglu_limit,
                    &mut sub_out[t * d..(t + 1) * d],
                );
                hc_post(
                    &sub_out[t * d..(t + 1) * d],
                    ht,
                    &fpo,
                    &fc,
                    hc,
                    d,
                    &mut h_next[t * hc * d..(t + 1) * hc * d],
                );
            }
            std::mem::swap(&mut h, &mut h_next);
            pre_mix = next_pre_mix;
        }

        // Final collapse + norm + LM head on the last stage.
        let (logits, final_norm_hidden, final_norm_history) = if is_last {
            let norm_w = self
                .weights
                .norm
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing final norm"))?;
            let head_w = self
                .weights
                .head
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing head"))?;
            let mut collapsed = vec![0.0f32; d];
            let mut fn_all = vec![0.0f32; seq_len * d];
            let mut fn_hist = if capture.record_rollback_snapshot {
                Vec::with_capacity(seq_len)
            } else {
                Vec::new()
            };
            for t in 0..seq_len {
                hc_pre(
                    &h[t * hc * d..(t + 1) * hc * d],
                    &pre_mix[t * hc..(t + 1) * hc],
                    hc,
                    d,
                    &mut collapsed,
                );
                rms_norm_f32(
                    &collapsed,
                    norm_w,
                    cfg.rms_norm_eps,
                    &mut fn_all[t * d..(t + 1) * d],
                );
                if capture.record_rollback_snapshot {
                    fn_hist.push(fn_all[t * d..(t + 1) * d].to_vec());
                }
            }
            state.dfly2_last_final_norm_hidden = fn_all[(seq_len - 1) * d..seq_len * d].to_vec();

            let vocab = cfg.vocab_size;
            let logits_vec = if capture.full_logits {
                let mut out = vec![0.0f32; seq_len * vocab];
                for t in 0..seq_len {
                    head_w.matvec(
                        &fn_all[t * d..(t + 1) * d],
                        &mut out[t * vocab..(t + 1) * vocab],
                    );
                }
                out
            } else {
                let mut out = vec![0.0f32; vocab];
                head_w.matvec(&fn_all[(seq_len - 1) * d..seq_len * d], &mut out);
                out
            };
            (Some(logits_vec), Some(fn_all), fn_hist)
        } else {
            (None, None, Vec::new())
        };

        // Concatenate DSpark target layer taps along dim: [seq_len, n_targets * d].
        let dspark_main_hidden = if dspark_per_target.is_empty() {
            None
        } else {
            let nt = dspark_per_target.len();
            let mut cat = vec![0.0f32; seq_len * nt * d];
            for t in 0..seq_len {
                for (ti, buf) in dspark_per_target.iter().enumerate() {
                    cat[(t * nt + ti) * d..(t * nt + ti + 1) * d]
                        .copy_from_slice(&buf[t * d..(t + 1) * d]);
                }
            }
            Some(cat)
        };

        state.seq_len = start_pos + seq_len;
        state.last_snapshot = if capture.record_rollback_snapshot {
            Some(Dsv41CacheSnapshot {
                start_pos,
                end_pos: state.seq_len,
                win_undo,
                comp_states,
                prev_dfly2_topk_idxs,
                prev_final_norm_hidden,
                dfly2_topk_history: dfly2_topk_idxs_per_layer.clone(),
                final_norm_history,
            })
        } else {
            None
        };

        let _ = (nh, hd);
        Ok(Dsv41StageOutput {
            boundary: Dsv41StageBoundary {
                h,
                pre_mix,
                seq_len,
                hc_mult: hc,
                dim: d,
            },
            logits,
            final_norm_hidden,
            dspark_main_hidden,
            dflash_taps,
            dfly2_topk_idxs_per_layer,
        })
    }

    /// Convenience wrapper for full-model forward (`stage_start == 0`, `stage_end == n_layers`).
    pub fn forward_tokens(
        &self,
        state: &mut Dsv41State,
        input_ids: &[u32],
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StepOutput> {
        self.forward_stage(state, Some(input_ids), None, start_pos, capture)
    }

    /// Builds the zero-KV-cache target context snapshot consumed by DFly-2 from `state`.
    pub fn build_dfly2_target_state(
        &self,
        state: &Dsv41State,
        target_kv_layers: &[usize],
        target_index_layers: &[usize],
    ) -> Result<Dsv41Dfly2TargetState> {
        let cfg = &self.weights.config;
        let hd = cfg.head_dim;
        ensure!(
            target_kv_layers.len() == target_index_layers.len(),
            "target_kv_layers len ({}) != target_index_layers len ({})",
            target_kv_layers.len(),
            target_index_layers.len()
        );
        let mut layer_contexts = Vec::with_capacity(target_kv_layers.len());
        for (&kv_layer, &idx_layer) in target_kv_layers.iter().zip(target_index_layers) {
            ensure!(
                kv_layer >= state.stage_start && kv_layer < state.stage_end,
                "DFly-2 target_kv_layer {kv_layer} outside stage [{}..{})",
                state.stage_start,
                state.stage_end
            );
            let local_kv = kv_layer - state.stage_start;
            let ls = &state.layers[local_kv];
            let win = ls.window_size;
            let win_len = state.seq_len.min(win);

            let mut keys = Vec::new();
            let mut num_keys = 0usize;
            // Near window keys in chronological order.
            if state.seq_len <= win {
                for slot in 0..win_len {
                    keys.extend_from_slice(&ls.window_kv[slot * hd..(slot + 1) * hd]);
                    num_keys += 1;
                }
            } else {
                let oldest = state.seq_len % win;
                for off in 0..win {
                    let slot = (oldest + off) % win;
                    keys.extend_from_slice(&ls.window_kv[slot * hd..(slot + 1) * hd]);
                    num_keys += 1;
                }
            }

            // Selected global compressed keys from the layer's KV source at `idx_layer`'s topk_idxs.
            if let Some(kv_src_id) = cfg.kv_source_for_layer(kv_layer)
                && let Some(idxs) = state.dfly2_last_topk_idxs.get(&idx_layer)
            {
                let src_local = kv_src_id - state.stage_start;
                let comp_kv = &state.layers[src_local].compress_kv;
                let comp_len = comp_kv.len() / hd;
                for &idx_u32 in idxs {
                    let idx = idx_u32 as usize;
                    if idx < comp_len {
                        keys.extend_from_slice(&comp_kv[idx * hd..(idx + 1) * hd]);
                        num_keys += 1;
                    }
                }
            }

            layer_contexts.push(Dfly2TargetLayerContext {
                keys,
                num_keys,
                head_dim: hd,
            });
        }
        Ok(Dsv41Dfly2TargetState {
            last_final_norm_hidden: state.dfly2_last_final_norm_hidden.clone(),
            layer_contexts,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "runs incremental per-token SWA, r=2/r=1 Compressor, two-level Indexer, sparse_attn, inverse RoPE, and grouped wo_a/wo_b"
    )]
    fn run_layer_attention(
        &self,
        attn: &Dsv41AttentionWeights,
        layer_id: usize,
        li: usize,
        ratio: usize,
        is_kv_src: bool,
        is_idx_src: bool,
        active_kv_source_local: Option<usize>,
        inv_freq: &[f32],
        x_in: &[f32],
        seq_len: usize,
        start_pos: usize,
        layer_states: &mut [LayerKvState],
        nvme_kv_pool: Option<&NvmeSparseKvPool>,
        active_topk_idxs: &mut [Vec<usize>],
        active_candidates: &mut [Vec<bool>],
        mut win_undo: Option<&mut Vec<(usize, Vec<f32>)>>,
        mut comp_undo: Option<&mut Vec<(Vec<f32>, Vec<f32>)>>,
        mut dfly2_topk_out: Option<&mut Vec<Vec<u32>>>,
        out: &mut [f32],
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let d = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr_dim = cfg.q_lora_rank;
        let win = cfg.sliding_window;
        let scale = 1.0 / (hd as f32).sqrt();

        let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
        let uses_cands = cfg
            .candidate_source_layer_id
            .is_some_and(|src| src < layer_id);

        let mut qr_raw = vec![0.0f32; qr_dim];
        let mut qr = vec![0.0f32; qr_dim];
        let mut q = vec![0.0f32; nh * hd];
        let mut wkv_raw = vec![0.0f32; hd];
        let mut wkv_normed = vec![0.0f32; hd];
        let mut attn_o = vec![0.0f32; nh * hd];

        for t in 0..seq_len {
            let pos = start_pos + t;
            let xt = &x_in[t * d..(t + 1) * d];

            // Query: wq_a -> q_norm -> wq_b -> RoPE.
            attn.wq_a.matvec(xt, &mut qr_raw);
            rms_norm_f32(&qr_raw, &attn.q_norm, cfg.rms_norm_eps, &mut qr);
            attn.wq_b.matvec(&qr, &mut q);
            for h in 0..nh {
                apply_rope_inplace(&mut q[h * hd..(h + 1) * hd], inv_freq, pos, false);
            }

            // Sliding-window KV: wkv -> kv_norm -> RoPE -> incremental ring write!
            attn.wkv.matvec(xt, &mut wkv_raw);
            rms_norm_f32(&wkv_raw, &attn.kv_norm, cfg.rms_norm_eps, &mut wkv_normed);
            apply_rope_inplace(&mut wkv_normed, inv_freq, pos, false);

            let slot = pos % win;
            if let Some(ref mut undo) = win_undo {
                undo.push((
                    slot,
                    layer_states[li].window_kv[slot * hd..(slot + 1) * hd].to_vec(),
                ));
            }
            layer_states[li].window_kv[slot * hd..(slot + 1) * hd].copy_from_slice(&wkv_normed);

            // Compressed KV + Indexer (when compress_ratio > 0).
            if let Some(comp_len) = (pos + 1).checked_div(ratio) {
                let mut pre_rope_latent: Option<Vec<f32>> = None;

                if is_kv_src {
                    let comp = attn.compressor.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                    })?;
                    if ratio == 1 {
                        let mut raw = vec![0.0f32; hd];
                        let mut normed = vec![0.0f32; hd];
                        comp.wkv.matvec(xt, &mut raw);
                        rms_norm_f32(&raw, &comp.norm, cfg.rms_norm_eps, &mut normed);
                        pre_rope_latent = Some(normed);
                    } else {
                        let wgate = comp
                            .wgate
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                        let mut kv_t = vec![0.0f32; hd];
                        let mut sc_t = vec![0.0f32; hd];
                        comp.wkv.matvec(xt, &mut kv_t);
                        wgate.matvec(xt, &mut sc_t);
                        let c_slot = pos % ratio;
                        let ls = &mut layer_states[li];
                        ls.comp_kv_state[c_slot * hd..(c_slot + 1) * hd].copy_from_slice(&kv_t);
                        ls.comp_score_state[c_slot * hd..(c_slot + 1) * hd].copy_from_slice(&sc_t);
                        if (pos + 1).is_multiple_of(ratio) {
                            let mut pooled = vec![0.0f32; hd];
                            for j in 0..hd {
                                let mut m = f32::NEG_INFINITY;
                                for s in 0..ratio {
                                    m = m.max(ls.comp_score_state[s * hd + j]);
                                }
                                let mut sum = 0.0f32;
                                let mut val = 0.0f32;
                                for s in 0..ratio {
                                    let e = (ls.comp_score_state[s * hd + j] - m).exp();
                                    sum += e;
                                    val += e * ls.comp_kv_state[s * hd + j];
                                }
                                pooled[j] = val / sum;
                            }
                            let mut normed = vec![0.0f32; hd];
                            rms_norm_f32(&pooled, &comp.norm, cfg.rms_norm_eps, &mut normed);
                            pre_rope_latent = Some(normed);
                        }
                        if let Some(ref mut cundo) = comp_undo {
                            cundo.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        }
                    }
                }

                let kv_src_local = active_kv_source_local.ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id} has compress_ratio={ratio} without active KV source in stage")
                })?;

                // Indexer runs BEFORE RoPE overwrites pre_rope_latent.
                if is_idx_src {
                    let indexer = attn.indexer.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("index source layer {layer_id} missing indexer")
                    })?;
                    let idx_hd = cfg.index_head_dim;
                    let idx_nh = cfg.index_n_heads;

                    if indexer.owns_k
                        && let Some(ref latent) = pre_rope_latent
                    {
                        let wk = indexer.wk.as_ref().expect("indexer owns wk");
                        let kn = indexer.k_norm.as_ref().expect("indexer owns k_norm");
                        let mut k_raw = vec![0.0f32; idx_hd];
                        let mut k_vec = vec![0.0f32; idx_hd];
                        wk.matvec(latent, &mut k_raw);
                        rms_norm_f32(&k_raw, kn, cfg.rms_norm_eps, &mut k_vec);
                        apply_rope_inplace(&mut k_vec, inv_freq, pos + 1 - ratio, false);
                        layer_states[kv_src_local].index_k.extend_from_slice(&k_vec);
                    }

                    if comp_len == 0 {
                        active_topk_idxs[t].clear();
                        if is_cand_src {
                            active_candidates[t].clear();
                        }
                    } else {
                        let mut iq = vec![0.0f32; idx_nh * idx_hd];
                        indexer.wq_b.matvec(&qr, &mut iq);
                        for h in 0..idx_nh {
                            apply_rope_inplace(
                                &mut iq[h * idx_hd..(h + 1) * idx_hd],
                                inv_freq,
                                pos,
                                false,
                            );
                        }
                        let mut iw = vec![0.0f32; idx_nh];
                        indexer.weights_proj.matvec(xt, &mut iw);
                        let w_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                        for w in &mut iw {
                            *w *= w_scale;
                        }

                        let index_k = &layer_states[kv_src_local].index_k;
                        let mut scores = vec![0.0f32; comp_len];
                        for j in 0..comp_len {
                            let kj = &index_k[j * idx_hd..(j + 1) * idx_hd];
                            let mut s = 0.0f32;
                            for h in 0..idx_nh {
                                let qh = &iq[h * idx_hd..(h + 1) * idx_hd];
                                let mut dot = 0.0f32;
                                for (&qv, &kv) in qh.iter().zip(kj) {
                                    dot = qv.mul_add(kv, dot);
                                }
                                if dot > 0.0 {
                                    s = dot.mul_add(iw[h], s);
                                }
                            }
                            scores[j] = s;
                        }

                        if is_cand_src {
                            active_candidates[t] = select_candidate_blocks(
                                &scores,
                                comp_len,
                                cfg.candidate_topk_blocks,
                                cfg.candidate_block_size,
                            );
                        } else if uses_cands {
                            let cands = &active_candidates[t];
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
                        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let keep = cfg.index_topk.min(ranked.len());
                        let mut picks: Vec<usize> =
                            ranked[..keep].iter().map(|&(idx, _)| idx).collect();
                        picks.sort_unstable();
                        active_topk_idxs[t] = picks;
                    }
                }

                // Append RoPE'd compressed latent to `compress_kv_cache` (and NVMe sparse KV tier).
                let kv_src_layer_id = layer_states[kv_src_local].layer_id;
                if let Some(mut latent) = pre_rope_latent {
                    apply_rope_inplace(&mut latent, inv_freq, pos + 1 - ratio, false);
                    let comp_idx = layer_states[kv_src_local].compress_kv.len() / hd;
                    layer_states[kv_src_local]
                        .compress_kv
                        .extend_from_slice(&latent);
                    if let Some(pool) = nvme_kv_pool {
                        let mut tok_bytes = vec![0u8; pool.format().token_bytes()];
                        pool.format().encode_f32_token(&latent, &mut tok_bytes);
                        pool.append_tokens(kv_src_layer_id, comp_idx, &tok_bytes)?;
                    }
                }

                // MFlashKV lookahead prefetch: right after `candidate_source_layer_id` selects
                // `candidate_topk_blocks`, asynchronously prefetch those cold NVMe KV blocks
                // before downstream layers (e.g., Layers 24/28/32/36) read them!
                if is_idx_src
                    && is_cand_src
                    && let Some(pool) = nvme_kv_pool
                    && !active_candidates[t].is_empty()
                {
                    let cand_bs = cfg.candidate_block_size.max(1);
                    let pool_bs = pool.block_tokens();
                    let cand_len = active_candidates[t].len();
                    let mut selected_blocks = Vec::new();
                    for cb_start in (0..cand_len).step_by(cand_bs) {
                        if active_candidates[t][cb_start] {
                            let cb_end = (cb_start + cand_bs).min(cand_len);
                            let first_b = (cb_start / pool_bs) as u32;
                            let last_b = ((cb_end - 1) / pool_bs) as u32;
                            for b in first_b..=last_b {
                                selected_blocks.push(b);
                            }
                        }
                    }
                    if !selected_blocks.is_empty() {
                        pool.prefetch_blocks(kv_src_layer_id, &selected_blocks);
                    }
                }
            }

            // Record DFly-2 topk_idxs for this token if requested.
            if let Some(ref mut out_list) = dfly2_topk_out {
                if ratio > 0 {
                    out_list.push(active_topk_idxs[t].iter().map(|&i| i as u32).collect());
                } else {
                    out_list.push(Vec::new());
                }
            }

            // Gather all active key slices: SWA ring valid slots + selected compressed keys.
            let win_valid = (pos + 1).min(win);
            let mut key_slices: Vec<&[f32]> = Vec::with_capacity(
                win_valid
                    + if ratio > 0 {
                        active_topk_idxs[t].len()
                    } else {
                        0
                    },
            );
            let win_buf = &layer_states[li].window_kv;
            for s in 0..win_valid {
                key_slices.push(&win_buf[s * hd..(s + 1) * hd]);
            }
            let mut nvme_gathered_f32: Vec<f32> = Vec::new();
            if ratio > 0
                && let Some(kv_src_local) = active_kv_source_local
                && !active_topk_idxs[t].is_empty()
            {
                if let Some(pool) = nvme_kv_pool {
                    let kv_src_layer_id = layer_states[kv_src_local].layer_id;
                    let tok_bytes = pool.format().token_bytes();
                    let topk_u32: Vec<u32> = active_topk_idxs[t]
                        .iter()
                        .map(|&idx| u32::try_from(idx).expect("compressed kv index fits u32"))
                        .collect();
                    let mut raw_buf = vec![0u8; topk_u32.len() * tok_bytes];
                    pool.gather_tokens(kv_src_layer_id, &topk_u32, &mut raw_buf)?;
                    nvme_gathered_f32.resize(topk_u32.len() * hd, 0.0);
                    for (i, chunk) in raw_buf.chunks_exact(tok_bytes).enumerate() {
                        pool.format()
                            .decode_f32_token(chunk, &mut nvme_gathered_f32[i * hd..(i + 1) * hd]);
                    }
                    for i in 0..topk_u32.len() {
                        key_slices.push(&nvme_gathered_f32[i * hd..(i + 1) * hd]);
                    }
                } else {
                    let comp_buf = &layer_states[kv_src_local].compress_kv;
                    for &c_idx in &active_topk_idxs[t] {
                        key_slices.push(&comp_buf[c_idx * hd..(c_idx + 1) * hd]);
                    }
                }
            }

            sparse_attn_single_token(&q, nh, hd, &key_slices, &attn.attn_sink, scale, &mut attn_o);
            grouped_wo_a_wo_b(
                &mut attn_o,
                nh,
                hd,
                inv_freq,
                pos,
                cfg.o_groups,
                cfg.o_lora_rank,
                &attn.wo_a,
                &attn.wo_b,
                &mut out[t * d..(t + 1) * d],
            );
        }

        Ok(())
    }
}
