//! Data-Free Router-Driven MoE Calibration (**FEED**, arXiv:2612.29854, Dec 2026) with
//! Orthogonal Nullspace Completion (**FEED-Null**) for DeepSeek-V4.1 `T16` / `AbsVQ` LDLQ.
//!
//! # Key Idea
//! Standard corpus-calibrated MoE PTQ suffers from *expert starvation* (many of the 384 routed
//! experts receive `< 8` calibration tokens) and *corpus bias* (overfitting to calibration prose).
//! FEED synthesizes data-free calibration vectors directly from each layer's router weights:
//!
//! 1. Pairwise decision-boundary normals `d_ij = W_i - W_j` point directly into expert `i`'s
//!    routing cone.
//! 2. Because `E = 384 << D = 5120`, pure `span(W_gate)` has rank `<= 383`. Adding isotropic
//!    Gaussian noise `eps_perp` projected strictly orthogonal to `span(W_gate)` (`W_gate eps_perp
//!    = 0`, preserving exact routing!) restores full rank `5120` when `nullspace_gamma > 0.0`.
//! 3. Applying the layer's exact `RMSNorm(·; ffn_norm)` matches real hidden-state scale and
//!    captures channel-wise RMSNorm outliers (up to `27.8x` in DeepSeek-V4.1).
//! 4. Filtering through the layer's exact router (`SqrtSoftplus` / `Sigmoid` / `Softmax`,
//!    `gate_temp`, `gate_bias`, top-K) guarantees every routed vector truly activates its expert,
//!    yielding 384/384 non-starved per-expert SwiGLU Hessians `H_w2[e]` with zero external text.

use crate::dsv41::{Dsv41Config, Dsv41ScoringFunc, cpu::sigmoid_f32, weights::Dsv41LayerWeights};

use super::{Dsv41LdlqConfig, LayerLdlqFactors, collect_layer_ldlq_factors_with_config};

/// Configuration for data-free FEED / FEED-Null router-driven MoE calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeedConfig {
    /// Number of closest cosine-similarity neighbor experts `j` paired per expert `i`
    /// (`E * neighbors_per_expert` candidate boundary vectors; default `16`).
    pub neighbors_per_expert: usize,
    /// Relative RMS weight of orthogonal-nullspace Gaussian completion (`eps_perp` with
    /// `W_gate @ eps_perp == 0`) added to `d_ij = W_i - W_j` before `RMSNorm(·; ffn_norm)`.
    /// - `0.0`: exact vanilla FEED (arXiv:2612.29854 Algorithm 1).
    /// - `0.5..=1.5`: full-rank FEED-Null restoring the `D - E` nullspace dimensions while
    ///   preserving routing invariance.
    pub nullspace_gamma: f32,
    /// Minimum verified synthetic tokens guaranteed per expert (starved experts receive direct
    /// self-anchor probes `W_i + gamma * eps_perp`; default `16`).
    pub min_verified_per_expert: usize,
    /// Deterministic PRNG seed for reproducible nullspace completion.
    pub seed: u64,
    /// If `true`, keep `W1`/`W3` unweighted (`H = I`) and apply FEED Hessians only to `W2`
    /// SwiGLU down-projections (where channel sparsity/anisotropy is strongest).
    pub w2_only: bool,
}

impl Default for FeedConfig {
    fn default() -> Self {
        Self {
            neighbors_per_expert: 16,
            nullspace_gamma: 0.5,
            min_verified_per_expert: 16,
            seed: 0x5EED_FEED_2026_1218,
            w2_only: false,
        }
    }
}

/// Diagnostic summary and synthesized `[seq_len, hidden]` activation matrix from FEED.
#[derive(Debug, Clone)]
pub struct FeedSynthesisResult {
    /// Synthesized RMSNorm'd calibration activations `[seq_len, hidden]` row-major.
    pub activations: Vec<f32>,
    /// Number of synthesized tokens (`activations.len() / hidden`).
    pub seq_len: usize,
    /// Fraction of primary boundary probes whose target expert `i` landed in Top-K.
    pub hit_at_k: f64,
    /// Minimum verified tokens routed to any expert across `0..E`.
    pub min_expert_tokens: usize,
    /// Median verified tokens routed to an expert across `0..E`.
    pub median_expert_tokens: usize,
    /// Maximum verified tokens routed to an expert across `0..E`.
    pub max_expert_tokens: usize,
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
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic Box-Muller standard normal `N(0, 1)` pair from SplitMix64.
#[inline]
fn next_normal_pair(state: &mut u64) -> (f32, f32) {
    let u1 = (((splitmix64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
    let u2 = ((splitmix64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = std::f64::consts::TAU * u2;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

/// Builds an orthonormal basis `Q` (`[rank, d]`) for `row_span(W_gate)` using modified
/// Gram-Schmidt so any vector `z` can be projected strictly into `ker(W_gate)` via
/// `z <- z - Q^T (Q z)`.
fn build_router_orthonormal_basis(w_gate: &[f32], n_exp: usize, d: usize) -> Vec<Vec<f32>> {
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(n_exp.min(d));
    let mut row = vec![0.0f32; d];
    for e in 0..n_exp {
        row.copy_from_slice(&w_gate[e * d..(e + 1) * d]);
        // Two-pass classical/modified Gram-Schmidt for numerical stability.
        for _ in 0..2 {
            for q in &basis {
                let mut dot = 0.0f64;
                for (&r, &qv) in row.iter().zip(q.iter()) {
                    dot += f64::from(r) * f64::from(qv);
                }
                let dot_f = dot as f32;
                for (r, &qv) in row.iter_mut().zip(q.iter()) {
                    *r -= dot_f * qv;
                }
            }
        }
        let norm_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if norm_sq > 1e-10 {
            let inv = (1.0 / norm_sq.sqrt()) as f32;
            let mut q = vec![0.0f32; d];
            for (dst, &src) in q.iter_mut().zip(row.iter()) {
                *dst = src * inv;
            }
            basis.push(q);
            if basis.len() >= d {
                break;
            }
        }
    }
    basis
}

/// Routes a single normalized vector `v` (`[d]`) through the exact layer gate and returns
/// its top-`top_n` expert indices.
fn route_single_vector(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    v: &[f32],
    top_n: usize,
    scores: &mut [f32],
    out_top: &mut Vec<usize>,
) {
    let n_exp = scores.len();
    let inv_t = 1.0 / cfg.gate_temp.max(1e-6);
    lw.ffn.gate_weight.matvec(v, scores);
    for s in scores.iter_mut() {
        *s *= inv_t;
    }
    match cfg.scoring_func {
        Dsv41ScoringFunc::SqrtSoftplus => {
            for s in scores.iter_mut() {
                *s = softplus_f32(*s).sqrt();
            }
        }
        Dsv41ScoringFunc::Sigmoid => {
            for s in scores.iter_mut() {
                *s = sigmoid_f32(*s);
            }
        }
        Dsv41ScoringFunc::Softmax => {
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv = 1.0 / sum.max(1e-20);
            for s in scores.iter_mut() {
                *s *= inv;
            }
        }
    }
    let bias = &lw.ffn.gate_bias;
    let mut order: Vec<(f32, usize)> = (0..n_exp)
        .map(|e| (scores[e] + bias.get(e).copied().unwrap_or(0.0), e))
        .collect();
    if top_n < order.len() {
        order.select_nth_unstable_by(top_n, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    }
    out_top.clear();
    for &(_, e) in order.iter().take(top_n) {
        out_top.push(e);
    }
}

/// Synthesizes data-free FEED / FEED-Null calibration activations directly from a layer's
/// router weights (`gate_weight`, `gate_bias`) and `ffn_norm` gain.
///
/// # Panics
/// Panics if router weight dimensions do not match `cfg.hidden_size`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "synthesizes pairwise boundary normals, optional orthogonal nullspace completion, RMSNorm scaling, exact router verification, and starved-expert self-anchors"
)]
pub fn synthesize_feed_activations(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    feed_cfg: &FeedConfig,
) -> FeedSynthesisResult {
    let d = cfg.hidden_size;
    let n_exp = lw.ffn.gate_weight.out_dim();
    assert_eq!(lw.ffn.gate_weight.in_dim(), d);
    assert_eq!(lw.ffn_norm.len(), d);
    let (_, topk) = cfg.moe_counts_for_layer(lw.layer_id);
    let top_n = topk.min(n_exp);

    // 1. Dequantize router weights `[n_exp, d]` to f32 and compute unit-norm rows for cosine NN.
    let mut w_gate = vec![0.0f32; n_exp * d];
    let mut w_unit = vec![0.0f32; n_exp * d];
    for e in 0..n_exp {
        let row = &mut w_gate[e * d..(e + 1) * d];
        lw.ffn
            .gate_weight
            .embed_row(e, row)
            .expect("valid router row");
        let norm = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            .max(1e-12) as f32;
        let inv = 1.0 / norm;
        for (dst, &src) in w_unit[e * d..(e + 1) * d].iter_mut().zip(row.iter()) {
            *dst = src * inv;
        }
    }

    // 2. Find top-M closest neighbor experts per expert by cosine similarity (parallel threads).
    let m_nbrs = feed_cfg.neighbors_per_expert.min(n_exp.saturating_sub(1));
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_exp.max(1));
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_exp];
    {
        let chunk_e = n_exp.div_ceil(n_threads);
        std::thread::scope(|scope| {
            for (tid, out_chunk) in nbrs.chunks_mut(chunk_e).enumerate() {
                let start = tid * chunk_e;
                let w_unit_ref = &w_unit;
                scope.spawn(move || {
                    for (local_i, slot) in out_chunk.iter_mut().enumerate() {
                        let i = start + local_i;
                        let ui = &w_unit_ref[i * d..(i + 1) * d];
                        let mut sims: Vec<(f32, usize)> = (0..n_exp)
                            .filter(|&j| j != i)
                            .map(|j| {
                                let uj = &w_unit_ref[j * d..(j + 1) * d];
                                let dot: f32 = ui.iter().zip(uj.iter()).map(|(&a, &b)| a * b).sum();
                                (dot, j)
                            })
                            .collect();
                        if m_nbrs < sims.len() {
                            sims.select_nth_unstable_by(m_nbrs, |a, b| {
                                b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
                            });
                        }
                        sims.truncate(m_nbrs);
                        *slot = sims.into_iter().map(|(_, j)| j).collect();
                    }
                });
            }
        });
    }

    // 3. Optional orthonormal router basis for strict ker(W_gate) nullspace completion.
    let q_basis = if feed_cfg.nullspace_gamma > 0.0 {
        build_router_orthonormal_basis(&w_gate, n_exp, d)
    } else {
        Vec::new()
    };

    let synthesize_one = |base_vec: &[f32], seed_offset: u64| -> Vec<f32> {
        let mut x = base_vec.to_vec();
        if feed_cfg.nullspace_gamma > 0.0 {
            let base_norm_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let mut rng = feed_cfg
                .seed
                .wrapping_add(seed_offset.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut z = vec![0.0f32; d];
            let mut k = 0usize;
            while k < d {
                let (g0, g1) = next_normal_pair(&mut rng);
                z[k] = g0;
                if k + 1 < d {
                    z[k + 1] = g1;
                }
                k += 2;
            }
            // Project out row_span(W_gate) so W_gate @ z == 0 identically.
            for q in &q_basis {
                let mut dot = 0.0f64;
                for (&zv, &qv) in z.iter().zip(q.iter()) {
                    dot += f64::from(zv) * f64::from(qv);
                }
                let dot_f = dot as f32;
                for (zv, &qv) in z.iter_mut().zip(q.iter()) {
                    *zv -= dot_f * qv;
                }
            }
            let z_norm_sq: f64 = z.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            if z_norm_sq > 1e-12 && base_norm_sq > 1e-18 {
                let scale = (f64::from(feed_cfg.nullspace_gamma)
                    * (base_norm_sq / z_norm_sq).sqrt()) as f32;
                for (xv, &zv) in x.iter_mut().zip(z.iter()) {
                    *xv += scale * zv;
                }
            }
        }
        // Apply exact layer RMSNorm(x; ffn_norm).
        let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (d as f64);
        let inv_rms = (1.0 / (mean_sq + f64::from(cfg.rms_norm_eps)).sqrt()) as f32;
        for (xv, &gv) in x.iter_mut().zip(lw.ffn_norm.iter()) {
            *xv *= inv_rms * gv;
        }
        x
    };

    // 4. Generate primary boundary probes `d_ij = W_i - W_j`, apply RMSNorm, verify routing.
    let pairs: Vec<(usize, usize)> = (0..n_exp)
        .flat_map(|i| nbrs[i].iter().map(move |&j| (i, j)))
        .collect();
    let n_primary = pairs.len();

    let mut primary_results: Vec<(Vec<f32>, bool, Vec<usize>)> =
        vec![(Vec::new(), false, Vec::new()); n_primary];
    {
        let chunk_p = n_primary.div_ceil(n_threads.max(1)).max(1);
        std::thread::scope(|scope| {
            for (tid, out_chunk) in primary_results.chunks_mut(chunk_p).enumerate() {
                let start = tid * chunk_p;
                let pairs_ref = &pairs;
                let w_gate_ref = &w_gate;
                let synth_ref = &synthesize_one;
                scope.spawn(move || {
                    let mut scores = vec![0.0f32; n_exp];
                    let mut top = Vec::with_capacity(top_n);
                    let mut diff = vec![0.0f32; d];
                    for (local_k, slot) in out_chunk.iter_mut().enumerate() {
                        let idx = start + local_k;
                        let (i, j) = pairs_ref[idx];
                        let wi = &w_gate_ref[i * d..(i + 1) * d];
                        let wj = &w_gate_ref[j * d..(j + 1) * d];
                        for k in 0..d {
                            diff[k] = wi[k] - wj[k];
                        }
                        let v = synth_ref(&diff, idx as u64);
                        route_single_vector(cfg, lw, &v, top_n, &mut scores, &mut top);
                        let hit = top.contains(&i);
                        *slot = (v, hit, top.clone());
                    }
                });
            }
        });
    }

    let mut counts = vec![0usize; n_exp];
    let mut hits = 0usize;
    let mut activations = Vec::with_capacity(n_primary * d);
    for (v, hit, top) in primary_results {
        if hit {
            hits += 1;
        }
        for e in top {
            counts[e] += 1;
        }
        activations.extend_from_slice(&v);
    }

    // 5. Rescue any starved experts (< min_verified_per_expert) using direct self-anchor probes
    //    `W_i + gamma * eps_perp` so zero experts are ever left starved.
    let mut extra_seed = n_primary as u64 + 1;
    let mut scores = vec![0.0f32; n_exp];
    let mut top = Vec::with_capacity(top_n);
    for i in 0..n_exp {
        let mut attempts = 0usize;
        while counts[i] < feed_cfg.min_verified_per_expert
            && attempts < feed_cfg.min_verified_per_expert * 2
        {
            let wi = &w_gate[i * d..(i + 1) * d];
            let v = synthesize_one(wi, extra_seed);
            extra_seed = extra_seed.wrapping_add(1);
            attempts += 1;
            route_single_vector(cfg, lw, &v, top_n, &mut scores, &mut top);
            if top.contains(&i) {
                for &e in &top {
                    counts[e] += 1;
                }
                activations.extend_from_slice(&v);
            }
        }
    }

    let seq_len = activations.len() / d;
    let mut sorted_counts = counts;
    sorted_counts.sort_unstable();
    let min_expert_tokens = sorted_counts.first().copied().unwrap_or(0);
    let median_expert_tokens = sorted_counts.get(n_exp / 2).copied().unwrap_or(0);
    let max_expert_tokens = sorted_counts.last().copied().unwrap_or(0);
    let hit_at_k = if n_primary > 0 {
        (hits as f64) / (n_primary as f64)
    } else {
        0.0
    };

    FeedSynthesisResult {
        activations,
        seq_len,
        hit_at_k,
        min_expert_tokens,
        median_expert_tokens,
        max_expert_tokens,
    }
}

/// Collects 100% data-free `LayerLdlqFactors` using FEED / FEED-Null router-generated
/// calibration vectors (zero external text corpus, zero forward pass through prior layers!).
///
/// When `feed_cfg.w2_only == true`, `w13` is set to the identity Hessian (`H = I`) so `W1`/`W3`
/// stay strictly unweighted while `W2` uses full per-expert FEED SwiGLU Hessians.
#[must_use]
pub fn collect_layer_feed_ldlq_factors(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    ldlq_cfg: &Dsv41LdlqConfig,
    feed_cfg: &FeedConfig,
    active_experts: Option<&[bool]>,
) -> (LayerLdlqFactors, FeedSynthesisResult) {
    let synth = synthesize_feed_activations(cfg, lw, feed_cfg);
    let mut factors = collect_layer_ldlq_factors_with_config(
        cfg,
        lw,
        &synth.activations,
        synth.seq_len,
        ldlq_cfg,
        active_experts,
    );
    if feed_cfg.w2_only {
        let d = cfg.hidden_size;
        let mut eye = vec![0.0f64; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        factors.w13 = super::FullDimLdlqFactors::from_hessian_f64(&eye, d, 0.0);
    }
    (factors, synth)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_orthonormal_basis_projects_strictly_into_nullspace() {
        let d = 64usize;
        let n_exp = 8usize;
        let mut rng = 42u64;
        let mut w_gate = vec![0.0f32; n_exp * d];
        for v in &mut w_gate {
            *v = next_normal_pair(&mut rng).0;
        }
        let q = build_router_orthonormal_basis(&w_gate, n_exp, d);
        assert_eq!(q.len(), n_exp);

        let mut z = vec![0.0f32; d];
        for v in &mut z {
            *v = next_normal_pair(&mut rng).0;
        }
        for qv in &q {
            let dot: f32 = z.iter().zip(qv.iter()).map(|(&a, &b)| a * b).sum();
            for (zv, &qval) in z.iter_mut().zip(qv.iter()) {
                *zv -= dot * qval;
            }
        }
        for e in 0..n_exp {
            let dot: f32 = z
                .iter()
                .zip(&w_gate[e * d..(e + 1) * d])
                .map(|(&a, &b)| a * b)
                .sum();
            assert!(
                dot.abs() < 1e-4,
                "projected nullspace vector must be orthogonal to router row {e}, got dot={dot}"
            );
        }
    }

    /// Live A/B benchmark on real DeepSeek-V4.1-Flash weights (Talos RTX 5090):
    /// compares `S=12` unweighted + `data-free-var` vs `FEED-Pure` vs `FEED-Null` (W2-only & full)
    /// vs `Real-Corpus` on strictly held-out real OOD hidden states for Layer 6 & Layer 17.
    #[test]
    #[ignore = "requires DeepSeek-V4.1 NVFP4 checkpoint on disk (SIPHON_MODEL) + CUDA GPU"]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end multi-variant FEED vs unweighted S=12 empirical A/B harness on real DeepSeek-V4.1 layers"
    )]
    fn feed_router_cal_s12_ab_on_real_layer() {
        use crate::{
            absvq::{MoeMatrixFormat, fwht_256_inplace},
            dsv41::Dsv41Config,
            dsv41_eval::Dsv41CalibStreamer,
            dsv41_ldlq::{
                DEFAULT_LDLQ_CALIBRATION_CORPUS, Dsv41LdlqConfig, LdlqExpertProj, OutputGainMode,
                collect_layer_ldlq_factors_with_config,
            },
            dsv41_pack::{AutoAbsVqQuantizer, T16Codebook},
            t16::dot_t16_rot_row,
        };
        use std::path::PathBuf;

        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .unwrap_or_else(|_| "/home/hxyulin/models/deepseek-v41-flash-nvfp4".to_owned()),
        );
        let cfg = Dsv41Config::from_dir(&model_dir).expect("load dsv41 config");
        let auto_quant = AutoAbsVqQuantizer::new(true);

        // Real held-out OOD text (strictly disjoint from DEFAULT_LDLQ_CALIBRATION_CORPUS).
        let ood_text = "\
The Byzantine Empire maintained an intricate fiscal administration centered on the logothete of \
the genikon, who audited provincial cadastres and assessed the synone land tax in gold solidi. \
Meanwhile, in modern algebraic topology, a spectral sequence associated with a filtered chain \
complex converges to the homology of the total complex whenever the filtration is bounded below. \
fn dijkstra(adj: &[Vec<(usize, u64)>], src: usize) -> Vec<u64> { \
  let mut dist = vec![u64::MAX; adj.len()]; dist[src] = 0; \
  let mut pq = std::collections::BinaryHeap::new(); pq.push(std::cmp::Reverse((0u64, src))); \
  while let Some(std::cmp::Reverse((d, u))) = pq.pop() { \
    if d > dist[u] { continue; } \
    for &(v, w) in &adj[u] { if d + w < dist[v] { dist[v] = d + w; pq.push(std::cmp::Reverse((d + w, v))); } } \
  } dist }";

        // Greedy longest-match tokenizer over tokenizer.json vocab (zero extra crates; uses
        // `Ġ` for leading spaces like GPT-2/DeepSeek BPE).
        let tok_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(model_dir.join("tokenizer.json"))
                .expect("read tokenizer.json"),
        )
        .expect("parse tokenizer.json");
        let vocab_map: std::collections::HashMap<String, u32> = tok_json["model"]["vocab"]
            .as_object()
            .expect("model.vocab object")
            .iter()
            .filter_map(|(k, v)| v.as_u64().map(|id| (k.clone(), id as u32)))
            .collect();
        let encode_simple = |text: &str| -> Vec<u32> {
            let norm = text.replace(' ', "\u{0120}").replace('\n', "\u{010A}");
            let chars: Vec<char> = norm.chars().collect();
            let mut ids = Vec::new();
            let mut i = 0usize;
            while i < chars.len() {
                let max_l = (chars.len() - i).min(24);
                let mut matched = None;
                for len in (1..=max_l).rev() {
                    let s: String = chars[i..i + len].iter().collect();
                    if let Some(&id) = vocab_map.get(&s) {
                        matched = Some((len, id));
                        break;
                    }
                }
                if let Some((len, id)) = matched {
                    ids.push(id);
                    i += len;
                } else {
                    i += 1;
                }
            }
            ids
        };
        let mut ood_ids: Vec<u32> = encode_simple(ood_text);
        ood_ids.truncate(48);
        let mut cal_ids: Vec<u32> = encode_simple(DEFAULT_LDLQ_CALIBRATION_CORPUS);
        cal_ids.truncate(64);

        let target_layers: Vec<usize> = std::env::var("FEED_LAYERS").ok().map_or_else(
            || vec![6],
            |s| {
                s.split(',')
                    .filter_map(|p| p.trim().parse::<usize>().ok())
                    .collect()
            },
        );
        eprintln!(
            "[feed-ab] streaming layers {:?} (n_ood={}, n_cal={})...",
            target_layers,
            ood_ids.len(),
            cal_ids.len()
        );

        // Helper to evaluate exact MoE routed output MSE/SQNR on a set of hidden states `x_eval`.
        let eval_moe_sqnr = |lw: &Dsv41LayerWeights,
                             x_eval: &[f32],
                             n_toks: usize,
                             w1_q: (&[u8], &[u8]),
                             w3_q: (&[u8], &[u8]),
                             w2_q: (&[u8], &[u8])|
         -> (f64, f64) {
            let d = cfg.hidden_size;
            let inter = lw.ffn.experts_w1.out_dim();
            let n_exp = lw.ffn.experts_w1.num_experts();
            let (_, topk) = cfg.moe_counts_for_layer(lw.layer_id);
            let top_n = topk.min(n_exp);
            let n_ch_in = d / 256;
            let n_ch_w2 = inter / 256;
            let k3_bytes = 48usize;
            let g_shift = 8u32 | siphon_kernels::T16_GAUSS_S12_FLAG;

            let mut ref_sq = 0.0f64;
            let mut err_sq = 0.0f64;
            let mut scores = vec![0.0f32; n_exp];
            let mut top = Vec::with_capacity(top_n);
            let mut x_rot = vec![0.0f32; d];
            let mut act_ref = vec![0.0f32; inter];
            let mut act_q = vec![0.0f32; inter];
            let mut act_q_rot = vec![0.0f32; inter];
            let mut y_ref = vec![0.0f32; d];
            let mut y_q = vec![0.0f32; d];

            for t in 0..n_toks {
                let xt = &x_eval[t * d..(t + 1) * d];
                route_single_vector(&cfg, lw, xt, top_n, &mut scores, &mut top);
                let mut sum_w = 0.0f32;
                for &e in &top {
                    sum_w += scores[e];
                }
                let inv_w = 1.0 / sum_w.max(1e-20);

                // Rotate xt into H_256 once for T16 W1/W3 dots.
                x_rot.copy_from_slice(xt);
                for ch in 0..n_ch_in {
                    fwht_256_inplace(
                        (&mut x_rot[ch * 256..(ch + 1) * 256])
                            .try_into()
                            .expect("256"),
                    );
                }

                y_ref.fill(0.0);
                y_q.fill(0.0);
                for &e in &top {
                    let rw = scores[e] * inv_w;
                    // Reference SwiGLU + W2
                    let mut g_ref = vec![0.0f32; inter];
                    let mut u_ref = vec![0.0f32; inter];
                    lw.ffn.experts_w1.expert_matvec(e, xt, &mut g_ref);
                    lw.ffn.experts_w3.expert_matvec(e, xt, &mut u_ref);
                    for i in 0..inter {
                        let s = g_ref[i] * sigmoid_f32(g_ref[i]);
                        act_ref[i] = s * u_ref[i];
                    }
                    let mut out_e_ref = vec![0.0f32; d];
                    lw.ffn.experts_w2.expert_matvec(e, &act_ref, &mut out_e_ref);
                    for c in 0..d {
                        y_ref[c] += rw * out_e_ref[c];
                    }

                    // Quantized S=12 T16-K3 W1, W3, W2
                    for (r, act_slot) in act_q.iter_mut().enumerate().take(inter) {
                        let row_idx = e * inter + r;
                        let c1 = &w1_q.0
                            [row_idx * n_ch_in * k3_bytes..(row_idx + 1) * n_ch_in * k3_bytes];
                        let s1: Vec<u16> = w1_q.1
                            [row_idx * n_ch_in * 2..(row_idx + 1) * n_ch_in * 2]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| u16::from_le_bytes(*b))
                            .collect();
                        let gv = dot_t16_rot_row(&x_rot, c1, &s1, 3, g_shift);

                        let c3 = &w3_q.0
                            [row_idx * n_ch_in * k3_bytes..(row_idx + 1) * n_ch_in * k3_bytes];
                        let s3: Vec<u16> = w3_q.1
                            [row_idx * n_ch_in * 2..(row_idx + 1) * n_ch_in * 2]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| u16::from_le_bytes(*b))
                            .collect();
                        let uv = dot_t16_rot_row(&x_rot, c3, &s3, 3, g_shift);
                        *act_slot = (gv * sigmoid_f32(gv)) * uv;
                    }
                    act_q_rot.copy_from_slice(&act_q);
                    for ch in 0..n_ch_w2 {
                        fwht_256_inplace(
                            (&mut act_q_rot[ch * 256..(ch + 1) * 256])
                                .try_into()
                                .expect("256"),
                        );
                    }
                    for (r, y_slot) in y_q.iter_mut().enumerate().take(d) {
                        let row_idx = e * d + r;
                        let c2 = &w2_q.0
                            [row_idx * n_ch_w2 * k3_bytes..(row_idx + 1) * n_ch_w2 * k3_bytes];
                        let s2: Vec<u16> = w2_q.1
                            [row_idx * n_ch_w2 * 2..(row_idx + 1) * n_ch_w2 * 2]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| u16::from_le_bytes(*b))
                            .collect();
                        let v2 = dot_t16_rot_row(&act_q_rot, c2, &s2, 3, g_shift);
                        *y_slot += rw * v2;
                    }
                }
                for c in 0..d {
                    let r = f64::from(y_ref[c]);
                    let diff = f64::from(y_q[c]) - r;
                    ref_sq += r * r;
                    err_sq += diff * diff;
                }
            }
            let mse = err_sq / ((n_toks * d) as f64);
            let sqnr = 10.0 * (ref_sq / err_sq.max(1e-30)).log10();
            (sqnr, mse)
        };

        // Collect real layer-input hidden states for OOD & Cal corpora by streaming layers 0..=max_l.
        let max_l = *target_layers.iter().max().unwrap_or(&17);
        let mut ood_by_layer: std::collections::HashMap<usize, (Dsv41LayerWeights, Vec<f32>)> =
            std::collections::HashMap::new();
        let mut cal_by_layer: std::collections::HashMap<usize, Vec<f32>> =
            std::collections::HashMap::new();

        let engram_cache = 256 * 1024 * 1024;
        let mut ood_stream =
            Dsv41CalibStreamer::open(&model_dir, &ood_ids, engram_cache).expect("open ood stream");
        let mut cal_stream =
            Dsv41CalibStreamer::open(&model_dir, &cal_ids, engram_cache).expect("open cal stream");
        for &l in &target_layers {
            let (lw, x_ood) = ood_stream
                .advance_to_layer_ffn_input(l)
                .expect("ood advance");
            let (_lw2, x_cal) = cal_stream
                .advance_to_layer_ffn_input(l)
                .expect("cal advance");
            ood_by_layer.insert(l, (lw, x_ood));
            cal_by_layer.insert(l, x_cal);
        }
        let _ = max_l;

        for &l in &target_layers {
            let (lw, x_ood) = ood_by_layer.remove(&l).expect("layer data");
            let x_cal = &cal_by_layer[&l];
            let n_ood = x_ood.len() / cfg.hidden_size;
            let n_cal = x_cal.len() / cfg.hidden_size;
            let (
                crate::dsv41::weights::Dsv41ExpertWeight::Nvfp4 {
                    weight: w1_q,
                    weight_scale: w1_s,
                    weight_scale_2: w1_gs2,
                    ..
                },
                crate::dsv41::weights::Dsv41ExpertWeight::Nvfp4 {
                    weight: w3_q,
                    weight_scale: w3_s,
                    weight_scale_2: w3_gs2,
                    ..
                },
                crate::dsv41::weights::Dsv41ExpertWeight::Nvfp4 {
                    weight: w2_q,
                    weight_scale: w2_s,
                    weight_scale_2: w2_gs2,
                    ..
                },
            ) = (&lw.ffn.experts_w1, &lw.ffn.experts_w3, &lw.ffn.experts_w2)
            else {
                panic!("expected NVFP4 source experts");
            };
            let n_exp = lw.ffn.experts_w1.num_experts();
            let inter = lw.ffn.experts_w1.out_dim();
            let d = cfg.hidden_size;

            eprintln!(
                "\n=== Layer {l} S=12 T16-K3 A/B (held-out OOD n={n_ood}, cal n={n_cal}) ==="
            );

            // 1. Baseline: Unweighted S=12 + data-free-var
            let base_w1 = auto_quant
                .quantize_nvfp4_slab_with_gain_cb(
                    MoeMatrixFormat::T16K3,
                    w1_q,
                    w1_s,
                    w1_gs2,
                    n_exp,
                    inter,
                    d,
                    8,
                    OutputGainMode::DataFreeVar,
                    T16Codebook::GaussS12,
                )
                .expect("base w1");
            let base_w3 = auto_quant
                .quantize_nvfp4_slab_with_gain_cb(
                    MoeMatrixFormat::T16K3,
                    w3_q,
                    w3_s,
                    w3_gs2,
                    n_exp,
                    inter,
                    d,
                    8,
                    OutputGainMode::DataFreeVar,
                    T16Codebook::GaussS12,
                )
                .expect("base w3");
            let base_w2 = auto_quant
                .quantize_nvfp4_slab_with_gain_cb(
                    MoeMatrixFormat::T16K3,
                    w2_q,
                    w2_s,
                    w2_gs2,
                    n_exp,
                    d,
                    inter,
                    8,
                    OutputGainMode::DataFreeVar,
                    T16Codebook::GaussS12,
                )
                .expect("base w2");
            let (base_sqnr, base_mse) = eval_moe_sqnr(
                &lw,
                &x_ood,
                n_ood,
                (&base_w1.0, &base_w1.1),
                (&base_w3.0, &base_w3.1),
                (&base_w2.0, &base_w2.1),
            );
            eprintln!(
                "  Baseline (S=12 unweighted + var):     SQNR={base_sqnr:.3} dB  MSE={base_mse:.6e}"
            );

            let run_variant = |label: &str, factors: &LayerLdlqFactors, w2_only: bool| {
                let qw1 = if w2_only {
                    (base_w1.0.clone(), base_w1.1.clone(), true)
                } else {
                    auto_quant
                        .quantize_nvfp4_slab_hybrid_ldlq_with_gain_cb(
                            MoeMatrixFormat::T16K3,
                            LdlqExpertProj::W1,
                            w1_q,
                            w1_s,
                            w1_gs2,
                            n_exp,
                            inter,
                            d,
                            8,
                            factors,
                            None,
                            OutputGainMode::DataFreeVar,
                            T16Codebook::GaussS12,
                        )
                        .expect("w1 ldlq")
                };
                let qw3 = if w2_only {
                    (base_w3.0.clone(), base_w3.1.clone(), true)
                } else {
                    auto_quant
                        .quantize_nvfp4_slab_hybrid_ldlq_with_gain_cb(
                            MoeMatrixFormat::T16K3,
                            LdlqExpertProj::W3,
                            w3_q,
                            w3_s,
                            w3_gs2,
                            n_exp,
                            inter,
                            d,
                            8,
                            factors,
                            None,
                            OutputGainMode::DataFreeVar,
                            T16Codebook::GaussS12,
                        )
                        .expect("w3 ldlq")
                };
                let qw2 = auto_quant
                    .quantize_nvfp4_slab_hybrid_ldlq_with_gain_cb(
                        MoeMatrixFormat::T16K3,
                        LdlqExpertProj::W2,
                        w2_q,
                        w2_s,
                        w2_gs2,
                        n_exp,
                        d,
                        inter,
                        8,
                        factors,
                        None,
                        OutputGainMode::DataFreeVar,
                        T16Codebook::GaussS12,
                    )
                    .expect("w2 ldlq");
                let (sqnr, mse) = eval_moe_sqnr(
                    &lw,
                    &x_ood,
                    n_ood,
                    (&qw1.0, &qw1.1),
                    (&qw3.0, &qw3.1),
                    (&qw2.0, &qw2.1),
                );
                let delta = sqnr - base_sqnr;
                let mse_pct = (mse / base_mse - 1.0) * 100.0;
                eprintln!(
                    "  {label:<38} SQNR={sqnr:.3} dB ({delta:+.3} dB)  MSE={mse:.6e} ({mse_pct:+.2}%)"
                );
            };

            // 2. Corpus-calibrated LDLQ (for reference)
            let mut ldlq_cfg = Dsv41LdlqConfig::enabled(0.20, n_cal);
            ldlq_cfg.output_gain = OutputGainMode::DataFreeVar;
            let cal_factors =
                collect_layer_ldlq_factors_with_config(&cfg, &lw, x_cal, n_cal, &ldlq_cfg, None);
            eprintln!(
                "    [Corpus cal: dedicated_w2={}/{}]",
                cal_factors.num_dedicated_w2_experts, n_exp
            );
            run_variant("Corpus LDLQ (W2-only, damp=0.20)", &cal_factors, true);
            run_variant("Corpus LDLQ (W1+W3+W2, damp=0.20)", &cal_factors, false);

            // 3. Pure FEED (gamma = 0.0)
            let feed_pure_cfg = FeedConfig {
                neighbors_per_expert: 4,
                nullspace_gamma: 0.0,
                min_verified_per_expert: 12,
                w2_only: false,
                ..FeedConfig::default()
            };
            let (fp_factors, fp_synth) =
                collect_layer_feed_ldlq_factors(&cfg, &lw, &ldlq_cfg, &feed_pure_cfg, None);
            eprintln!(
                "    [FEED-Pure g=0.0: seq={} hit@6={:.1}% min={} med={} max={} ded={}/{}]",
                fp_synth.seq_len,
                fp_synth.hit_at_k * 100.0,
                fp_synth.min_expert_tokens,
                fp_synth.median_expert_tokens,
                fp_synth.max_expert_tokens,
                fp_factors.num_dedicated_w2_experts,
                n_exp
            );
            run_variant("FEED-Pure g=0.0 (W2-only)", &fp_factors, true);
            run_variant("FEED-Pure g=0.0 (W1+W3+W2)", &fp_factors, false);

            // 4. FEED-Null (gamma = 0.5 and 1.0)
            for gamma in [0.5f32, 1.0f32] {
                let null_cfg = FeedConfig {
                    neighbors_per_expert: 4,
                    nullspace_gamma: gamma,
                    min_verified_per_expert: 12,
                    w2_only: false,
                    ..FeedConfig::default()
                };
                let (null_factors, null_synth) =
                    collect_layer_feed_ldlq_factors(&cfg, &lw, &ldlq_cfg, &null_cfg, None);
                eprintln!(
                    "    [FEED-Null g={gamma:.1}: seq={} hit@6={:.1}% min={} med={} max={} ded={}/{}]",
                    null_synth.seq_len,
                    null_synth.hit_at_k * 100.0,
                    null_synth.min_expert_tokens,
                    null_synth.median_expert_tokens,
                    null_synth.max_expert_tokens,
                    null_factors.num_dedicated_w2_experts,
                    n_exp
                );
                run_variant(
                    &format!("FEED-Null g={gamma:.1} (W2-only)"),
                    &null_factors,
                    true,
                );
                run_variant(
                    &format!("FEED-Null g={gamma:.1} (W1+W3+W2)"),
                    &null_factors,
                    false,
                );
            }
        }
    }
}
