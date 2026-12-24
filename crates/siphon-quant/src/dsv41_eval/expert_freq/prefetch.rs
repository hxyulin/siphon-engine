//! 3-rung lookahead expert prefetch probe (Rung 0 Direct, Rung 1 Dual Ridge, Rung 2 MLP).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use siphon_runtime::dsv41::{Dsv41ScoringFunc, weights::Dsv41LinearWeight};

/// Candidate top-K prefetch widths evaluated across all lookahead rungs.
pub const PREFETCH_K_VALUES: [usize; 3] = [6, 12, 18];

/// Candidate layer lookahead leads (`l - lead -> l`).
pub const PREFETCH_LEADS: [usize; 3] = [1, 2, 3];

/// Representative decoder layers where Rung 2 (2-layer MLP) is trained.
pub const RUNG2_MLP_LAYERS: [usize; 4] = [5, 17, 28, 36];

const RUNG2_MLP_HIDDEN: usize = 128;
const RUNG2_MLP_EPOCHS: usize = 25;

/// Recall metrics for one `(rung, lead, k)` lookahead prefetch evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchRecallAtK {
    pub k: usize,
    pub topk_recall: f64,
    pub lru50_miss_recall: f64,
    pub lru60_miss_recall: f64,
}

/// Lookahead prefetch evaluation result for a single `(layer_id, lead, rung)` triple.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerPrefetchProbe {
    pub layer_id: usize,
    pub lead: usize,
    pub rung: String,
    pub eval_tokens: usize,
    pub recall_at_k: Vec<PrefetchRecallAtK>,
}

/// Aggregate summary of a lookahead prefetch rung across all evaluated layers for one `lead`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchRungSummary {
    pub rung: String,
    pub lead: usize,
    pub num_layers_eval: usize,
    pub recall_at_k: Vec<PrefetchRecallAtK>,
}

/// Complete 3-rung lookahead prefetch probe report attached to [`super::ExpertFreqProfile`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchProbeReport {
    pub subsample_tokens: usize,
    pub train_tokens: usize,
    pub test_tokens: usize,
    pub ridge_rel_lambda: f64,
    pub summaries: Vec<PrefetchRungSummary>,
    pub per_layer: Vec<LayerPrefetchProbe>,
}

/// Returns deterministically strided token indices in `0..seq_len` of length `seq_len.min(target_n)`.
#[must_use]
pub fn strided_subsample_indices(seq_len: usize, target_n: usize) -> Vec<usize> {
    let n = seq_len.min(target_n);
    if n == 0 {
        return Vec::new();
    }
    if n == seq_len {
        return (0..seq_len).collect();
    }
    (0..n).map(|i| (i * seq_len) / n).collect()
}

fn cpu_worker_count() -> usize {
    std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(32)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .fold(0.0f32, |acc, (&x, &y)| x.mul_add(y, acc))
}

fn par_chunks_mut<T: Send, F>(buf: &mut [T], n_rows: usize, stride: usize, f: F)
where
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    if n_rows == 0 || stride == 0 {
        return;
    }
    let n_threads = cpu_worker_count().min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);
    let f_ref = &f;
    std::thread::scope(|s| {
        for (tid, chunk) in buf.chunks_mut(rows_per_t * stride).enumerate() {
            let r0 = tid * rows_per_t;
            let nr = chunk.len() / stride;
            s.spawn(move || f_ref(r0, nr, chunk));
        }
    });
}

/// Computes exact DeepSeek-V4.1 router selection scores (`scoring(gate_weight @ x / gate_temp) +
/// gate_bias`) on CPU in parallel for a batch `x_batch` (`[n_tok, d]`), returning `[n_tok, n_exp]`.
#[must_use]
pub fn compute_router_selection_scores_cpu(
    x_batch: &[f32],
    n_tok: usize,
    d: usize,
    gate_weight: &Dsv41LinearWeight,
    gate_bias: &[f32],
    gate_temp: f32,
    scoring: Dsv41ScoringFunc,
) -> Vec<f32> {
    let n_exp = gate_weight.out_dim();
    let mut scores = vec![0.0f32; n_tok * n_exp];
    if n_tok == 0 || n_exp == 0 {
        return scores;
    }
    let dense_w_f32: Option<Vec<f32>> = match gate_weight {
        Dsv41LinearWeight::Fp32 { data, .. } => Some(data.clone()),
        Dsv41LinearWeight::Bf16 { data, .. } => Some(
            data.iter()
                .map(|&b| f32::from_bits(u32::from(b) << 16))
                .collect(),
        ),
        Dsv41LinearWeight::Fp8B32Ue8m0 { .. } | Dsv41LinearWeight::Nvfp4 { .. } => None,
    };
    let inv_t = if (gate_temp - 1.0).abs() < 1e-7 {
        1.0
    } else {
        1.0 / gate_temp.max(1.0e-6)
    };
    let w_ref = dense_w_f32.as_deref();
    par_chunks_mut(&mut scores, n_tok, n_exp, |row0, n_rows, out_chunk| {
        for r in 0..n_rows {
            let xr = &x_batch[(row0 + r) * d..(row0 + r + 1) * d];
            let dst = &mut out_chunk[r * n_exp..(r + 1) * n_exp];
            if let Some(w) = w_ref {
                for (e, out_e) in dst.iter_mut().enumerate() {
                    *out_e = dot_f32(&w[e * d..(e + 1) * d], xr) * inv_t;
                }
            } else {
                gate_weight.matvec(xr, dst);
                for v in dst.iter_mut() {
                    *v *= inv_t;
                }
            }
            match scoring {
                Dsv41ScoringFunc::SqrtSoftplus => {
                    for v in dst.iter_mut() {
                        *v = (if *v > 20.0 { *v } else { v.exp().ln_1p() }).sqrt();
                    }
                }
                Dsv41ScoringFunc::Sigmoid => {
                    for v in dst.iter_mut() {
                        *v = 1.0 / (1.0 + (-*v).exp());
                    }
                }
                Dsv41ScoringFunc::Softmax => {
                    let max_v = dst.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for v in dst.iter_mut() {
                        *v = (*v - max_v).exp();
                        sum += *v;
                    }
                    let inv_s = 1.0 / sum.max(1e-20);
                    for v in dst.iter_mut() {
                        *v *= inv_s;
                    }
                }
            }
            for (v, &b) in dst.iter_mut().zip(gate_bias) {
                *v += b;
            }
        }
    });
    scores
}

/// Evaluates predicted expert scores (`[n_eval, num_experts]`) against ground-truth `true_topk`
/// and exact LRU cache-miss flags at 50% and 60% residency across `k_values`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "compares predicted scores against ground-truth topk and two LRU miss flag masks"
)]
pub fn evaluate_prefetch_predictions(
    pred_scores: &[f32],
    true_topk: &[u32],
    miss50_flags: &[bool],
    miss60_flags: &[bool],
    n_eval: usize,
    num_experts: usize,
    topk: usize,
    k_values: &[usize],
) -> Vec<PrefetchRecallAtK> {
    if n_eval == 0 || num_experts == 0 || topk == 0 || k_values.is_empty() {
        return k_values
            .iter()
            .map(|&k| PrefetchRecallAtK {
                k,
                topk_recall: 0.0,
                lru50_miss_recall: 0.0,
                lru60_miss_recall: 0.0,
            })
            .collect();
    }
    let max_k = k_values
        .iter()
        .copied()
        .max()
        .unwrap_or(topk)
        .min(num_experts);
    let (mut topk_hits, mut miss50_hits, mut miss60_hits) = (
        vec![0u64; k_values.len()],
        vec![0u64; k_values.len()],
        vec![0u64; k_values.len()],
    );
    let (mut topk_total, mut miss50_total, mut miss60_total) = (0u64, 0u64, 0u64);
    let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(num_experts);
    let mut rank_pos = vec![usize::MAX; num_experts];

    for i in 0..n_eval {
        ranked.clear();
        ranked.extend(
            pred_scores[i * num_experts..(i + 1) * num_experts]
                .iter()
                .copied()
                .enumerate(),
        );
        let cmp =
            |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if max_k < num_experts {
            ranked.select_nth_unstable_by(max_k - 1, cmp);
            ranked[..max_k].sort_unstable_by(cmp);
        } else {
            ranked.sort_unstable_by(cmp);
        }
        for (pos, &(eid, _)) in ranked[..max_k].iter().enumerate() {
            rank_pos[eid] = pos;
        }
        let t0 = i * topk;
        for j in 0..topk {
            let pos = rank_pos
                .get(true_topk[t0 + j] as usize)
                .copied()
                .unwrap_or(usize::MAX);
            let m50 = miss50_flags.get(t0 + j).copied().unwrap_or(false);
            let m60 = miss60_flags.get(t0 + j).copied().unwrap_or(false);
            topk_total += 1;
            miss50_total += u64::from(m50);
            miss60_total += u64::from(m60);
            for (ki, &k) in k_values.iter().enumerate() {
                if pos < k {
                    topk_hits[ki] += 1;
                    miss50_hits[ki] += u64::from(m50);
                    miss60_hits[ki] += u64::from(m60);
                }
            }
        }
        for &(eid, _) in &ranked[..max_k] {
            rank_pos[eid] = usize::MAX;
        }
    }
    let ratio = |h: u64, t: u64, empty: f64| {
        if t == 0 {
            empty
        } else {
            (h as f64) / (t as f64)
        }
    };
    k_values
        .iter()
        .enumerate()
        .map(|(ki, &k)| PrefetchRecallAtK {
            k,
            topk_recall: ratio(topk_hits[ki], topk_total, 0.0),
            lru50_miss_recall: ratio(miss50_hits[ki], miss50_total, 1.0),
            lru60_miss_recall: ratio(miss60_hits[ki], miss60_total, 1.0),
        })
        .collect()
}

/// Precomputed Woodbury / dual ridge factorization for one source layer's subsampled FFN inputs.
#[derive(Debug, Clone)]
pub struct DualRidgeSource {
    n_train: usize,
    n_test: usize,
    chol_l: Vec<f64>,
    k_test: Vec<f32>,
}

impl DualRidgeSource {
    /// Builds and factorizes the dual ridge Gram matrix from `x_all` (`[(n_train + n_test) * d]`).
    #[must_use]
    pub fn fit(x_all: &[f32], n_train: usize, n_test: usize, d: usize, rel_lambda: f64) -> Self {
        let mut x_mean = vec![0.0f64; d];
        for row in x_all[..n_train * d].chunks_exact(d) {
            for (m, &v) in x_mean.iter_mut().zip(row) {
                *m += f64::from(v);
            }
        }
        let inv_n = 1.0 / (n_train.max(1) as f64);
        let x_mean_f32: Vec<f32> = x_mean.into_iter().map(|v| (v * inv_n) as f32).collect();
        let center = |src: &[f32]| -> Vec<f32> {
            src.chunks_exact(d)
                .flat_map(|row| row.iter().zip(&x_mean_f32).map(|(&v, &m)| v - m))
                .collect()
        };
        let (centered_train, centered_test) = (
            center(&x_all[..n_train * d]),
            center(&x_all[n_train * d..(n_train + n_test) * d]),
        );

        let mut gram = vec![0.0f64; n_train * n_train];
        par_chunks_mut(&mut gram, n_train, n_train, |r0, _nr, g_chunk| {
            for (dr, out_row) in g_chunk.chunks_exact_mut(n_train).enumerate() {
                let i = r0 + dr;
                let xi = &centered_train[i * d..(i + 1) * d];
                for (j, dst) in out_row[..=i].iter_mut().enumerate() {
                    *dst = f64::from(dot_f32(xi, &centered_train[j * d..(j + 1) * d]));
                }
            }
        });
        let trace: f64 = (0..n_train).map(|i| gram[i * n_train + i]).sum();
        let lambda = rel_lambda.max(1e-6) * (trace / (n_train.max(1) as f64)).max(1e-6);
        crate::dsv41_ldlq_linalg::cholesky_panel_lower_f64(&mut gram, n_train, lambda);

        let mut k_test = vec![0.0f32; n_test * n_train];
        par_chunks_mut(&mut k_test, n_test, n_train, |r0, _nr, k_chunk| {
            for (dr, out_row) in k_chunk.chunks_exact_mut(n_train).enumerate() {
                let xi = &centered_test[(r0 + dr) * d..(r0 + dr + 1) * d];
                for (j, dst) in out_row.iter_mut().enumerate() {
                    *dst = dot_f32(xi, &centered_train[j * d..(j + 1) * d]);
                }
            }
        });
        Self {
            n_train,
            n_test,
            chol_l: gram,
            k_test,
        }
    }

    /// Computes exact OOD closed-form dual ridge predictions `Y_pred_test` (`[n_test, n_out]`).
    #[must_use]
    pub fn predict_test(&self, y_train: &[f32], n_out: usize) -> Vec<f32> {
        let (n_train, n_test) = (self.n_train, self.n_test);
        if n_train == 0 || n_test == 0 || n_out == 0 {
            return vec![0.0f32; n_test * n_out];
        }
        let mut y_mean = vec![0.0f64; n_out];
        for row in y_train[..n_train * n_out].chunks_exact(n_out) {
            y_mean
                .iter_mut()
                .zip(row)
                .for_each(|(m, &v)| *m += f64::from(v));
        }
        let inv_n = 1.0 / (n_train as f64);
        for m in &mut y_mean {
            *m *= inv_n;
        }
        let chol = self.chol_l.as_slice();
        let mut alpha_t = vec![0.0f32; n_out * n_train];
        par_chunks_mut(&mut alpha_t, n_out, n_train, |c0, _nc, a_chunk| {
            let mut rhs = vec![0.0f64; n_train];
            for (dc, dst_row) in a_chunk.chunks_exact_mut(n_train).enumerate() {
                let e = c0 + dc;
                for i in 0..n_train {
                    let mut sum = f64::from(y_train[i * n_out + e]) - y_mean[e];
                    for k in 0..i {
                        sum -= chol[i * n_train + k] * rhs[k];
                    }
                    rhs[i] = sum / chol[i * n_train + i];
                }
                for i in (0..n_train).rev() {
                    let mut sum = rhs[i];
                    for k in (i + 1)..n_train {
                        sum -= chol[k * n_train + i] * rhs[k];
                    }
                    rhs[i] = sum / chol[i * n_train + i];
                }
                dst_row
                    .iter_mut()
                    .zip(&rhs)
                    .for_each(|(o, &v)| *o = v as f32);
            }
        });
        let mut pred = vec![0.0f32; n_test * n_out];
        par_chunks_mut(&mut pred, n_test, n_out, |r0, _nr, p_chunk| {
            for (dr, out_row) in p_chunk.chunks_exact_mut(n_out).enumerate() {
                let k_row = &self.k_test[(r0 + dr) * n_train..(r0 + dr + 1) * n_train];
                for (e, dst) in out_row.iter_mut().enumerate() {
                    *dst = (y_mean[e] as f32)
                        + dot_f32(k_row, &alpha_t[e * n_train..(e + 1) * n_train]);
                }
            }
        });
        pred
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32_centered(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }
}

#[inline]
#[expect(clippy::too_many_arguments, reason = "standard AdamW step parameters")]
fn adamw_update_slice(
    params: &mut [f32],
    m1: &mut [f32],
    m2: &mut [f32],
    grads: &[f32],
    lr: f32,
    wd: f32,
    bc1: f32,
    bc2: f32,
) {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1.0e-8;
    let decay = 1.0 - lr * wd;
    for i in 0..params.len() {
        let g = grads[i];
        m1[i] = BETA1.mul_add(m1[i], (1.0 - BETA1) * g);
        m2[i] = BETA2.mul_add(m2[i], (1.0 - BETA2) * g * g);
        params[i] = params[i] * decay - lr * (m1[i] * bc1) / ((m2[i] * bc2).sqrt() + EPS);
    }
}

/// Trains a tiny 2-layer MLP (`d -> hidden_dim -> n_exp`, ReLU) with AdamW and BCE-with-logits
/// on multi-hot `topk_train` targets, returning predicted logits `[n_test, n_exp]` on `x_test`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "self-contained multi-threaded 2-layer MLP AdamW + BCE-with-logits trainer with w1/b1/w2/b2 moments"
)]
pub fn train_and_predict_rung2_mlp(
    x_train: &[f32],
    topk_train: &[u32],
    x_test: &[f32],
    d: usize,
    n_exp: usize,
    topk: usize,
    hidden_dim: usize,
    epochs: usize,
    seed: u64,
) -> Vec<f32> {
    let n_train = x_train.len().checked_div(d).unwrap_or(0);
    let n_test = x_test.len().checked_div(d).unwrap_or(0);
    if n_train == 0 || n_test == 0 || d == 0 || n_exp == 0 || hidden_dim == 0 {
        return vec![0.0f32; n_test * n_exp];
    }
    let mut rng = SplitMix64(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut w1: Vec<f32> = (0..hidden_dim * d)
        .map(|_| rng.next_f32_centered((2.0 / (d as f32)).sqrt()))
        .collect();
    let mut b1 = vec![0.0f32; hidden_dim];
    let mut w2: Vec<f32> = (0..n_exp * hidden_dim)
        .map(|_| rng.next_f32_centered((1.0 / (hidden_dim as f32)).sqrt()))
        .collect();
    let mut exp_hits = vec![0u32; n_exp];
    for &eid in topk_train {
        if let Some(slot) = exp_hits.get_mut(eid as usize) {
            *slot += 1;
        }
    }
    let mut b2: Vec<f32> = exp_hits
        .iter()
        .map(|&c| {
            let p = ((f64::from(c) + 0.5) / (n_train as f64 + 1.0)).clamp(1e-4, 1.0 - 1e-4);
            (p / (1.0 - p)).ln() as f32
        })
        .collect();

    let (mut m1_w1, mut m2_w1) = (vec![0.0f32; w1.len()], vec![0.0f32; w1.len()]);
    let (mut m1_b1, mut m2_b1) = (vec![0.0f32; b1.len()], vec![0.0f32; b1.len()]);
    let (mut m1_w2, mut m2_w2) = (vec![0.0f32; w2.len()], vec![0.0f32; w2.len()]);
    let (mut m1_b2, mut m2_b2) = (vec![0.0f32; b2.len()], vec![0.0f32; b2.len()]);

    let batch_size = 64usize.min(n_train);
    let total_steps = (epochs * n_train.div_ceil(batch_size)).max(1) as f32;
    let mut order: Vec<usize> = (0..n_train).collect();
    let mut x_b = vec![0.0f32; batch_size * d];
    let mut a1 = vec![0.0f32; batch_size * hidden_dim];
    let mut dz2 = vec![0.0f32; batch_size * n_exp];
    let mut da1 = vec![0.0f32; batch_size * hidden_dim];
    let mut gw2 = vec![0.0f32; n_exp * hidden_dim];
    let mut gb2 = vec![0.0f32; n_exp];
    let n_threads = cpu_worker_count().min(hidden_dim);
    let h_per_t = hidden_dim.div_ceil(n_threads);
    let mut step = 0i32;

    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        for batch in order.chunks(batch_size) {
            let bs = batch.len();
            step += 1;
            let progress = ((step - 1) as f32 / total_steps).clamp(0.0, 1.0);
            let lr =
                3.0e-4 + 0.5 * (3.0e-3 - 3.0e-4) * (1.0 + (std::f32::consts::PI * progress).cos());
            let bc1 = 1.0 / (1.0 - 0.9f32.powi(step));
            let bc2 = 1.0 / (1.0 - 0.999f32.powi(step));
            let inv_bs = 1.0 / (bs as f32);

            for (bi, &idx) in batch.iter().enumerate() {
                x_b[bi * d..(bi + 1) * d].copy_from_slice(&x_train[idx * d..(idx + 1) * d]);
            }
            let x_b_ref = &x_b[..bs * d];
            par_chunks_mut(
                &mut a1[..bs * hidden_dim],
                bs,
                hidden_dim,
                |b0, nb, chunk| {
                    for db in 0..nb {
                        let xr = &x_b_ref[(b0 + db) * d..(b0 + db + 1) * d];
                        for (h, out_h) in chunk[db * hidden_dim..(db + 1) * hidden_dim]
                            .iter_mut()
                            .enumerate()
                        {
                            *out_h = (b1[h] + dot_f32(&w1[h * d..(h + 1) * d], xr)).max(0.0);
                        }
                    }
                },
            );
            for (bi, &idx) in batch.iter().enumerate() {
                let ah = &a1[bi * hidden_dim..(bi + 1) * hidden_dim];
                let dz_row = &mut dz2[bi * n_exp..(bi + 1) * n_exp];
                for (e, dz_e) in dz_row.iter_mut().enumerate() {
                    let logit = b2[e] + dot_f32(&w2[e * hidden_dim..(e + 1) * hidden_dim], ah);
                    *dz_e = (1.0 / (1.0 + (-logit).exp())) * inv_bs;
                }
                let t0 = idx * topk;
                for &eid_u32 in &topk_train[t0..(t0 + topk).min(topk_train.len())] {
                    let e = eid_u32 as usize;
                    if e < n_exp {
                        let p = dz_row[e] * (bs as f32);
                        dz_row[e] = 2.0 * (p - 1.0) * inv_bs;
                    }
                }
            }
            gw2.fill(0.0);
            gb2.fill(0.0);
            da1[..bs * hidden_dim].fill(0.0);
            for bi in 0..bs {
                let ah = &a1[bi * hidden_dim..(bi + 1) * hidden_dim];
                let go = &dz2[bi * n_exp..(bi + 1) * n_exp];
                let gh = &mut da1[bi * hidden_dim..(bi + 1) * hidden_dim];
                for e in 0..n_exp {
                    let g = go[e];
                    gb2[e] += g;
                    let w_row = &w2[e * hidden_dim..(e + 1) * hidden_dim];
                    let gw_row = &mut gw2[e * hidden_dim..(e + 1) * hidden_dim];
                    for h in 0..hidden_dim {
                        gw_row[h] = g.mul_add(ah[h], gw_row[h]);
                        gh[h] = g.mul_add(w_row[h], gh[h]);
                    }
                }
                for (da, &a) in gh.iter_mut().zip(ah) {
                    if a <= 0.0 {
                        *da = 0.0;
                    }
                }
            }
            adamw_update_slice(&mut w2, &mut m1_w2, &mut m2_w2, &gw2, lr, 1.0e-2, bc1, bc2);
            adamw_update_slice(&mut b2, &mut m1_b2, &mut m2_b2, &gb2, lr, 0.0, bc1, bc2);

            let da1_ref = &da1[..bs * hidden_dim];
            std::thread::scope(|s| {
                for (tid, (((((wc, mwc), vwc), bc), mbc), vbc)) in w1
                    .chunks_mut(h_per_t * d)
                    .zip(m1_w1.chunks_mut(h_per_t * d))
                    .zip(m2_w1.chunks_mut(h_per_t * d))
                    .zip(b1.chunks_mut(h_per_t))
                    .zip(m1_b1.chunks_mut(h_per_t))
                    .zip(m2_b1.chunks_mut(h_per_t))
                    .enumerate()
                {
                    let h0 = tid * h_per_t;
                    let nh = bc.len();
                    s.spawn(move || {
                        let mut grad_row = vec![0.0f32; d];
                        for dh in 0..nh {
                            let h = h0 + dh;
                            grad_row.fill(0.0);
                            let mut gb = 0.0f32;
                            for bi in 0..bs {
                                let g = da1_ref[bi * hidden_dim + h];
                                if g != 0.0 {
                                    gb += g;
                                    for (dst, &xv) in
                                        grad_row.iter_mut().zip(&x_b_ref[bi * d..(bi + 1) * d])
                                    {
                                        *dst = g.mul_add(xv, *dst);
                                    }
                                }
                            }
                            adamw_update_slice(
                                &mut bc[dh..=dh],
                                &mut mbc[dh..=dh],
                                &mut vbc[dh..=dh],
                                &[gb],
                                lr,
                                0.0,
                                bc1,
                                bc2,
                            );
                            adamw_update_slice(
                                &mut wc[dh * d..(dh + 1) * d],
                                &mut mwc[dh * d..(dh + 1) * d],
                                &mut vwc[dh * d..(dh + 1) * d],
                                &grad_row,
                                lr,
                                1.0e-2,
                                bc1,
                                bc2,
                            );
                        }
                    });
                }
            });
        }
    }

    let mut pred = vec![0.0f32; n_test * n_exp];
    par_chunks_mut(&mut pred, n_test, n_exp, |r0, nr, p_chunk| {
        let mut h_act = vec![0.0f32; hidden_dim];
        for dr in 0..nr {
            let xr = &x_test[(r0 + dr) * d..(r0 + dr + 1) * d];
            for (h, dst) in h_act.iter_mut().enumerate() {
                *dst = (b1[h] + dot_f32(&w1[h * d..(h + 1) * d], xr)).max(0.0);
            }
            for (e, dst) in p_chunk[dr * n_exp..(dr + 1) * n_exp].iter_mut().enumerate() {
                *dst = b2[e] + dot_f32(&w2[e * hidden_dim..(e + 1) * hidden_dim], &h_act);
            }
        }
    });
    pred
}

/// Aggregates per-layer lookahead prefetch results into mean recall per `(rung, lead)`.
#[must_use]
pub fn aggregate_prefetch_summaries(per_layer: &[LayerPrefetchProbe]) -> Vec<PrefetchRungSummary> {
    let mut summaries = Vec::new();
    for rung in ["rung0_direct", "rung1_ridge", "rung2_mlp"] {
        for lead in PREFETCH_LEADS {
            let matching: Vec<&LayerPrefetchProbe> = per_layer
                .iter()
                .filter(|p| p.rung == rung && p.lead == lead)
                .collect();
            if matching.is_empty() {
                continue;
            }
            let n_l = matching.len() as f64;
            let avg_rk = (0..matching[0].recall_at_k.len())
                .map(|ki| {
                    let avg = |f: fn(&PrefetchRecallAtK) -> f64| {
                        matching.iter().map(|p| f(&p.recall_at_k[ki])).sum::<f64>() / n_l
                    };
                    PrefetchRecallAtK {
                        k: matching[0].recall_at_k[ki].k,
                        topk_recall: avg(|r| r.topk_recall),
                        lru50_miss_recall: avg(|r| r.lru50_miss_recall),
                        lru60_miss_recall: avg(|r| r.lru60_miss_recall),
                    }
                })
                .collect();
            summaries.push(PrefetchRungSummary {
                rung: rung.to_owned(),
                lead,
                num_layers_eval: matching.len(),
                recall_at_k: avg_rk,
            });
        }
    }
    summaries
}

/// Sliding 3-layer CPU window entry for 3-rung lookahead prefetch evaluation.
#[derive(Debug, Clone)]
pub struct PrefetchWindowEntry {
    layer_id: usize,
    x_sub: Vec<f32>,
    ridge_source: DualRidgeSource,
}

/// Evaluates Rung 0, Rung 1, and (on representative layers) Rung 2 for `layer_id` against `window`.
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates all 3 lookahead prefetch rungs from one layer's subsampled features, router weights, and LRU miss masks"
)]
pub fn evaluate_layer_prefetch_step(
    layer_id: usize,
    x_sub: Vec<f32>,
    topk_sub: &[u32],
    miss50_sub: &[bool],
    miss60_sub: &[bool],
    n_sub: usize,
    train_n: usize,
    d: usize,
    gate_weight: &Dsv41LinearWeight,
    gate_bias: &[f32],
    gate_temp: f32,
    scoring: Dsv41ScoringFunc,
    topk: usize,
    ridge_rel_lambda: f64,
    window: &mut VecDeque<PrefetchWindowEntry>,
    probes_out: &mut Vec<LayerPrefetchProbe>,
) {
    let n_exp = gate_weight.out_dim();
    let n_test = n_sub.saturating_sub(train_n);
    if n_test == 0 || train_n == 0 || d == 0 || n_exp == 0 {
        return;
    }
    let router_logits_train = compute_router_selection_scores_cpu(
        &x_sub[..train_n * d],
        train_n,
        d,
        gate_weight,
        gate_bias,
        gate_temp,
        scoring,
    );
    let topk_train = &topk_sub[..train_n * topk];
    let topk_test = &topk_sub[train_n * topk..n_sub * topk];
    let miss50_test = &miss50_sub[train_n * topk..n_sub * topk];
    let miss60_test = &miss60_sub[train_n * topk..n_sub * topk];
    let run_rung2 = RUNG2_MLP_LAYERS.contains(&layer_id);

    let mut push_rung = |lead: usize, rung: &str, scores: &[f32]| {
        probes_out.push(LayerPrefetchProbe {
            layer_id,
            lead,
            rung: rung.to_owned(),
            eval_tokens: n_test,
            recall_at_k: evaluate_prefetch_predictions(
                scores,
                topk_test,
                miss50_test,
                miss60_test,
                n_test,
                n_exp,
                topk,
                &PREFETCH_K_VALUES,
            ),
        });
    };

    for src in window.iter() {
        let lead = layer_id.saturating_sub(src.layer_id);
        if !PREFETCH_LEADS.contains(&lead) {
            continue;
        }
        let src_x_test = &src.x_sub[train_n * d..n_sub * d];
        let r0 = compute_router_selection_scores_cpu(
            src_x_test,
            n_test,
            d,
            gate_weight,
            gate_bias,
            gate_temp,
            scoring,
        );
        push_rung(lead, "rung0_direct", &r0);
        let r1 = src.ridge_source.predict_test(&router_logits_train, n_exp);
        push_rung(lead, "rung1_ridge", &r1);
        if run_rung2 {
            let seed = ((layer_id as u64) << 16) ^ (lead as u64) ^ 0x4D4C_5032;
            let r2 = train_and_predict_rung2_mlp(
                &src.x_sub[..train_n * d],
                topk_train,
                src_x_test,
                d,
                n_exp,
                topk,
                RUNG2_MLP_HIDDEN,
                RUNG2_MLP_EPOCHS,
                seed,
            );
            push_rung(lead, "rung2_mlp", &r2);
        }
    }
    let ridge_source = DualRidgeSource::fit(&x_sub, train_n, n_test, d, ridge_rel_lambda);
    window.push_back(PrefetchWindowEntry {
        layer_id,
        x_sub,
        ridge_source,
    });
    while window.len() > 3 {
        window.pop_front();
    }
}
