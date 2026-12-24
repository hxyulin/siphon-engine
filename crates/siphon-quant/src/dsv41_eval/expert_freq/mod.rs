//! Real-trace DeepSeek-V4.1 expert activation frequency, multi-chunk LRU cache-hit profiler,
//! uneven per-expert mixed-precision tier planner, and 3-rung lookahead prefetch probe.

use std::{fmt::Write as _, fs, path::Path};

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};

mod prefetch;
pub use prefetch::{
    DualRidgeSource, LayerPrefetchProbe, PREFETCH_K_VALUES, PREFETCH_LEADS, PrefetchProbeReport,
    PrefetchRecallAtK, PrefetchRungSummary, PrefetchWindowEntry, RUNG2_MLP_LAYERS,
    aggregate_prefetch_summaries, compute_router_selection_scores_cpu,
    evaluate_layer_prefetch_step, evaluate_prefetch_predictions, strided_subsample_indices,
    train_and_predict_rung2_mlp,
};

/// Default VRAM resident expert fractions simulated by [`profile_dsv41_expert_freq_gpu_with_options`].
pub const DEFAULT_LRU_RESIDENT_FRACS: [f64; 7] = [0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85];

/// Default maximum tokens per independent GPU chunk (`4096` keeps 6 chunks under ~2.5 GiB VRAM).
pub const DEFAULT_EXPERT_FREQ_CHUNK_SIZE: usize = 4096;

/// Default strided subsample size per layer for 3-rung lookahead prefetch probes.
pub const DEFAULT_PREFETCH_SUBSAMPLE: usize = 2048;

/// Default relative diagonal ridge damping (`lambda = rel_lambda * mean_diag(X X^T)`) for Rung 1.
pub const DEFAULT_RIDGE_REL_LAMBDA: f64 = 0.25;

const FIXED_RESIDENT_GIB: f64 = 41.5;
const MOE_224GIB_PACK_GIB: f64 = 224.0 - FIXED_RESIDENT_GIB;
const MOE_167GIB_PACK_GIB: f64 = 166.8 - FIXED_RESIDENT_GIB;

/// Configuration options for [`profile_dsv41_expert_freq_gpu_with_options`].
#[derive(Debug, Clone)]
pub struct ExpertFreqOptions {
    pub chunk_size: usize,
    pub prefetch_probe: bool,
    pub prefetch_subsample: usize,
    pub ridge_rel_lambda: f64,
}

impl Default for ExpertFreqOptions {
    fn default() -> Self {
        Self {
            chunk_size: DEFAULT_EXPERT_FREQ_CHUNK_SIZE,
            prefetch_probe: false,
            prefetch_subsample: DEFAULT_PREFETCH_SUBSAMPLE,
            ridge_rel_lambda: DEFAULT_RIDGE_REL_LAMBDA,
        }
    }
}

/// Complete real-trace expert activation frequency, LRU cache-hit, uneven mixed-precision tier
/// plan, and optional 3-rung lookahead prefetch profile across all layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertFreqProfile {
    pub model_dir: String,
    pub num_layers: usize,
    pub num_experts: usize,
    pub topk: usize,
    pub seq_len: usize,
    #[serde(default)]
    pub chunk_size: usize,
    #[serde(default)]
    pub num_chunks: usize,
    pub layers: Vec<LayerExpertFreq>,
    pub lru_simulations: Vec<LruBudgetSim>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uneven_tier_plan: Option<UnevenTierPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefetch_probe: Option<PrefetchProbeReport>,
}

/// Per-layer routed expert activation histogram and skewness summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerExpertFreq {
    pub layer_id: usize,
    pub counts: Vec<u32>,
    pub dead_experts: usize,
    pub cold_experts_le2: usize,
    pub experts_for_50pct: usize,
    pub experts_for_75pct: usize,
    pub experts_for_90pct: usize,
    pub top10_share: f64,
}

/// Exact per-layer LRU expert-cache simulation outcome for one resident-fraction budget.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LruBudgetSim {
    pub resident_frac: f64,
    pub resident_experts_per_layer: usize,
    pub est_gib_on_224gib_pack: f64,
    pub est_gib_on_167gib_pack: f64,
    pub full_hit_rate: f64,
    pub steady_hit_rate: f64,
    pub avg_misses_per_tok_layer: f64,
}

/// Per-layer symmetric 30/40/30 uneven mixed-precision tier assignment (`+1` hot, `0` mid, `-1`
/// cold) achieving `0.00 GiB` net size delta.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerUnevenTierPlan {
    pub layer_id: usize,
    pub hot_experts: Vec<u32>,
    pub cold_experts: Vec<u32>,
    pub mid_expert_count: usize,
    pub hot_token_coverage: f64,
    pub mid_token_coverage: f64,
    pub cold_token_coverage: f64,
}

/// Full-model uneven per-expert mixed-precision plan summary derived from trace histograms.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnevenTierPlan {
    pub hot_frac: f64,
    pub mid_frac: f64,
    pub cold_frac: f64,
    pub hot_experts_per_layer: usize,
    pub mid_experts_per_layer: usize,
    pub cold_experts_per_layer: usize,
    pub net_size_delta_gib: f64,
    pub avg_hot_token_coverage: f64,
    pub avg_mid_token_coverage: f64,
    pub avg_cold_token_coverage: f64,
    pub layers: Vec<LayerUnevenTierPlan>,
}

impl ExpertFreqProfile {
    /// Loads an [`ExpertFreqProfile`] from a JSON file on disk.
    pub fn load_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("reading expert freq profile {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("parsing expert freq profile JSON {}", path.display()))
    }

    /// Saves this [`ExpertFreqProfile`] as pretty-printed JSON.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory {}", parent.display()))?;
        }
        fs::write(path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("writing expert freq profile {}", path.display()))
    }

    /// Formats per-layer dead/cold/top90%, LRU hit-rate, uneven tier plan, and prefetch tables.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "formats 4 diagnostic ASCII tables (layer skew, LRU cache, uneven tiers, prefetch)"
    )]
    pub fn format_summary_table(&self) -> String {
        let mut out = String::new();
        let chunks_note = if self.num_chunks > 0 {
            format!(", chunks={}x<={}", self.num_chunks, self.chunk_size)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "\n=== DeepSeek-V4.1 Expert Frequency Profile (layers={}, experts={}, topk={}, seq_len={}{chunks_note}) ===\n\
             layer | dead  cold<=2 | top50%  top75%  top90% | top10_share\n\
             ------+---------------+------------------------+------------",
            self.num_layers, self.num_experts, self.topk, self.seq_len
        );
        for l in &self.layers {
            let _ = writeln!(
                out,
                "  {:>2}  | {:>4}  {:>7} | {:>6}  {:>6}  {:>6} | {:>9.2}%",
                l.layer_id,
                l.dead_experts,
                l.cold_experts_le2,
                l.experts_for_50pct,
                l.experts_for_75pct,
                l.experts_for_90pct,
                l.top10_share * 100.0
            );
        }
        if !self.layers.is_empty() {
            let n = self.layers.len() as f64;
            let avg_u = |f: fn(&LayerExpertFreq) -> usize| {
                self.layers.iter().map(f).sum::<usize>() as f64 / n
            };
            let avg_top10 = self.layers.iter().map(|l| l.top10_share).sum::<f64>() / n;
            let _ = writeln!(
                out,
                "------+---------------+------------------------+------------\n  \
                 avg | {:>4.1}  {:>7.1} | {:>6.1}  {:>6.1}  {:>6.1} | {:>9.2}%",
                avg_u(|l| l.dead_experts),
                avg_u(|l| l.cold_experts_le2),
                avg_u(|l| l.experts_for_50pct),
                avg_u(|l| l.experts_for_75pct),
                avg_u(|l| l.experts_for_90pct),
                avg_top10 * 100.0
            );
        }
        let warmup = self.seq_len / 4;
        let _ = writeln!(
            out,
            "\n=== Per-Layer LRU Expert Cache Simulation (warmup=0..{warmup}, steady={warmup}..{}) ===\n\
             res_frac | exp/layer | 224GiB_est | 167GiB_est | full_hit% | steady_hit% | misses/tok/layer\n\
             ---------+-----------+------------+------------+-----------+-------------+-----------------",
            self.seq_len
        );
        for sim in &self.lru_simulations {
            let _ = writeln!(
                out,
                " {:>6.1}% | {:>9} | {:>7.1} GiB | {:>7.1} GiB | {:>8.2}% | {:>10.2}% | {:>16.3}",
                sim.resident_frac * 100.0,
                sim.resident_experts_per_layer,
                sim.est_gib_on_224gib_pack,
                sim.est_gib_on_167gib_pack,
                sim.full_hit_rate * 100.0,
                sim.steady_hit_rate * 100.0,
                sim.avg_misses_per_tok_layer
            );
        }
        if let Some(plan) = &self.uneven_tier_plan {
            let _ = writeln!(
                out,
                "\n=== Uneven Per-Expert Mixed-Precision Tier Plan (30/40/30 symmetric, delta={:+.2} GiB) ===\n  \
                 tier +1 (hot  {:>3} exp/layer, {:>4.1}%): {:>6.2}% of routed token activations\n  \
                 tier  0 (mid  {:>3} exp/layer, {:>4.1}%): {:>6.2}% of routed token activations\n  \
                 tier -1 (cold {:>3} exp/layer, {:>4.1}%): {:>6.2}% of routed token activations",
                plan.net_size_delta_gib,
                plan.hot_experts_per_layer,
                plan.hot_frac * 100.0,
                plan.avg_hot_token_coverage * 100.0,
                plan.mid_experts_per_layer,
                plan.mid_frac * 100.0,
                plan.avg_mid_token_coverage * 100.0,
                plan.cold_experts_per_layer,
                plan.cold_frac * 100.0,
                plan.avg_cold_token_coverage * 100.0
            );
        }
        if let Some(probe) = &self.prefetch_probe {
            let _ = writeln!(
                out,
                "\n=== 3-Rung Lookahead Prefetch Probe (sub={}, train={}, ood_test={}, ridge_rel_lambda={:.2}) ===\n\
                 rung          | lead | layers |  K | topk_rec% | lru50_miss_rec% | lru60_miss_rec%\n\
                 --------------+------+--------+----+-----------+-----------------+----------------",
                probe.subsample_tokens,
                probe.train_tokens,
                probe.test_tokens,
                probe.ridge_rel_lambda
            );
            for s in &probe.summaries {
                for rk in &s.recall_at_k {
                    let _ = writeln!(
                        out,
                        "{:<13} |  +{:<2} | {:>6} | {:>2} | {:>8.2}% | {:>14.2}% | {:>14.2}%",
                        s.rung,
                        s.lead,
                        s.num_layers_eval,
                        rk.k,
                        rk.topk_recall * 100.0,
                        rk.lru50_miss_recall * 100.0,
                        rk.lru60_miss_recall * 100.0
                    );
                }
            }
        }
        out
    }
}

/// Computes exact activation histogram and skew/coverage metrics for one layer from `topk_ids`.
#[must_use]
pub fn summarize_layer_expert_freq(
    layer_id: usize,
    topk_ids: &[u32],
    num_experts: usize,
) -> LayerExpertFreq {
    let mut counts = vec![0u32; num_experts];
    for &eid in topk_ids {
        if let Some(slot) = counts.get_mut(eid as usize) {
            *slot = slot.saturating_add(1);
        }
    }
    let dead_experts = counts.iter().filter(|&&c| c == 0).count();
    let cold_experts_le2 = counts.iter().filter(|&&c| c <= 2).count();
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    let mut sorted_desc = counts.clone();
    sorted_desc.sort_unstable_by(|a, b| b.cmp(a));
    let coverage = |pct: u64| -> usize {
        if total == 0 {
            return 0;
        }
        let mut cum = 0u64;
        for (idx, &c) in sorted_desc.iter().enumerate() {
            cum += u64::from(c);
            if cum * 100 >= pct * total {
                return idx + 1;
            }
        }
        sorted_desc.len()
    };
    let top10_sum: u64 = sorted_desc.iter().take(10).map(|&c| u64::from(c)).sum();
    LayerExpertFreq {
        layer_id,
        counts,
        dead_experts,
        cold_experts_le2,
        experts_for_50pct: coverage(50),
        experts_for_75pct: coverage(75),
        experts_for_90pct: coverage(90),
        top10_share: if total == 0 {
            0.0
        } else {
            (top10_sum as f64) / (total as f64)
        },
    }
}

/// Builds a symmetric 30/40/30 uneven per-expert mixed-precision tier plan (`0.00 GiB` net delta).
#[must_use]
pub fn build_uneven_tier_plan(layers: &[LayerExpertFreq], num_experts: usize) -> UnevenTierPlan {
    #[expect(clippy::cast_sign_loss, reason = "num_experts * 0.30 is non-negative")]
    let hot_n = (((num_experts as f64) * 0.30).round() as usize).min(num_experts / 2);
    let cold_n = hot_n;
    let mid_n = num_experts.saturating_sub(hot_n + cold_n);
    let mut layer_plans = Vec::with_capacity(layers.len());
    let (mut sum_hot, mut sum_mid, mut sum_cold) = (0.0f64, 0.0f64, 0.0f64);

    for lf in layers {
        let mut ranked: Vec<(usize, u32)> = lf
            .counts
            .iter()
            .copied()
            .enumerate()
            .take(num_experts)
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let sum_slice = |s: &[(usize, u32)]| -> u64 { s.iter().map(|&(_, c)| u64::from(c)).sum() };
        let total = sum_slice(&ranked);
        let hot_slice = &ranked[..hot_n.min(ranked.len())];
        let mid_end = (hot_n + mid_n).min(ranked.len());
        let mid_slice = &ranked[hot_slice.len()..mid_end];
        let cold_slice = &ranked[mid_end..];
        let cov = |s: &[(usize, u32)]| {
            if total == 0 {
                0.0
            } else {
                (sum_slice(s) as f64) / (total as f64)
            }
        };
        let (hot_cov, mid_cov, cold_cov) = (cov(hot_slice), cov(mid_slice), cov(cold_slice));
        sum_hot += hot_cov;
        sum_mid += mid_cov;
        sum_cold += cold_cov;
        layer_plans.push(LayerUnevenTierPlan {
            layer_id: lf.layer_id,
            hot_experts: hot_slice.iter().map(|&(e, _)| e as u32).collect(),
            cold_experts: cold_slice.iter().map(|&(e, _)| e as u32).collect(),
            mid_expert_count: mid_slice.len(),
            hot_token_coverage: hot_cov,
            mid_token_coverage: mid_cov,
            cold_token_coverage: cold_cov,
        });
    }
    let denom_l = layers.len().max(1) as f64;
    let ne_f = num_experts.max(1) as f64;
    let avg = |s: f64| if layers.is_empty() { 0.0 } else { s / denom_l };
    UnevenTierPlan {
        hot_frac: (hot_n as f64) / ne_f,
        mid_frac: (mid_n as f64) / ne_f,
        cold_frac: (cold_n as f64) / ne_f,
        hot_experts_per_layer: hot_n,
        mid_experts_per_layer: mid_n,
        cold_experts_per_layer: cold_n,
        net_size_delta_gib: 0.0,
        avg_hot_token_coverage: avg(sum_hot),
        avg_mid_token_coverage: avg(sum_mid),
        avg_cold_token_coverage: avg(sum_cold),
        layers: layer_plans,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot inner LRU loop borrows reusable scratch slices and optional miss-flag sink"
)]
fn simulate_single_layer_lru(
    topk_ids: &[u32],
    topk: usize,
    seq_len: usize,
    warmup: usize,
    cap: usize,
    in_cache: &mut [bool],
    last_used: &mut [u64],
    mut miss_flags: Option<&mut [bool]>,
) -> (u64, u64) {
    let num_experts = in_cache.len();
    in_cache.fill(false);
    last_used.fill(0);
    if let Some(flags) = miss_flags.as_deref_mut() {
        flags.fill(false);
    }
    let (mut resident_count, mut clock, mut full_hits, mut steady_hits) =
        (0usize, 0u64, 0u64, 0u64);
    for t in 0..seq_len {
        let row_start = t * topk;
        let row_end = (row_start + topk).min(topk_ids.len());
        let is_steady = t >= warmup;
        for (slot_idx, &eid_u32) in topk_ids[row_start..row_end].iter().enumerate() {
            let eid = eid_u32 as usize;
            if eid >= num_experts {
                continue;
            }
            clock += 1;
            if in_cache[eid] {
                last_used[eid] = clock;
                full_hits += 1;
                if is_steady {
                    steady_hits += 1;
                }
            } else {
                if let Some(flags) = miss_flags.as_deref_mut()
                    && let Some(slot) = flags.get_mut(row_start + slot_idx)
                {
                    *slot = true;
                }
                if cap > 0 {
                    if resident_count == cap {
                        let evict_idx = in_cache
                            .iter()
                            .zip(last_used.iter())
                            .enumerate()
                            .filter(|&(_, (&p, _))| p)
                            .min_by_key(|&(_, (_, &ts))| ts)
                            .map_or(0, |(idx, _)| idx);
                        in_cache[evict_idx] = false;
                        resident_count -= 1;
                    }
                    in_cache[eid] = true;
                    last_used[eid] = clock;
                    resident_count += 1;
                }
            }
        }
    }
    (full_hits, steady_hits)
}

/// Computes exact per-access LRU cache-miss flags (`[seq_len * topk]`) for one layer.
#[must_use]
pub fn compute_layer_lru_miss_flags(
    topk_ids: &[u32],
    num_experts: usize,
    topk: usize,
    seq_len: usize,
    resident_frac: f64,
) -> Vec<bool> {
    let frac = resident_frac.clamp(0.0, 1.0);
    #[expect(clippy::cast_sign_loss, reason = "frac is clamped to [0.0, 1.0]")]
    let cap = (((num_experts as f64) * frac).round() as usize).min(num_experts);
    let mut flags = vec![false; seq_len.saturating_mul(topk)];
    if cap < num_experts && seq_len > 0 && topk > 0 {
        let mut in_cache = vec![false; num_experts];
        let mut last_used = vec![0u64; num_experts];
        let _ = simulate_single_layer_lru(
            topk_ids,
            topk,
            seq_len,
            seq_len / 4,
            cap,
            &mut in_cache,
            &mut last_used,
            Some(&mut flags),
        );
    }
    flags
}

/// Exact `O(layers * seq_len * topk)` per-layer LRU expert-cache simulation across `resident_fracs`.
#[must_use]
pub fn simulate_lru_cache_hits(
    layer_topk_ids: &[Vec<u32>],
    num_experts: usize,
    topk: usize,
    seq_len: usize,
    resident_fracs: &[f64],
) -> Vec<LruBudgetSim> {
    let num_layers = layer_topk_ids.len();
    let warmup = seq_len / 4;
    let steady_tokens = seq_len.saturating_sub(warmup);
    let total_accesses = num_layers.saturating_mul(seq_len).saturating_mul(topk);
    let steady_accesses = num_layers
        .saturating_mul(steady_tokens)
        .saturating_mul(topk);
    let steady_tok_layers = num_layers.saturating_mul(steady_tokens);
    let mut in_cache = vec![false; num_experts];
    let mut last_used = vec![0u64; num_experts];

    resident_fracs
        .iter()
        .map(|&raw_frac| {
            let frac = raw_frac.clamp(0.0, 1.0);
            #[expect(clippy::cast_sign_loss, reason = "frac is clamped to [0.0, 1.0]")]
            let cap = (((num_experts as f64) * frac).round() as usize).min(num_experts);
            let (full_hit_rate, steady_hit_rate, avg_misses_per_tok_layer) = if total_accesses == 0
            {
                (0.0, 0.0, 0.0)
            } else if cap >= num_experts {
                (1.0, 1.0, 0.0)
            } else if cap == 0 {
                (0.0, 0.0, topk as f64)
            } else {
                let (mut full_hits, mut steady_hits) = (0u64, 0u64);
                for topk_ids in layer_topk_ids {
                    let (fh, sh) = simulate_single_layer_lru(
                        topk_ids,
                        topk,
                        seq_len,
                        warmup,
                        cap,
                        &mut in_cache,
                        &mut last_used,
                        None,
                    );
                    full_hits += fh;
                    steady_hits += sh;
                }
                let steady_misses = (steady_accesses as u64).saturating_sub(steady_hits);
                (
                    (full_hits as f64) / (total_accesses as f64),
                    if steady_accesses == 0 {
                        0.0
                    } else {
                        (steady_hits as f64) / (steady_accesses as f64)
                    },
                    if steady_tok_layers == 0 {
                        0.0
                    } else {
                        (steady_misses as f64) / (steady_tok_layers as f64)
                    },
                )
            };
            LruBudgetSim {
                resident_frac: frac,
                resident_experts_per_layer: cap,
                est_gib_on_224gib_pack: FIXED_RESIDENT_GIB + MOE_224GIB_PACK_GIB * frac,
                est_gib_on_167gib_pack: FIXED_RESIDENT_GIB + MOE_167GIB_PACK_GIB * frac,
                full_hit_rate,
                steady_hit_rate,
                avg_misses_per_tok_layer,
            }
        })
        .collect()
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
type StreamedExpertTraces = (
    Vec<LayerExpertFreq>,
    Vec<Vec<u32>>,
    Option<PrefetchProbeReport>,
);

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "streams all decoder layers once across independent GPU chunks and runs optional 3-rung lookahead prefetch probes"
)]
fn stream_layer_expert_traces_gpu(
    cfg: &siphon_runtime::dsv41::Dsv41Config,
    manifest: Option<&crate::dsv41_pack::Dsv41QuantManifest>,
    reader: &mut siphon_runtime::dsv41::weights::SafetensorsShardIndex,
    engram_store: Option<&std::sync::Arc<siphon_runtime::engram::EngramDiskStore>>,
    cuda_eval: &mut siphon_runtime::dsv41::cuda::Dsv41CudaStreamEval,
    states: &mut [siphon_runtime::dsv41::cuda::Dsv41CudaStreamRecipeState],
    chunk_spans: &[(usize, usize)],
    total_seq_len: usize,
    opts: &ExpertFreqOptions,
) -> Result<StreamedExpertTraces> {
    use std::{collections::VecDeque, time::Instant};

    let (num_layers, d) = (cfg.num_hidden_layers, cfg.hidden_size);
    let topk = cfg.num_experts_per_tok.min(cfg.n_routed_experts);
    let mut layers_out = Vec::with_capacity(num_layers);
    let mut layer_topk_ids = Vec::with_capacity(num_layers);
    let t_start = Instant::now();
    let sub_indices = if opts.prefetch_probe {
        strided_subsample_indices(total_seq_len, opts.prefetch_subsample)
    } else {
        Vec::new()
    };
    let n_sub = sub_indices.len();
    let train_n = (n_sub * 3) / 4;
    let test_n = n_sub.saturating_sub(train_n);
    let mut prefetch_window: VecDeque<PrefetchWindowEntry> = VecDeque::with_capacity(4);
    let mut prefetch_probes = Vec::new();

    for l in 0..num_layers {
        let lt0 = Instant::now();
        let lw = reader.load_single_layer(l, cfg, manifest, engram_store, &cfg.engram_layer_ids)?;
        let dense_raw = cuda_eval.upload_dense_layer(&lw)?;
        let n_exp = lw.ffn.experts_w1.num_experts();
        let mut layer_topk = Vec::with_capacity(total_seq_len * topk);
        let mut x_sub = Vec::with_capacity(if opts.prefetch_probe { n_sub * d } else { 0 });
        let mut sub_cursor = 0usize;

        for (ci, state) in states.iter_mut().enumerate() {
            let (_active_mask, chunk_topk) =
                cuda_eval.run_layer_pre_moe_with_topk(&dense_raw, state)?;
            layer_topk.extend_from_slice(&chunk_topk);
            if opts.prefetch_probe {
                let (c_start, c_len) = chunk_spans[ci];
                let c_end = c_start + c_len;
                if sub_cursor < n_sub && sub_indices[sub_cursor] < c_end {
                    let (chunk_x, downloaded) = cuda_eval.download_recipe_x_in_f32(state, c_len)?;
                    while sub_cursor < n_sub && sub_indices[sub_cursor] < c_end {
                        let local_t = sub_indices[sub_cursor] - c_start;
                        if local_t < downloaded {
                            x_sub.extend_from_slice(&chunk_x[local_t * d..(local_t + 1) * d]);
                        }
                        sub_cursor += 1;
                    }
                }
            }
        }
        let layer_freq = summarize_layer_expert_freq(l, &layer_topk, n_exp);
        if l + 1 < num_layers {
            let raw_w1 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w1)?;
            let raw_w3 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w3)?;
            let raw_w2 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w2)?;
            for state in states.iter_mut() {
                cuda_eval.run_layer_moe(&dense_raw, &raw_w1, &raw_w2, &raw_w3, state)?;
            }
        }
        cuda_eval.synchronize()?;
        drop(dense_raw);

        if opts.prefetch_probe && x_sub.len() == n_sub * d && train_n > 0 && test_n > 0 {
            let miss50_full =
                compute_layer_lru_miss_flags(&layer_topk, n_exp, topk, total_seq_len, 0.50);
            let miss60_full =
                compute_layer_lru_miss_flags(&layer_topk, n_exp, topk, total_seq_len, 0.60);
            let (mut topk_sub, mut m50_sub, mut m60_sub) = (
                Vec::with_capacity(n_sub * topk),
                Vec::with_capacity(n_sub * topk),
                Vec::with_capacity(n_sub * topk),
            );
            for &t in &sub_indices {
                let s = t * topk..(t + 1) * topk;
                topk_sub.extend_from_slice(&layer_topk[s.clone()]);
                m50_sub.extend_from_slice(&miss50_full[s.clone()]);
                m60_sub.extend_from_slice(&miss60_full[s]);
            }
            evaluate_layer_prefetch_step(
                l,
                x_sub,
                &topk_sub,
                &m50_sub,
                &m60_sub,
                n_sub,
                train_n,
                d,
                &lw.ffn.gate_weight,
                &lw.ffn.gate_bias,
                cfg.gate_temp,
                cfg.scoring_func,
                topk,
                opts.ridge_rel_lambda,
                &mut prefetch_window,
                &mut prefetch_probes,
            );
        }
        drop(lw);
        let keep = reader.shard_paths_needed_after(l + 1, num_layers, false);
        reader.evict_shard_files_not_in(&keep);
        eprintln!(
            "[expert-freq] layer {:>2}/{num_layers} ({:.1}s, total {:.1}s) | dead={:>3}/{n_exp} cold<=2={:>3} top50/75/90%={:>3}/{:>3}/{:>3} top10={:.1}%",
            l + 1,
            lt0.elapsed().as_secs_f64(),
            t_start.elapsed().as_secs_f64(),
            layer_freq.dead_experts,
            layer_freq.cold_experts_le2,
            layer_freq.experts_for_50pct,
            layer_freq.experts_for_75pct,
            layer_freq.experts_for_90pct,
            layer_freq.top10_share * 100.0
        );
        layer_topk_ids.push(layer_topk);
        layers_out.push(layer_freq);
    }

    let prefetch_report = opts.prefetch_probe.then(|| PrefetchProbeReport {
        subsample_tokens: n_sub,
        train_tokens: train_n,
        test_tokens: test_n,
        ridge_rel_lambda: opts.ridge_rel_lambda,
        summaries: aggregate_prefetch_summaries(&prefetch_probes),
        per_layer: prefetch_probes,
    });
    Ok((layers_out, layer_topk_ids, prefetch_report))
}

/// Streams all layers of `model_dir` ONCE on CUDA GPU to collect expert routing traces,
/// LRU hit-rate simulations, uneven tier plan, and optional 3-rung lookahead prefetch probes.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub fn profile_dsv41_expert_freq_gpu_with_options(
    model_dir: &Path,
    tokens: &[u32],
    out_json: &Path,
    opts: &ExpertFreqOptions,
) -> Result<ExpertFreqProfile> {
    use std::{sync::Arc, time::Instant};

    use anyhow::ensure;

    use super::gpu_eval::build_init_h_bf16;
    use crate::dsv41_pack::Dsv41QuantManifest;
    use siphon_runtime::{
        dsv41::{Dsv41Config, cuda::Dsv41CudaStreamEval, weights::SafetensorsShardIndex},
        engram::{EngramDiskStore, load_or_build_compressed_token_map},
    };

    ensure!(!tokens.is_empty(), "tokens must be non-empty");
    let t_start = Instant::now();
    let cfg = Dsv41Config::from_dir(model_dir)?;
    let manifest = Dsv41QuantManifest::load_optional(model_dir)?;
    let mut reader = SafetensorsShardIndex::open(model_dir)?;
    let engram_store = (!cfg.engram_layer_ids.is_empty())
        .then(|| EngramDiskStore::open_from_dir(model_dir, &cfg.engram_layer_ids, 64 * 1024 * 1024))
        .transpose()?
        .map(Arc::new);
    let engram_token_map = (!cfg.engram_layer_ids.is_empty())
        .then(|| load_or_build_compressed_token_map(model_dir))
        .transpose()?;

    let (seq_len, num_layers, num_experts) =
        (tokens.len(), cfg.num_hidden_layers, cfg.n_routed_experts);
    let topk = cfg.num_experts_per_tok.min(num_experts);
    let chunks: Vec<&[u32]> = tokens.chunks(opts.chunk_size.max(1)).collect();
    let max_chunk_len = chunks.iter().map(|c| c.len()).max().unwrap_or(1);
    let mut chunk_spans = Vec::with_capacity(chunks.len());
    let mut off = 0usize;
    for c in &chunks {
        chunk_spans.push((off, c.len()));
        off += c.len();
    }

    let embed = reader.load_linear("embed")?;
    let mut cuda_eval = Dsv41CudaStreamEval::new_with_cap_seq(
        &cfg,
        chunks[0],
        max_chunk_len,
        engram_token_map.as_ref(),
        0,
    )?;
    let mut states = Vec::with_capacity(chunks.len());
    for chunk in &chunks {
        let init_h = build_init_h_bf16(&cfg, &embed, chunk)?;
        states.push(cuda_eval.new_recipe_state_for_tokens(chunk, &init_h)?);
    }
    drop(embed);

    let (layers_out, layer_topk_ids, prefetch_probe) = stream_layer_expert_traces_gpu(
        &cfg,
        manifest.as_ref(),
        &mut reader,
        engram_store.as_ref(),
        &mut cuda_eval,
        &mut states,
        &chunk_spans,
        seq_len,
        opts,
    )?;
    let lru_simulations = simulate_lru_cache_hits(
        &layer_topk_ids,
        num_experts,
        topk,
        seq_len,
        &DEFAULT_LRU_RESIDENT_FRACS,
    );
    let profile = ExpertFreqProfile {
        model_dir: model_dir.display().to_string(),
        num_layers,
        num_experts,
        topk,
        seq_len,
        chunk_size: max_chunk_len,
        num_chunks: chunks.len(),
        uneven_tier_plan: Some(build_uneven_tier_plan(&layers_out, num_experts)),
        layers: layers_out,
        lru_simulations,
        prefetch_probe,
    };
    eprint!("{}", profile.format_summary_table());
    profile.save_json(out_json)?;
    eprintln!(
        "[expert-freq] wrote profile to {} in {:.1}s",
        out_json.display(),
        t_start.elapsed().as_secs_f64()
    );
    Ok(profile)
}

/// Stub on non-CUDA platforms (expert frequency profiling requires a CUDA GPU for 40-layer speed).
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn profile_dsv41_expert_freq_gpu_with_options(
    _model_dir: &Path,
    _tokens: &[u32],
    _out_json: &Path,
    _opts: &ExpertFreqOptions,
) -> Result<ExpertFreqProfile> {
    anyhow::bail!("profile_dsv41_expert_freq_gpu requires a CUDA GPU (Linux/Windows)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use siphon_runtime::dsv41::{Dsv41ScoringFunc, weights::Dsv41LinearWeight};

    #[test]
    fn zipf_skewed_routing_produces_exact_dead_cold_and_coverage_counts() {
        let mut trace = Vec::with_capacity(100);
        for (eid, count) in [
            (0u32, 35),
            (1, 20),
            (2, 15),
            (3, 10),
            (4, 10),
            (5, 5),
            (6, 2),
            (7, 2),
            (8, 1),
        ] {
            trace.extend(std::iter::repeat_n(eid, count));
        }
        let freq = summarize_layer_expert_freq(7, &trace, 16);
        assert_eq!(
            (
                freq.layer_id,
                freq.counts.len(),
                freq.counts[0],
                freq.counts[8],
                freq.counts[9]
            ),
            (7, 16, 35, 1, 0)
        );
        assert_eq!((freq.dead_experts, freq.cold_experts_le2), (7, 10));
        assert_eq!(
            (
                freq.experts_for_50pct,
                freq.experts_for_75pct,
                freq.experts_for_90pct
            ),
            (2, 4, 5)
        );
        assert!((freq.top10_share - 1.0).abs() < 1e-12);

        let uniform12: Vec<u32> = (0u32..12)
            .flat_map(|e| std::iter::repeat_n(e, 10))
            .collect();
        let u = summarize_layer_expert_freq(0, &uniform12, 12);
        assert_eq!(
            (
                u.dead_experts,
                u.cold_experts_le2,
                u.experts_for_50pct,
                u.experts_for_75pct,
                u.experts_for_90pct
            ),
            (0, 0, 6, 9, 11)
        );
        assert!((u.top10_share - (100.0 / 120.0)).abs() < 1e-12);
    }

    #[test]
    fn lru_simulation_is_monotonic_and_reaches_one_at_full_residency() {
        let (num_layers, num_experts, topk, seq_len) = (4, 32, 4, 128);
        let layer_traces: Vec<Vec<u32>> = (0..num_layers)
            .map(|l| {
                (0..seq_len)
                    .flat_map(|t| {
                        [
                            ((l * 3) % num_experts) as u32,
                            ((l * 3 + 1) % num_experts) as u32,
                            ((l * 3 + 2 + (t / 8) % 10) % num_experts) as u32,
                            ((l * 3 + 12 + (t % 20)) % num_experts) as u32,
                        ]
                    })
                    .collect()
            })
            .collect();
        let fracs = [0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 1.0];
        let sims = simulate_lru_cache_hits(&layer_traces, num_experts, topk, seq_len, &fracs);
        assert!(
            (sims[0].full_hit_rate).abs() < 1e-12
                && (sims[0].avg_misses_per_tok_layer - topk as f64).abs() < 1e-12
        );
        for win in sims.windows(2) {
            assert!(win[1].resident_experts_per_layer >= win[0].resident_experts_per_layer);
            assert!(win[1].full_hit_rate + 1e-12 >= win[0].full_hit_rate);
            assert!(win[1].steady_hit_rate + 1e-12 >= win[0].steady_hit_rate);
            assert!(win[1].avg_misses_per_tok_layer <= win[0].avg_misses_per_tok_layer + 1e-12);
        }
        let full = sims.last().unwrap();
        assert_eq!(full.resident_experts_per_layer, num_experts);
        assert!(
            (full.full_hit_rate - 1.0).abs() < 1e-12
                && (full.est_gib_on_224gib_pack - 224.0).abs() < 1e-9
        );
        let half = sims
            .iter()
            .find(|s| (s.resident_frac - 0.50).abs() < 1e-12)
            .unwrap();
        assert!((half.est_gib_on_224gib_pack - (41.5 + 182.5 * 0.50)).abs() < 1e-9);
        assert!(half.steady_hit_rate > 0.5 && half.steady_hit_rate < 1.0);
    }

    #[test]
    fn uneven_tier_plan_and_lru_miss_flags_and_json_roundtrip() {
        let mut trace = Vec::new();
        for i in 0..100usize {
            let c = if i < 30 {
                1000 / (i + 1)
            } else if i < 70 {
                10
            } else {
                1
            };
            trace.extend(std::iter::repeat_n(i as u32, c));
        }
        let lf = summarize_layer_expert_freq(0, &trace, 100);
        let plan = build_uneven_tier_plan(std::slice::from_ref(&lf), 100);
        assert_eq!(
            (
                plan.hot_experts_per_layer,
                plan.mid_experts_per_layer,
                plan.cold_experts_per_layer
            ),
            (30, 40, 30)
        );
        assert!(plan.avg_hot_token_coverage > 0.85);
        assert!(
            (plan.avg_hot_token_coverage
                + plan.avg_mid_token_coverage
                + plan.avg_cold_token_coverage
                - 1.0)
                .abs()
                < 1e-12
        );
        for h in &plan.layers[0].hot_experts {
            assert!(!plan.layers[0].cold_experts.contains(h));
        }

        // Verify miss flags match LRU hit rate exactly.
        let lru_trace: Vec<u32> = (0u32..64)
            .flat_map(|t| [0, 1, 2 + (t / 4) % 8, 10 + (t % 14)])
            .collect();
        let sim = simulate_lru_cache_hits(std::slice::from_ref(&lru_trace), 24, 4, 64, &[0.50]);
        let flags = compute_layer_lru_miss_flags(&lru_trace, 24, 4, 64, 0.50);
        let hr = 1.0 - (flags.iter().filter(|&&m| m).count() as f64) / 256.0;
        assert!((hr - sim[0].full_hit_rate).abs() < 1e-12);

        // Summary table + JSON roundtrip.
        let probes = vec![LayerPrefetchProbe {
            layer_id: 5,
            lead: 1,
            rung: "rung0_direct".to_owned(),
            eval_tokens: 512,
            recall_at_k: vec![PrefetchRecallAtK {
                k: 6,
                topk_recall: 0.72,
                lru50_miss_recall: 0.65,
                lru60_miss_recall: 0.61,
            }],
        }];
        let profile = ExpertFreqProfile {
            model_dir: "/tmp/test".to_owned(),
            num_layers: 1,
            num_experts: 100,
            topk: 4,
            seq_len: 64,
            chunk_size: 64,
            num_chunks: 1,
            layers: vec![lf],
            lru_simulations: sim,
            uneven_tier_plan: Some(plan),
            prefetch_probe: Some(PrefetchProbeReport {
                subsample_tokens: 512,
                train_tokens: 384,
                test_tokens: 128,
                ridge_rel_lambda: 0.25,
                summaries: aggregate_prefetch_summaries(&probes),
                per_layer: probes,
            }),
        };
        let table = profile.format_summary_table();
        assert!(table.contains("Uneven Per-Expert") && table.contains("rung0_direct"));
        let json = serde_json::to_string(&profile).unwrap();
        let back: ExpertFreqProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(back.num_experts, 100);
        assert!(back.uneven_tier_plan.is_some() && back.prefetch_probe.is_some());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end linear Ridge and quadratic Rung-2 MLP OOD recall test"
    )]
    fn dual_ridge_and_rung2_mlp_ood_recall() {
        let mut rng_st = 0x1337_C0DE_55AA_9911u64;
        let mut next_f = || -> f32 {
            rng_st = rng_st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            u * 2.0 - 1.0
        };
        let (d, n_exp, topk, n_train, n_test) = (64, 32, 4, 96, 32);
        let n_all = n_train + n_test;
        let x_all: Vec<f32> = (0..n_all * d).map(|_| next_f()).collect();
        let gate_w = Dsv41LinearWeight::Fp32 {
            data: (0..n_exp * d).map(|_| next_f() * 0.5).collect(),
            out_dim: n_exp,
            in_dim: d,
        };
        let b_true: Vec<f32> = (0..n_exp).map(|_| next_f() * 0.25).collect();
        let y_all = compute_router_selection_scores_cpu(
            &x_all,
            n_all,
            d,
            &gate_w,
            &b_true,
            1.0,
            Dsv41ScoringFunc::Sigmoid,
        );
        let topk_all: Vec<u32> = (0..n_all)
            .flat_map(|i| {
                let mut pairs: Vec<(usize, f32)> = y_all[i * n_exp..(i + 1) * n_exp]
                    .iter()
                    .copied()
                    .enumerate()
                    .collect();
                pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                pairs.into_iter().take(topk).map(|(e, _)| e as u32)
            })
            .collect();
        let miss50 = compute_layer_lru_miss_flags(&topk_all, n_exp, topk, n_all, 0.50);
        let miss60 = compute_layer_lru_miss_flags(&topk_all, n_exp, topk, n_all, 0.60);
        let src = DualRidgeSource::fit(&x_all, n_train, n_test, d, 0.05);
        let pred = src.predict_test(&y_all[..n_train * n_exp], n_exp);
        let rec = evaluate_prefetch_predictions(
            &pred,
            &topk_all[n_train * topk..],
            &miss50[n_train * topk..],
            &miss60[n_train * topk..],
            n_test,
            n_exp,
            topk,
            &[4, 8, 12],
        );
        assert!(
            rec[0].topk_recall > 0.75
                && rec[2].topk_recall > 0.95
                && rec[2].lru50_miss_recall > 0.90
        );

        // Quadratic routing: Rung 2 MLP must beat linear Ridge on OOD test.
        let (dq, neq, k_quad, trq, teq) = (8, 8, 2, 512, 128);
        let xq: Vec<f32> = (0..(trq + teq) * dq).map(|_| next_f() * 1.5).collect();
        let mut yq = vec![0.0f32; (trq + teq) * neq];
        let mut tk_q = Vec::with_capacity((trq + teq) * k_quad);
        for i in 0..(trq + teq) {
            let mut pairs: Vec<(usize, f32)> = (0..neq)
                .map(|e| {
                    let s = xq[i * dq + e] * xq[i * dq + e];
                    yq[i * neq + e] = s;
                    (e, s)
                })
                .collect();
            pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            tk_q.extend(pairs.into_iter().take(k_quad).map(|(e, _)| e as u32));
        }
        let m50q = compute_layer_lru_miss_flags(&tk_q, neq, k_quad, trq + teq, 0.50);
        let m60q = compute_layer_lru_miss_flags(&tk_q, neq, k_quad, trq + teq, 0.60);
        let ridge_pred =
            DualRidgeSource::fit(&xq, trq, teq, dq, 0.25).predict_test(&yq[..trq * neq], neq);
        let mlp_pred = train_and_predict_rung2_mlp(
            &xq[..trq * dq],
            &tk_q[..trq * k_quad],
            &xq[trq * dq..],
            dq,
            neq,
            k_quad,
            64,
            60,
            42,
        );
        let r_rec = evaluate_prefetch_predictions(
            &ridge_pred,
            &tk_q[trq * k_quad..],
            &m50q[trq * k_quad..],
            &m60q[trq * k_quad..],
            teq,
            neq,
            k_quad,
            &[2, 4],
        );
        let m_rec = evaluate_prefetch_predictions(
            &mlp_pred,
            &tk_q[trq * k_quad..],
            &m50q[trq * k_quad..],
            &m60q[trq * k_quad..],
            teq,
            neq,
            k_quad,
            &[2, 4],
        );
        assert!(m_rec[0].topk_recall > r_rec[0].topk_recall + 0.30 && m_rec[1].topk_recall > 0.85);
    }
}
