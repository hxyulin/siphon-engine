//! Real-trace DeepSeek-V4.1 expert activation frequency, multi-chunk LRU cache-hit profiler,
//! uneven per-expert mixed-precision tier planner, and 3-rung lookahead prefetch probe.
//!
//! Streams all 40 decoder layers ONCE on CUDA GPU using untouched raw NVFP4 weights (zero
//! quantization), splitting arbitrarily long traces (e.g., 16K–24K tokens) into independent
//! `<= 4096`-token chunks so NVMe reads and raw expert slab uploads happen only once per layer.
//! Captures exact GPU router top-k expert assignments (`[seq_len, topk]`) across all chunks,
//! computes per-layer dead/cold/coverage statistics, builds a symmetric 30/40/30 uneven
//! mixed-precision tier plan (`0.00 GiB` net delta), runs exact `O(layers * seq_len * topk)`
//! per-layer LRU cache simulation, and optionally evaluates 3-rung lookahead prefetching:
//! - **Rung 0**: zero-training direct router lookahead (`gate_weight[l]` on `x_in[l - lead]`).
//! - **Rung 1**: exact closed-form dual/Woodbury ridge regression (`x_in[l - lead] -> logits[l]`).
//! - **Rung 2**: tiny 2-layer MLP (`d -> 128 -> n_exp`, AdamW + BCE-with-logits) on representative
//!   layers (`L5, L17, L28, L36`).

use std::{collections::VecDeque, fmt::Write as _, fs, path::Path};

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};

use siphon_runtime::dsv41::{Dsv41ScoringFunc, weights::Dsv41LinearWeight};

/// Default VRAM resident expert fractions simulated by [`profile_dsv41_expert_freq_gpu`].
pub const DEFAULT_LRU_RESIDENT_FRACS: [f64; 7] = [0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85];

/// Default maximum tokens per independent GPU chunk (`4096` keeps 6 chunks under ~2.5 GiB VRAM).
pub const DEFAULT_EXPERT_FREQ_CHUNK_SIZE: usize = 4096;

/// Default strided subsample size per layer for 3-rung lookahead prefetch probes (`1536` train / `512` OOD test).
pub const DEFAULT_PREFETCH_SUBSAMPLE: usize = 2048;

/// Default relative diagonal ridge damping (`lambda = rel_lambda * mean_diag(X X^T)`) for Rung 1.
pub const DEFAULT_RIDGE_REL_LAMBDA: f64 = 0.25;

/// Candidate top-K prefetch widths evaluated across all lookahead rungs.
pub const PREFETCH_K_VALUES: [usize; 3] = [6, 12, 18];

/// Candidate layer lookahead leads (`l - lead -> l`).
pub const PREFETCH_LEADS: [usize; 3] = [1, 2, 3];

/// Representative decoder layers where Rung 2 (2-layer MLP) is trained for apples-to-apples
/// comparison against Rung 0 and Rung 1.
pub const RUNG2_MLP_LAYERS: [usize; 4] = [5, 17, 28, 36];

/// Fixed always-resident VRAM footprint (dense + shared experts + `lm_head` + `embed`, GiB).
const FIXED_RESIDENT_GIB: f64 = 41.5;
/// Routed MoE expert footprint on a ~224.0 GiB packed checkpoint (`224.0 - 41.5`).
const MOE_224GIB_PACK_GIB: f64 = 224.0 - FIXED_RESIDENT_GIB;
/// Routed MoE expert footprint on a ~166.8 GiB packed checkpoint (`166.8 - 41.5`).
const MOE_167GIB_PACK_GIB: f64 = 166.8 - FIXED_RESIDENT_GIB;
/// Hidden width of the Rung 2 2-layer lookahead MLP (`d -> 128 -> n_exp`).
const RUNG2_MLP_HIDDEN: usize = 128;
/// Training epochs for the Rung 2 2-layer lookahead MLP.
const RUNG2_MLP_EPOCHS: usize = 25;

/// Configuration options for [`profile_dsv41_expert_freq_gpu_with_options`].
#[derive(Debug, Clone)]
pub struct ExpertFreqOptions {
    /// Maximum tokens per independent GPU chunk (`<= 4096`).
    pub chunk_size: usize,
    /// Enable 3-rung lookahead prefetch probe (Rung 0 Direct, Rung 1 Dual Ridge, Rung 2 MLP).
    pub prefetch_probe: bool,
    /// Target strided subsample token count per layer for lookahead prefetch probes.
    pub prefetch_subsample: usize,
    /// Relative ridge damping for Rung 1 closed-form dual ridge regression.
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
    /// Top-30% hottest experts promoted to precision tier `+1`.
    pub hot_experts: Vec<u32>,
    /// Bottom-30% coldest experts demoted to precision tier `-1`.
    pub cold_experts: Vec<u32>,
    /// Remaining middle-40% experts kept at baseline tier `0`.
    pub mid_expert_count: usize,
    /// Fraction of routed token activations covered by the hot (`+1`) tier.
    pub hot_token_coverage: f64,
    /// Fraction of routed token activations covered by the mid (`0`) tier.
    pub mid_token_coverage: f64,
    /// Fraction of routed token activations covered by the cold (`-1`) tier.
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
    /// Net checkpoint size change in GiB (`0.0` when `hot_experts_per_layer == cold_experts_per_layer`).
    pub net_size_delta_gib: f64,
    pub avg_hot_token_coverage: f64,
    pub avg_mid_token_coverage: f64,
    pub avg_cold_token_coverage: f64,
    pub layers: Vec<LayerUnevenTierPlan>,
}

/// Recall metrics for one `(rung, lead, k)` lookahead prefetch evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchRecallAtK {
    pub k: usize,
    /// Fraction of true top-`topk` routed experts covered by predicted top-`k`.
    pub topk_recall: f64,
    /// Fraction of 50%-residency LRU cache misses caught in advance by predicted top-`k`.
    pub lru50_miss_recall: f64,
    /// Fraction of 60%-residency LRU cache misses caught in advance by predicted top-`k`.
    pub lru60_miss_recall: f64,
}

/// Lookahead prefetch evaluation result for a single `(layer_id, lead, rung)` triple.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerPrefetchProbe {
    pub layer_id: usize,
    pub lead: usize,
    /// `"rung0_direct"`, `"rung1_ridge"`, or `"rung2_mlp"`.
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

/// Complete 3-rung lookahead prefetch probe report attached to [`ExpertFreqProfile`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchProbeReport {
    pub subsample_tokens: usize,
    pub train_tokens: usize,
    pub test_tokens: usize,
    pub ridge_rel_lambda: f64,
    pub summaries: Vec<PrefetchRungSummary>,
    pub per_layer: Vec<LayerPrefetchProbe>,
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
        let text = serde_json::to_string_pretty(self)?;
        fs::write(path, text)
            .with_context(|| format!("writing expert freq profile {}", path.display()))?;
        Ok(())
    }

    /// Formats a compact per-layer dead/cold/top90% summary table followed by the LRU hit-rate
    /// table, the uneven per-expert mixed-precision tier plan, and any 3-rung prefetch report.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "formats full frequency, LRU, uneven mixed-precision tier, and 3-rung prefetch summary tables"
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
            "\n=== DeepSeek-V4.1 Expert Frequency Profile (layers={}, experts={}, topk={}, seq_len={}{chunks_note}) ===",
            self.num_layers, self.num_experts, self.topk, self.seq_len
        );
        let _ = writeln!(
            out,
            "layer | dead  cold<=2 | top50%  top75%  top90% | top10_share"
        );
        let _ = writeln!(
            out,
            "------+---------------+------------------------+------------"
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
                l.top10_share * 100.0,
            );
        }
        if !self.layers.is_empty() {
            let n = self.layers.len() as f64;
            let avg_dead = self.layers.iter().map(|l| l.dead_experts).sum::<usize>() as f64 / n;
            let avg_cold = self
                .layers
                .iter()
                .map(|l| l.cold_experts_le2)
                .sum::<usize>() as f64
                / n;
            let avg_50 = self
                .layers
                .iter()
                .map(|l| l.experts_for_50pct)
                .sum::<usize>() as f64
                / n;
            let avg_75 = self
                .layers
                .iter()
                .map(|l| l.experts_for_75pct)
                .sum::<usize>() as f64
                / n;
            let avg_90 = self
                .layers
                .iter()
                .map(|l| l.experts_for_90pct)
                .sum::<usize>() as f64
                / n;
            let avg_top10 = self.layers.iter().map(|l| l.top10_share).sum::<f64>() / n;
            let _ = writeln!(
                out,
                "------+---------------+------------------------+------------"
            );
            let _ = writeln!(
                out,
                "  avg | {:>4.1}  {:>7.1} | {:>6.1}  {:>6.1}  {:>6.1} | {:>9.2}%",
                avg_dead,
                avg_cold,
                avg_50,
                avg_75,
                avg_90,
                avg_top10 * 100.0,
            );
        }

        let warmup = self.seq_len / 4;
        let _ = writeln!(
            out,
            "\n=== Per-Layer LRU Expert Cache Simulation (warmup=0..{warmup}, steady={warmup}..{}) ===",
            self.seq_len
        );
        let _ = writeln!(
            out,
            "res_frac | exp/layer | 224GiB_est | 167GiB_est | full_hit% | steady_hit% | misses/tok/layer"
        );
        let _ = writeln!(
            out,
            "---------+-----------+------------+------------+-----------+-------------+-----------------"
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
                sim.avg_misses_per_tok_layer,
            );
        }

        if let Some(plan) = &self.uneven_tier_plan {
            let _ = writeln!(
                out,
                "\n=== Uneven Per-Expert Mixed-Precision Tier Plan (30/40/30 symmetric, delta={:+.2} GiB) ===",
                plan.net_size_delta_gib
            );
            let _ = writeln!(
                out,
                "  tier +1 (hot  {:>3} exp/layer, {:>4.1}%): {:>6.2}% of routed token activations",
                plan.hot_experts_per_layer,
                plan.hot_frac * 100.0,
                plan.avg_hot_token_coverage * 100.0,
            );
            let _ = writeln!(
                out,
                "  tier  0 (mid  {:>3} exp/layer, {:>4.1}%): {:>6.2}% of routed token activations",
                plan.mid_experts_per_layer,
                plan.mid_frac * 100.0,
                plan.avg_mid_token_coverage * 100.0,
            );
            let _ = writeln!(
                out,
                "  tier -1 (cold {:>3} exp/layer, {:>4.1}%): {:>6.2}% of routed token activations",
                plan.cold_experts_per_layer,
                plan.cold_frac * 100.0,
                plan.avg_cold_token_coverage * 100.0,
            );
        }

        if let Some(probe) = &self.prefetch_probe {
            let _ = writeln!(
                out,
                "\n=== 3-Rung Lookahead Prefetch Probe (sub={}, train={}, ood_test={}, ridge_rel_lambda={:.2}) ===",
                probe.subsample_tokens,
                probe.train_tokens,
                probe.test_tokens,
                probe.ridge_rel_lambda
            );
            let _ = writeln!(
                out,
                "rung          | lead | layers |  K | topk_rec% | lru50_miss_rec% | lru60_miss_rec%"
            );
            let _ = writeln!(
                out,
                "--------------+------+--------+----+-----------+-----------------+----------------"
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
                        rk.lru60_miss_recall * 100.0,
                    );
                }
            }
        }
        out
    }
}

/// Computes exact activation histogram and skew/coverage metrics for one layer from its routed
/// `topk_ids` trace (`[seq_len * topk]`).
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

    let coverage_experts = |pct: u64| -> usize {
        if total == 0 {
            return 0;
        }
        let target = pct * total;
        let mut cum = 0u64;
        for (idx, &c) in sorted_desc.iter().enumerate() {
            cum += u64::from(c);
            if cum * 100 >= target {
                return idx + 1;
            }
        }
        sorted_desc.len()
    };

    let experts_for_50pct = coverage_experts(50);
    let experts_for_75pct = coverage_experts(75);
    let experts_for_90pct = coverage_experts(90);

    let top10_sum: u64 = sorted_desc.iter().take(10).map(|&c| u64::from(c)).sum();
    let top10_share = if total == 0 {
        0.0
    } else {
        (top10_sum as f64) / (total as f64)
    };

    LayerExpertFreq {
        layer_id,
        counts,
        dead_experts,
        cold_experts_le2,
        experts_for_50pct,
        experts_for_75pct,
        experts_for_90pct,
        top10_share,
    }
}

/// Builds a symmetric 30/40/30 uneven per-expert mixed-precision tier plan from full-trace layer
/// histograms (`+1` precision tier on top-30% hottest experts balanced by `-1` tier on bottom-30%
/// coldest experts for `0.00 GiB` net size delta).
#[must_use]
pub fn build_uneven_tier_plan(layers: &[LayerExpertFreq], num_experts: usize) -> UnevenTierPlan {
    #[expect(clippy::cast_sign_loss, reason = "num_experts * 0.30 is non-negative")]
    let hot_n = (((num_experts as f64) * 0.30).round() as usize).min(num_experts / 2);
    let cold_n = hot_n;
    let mid_n = num_experts.saturating_sub(hot_n + cold_n);

    let mut layer_plans = Vec::with_capacity(layers.len());
    let mut sum_hot = 0.0f64;
    let mut sum_mid = 0.0f64;
    let mut sum_cold = 0.0f64;

    for lf in layers {
        let mut ranked: Vec<(usize, u32)> = lf
            .counts
            .iter()
            .copied()
            .enumerate()
            .take(num_experts)
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let total: u64 = ranked.iter().map(|&(_, c)| u64::from(c)).sum();
        let hot_slice = &ranked[..hot_n.min(ranked.len())];
        let mid_end = (hot_n + mid_n).min(ranked.len());
        let mid_slice = &ranked[hot_slice.len()..mid_end];
        let cold_slice = &ranked[mid_end..];

        let hot_sum: u64 = hot_slice.iter().map(|&(_, c)| u64::from(c)).sum();
        let mid_sum: u64 = mid_slice.iter().map(|&(_, c)| u64::from(c)).sum();
        let cold_sum: u64 = cold_slice.iter().map(|&(_, c)| u64::from(c)).sum();

        let (hot_cov, mid_cov, cold_cov) = if total == 0 {
            (0.0, 0.0, 0.0)
        } else {
            let denom = total as f64;
            (
                (hot_sum as f64) / denom,
                (mid_sum as f64) / denom,
                (cold_sum as f64) / denom,
            )
        };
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
    UnevenTierPlan {
        hot_frac: (hot_n as f64) / ne_f,
        mid_frac: (mid_n as f64) / ne_f,
        cold_frac: (cold_n as f64) / ne_f,
        hot_experts_per_layer: hot_n,
        mid_experts_per_layer: mid_n,
        cold_experts_per_layer: cold_n,
        net_size_delta_gib: 0.0,
        avg_hot_token_coverage: if layers.is_empty() {
            0.0
        } else {
            sum_hot / denom_l
        },
        avg_mid_token_coverage: if layers.is_empty() {
            0.0
        } else {
            sum_mid / denom_l
        },
        avg_cold_token_coverage: if layers.is_empty() {
            0.0
        } else {
            sum_cold / denom_l
        },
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
    let mut resident_count = 0usize;
    let mut clock = 0u64;
    let mut full_hits = 0u64;
    let mut steady_hits = 0u64;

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
                        let mut evict_idx = 0usize;
                        let mut oldest_ts = u64::MAX;
                        for (idx, (&present, &ts)) in
                            in_cache.iter().zip(last_used.iter()).enumerate()
                        {
                            if present && ts < oldest_ts {
                                oldest_ts = ts;
                                evict_idx = idx;
                            }
                        }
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

/// Computes exact per-access LRU cache-miss flags (`[seq_len * topk]`) for one layer at
/// `resident_frac` (`flags[t * topk + j] == true` iff that routed expert missed the LRU cache).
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
    if cap >= num_experts || seq_len == 0 || topk == 0 {
        return flags;
    }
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
    flags
}

/// Exact `O(layers * seq_len * topk)` per-layer LRU expert-cache simulation across all
/// `resident_fracs`.
///
/// - For budgets where `resident_experts_per_layer >= num_experts` (100% resident), all experts
///   fit permanently in VRAM so there is zero offloading (`full_hit_rate = 1.0`,
///   `steady_hit_rate = 1.0`, `avg_misses_per_tok_layer = 0.0`).
/// - For partial budgets (`0 < cap < num_experts`), each layer starts with an empty LRU cache,
///   warms up over tokens `0..seq_len/4`, and reports both `full_hit_rate` (`0..seq_len`) and
///   post-warmup `steady_hit_rate` (`seq_len/4..seq_len`).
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

    let mut results = Vec::with_capacity(resident_fracs.len());
    let mut in_cache = vec![false; num_experts];
    let mut last_used = vec![0u64; num_experts];

    for &raw_frac in resident_fracs {
        let frac = raw_frac.clamp(0.0, 1.0);
        #[expect(clippy::cast_sign_loss, reason = "frac is clamped to [0.0, 1.0]")]
        let cap = (((num_experts as f64) * frac).round() as usize).min(num_experts);
        let est_gib_on_224gib_pack = FIXED_RESIDENT_GIB + MOE_224GIB_PACK_GIB * frac;
        let est_gib_on_167gib_pack = FIXED_RESIDENT_GIB + MOE_167GIB_PACK_GIB * frac;

        let (full_hit_rate, steady_hit_rate, avg_misses_per_tok_layer) = if total_accesses == 0 {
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
            let full_rate = (full_hits as f64) / (total_accesses as f64);
            let steady_rate = if steady_accesses == 0 {
                0.0
            } else {
                (steady_hits as f64) / (steady_accesses as f64)
            };
            let steady_misses = (steady_accesses as u64).saturating_sub(steady_hits);
            let avg_misses = if steady_tok_layers == 0 {
                0.0
            } else {
                (steady_misses as f64) / (steady_tok_layers as f64)
            };
            (full_rate, steady_rate, avg_misses)
        };

        results.push(LruBudgetSim {
            resident_frac: frac,
            resident_experts_per_layer: cap,
            est_gib_on_224gib_pack,
            est_gib_on_167gib_pack,
            full_hit_rate,
            steady_hit_rate,
            avg_misses_per_tok_layer,
        });
    }

    results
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

    // Unpack BF16 / FP32 gate weights once to contiguous f32 for fast SIMD dot products.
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
    let n_threads = cpu_worker_count().min(n_tok);
    let rows_per_thread = n_tok.div_ceil(n_threads);

    std::thread::scope(|s| {
        for (tid, out_chunk) in scores.chunks_mut(rows_per_thread * n_exp).enumerate() {
            let row0 = tid * rows_per_thread;
            let n_rows = out_chunk.len() / n_exp;
            let x_slice = &x_batch[row0 * d..(row0 + n_rows) * d];
            let w_ref = dense_w_f32.as_deref();
            s.spawn(move || {
                for r in 0..n_rows {
                    let xr = &x_slice[r * d..(r + 1) * d];
                    let dst = &mut out_chunk[r * n_exp..(r + 1) * n_exp];
                    if let Some(w) = w_ref {
                        for (e, out_e) in dst.iter_mut().enumerate() {
                            let w_row = &w[e * d..(e + 1) * d];
                            let mut acc = 0.0f32;
                            for (&wv, &xv) in w_row.iter().zip(xr) {
                                acc = wv.mul_add(xv, acc);
                            }
                            *out_e = acc * inv_t;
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
                                let sp = if *v > 20.0 { *v } else { v.exp().ln_1p() };
                                *v = sp.sqrt();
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
        }
    });

    scores
}

/// Evaluates predicted expert scores (`[n_eval, num_experts]`) against ground-truth `true_topk`
/// (`[n_eval, topk]`) and exact LRU cache-miss flags at 50% and 60% residency across `k_values`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluation compares predicted scores against ground-truth topk and two LRU miss flag masks"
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
    let mut topk_hits = vec![0u64; k_values.len()];
    let mut miss50_hits = vec![0u64; k_values.len()];
    let mut miss60_hits = vec![0u64; k_values.len()];
    let mut topk_total = 0u64;
    let mut miss50_total = 0u64;
    let mut miss60_total = 0u64;

    let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(num_experts);
    let mut rank_pos = vec![usize::MAX; num_experts];

    for i in 0..n_eval {
        let row = &pred_scores[i * num_experts..(i + 1) * num_experts];
        ranked.clear();
        ranked.extend(row.iter().copied().enumerate());
        if max_k < num_experts {
            ranked.select_nth_unstable_by(max_k - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            ranked[..max_k]
                .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        } else {
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        for (pos, &(eid, _)) in ranked[..max_k].iter().enumerate() {
            rank_pos[eid] = pos;
        }

        let t0 = i * topk;
        for j in 0..topk {
            let eid = true_topk[t0 + j] as usize;
            let pos = rank_pos.get(eid).copied().unwrap_or(usize::MAX);
            let m50 = miss50_flags.get(t0 + j).copied().unwrap_or(false);
            let m60 = miss60_flags.get(t0 + j).copied().unwrap_or(false);

            topk_total += 1;
            if m50 {
                miss50_total += 1;
            }
            if m60 {
                miss60_total += 1;
            }
            for (ki, &k) in k_values.iter().enumerate() {
                if pos < k {
                    topk_hits[ki] += 1;
                    if m50 {
                        miss50_hits[ki] += 1;
                    }
                    if m60 {
                        miss60_hits[ki] += 1;
                    }
                }
            }
        }

        for &(eid, _) in &ranked[..max_k] {
            rank_pos[eid] = usize::MAX;
        }
    }

    k_values
        .iter()
        .enumerate()
        .map(|(ki, &k)| PrefetchRecallAtK {
            k,
            topk_recall: if topk_total == 0 {
                0.0
            } else {
                (topk_hits[ki] as f64) / (topk_total as f64)
            },
            lru50_miss_recall: if miss50_total == 0 {
                1.0
            } else {
                (miss50_hits[ki] as f64) / (miss50_total as f64)
            },
            lru60_miss_recall: if miss60_total == 0 {
                1.0
            } else {
                (miss60_hits[ki] as f64) / (miss60_total as f64)
            },
        })
        .collect()
}

/// Precomputed Woodbury / dual ridge factorization for one source layer's subsampled FFN inputs
/// (`N_train << d`), reusable across leads `1, 2, 3` with zero redundant Gram builds or Cholesky
/// factorizations.
#[derive(Debug, Clone)]
pub struct DualRidgeSource {
    n_train: usize,
    n_test: usize,
    /// Lower-triangular Cholesky factor `L` (`[n_train, n_train]`, row-major `f64`) of
    /// `G = Xc_tr Xc_tr^T + lambda * I`.
    chol_l: Vec<f64>,
    /// Cross-Gram matrix `K_te = Xc_te Xc_tr^T` (`[n_test, n_train]`, row-major `f32`).
    k_test: Vec<f32>,
}

impl DualRidgeSource {
    /// Builds and factorizes the dual ridge Gram matrix from `x_all` (`[(n_train + n_test) * d]`),
    /// centering features using `x_train` means (yielding exact ridge regression with an
    /// unpenalized intercept).
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "builds centered train/test matrices, parallel Gram matrix, Cholesky factor, and cross-Gram"
    )]
    pub fn fit(x_all: &[f32], n_train: usize, n_test: usize, d: usize, rel_lambda: f64) -> Self {
        let mut x_mean = vec![0.0f64; d];
        for i in 0..n_train {
            let row = &x_all[i * d..(i + 1) * d];
            for (m, &v) in x_mean.iter_mut().zip(row) {
                *m += f64::from(v);
            }
        }
        let inv_n = 1.0 / (n_train.max(1) as f64);
        for m in &mut x_mean {
            *m *= inv_n;
        }
        let x_mean_f32: Vec<f32> = x_mean.iter().map(|&v| v as f32).collect();

        let mut centered_train = vec![0.0f32; n_train * d];
        for i in 0..n_train {
            let src = &x_all[i * d..(i + 1) * d];
            let dst = &mut centered_train[i * d..(i + 1) * d];
            for ((o, &v), &m) in dst.iter_mut().zip(src).zip(&x_mean_f32) {
                *o = v - m;
            }
        }
        let mut centered_test = vec![0.0f32; n_test * d];
        for i in 0..n_test {
            let src = &x_all[(n_train + i) * d..(n_train + i + 1) * d];
            let dst = &mut centered_test[i * d..(i + 1) * d];
            for ((o, &v), &m) in dst.iter_mut().zip(src).zip(&x_mean_f32) {
                *o = v - m;
            }
        }

        // Compute symmetric Gram matrix G = Xc_tr @ Xc_tr^T (`[n_train, n_train]`) in parallel.
        let mut gram = vec![0.0f64; n_train * n_train];
        let n_threads = cpu_worker_count().min(n_train.max(1));
        let rows_per_t = n_train.div_ceil(n_threads);
        let train_mat = centered_train.as_slice();
        std::thread::scope(|s| {
            for (tid, g_chunk) in gram.chunks_mut(rows_per_t * n_train).enumerate() {
                let r0 = tid * rows_per_t;
                let nr = g_chunk.len() / n_train;
                s.spawn(move || {
                    for dr in 0..nr {
                        let i = r0 + dr;
                        let xi = &train_mat[i * d..(i + 1) * d];
                        let out_row = &mut g_chunk[dr * n_train..(dr + 1) * n_train];
                        for j in 0..=i {
                            let xj = &train_mat[j * d..(j + 1) * d];
                            let mut dot = 0.0f32;
                            for (&a, &b) in xi.iter().zip(xj) {
                                dot = a.mul_add(b, dot);
                            }
                            out_row[j] = f64::from(dot);
                        }
                    }
                });
            }
        });
        let mut trace = 0.0f64;
        for i in 0..n_train {
            trace += gram[i * n_train + i];
        }
        let mean_diag = (trace / (n_train.max(1) as f64)).max(1e-6);
        let lambda = (rel_lambda.max(1e-6)) * mean_diag;
        for i in 0..n_train {
            gram[i * n_train + i] += lambda;
        }

        // In-place Cholesky factorization G = L L^T on lower triangle of `gram`.
        for j in 0..n_train {
            let mut diag = gram[j * n_train + j];
            for k in 0..j {
                let ljk = gram[j * n_train + k];
                diag -= ljk * ljk;
            }
            let ljj = diag.max(1e-12).sqrt();
            gram[j * n_train + j] = ljj;
            let inv_ljj = 1.0 / ljj;
            for i in (j + 1)..n_train {
                let mut sum = gram[i * n_train + j];
                let row_i = i * n_train;
                let row_j = j * n_train;
                for k in 0..j {
                    sum -= gram[row_i + k] * gram[row_j + k];
                }
                gram[row_i + j] = sum * inv_ljj;
            }
            for k in (j + 1)..n_train {
                gram[j * n_train + k] = 0.0;
            }
        }

        // Compute cross-Gram K_te = Xc_te @ Xc_tr^T (`[n_test, n_train]`) in parallel.
        let mut k_test = vec![0.0f32; n_test * n_train];
        if n_test > 0 {
            let n_threads_te = cpu_worker_count().min(n_test);
            let te_per_t = n_test.div_ceil(n_threads_te);
            let test_mat = centered_test.as_slice();
            std::thread::scope(|s| {
                for (tid, k_chunk) in k_test.chunks_mut(te_per_t * n_train).enumerate() {
                    let r0 = tid * te_per_t;
                    let nr = k_chunk.len() / n_train;
                    s.spawn(move || {
                        for dr in 0..nr {
                            let xi = &test_mat[(r0 + dr) * d..(r0 + dr + 1) * d];
                            let out_row = &mut k_chunk[dr * n_train..(dr + 1) * n_train];
                            for (j, dst) in out_row.iter_mut().enumerate() {
                                let xj = &train_mat[j * d..(j + 1) * d];
                                let mut dot = 0.0f32;
                                for (&a, &b) in xi.iter().zip(xj) {
                                    dot = a.mul_add(b, dot);
                                }
                                *dst = dot;
                            }
                        }
                    });
                }
            });
        }

        Self {
            n_train,
            n_test,
            chol_l: gram,
            k_test,
        }
    }

    /// Computes exact OOD closed-form dual ridge predictions `Y_pred_test` (`[n_test, n_out]`)
    /// given training targets `y_train` (`[n_train, n_out]`).
    #[must_use]
    pub fn predict_test(&self, y_train: &[f32], n_out: usize) -> Vec<f32> {
        let n_train = self.n_train;
        let n_test = self.n_test;
        if n_train == 0 || n_test == 0 || n_out == 0 {
            return vec![0.0f32; n_test * n_out];
        }

        // Compute per-output column mean on train for unpenalized intercept.
        let mut y_mean = vec![0.0f64; n_out];
        for i in 0..n_train {
            let row = &y_train[i * n_out..(i + 1) * n_out];
            for (m, &v) in y_mean.iter_mut().zip(row) {
                *m += f64::from(v);
            }
        }
        let inv_n = 1.0 / (n_train as f64);
        for m in &mut y_mean {
            *m *= inv_n;
        }

        // Solve L L^T A = Yc_tr in parallel over output columns; store A transposed `[n_out, n_train]`.
        let mut alpha_t = vec![0.0f32; n_out * n_train];
        let n_threads = cpu_worker_count().min(n_out);
        let cols_per_t = n_out.div_ceil(n_threads);
        let chol = self.chol_l.as_slice();
        let y_mean_ref = y_mean.as_slice();

        std::thread::scope(|s| {
            for (tid, a_chunk) in alpha_t.chunks_mut(cols_per_t * n_train).enumerate() {
                let c0 = tid * cols_per_t;
                let nc = a_chunk.len() / n_train;
                s.spawn(move || {
                    let mut rhs = vec![0.0f64; n_train];
                    for dc in 0..nc {
                        let e = c0 + dc;
                        let mean_e = y_mean_ref[e];
                        for i in 0..n_train {
                            rhs[i] = f64::from(y_train[i * n_out + e]) - mean_e;
                        }
                        // Forward substitution: L z = rhs
                        for i in 0..n_train {
                            let row = i * n_train;
                            let mut sum = rhs[i];
                            for k in 0..i {
                                sum -= chol[row + k] * rhs[k];
                            }
                            rhs[i] = sum / chol[row + i];
                        }
                        // Back substitution: L^T a = z
                        for i in (0..n_train).rev() {
                            let mut sum = rhs[i];
                            for k in (i + 1)..n_train {
                                sum -= chol[k * n_train + i] * rhs[k];
                            }
                            rhs[i] = sum / chol[i * n_train + i];
                        }
                        let dst = &mut a_chunk[dc * n_train..(dc + 1) * n_train];
                        for (o, &v) in dst.iter_mut().zip(&rhs) {
                            *o = v as f32;
                        }
                    }
                });
            }
        });

        // Y_pred_te = K_te @ A + y_mean (`[n_test, n_out]`) in parallel over test rows.
        let mut pred = vec![0.0f32; n_test * n_out];
        let n_threads_te = cpu_worker_count().min(n_test);
        let te_per_t = n_test.div_ceil(n_threads_te);
        let k_te = self.k_test.as_slice();
        let alpha_ref = alpha_t.as_slice();

        std::thread::scope(|s| {
            for (tid, p_chunk) in pred.chunks_mut(te_per_t * n_out).enumerate() {
                let r0 = tid * te_per_t;
                let nr = p_chunk.len() / n_out;
                s.spawn(move || {
                    for dr in 0..nr {
                        let k_row = &k_te[(r0 + dr) * n_train..(r0 + dr + 1) * n_train];
                        let out_row = &mut p_chunk[dr * n_out..(dr + 1) * n_out];
                        for (e, dst) in out_row.iter_mut().enumerate() {
                            let a_col = &alpha_ref[e * n_train..(e + 1) * n_train];
                            let mut acc = y_mean_ref[e] as f32;
                            for (&kv, &av) in k_row.iter().zip(a_col) {
                                acc = kv.mul_add(av, acc);
                            }
                            *dst = acc;
                        }
                    }
                });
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
        // Uniform in [-1, 1] scaled by `scale`.
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }
}

/// Trains a tiny 2-layer MLP (`d -> hidden_dim -> n_exp`, ReLU hidden activation) with AdamW and
/// BCE-with-logits on multi-hot `topk_train` targets, returning predicted logits `[n_test, n_exp]`
/// on held-out `x_test`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "self-contained multi-threaded 2-layer MLP AdamW + BCE-with-logits trainer"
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
    let scale1 = (2.0 / (d as f32)).sqrt();
    let scale2 = (1.0 / (hidden_dim as f32)).sqrt();

    let mut w1 = vec![0.0f32; hidden_dim * d];
    for v in &mut w1 {
        *v = rng.next_f32_centered(scale1);
    }
    let mut b1 = vec![0.0f32; hidden_dim];

    let mut w2 = vec![0.0f32; n_exp * hidden_dim];
    for v in &mut w2 {
        *v = rng.next_f32_centered(scale2);
    }
    // Calibrated log-odds prior initialization for output bias `b2`.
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

    // AdamW moments.
    let mut mom1_w1 = vec![0.0f32; w1.len()];
    let mut mom2_w1 = vec![0.0f32; w1.len()];
    let mut mom1_bias1 = vec![0.0f32; b1.len()];
    let mut mom2_bias1 = vec![0.0f32; b1.len()];
    let mut mom1_w2 = vec![0.0f32; w2.len()];
    let mut mom2_w2 = vec![0.0f32; w2.len()];
    let mut mom1_bias2 = vec![0.0f32; b2.len()];
    let mut mom2_bias2 = vec![0.0f32; b2.len()];

    let batch_size = 64usize.min(n_train);
    let lr_max = 3.0e-3f32;
    let lr_min = 3.0e-4f32;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1.0e-8f32;
    let wd = 1.0e-2f32;
    let pos_weight = 2.0f32;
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

    for _epoch in 0..epochs {
        // Fisher-Yates shuffle.
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }

        for batch in order.chunks(batch_size) {
            let bs = batch.len();
            step += 1;
            let progress = ((step - 1) as f32 / total_steps).clamp(0.0, 1.0);
            let lr =
                lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f32::consts::PI * progress).cos());
            let bc1 = 1.0 / (1.0 - beta1.powi(step));
            let bc2 = 1.0 / (1.0 - beta2.powi(step));
            let inv_bs = 1.0 / (bs as f32);

            for (bi, &idx) in batch.iter().enumerate() {
                x_b[bi * d..(bi + 1) * d].copy_from_slice(&x_train[idx * d..(idx + 1) * d]);
            }

            // Forward layer 1: A1 = ReLU(X_b @ W1^T + b1), parallel over batch rows.
            let x_b_ref = &x_b[..bs * d];
            let w1_ref = w1.as_slice();
            let b1_ref = b1.as_slice();
            let b_threads = n_threads.min(bs);
            let b_per_t = bs.div_ceil(b_threads);
            std::thread::scope(|s| {
                for (tid, a_chunk) in a1[..bs * hidden_dim]
                    .chunks_mut(b_per_t * hidden_dim)
                    .enumerate()
                {
                    let b0 = tid * b_per_t;
                    let nb = a_chunk.len() / hidden_dim;
                    s.spawn(move || {
                        for db in 0..nb {
                            let xr = &x_b_ref[(b0 + db) * d..(b0 + db + 1) * d];
                            let dst = &mut a_chunk[db * hidden_dim..(db + 1) * hidden_dim];
                            for (h, out_h) in dst.iter_mut().enumerate() {
                                let w_row = &w1_ref[h * d..(h + 1) * d];
                                let mut acc = b1_ref[h];
                                for (&wv, &xv) in w_row.iter().zip(xr) {
                                    acc = wv.mul_add(xv, acc);
                                }
                                *out_h = acc.max(0.0);
                            }
                        }
                    });
                }
            });

            // Forward layer 2 + BCE-with-logits gradient dZ2 (`[bs, n_exp]`).
            for (bi, &idx) in batch.iter().enumerate() {
                let ah = &a1[bi * hidden_dim..(bi + 1) * hidden_dim];
                let dz_row = &mut dz2[bi * n_exp..(bi + 1) * n_exp];
                for (e, dz_e) in dz_row.iter_mut().enumerate() {
                    let w_row = &w2[e * hidden_dim..(e + 1) * hidden_dim];
                    let mut logit = b2[e];
                    for (&wv, &av) in w_row.iter().zip(ah) {
                        logit = wv.mul_add(av, logit);
                    }
                    let prob = 1.0 / (1.0 + (-logit).exp());
                    *dz_e = prob * inv_bs;
                }
                let t0 = idx * topk;
                for &eid_u32 in &topk_train[t0..(t0 + topk).min(topk_train.len())] {
                    let e = eid_u32 as usize;
                    if e < n_exp {
                        // BCE with pos_weight: d/dz [ -pw * y * log(p) - (1-y)*log(1-p) ]
                        // for y=1 is pw * (p - 1); currently dz_row[e] = p * inv_bs.
                        let p = dz_row[e] * (bs as f32);
                        dz_row[e] = pos_weight * (p - 1.0) * inv_bs;
                    }
                }
            }

            // Backward layer 2: dW2, db2, and dA1 * ReLU'(Z1).
            gw2.fill(0.0);
            gb2.fill(0.0);
            da1[..bs * hidden_dim].fill(0.0);
            for bi in 0..bs {
                let ah = &a1[bi * hidden_dim..(bi + 1) * hidden_dim];
                let grad_out_row = &dz2[bi * n_exp..(bi + 1) * n_exp];
                let grad_hidden_row = &mut da1[bi * hidden_dim..(bi + 1) * hidden_dim];
                for e in 0..n_exp {
                    let g = grad_out_row[e];
                    gb2[e] += g;
                    let w_row = &w2[e * hidden_dim..(e + 1) * hidden_dim];
                    let gw_row = &mut gw2[e * hidden_dim..(e + 1) * hidden_dim];
                    for h in 0..hidden_dim {
                        gw_row[h] = g.mul_add(ah[h], gw_row[h]);
                        grad_hidden_row[h] = g.mul_add(w_row[h], grad_hidden_row[h]);
                    }
                }
                for (da, &a) in grad_hidden_row.iter_mut().zip(ah) {
                    if a <= 0.0 {
                        *da = 0.0;
                    }
                }
            }

            // AdamW update on W2 and b2.
            for i in 0..w2.len() {
                let g = gw2[i];
                mom1_w2[i] = beta1.mul_add(mom1_w2[i], (1.0 - beta1) * g);
                mom2_w2[i] = beta2.mul_add(mom2_w2[i], (1.0 - beta2) * g * g);
                let m_hat = mom1_w2[i] * bc1;
                let v_hat = mom2_w2[i] * bc2;
                w2[i] = w2[i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps);
            }
            for i in 0..b2.len() {
                let g = gb2[i];
                mom1_bias2[i] = beta1.mul_add(mom1_bias2[i], (1.0 - beta1) * g);
                mom2_bias2[i] = beta2.mul_add(mom2_bias2[i], (1.0 - beta2) * g * g);
                let m_hat = mom1_bias2[i] * bc1;
                let v_hat = mom2_bias2[i] * bc2;
                b2[i] -= lr * m_hat / (v_hat.sqrt() + eps);
            }

            // Backward layer 1 + fused AdamW update on W1, b1 in parallel across hidden rows `h`.
            let da1_ref = &da1[..bs * hidden_dim];
            std::thread::scope(|s| {
                let w1_chunks = w1.chunks_mut(h_per_t * d);
                let weight_mom1_chunks = mom1_w1.chunks_mut(h_per_t * d);
                let weight_mom2_chunks = mom2_w1.chunks_mut(h_per_t * d);
                let b1_chunks = b1.chunks_mut(h_per_t);
                let bias_mom1_chunks = mom1_bias1.chunks_mut(h_per_t);
                let bias_mom2_chunks = mom2_bias1.chunks_mut(h_per_t);

                for (tid, (((((wc, mwc), vwc), bc), mbc), vbc)) in w1_chunks
                    .zip(weight_mom1_chunks)
                    .zip(weight_mom2_chunks)
                    .zip(b1_chunks)
                    .zip(bias_mom1_chunks)
                    .zip(bias_mom2_chunks)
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
                                if g == 0.0 {
                                    continue;
                                }
                                gb += g;
                                let xr = &x_b_ref[bi * d..(bi + 1) * d];
                                for (dst, &xv) in grad_row.iter_mut().zip(xr) {
                                    *dst = g.mul_add(xv, *dst);
                                }
                            }
                            // AdamW on b1[h]
                            mbc[dh] = beta1.mul_add(mbc[dh], (1.0 - beta1) * gb);
                            vbc[dh] = beta2.mul_add(vbc[dh], (1.0 - beta2) * gb * gb);
                            bc[dh] -= lr * (mbc[dh] * bc1) / ((vbc[dh] * bc2).sqrt() + eps);

                            // AdamW on W1[h, 0..d]
                            let w_row = &mut wc[dh * d..(dh + 1) * d];
                            let m_row = &mut mwc[dh * d..(dh + 1) * d];
                            let v_row = &mut vwc[dh * d..(dh + 1) * d];
                            let decay = 1.0 - lr * wd;
                            for j in 0..d {
                                let g = grad_row[j];
                                m_row[j] = beta1.mul_add(m_row[j], (1.0 - beta1) * g);
                                v_row[j] = beta2.mul_add(v_row[j], (1.0 - beta2) * g * g);
                                let m_hat = m_row[j] * bc1;
                                let v_hat = v_row[j] * bc2;
                                w_row[j] = w_row[j] * decay - lr * m_hat / (v_hat.sqrt() + eps);
                            }
                        }
                    });
                }
            });
        }
    }

    // Predict on held-out `x_test` (`[n_test, n_exp]`).
    let mut pred = vec![0.0f32; n_test * n_exp];
    let te_threads = cpu_worker_count().min(n_test);
    let te_per_t = n_test.div_ceil(te_threads);
    let w1_ref = w1.as_slice();
    let b1_ref = b1.as_slice();
    let w2_ref = w2.as_slice();
    let b2_ref = b2.as_slice();

    std::thread::scope(|s| {
        for (tid, p_chunk) in pred.chunks_mut(te_per_t * n_exp).enumerate() {
            let r0 = tid * te_per_t;
            let nr = p_chunk.len() / n_exp;
            s.spawn(move || {
                let mut h_act = vec![0.0f32; hidden_dim];
                for dr in 0..nr {
                    let xr = &x_test[(r0 + dr) * d..(r0 + dr + 1) * d];
                    for (h, dst) in h_act.iter_mut().enumerate() {
                        let w_row = &w1_ref[h * d..(h + 1) * d];
                        let mut acc = b1_ref[h];
                        for (&wv, &xv) in w_row.iter().zip(xr) {
                            acc = wv.mul_add(xv, acc);
                        }
                        *dst = acc.max(0.0);
                    }
                    let out_row = &mut p_chunk[dr * n_exp..(dr + 1) * n_exp];
                    for (e, dst) in out_row.iter_mut().enumerate() {
                        let w_row = &w2_ref[e * hidden_dim..(e + 1) * hidden_dim];
                        let mut acc = b2_ref[e];
                        for (&wv, &av) in w_row.iter().zip(&h_act) {
                            acc = wv.mul_add(av, acc);
                        }
                        *dst = acc;
                    }
                }
            });
        }
    });

    pred
}

/// Aggregates per-layer lookahead prefetch results into mean recall per `(rung, lead)`.
#[must_use]
pub fn aggregate_prefetch_summaries(per_layer: &[LayerPrefetchProbe]) -> Vec<PrefetchRungSummary> {
    let rung_order = ["rung0_direct", "rung1_ridge", "rung2_mlp"];
    let mut summaries = Vec::new();
    for rung in rung_order {
        for lead in PREFETCH_LEADS {
            let matching: Vec<&LayerPrefetchProbe> = per_layer
                .iter()
                .filter(|p| p.rung == rung && p.lead == lead)
                .collect();
            if matching.is_empty() {
                continue;
            }
            let n_l = matching.len() as f64;
            let k_len = matching[0].recall_at_k.len();
            let mut avg_rk = Vec::with_capacity(k_len);
            for ki in 0..k_len {
                let k = matching[0].recall_at_k[ki].k;
                let topk_recall = matching
                    .iter()
                    .map(|p| p.recall_at_k[ki].topk_recall)
                    .sum::<f64>()
                    / n_l;
                let lru50_miss_recall = matching
                    .iter()
                    .map(|p| p.recall_at_k[ki].lru50_miss_recall)
                    .sum::<f64>()
                    / n_l;
                let lru60_miss_recall = matching
                    .iter()
                    .map(|p| p.recall_at_k[ki].lru60_miss_recall)
                    .sum::<f64>()
                    / n_l;
                avg_rk.push(PrefetchRecallAtK {
                    k,
                    topk_recall,
                    lru50_miss_recall,
                    lru60_miss_recall,
                });
            }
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

/// Helper that evaluates Rung 0, Rung 1, and (on representative layers) Rung 2 for target layer
/// `layer_id` against all available source layers in `window`, then pushes `layer_id` into the
/// sliding window (retaining at most the last 3 layers).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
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

    for src in window.iter() {
        let lead = layer_id.saturating_sub(src.layer_id);
        if !PREFETCH_LEADS.contains(&lead) {
            continue;
        }
        let src_x_test = &src.x_sub[train_n * d..n_sub * d];

        // Rung 0: zero-training direct router lookahead (`gate_weight[l]` on `x_in[l - lead]`).
        let r0_scores = compute_router_selection_scores_cpu(
            src_x_test,
            n_test,
            d,
            gate_weight,
            gate_bias,
            gate_temp,
            scoring,
        );
        let r0_rec = evaluate_prefetch_predictions(
            &r0_scores,
            topk_test,
            miss50_test,
            miss60_test,
            n_test,
            n_exp,
            topk,
            &PREFETCH_K_VALUES,
        );
        probes_out.push(LayerPrefetchProbe {
            layer_id,
            lead,
            rung: "rung0_direct".to_owned(),
            eval_tokens: n_test,
            recall_at_k: r0_rec,
        });

        // Rung 1: exact closed-form dual/Woodbury ridge regression (`x_in[l - lead] -> logits[l]`).
        let r1_scores = src.ridge_source.predict_test(&router_logits_train, n_exp);
        let r1_rec = evaluate_prefetch_predictions(
            &r1_scores,
            topk_test,
            miss50_test,
            miss60_test,
            n_test,
            n_exp,
            topk,
            &PREFETCH_K_VALUES,
        );
        probes_out.push(LayerPrefetchProbe {
            layer_id,
            lead,
            rung: "rung1_ridge".to_owned(),
            eval_tokens: n_test,
            recall_at_k: r1_rec,
        });

        // Rung 2: tiny 2-layer MLP (`d -> 128 -> n_exp`, AdamW + BCE-with-logits) on representative layers.
        if run_rung2 {
            let seed = ((layer_id as u64) << 16) ^ (lead as u64) ^ 0x4D4C_5032;
            let r2_scores = train_and_predict_rung2_mlp(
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
            let r2_rec = evaluate_prefetch_predictions(
                &r2_scores,
                topk_test,
                miss50_test,
                miss60_test,
                n_test,
                n_exp,
                topk,
                &PREFETCH_K_VALUES,
            );
            probes_out.push(LayerPrefetchProbe {
                layer_id,
                lead,
                rung: "rung2_mlp".to_owned(),
                eval_tokens: n_test,
                recall_at_k: r2_rec,
            });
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

#[cfg(any(target_os = "linux", target_os = "windows"))]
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
    reason = "streams all 40 decoder layers once across multiple independent GPU chunks and runs optional 3-rung lookahead prefetch probes"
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
    use std::time::Instant;

    let num_layers = cfg.num_hidden_layers;
    let d = cfg.hidden_size;
    let topk = cfg.num_experts_per_tok.min(cfg.n_routed_experts);
    let engram_layers = &cfg.engram_layer_ids;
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
    let mut prefetch_probes: Vec<LayerPrefetchProbe> = Vec::new();

    for l in 0..num_layers {
        let lt0 = Instant::now();
        let lw = reader.load_single_layer(l, cfg, manifest, engram_store, engram_layers)?;
        let dense_raw = cuda_eval.upload_dense_layer(&lw)?;
        let n_exp = lw.ffn.experts_w1.num_experts();

        let mut layer_topk = Vec::with_capacity(total_seq_len * topk);
        let mut x_sub = if opts.prefetch_probe {
            Vec::with_capacity(n_sub * d)
        } else {
            Vec::new()
        };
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
            cuda_eval.synchronize()?;
        } else {
            cuda_eval.synchronize()?;
        }
        drop(dense_raw);

        if opts.prefetch_probe && x_sub.len() == n_sub * d && train_n > 0 && test_n > 0 {
            let miss50_full =
                compute_layer_lru_miss_flags(&layer_topk, n_exp, topk, total_seq_len, 0.50);
            let miss60_full =
                compute_layer_lru_miss_flags(&layer_topk, n_exp, topk, total_seq_len, 0.60);
            let mut topk_sub = Vec::with_capacity(n_sub * topk);
            let mut miss50_sub = Vec::with_capacity(n_sub * topk);
            let mut miss60_sub = Vec::with_capacity(n_sub * topk);
            for &t in &sub_indices {
                let s0 = t * topk;
                let s1 = s0 + topk;
                topk_sub.extend_from_slice(&layer_topk[s0..s1]);
                miss50_sub.extend_from_slice(&miss50_full[s0..s1]);
                miss60_sub.extend_from_slice(&miss60_full[s0..s1]);
            }
            evaluate_layer_prefetch_step(
                l,
                x_sub,
                &topk_sub,
                &miss50_sub,
                &miss60_sub,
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
            layer_freq.top10_share * 100.0,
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

/// Streams all layers of `model_dir` ONCE on CUDA GPU using untouched raw NVFP4 weights (zero
/// quantization), splitting `tokens` into independent chunks (`<= 4096` tokens each), collects
/// exact per-layer routed top-k expert traces across all chunks, runs per-layer LRU cache
/// simulation + uneven mixed-precision tier planning + optional 3-rung lookahead prefetch probe,
/// prints a summary table to stderr, and writes pretty JSON to `out_json`.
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

    const ENGRAM_CACHE_BYTES: usize = 64 * 1024 * 1024;
    ensure!(!tokens.is_empty(), "tokens must be non-empty");
    let t_start = Instant::now();

    let cfg = Dsv41Config::from_dir(model_dir)?;
    let manifest = Dsv41QuantManifest::load_optional(model_dir)?;
    let mut reader = SafetensorsShardIndex::open(model_dir)?;
    let engram_store = (!cfg.engram_layer_ids.is_empty())
        .then(|| {
            EngramDiskStore::open_from_dir(model_dir, &cfg.engram_layer_ids, ENGRAM_CACHE_BYTES)
        })
        .transpose()?
        .map(Arc::new);
    let engram_token_map = (!cfg.engram_layer_ids.is_empty())
        .then(|| load_or_build_compressed_token_map(model_dir))
        .transpose()?;

    let (seq_len, num_layers, num_experts) =
        (tokens.len(), cfg.num_hidden_layers, cfg.n_routed_experts);
    let topk = cfg.num_experts_per_tok.min(num_experts);
    let chunk_size = opts.chunk_size.max(1);
    let chunks: Vec<&[u32]> = tokens.chunks(chunk_size).collect();
    let max_chunk_len = chunks.iter().map(|c| c.len()).max().unwrap_or(1);
    let mut chunk_spans = Vec::with_capacity(chunks.len());
    let mut off = 0usize;
    for c in &chunks {
        chunk_spans.push((off, c.len()));
        off += c.len();
    }

    eprintln!(
        "[expert-freq] streaming {seq_len} tokens in {} chunk(s) of <= {max_chunk_len} tokens (prefetch_probe={}, subsample={})",
        chunks.len(),
        opts.prefetch_probe,
        opts.prefetch_subsample
    );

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
    let uneven_tier_plan = Some(build_uneven_tier_plan(&layers_out, num_experts));
    let profile = ExpertFreqProfile {
        model_dir: model_dir.display().to_string(),
        num_layers,
        num_experts,
        topk,
        seq_len,
        chunk_size: max_chunk_len,
        num_chunks: chunks.len(),
        layers: layers_out,
        lru_simulations,
        uneven_tier_plan,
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

/// Convenience entry point using [`ExpertFreqOptions::default`].
pub fn profile_dsv41_expert_freq_gpu(
    model_dir: &Path,
    tokens: &[u32],
    out_json: &Path,
) -> Result<ExpertFreqProfile> {
    profile_dsv41_expert_freq_gpu_with_options(
        model_dir,
        tokens,
        out_json,
        &ExpertFreqOptions::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zipf_skewed_routing_produces_exact_dead_cold_and_coverage_counts() {
        // 16 experts, 100 total activations with exact Zipf-like counts:
        // e0=35, e1=20, e2=15, e3=10, e4=10, e5=5, e6=2, e7=2, e8=1, e9..e15=0
        let spec = [
            (0u32, 35usize),
            (1, 20),
            (2, 15),
            (3, 10),
            (4, 10),
            (5, 5),
            (6, 2),
            (7, 2),
            (8, 1),
        ];
        let mut trace = Vec::with_capacity(100);
        for (eid, count) in spec {
            trace.extend(std::iter::repeat_n(eid, count));
        }

        let freq = summarize_layer_expert_freq(7, &trace, 16);
        assert_eq!(freq.layer_id, 7);
        assert_eq!(freq.counts.len(), 16);
        assert_eq!(freq.counts[0], 35);
        assert_eq!(freq.counts[8], 1);
        assert_eq!(freq.counts[9], 0);
        // e9..e15 => 7 dead experts
        assert_eq!(freq.dead_experts, 7);
        // dead (7) + e6 (2) + e7 (2) + e8 (1) => 10 experts with count <= 2
        assert_eq!(freq.cold_experts_le2, 10);
        // Cumulative: [35, 55, 70, 80, 90, 95, 97, 99, 100]
        assert_eq!(freq.experts_for_50pct, 2); // 35+20 = 55 >= 50
        assert_eq!(freq.experts_for_75pct, 4); // 35+20+15+10 = 80 >= 75
        assert_eq!(freq.experts_for_90pct, 5); // 35+20+15+10+10 = 90 >= 90
        // Top-10 experts cover all 100 activations (only 9 active experts).
        assert!((freq.top10_share - 1.0).abs() < 1e-12);

        // Verify top10_share when >10 experts are active: 12 experts each activated 10 times.
        let uniform12: Vec<u32> = (0u32..12)
            .flat_map(|e| std::iter::repeat_n(e, 10))
            .collect();
        let u_freq = summarize_layer_expert_freq(0, &uniform12, 12);
        assert_eq!(u_freq.dead_experts, 0);
        assert_eq!(u_freq.cold_experts_le2, 0);
        assert_eq!(u_freq.experts_for_50pct, 6);
        assert_eq!(u_freq.experts_for_75pct, 9);
        assert_eq!(u_freq.experts_for_90pct, 11);
        assert!((u_freq.top10_share - (100.0 / 120.0)).abs() < 1e-12);
    }

    #[test]
    fn lru_simulation_is_monotonic_and_reaches_one_at_full_residency() {
        // 4 layers, 32 experts, topk = 4, seq_len = 128 tokens with a mix of hot core + rotating
        // working-set experts so partial budgets produce non-trivial intermediate hit rates.
        let num_layers = 4usize;
        let num_experts = 32usize;
        let topk = 4usize;
        let seq_len = 128usize;

        let mut layer_traces = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut trace = Vec::with_capacity(seq_len * topk);
            for t in 0..seq_len {
                // 2 hot experts + 1 medium-locality expert + 1 rotating cold expert (all distinct)
                let e0 = ((l * 3) % num_experts) as u32;
                let e1 = ((l * 3 + 1) % num_experts) as u32;
                let e2 = ((l * 3 + 2 + (t / 8) % 10) % num_experts) as u32;
                let e3 = ((l * 3 + 12 + (t % 20)) % num_experts) as u32;
                trace.extend_from_slice(&[e0, e1, e2, e3]);
            }
            layer_traces.push(trace);
        }

        let fracs = [0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 1.0];
        let sims = simulate_lru_cache_hits(&layer_traces, num_experts, topk, seq_len, &fracs);
        assert_eq!(sims.len(), fracs.len());

        // Zero budget => 0 hits and topk misses/tok/layer.
        assert!((sims[0].full_hit_rate - 0.0).abs() < 1e-12);
        assert!((sims[0].steady_hit_rate - 0.0).abs() < 1e-12);
        assert!((sims[0].avg_misses_per_tok_layer - topk as f64).abs() < 1e-12);

        // Monotonicity across increasing resident_frac.
        for win in sims.windows(2) {
            assert!(
                win[1].resident_experts_per_layer >= win[0].resident_experts_per_layer,
                "resident_experts_per_layer must be non-decreasing"
            );
            assert!(
                win[1].full_hit_rate + 1e-12 >= win[0].full_hit_rate,
                "full_hit_rate decreased from {} ({}) to {} ({})",
                win[0].full_hit_rate,
                win[0].resident_frac,
                win[1].full_hit_rate,
                win[1].resident_frac
            );
            assert!(
                win[1].steady_hit_rate + 1e-12 >= win[0].steady_hit_rate,
                "steady_hit_rate decreased from {} ({}) to {} ({})",
                win[0].steady_hit_rate,
                win[0].resident_frac,
                win[1].steady_hit_rate,
                win[1].resident_frac
            );
            assert!(
                win[1].avg_misses_per_tok_layer <= win[0].avg_misses_per_tok_layer + 1e-12,
                "avg_misses_per_tok_layer increased"
            );
        }

        // Full residency (1.0) reaches exact 1.0 hit rate and 0.0 misses/tok/layer.
        let full = sims.last().expect("non-empty sims");
        assert_eq!(full.resident_experts_per_layer, num_experts);
        assert!((full.full_hit_rate - 1.0).abs() < 1e-12);
        assert!((full.steady_hit_rate - 1.0).abs() < 1e-12);
        assert!((full.avg_misses_per_tok_layer - 0.0).abs() < 1e-12);
        assert!((full.est_gib_on_224gib_pack - 224.0).abs() < 1e-9);
        assert!((full.est_gib_on_167gib_pack - 166.8).abs() < 1e-9);

        // Verify intermediate VRAM estimate matches 41.5 + moe_gib * frac.
        let half = sims
            .iter()
            .find(|s| (s.resident_frac - 0.50).abs() < 1e-12)
            .expect("0.50 entry");
        assert!((half.est_gib_on_224gib_pack - (41.5 + 182.5 * 0.50)).abs() < 1e-9);
        assert!((half.est_gib_on_167gib_pack - (41.5 + 125.3 * 0.50)).abs() < 1e-9);
        assert!(half.steady_hit_rate > 0.5 && half.steady_hit_rate < 1.0);
    }

    #[test]
    fn uneven_tier_plan_splits_30_40_30_with_zero_size_delta_and_high_hot_coverage() {
        let num_experts = 100usize;
        // Steep Zipf-like counts: top-30 experts carry > 88% of routed tokens.
        let mut counts = vec![0u32; num_experts];
        for (i, c) in counts.iter_mut().enumerate() {
            *c = if i < 30 {
                (1000 / (i + 1)) as u32
            } else if i < 70 {
                10
            } else {
                1
            };
        }
        let mut trace = Vec::new();
        for (eid, &c) in counts.iter().enumerate() {
            trace.extend(std::iter::repeat_n(eid as u32, c as usize));
        }
        let lf = summarize_layer_expert_freq(0, &trace, num_experts);
        let plan = build_uneven_tier_plan(&[lf], num_experts);

        assert_eq!(plan.hot_experts_per_layer, 30);
        assert_eq!(plan.mid_experts_per_layer, 40);
        assert_eq!(plan.cold_experts_per_layer, 30);
        assert!((plan.net_size_delta_gib - 0.0).abs() < 1e-12);
        assert!(plan.avg_hot_token_coverage > 0.85);
        assert!(
            (plan.avg_hot_token_coverage
                + plan.avg_mid_token_coverage
                + plan.avg_cold_token_coverage
                - 1.0)
                .abs()
                < 1e-12
        );
        // Hot and cold sets must be completely disjoint.
        let lp = &plan.layers[0];
        assert_eq!(lp.hot_experts.len(), 30);
        assert_eq!(lp.cold_experts.len(), 30);
        for h in &lp.hot_experts {
            assert!(!lp.cold_experts.contains(h));
        }
    }

    #[test]
    fn lru_miss_flags_match_exact_lru_hit_rate_counts() {
        let num_experts = 24usize;
        let topk = 4usize;
        let seq_len = 64usize;
        let mut trace = Vec::with_capacity(seq_len * topk);
        for t in 0..seq_len {
            trace.extend_from_slice(&[0, 1, ((2 + (t / 4) % 8) as u32), ((10 + (t % 14)) as u32)]);
        }
        let sim = simulate_lru_cache_hits(&[trace.clone()], num_experts, topk, seq_len, &[0.50]);
        let flags = compute_layer_lru_miss_flags(&trace, num_experts, topk, seq_len, 0.50);
        let total = (seq_len * topk) as f64;
        let misses = flags.iter().filter(|&&m| m).count() as f64;
        let hit_rate_from_flags = 1.0 - misses / total;
        assert!((hit_rate_from_flags - sim[0].full_hit_rate).abs() < 1e-12);
    }

    #[test]
    fn dual_ridge_woodbury_matches_exact_linear_router_on_ood_test() {
        let d = 64usize;
        let n_exp = 32usize;
        let topk = 4usize;
        let n_train = 96usize;
        let n_test = 32usize;
        let n_all = n_train + n_test;

        let mut rng = SplitMix64(0x1337_C0DE_55AA_9911);
        let x_all: Vec<f32> = (0..n_all * d).map(|_| rng.next_f32_centered(1.0)).collect();
        let w_true: Vec<f32> = (0..n_exp * d).map(|_| rng.next_f32_centered(0.5)).collect();
        let b_true: Vec<f32> = (0..n_exp).map(|_| rng.next_f32_centered(0.25)).collect();

        let gate_w = Dsv41LinearWeight::Fp32 {
            data: w_true,
            out_dim: n_exp,
            in_dim: d,
        };
        let y_all = compute_router_selection_scores_cpu(
            &x_all,
            n_all,
            d,
            &gate_w,
            &b_true,
            1.0,
            Dsv41ScoringFunc::Sigmoid,
        );
        // Ground-truth top-k from true router scores.
        let mut topk_all = Vec::with_capacity(n_all * topk);
        for i in 0..n_all {
            let row = &y_all[i * n_exp..(i + 1) * n_exp];
            let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for &(e, _) in &pairs[..topk] {
                topk_all.push(e as u32);
            }
        }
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
            rec[0].topk_recall > 0.75,
            "expected high OOD top-4 recall, got {:.3}",
            rec[0].topk_recall
        );
        assert!(
            rec[2].topk_recall > 0.95,
            "expected near-perfect OOD top-12 recall, got {:.3}",
            rec[2].topk_recall
        );
        assert!(rec[2].lru50_miss_recall > 0.90);
    }

    #[test]
    fn rung2_mlp_outperforms_linear_ridge_on_nonlinear_router_ood() {
        let d = 8usize;
        let n_exp = 8usize;
        let topk = 2usize;
        let n_train = 512usize;
        let n_test = 128usize;
        let n_all = n_train + n_test;

        let mut rng = SplitMix64(0xCAFE_BABE_DEAD_BEEF);
        let x_all: Vec<f32> = (0..n_all * d).map(|_| rng.next_f32_centered(1.5)).collect();

        // Purely even/quadratic routing score: score[e] = x[e]^2 (orthogonal to any linear map in x!).
        let mut y_all = vec![0.0f32; n_all * n_exp];
        let mut topk_all = Vec::with_capacity(n_all * topk);
        for i in 0..n_all {
            let xr = &x_all[i * d..(i + 1) * d];
            let yr = &mut y_all[i * n_exp..(i + 1) * n_exp];
            let mut pairs = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let s = xr[e] * xr[e];
                yr[e] = s;
                pairs.push((e, s));
            }
            pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for &(e, _) in &pairs[..topk] {
                topk_all.push(e as u32);
            }
        }
        let miss50 = compute_layer_lru_miss_flags(&topk_all, n_exp, topk, n_all, 0.50);
        let miss60 = compute_layer_lru_miss_flags(&topk_all, n_exp, topk, n_all, 0.60);

        let ridge = DualRidgeSource::fit(&x_all, n_train, n_test, d, 0.25);
        let ridge_pred = ridge.predict_test(&y_all[..n_train * n_exp], n_exp);
        let ridge_rec = evaluate_prefetch_predictions(
            &ridge_pred,
            &topk_all[n_train * topk..],
            &miss50[n_train * topk..],
            &miss60[n_train * topk..],
            n_test,
            n_exp,
            topk,
            &[2, 4],
        );

        let mlp_pred = train_and_predict_rung2_mlp(
            &x_all[..n_train * d],
            &topk_all[..n_train * topk],
            &x_all[n_train * d..],
            d,
            n_exp,
            topk,
            64,
            60,
            42,
        );
        let mlp_rec = evaluate_prefetch_predictions(
            &mlp_pred,
            &topk_all[n_train * topk..],
            &miss50[n_train * topk..],
            &miss60[n_train * topk..],
            n_test,
            n_exp,
            topk,
            &[2, 4],
        );

        assert!(
            mlp_rec[0].topk_recall > ridge_rec[0].topk_recall + 0.30,
            "expected Rung 2 MLP ({:.3}) to strongly beat linear Ridge ({:.3}) on quadratic router",
            mlp_rec[0].topk_recall,
            ridge_rec[0].topk_recall
        );
        assert!(
            mlp_rec[1].topk_recall > 0.85,
            "expected Rung 2 MLP top-4 recall > 0.85, got {:.3}",
            mlp_rec[1].topk_recall
        );
    }

    #[test]
    fn summary_table_and_json_roundtrip_include_uneven_plan_and_prefetch_probe() {
        let lf = summarize_layer_expert_freq(0, &[0, 0, 0, 1, 1, 2, 3, 4], 10);
        let uneven = build_uneven_tier_plan(std::slice::from_ref(&lf), 10);
        let probes = vec![
            LayerPrefetchProbe {
                layer_id: 5,
                lead: 1,
                rung: "rung0_direct".to_owned(),
                eval_tokens: 512,
                recall_at_k: vec![PrefetchRecallAtK {
                    k: 6,
                    topk_recall: 0.42,
                    lru50_miss_recall: 0.38,
                    lru60_miss_recall: 0.35,
                }],
            },
            LayerPrefetchProbe {
                layer_id: 5,
                lead: 1,
                rung: "rung1_ridge".to_owned(),
                eval_tokens: 512,
                recall_at_k: vec![PrefetchRecallAtK {
                    k: 6,
                    topk_recall: 0.68,
                    lru50_miss_recall: 0.61,
                    lru60_miss_recall: 0.59,
                }],
            },
        ];
        let profile = ExpertFreqProfile {
            model_dir: "/tmp/model".to_owned(),
            num_layers: 1,
            num_experts: 10,
            topk: 2,
            seq_len: 4,
            chunk_size: 4096,
            num_chunks: 1,
            layers: vec![lf],
            lru_simulations: Vec::new(),
            uneven_tier_plan: Some(uneven),
            prefetch_probe: Some(PrefetchProbeReport {
                subsample_tokens: 2048,
                train_tokens: 1536,
                test_tokens: 512,
                ridge_rel_lambda: 0.25,
                summaries: aggregate_prefetch_summaries(&probes),
                per_layer: probes,
            }),
        };
        let table = profile.format_summary_table();
        assert!(table.contains("Uneven Per-Expert Mixed-Precision Tier Plan"));
        assert!(table.contains("3-Rung Lookahead Prefetch Probe"));
        assert!(table.contains("rung1_ridge"));

        let json = serde_json::to_string(&profile).expect("serialize");
        let back: ExpertFreqProfile = serde_json::from_str(&json).expect("deserialize");
        assert!(back.uneven_tier_plan.is_some());
        assert_eq!(back.prefetch_probe.expect("probe").summaries.len(), 2);
    }
}
