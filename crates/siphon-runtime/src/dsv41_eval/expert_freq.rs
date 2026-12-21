//! Real-trace DeepSeek-V4.1 expert activation frequency & per-layer LRU cache-hit profiler.
//!
//! Streams all 40 decoder layers ONCE on CUDA GPU using untouched raw NVFP4 weights (zero
//! quantization), captures the exact GPU router top-k expert assignments (`[seq_len, topk]`) at
//! every layer, computes per-layer dead/cold/coverage statistics, and runs an exact O(layers *
//! seq_len * topk) per-layer LRU cache simulation across candidate VRAM resident budgets.

use std::{fmt::Write as _, fs, path::Path};

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};

/// Default VRAM resident expert fractions simulated by [`profile_dsv41_expert_freq_gpu`].
pub const DEFAULT_LRU_RESIDENT_FRACS: [f64; 7] = [0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85];

/// Fixed always-resident VRAM footprint (dense + shared experts + `lm_head` + `embed`, GiB).
const FIXED_RESIDENT_GIB: f64 = 41.5;
/// Routed MoE expert footprint on a ~224.0 GiB packed checkpoint (`224.0 - 41.5`).
const MOE_224GIB_PACK_GIB: f64 = 224.0 - FIXED_RESIDENT_GIB;
/// Routed MoE expert footprint on a ~166.8 GiB packed checkpoint (`166.8 - 41.5`).
const MOE_167GIB_PACK_GIB: f64 = 166.8 - FIXED_RESIDENT_GIB;

/// Complete real-trace expert activation frequency & LRU cache-hit profile across all layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertFreqProfile {
    pub model_dir: String,
    pub num_layers: usize,
    pub num_experts: usize,
    pub topk: usize,
    pub seq_len: usize,
    pub layers: Vec<LayerExpertFreq>,
    pub lru_simulations: Vec<LruBudgetSim>,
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

    /// Formats a compact per-layer dead/cold/top90% summary table followed by the full LRU
    /// hit-rate table across all simulated resident fractions.
    #[must_use]
    pub fn format_summary_table(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "\n=== DeepSeek-V4.1 Expert Frequency Profile (layers={}, experts={}, topk={}, seq_len={}) ===",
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

fn simulate_single_layer_lru(
    topk_ids: &[u32],
    topk: usize,
    seq_len: usize,
    warmup: usize,
    cap: usize,
    in_cache: &mut [bool],
    last_used: &mut [u64],
) -> (u64, u64) {
    let num_experts = in_cache.len();
    in_cache.fill(false);
    last_used.fill(0);
    let mut resident_count = 0usize;
    let mut clock = 0u64;
    let mut full_hits = 0u64;
    let mut steady_hits = 0u64;

    for t in 0..seq_len {
        let row_start = t * topk;
        let row_end = (row_start + topk).min(topk_ids.len());
        let is_steady = t >= warmup;

        for &eid_u32 in &topk_ids[row_start..row_end] {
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
                if resident_count == cap {
                    let mut evict_idx = 0usize;
                    let mut oldest_ts = u64::MAX;
                    for (idx, (&present, &ts)) in in_cache.iter().zip(last_used.iter()).enumerate()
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
    (full_hits, steady_hits)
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

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn stream_layer_expert_traces_gpu(
    cfg: &crate::dsv41::Dsv41Config,
    manifest: Option<&crate::dsv41_pack::Dsv41QuantManifest>,
    reader: &mut crate::dsv41::weights::SafetensorsShardIndex,
    engram_store: Option<&std::sync::Arc<crate::engram::EngramDiskStore>>,
    cuda_eval: &mut crate::dsv41::cuda::Dsv41CudaStreamEval,
    state: &mut crate::dsv41::cuda::Dsv41CudaStreamRecipeState,
) -> Result<(Vec<LayerExpertFreq>, Vec<Vec<u32>>)> {
    use std::time::Instant;

    let num_layers = cfg.num_hidden_layers;
    let engram_layers = &cfg.engram_layer_ids;
    let mut layers_out = Vec::with_capacity(num_layers);
    let mut layer_topk_ids = Vec::with_capacity(num_layers);
    let t_start = Instant::now();

    for l in 0..num_layers {
        let lt0 = Instant::now();
        let lw = reader.load_single_layer(l, cfg, manifest, engram_store, engram_layers)?;
        let dense_raw = cuda_eval.upload_dense_layer(&lw, false)?;
        let (_active_mask, topk_ids) = cuda_eval.run_layer_pre_moe_with_topk(&dense_raw, state)?;
        let n_exp = lw.ffn.experts_w1.num_experts();
        let layer_freq = summarize_layer_expert_freq(l, &topk_ids, n_exp);
        layer_topk_ids.push(topk_ids);

        if l + 1 < num_layers {
            let raw_w1 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w1)?;
            let raw_w3 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w3)?;
            let raw_w2 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w2)?;
            cuda_eval.run_layer_moe(&dense_raw, &raw_w1, &raw_w2, &raw_w3, state)?;
            cuda_eval.synchronize()?;
        } else {
            cuda_eval.synchronize()?;
        }
        drop(dense_raw);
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
        layers_out.push(layer_freq);
    }
    Ok((layers_out, layer_topk_ids))
}

/// Streams all layers of `model_dir` ONCE on CUDA GPU using untouched raw NVFP4 weights (zero
/// quantization), collects exact per-layer routed top-k expert traces for `tokens` (supports up to
/// `4096+` tokens cleanly via `Dsv41CudaStreamEval::new_with_cap_seq`), runs per-layer LRU cache
/// simulation, prints a crisp summary table to stderr, and writes pretty JSON to `out_json`.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub fn profile_dsv41_expert_freq_gpu(
    model_dir: &Path,
    tokens: &[u32],
    out_json: &Path,
) -> Result<ExpertFreqProfile> {
    use std::{sync::Arc, time::Instant};

    use anyhow::ensure;

    use super::gpu_eval::build_init_h_bf16;
    use crate::{
        dsv41::{Dsv41Config, cuda::Dsv41CudaStreamEval, weights::SafetensorsShardIndex},
        dsv41_pack::Dsv41QuantManifest,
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
    let embed = reader.load_linear("embed")?;
    let mut cuda_eval =
        Dsv41CudaStreamEval::new_with_cap_seq(&cfg, tokens, seq_len, engram_token_map.as_ref(), 0)?;
    let init_h = build_init_h_bf16(&cfg, &embed, tokens)?;
    let mut state = cuda_eval.new_recipe_state_for_tokens(tokens, &init_h)?;
    drop(embed);

    let (layers_out, layer_topk_ids) = stream_layer_expert_traces_gpu(
        &cfg,
        manifest.as_ref(),
        &mut reader,
        engram_store.as_ref(),
        &mut cuda_eval,
        &mut state,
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
        layers: layers_out,
        lru_simulations,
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
pub fn profile_dsv41_expert_freq_gpu(
    _model_dir: &Path,
    _tokens: &[u32],
    _out_json: &Path,
) -> Result<ExpertFreqProfile> {
    anyhow::bail!("profile_dsv41_expert_freq_gpu requires a CUDA GPU (Linux/Windows)")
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
}
